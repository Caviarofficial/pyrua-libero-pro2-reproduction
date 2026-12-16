"""Use the frozen SAM3 image encoder and decoder in a same-frame parity harness."""
import argparse
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
import io
import hashlib
import os
import json
import math
from pathlib import Path
from time import perf_counter, process_time, thread_time, sleep

from .vision import FrameKey, VisionPrefetch


def clone_tree(node):
    """Clone processor state so prompt-dependent operations cannot mutate the cache."""
    import torch

    if isinstance(node, torch.Tensor):
        return node.detach().clone()
    if isinstance(node, Mapping):
        return {key: clone_tree(value) for key, value in node.items()}
    if isinstance(node, list):
        return [clone_tree(item) for item in node]
    if isinstance(node, tuple):
        return tuple(clone_tree(item) for item in node)
    return deepcopy(node)


class FrozenSamAdapter:
    def __init__(self, facade):
        self.facade = facade

    def _inference(self):
        torch = self.facade._torch
        return torch.inference_mode() if torch is not None else nullcontext()

    def encode(self, image):
        from PIL import Image

        with Image.open(io.BytesIO(image)) as source:
            pixels = source.convert('RGB')
        with self._inference(), self.facade._inference_context():
            return self.facade._processor.set_image(pixels)

    def decode(self, state, *, text_prompt=None, point=None, min_score=.2):
        if (text_prompt is None) == (point is None):
            raise ValueError('Expected exactly one segmentation prompt')
        with self._inference(), self.facade._lock:
            if text_prompt is not None:
                return self.facade._segment_text(state, text_prompt, min_score).to_dict()
            row, col = point
            if not 0 <= row < int(state['original_height']) or not 0 <= col < int(state['original_width']):
                raise ValueError('Point outside the image')
            return self.facade._segment_point(state, row, col, min_score).to_dict()

    def baseline(self, image, *, text_prompt=None, point=None, min_score=.2):
        return self.facade._segment_bytes(image, text_prompt=text_prompt, point=point,
                                          min_score=min_score).to_dict()


def file_sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def validate_parity_proof(proof_path, checkpoint):
    proof = json.loads(Path(proof_path).read_text())
    checks = proof.get('checks', [])
    if (proof.get('passed') is not True or not checks or
            {row.get('query') for row in checks} != {'text_prompt', 'point'}
            or not all(row.get('equal') is True for row in checks)
            or proof.get('checkpoint_sha256') != file_sha256(checkpoint)
            or proof.get('device') != os.environ.get('RPENT_SAM3_DEVICE', 'cuda')):
        raise ValueError('Real SAM3 parity evidence does not cover this checkpoint and device')
    return proof


def performance_evidence(proof):
    """Check whether the controlled overlap provides a reason to run KV."""
    overlap = proof.get('controlled_overlap') or {}
    baseline = next((row for row in proof.get('checks', [])
                     if row.get('sequence') == 0 and row.get('query') == 'text_prompt'
                     and row.get('baseline_cache_warm') is False), {})
    window = overlap.get('simulated_planner_window_s')
    sync_wait = baseline.get('sync_s')
    elapsed = overlap.get('launch_to_query_result_s')
    values = (window, sync_wait, elapsed)
    if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values):
        return {'eligible': False, 'reason': 'missing_matched_timing'}
    reference = window + sync_wait
    evidence = {'eligible': False, 'baseline_reference_s': reference,
                'candidate_s': elapsed, 'candidate_minus_baseline_s': elapsed - reference}
    if overlap.get('same_result') is not True:
        return {**evidence, 'reason': 'overlap_changed_result'}
    if overlap.get('ready_at_query') is not True or overlap.get('sync_fallback') is not False:
        return {**evidence, 'reason': 'prefetch_not_ready'}
    if elapsed >= reference:
        return {**evidence, 'reason': 'no_measured_overlap_benefit'}
    return {**evidence, 'eligible': True, 'reason': 'controlled_overlap_improved'}


def validate_vision_candidate(proof_path, checkpoint):
    proof = validate_parity_proof(proof_path, checkpoint)
    performance = performance_evidence(proof)
    if not performance['eligible']:
        raise ValueError('Vision prefetch remains disabled: ' + performance['reason'])
    return proof


def real_vision_factory(checkpoint, proof_path, *, isolated_budget):
    if not isolated_budget:
        raise ValueError('Vision prefetch requires explicitly assigned local compute capacity')
    validate_vision_candidate(proof_path, checkpoint)

    def attach(toolkit, env, record, cleanup):
        from rpent.robots.components.sam3_client import Sam3Client
        from rpent.robots.components.sam3_server import Sam3Facade
        from .vision_pro2 import bind_prefetch

        started = perf_counter()
        native = FrozenSamAdapter(Sam3Facade(str(checkpoint)))
        record({'event': 'prefetch_service_ready', 'wall_s': perf_counter() - started,
                'device': native.facade._device})

        def measured_encode(data):
            wall_start, cpu_start = perf_counter(), thread_time()
            try:
                return native.encode(data)
            finally:
                record({'event': 'prefetch_encoded', 'wall_s': perf_counter() - wall_start,
                        'thread_cpu_s': thread_time() - cpu_start})

        prefetch = VisionPrefetch(measured_encode, native.decode, None, record,
                                   resource_available=lambda: isolated_budget, clone_state=clone_tree)
        cleanup.callback(prefetch.close)
        return bind_prefetch(toolkit, env, prefetch, record, decode_result=Sam3Client._decode_result,
                             model=str(checkpoint.resolve()), precision=native.facade._device)

    return attach


def compare_results(baseline, candidate, world):
    import numpy as np
    from robots.libero.tools import _mask_to_world
    from rpent.robots.components.sam3_client import Sam3Client

    left = Sam3Client._decode_result(baseline)
    right = Sam3Client._decode_result(candidate)
    a, b = left.mask, right.mask
    same = (a is None and b is None) or (
        a is not None and b is not None and np.array_equal(a, b))
    iou = None
    if a is not None and b is not None and a.shape == b.shape:
        union = int(np.count_nonzero(a | b))
        iou = int(np.count_nonzero(a & b)) / union if union else None
    def projection(mask):
        return _mask_to_world(mask, world) if mask is not None and world is not None else None

    pa, pb = projection(a), projection(b)
    xa, xb = (pa or {}).get('world_xyz'), (pb or {}).get('world_xyz')
    return {
        'equal': baseline == candidate and pa == pb,
        'baseline_found': left.found, 'candidate_found': right.found,
        'baseline_confidence': left.score, 'candidate_confidence': right.score,
        'confidence_abs_delta': abs(left.score - right.score)
        if left.score is not None and right.score is not None else None,
        'mask_equal': same, 'mask_iou': iou,
        'baseline_mask_pixels': int(a.sum()) if a is not None else None,
        'candidate_mask_pixels': int(b.sum()) if b is not None else None,
        'baseline_projection': pa, 'candidate_projection': pb,
        'projection_distance_m': float(np.linalg.norm(np.asarray(xa) - xb))
        if xa is not None and xb is not None else None,
    }


def parity_audit(checkpoint, images, *, text_prompt, point, timeout, world_maps=None,
                 planner_window_s=None, progress=None):
    from rpent.robots.components.sam3_server import Sam3Facade
    import numpy as np
    import resource
    import torch

    if world_maps is not None and len(world_maps) != len(images):
        raise ValueError('Supply one distinct matching world-map argument per image')
    boot = perf_counter()
    native = FrozenSamAdapter(Sam3Facade(str(checkpoint)))
    first_load = perf_counter() - boot
    isolated = FrozenSamAdapter(Sam3Facade(str(checkpoint)))
    extra_load = perf_counter() - boot - first_load
    print(f'SAM3 loaded on {native.facade._device}; native {first_load:.2f}s, extra {extra_load:.2f}s', flush=True)
    metrics = []

    def encode(data):
        wall_start, cpu_start, proc_start = perf_counter(), thread_time(), process_time()
        state = isolated.encode(data)
        metrics.append({'event': 'image_encoded', 'wall_s': perf_counter() - wall_start,
                        'thread_cpu_s': thread_time() - cpu_start,
                        'process_cpu_s': process_time() - proc_start})
        return state

    cache = VisionPrefetch(encode, isolated.decode, native.baseline, metrics.append,
                           resource_available=lambda: True, clone_state=clone_tree)
    rows = []
    first_baseline = None
    def frame_key(data, index):
        return FrameKey.for_image(data, episode='offline', source='archived_frame',
                                  sequence=index, preprocessing='frozen-sam3-pil-rgb',
                                  model=str(checkpoint.resolve()), precision=isolated.facade._device,
                                  calibration='paired-world-map' if world_maps else 'image-only')

    def clear_baseline():
        native.facade._image_digest = None
        native.facade._image_state = None

    try:
        for index, path in enumerate(images):
            data = path.read_bytes()
            world = None
            if world_maps:
                with np.load(world_maps[index], allow_pickle=False) as archive:
                    world = archive['array']
            key = frame_key(data, index)
            clear_baseline()
            assert cache.offer(key, data)
            feature = cache.pending[1].result(timeout=timeout)
            encode_event = next(event for event in reversed(metrics) if event['event'] == 'image_encoded')
            first_query = True
            for query in ({'text_prompt': text_prompt}, {'point': point}):
                warm = native.facade._image_state is not None
                begin = perf_counter()
                baseline = native.baseline(data, **query)
                sync_s = perf_counter() - begin
                if index == 0 and first_query:
                    first_baseline = baseline
                begin = perf_counter()
                if first_query:
                    candidate = cache.segment(key, data, **query)
                    first_query = False
                else:
                    candidate = isolated.decode(clone_tree(feature), **query)
                hit_s = perf_counter() - begin
                row = {'sequence': index, 'image': str(path), 'query': next(iter(query)),
                       'baseline_cache_warm': warm, 'sync_s': sync_s, 'prefetch_hit_s': hit_s,
                       'prefetch_encode_s': encode_event['wall_s'],
                       'prefetch_encode_process_cpu_s': encode_event['process_cpu_s'],
                       **compare_results(baseline, candidate, world)}
                rows.append(row)
                if progress:
                    progress({'event': 'parity_check', **row})
                print(json.dumps({'sequence': index, 'query': row['query'], 'equal': row['equal'],
                                  'found': row['baseline_found'], 'sync_s': sync_s,
                                  'encode_s': row['prefetch_encode_s'], 'hit_s': hit_s}), flush=True)
        unused_start = len(metrics)
        image = images[0].read_bytes()
        assert cache.offer(frame_key(image, len(images)), image)
        cache.pending[1].result(timeout=timeout)
        unused = next(event for event in metrics[unused_start:] if event['event'] == 'image_encoded')
        unused = {**unused, 'event': 'controlled_prefetch_without_query'}
        print(json.dumps(unused), flush=True)
        if progress:
            progress(unused)
        overlap = None
        if planner_window_s is not None:
            clear_baseline()
            query = {'text_prompt': text_prompt}
            clear_baseline()
            started = perf_counter()
            overlap_index = len(metrics)
            key = frame_key(image, len(images) + 1)
            assert cache.offer(key, image)
            sleep(planner_window_s)
            ready = cache.pending[1].done()
            began = perf_counter()
            returned = cache.segment(key, image, **query)
            returned_in = perf_counter() - began
            elapsed = perf_counter() - started
            if cache.pending:
                cache.pending[1].result(timeout=timeout)
            worker = next(event for event in metrics[overlap_index:] if event['event'] == 'image_encoded')
            used = any(event['event'] == 'prefetch_used' and event['sequence'] == key.sequence
                       for event in metrics[overlap_index:])
            same = first_baseline == returned
            overlap = {
                'simulated_planner_window_s': planner_window_s,
                'ready_at_query': ready, 'sync_fallback': not used, 'query_wait_s': returned_in,
                'launch_to_query_result_s': elapsed, 'same_result': same,
                'encoder_wall_s': worker['wall_s'], 'encoder_span_process_cpu_s': worker['process_cpu_s'],
                'duplicated_encoder_wall_s': worker['wall_s'] if not used else 0,
            }
            print(json.dumps(overlap), flush=True)
            if progress:
                progress({'event': 'overlap', **overlap})
    finally:
        cache.close()
    return {'checks': rows, 'events': metrics, 'passed': all(row['equal'] for row in rows)
            and (overlap is None or overlap['same_result']),
            'unused_prefetch': unused, 'controlled_overlap': overlap,
            'native_startup_s': first_load, 'additional_facade_startup_s': extra_load,
            'process_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            'torch_threads': torch.get_num_threads(),
            'checkpoint_sha256': file_sha256(checkpoint), 'device': native.facade._device,
            'scope': 'same archived images, prompts and optional world maps; no policy or external requests'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--image', type=Path, action='append', required=True)
    parser.add_argument('--text-prompt', required=True)
    parser.add_argument('--point', type=int, nargs=2, required=True)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--world-map', type=Path, action='append')
    parser.add_argument('--planner-window-s', type=float)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    def save_progress(row):
        with args.out.with_suffix('.progress.jsonl').open('a') as target:
            target.write(json.dumps(row) + '\n')
    result = parity_audit(args.checkpoint, args.image, text_prompt=args.text_prompt,
                          point=args.point, timeout=args.timeout, world_maps=args.world_map,
                          planner_window_s=args.planner_window_s, progress=save_progress)
    with args.out.open('x') as target:
        json.dump(result, target, indent=2)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
