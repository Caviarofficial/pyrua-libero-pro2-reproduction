"""Adapter for the frozen LIBERO toolkit's existing image and world artifact pair."""
import hashlib

from .vision import FrameKey
from .vision_dispatch import Artifact, VisionDispatch


def artifact_source(env, state, choose_artifacts, *, primary='agentview', model, precision):
    def source(camera, step, *, png=None):
        if camera != primary or env.remote.next_step_index != 0:
            # This release speculates only before any actions. After the
            # first physical step, even an explicit old-picture read falls back.
            return None
        frame = state.get(step)
        image, world, _ = choose_artifacts(state, frame, camera)
        if not image or not world:
            return None
        if png is None:
            png = state.load_bytes(image, step=frame.step_idx)
        native = env.observation.get('agentview_calibration_depth')
        if native is None:
            return None
        calibration = hashlib.sha256(native.tobytes()).hexdigest()
        key = FrameKey.for_image(
            png, episode=env.remote.episode_id, source=f'{camera}/{image}/{world}',
            sequence=frame.step_idx, preprocessing='frozen-rpent-artifact', model=model,
            precision=precision, calibration=calibration,
        )
        return Artifact(key, png)

    return source


def bind_prefetch(toolkit, env, prefetch, record, *, decode_result, model, precision):
    from robots.libero.tools import _select_segment_artifacts

    primary = 'agentview'
    original_client = toolkit.primitives._sam3_client
    source = artifact_source(env, toolkit._state, _select_segment_artifacts,
                             primary=primary, model=model, precision=precision)

    # The synchronous fallback already returns the frozen client result. Only
    # the speculative decoder translates an encoded RPC mask into that result.
    prefetch.sync = original_client.segment
    native_decode = prefetch.decode

    def decode(state, **query):
        return decode_result(native_decode(state, **query))

    prefetch.decode = decode
    dispatch = VisionDispatch(prefetch, source, record, primary=primary)

    class CandidateClient:
        def segment(self, image, *, text_prompt=None, point=None, min_score=.2):
            original_query = dict(text_prompt=text_prompt, point=point, min_score=min_score)
            prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
            try:
                score = float(min_score)
                valid = (bool(prompt) != (point is not None) and 0.0 <= score <= 1.0
                         and (point is None or isinstance(point, list) and len(point) == 2))
                normalized = None if point is None else [int(value) for value in point]
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                return original_client.segment(image, **original_query)
            return dispatch.segment(image, fallback=original_client.segment,
                                    text_prompt=prompt or None, point=normalized, min_score=score)

    toolkit.primitives._sam3_client = CandidateClient()
    original_execute = toolkit.execute_tool

    def execute(name, args):
        return dispatch.tool(original_execute, name, args)

    toolkit.execute_tool = execute
    return dispatch
