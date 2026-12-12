"""Acceptance gate based on complete study-owned evidence, not agent claims."""
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from PIL import Image, ImageChops

ROOT = Path(os.environ['PYRUA_FORMAL_ROOT'])
STUDY = Path(os.environ['PYRUA_STUDY_ROOT'])
ACCEPT = ROOT / 'acceptance'
HERE = Path(__file__).resolve().parent
checks = []
def check(name, passed, evidence):
    checks.append({'name': name, 'passed': bool(passed), 'evidence': evidence})

def audit_episode(folder, arm):
    transport = json.loads((folder / 'transport-report.json').read_text())
    launch = json.loads((folder / 'launch.json').read_text())
    wire = [json.loads(l) for l in (folder / 'requests.jsonl').open()]
    admitted = [r for r in wire if r['event'] == 'request_admitted']
    completed = [r for r in wire if r['event'] == 'response_completed']
    check(arm + ' request configuration', all(r['model'] == 'gpt-6-astra' and r['reasoning'].get('effort') == 'high' and 'functions' not in r['tool_names'] and any(str(n).startswith('mcp__') for n in r['tool_names']) and not any(str(n).startswith('mcp__codex_apps') for n in r['tool_names']) for r in admitted), str(folder / 'requests.jsonl'))
    check(arm + ' complete request accounting', transport['transport_passed'] and len(completed) == len(admitted) and len(admitted) <= 40 and len({r['response_id'] for r in completed}) == len(completed), transport)
    check(arm + ' returned model identity', all(r.get('model') == 'gpt-6-astra' for r in completed), 'Responses receipt model identifier; not independent verification of proprietary model weights')
    check(arm + ' pinned CLI and compaction config', launch['codex_version'] == 'codex-cli 0.155.1' and launch['auto_compact_token_limit'] == 945000, str(folder / 'launch.json'))
    home = Path((folder / 'codex-home-location.txt').read_text().strip())
    rolls = list((home / 'sessions').rglob('*.jsonl'))
    assert rolls, 'Missing complete rollouts'
    receipts, role_counts, image_counts = {}, Counter(), Counter()
    initial_messages = []
    first_generation = True
    compactions, bad_reads, infrastructure_errors, invalid_images = [], [], [], 0
    actual_task_prompt = None
    tool_calls = []
    for rollout in rolls:
        target = folder / 'rollout-evidence' / rollout.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(rollout, target)
        for line in target.open():
            event = json.loads(line)
            payload = event.get('payload', {})
            if event.get('type') == 'token_usage_record':
                receipts[payload['response_id']] = payload['usage']
                first_generation = False
            if event.get('type') == 'compacted' or (event.get('type') == 'event_msg' and payload.get('type') in {'context_compacted', 'compaction_started'}):
                compactions.append(event.get('type'))
            if event.get('type') != 'response_item': continue
            if payload.get('type') == 'function_call':
                args = payload.get('arguments', '')
                tool_calls.append({'name': payload.get('name'), 'namespace': payload.get('namespace'), 'arguments': args})
                if payload.get('name', '').endswith('read_text_file') and any(s in args for s in ['MEMORY.md', '/task_only/', '/suite/']): bad_reads.append(args)
            if payload.get('type') in {'message', 'function_call_output'}:
                role = payload.get('role')
                if first_generation and role is not None:
                    role_counts[role] += 1
                    initial_messages.append(payload)
                blocks = payload.get('content', []) if payload.get('type') == 'message' else payload.get('output', [])
                for block in blocks if isinstance(blocks, list) else []:
                    if block.get('type') == 'input_image':
                        image_counts['initial' if first_generation else 'later'] += 1
                        url = block.get('image_url', '')
                        if isinstance(url, dict): url = url.get('url', '')
                        if url.startswith('data:image/'):
                            try:
                                raw = base64.b64decode(url.split(',', 1)[1], validate=True)
                                with Image.open(io.BytesIO(raw)) as im: im.verify()
                            except Exception: invalid_images += 1
                    text = block.get('text', '')
                    if any(marker in text for marker in ['segmentation service call failed', 'Connection refused', 'mat1 and mat2 must have the same dtype']): infrastructure_errors.append(text[:1000])
                    if role == 'user' and ('ROLE AND EVALUATION' in text or '# API reference (the `robo` object)' in text): actual_task_prompt = text
    check(arm + ' usage receipts match wire', set(receipts) == {r['response_id'] for r in completed}, {'rollout_receipts': len(receipts), 'wire_receipts': len(completed)})
    check(arm + ' no compaction or historical memory reads', not compactions and not bad_reads, {'compactions': compactions, 'bad_reads': bad_reads})
    check(arm + ' no component infrastructure errors', not infrastructure_errors and not (folder / 'invalid-acceptance.json').exists(), infrastructure_errors)
    check(arm + ' typed images readable', sum(image_counts.values()) > 0 and invalid_images == 0, dict(image_counts))
    check(arm + ' actual task prompt recorded and clean', actual_task_prompt is not None and not any(s in actual_task_prompt for s in ['MEMORY.md', 'task_only/', '{{', 'Save the audit', 'write the audit', 'READ MEMORY', 'seed-0 reference']), 'Actual task message extracted from complete Codex rollout')
    if actual_task_prompt:
        (folder / 'actual-task-prompt.txt').write_text(actual_task_prompt)
    # Retain initial text in a separate review artifact; image data stays in rollouts.
    (folder / 'initial-message-inventory.json').write_text(json.dumps({'roles': dict(role_counts), 'images': dict(image_counts), 'messages': [{'role': m.get('role'), 'blocks': [{'type': b['type'], 'text': b.get('text')} for b in m.get('content', [])]} for m in initial_messages]}, indent=2) + '\n')
    (folder / 'model-tool-calls.json').write_text(json.dumps(tool_calls, indent=2) + '\n')
    episode = folder / 'episode'
    state = json.loads((episode / 'states.json').read_text())
    steps = state['steps']
    import cv2
    capture = cv2.VideoCapture(str(episode / 'episode.mp4'))
    decoded_frames = 0
    while capture.read()[0]: decoded_frames += 1
    capture.release()
    check(arm + ' decoded video', decoded_frames > 1, {'decoded_frames': decoded_frames})
    check(arm + ' environment action and terminal evidence', len(steps) > 1 and decoded_frames > 1, {'recorded_states': len(steps), 'environment_success': steps[-1].get('terminated'), 'truncated': steps[-1].get('truncated')})
    totals = {k: sum(v.get(k, 0) for v in receipts.values()) for k in ['input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens', 'total_tokens']}
    return {'model_requests': len(admitted), 'environment_success': steps[-1].get('terminated'), 'usage': totals, 'images': dict(image_counts)}

def main():
    # Gate is false until every required artifact exists and passes.
    boundary = [json.loads(p.read_text()) for p in (ACCEPT / 'request-boundary-final').glob('*/report.json')]
    check('CLI and SDK hard request boundary', len(boundary) == 6 and all(r['passed'] for r in boundary) and sorted(r['limit'] for r in boundary) == [1, 1, 2, 2, 40, 40], boundary)
    replay = json.loads((ACCEPT / 'fixed-replay-result.json').read_text())['result']
    check('fixed upstream replay', replay['environment_success'] is True and replay['env_steps_total'] > 0, str(ACCEPT / 'fixed-replay-result.json'))
    rng = json.loads((ACCEPT / 'vla-rng/qualification.json').read_text())
    check('real VLA RNG reset', rng['same_seed_equal_at_1e_6'] and rng['different_seed_max_abs_delta'] > 0, str(ACCEPT / 'vla-rng/qualification.json'))
    check('focused software tests', '52 passed' in (ACCEPT / 'focused-tests-final.log').read_text(), str(ACCEPT / 'focused-tests-final.log'))
    # Full tool modules are byte-identical; prompts/guide edits are separately diffed.
    unchanged = {}
    for rel in ['robots/libero/tools.py', 'robots/libero/toolkit.py', 'rpent/memory/tools.py']:
        original, formal = STUDY / 'rpent' / rel, ROOT / 'rpent' / rel
        if original.exists(): unchanged[rel] = original.read_bytes() == formal.read_bytes()
    check('original tool descriptions preserved', all(unchanged.values()) and len(unchanged) >= 2, unchanged)
    sam3_path = ACCEPT / 'sam3-cpu-qualification.json'
    sam3 = json.loads(sam3_path.read_text()) if sam3_path.exists() else {'passed': False, 'requests': []}
    check('real SAM3 CPU text and point inference', sam3['passed'] and len(sam3['requests']) == 3 and '21 passed' in (ACCEPT / 'sam3-tests.log').read_text(), str(ACCEPT / 'sam3-cpu-qualification.json'))
    summaries = {}
    try:
        for arm in ['A', 'B']:
            summaries[arm] = audit_episode(ACCEPT / f'smoke-{arm}-t7-s2-v2', arm)
        cameras = {}
        for name in ['agentview_high.png', 'wrist_high.png']:
            paths = [sorted((ACCEPT / f'smoke-{arm}-t7-s2-v2/episode' / name).glob('*.png'))[0] for arm in ['A', 'B']]
            with Image.open(paths[0]) as left, Image.open(paths[1]) as right:
                cameras[name] = left.size == right.size and ImageChops.difference(left.convert('RGB'), right.convert('RGB')).getbbox() is None
        check('paired initial cameras', all(cameras.values()), cameras)
        b_guides = ACCEPT / 'smoke-B-t7-s2-v2/episode/workspace/guides'
        check('same cleaned guides', all((b_guides / p.name).read_bytes() == p.read_bytes() for p in (ROOT / 'rpent/robots/libero/guides').glob('*.md')), str(b_guides))
        check('intended initial observation difference', summaries['A']['images'].get('initial', 0) == 0 and summaries['B']['images'].get('initial', 0) == 2, {arm: s['images'] for arm, s in summaries.items()})
    except (FileNotFoundError, AssertionError, KeyError) as exc:
        check('complete smoke evidence', False, str(exc))
    passed = all(c['passed'] for c in checks)
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / 'formal_runtime.py', HERE / 'request_guard.py', HERE / 'formal_environment.sh', HERE / 'environment.sh', HERE / 'seeded_vla_server.py', STUDY / 'rlinf-scene-seeded/rlinf/envs/libero/libero_env.py', STUDY / 'pyrua/src/pyrualean/codex-catalog-gpt-6-astra-fallback.json', HERE / 'allocation.json', HERE / 'run_formal_batch.py', HERE / 'start_formal_services.py', ROOT / 'rpent/rpent/robots/components/sam3_server.py']}
    for change in json.loads((ACCEPT / 'prompt-diffs/manifest.json').read_text()):
        path = ROOT / 'rpent' / change['path']
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {'passed': passed, 'checks': checks, 'smoke': summaries, 'source_hashes': sources, 'scope': 'One acceptance pair; only small LIBERO-PRO reproduction authorized, not paper-wide performance equivalence.'}
    (ROOT / 'acceptance-report.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# PyRUA-Lean 配置验收', '', '**总状态：' + ('通过，可启动正式小批次。' if passed else '未通过，禁止启动正式批次。') + '**', '', '| 检查 | 状态 |', '|---|---|']
    lines += ['| ' + c['name'] + ' | ' + ('通过' if c['passed'] else '未通过') + ' |' for c in checks]
    lines += ['', '原始证据及逐项说明见同目录 `acceptance-report.json`；全部提示、指南 diff、请求账本及完整 rollout 均保留。', '', '硬件差异：本机 GPU π0.5、CPU SAM3。请求经本机回环限额器，保留当前账户并转发到官方端点，SSE 传输；自动请求/流重试为 0，技术错误单列。Apps/插件关闭；保留 Codex 自带基础工具。模型标识以服务回执核对，闭源权重无法独立核验。', '', '验收冒烟用于确认协议与管线，不能据此推断成功率或改进收益。']
    (ROOT / '配置验收.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'passed': passed, 'checks': len(checks), 'failed': [c['name'] for c in checks if not c['passed']]}))
    if not passed: raise SystemExit(1)

if __name__ == '__main__': main()
