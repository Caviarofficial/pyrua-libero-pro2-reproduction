"""Real-checkpoint regression for both CPU SAM3 prompt routes over HTTP."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

p = argparse.ArgumentParser()
p.add_argument('--image', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
assert not a.out.exists()
client = Sam3Client(HttpRpcClient('http://127.0.0.1:19786'))
raw = a.image.read_bytes()
records = []
for prompt in [{'point': [476, 781]}, {'text_prompt': 'the black bowl'}, {'point': [476, 781]}]:
    started = time.monotonic()
    result = client.segment(raw, min_score=0.0, **prompt)
    assert result.found and result.mask is not None and result.mask.any()
    records.append({'prompt': prompt, 'score': result.score, 'mask_shape': result.mask_shape, 'mask_area': int(np.count_nonzero(result.mask)), 'mask_sha256': hashlib.sha256(result.mask.tobytes()).hexdigest(), 'elapsed_s': time.monotonic() - started})
report = {'passed': records[0]['mask_sha256'] == records[2]['mask_sha256'], 'image_sha256': hashlib.sha256(raw).hexdigest(), 'image': str(a.image), 'requests': records, 'scope': 'Both real CPU inference routes and cached-image point repeatability; not GPU numerical equivalence.'}
a.out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
if not report['passed']: raise SystemExit(1)
