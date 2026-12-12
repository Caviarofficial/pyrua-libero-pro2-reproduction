"""Decode completed episode videos and compare B's recorded-frame ledger."""
import hashlib
import json
import os
from pathlib import Path

import cv2

root = Path(os.environ['PYRUA_STUDY_ROOT'])
rows = json.loads((root / 'development-summary.json').read_text())
reports = []
for row in rows:
    if row['status'] != 'finished':
        continue
    episode = Path(row['episode'])
    video = episode / 'episode.mp4'
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'Cannot open completed episode video: {video}')
    advertised = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    decoded = 0
    frame_shape = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded += 1
        frame_shape = list(frame.shape)
    capture.release()
    if not decoded or decoded != advertised:
        raise ValueError(f'Incomplete decoded video: {video}: {decoded}/{advertised}')
    expected = None
    if row['arm'] == 'B':
        expected = json.loads((episode / 'result.json').read_text())['env_steps']
        if decoded != expected:
            raise ValueError(f'Video differs from B recorded-frame ledger: {episode.name}')
    reports.append({'episode': str(episode), 'arm': row['arm'],
                    'decoded_frames': decoded, 'container_frames': advertised,
                    'frame_shape': frame_shape, 'fps': fps,
                    'sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                    'b_ledger_recorded_frames': expected,
                    'scope': 'Recorded observations, not an independent simulator timestep counter. Native steps_used is an iteration count.'})
(root / 'development-video-audit.json').write_text(json.dumps(reports, indent=2) + '\n')
print(json.dumps({'decoded_episode_videos': len(reports),
                  'verified_b_frame_ledgers': sum(r['arm'] == 'B' for r in reports)}))
