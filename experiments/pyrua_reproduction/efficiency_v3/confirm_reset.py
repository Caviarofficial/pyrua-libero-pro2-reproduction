"""Verify registered initial states at the formal confirmation HTTP entry."""
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit


def main():
    from libero_remote import RemoteLiberoEnv

    url, plan, out = sys.argv[1:]
    target = urlsplit(url)
    if target.scheme != 'http' or target.hostname != '127.0.0.1':
        raise ValueError('Reset checks must use the isolated local server')
    jobs = json.loads(Path(plan).read_text())['jobs']
    first = jobs[0]['slot']['slot']
    rows = {job['slot']['slot']: job['slot'] for job in jobs
            if job['slot']['slot'] == first or job['slot']['variant'] not in {'BASE', 'D07', 'D10'}}
    results = []
    for row in rows.values():
        started = time.monotonic()
        with RemoteLiberoEnv(url, timeout=125) as remote:
            saved = {}
            handle = remote._transport._handle

            def observed(reply):
                value = handle(reply)
                saved.update(value.get('environment_reproducibility') or {})
                return value

            remote._transport._handle = observed
            obs, _ = remote.reset(
                suite=row['suite'], task_id=int(row['task_id']), seed=int(row['seed']),
                init_state_id=int(row['init_state_id']), variant=row['variant'],
                max_steps=int(row['max_steps']), control_mode='relative',
                camera_height=1024, camera_width=1024,
            )
            if (saved.get('initial_state_fingerprint') != row['initial']
                    or saved.get('perturbation_plan_fingerprint') != row['plan']):
                raise ValueError(f"Reset differs from the official slot {row['slot']}")
            shapes = {}
            for camera in ('agentview', 'robot0_eye_in_hand'):
                for prefix, size in ((camera, 1024), (camera + '_policy', 256)):
                    image, depth = obs[prefix + '_image'], obs[prefix + '_depth']
                    calibration = obs[prefix + '_calibration_depth']
                    if image.shape != (size, size, 3) or depth.shape[:2] != (size, size) or calibration.shape != (29,):
                        raise ValueError(f"Invalid RGB-D or calibration for {prefix} at {row['slot']}")
                    shapes[prefix] = list(image.shape)
            results.append({'slot': row['slot'], 'initial_matches': True, 'plan_matches': True,
                            'camera_shapes': shapes, 'reset_wall_s': time.monotonic() - started})
            print(f"Official reset verified for {row['slot']}", flush=True)
    with Path(out).open('x') as stream:
        json.dump(results, stream, indent=2)


if __name__ == '__main__':
    main()
