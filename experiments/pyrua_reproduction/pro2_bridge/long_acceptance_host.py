"""Verify sampled Long frames through the frozen PyRUA state and geometry tools."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .perturbation_host_check import read_side


def main(path):
    record = json.loads(path.read_text())
    checks = record['checks']
    with TemporaryDirectory(prefix='pyrua-long-host-') as temporary:
        samples = {
            case: {f['step']: f['cameras'] for f in read_side(
                path.with_suffix('.npz'), case, record['samples'], Path(temporary) / case)}
            for case in ('BASE', 'D07', 'D10')
        }
    first_moved = checks['D07']['trigger_step'] + 1
    start = checks['D10']['trigger_step']
    resume = checks['D10']['resume_frame']
    for name, base_camera in samples['BASE'][first_moved].items():
        moved_camera = samples['D07'][first_moved][name]
        assert all(moved_camera[k] != base_camera[k] for k in ('rgb', 'depth', 'world', 'samples')), name
        frozen = samples['D10'][start][name]
        for step in (start + 1, resume - 1):
            assert samples['D10'][step][name] == frozen, (step, name)
        assert samples['D10'][resume][name] == samples['BASE'][resume][name], (resume, name)
    measurements = [value['error_m'] for run in samples.values() for frame in run.values()
                    for camera in frame.values() for value in camera['samples']]
    report = dict(passed=True, projection_samples=len(measurements),
                  max_projection_error_m=max(measurements), frames=samples)
    path.with_name(path.stem + '-host.json').write_text(json.dumps(report,indent=2) + '\n')
    print(path.stem, len(measurements), max(measurements), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', type=Path)
    main(parser.parse_args().trace)
