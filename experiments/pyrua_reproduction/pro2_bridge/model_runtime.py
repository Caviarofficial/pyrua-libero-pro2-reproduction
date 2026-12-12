"""Invoke the unchanged reproduction supervisor with an explicit Pro2 host."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

runtime = Path(__file__).resolve().parents[1] / 'v2' / 'runtime.py'
popen = subprocess.Popen


def spawn(command, *args, **kwargs):
    if (isinstance(command, list) and command[1] == str(runtime.with_name('native_vla.py'))
            and os.environ.get('PYRUA_PRO2_MATCHED_VLA_SEED') is not None):
        command = [command[0], str(Path(__file__).with_name('matched_native_vla.py')), *command[2:]]
    if isinstance(command, list) and command[1:4] == ['-m', 'pyrualean', 'play']:
        command = [command[0], '-m', 'experiments.pyrua_reproduction.pro2_bridge.model_play',
                   *command[4:], '--max-episode-steps', os.environ.get('PYRUA_PRO2_MAX_STEPS', '220')]
    return popen(command, *args, **kwargs)


if __name__ == '__main__':
    sys.path.insert(0, str(runtime.parent))
    with patch.object(subprocess, 'Popen', spawn):
        runpy.run_path(str(runtime), run_name='__main__')
