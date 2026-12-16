"""Verify model dependencies, checkpoint inventory and offline CLI prerequisites."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys


IMPORTS = (
    'mcp', 'uvicorn._ansi', 'torch', 'sam3.model.sam3_image_processor',
    'sam3.model_builder', 'openpi.training.config', 'openpi.policies.policy_config',
    'rlinf.envs.libero.utils', 'rlinf.models.embodiment.openpi', 'rpent.robots.components.sam3_server',
    'rpent.robots.components.pi05_vla_server',
    'experiments.pyrua_reproduction.pro2_bridge.model_play',
)


def imports():
    checks = []
    for name in IMPORTS:
        try:
            module = importlib.import_module(name)
            checks.append({'name': name, 'origin': getattr(module, '__file__', None), 'available': True})
        except Exception as exc:
            checks.append({'name': name, 'available': False, 'error': type(exc).__name__, 'detail': str(exc).splitlines()[0]})
    return checks


def inspect():
    modules = imports()
    cli = Path(os.environ['CODEX_BIN'])
    command = subprocess.run([str(cli), '--version'], check=True, capture_output=True, text=True, timeout=15)
    sam = Path(os.environ['SAM3_CHECKPOINT_PATH'])
    pi05 = Path(os.environ['PI05_CHECKPOINT_PATH'])
    pi05_files = [{'path': str(path.relative_to(pi05)), 'bytes': path.stat().st_size}
                  for path in sorted(pi05.rglob('*')) if path.is_file()]
    config = Path(os.environ['LIBERO_CONFIG_PATH']) / 'config.yaml'
    credentials = Path('/tmp/pyrua-execution-codex-home/auth.json')
    return {
        'python': sys.executable, 'modules': modules,
        'cli_version': command.stdout.strip(),
        'sam_checkpoint': {'path': str(sam), 'bytes': sam.stat().st_size},
        'pi05_checkpoint': {'path': str(pi05), 'files': pi05_files},
        'libero_config_present': config.is_file(),
        'independent_cli_auth_present': credentials.is_file(),
        'weights_loaded': False, 'external_requests': 0,
        'offline_runtime_imports_ok': all(check['available'] for check in modules),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        parser.error('Use the offline candidate environment')
    result = inspect()
    with args.output.open('x') as target:
        json.dump(result, target, indent=2, ensure_ascii=False)
    print(json.dumps({
        'cli': result['cli_version'],
        'imports': len(result['modules']),
        'failed_imports': [check for check in result['modules'] if not check['available']],
        'known_checkpoints': len(result['pi05_checkpoint']['files']) + 1,
        'independent_cli_auth_present': result['independent_cli_auth_present'],
    }, ensure_ascii=False))
    if not result['offline_runtime_imports_ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
