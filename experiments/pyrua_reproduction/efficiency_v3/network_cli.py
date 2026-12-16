#!/usr/bin/python3
"""Expose the system resolver file to the otherwise frozen CLI wrapper."""
import json
import os
from pathlib import Path
import sys


def main():
    wrapper = Path(__file__).resolve().parents[1] / 'v2/isolated_codex.py'
    if sys.argv[1:] not in (['--version'], ['-V']):
        resolver = Path('/etc/resolv.conf').resolve()
        if resolver.is_relative_to('/run') and resolver.is_file():
            spec_path = Path(os.environ['CODEX_HOME']) / 'isolation.json'
            spec = json.loads(spec_path.read_text())
            if str(resolver) not in spec['read_only']:
                spec['read_only'].append(str(resolver))
                spec_path.write_text(json.dumps(spec) + '\n')
    os.execv(str(wrapper), [str(wrapper), *sys.argv[1:]])


if __name__ == '__main__':
    main()
