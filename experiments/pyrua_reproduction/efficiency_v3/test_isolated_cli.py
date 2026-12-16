from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .isolated_cli import VIRTUAL, mount_args


class IsolatedPathTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('bwrap'), 'bubblewrap unavailable')
    def test_separate_files_at_identical_virtual_paths(self):
        with TemporaryDirectory() as root:
            runtime = Path(root) / 'runtime/node_modules/.bin'
            runtime.mkdir(parents=True)
            cli = runtime / 'codex'
            cli.touch()
            tools = Path(root) / 'node-runtime/bin'
            tools.mkdir(parents=True)
            node = tools / 'node'
            node.touch()
            entries = []
            for tag in ('first', 'second'):
                episode = Path(root) / tag
                workspace = episode / 'workspace'
                workspace.mkdir(parents=True)
                home = episode / 'home'
                home.mkdir()
                image = episode / 'card' / 'initial.png'
                image.parent.mkdir()
                image.write_text(tag)
                (workspace / 'own.txt').write_text(tag)
                (home / 'session.txt').write_text(tag)
                entries.append((episode, workspace, home, image))
            for index, (episode, workspace, home, image) in enumerate(entries):
                other = entries[1 - index][0]
                with patch('experiments.pyrua_reproduction.efficiency_v3.isolated_cli.CLI', cli), patch(
                    'experiments.pyrua_reproduction.efficiency_v3.isolated_cli.NODE', node,
                ):
                    mounts, argv = mount_args(
                        ['exec', '-C', str(workspace), '-i', str(image)], home,
                        {'cwd': str(workspace), 'writable': [str(workspace)], 'read_only': []},
                    )
                self.assertEqual(argv[2], str(VIRTUAL / 'workspace'))
                self.assertEqual(argv[4], str(VIRTUAL / 'image-1.png'))
                command = [
                    'bwrap', '--die-with-parent', '--unshare-pid', '--ro-bind', '/', '/',
                    '--tmpfs', '/tmp', '--tmpfs', '/home', '--tmpfs', '/media', '--proc', '/proc',
                    '--dev', '/dev', *mounts, '--chdir', argv[2], '--', '/usr/bin/python3', '-c',
                    'from pathlib import Path; import sys; '
                    'assert not Path(sys.argv[1]).exists(); '
                    'assert Path("own.txt").read_text() == sys.argv[2]; '
                    'assert Path(sys.argv[3]).read_text() == sys.argv[2]; '
                    'assert Path(sys.argv[4]).read_text() == sys.argv[2]',
                    str(other), episode.name, argv[4], str(VIRTUAL / 'codex/session.txt'),
                ]
                subprocess.run(command, check=True, capture_output=True, timeout=10)

    def test_rejects_unowned_picture(self):
        with TemporaryDirectory() as root:
            outer = Path(root)
            home = outer / 'home'
            home.mkdir()
            workspace = outer / 'episode' / 'workspace'
            workspace.mkdir(parents=True)
            image = outer / 'outside.png'
            image.touch()
            with self.assertRaises(ValueError):
                mount_args(['exec', '-i', str(image)], home,
                           {'cwd': str(workspace), 'writable': [str(workspace)], 'read_only': []})


if __name__ == '__main__':
    unittest.main()
