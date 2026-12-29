"""Native regression checks. Run directly with Python and a C compiler."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StreamerShots(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc'), 'requires cc')
    def test_projectile_projection(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / 'shots'
            root = Path(__file__).resolve().parents[1]
            subprocess.run(['cc', '-O3', '-ffast-math', '-I', 'native',
                            'tests/streamer_shots.c', '-lm', '-o', str(exe)],
                           cwd=root, check=True)
            subprocess.run([str(exe)], cwd=folder, check=True)


if __name__ == '__main__':
    unittest.main()
