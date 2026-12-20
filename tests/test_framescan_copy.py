"""frame-scan skips a picture we never edited (a bit-identical stream copy of its source): the film's own flash cuts are
not ours to judge, and asking the user to accept them was a wasted step (example)."""
import contextlib, io, os, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hybridsync.__main__ as M
from hybridsync import brief, framescan, workroot


class FrameScanCopy(unittest.TestCase):
    def run_cli(self, same):
        scanned = []
        with tempfile.TemporaryDirectory() as d:
            f, s = os.path.join(d, 'final.mkv'), os.path.join(d, 'src.mkv')
            argv = ['hybridsync', 'frame-scan', '--file', f, '--video', s, d]
            out = io.StringIO()
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(workroot, 'preflight', lambda *a, **k: None), \
                 mock.patch.object(brief, 'find_for', lambda *a: (None, None)), \
                 mock.patch.object(brief, 'picture_copy_of', lambda *a: 'ab' * 16 if same else None), \
                 mock.patch.object(framescan, 'scan_file', lambda *a: scanned.append(a) or (True, [])), \
                 contextlib.redirect_stdout(out):
                try:
                    M.main()
                except SystemExit:
                    pass
        return scanned, out.getvalue()

    def test_unedited_picture_is_not_scanned(self):
        scanned, text = self.run_cli(True)
        self.assertEqual(scanned, []); self.assertIn('not needed', text)

    def test_edited_picture_is_scanned(self):
        scanned, _ = self.run_cli(False)
        self.assertEqual(len(scanned), 1)


if __name__ == '__main__':
    unittest.main()
