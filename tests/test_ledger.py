"""Decision record and QA verdicts bound to the checked file. Run: python -m unittest discover tests"""
import os, sys, tempfile, unittest
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import ledger


class _Dir(unittest.TestCase):
    """A scratch 'video folder'. The work-folder rule refuses the system temp, so it is switched off here only."""
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.d = self.td.name
        self.p = patch('hybridsync.workroot.check', lambda x: x); self.p.start()

    def tearDown(self):
        self.p.stop(); self.td.cleanup()

    def file(self, name, data):
        path = os.path.join(self.d, name)
        with open(path, 'wb') as f: f.write(data)
        return path


class Decisions(_Dir):
    def test_claims_need_evidence(self):
        v = self.file('film.mkv', b'x')
        for kind in ('confirmed', 'rejected'):
            with self.assertRaises(SystemExit): ledger.add_decision(v, kind, 'DVD is 23.976 fps')
        e = ledger.add_decision(v, 'unverified', 'Hindi dub re-cut in reel 3')
        self.assertEqual(e['id'], 1)

    def test_supersede_hides_old_entry(self):
        v = self.file('film.mkv', b'x')
        a = ledger.add_decision(v, 'unverified', 'DVD is 23.976 fps')
        b = ledger.add_decision(v, 'confirmed', 'DVD is 25 fps PAL', 'ffprobe r_frame_rate=25/1', [a['id']])
        live = ledger.active(ledger.load_decisions(v)['entries'])
        self.assertEqual([e['id'] for e in live], [b['id']])
        text = '\n'.join(ledger.format_decisions(v))
        self.assertIn('25 fps PAL', text); self.assertNotIn('23.976', text)
        with self.assertRaises(SystemExit): ledger.add_decision(v, 'unverified', 'x', supersedes=[99])

    def test_record_is_per_video(self):
        v1, v2 = self.file('a.mkv', b'x'), self.file('b.mkv', b'y')
        ledger.add_decision(v1, 'rejected', 'ratio 0.96', 'shot map residuals > 2 frames')
        self.assertEqual(ledger.format_decisions(v2), [])


class Verdicts(_Dir):
    def test_pass_binds_to_bytes_and_survives_rename(self):
        f = self.file('Film (2004) [1080p].mkv', os.urandom(1000))
        self.assertFalse(ledger.deliver_check(f)[0])                       # never checked
        ledger.record_verdict(f, True, 'audio QA gate')
        self.assertFalse(ledger.deliver_check(f)[0])                       # audio alone is not enough
        ledger.record_verdict(f, True, 'frame scan', kind='frames')
        self.assertTrue(ledger.deliver_check(f)[0])
        g =os.path.join(self.d, 'Film (2004) [1080p NF WEB-DL].mkv'); os.replace(f, g)
        ok, msg = ledger.deliver_check(g)
        self.assertTrue(ok); self.assertIn('renamed', msg)

    def test_change_after_qa_refused(self):
        f = self.file('film.mkv', os.urandom(1000))
        ledger.record_verdict(f, True, 'audio QA gate')
        with open(f, 'r+b') as h: h.write(b'\0' * 16)                      # a re-mux rewrites the header
        ok, msg = ledger.deliver_check(f)
        self.assertFalse(ok); self.assertIn('changed after', msg)

    def test_newest_verdict_wins(self):
        f = self.file('film.mkv', os.urandom(1000))
        ledger.record_verdict(f, True, 'frame scan', kind='frames')
        ledger.record_verdict(f, True, 'audio QA gate')
        ledger.record_verdict(f, False, 'audio-qa track a:1')
        self.assertFalse(ledger.deliver_check(f)[0])
        ledger.record_verdict(f, True, 'audio QA gate')
        self.assertTrue(ledger.deliver_check(f)[0])

    def test_failed_frame_scan_refuses(self):
        f = self.file('film.mkv', os.urandom(1000))
        ledger.record_verdict(f, True, 'audio QA gate')
        ledger.record_verdict(f, False, 'frame scan', kind='frames')
        ok, msg = ledger.deliver_check(f)
        self.assertFalse(ok); self.assertIn('frames check', msg)

    def test_large_file_tail_change_detected(self):
        f = self.file('film.mkv', os.urandom(ledger.CHUNK * 3))
        ledger.record_verdict(f, True, 'audio QA gate')
        with open(f, 'r+b') as h: h.seek(-10, 2); h.write(b'\1' * 10)
        self.assertFalse(ledger.deliver_check(f)[0])


if __name__ == '__main__':
    unittest.main()
