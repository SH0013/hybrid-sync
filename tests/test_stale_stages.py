"""Re-running a stage makes later stages stale, but only those it can change: subtitles never change the picture."""
import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync.config import Project


def fake(d):
    p = Project.__new__(Project)
    p.work = d; p.cfg = {'output': {'mode': 'uncut'}}
    return p


class Stale(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.p = fake(self.td.name)
        json.dump({k: {} for k in ('timeline', 'match', 'audio', 'subs', 'video', 'mux', 'qa', 'video_fast', 'mux_fast',
                                   'qa_fast', 'fast_check_approved')}, open(self.p.w('state.json'), 'w'))

    def tearDown(self):
        self.td.cleanup()

    def test_subs_rerun_keeps_the_renders(self):            # Example: re-timed subs threw away the approved render
        self.p.mark('subs')
        st = self.p.state()
        self.assertIn('video', st); self.assertIn('video_fast', st); self.assertIn('fast_check_approved', st)
        self.assertNotIn('mux', st); self.assertNotIn('mux_fast', st)

    def test_timeline_rerun_makes_the_renders_stale(self):
        self.p.mark('timeline')
        st = self.p.state()
        for k in ('match', 'video', 'video_fast', 'mux', 'mux_fast'):
            self.assertNotIn(k, st)

    def test_fast_check_refuses_before_rendering(self):     # Example: mux refused only after a full fast render
        from hybridsync.framescan import FAST_CHECK_NEEDS
        self.p.mark('timeline')
        with self.assertRaises(SystemExit) as e:
            self.p.need(*FAST_CHECK_NEEDS)
        for k in ('match', 'audio', 'subs'):
            self.assertIn(k, str(e.exception))


if __name__ == '__main__':
    unittest.main()
