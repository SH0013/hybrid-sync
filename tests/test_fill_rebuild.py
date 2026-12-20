"""fill_from_video turned on after synccheck built the tracks: make must rebuild them, and final.md must report what the
tracks have, not what the setting says (Pammal K. Sambandam: 8 s gap stayed silent, final.md said "filled")."""
import json, os, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import make


class FakeProject:
    def __init__(self, d, fill_gaps):
        self.work = d; self.cfg = {'audio': {'fill_gaps': fill_gaps}}

    def w(self, *p):
        return os.path.join(self.work, *p)

    def state(self):
        p = self.w('state.json')
        return json.load(open(p)) if os.path.exists(p) else {}


class FillRebuild(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.d = self.td.name
        json.dump({k: {} for k in ('probe', 'retime', 'synccheck', 'subs')}, open(os.path.join(self.d, 'state.json'), 'w'))
        json.dump({'tracks': []}, open(os.path.join(self.d, 'audio.json'), 'w'))
        self.built(False)

    def tearDown(self):
        self.td.cleanup()

    def built(self, fill):
        json.dump({'segments': [], 'fill': fill, 'tracks_built': True}, open(os.path.join(self.d, 'retime.json'), 'w'))

    def test_stale_when_setting_differs_from_built_tracks(self):
        self.assertTrue(make.fill_stale(FakeProject(self.d, 'video')))
        self.assertFalse(make.fill_stale(FakeProject(self.d, 'none')))
        self.built(True)
        self.assertFalse(make.fill_stale(FakeProject(self.d, 'video')))

    def test_not_stale_before_any_tracks_exist(self):
        os.remove(os.path.join(self.d, 'audio.json'))
        self.assertIsNone(make.built_fill(FakeProject(self.d, 'video')))
        self.assertFalse(make.fill_stale(FakeProject(self.d, 'video')))

    def test_make_rebuilds_a_done_synccheck_when_fill_turned_on(self):
        calls = []

        def runner(stage, sr, *extra):
            calls.append((stage,) + extra)
            if extra == ('--force',): self.built(True)            # synccheck --force rebuilds with the fill
        with mock.patch.object(make, 'Project', lambda sr: FakeProject(self.d, 'video')):
            make.source_stages('src', {}, runner=runner, fill=lambda sr, m: None)
        self.assertEqual(calls, [('synccheck', '--force')])

    def test_make_refuses_when_the_rebuild_still_lacks_the_fill(self):
        with mock.patch.object(make, 'Project', lambda sr: FakeProject(self.d, 'video')):
            with self.assertRaises(SystemExit):
                make.source_stages('src', {}, runner=lambda *a: None, fill=lambda sr, m: None)

    def test_nothing_rerun_when_tracks_match_the_setting(self):
        calls = []
        with mock.patch.object(make, 'Project', lambda sr: FakeProject(self.d, 'none')):
            make.source_stages('src', {}, runner=lambda *a: calls.append(a), fill=lambda sr, m: None)
        self.assertEqual(calls, [])

    def test_changed_codec_rebuilds_and_checks_the_tracks(self):
        calls = []
        sp = FakeProject(self.d, 'none')
        sp.cfg['audio']['codec'] = 'flac'
        with mock.patch.object(make, 'Project', return_value=sp):
            make.source_stages('src', {}, runner=lambda *a: calls.append(a), fill=lambda sr, m: None)
        self.assertEqual(calls, [('retime', 'src', '--force'), ('synccheck', 'src', '--force')])

    def test_report_reads_the_built_tracks_not_the_setting(self):
        src = open(make.__file__, encoding='utf-8').read()
        self.assertNotIn("sp.cfg['audio'].get('fill_gaps') == 'video' else 'silent'", src)
        self.assertIn("if built_fill(sp) else 'silent'", src)


if __name__ == '__main__':
    unittest.main()
