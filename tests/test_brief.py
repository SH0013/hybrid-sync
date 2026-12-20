"""Up-front brief (all doubts before a long job) and the output standard of deliver-check."""
import os, re, sys, tempfile, unittest
from fractions import Fraction
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import brief

FAKE = {'video': '720x576, r_frame_rate 25/1, avg_frame_rate 25/1', 'audio': ['tel ac3 6ch'], 'subs': 0, 'chapters': 0}
CLEAN = lambda s: {'lines': ['no issues'], 'issues': []}
_wt = brief.write_template
brief.write_template = lambda v, o=(), probe_fn=brief.probe, scan_fn=CLEAN, **kw: _wt(v, o, probe_fn, scan_fn, **kw)


class _Dir(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.d = self.td.name
        self.p = patch('hybridsync.workroot.check', lambda x: x); self.p.start()
        self.v = os.path.join(self.d, 'film.mkv'); open(self.v, 'wb').close()
        self.a = os.path.join(self.d, 'dvd.mkv'); open(self.a, 'wb').close()

    def tearDown(self):
        self.p.stop(); self.td.cleanup()

    def fill(self, confirmed=True):
        p, _ = brief.write_template(self.v, [self.a], probe_fn=lambda s: FAKE)
        txt = open(p, encoding='utf-8').read()
        txt = txt.replace('role = ""', 'role = "audio"').replace('fps_verified = ""', 'fps_verified = "25 (PAL)"')
        txt = re.sub(r'^(\w+) = ""', lambda m: f'{m.group(1)} = "{"23.976" if m.group(1) == "fps" else "x"}"', txt, flags=re.M)
        if confirmed: txt = txt.replace('confirmed_by_user = false', 'confirmed_by_user = true')
        open(p, 'w', encoding='utf-8').write(txt)


class Brief(_Dir):
    def test_no_brief_refuses(self):
        with self.assertRaises(SystemExit) as e: brief.require(self.v, 'make')
        self.assertIn('brief --video', str(e.exception))
        self.assertFalse(os.path.exists(os.path.join(self.d, 'hybridsync_work')), 'a refusal created files')

    def test_lists_every_open_question_at_once(self):
        brief.write_template(self.v, [self.a], probe_fn=lambda s: FAKE)
        qs = brief.open_questions(brief.load(self.v))
        for k, _ in brief.OUTPUT_FIELDS:
            self.assertTrue(any(q.startswith(f'output.{k}:') for q in qs), k)
        self.assertEqual(sum('fps_verified' in q for q in qs), 2)          # every source's true rate
        self.assertTrue(any('dvd.mkv: role' in q for q in qs))
        with self.assertRaises(SystemExit): brief.require(self.v, 'make')

    def test_answered_but_not_confirmed_refuses(self):
        self.fill(confirmed=False)
        self.assertEqual(len(brief.open_questions(brief.load(self.v))), 1)
        with self.assertRaises(SystemExit): brief.require(self.v, 'run')
        self.fill()

    def test_complete_brief_passes(self):
        self.fill()
        brief.require(self.v, 'make')
        self.assertEqual(brief.parse_fps(brief.load(self.v)['output']['fps']), Fraction(24000, 1001))

    def test_template_never_overwritten(self):
        self.fill()
        _, new = brief.write_template(self.v, [self.a], probe_fn=lambda s: FAKE)
        self.assertFalse(new); brief.require(self.v, 'make')

    def test_scan_issue_needs_a_plan(self):
        bad = lambda s: {'lines': ['x'], 'issues': ['0:12:00-0:31:00: 25/24 drop pattern']}
        _wt(self.v, [], lambda s: FAKE, bad)
        qs = brief.open_questions(brief.load(self.v))
        self.assertTrue(any('scan_plan' in q and '25/24' in q for q in qs), qs)

    def test_parse_fps(self):
        self.assertEqual(brief.parse_fps('23.976'), Fraction(24000, 1001))
        self.assertEqual(brief.parse_fps('24000/1001'), Fraction(24000, 1001))
        self.assertEqual(brief.parse_fps('25 (PAL speed-up of 24)'), 25)
        self.assertIsNone(brief.parse_fps('n/a')); self.assertIsNone(brief.parse_fps(''))


class OutputStandard(unittest.TestCase):
    B = {'output': {'fps': '23.976', 'subtitles': 'from DVD', 'chapters': 'from WEB'}}

    def facts(self, pts, rate='24000/1001', subs=1, chap=8):
        return lambda f: ({'r_frame_rate': rate}, pts, subs, chap)

    def clean(self, n=2000, fps=24000 / 1001):
        return [round(i / fps, 3) for i in range(n)]                       # mkv ms timestamps

    def test_clean_file_passes(self):
        ok, lines = brief.output_standard('x', self.B, self.facts(self.clean()))
        self.assertTrue(ok, lines)

    def test_repeated_and_dropped_frames_fail(self):
        pts = self.clean(); del pts[500]                                   # a dropped frame
        ok, _ = brief.output_standard('x', self.B, self.facts(pts)); self.assertFalse(ok)
        pts = self.clean(); pts[700] = pts[699]                            # a repeated timestamp
        ok, _ = brief.output_standard('x', self.B, self.facts(pts)); self.assertFalse(ok)

    def test_mixed_rate_section_fails(self):
        pts = self.clean(1000) + [self.clean(1000)[-1] + (i + 1) / 25 for i in range(500)]    # a 25 fps piece
        ok, _ = brief.output_standard('x', self.B, self.facts(pts)); self.assertFalse(ok)

    def test_wrong_rate_fails(self):
        ok, _ = brief.output_standard('x', self.B, self.facts(self.clean(fps=25), rate='25/1')); self.assertFalse(ok)

    def test_subs_and_chapters_required_unless_accepted(self):
        ok, _ = brief.output_standard('x', self.B, self.facts(self.clean(), subs=0)); self.assertFalse(ok)
        ok, _ = brief.output_standard('x', self.B, self.facts(self.clean(), chap=0)); self.assertFalse(ok)
        acc = {'output': {'fps': '23.976', 'subtitles': 'none - user accepted', 'chapters': 'None - user accepted'}}
        ok, _ = brief.output_standard('x', acc, self.facts(self.clean(), subs=0, chap=0)); self.assertTrue(ok)

    def test_stream_copied_picture_judged_against_its_source(self):
        # Example: the WEB's own 51 ms timestamp step failed a file whose picture was a bit-identical stream copy
        src = self.clean(); src = src[:900] + [t + 0.011 for t in src[900:]]
        ok, _ = brief.output_standard('x', self.B, self.facts(src)); self.assertFalse(ok)          # alone: still a FAIL
        fin = [round(t + 0.007, 3) for t in src]                                                   # muxed with another start
        ok, lines = brief.output_standard('x', self.B, self.facts(fin), src_pts=src)
        self.assertTrue(ok, lines); self.assertTrue(any('picture source too' in l for l in lines))
        fin2 = list(fin); del fin2[1500]                                                           # a drop the source lacks
        ok, lines = brief.output_standard('x', self.B, self.facts(fin2), src_pts=src)
        self.assertFalse(ok, lines)

    def test_picture_copy_detection(self):
        b = {'source': [{'path': 'a.mkv', 'role': 'audio'}, {'path': 'v.mkv', 'role': 'picture'}]}
        self.assertEqual(brief.picture_source(b), 'v.mkv')
        self.assertIsNone(brief.picture_source({'source': [{'path': 'a.mkv', 'role': 'audio'}]}))
        with tempfile.TemporaryDirectory() as d:
            f, s = os.path.join(d, 'f.mkv'), os.path.join(d, 's.mkv')
            for p in (f, s): open(p, 'wb').close()
            same = {f: 'ab' * 16, s: 'ab' * 16}
            self.assertEqual(brief.picture_copy_of(f, s, same.get), 'ab' * 16)
            diff = {f: 'ab' * 16, s: 'cd' * 16}
            self.assertIsNone(brief.picture_copy_of(f, s, diff.get))
            self.assertIsNone(brief.picture_copy_of(f, os.path.join(d, 'missing.mkv'), same.get))
            self.assertIsNone(brief.picture_copy_of(f, s, {f: None, s: None}.get))

    def test_no_brief_strict_defaults(self):
        ok, _ = brief.output_standard('x', None, self.facts(self.clean(), subs=0)); self.assertFalse(ok)
        ok, _ = brief.output_standard('x', None, self.facts(self.clean())); self.assertTrue(ok)


if __name__ == '__main__':
    unittest.main()
