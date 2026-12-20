"""The brief asks only what applies: no frame rate / scan plan for a source whose picture is not used, and no picture
output fields for an audio-only job (example: Blu-ray picture stream-copied, the DVD only aligned the Telugu audio)."""
import os, sys, tempfile, unittest
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import brief

BD = {'video': '1920x1080, r_frame_rate 24000/1001, avg_frame_rate 24000/1001', 'audio': ['eng dts 6ch'], 'subs': 1, 'chapters': 12}
DVD = {'video': '720x480, r_frame_rate 30000/1001, avg_frame_rate 30000/1001', 'audio': ['tel ac3 6ch'], 'subs': 0, 'chapters': 0}
INTERLACED = lambda s: {'lines': ['x'], 'issues': ['whole film: interlaced (needs IVTC)']}
ANSWERED = {'default_language': 'tel', 'keep_video_audio': 'yes', 'fill_other_language': 'no',
            'subtitles': 'from BD', 'chapters': 'from BD'}


def keys(qs):
    return {q.split(':')[0] for q in qs}


class BriefQuestions(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.d = self.td.name
        self.p = patch('hybridsync.workroot.check', lambda x: x); self.p.start()
        self.v = os.path.join(self.d, 'film.bd.mkv'); open(self.v, 'wb').close()
        self.a = os.path.join(self.d, 'film.dvd.mkv'); open(self.a, 'wb').close()
        self.probe = lambda s: BD if s == self.v else DVD

    def tearDown(self):
        self.p.stop(); self.td.cleanup()

    def write(self, **kw):
        p, new = brief.write_template(self.v, [self.a], self.probe, INTERLACED, **kw)
        self.assertTrue(new)
        return brief.load(self.v)

    def test_audio_role_source_asks_no_fps_or_scan_plan(self):
        b = self.write(roles={self.a: 'audio'})
        dvd = b['source'][1]
        self.assertEqual(dvd['role'], 'audio')
        self.assertEqual(dvd['fps_verified'], brief.NA_FPS)
        self.assertNotIn('scan_plan', dvd)                                  # not scanned at all
        qs = brief.open_questions(b)
        self.assertFalse([q for q in qs if 'film.dvd.mkv' in q], qs)
        self.assertTrue(any('film.bd.mkv: fps_verified' in q for q in qs))  # the picture source still is

    def test_answered_role_closes_fps_and_scan_plan(self):
        b = self.write()
        qs = brief.open_questions(b)
        self.assertTrue({'source film.dvd.mkv'} <= keys(qs))
        self.assertTrue(any('film.dvd.mkv: role' in q for q in qs))
        self.assertTrue(any('film.dvd.mkv: fps_verified' in q for q in qs))   # empty role: still asked
        self.assertTrue(any('film.dvd.mkv: scan_plan' in q for q in qs))
        for role in brief.NO_PICTURE_ROLES:
            b['source'][1]['role'] = role
            self.assertFalse([q for q in brief.open_questions(b) if 'film.dvd.mkv' in q], role)
        b['source'][1]['role'] = 'fill'                                     # a fill's picture is used: asked
        self.assertTrue(any('film.dvd.mkv: fps_verified' in q for q in brief.open_questions(b)))

    def test_empty_job_is_an_open_question(self):
        b = self.write()
        self.assertEqual(b['job'], '')
        self.assertIn('job', keys(brief.open_questions(b)))

    def test_audio_only_asks_no_picture_output_fields(self):
        b = self.write(roles={self.a: 'audio'}, job='audio-only')
        o = b['output']
        self.assertEqual(o['fps'], '23.976 (stream copy)')
        self.assertEqual((o['grade'], o['picture'], o['logo_mask']), ('keep', 'keep: stream copy', 'none'))
        self.assertEqual(o['size'], 'same as source (no re-encode)')
        b['source'][0]['fps_verified'] = '23.976'; b['source'][0]['scan_plan'] = 'stream copy: picture untouched'
        qs = brief.open_questions(b)
        self.assertEqual(keys(qs), {f'output.{k}' for k in ANSWERED}, qs)
        b['output'].update(ANSWERED)
        self.assertEqual(brief.open_questions(b), ['confirmed_by_user: show the user the answers and set it to true '
                                                   'only after they approve'])
        b['confirmed_by_user'] = True
        self.assertEqual(brief.open_questions(b), [])
        # answered as audio-only by hand on a template written without it: the five fields are still not asked
        for k in brief.COPY_FIELDS: b['output'][k] = ''
        self.assertEqual(brief.open_questions(b), [])

    def test_re_encode_asks_everything(self):
        b = self.write(job='re-encode')
        qs = keys(brief.open_questions(b))
        for k, _ in brief.OUTPUT_FIELDS:
            self.assertIn(f'output.{k}', qs)
        self.assertEqual(b['output']['fps'], '')
        self.assertNotIn('job', qs)

    def test_audio_only_still_refuses_until_confirmed(self):
        b = self.write(roles={self.a: 'audio'}, job='audio-only')
        with self.assertRaises(SystemExit) as e: brief.require(self.v, 'make')
        msg = str(e.exception)
        for k in ANSWERED: self.assertIn(f'output.{k}', msg)
        self.assertIn('fps_verified', msg)                                  # the picture source's own rate
        for k in brief.COPY_FIELDS: self.assertNotIn(f'output.{k}:', msg)

    def test_output_standard_with_audio_only_brief(self):
        clean = [round(i * 1001 / 24000, 3) for i in range(2000)]
        facts = lambda f: ({'r_frame_rate': '24000/1001'}, clean, 1, 12)
        b = {'job': 'audio-only', 'output': {'fps': '23.976 (stream copy)', 'subtitles': 'x', 'chapters': 'x'}}
        ok, lines = brief.output_standard('x', b, facts); self.assertTrue(ok, lines)
        b['output']['fps'] = ''                                             # not written: the stream's own rate
        ok, lines = brief.output_standard('x', b, facts); self.assertTrue(ok, lines)
        self.assertTrue(any('audio-only' in l for l in lines), lines)


if __name__ == '__main__':
    unittest.main()
