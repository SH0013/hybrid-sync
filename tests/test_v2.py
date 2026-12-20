"""Editorial decisions and real multi-stream conform on a known sample grid."""
import json
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from hybridsync import evidence, listening, make, v2
from hybridsync.pcm import SR


def feed(n, lang='tam', segments=None, ch=2, path='input'):
    track = dict(aindex=0, channels=ch, layout='stereo' if ch == 2 else '5.1', codec='pcm_s16le',
                 bitrate=1536000, language=lang)
    timing = dict(segments=segments or [(0, 8, 0)], total=8, ratio=1., pitch=1.)
    return v2.Feed(n, dict(path=path, audio=[track], kind='audio_only'), track, lang, timing)


class Decisions(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(v2.groups(dict(audio=list('abcd'), donor_groups=[[1, 3], [2, 3]])), [[1, 3], [2, 3], [4]])
        for g in ([[0]], [[1, 1]], [[1, 2], [1]], [[3]], [['1']], [[True]], [1], [[]]):
            with self.assertRaises(SystemExit):
                v2.groups(dict(audio=['a', 'b'], donor_groups=g))

    def test_languages(self):
        for tag in ('ta-IN', 'TAM', 'Tamil'):
            self.assertEqual(v2.language(tag), 'tam')
        self.assertEqual(v2.language('te'), 'tel')
        for tag in ('und', '', 'mul', 'zxx', None):
            self.assertFalse(v2.language(tag))
        commentary = feed(5)
        commentary.track['title'] = 'Director commentary'
        self.assertFalse(v2.candidates([feed(2, 'tel'), feed(3, ''), feed(4, ch=6), commentary], feed(1)))
        self.assertFalse(v2.candidates([feed(0, '')], feed(1, '')))

    def test_priority_and_partial_coverage(self):
        p = feed(1, segments=[(0, 2, 0), (5, 8, -3)])
        donors = [feed(2, 'tel'), feed(3, segments=[(0, 3, 0), (4, 8, -1)]), feed(4), feed(0)]
        got = v2.routes(p, donors, 8, lambda *a: 'verified')
        self.assertEqual([(a/SR, b/SR, f.number) for a, b, f, *_ in got],
                         [(0, 2, 1), (2, 3, 3), (3, 4, 4), (4, 5, 3), (5, 8, 1)])
        self.assertIsNone(v2.routes(p, donors, 8, lambda *a: False)[1][2])
        self.assertEqual(v2.routes(p, donors, 8, lambda f, *a: f.number == 0)[1][2].number, 0)

    def test_cannot_replace_intact_audio(self):
        check = Mock()
        plan = v2.routes(feed(1), [feed(2)], 8, check)
        check.assert_not_called()
        self.assertEqual(len(plan), 1)

    def test_offsets_and_pitch(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=12000)
        hit = evidence.lag(x[1680:9680], x[:11200], 1600)
        self.assertAlmostEqual(hit[0], .01)
        self.assertIsNone(evidence.lag(np.zeros(8000), x, 2000))
        self.assertEqual(evidence.choose_pitch([(0, .96, .99), (20, .96, .95)], 1), .96)
        self.assertIsNone(evidence.choose_pitch([(0, .96, .99), (20, 1, .95)], 1))
        votes = [('picture', .01, .93), ('fronts-wave', .01, .9), ('bass-wave', .15, .8)]
        self.assertEqual(evidence.solve([(0, votes), (5, votes)]), [.01, .01])

    def test_cepstral_trajectory_and_offline_model_validation(self):
        t = np.arange(16000)/8000
        x = np.sin(2*np.pi*(110*t + 550*t*t))
        self.assertLess(listening.speech_distance(x, x), 1e-6)
        self.assertGreater(listening.speech_distance(x, x[::-1]), .5)
        self.assertIsNone(listening.speech_distance(x, np.zeros_like(x)))
        with self.assertRaisesRegex(SystemExit, 'local'):
            listening.transcribe('this-is-not-a-model', [x], 'tam')

    def test_language_override_for_reference_check(self):
        v = dict(audio=[dict(language='tel', aindex=0), dict(language='eng', aindex=1)])
        self.assertEqual(v2.rt.reference_index(v, 'ta', ['', 'tam']), 1)
        self.assertEqual(v2.rt.reference_index(v, 'mal'), 0)

    def test_reject_reused_source_ranges_even_when_not_adjacent(self):
        rows = [dict(start=i*SR, end=(i+1)*SR, source_start=0., source_end=1.,
                     file=p, stream=0, rate=1.) for i, p in enumerate(['p', 'q', 'p'])]
        with self.assertRaisesRegex(SystemExit, 'repeated'):
            v2.continuity.audit_timeline(rows, 3*SR)

    def test_only_same_language_supports_voice(self):
        x = np.random.default_rng(4).normal(size=(24000, 4))
        votes = evidence.observe(None, {'kind': 'audio_only'}, (x, 0.), (x, 0.), 1., 0., .5, 2., False)
        self.assertTrue(any(name.startswith('fronts') for name, _, _ in votes))
        self.assertFalse(any(name.startswith('voice') for name, _, _ in votes))

    def test_intentional_word_repeat(self):
        line = [('amma', 0., .5), ('amma', .7, 1.)]
        self.assertEqual(listening.word_diff(line, line), [])
        self.assertEqual(listening.word_diff(line[:1], line)[0]['change'], 'insert')

    def test_restore_verified_drift_only(self):
        src = feed(1, segments=[(0, 10, 0), (10, 20, .1)])
        ramp = dict(first=0, last=1, start=1, end=19, residual_ms=5, shift=0, tempo=1+.1/18)
        primary = v2.restore_drift(src, dict(ramps=[ramp]))
        plan = v2.routes(primary, [], 20, None)
        self.assertEqual([p[0]//SR for p in plan], [0, 1, 19])
        with self.assertRaises(SystemExit):
            v2.restore_drift(src, dict(ramps=[dict(ramp, tempo=1.1)]))

    def test_classic_default_and_v2_settings(self):
        with tempfile.TemporaryDirectory() as d:
            make.create(d, 'v', ['a', 'b'], 'title', '2009')
            self.assertEqual(make.load(d)['engine'], 'classic')
        with tempfile.TemporaryDirectory() as d:
            make.create(d, 'v', ['a', 'b'], 'title', '2009', engine='v2', donor_groups=[[1, 2]])
            self.assertEqual(v2.groups(make.load(d)), [[1, 2]])
            p = Path(d)/'project.toml'
            p.write_text(p.read_text().replace('fill_from_video = false', 'fill_from_video = true'))
            with self.assertRaises(SystemExit):
                make.load(d)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class Conform(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        signal = np.random.default_rng(1).integers(-4000, 4000, (8*SR, 2), dtype='<i2')
        self.signal = signal
        for name, data in [('ta', signal), ('te', -signal), ('dvd', np.vstack([signal[:3*SR], signal[5*SR:]]))]:
            with wave.open(str(self.d/(name+'.wav')), 'wb') as w:
                w.setparams((2, 2, SR, 0, 'NONE', ''))
                w.writeframes(data.tobytes())
        self.primary = feed(1, segments=[(0, 3, 0), (3, 5, None), (5, 8, -2)], path=str(self.d/'dvd.wav'))
        self.video = dict(path=str(self.d/'target.mka'), duration=8, audio=[
            dict(self.primary.track, language='tel'), dict(self.primary.track, language='tam', aindex=1)])
        subprocess.run(['ffmpeg', '-v', 'error', '-i', self.d/'te.wav', '-i', self.d/'ta.wav',
                        '-map', '0:a', '-map', '1:a', '-c', 'copy', self.video['path']], check=True)
        self.targets = v2.video_feeds({}, self.video)
        self.sp = Mock(cfg={'audio': {'keep': 'all', 'codec': 'copy'}})
        self.sp.w.side_effect = lambda n: str(self.d/n)
        path = str(self.d/'first.wav')
        (self.d/'audio.json').write_text(json.dumps({'tracks': [dict(file=path, channels=2)]}))
        Path(path+'.seams.json').write_text('{}')

    def build(self, donors, targets):
        with ExitStack() as stack:
            bank = evidence.Bank(stack, self.d)
            with patch.object(v2.rt, '_thumbs', return_value=(np.eye(6), np.ones(6)*5)):
                return v2.compile_track(self.sp, self.primary, 0, donors, targets, self.video,
                                        bank, {}, self.d)

    def test_fill_from_second_video_stream(self):
        track = self.build(self.targets, self.targets)
        self.assertEqual(track['language'], 'tam')
        info = v2.read(self.d/'v2_s1_a0.json')
        self.assertEqual([r['source'] for r in info['timeline']], [1, 0, 1])
        self.assertEqual(info['timeline'][1]['stream'], 1)
        self.assertTrue((self.d/'v2_s1_a0.html').is_file())
        self.assertIn('true_peak_dbtp', info['quality'][-1])
        output = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', track['file'], '-f', 's16le', '-'])
        x = np.frombuffer(output, '<i2').reshape(-1, 2)
        self.assertEqual(x.shape, self.signal.shape)
        for a, b in [(1, 2), (3.1, 4.9), (6, 7)]:
            part = slice(round(a*SR), round(b*SR))
            np.testing.assert_array_equal(x[part], self.signal[part])

    def test_actual_donor_before_target(self):
        alt = feed(2, path=str(self.d/'ta.wav'))
        self.build([alt]+self.targets, self.targets)
        info = v2.read(self.d/'v2_s1_a0.json')
        self.assertEqual(info['timeline'][1]['source'], 2)

    def test_wrong_language_stops_before_render(self):
        with self.assertRaisesRegex(SystemExit, 'unresolved'):
            self.build(self.targets[:1], self.targets[:1])
        self.assertFalse((self.d/'v2_s1_a0.flac').exists())
        self.assertEqual(v2.read(self.d/'v2_s1_a0.json')['timeline'][1]['op'], 'UNKNOWN')

    def test_time_processor_comparison(self):
        row = dict(start=0, end=8*SR, source_start=0., source_end=7.68,
                   rate=.96, pitch=1., file=str(self.d/'ta.wav'), stream=0, lead=0.)
        runs = listening.evaluate_methods([row], 2, v2.synccheck.RB)
        self.assertEqual(len(runs), 1)
        self.assertEqual(row['filters'], ['atempo=0.96000000'])
        self.assertFalse(listening.evaluate_methods([dict(row, pitch=.96)], 2, v2.synccheck.RB))

    def test_no_midshot_switch(self):
        with patch.object(v2.rt, '_thumbs', return_value=(np.ones((6, 6)), np.ones(6)*5)), ExitStack() as stack:
            bank = evidence.Bank(stack, self.d)
            with self.assertRaisesRegex(SystemExit, 'unresolved'):
                v2.compile_track(self.sp, self.primary, 0, self.targets, self.targets, self.video,
                                 bank, {}, self.d)

    def test_multichannel_bank(self):
        file = str(self.d/'six.wav')
        with wave.open(file, 'wb') as w:
            w.setparams((6, 2, SR, 0, 'NONE', ''))
            w.writeframes(np.tile(np.arange(6, dtype='<i2')*1000, (SR, 1)).tobytes())
        with ExitStack() as stack:
            x, _ = evidence.Bank(stack, self.d).get(dict(path=file), dict(aindex=0, channels=6))
            np.testing.assert_allclose(x[500]*32768, [2000, 500, 4500, 3000], atol=1)

    def test_final_mux_with_real_shot_changes(self):
        video = str(self.d/'target.mkv')
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        "testsrc2=size=128x72:rate=24:duration=8,negate=enable='gte(t,3)*lt(t,5)'",
                        '-i', self.video['path'], '-map', '0:v', '-map', '1:a', '-c:v', 'ffv1', '-c:a', 'copy',
                        '-metadata:s:a:0', 'language=tel', '-metadata:s:a:1', 'language=tam', video], check=True)
        self.video.update(path=video, width=128, height=72, crop='128:72:0:0', kind='progressive')
        donor = feed(2, path=str(self.d/'ta.wav'))
        paths = [self.primary.source['path'], donor.source['path']]
        root = str(self.d/'project')
        make.create(root, video, paths, 'Test', '2000', subs_from=0, default_language='tam',
                    engine='v2', donor_groups=[[1, 2]])
        projects = {}
        for f in (self.primary, donor):
            work = self.d/str(f.number)
            work.mkdir()
            sp = Mock(work=str(work), cfg=dict(movie={}, audio=dict(keep='all', codec='copy'),
                                              sources=dict(audio=f.source['path'])))
            sp.w.side_effect = sp.r.side_effect = lambda file, w=work: str(w/file)
            sp.state.return_value = dict(synccheck=dict(windows=1, worst_ms=0))
            projects[str(work)] = sp
            track = dict(file=f.source['path'], language='tam', channels=2, title='PCM')
            (work/'audio.json').write_text(json.dumps(dict(tracks=[track])))
            (work/'probe.json').write_text(json.dumps(dict(audio=f.source, video=self.video)))
            (work/'retime.json').write_text(json.dumps(f.timing))
            Path(track['file']+'.seams.json').write_text('{}')
        with patch.object(make, 'Project', side_effect=projects.get), patch.object(v2, 'Project', side_effect=projects.get), \
                patch.object(make, 'project_work_dir', return_value=str(self.d/'mux')), \
                patch.object(make.workroot, 'confine_temp'), patch.object(v2.rt, 'THUMB_CACHE', False):
            out, specs = make.final_mux(root, make.load(root), list(projects))
        self.assertEqual(len(specs), 1)
        streams = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a',
                             '-show_streams', '-of', 'json', out]))['streams']
        self.assertEqual([s['tags']['language'] for s in streams], ['tam', 'tel', 'tam'])
        self.assertEqual([s['disposition']['default'] for s in streams], [1, 0, 0])
        report = v2.read(Path(root)/'reports'/'v2'/'v2_s1_a0.json')
        self.assertEqual(report['timeline'][1]['source'], 2)
        v2.continuity.audit_timeline(report['timeline'], 8*SR)
        with self.assertRaises(SystemExit):
            v2.continuity.audit_timeline(report['timeline'], 8*SR-1)
        for row in report['timeline']:
            row.update(file='shared.wav', stream=0)
        with self.assertRaisesRegex(SystemExit, 'repeated'):
            v2.continuity.audit_timeline(report['timeline'], 8*SR)
