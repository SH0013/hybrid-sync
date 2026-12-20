"""A picture-less audio source (a bare .mka/.dts): the output rate comes from the video source, and synccheck checks the
built track by SOUND against the video's own audio (there is no picture to match). Yagnam: a DTS .mka onto a 23.976
hybrid failed probe ("film rate 24000/1001 not supported"), then retime and synccheck tried to read its picture.
Run: python -m unittest discover tests"""
import json, os, sys, tempfile, unittest
from fractions import Fraction
from unittest import mock
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import util, synccheck as SC

SR = SC.SOUND_SR


def noise(seconds, seed=1):
    return np.random.default_rng(seed).normal(0, 3000, int(seconds * SR)).astype(np.float32)


def delayed(x, sec):
    k = int(round(sec * SR))
    return np.r_[np.zeros(k, np.float32), x[:len(x) - k]]


class OutputRate(unittest.TestCase):
    def test_rate_from_video_when_audio_has_no_picture(self):
        streams = {'a.mka': [], 'v.mkv': [{'r_frame_rate': '24000/1001', 'disposition': {'attached_pic': 0}}]}
        prj = mock.Mock(root='C:\\x', cfg={'video': {}, 'sources': {'audio': 'C:\\x\\a.mka', 'video': 'C:\\x\\v.mkv'}})
        with mock.patch.object(util, 'ffprobe', lambda p, *a: {'streams': streams[os.path.basename(p)]}):
            self.assertEqual(util.set_output_rate(prj), Fraction(24000, 1001))

    def test_audio_source_picture_still_wins(self):
        streams = {'a.mkv': [{'r_frame_rate': '25/1'}], 'v.mkv': [{'r_frame_rate': '24000/1001'}]}
        prj = mock.Mock(root='C:\\x', cfg={'video': {}, 'sources': {'audio': 'C:\\x\\a.mkv', 'video': 'C:\\x\\v.mkv'}})
        with mock.patch.object(util, 'ffprobe', lambda p, *a: {'streams': streams[os.path.basename(p)]}):
            self.assertEqual(util.set_output_rate(prj), Fraction(24, 1))


class SoundLags(unittest.TestCase):
    def test_mka_does_not_seek_into_a_late_cluster(self):
        reader = SC.RT.pcm.Reader('movie.mka', 1, 6, SC.RT.tempo_filters(.95984, 1., ''))
        self.assertNotIn('-ss', reader.cmd)
        self.assertIn('0:a:1', reader.cmd)
        self.assertIn('aresample=48000,atempo=0.95984000', reader.cmd)

    def test_measures_a_small_lag(self):
        ref = noise(60); trk = delayed(ref, 0.015)
        res = SC.sound_lags(trk, ref, SR, [10.0, 30.0])
        for lag, c in res.values():
            self.assertAlmostEqual(lag, 0.015, delta=0.5 / SR)
            self.assertGreater(c, 0.9)

    def test_silent_reference_is_not_judged(self):
        ref = np.zeros(60 * SR, np.float32)
        self.assertIsNone(SC.sound_lags(noise(60), ref, SR, [10.0])[10.0])


class StretchedSound(unittest.TestCase):
    def setUp(self):
        # Same events, unrelated fine phase. Both carriers are independent.
        rng = np.random.default_rng(7)
        env = np.repeat(10 ** rng.uniform(-2, 0, 60 * 10), SR // 10)
        self.ref = noise(60) * env
        self.trk = noise(60, 2) * env
        self.pts = np.arange(2., 55., 6.)
        self.features = SC.band_features(self.ref, SR)

    def check_track(self, trk):
        return SC.check_rendered_sound(trk, self.ref, self.pts, 0, self.features)

    def test_corresponding_events_survive_phase_changes(self):
        lines, bad, errors = self.check_track(delayed(self.trk, .03))
        self.assertFalse(bad)
        self.assertIn('0 waveform matches', ' '.join(lines))
        self.assertAlmostEqual(np.median(errors), .03, delta=.01)

    def test_out_of_sync_still_fails(self):
        _, bad, _ = self.check_track(delayed(self.trk, .3))
        self.assertTrue(bad)

    def test_unrelated_carrier_and_events_refused(self):
        with self.assertRaisesRegex(SystemExit, 'DO NOT DELIVER'):
            self.check_track(noise(60, 3))

    def test_spectral_matches_cannot_override_waveform_failure(self):
        with mock.patch.object(SC, 'sound_lags', return_value={2.: (.3, .91)}):
            _, bad, _ = self.check_track(self.trk)
        self.assertAlmostEqual(bad[2.], .3)

    def test_ambiguous_repeating_events_are_rejected(self):
        repeat = np.tile(self.features[:50], (120, 1))
        self.assertFalse(SC.spectral_lags(repeat, repeat, self.pts))

    def test_unique_waveform_disagreement_stays_a_failure(self):
        self.assertFalse(SC.resolve_periodic_peak(delayed(self.ref, .3), self.ref, self.features,
                                                  self.features, 8., .3, 0.))

    def test_periodic_match_needs_independent_longer_evidence(self):
        c = np.zeros(12001)
        c[[8286,8439,2765]] = [.578, .571, .528]
        with mock.patch.object(SC.RT, '_xcorr', return_value=c), \
             mock.patch.object(SC, 'sound_lags', return_value={6.: (.018, .48)}), \
             mock.patch.object(SC, 'spectral_lags', return_value={6.: (.02, .8)}):
            args = self.trk, self.ref, self.features, self.features, 8., .5715
            self.assertTrue(SC.resolve_periodic_peak(*args, .02))
            self.assertFalse(SC.resolve_periodic_peak(*args, .12))


class _Prj:
    def __init__(self, d, offset_ms=0):
        self.d, self.marked = d, None
        self.cfg = {'audio': {'offset_ms': offset_ms}}
        json.dump({'tracks': [{'file': os.path.join(d, 'retime_0.dts')}]}, open(self.w('audio.json'), 'w'))
        json.dump({'ratio': 1.0, 'total': 120.0, 'segments': [[0, 120, 0.01]]}, open(self.w('retime.json'), 'w'))

    def w(self, n): return os.path.join(self.d, n)
    def r(self, n): return os.path.join(self.d, n)
    def mark(self, stage, **k): self.marked = (stage, k)


V = {'path': 'v.mkv', 'audio': [{'aindex': 0}]}


class RunSound(unittest.TestCase):
    def go(self, trk, ref, offset_ms=0):
        with tempfile.TemporaryDirectory() as d:
            prj = _Prj(d, offset_ms)
            mono = lambda path, sel, sr=SR: (ref, 0.0) if path == 'v.mkv' else (trk, 0.0)
            with mock.patch.object(SC, '_mono', mono), \
                    mock.patch.object(SC, 'track_durations', lambda p: [('retime_0.dts', 120.0)]), \
                    mock.patch('hybridsync.report.gaps_html', lambda p: None):
                SC.run_sound(prj, V)
                return prj, open(prj.r('synccheck.md'), encoding='utf-8').read()

    def test_in_sync_passes_and_is_marked_by_sound(self):
        ref = noise(125); prj, rep = self.go(delayed(ref, 0.010), ref)
        self.assertEqual(prj.marked[0], 'synccheck'); self.assertEqual(prj.marked[1]['by'], 'sound')
        self.assertIn('checked by SOUND', rep)

    def test_off_by_more_than_the_gate_refuses(self):
        ref = noise(125)
        with self.assertRaisesRegex(SystemExit, 'still out of sync'):
            self.go(delayed(ref, 0.3), ref)

    def test_offset_ms_is_the_target(self):
        ref = noise(125); prj, _ = self.go(delayed(ref, 0.3), ref, offset_ms=300)
        self.assertLessEqual(prj.marked[1]['worst_ms'], 1)

    def test_other_mix_refuses(self):
        with self.assertRaisesRegex(SystemExit, 'windows correlate'):
            self.go(noise(125, seed=2), noise(125, seed=3))


class ProbeAudioOnly2997(unittest.TestCase):
    def _run_probe(self, mode):
        from hybridsync import probe as P
        with tempfile.TemporaryDirectory() as d:
            vpath = os.path.join(d, 'v.mkv'); apath = os.path.join(d, 'a.mkv')
            open(vpath, 'wb').close(); open(apath, 'wb').close()
            prj = mock.Mock(
                root=d,
                cfg={'sources': {'video': vpath, 'audio': apath}, 'output': {'mode': mode}, 'video': {}},
                w=lambda n: os.path.join(d, n),
                r=lambda n: os.path.join(d, n),
            )
            fake = {
                vpath: {'path': vpath, 'duration': 100.0, 'width': 720, 'height': 480, 'sar': '8/9',
                        'fps': '30000/1001', 'kind': 'progressive', 'film_fps': '30000/1001',
                        'crop': '720:480:0:0', 'vindex': 0, 'interlaced_lines': None, 'native_fps': None,
                        'color': {}, 'audio': [{'aindex': 0, 'codec': 'ac3', 'channels': 6, 'bitrate': 448000, 'language': 'tam', 'title': ''}],
                        'subs': [], 'notes': ['29.97 progressive (unusual for film)']},
                apath: {'path': apath, 'duration': 100.0, 'width': 352, 'height': 264, 'sar': '1',
                        'fps': '25/1', 'kind': 'pal', 'film_fps': '24',
                        'crop': '352:264:0:0', 'vindex': 0, 'interlaced_lines': None, 'native_fps': None,
                        'color': {}, 'audio': [{'aindex': 0, 'codec': 'opus', 'channels': 2, 'bitrate': 96000, 'language': 'tel', 'title': ''}],
                        'subs': [], 'notes': []},
            }
            with mock.patch.object(P, 'probe_source', lambda p: dict(fake[p], notes=list(fake[p]['notes']))), \
                    mock.patch.object(P, 'check_pal_speed', lambda prj, out: None):
                P.run(prj)
            return json.load(open(os.path.join(d, 'probe.json')))

    def test_video_2997_progressive_allowed_in_audio_only(self):
        out = self._run_probe('audio-only')
        self.assertEqual(out['video']['fps'], '30000/1001')
        self.assertIn('sampled by time', ' '.join(out['video']['notes']))

    def test_video_2997_progressive_refused_in_custom(self):
        with self.assertRaisesRegex(SystemExit, 'film rate 30000/1001 not supported'):
            self._run_probe('custom')


if __name__ == '__main__':
    unittest.main()
