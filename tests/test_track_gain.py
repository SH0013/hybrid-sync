"""[audio] gain_db: the gain reaches the encoder and forces a re-encode (passthrough cannot change the level).
Run: python -m unittest discover tests"""
import json, os, sys, tempfile, unittest
import numpy as np
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import retime as RT


class _Prj:
    def __init__(self, d, gain_db, mute=()):
        self.d = d
        self.cfg = {'audio': {'keep': 'best', 'codec': 'copy', 'gain_db': gain_db, 'mute': list(mute)},
                    'movie': {'audio_language': 'tel'}}

    def w(self, name):
        return os.path.join(self.d, name)


TRK = {'codec': 'aac', 'aindex': 0, 'channels': 2, 'language': '', 'layout': 'stereo', 'bitrate': 128000}


class TrackGain(unittest.TestCase):
    def run_make(self, gain_db, mute=()):
        calls = {}
        def build(*a, **k):
            calls['build'] = a; return 10.0, 128000
        def passthrough(*a, **k):
            calls['pass'] = a; return 10.0, 128000
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(RT, 'pick_tracks', lambda A, keep: [TRK]), \
             mock.patch.object(RT, 'first_pts', lambda *a: 0.0), \
             mock.patch.object(RT, '_can_passthrough', lambda *a: True), \
             mock.patch.object(RT, 'build_track', build), \
             mock.patch.object(RT, 'passthrough_track', passthrough), \
             mock.patch.object(RT, 'describe', lambda t: 'AAC 2.0'):
            RT.make_tracks(_Prj(d, gain_db, mute), {'path': 'x.mp4'}, [(0.0, 10.0, 0.0)], 10.0, 1.0, '', 1.0, None, 0.0, None, 0.0)
            tracks = json.load(open(os.path.join(d, 'audio.json')))['tracks']
        return calls, tracks

    def test_no_gain_keeps_passthrough(self):
        calls, _ = self.run_make(0.0)
        self.assertIn('pass', calls); self.assertNotIn('build', calls)

    def test_gain_forces_reencode_with_gain(self):
        calls, tracks = self.run_make(-2.0)
        self.assertNotIn('pass', calls)
        self.assertEqual(calls['build'][-2], -2.0)
        self.assertEqual(tracks[0]['language'], 'tel')

    def test_mute_forces_reencode_and_reaches_builder(self):
        calls, _ = self.run_make(0.0, ['0-22.32'])
        self.assertNotIn('pass', calls)
        self.assertEqual(calls['build'][-1], [(0.0, 22.32)])


AC3 = {'codec': 'ac3', 'aindex': 0, 'channels': 6, 'language': 'tel', 'layout': '5.1(side)', 'bitrate': 448000}
DTS = {'codec': 'dts', 'aindex': 1, 'channels': 6, 'language': 'tel', 'layout': '5.1(side)', 'bitrate': 768000}


class PerTrack(unittest.TestCase):
    """Example: the DVD's AC3 was a quiet master 14 dB under the Tamil original; the AC3 was made from the DTS mix,
    each track got its own gain and a peak ceiling."""
    def run_make(self, acfg):
        calls = []
        def build(A, trk, *a, **k):
            calls.append((trk, a, k)); return 10.0, trk['bitrate']
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(RT, 'pick_tracks', lambda A, keep: [AC3, DTS]), \
             mock.patch.object(RT, 'first_pts', lambda p, sel: {'a:0': 0.1, 'a:1': 0.3}[sel]), \
             mock.patch.object(RT, '_can_passthrough', lambda *a: True), \
             mock.patch.object(RT, 'build_track', build), \
             mock.patch.object(RT, 'passthrough_track', lambda *a, **k: self.fail('passthrough with per-track options')), \
             mock.patch.object(RT, 'describe', lambda t: t['codec']):
            prj = _Prj(d, 0.0); prj.cfg['audio'].update(acfg)
            RT.make_tracks(prj, {'path': 'x.mkv', 'audio': [AC3, DTS]}, [(0.0, 10.0, 0.0)], 10.0, 1.0, '', 1.0, None, 0.0, None, 0.0)
        return calls

    def test_source_gain_limit_per_track(self):
        c = self.run_make({'track_source': [1, ''], 'track_gain_db': [-1.6, -1.6], 'limit_db': -1.0})
        (t0, a0, k0), (t1, a1, k1) = c
        self.assertEqual((t0['codec'], t0['bitrate'], t0['aindex'], t0['own_aindex']), ('ac3', 448000, 1, 0))
        self.assertEqual(a0[4], 0.3)                    # pts0 of the stream actually decoded (the DTS), not the AC3's
        self.assertEqual((a0[-2], k0['limit_db']), (-1.6, -1.0))
        self.assertEqual((t1['aindex'], a1[4], a1[-2], k1['limit_db']), (1, 0.3, -1.6, -1.0))
        self.assertNotIn('own_aindex', t1)

    def test_track_gain_overrides_gain_db_and_blank_falls_back(self):
        c = self.run_make({'gain_db': 3.0, 'track_gain_db': ['', 2.0]})
        self.assertEqual([x[1][-2] for x in c], [3.0, 2.0])
        self.assertEqual([x[2]['limit_db'] for x in c], [None, None])

    def test_refuses_missing_stream_or_other_layout(self):
        with self.assertRaises(SystemExit): self.run_make({'track_source': [5]})
        with mock.patch.dict(DTS, {'channels': 2}):
            with self.assertRaises(SystemExit): self.run_make({'track_source': [1]})


class Limiter(unittest.TestCase):
    """The ceiling holds and the limiter adds no delay (alimiter without latency=1 shifts the track by `attack` ms)."""
    def test_ceiling_and_no_delay(self):
        import shutil, subprocess
        if not shutil.which('ffmpeg'): self.skipTest('no ffmpeg')
        sr = 48000; t = np.arange(sr * 2) / sr
        x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        x[sr:sr + 480] = 1.6                                              # an over, 10 ms
        x[sr // 2] = 0.25                                                 # a click well under the ceiling: must not move
        p = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', '-',
                            '-af', RT.limiter_af(-1.0), '-f', 'f32le', '-'], input=x.tobytes(), capture_output=True, check=True)
        y = np.frombuffer(p.stdout, np.float32)
        self.assertEqual(len(y), len(x))
        self.assertLessEqual(float(np.abs(y).max()), 10 ** (-1 / 20) + 1e-3)
        seg = slice(sr // 4, sr // 2 + sr // 4)                           # far from the over: plain sine, same timing
        lag = int(np.argmax(np.correlate(y[seg], x[seg][1000:-1000], 'valid'))) - 1000
        self.assertEqual(lag, 0)


class FillGain(unittest.TestCase):
    def test_measured_value_overrides_estimate(self):
        with mock.patch.object(RT, 'level_gain', lambda *a: 20.0):
            self.assertEqual(RT.fill_gain({'audio': {'fill_gain_db': 15.5}}, [], 1.0, 0.0), 15.5)
            self.assertEqual(RT.fill_gain({'audio': {}}, [], 1.0, 0.0), 20.0)
            self.assertEqual(RT.fill_gain({'audio': {'fill_gain_db': 0}}, [], 1.0, 0.0), 0.0)   # 0 is a value, not unset


class Mute(unittest.TestCase):
    def test_parse_ranges(self):
        self.assertEqual(RT.parse_ranges(['0-22.32', '1:00:00-1:00:05']), [(0.0, 22.32), (3600.0, 3605.0)])
        with self.assertRaises(SystemExit): RT.parse_ranges(['22-10'])
        with self.assertRaises(SystemExit): RT.parse_ranges(['abc'])

    def test_gain_curve_silent_inside_ramped_outside(self):
        sr = RT.SR
        g = RT.mute_gain(0, 30 * sr, [(0.0, 22.32)])
        self.assertEqual(float(g[: int(22.32 * sr)].max()), 0.0)                     # silent through the range
        self.assertEqual(float(g[int((22.32 + RT.MUTE_FADE) * sr) + 1:].min()), 1.0)   # full level after the ramp
        mid = g[int(22.32 * sr):int((22.32 + RT.MUTE_FADE) * sr)]
        self.assertTrue(np.all(np.diff(mid) >= 0) and 0.4 < float(mid[len(mid) // 2]) < 0.6)   # smooth fade-in
        # a block that starts later (put() is called block by block) gets the same curve
        self.assertTrue(np.allclose(RT.mute_gain(22 * sr, sr, [(0.0, 22.32)]), g[22 * sr:23 * sr]))


if __name__ == '__main__':
    unittest.main()
