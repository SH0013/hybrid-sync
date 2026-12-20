"""25 fps sources: a speed-up or a real-speed frame-rate conversion? Decided by the soundtracks (example: JioCinema
WEB-DL at real speed was conformed as a speed-up and drifted 1 frame a second). Also the [video] bitrate size cap.
Run: python -m unittest discover tests"""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import probe, video
from hybridsync.util import FILM

ER = 100
rng = np.random.default_rng(3)


def film_env(seconds=1800):
    """A loudness envelope with speech-like structure (smoothed noise bursts)."""
    x = rng.normal(0, 1, int(seconds * ER))
    k = np.ones(15) / 15
    return np.convolve(np.abs(x) * (rng.random(len(x)) > 0.5), k, 'same')


def play(de, ratio, offset=37.0):
    """The same soundtrack heard in a release that plays `ratio` times faster (and starts `offset` s later)."""
    n = int((len(de) / ER - offset) / ratio * ER)
    return np.interp(offset * ER + np.arange(n) * ratio, np.arange(len(de)), de)


class Prj:
    def __init__(self, speed='auto'):
        self.cfg = {'sources': {'pal_speed': speed}}


def srcs():
    return {'video': {'kind': 'pal', 'film_fps': str(FILM), 'audio': [{}], 'notes': ['25 fps PAL: film sped up'],
                      'path': 'v'},
            'audio': {'kind': 'progressive', 'film_fps': str(FILM), 'audio': [{}], 'notes': [], 'path': 'a'}}


class SpeedVote(unittest.TestCase):
    def test_real_speed(self):
        de = film_env(); sc = probe.speed_vote(play(de, 1.0), de)
        self.assertGreater(sc[1.0], 0.8)
        self.assertLess(max(v for k, v in sc.items() if k != 1.0), sc[1.0] - 0.3)

    def test_speed_up(self):
        de = film_env(); r = 25 / float(FILM); sc = probe.speed_vote(play(de, r), de)
        self.assertGreater(sc[r], 0.8)
        self.assertLess(sc[1.0], sc[r] - 0.3)


class CheckPalSpeed(unittest.TestCase):
    def test_realtime_becomes_progressive(self):
        out = srcs()
        import hybridsync.retime as R                  # _env would decode files: stub it
        old = R._env
        R._env = lambda path, ai, tag: (np.zeros(10), 0.0)
        try:
            probe.check_pal_speed(Prj(), out, vote=lambda ve, de: {1.0: 0.8, 25 / float(FILM): 0.2})
        finally:
            R._env = old
        self.assertEqual(out['video']['kind'], 'progressive')
        self.assertEqual(out['video']['film_fps'], str(FILM))
        self.assertFalse(any(n.startswith('25 fps PAL') for n in out['video']['notes']))

    def test_speedup_stays_pal(self):
        out = srcs()
        import hybridsync.retime as R
        old = R._env
        R._env = lambda path, ai, tag: (np.zeros(10), 0.0)
        try:
            probe.check_pal_speed(Prj(), out, vote=lambda ve, de: {1.0: 0.2, 25 / float(FILM): 0.8})
        finally:
            R._env = old
        self.assertEqual(out['video']['kind'], 'pal')

    def test_unclear_stays_pal_with_warning(self):
        out = srcs()
        import hybridsync.retime as R
        old = R._env
        R._env = lambda path, ai, tag: (np.zeros(10), 0.0)
        try:
            probe.check_pal_speed(Prj(), out, vote=lambda ve, de: {1.0: 0.5, 25 / float(FILM): 0.45})
        finally:
            R._env = old
        self.assertEqual(out['video']['kind'], 'pal')
        self.assertTrue(any(n.startswith('WARNING') for n in out['video']['notes']))

    def test_forced(self):
        out = srcs(); probe.check_pal_speed(Prj('realtime'), out)
        self.assertEqual(out['video']['kind'], 'progressive')
        out = srcs(); probe.check_pal_speed(Prj('speedup'), out)
        self.assertEqual(out['video']['kind'], 'pal')


class BitrateCap(unittest.TestCase):
    class P:
        def __init__(self, extra):
            v = {'encoder': 'libx265', 'preset': 'slow', 'crf': 18, 'pix_fmt': 'yuv420p10le', 'x265_params': ''}
            v.update(extra)
            self.cfg = {'video': v, 'video_fast': {'encoder': 'libx265', 'preset': 'ultrafast', 'crf': 14,
                                                    'pix_fmt': 'yuv420p10le'}}

    def test_bitrate_replaces_crf(self):
        cmd = video.encoder_cmd(self.P({'bitrate': 6200}), {'color': {}}, 1920, 818, 'o.mkv')
        self.assertIn('6200k', cmd); self.assertNotIn('-crf', cmd)

    def test_crf_by_default_and_fast_ignores_bitrate(self):
        self.assertIn('-crf', video.encoder_cmd(self.P({}), {'color': {}}, 1920, 818, 'o.mkv'))
        self.assertIn('-crf', video.encoder_cmd(self.P({'bitrate': 6200}), {'color': {}}, 1920, 818, 'o.mkv', fast=True))


if __name__ == '__main__':
    unittest.main()
