"""Joins in rebuilt audio tracks (example): re-encoded AC3 frames keep the source's DRC, crossfades do not
let the cut-away audio's own sounds through, and timestamp holes are bridged instead of left as digital silence."""
import os, shutil, subprocess, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hybridsync import audio  # noqa: E402
from hybridsync.retime import hole_pcm, mirror_bridge  # noqa: E402

SR = 48000
HAVE_FFMPEG = shutil.which('ffmpeg') is not None


def _tone(sec, ch=6, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    x = (amp * np.sin(2 * np.pi * 440 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)))[:, None]
    return np.repeat(x, ch, axis=1).astype(np.float32)


def _decode(data, drc):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-err_detect', 'crccheck', '-drc_scale', drc, '-f', 'ac3', '-i', '-',
                        '-f', 'f32le', '-'], input=data, capture_output=True)
    return r.returncode, r.stderr, np.frombuffer(r.stdout, np.float32)


@unittest.skipUnless(HAVE_FFMPEG, 'needs ffmpeg')
class TestAc3Drc(unittest.TestCase):
    TRK = {'codec': 'ac3', 'channels': 6, 'layout': '5.1(side)'}

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_encoder_frames_carry_no_drc(self):
        fr = audio._encode(_tone(0.5), self.TRK, 448000, -27, os.path.join(self.tmp, 'a.ac3'))
        self.assertTrue(all(audio.ac3_dynrng_db(f) is None for f in fr))
        self.assertTrue(all(audio.ac3_crc_ok(f) for f in fr))

    def test_drc_word_inserted_audio_unchanged_crc_valid(self):
        buf = _tone(1.0)
        n = 20
        data = audio.encode_with_drc(buf, self.TRK, 448000, -27, os.path.join(self.tmp, 'b.ac3'), 1, n, [-17.0] * n)
        frames = audio.split_ac3(data)
        self.assertEqual(len(frames), n)
        self.assertTrue(all(len(f) == 1792 for f in frames))
        self.assertTrue(all(audio.ac3_crc_ok(f) for f in frames))
        self.assertTrue(all(abs(audio.ac3_dynrng_db(f) - (-17.0)) < 0.3 for f in frames))
        rc, err, full = _decode(data, '0')
        self.assertEqual(rc, 0, err); self.assertNotIn(b'CRC', err)
        rc, err, comp = _decode(data, '1')
        self.assertEqual(rc, 0, err)
        ratio = float(np.sqrt((comp ** 2).mean() / (full ** 2).mean()))
        self.assertAlmostEqual(20 * np.log10(ratio), -17.0, delta=0.5)   # played with DRC: 17 dB down, like the source

    def test_no_room_falls_back_to_lower_rate_padded(self):
        fr = audio._encode(_tone(0.3), self.TRK, 384000, -27, os.path.join(self.tmp, 'c.ac3'))[1]
        big = audio.ac3_with_drc(fr, -12.0, size=1792)                  # grown to the 448 kbps frame size
        self.assertEqual(len(big), 1792)
        self.assertEqual(big[4] & 63, 30)                                # frmsizecod of 448 kbps
        self.assertTrue(audio.ac3_crc_ok(big))
        self.assertAlmostEqual(audio.ac3_dynrng_db(big), -12.0, delta=0.3)

    def test_dynrng_code_round_trip(self):
        for db in (-24.0, -17.3, -6.0, 0.0, 3.5):
            self.assertAlmostEqual(audio._code_db(audio.dynrng_code(db)), db, delta=0.2)


class TestOnsetAwareFades(unittest.TestCase):
    def test_onset_found_in_continuation(self):
        rng = np.random.default_rng(1)
        ref = (0.01 * rng.standard_normal((4800, 2))).astype(np.float32)
        cont = (0.01 * rng.standard_normal((3840, 2))).astype(np.float32)
        cont[1000:] += 0.5                                               # a hard sound starts 1000 samples in
        a = audio.onset(cont, ref)
        self.assertIsNotNone(a); self.assertLessEqual(a, 1000); self.assertGreater(a, 1000 - 2 * audio.ONSET_BLK)

    def test_continuing_audio_is_no_onset(self):
        rng = np.random.default_rng(2)
        x = (0.05 * rng.standard_normal((9600, 2))).astype(np.float32)
        self.assertIsNone(audio.onset(x[4800:], x[:4800]))

    def test_fade_ends_before_onset(self):
        n, j = 12288, 6144
        s, e = audio.fade_window(n, j - 1920, j + 1920, j + 10, None)   # onset 10 samples after the cut
        self.assertLessEqual(e, j + 10)
        fo, fi = audio.fade_curves(n, s, e)
        self.assertLess(float(fo[j + 10]), 1e-6)                         # the cut-away audio is silent there
        self.assertTrue(np.allclose(fo ** 2 + fi ** 2, 1, atol=1e-5))

    def test_conflicting_onsets_give_shortest_fade(self):
        s, e = audio.fade_window(4000, 0, 4000, 100, 3000)
        self.assertEqual(e - s, audio.ONSET_BLK)

    def test_bridge_tail_gone_before_its_onset(self):
        n, ch = 2400, 2
        tail = np.full((n, ch), 0.01, np.float32); tail[600:] = 0.8      # the cut-away footage starts loud
        head = np.full((n, ch), 0.01, np.float32)
        xref = np.full((4800, ch), 0.01, np.float32); xref[::2] = -0.01
        y = hole_pcm(n, ch, tail, head, xref=xref, yref=xref)
        self.assertLess(float(np.abs(y[600:]).max()), 0.05)


class TestHoleBridge(unittest.TestCase):
    def test_no_silence_no_step(self):
        t = np.arange(4800) / SR
        pre = (0.3 * np.sin(2 * np.pi * 200 * t))[:, None].repeat(2, 1).astype(np.float32)
        post = (0.3 * np.sin(2 * np.pi * 200 * t + 1.0))[:, None].repeat(2, 1).astype(np.float32)
        m = 1617                                                         # 33.7 ms, an example DTS hole
        y = mirror_bridge(pre, post, m, 2)
        self.assertEqual(y.shape, (m, 2))
        whole = np.concatenate([pre, y, post])
        steps = np.abs(np.diff(whole[:, 0]))
        self.assertLess(float(steps.max()), 2 * float(np.abs(np.diff(pre[:, 0])).max()) + 1e-3)
        run = np.convolve((np.abs(y[:, 0]) < 1e-4).astype(int), np.ones(96, int), 'valid')
        self.assertLess(int(run.max()), 96)                              # no 2 ms of digital silence

    def test_short_neighbours_padded(self):
        y = mirror_bridge(np.ones((10, 1), np.float32), np.ones((5, 1), np.float32), 100, 1)
        self.assertEqual(len(y), 100); self.assertGreater(float(y.min()), 0.5)


if __name__ == '__main__':
    unittest.main()
