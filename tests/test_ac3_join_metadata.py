"""Re-encoded AC3 frames (crossfades, bridges, fills, edge fades, silence) must carry the source's header metadata.
Pammal K. Sambandam: ffmpeg's encoder wrote its default mix levels (-4.5/-6 dB) into the join frames of a DVD track
that says -3/-3 dB; the stream's downmix metadata flipped twice per join, decoders rebuilt their audio chain there and
lost samples, and the Telugu DD played further and further behind its DTS twin."""
import os, shutil, subprocess, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import audio

HAVE_FFMPEG = shutil.which('ffmpeg') is not None
SR = 48000


def noise(sec, ch=6, seed=0):
    return (np.random.default_rng(seed).standard_normal((int(sec * SR), ch)) * 0.05).astype(np.float32)


def encode_src(td, pcm, extra):
    p = os.path.join(td, 'src.ac3')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ch_layout', '5.1(side)', '-i', '-',
                    '-c:a', 'ac3', '-b:a', '448000', *extra, '-f', 'ac3', p], input=pcm.tobytes(), check=True)
    return open(p, 'rb').read()


def decoded_seconds(data):
    """Decode through a downmix + resample, as a stereo player would."""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'ac3', '-i', '-', '-ac', '2', '-ar', '8000', '-f', 's16le', '-'],
                       input=data, capture_output=True)
    return len(r.stdout) / 4 / 8000


class Bsi(unittest.TestCase):
    def test_parse_and_options(self):
        b = {'bsid': 8, 'bsmod': 0, 'acmod': 7, 'cmixlev': 0, 'surmixlev': 0, 'lfeon': 1, 'dialnorm': -27}
        o = audio.ac3_meta_opts(b)
        self.assertEqual(o[o.index('-center_mixlev') + 1], str(audio.AC3_CMIX[0]))
        self.assertEqual(o[o.index('-surround_mixlev') + 1], str(audio.AC3_SURMIX[0]))
        self.assertEqual(audio.ac3_meta_opts(None), [])


@unittest.skipUnless(HAVE_FFMPEG, 'ffmpeg not installed')
class JoinFrames(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp()
        self.src = encode_src(self.td, noise(3), ['-center_mixlev', '0.707107', '-surround_mixlev', '0.707107'])
        self.frames = audio.split_ac3(self.src)
        self.trk = {'codec': 'ac3', 'channels': 6, 'layout': '5.1(side)'}

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def stitched(self, trk):
        """5 joins of 8 re-encoded frames between runs of source frames (each flip of metadata cost ~1.8 ms)."""
        enc = audio._encode(noise(0.5, seed=1), trk, 448000, -27, os.path.join(self.td, 'x.ac3'))[1:9]
        parts = []
        for k in range(0, 75, 15): parts += self.frames[k:k + 12] + enc
        return b''.join(parts)

    def test_source_header_read(self):
        b = audio.ac3_bsi(self.frames[0])
        self.assertEqual((b['acmod'], b['cmixlev'], b['surmixlev']), (7, 0, 0))

    def test_default_encoder_frames_are_caught(self):          # the old behaviour: refused by the check
        self.assertTrue(audio.ac3_meta_mismatch(self.src, self.stitched(self.trk)))

    def test_frames_with_source_bsi_match_and_decode_whole(self):
        trk = dict(self.trk, bsi=audio.ac3_bsi(self.frames[0]))
        out = self.stitched(trk)
        self.assertEqual(audio.ac3_meta_mismatch(self.src, out), [])
        n = len(audio.split_ac3(out))
        self.assertAlmostEqual(decoded_seconds(out), n * 1536 / SR, delta=0.002)

    def test_silent_frame_carries_source_bsi(self):
        trk = dict(self.trk, bsi=audio.ac3_bsi(self.frames[0]))
        sil = audio.silent_frame(trk, len(self.frames[0]), 1536 / SR, os.path.join(self.td, 's.ac3'))
        self.assertEqual(audio.ac3_meta_mismatch(self.src, sil), [])


if __name__ == '__main__':
    unittest.main()
