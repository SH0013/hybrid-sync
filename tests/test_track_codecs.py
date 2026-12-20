"""Audio-source codecs (example): an MP2 DVD track had no encoder, was skipped with a log line, and the final
file held only the video's own audio while make said PASS. Every codec must be built or refused, never dropped."""
import json, os, shutil, subprocess, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hybridsync import audio, retime  # noqa: E402
from hybridsync.make import check_tracks_built  # noqa: E402

HAVE_FFMPEG = shutil.which('ffmpeg') is not None


class TestCodecTables(unittest.TestCase):
    def test_every_encoder_has_a_file_type(self):
        for c in audio.ENC:
            self.assertIn(c, audio.EXT, c)

    def test_mp2_is_built(self):
        self.assertIn('mp2', audio.ENC)
        self.assertIn('mp2', audio.ENC_DELAY)


class _Prj:
    cfg = {'audio': {'keep': 'all', 'codec': 'copy'}, 'movie': {'audio_language': ''}}

    def w(self, name):
        return os.path.join(tempfile.gettempdir(), name)


class TestRefuse(unittest.TestCase):
    def test_unknown_codec_refuses_instead_of_skipping(self):
        A = {'path': 'x.mkv', 'audio': [{'codec': 'truehd', 'channels': 6, 'bitrate': None, 'aindex': 0,
                                          'layout': None, 'language': 'tel'}]}
        with self.assertRaises(SystemExit) as cm:
            retime.make_tracks(_Prj(), A, [(0.0, 10.0, 0.0)], 10.0, 1.0, '', 1.0, None, 0.0, None, 0.0)
        self.assertIn('no encoder', str(cm.exception))

    def test_final_mux_refuses_a_source_with_no_track(self):
        with self.assertRaises(SystemExit):
            check_tracks_built('1_src', [])
        with self.assertRaises(SystemExit):
            check_tracks_built('1_src', [{'file': os.path.join(tempfile.gettempdir(), 'no_such_track.mp2')}])


class TestChapterSource(unittest.TestCase):
    """Example: the YouTube rip (no chapters) became audio source 1 and the DVD's chapters were dropped."""
    def test_chapters_from_first_source_that_has_them(self):
        from hybridsync import make
        with tempfile.TemporaryDirectory() as td:
            subs = []
            for name in ('1_yt', '2_dvd'):
                d = os.path.join(td, name); os.makedirs(d); subs.append(d)
                json.dump({'audio': {'path': name + '.src'}}, open(os.path.join(d, 'probe.json'), 'w'))
                json.dump({'ratio': 1.0, 'segments': [], 'total': 10.0}, open(os.path.join(d, 'retime.json'), 'w'))

            class P:
                def __init__(self, sr): self.sr = sr
                def w(self, n): return os.path.join(self.sr, n)
            seen = []
            def retimer(v, a, rt, out):
                seen.append(a); return (out, 7) if a == '2_dvd.src' else (None, 0)
            orig = make.Project; make.Project = P
            try:
                meta, n = make.chapters_from_sources('v.mp4', subs, 'ch.ffmeta', retimer=retimer)
            finally:
                make.Project = orig
        self.assertEqual((meta, n), ('ch.ffmeta', 7))
        self.assertEqual(seen, ['1_yt.src', '2_dvd.src'])


@unittest.skipUnless(HAVE_FFMPEG, 'needs ffmpeg')
class TestMp2Delay(unittest.TestCase):
    def test_trimmed_mp2_click_lands_on_time(self):
        """Trim ENC_DELAY like build_track/reencode do: a click at 0.5 s must decode at 0.5 s from the raw .mp2."""
        sr = 48000
        x = np.zeros((2 * sr, 2), np.float32); x[sr // 2:sr // 2 + 24] = 0.9
        d = audio.ENC_DELAY['mp2']
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, 'c.mp2')
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(sr), '-ch_layout', 'stereo', '-i', '-',
                            '-af', f'atrim=start_sample={d},asetpts=N/SR/TB', '-c:a', 'mp2', '-b:a', '320000', f],
                           input=np.concatenate([x, np.zeros((d, 2), np.float32)]).tobytes(), check=True)
            y = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-ac', '1', '-f', 'f32le', '-'],
                                             capture_output=True, check=True).stdout, np.float32)
        self.assertLessEqual(abs(int(np.argmax(np.abs(y))) - sr // 2), 24)


@unittest.skipUnless(HAVE_FFMPEG, 'needs ffmpeg')
class TestOpus(unittest.TestCase):
    """Example: the Telugu track came as YouTube Opus (.webm); a stretched Opus source must be rebuilt as Opus, on time."""
    def test_opus_is_built(self):
        self.assertIn('opus', audio.ENC); self.assertIn('opus', audio.EXT); self.assertIn('opus', audio.DEFAULT_BR)
        self.assertNotIn('opus', audio.ENC_DELAY)          # the Ogg header signals the pre-skip: nothing to trim

    def test_opus_reencode_never_below_160k(self):
        self.assertEqual(audio.encode_bitrate({'codec': 'opus', 'bitrate': 125000}), 160000)
        self.assertEqual(audio.encode_bitrate({'codec': 'opus', 'bitrate': None}), 160000)
        self.assertEqual(audio.encode_bitrate({'codec': 'opus', 'bitrate': 192000}), 192000)
        self.assertEqual(audio.encode_bitrate({'codec': 'aac', 'bitrate': 128000}), 128000)

    def test_opus_click_lands_on_time_after_mkv_mux(self):
        sr = 48000
        x = np.zeros((2 * sr, 2), np.float32); x[sr // 2:sr // 2 + 24] = 0.9
        name, extra = audio.ENC['opus']
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, 'c.' + audio.EXT['opus']); m = os.path.join(td, 'c.mkv')
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(sr), '-ch_layout', 'stereo', '-i', '-',
                            '-c:a', name, *extra, '-b:a', '160000', f], input=x.tobytes(), check=True)
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', f, '-c', 'copy', m], check=True)
            for g in (f, m):
                y = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', g, '-ac', '1', '-f', 'f32le', '-'],
                                                 capture_output=True, check=True).stdout, np.float32)
                self.assertLessEqual(abs(int(np.argmax(np.abs(y))) - sr // 2), 48, g)


if __name__ == '__main__':
    unittest.main()
