"""Exercise the edited audio through actual FFmpeg decoding, encoding and muxing."""
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from hybridsync import audio, make, pcm, retime
from hybridsync.pcm import SR


class Boundaries(unittest.TestCase):
    def test_ambiguous_and_unrelated_frames(self):
        for a, b in [(np.ones(48), np.ones(48)), (np.zeros(48), np.zeros(48)),
                     (np.repeat([.9, .1, .9, .1], 12), np.repeat([.1, .9, .1, .9], 12))]:
            with self.assertRaises(retime.AmbiguousCut):
                retime.picture_boundary(a, b, 10, 1)

    def test_clear_edit_with_missing_frames(self):
        a = np.r_[np.ones(24), np.zeros(48)]
        self.assertEqual(retime.picture_boundary(a, a[::-1], 10, -1, 24), 11)

    def test_fractional_clock(self):
        self.assertEqual(pcm.speed_filters(.95984),
                         ['aresample=50000', 'asetrate=47992', 'aresample=48000'])

    def test_silent_audio_cannot_rescue_an_uncertain_cut(self):
        with self.assertRaises(retime.AmbiguousCut):
            retime._cut_by_sound(np.zeros(400), np.zeros(500), 0, 0, 3, 0, 1, require_support=True)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class Continuous(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.src = str(self.dir / 'input.wav')
        self.out = str(self.dir / 'track.flac')
        self.track = dict(codec='pcm_s16le', channels=2, layout='stereo', rate=SR,
                          aindex=0, language='tel', bitrate=1536000)
        self.source = dict(path=self.src, audio=[self.track], kind='audio_only', film_fps='24')
        self.data = np.zeros((8 * SR, 2), '<i2')
        self.data[SR // 2::SR, 0] = np.arange(1, 9) * 3000
        self.data[SR // 2 + 27::SR, 1] = -12000
        with wave.open(self.src, 'wb') as f:
            f.setparams((2, 2, SR, 0, 'NONE', ''))
            f.writeframes(self.data.tobytes())

    def samples(self, path):
        data = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:a:0',
                                        '-f', 's16le', '-'])
        return np.frombuffer(data, '<i2').reshape(-1, 2)

    def test_cut_insert_mux_and_packet_clock(self):
        project = Mock(cfg={'audio': {'keep': 'all', 'codec': 'flac'}, 'movie': {'audio_language': 'tel'}})
        project.w.side_effect = lambda name: str(self.dir / name)
        edits = [(0, 1, 0), (1, 2, 1), (2, 3, None), (3, 5, 0)]
        with patch('hybridsync.util.speech_envelope', return_value=np.empty(0)):
            tracks = retime.make_tracks(project, self.source, edits, 5, 1, '', 1, None, 0, None, 0)
        out = tracks[0]['file']
        self.assertEqual(tracks[0]['title'], 'FLAC 2.0')
        mux = str(self.dir / 'test.mkv')
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=64x64:r=24:d=5',
                        '-i', out, '-c:v', 'ffv1', '-c:a', 'copy', mux], check=True)
        self.assertEqual(make._md5(out), make._md5_stream(mux, '0:a:0'))
        info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a',
                           '-show_entries', 'stream=bits_per_raw_sample:packet=pts_time', '-of', 'json', mux]))
        self.assertEqual(int(info['streams'][0]['bits_per_raw_sample']), 24)
        pts = [float(p['pts_time']) for p in info['packets']]
        self.assertEqual(pts[0], 0)
        self.assertTrue(np.all(np.diff(pts) > 0))
        np.testing.assert_array_equal(self.samples(mux), np.concatenate(
            [self.data[:SR], self.data[2*SR:3*SR], np.zeros((SR, 2)), self.data[3*SR:5*SR]]))

    def test_conformed_markers(self):
        rate = .95984
        retime.build_track(self.source, dict(self.track, codec='flac'), [(0, 2, 0), (2, 6, 1)],
                           6, rate, self.out, 0, '', rate)
        x = self.samples(self.out)
        self.assertEqual(len(x), 6 * SR)
        for i in (0, 1, 3, 4, 5, 6):
            pos = round(((i + .5) / rate - (i >= 3)) * SR)
            self.assertEqual(np.argmax(abs(x[pos-10:pos+11, 0])), 10)

    def test_frame_timeline(self):
        audio.reencode(self.source, self.track, [(0, 24, 0), (24, 48, 48)], self.out, 'flac', 0, 0)
        np.testing.assert_array_equal(self.samples(self.out), np.concatenate([self.data[:SR], self.data[2*SR:3*SR]]))

    def test_contiguous_split_and_missing_packet_clock(self):
        # First marker sits inside the would-be crossfade. The next markers
        # follow both the track delay and an absent 32 ms packet.
        with patch.object(retime, 'pts_holes', return_value=[(1, 1.032)]):
            retime.build_track(self.source, dict(self.track, codec='flac'),
                               [(0, .51, 0), (.51, 2, 0), (2, 4, 1)], 4, 1, self.out, .012, '')
        x = self.samples(self.out)
        self.assertEqual(x[round(.512 * SR), 0], 3000)
        self.assertEqual(x[round(1.544 * SR), 0], 6000)
        self.assertEqual(x[round(2.544 * SR), 0], 12000)

    def test_tempo_state_and_backwards_scene(self):
        with pcm.Reader(self.src, 0, 2, ['atempo=0.95984000']) as reader:
            def read(a, n):
                return np.concatenate(list(reader.blocks(a, n)))
            first = read(-50, 3*SR + 80)
            proc = reader.proc
            second = read(3*SR, 4*SR)
            self.assertIs(proc, reader.proc)
            self.assertFalse(first[:50].any())
            np.testing.assert_array_equal(first[50:], read(0, 3*SR + 30))
        with pcm.Reader(self.src, 0, 2, ['atempo=0.95984000']) as ref:
            full = np.concatenate(list(ref.blocks(0, 7*SR)))
        np.testing.assert_array_equal(full, np.concatenate([first[50:-30], second]))

    def test_decode_failure_is_fatal(self):
        with pcm.Reader(self.src, 5, 2, []) as reader, self.assertRaisesRegex(SystemExit, 'DO NOT DELIVER'):
            list(reader.blocks(0, SR))
