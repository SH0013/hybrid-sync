"""Dialogue continuity and audio-only reconstruction regression cases."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from types import SimpleNamespace

import numpy as np

from hybridsync import audio, audioqa, continuity as C, retime as RT, synccheck as SC

SR = C.SR


def signal(n):
    t = np.arange(n) / SR
    return (0.15 * np.sin(2 * np.pi * (210*t + 190*t*t))).astype('f')[:, None]


class Dialogue(unittest.TestCase):
    def test_quiet_spot_after_true_gap_must_not_replay_dialogue(self):
        # An edit at 8 s estimated at 10 s. Left audio after 8 s would play
        # the next phrase early, then the video fill would play it again.
        sr = 4000
        src = np.random.default_rng(7).normal(0, 500., 20 * sr)
        ref = np.r_[src[:8*sr], np.zeros(sr//2), src[8*sr:]]
        segs = [(0, 10, 0), (10, 10.5, None), (10.5, 20, -.5)]
        fixed = C.matched_fills(segs, 1., ref, src, sr)
        self.assertLessEqual(fixed[0][1], 8.)
        self.assertEqual(fixed[1], (fixed[0][1], fixed[2][0], None))
        self.assertGreater(fixed[2][0], 10.5)
        self.assertEqual(C.matched_fills(segs, 1., ref, np.zeros_like(src), sr), segs)

    def test_short_gap_uses_only_enabled_matching_soundtrack(self):
        n = round(.49 * SR)
        tel = {'language': 'tel'}
        v = {'audio': [tel]}
        self.assertTrue(RT.use_video_fill(v, tel, n, True))
        self.assertFalse(RT.use_video_fill(None, tel, n, True))
        self.assertFalse(RT.use_video_fill(v, {'language': 'tam'}, n, True))
        self.assertFalse(RT.use_video_fill({}, {}, n, True))
        self.assertFalse(RT.use_video_fill(v, tel, n, False))
        x = signal(n)
        y = RT.hole_pcm(n, 1, -x, -x, fill=x)
        np.testing.assert_array_equal(y[480:-480], x[480:-480])

    def test_dvd_speed_without_vocal_reprocessing(self):
        self.assertEqual(RT.tempo_filters(.95984, 1., 'options'), ['atempo=0.95984000'])
        self.assertEqual(RT.tempo_filters(1., 1., 'options'), [])
        self.assertEqual(RT.tempo_filters(.96, .96, 'options'), ['asetrate=46080', 'aresample=48000'])

    def test_frame_timeline_uses_native_source_rate(self):
        spans = audio.source_spans([(0, 25, 0), (25, 50, 30)], .1, 25)
        self.assertAlmostEqual(spans[0][1], 1.1)
        self.assertAlmostEqual(spans[1][0], 1.3)
        with self.assertRaisesRegex(SystemExit, 'DO NOT DELIVER'):
            audio.source_spans([(0, 25, 0), (25, 50, 20)], .1, 25)

    def test_interrupted_speech_is_a_review_prompt(self):
        x = signal(2 * SR)
        x[SR:SR + SR // 3] *= .001
        ok, lines = C.inspect(x, [1.], [dict(bridged=[[1., .333]])], 0)
        self.assertTrue(ok, lines)
        self.assertTrue(any('REVIEW possible speech' in line for line in lines), lines)

    def test_short_gap_needs_entire_offset(self):
        self.assertTrue(SC.short_gaps([(0, 10, 0), (10, 10.4, None), (10.4, 20, -0.8)]))
        self.assertFalse(SC.short_gaps([(0, 10, 0), (10, 10.4, None), (10.4, 20, -0.4005)]))

    def test_moved_scene_vs_nonadjacent_duplicate(self):
        C.audit([(10, 20, 0), (0, 10, 10), (20, 25, 20)])
        with self.assertRaisesRegex(SystemExit, '400.0 ms'):
            C.audit([(10, 20, 0), (0, 10, 10), (19.6, 25, 20)])

    def test_bridge_does_not_replay_either_side(self):
        n = int(.4 * SR)
        left, right = np.split(signal(2 * n), 2)
        bridge = RT.hole_pcm(n, 1, right, left, xref=left[-4800:], yref=right[:4800])
        for a, b in [(bridge[480:4800], right[480:4800]), (bridge[-4800:-480], left[-4800:-480])]:
            self.assertLess(abs(np.corrcoef(a[:, 0], b[:, 0])[0, 1]), 0.3)
        x = np.vstack([left, bridge, right])
        self.assertFalse(audioqa.dropouts(x))
        self.assertTrue(C.inspect(x, [.4, .8], [], 0)[0])

    def test_direct_cut_needs_quiet_on_both_sides(self):
        segs = [(0, 4, 0), (4, 8, 1)]
        env = np.full(1000, -1.)
        env[402:405] = -3
        self.assertEqual(C.place_cuts(segs, env, 1, [])[0], segs)
        env[502:505] = -3
        out, edits = C.place_cuts(segs, env, 1, [])
        self.assertEqual(out, [(0, 4.03, 0), (4.03, 8, 1)])
        self.assertEqual(edits[0]['moved_ms'], 30)

    def test_gap_moves_as_a_unit(self):
        segs = [(0, 4, 0), (4, 4.25, None), (4.25, 8, -.25)]
        env = np.full(1000, -1.)
        env[395:398] = -4
        out, _ = C.place_cuts(segs, env, 1, [])
        self.assertEqual(out[1], (3.96, 4.21, None))
        self.assertEqual(out[0][1], out[2][0] + out[2][2])

    def test_drift_vs_step_and_weak_evidence(self):
        segs = [(0, 20, 0), (20, 40, .12)]
        self.assertFalse(C.ramps(segs, lambda t, g: 0 if t < 20 else .12))
        self.assertFalse(C.ramps(segs, lambda t, g: None))
        self.assertFalse(C.ramps([(0, 20, 0), (20, 40, 1)], lambda t, g: g))
        plans = C.ramps(segs, lambda t, g: .004 * (t - 5))
        self.assertAlmostEqual(plans[0]['tempo'], 1.004)
        self.assertEqual(C.apply_ramps(segs, plans), [(0, 5, 0), (5, 35, 0), (35, 40, .12)])

    def test_drift_replaces_false_hole(self):
        segs = [(0, 19.94, 0), (19.94, 20.06, None), (20.06, 40, -.12)]
        plans = C.ramps(segs, lambda t, g: -.004 * (t - 5))
        self.assertAlmostEqual(plans[0]['tempo'], .996)
        self.assertEqual(C.apply_ramps(segs, plans), [(0, 5, 0), (5, 35, 0), (35, 40, -.12)])

    def test_periodic_music_and_silence_are_not_unique_repeats(self):
        tone = np.sin(np.arange(3 * SR) * 440 * 2 * np.pi / SR)[:, None]
        self.assertIsNone(C.repeated(tone, 1.5))
        self.assertIsNone(C.repeated(tone * 0, 1.5))
        self.assertEqual(C.content(tone), 'tonal/music')
        self.assertEqual(C.content(tone * 0), 'quiet')

    def test_qa_fails_on_centre_replay_and_writes_listening_clip(self):
        x = np.random.default_rng(3).normal(0, .01, (3 * SR, 6)).astype('f')
        i, n = SR, 19201
        x[i:i+n, 2] = x[i-n:i, 2]
        with tempfile.TemporaryDirectory() as d:
            ok, lines = C.inspect(x, [1.], [], 1, d)
            self.assertFalse(ok, lines)
            with wave.open(os.path.join(d, 'listen_a1_48000.wav')) as f:
                self.assertEqual(f.getnchannels(), 6)

    def test_audit_failure_propagates_to_qa(self):
        ok, _ = C.inspect(signal(SR), [], [dict(source_spans=[[0, 2, 0], [1.8, 3, 2]])], 0)
        self.assertFalse(ok)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs FFmpeg')
class Render(unittest.TestCase):
    def test_delivered_repeat_fails_qa(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'repeat.wav')
            x = np.random.default_rng(11).normal(0, 800, SR * 3).astype('<i2')
            x[:4800] = x[-4800:] = 0
            x[SR:SR + 19200] = x[SR - 19200:SR]
            with wave.open(path, 'wb') as f:
                f.setparams((1, 2, SR, 0, 'NONE', 'not compressed'))
                f.writeframes(x.tobytes())
            with open(path + '.seams.json', 'w') as f:
                json.dump({'seams': [1.]}, f)
            np.testing.assert_array_equal(audioqa._decode(path, 0, 1), audioqa._decode(path, 0, 1, scratch=d))
            ok, lines = audioqa.check(path, seam_files=[path + '.seams.json'], report=path + '.md', scratch=d)
            self.assertFalse(ok)
            self.assertTrue(any('FAIL repeated waveform' in s for s in lines), lines)
            self.assertEqual(lines[-1], 'RESULT: DO NOT DELIVER')
            ok, lines = audioqa.check(path, seam_files=[path + '.missing.json'])
            self.assertFalse(ok)
            self.assertTrue(any('unreadable seam report' in line for line in lines))

    def test_passthrough_bridge(self):
        with tempfile.TemporaryDirectory() as d:
            w = lambda name: os.path.join(d, name)
            pcm = np.repeat(signal(4 * SR), 2, axis=1)
            for codec in ('ac3', 'eac3'):
                with self.subTest(codec=codec):
                    trk = dict(aindex=0, codec=codec, channels=2, layout='stereo', bitrate=192000)
                    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '2',
                                    '-i', '-', '-c:a', codec, '-b:a', '192k', w('source.' + codec)],
                                   input=pcm.tobytes(), check=True)
                    path = w('result.' + codec)
                    plan = [(0., 1.6, 0.), (1.6, 1.984, None), (1.984, 4.384, -.384)]
                    RT.passthrough_track({'path': w('source.' + codec)}, trk, plan, 4.384, path, 0.)
                    with open(path + '.seams.json') as f:
                        metadata = json.load(f)
                    self.assertEqual(metadata['bridged'], [1.6])
                    self.assertEqual(len(metadata['seams']), 2)
                    ok, lines = audioqa.check(path, seam_files=[path + '.seams.json'], video_dur=4.384)
                    self.assertTrue(ok, lines)

    def test_multichannel_local_tempo_and_duration(self):
        if 'rubberband' not in subprocess.check_output(['ffmpeg', '-hide_banner', '-filters'], text=True):
            self.skipTest('needs Rubber Band')
        with tempfile.TemporaryDirectory() as d:
            w = lambda name: os.path.join(d, name)
            cfg = {'audio': {'keep': 'all', 'codec': 'copy'}, 'movie': {'audio_language': 'tam'}}
            trk = dict(aindex=0, codec='ac3', channels=6, layout='5.1(side)', bitrate=448000)
            t = np.arange(21 * SR) / SR
            x = (2200 * np.sin(t * 2 * np.pi * 440)).astype('<i2')
            with wave.open(w('source.wav'), 'wb') as f:
                f.setparams((6, 2, SR, 0, 'NONE', 'not compressed'))
                f.writeframes(np.repeat(x[:, None], 6, axis=1).tobytes())
            RT.make_tracks(SimpleNamespace(w=w, cfg=cfg), dict(path=w('source.wav'), audio=[trk]),
                           [(0, 10, 0), (10, 20, .12)], 20, 1, SC.RB, 1, None, 0, None, 0,
                           measure=lambda t, g: .12 * (t - .5) / 19)
            path = w('retime_0.ac3')
            with open(path + '.seams.json') as f:
                plan = json.load(f)
            self.assertEqual(len(plan['ramps']), 1)
            self.assertAlmostEqual(plan['source_spans'][1][1], 19.62)
            self.assertEqual(audioqa._probe(path, 0)[0], 6)
            y = audioqa._decode(path, 0, 6)
            self.assertLessEqual(abs(len(y) - 20 * SR), 1536)
            self.assertEqual(np.argmax(abs(np.fft.rfft(y[SR:2*SR, 2]))), 440)
            ok, lines = audioqa.check(path, seam_files=[path + '.seams.json'], video_dur=20)
            self.assertTrue(ok, lines)
