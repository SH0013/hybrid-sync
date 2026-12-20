"""Checks for the rules every agent must follow: work folder, naming, audio QA. Run: python -m unittest discover tests"""
import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import workroot, naming, audioqa


class WorkFolder(unittest.TestCase):
    def test_system_temp_refused(self):
        with self.assertRaises(SystemExit): workroot.check(os.path.join(tempfile.gettempdir(), 'x'))

    def test_repo_refused(self):
        with self.assertRaises(SystemExit): workroot.check(os.path.join(workroot.REPO, 'scratch', 'a'))

    def test_next_to_video(self):
        d = os.path.join(os.path.expanduser('~'), 'Downloads', 'Video')
        self.assertEqual(workroot.check(os.path.join(d, workroot.WORK_NAME)), os.path.join(d, workroot.WORK_NAME))

    def test_subproject_work_dir_isolated(self):
        from hybridsync import config
        v = os.path.join(os.path.expanduser('~'), 'Downloads', 'Video', 'movie.mkv')
        p1 = os.path.join(os.path.expanduser('~'), 'Downloads', 'Video', 'ProjA', 'sources', '1_Audio')
        p2 = os.path.join(os.path.expanduser('~'), 'Downloads', 'Video', 'ProjB', 'sources', '1_Audio')
        self.assertNotEqual(config.project_work_dir(p1, v), config.project_work_dir(p2, v))
        self.assertTrue(config.project_work_dir(p1, v).endswith(os.path.join('ProjA', '1_Audio')))


class Naming(unittest.TestCase):
    def test_tag(self):
        self.assertEqual(naming.source_tag('[x] Sample.Film.2018.1080p.AMZN.WEB-DL.DDP2.0.mkv'), 'AMZN WEB-DL')
        self.assertEqual(naming.source_tag('Sample Film (2018) [1080p NF WEB-DL Telugu DDP5.1 AVC].mkv'), 'NF WEB-DL')
        self.assertEqual(naming.source_tag('Sample Max (2015) [1080p AMZN WEB-DL].mkv'), 'AMZN WEB-DL')
        self.assertEqual(naming.source_tag('Let It Be (1970) 1080p BluRay.mkv'), 'BluRay')
        self.assertEqual(naming.source_tag('Sample Wave (2016) 1080p BluRay.mkv'), 'BluRay')
        self.assertEqual(naming.source_tag('Movie (2024) 1080p MAX WEB-DL.mkv'), 'MAX WEB-DL')
        self.assertEqual(naming.source_tag('Movie (2024) 1080p IT WEB-DL.mkv'), 'IT WEB-DL')
        self.assertEqual(naming.source_tag('movie.mkv'), '')

    def test_name(self):
        self.assertEqual(naming.final_name('Sample Film', '2018', '1080p', 'AMZN WEB-DL', 'Telugu DDP 5.1 + DDP 2.0'),
                         'Sample Film (2018) [1080p AMZN WEB-DL] [Telugu DDP 5.1 + DDP 2.0]')
        self.assertEqual(naming.final_name('X', '', '720p', '', 'Tamil DD 5.1'), 'X [720p] [Tamil DD 5.1]')


class AudioQA(unittest.TestCase):
    def tone(self, f, ph=0.0, n=480000):
        t = np.arange(n) / 48000
        return 0.1 * np.sin(2 * np.pi * f * t + ph)

    def test_hard_splice_flagged_continuous_ok(self):
        x = np.concatenate([self.tone(220)[:240000], self.tone(331, 1.0)[240000:]])
        bad = audioqa.seam_scan(np.stack([x] * 2, 1).astype('f4'), [5.0])
        self.assertTrue(bad[0][3])
        ok = audioqa.seam_scan(np.stack([self.tone(220)] * 2, 1).astype('f4'), [5.0])
        self.assertFalse(ok[0][3])

    def test_dropout_found(self):
        x = np.stack([self.tone(220)] * 2, 1).astype('f4'); x[240000:240300] = 0
        self.assertEqual(len(audioqa.dropouts(x)), 1)


class ChildProcessTemp(unittest.TestCase):
    def test_child_keeps_real_system_temp(self):
        """make runs each stage in a child process that inherits the redirected TEMP; it must still accept the work folder."""
        import subprocess
        work = os.path.join(os.path.expanduser('~'), 'Downloads', 'Video', workroot.WORK_NAME, 'x')
        env = {**os.environ, 'TEMP': work, 'TMP': work, workroot.SYS_TEMP_ENV: workroot._SYS_TEMP}
        code = 'import sys; from hybridsync import workroot; workroot.check(sys.argv[1]); print(workroot._SYS_TEMP)'
        p = subprocess.run([sys.executable, '-c', code, work], env=env, cwd=workroot.REPO, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(os.path.normcase(p.stdout.strip()), os.path.normcase(workroot._SYS_TEMP))


class Holes(unittest.TestCase):
    """Footage the audio source lacks: never digital silence inside loud audio, never a hard step."""
    def setUp(self):
        from hybridsync import retime
        self.rt = retime; self.SR = retime.SR

    def noise(self, n, seed):
        return (0.1 * np.random.default_rng(seed).standard_normal((n, 2))).astype('f4')

    def test_plan_pieces(self):
        p = self.rt.plan_pieces([(0, 10, 1.0), (10.5, 20, 2.0), (20, 21, None), (22, 30, 3.0)], 31)
        SR = self.SR
        self.assertEqual(p, [(0, 10 * SR, 1.0), (10 * SR, int(10.5 * SR), None), (int(10.5 * SR), 20 * SR, 2.0),
                             (20 * SR, 22 * SR, None), (22 * SR, 30 * SR, 3.0), (30 * SR, 31 * SR, None)])
        self.assertEqual(p[-1][1], 31 * SR)

    def test_short_hole_bridged(self):
        n = int(0.5 * self.SR); t, h = self.noise(n, 1), self.noise(n, 2)
        y = self.rt.hole_pcm(n, 2, t, h, None)
        self.assertEqual(len(audioqa.dropouts(np.vstack([self.noise(self.SR, 3), y, self.noise(self.SR, 4)]))), 0)
        self.assertTrue(np.allclose(y[0], t[0], atol=1e-3))           # starts as the previous piece's continuation
        self.assertTrue(np.allclose(y[-1], h[-1], atol=1e-3))         # ends as the next piece's pre-roll

    def test_long_hole_fill_crossfaded(self):
        n = 4 * self.SR; k = self.rt.side_len(n); f = self.noise(n, 5)
        t, h = self.noise(k, 6), self.noise(k, 7)
        y = self.rt.hole_pcm(n, 2, t, h, f)
        self.assertEqual(k, int(self.rt.XF_JOIN * self.SR))
        self.assertTrue(np.allclose(y[k:n - k], f[k:n - k]))
        self.assertTrue(np.allclose(y[0], t[0], atol=1e-3)); self.assertTrue(np.allclose(y[-1], h[-1], atol=1e-3))
        x = np.vstack([self.noise(self.SR, 8), y, self.noise(self.SR, 9)])
        self.assertEqual(len(audioqa.dropouts(x)), 0)

    def test_long_hole_without_fill_fades_to_silence(self):
        n = 4 * self.SR; k = self.rt.side_len(n)
        y = self.rt.hole_pcm(n, 2, self.noise(k, 1), self.noise(k, 2), None)
        self.assertTrue(np.all(y[k:n - k] == 0)); self.assertLess(float(np.abs(y[k - 1]).max()), 0.02)

    def test_dts_passthrough_falls_back_on_interior_short_holes(self):
        # DTS cannot crossfade/bridge short holes (< MIN_FILL) in passthrough: leaving digital silence fails audio QA
        short_hole = [(0.0, 10.0, 1.0), (10.0, 10.5, None), (10.5, 20.0, 1.5)]
        long_hole = [(0.0, 10.0, 1.0), (10.0, 12.0, None), (12.0, 20.0, 3.0)]
        edge_gap = [(0.0, 0.5, None), (0.5, 20.0, 1.0), (20.0, 20.4, None)]
        no_holes = [(0.0, 10.0, 1.0), (10.0, 20.0, 2.0)]
        self.assertFalse(self.rt._can_passthrough({'codec': 'dts'}, short_hole, 20.0, 1.001, 'copy'))
        self.assertTrue(self.rt._can_passthrough({'codec': 'ac3'}, short_hole, 20.0, 1.001, 'copy'))
        self.assertTrue(self.rt._can_passthrough({'codec': 'eac3'}, short_hole, 20.0, 1.001, 'copy'))
        self.assertTrue(self.rt._can_passthrough({'codec': 'dts'}, long_hole, 20.0, 1.001, 'copy'))
        self.assertTrue(self.rt._can_passthrough({'codec': 'dts'}, edge_gap, 20.4, 1.001, 'copy'))
        self.assertTrue(self.rt._can_passthrough({'codec': 'dts'}, no_holes, 20.0, 1.001, 'copy'))


class SubtitlesAndState(unittest.TestCase):
    def test_clean_line_preserves_valid_words(self):
        from hybridsync import subs
        for line in ('What is the plan', 'I will return', 'Strike the iron', 'dead men', 'my men', 'Part VII'):
            self.assertEqual(subs.clean_line(line), line)
        self.assertEqual(subs.clean_line('11m 0k, donlt worry'), "I'm Ok, don't worry")
        self.assertEqual(subs.clean_line('What t irne is it'), 'What time is it')

    def test_tidy_cues_and_reading_stats(self):
        from hybridsync import subs
        cues = [
            [1.0, 1.4, 'Hi ..'],
            [3.0, 4.0, '- Who? - Me.'],
            [6.0, 6.5, 'First'],
            [6.7, 7.2, 'Second'],
            [10.0, 12.0, 'This is a rather long single subtitle line that should wrap evenly into two lines'],
        ]
        out = subs.tidy_cues(cues)
        self.assertEqual(out[0][2], 'Hi...')
        self.assertAlmostEqual(out[0][1] - out[0][0], 1.0, places=2)
        self.assertEqual(out[1][2], '- Who?\n- Me.')
        self.assertAlmostEqual(out[2][1], 6.68, places=2)  # capped 20 ms before next cue
        self.assertIn('\n', out[4][2])
        u1, _ = subs.reading_stats(out)
        self.assertEqual(u1, 1)  # only cue 2 (0.68 s) could not reach 1.0 s due to next cue

    def test_audioqa_parse_hms(self):
        self.assertAlmostEqual(audioqa._parse_hms('02:23:32.420000000'), 8612.42, places=2)
        self.assertAlmostEqual(audioqa._parse_hms('123.5'), 123.5, places=2)
        self.assertIsNone(audioqa._parse_hms('N/A'))

    def test_video_chunk_edges_without_cv2(self):
        from hybridsync import video
        class Dummy:
            cfg = {'video': {}}
        edges = video.chunk_edges(Dummy(), 24 * 60 * 25)
        self.assertEqual(edges[0], 0)
        self.assertEqual(edges[-1], 24 * 60 * 25)


class CadenceAndProbe(unittest.TestCase):
    def test_cadence_helpers_and_validate_inputs(self):
        from types import SimpleNamespace
        from hybridsync import cadence
        self.assertEqual(cadence._even(1071), 1070)
        self.assertEqual(cadence.res_label(2560, 1070), '1440p')
        self.assertEqual(cadence.res_label(3840, 1606), '2160p')
        self.assertEqual(cadence.res_label(1920, 804), '1080p')
        bad = SimpleNamespace(video=__file__, audio=[__file__ + '.missing'], subs=None, chapters=None, cover=None)
        with self.assertRaises(SystemExit):
            cadence.validate_inputs(bad)
        ok = SimpleNamespace(video=__file__, audio=[__file__], subs=__file__, chapters=None, cover=None)
        cadence.validate_inputs(ok)

    def test_cadence_scale_srt_and_ffmeta(self):
        from hybridsync import cadence
        with tempfile.TemporaryDirectory() as d:
            s_in = os.path.join(d, 'in.srt')
            s_out = os.path.join(d, 'out.srt')
            with open(s_in, 'w', encoding='utf-8') as f:
                f.write('1\n00:00:24,000 --> 00:00:48,000\nHello\n')
            cadence._scale_srt(s_in, s_out, 25 / 24)
            with open(s_out, encoding='utf-8') as f:
                txt = f.read()
            self.assertIn('00:00:25,000 --> 00:00:50,000', txt)

            c_in = os.path.join(d, 'in.ffmeta')
            c_out = os.path.join(d, 'out.ffmeta')
            with open(c_in, 'w', encoding='utf-8') as f:
                f.write(';FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=24000\nEND=48000\n')
            cadence._scale_ffmeta(c_in, c_out, 25 / 24)
            with open(c_out, encoding='utf-8') as f:
                ctxt = f.read()
            self.assertIn('START=25000', ctxt)
            self.assertIn('END=50000', ctxt)

    def test_probe_drop_dup_ratio(self):
        from unittest.mock import patch
        from hybridsync import probe
        # Build 125 frames (5 cycles of 25): smooth linear ramp, then drop+dup at slot 10 mod 25
        def make_stream(drop_dup):
            frames = []
            val = 0.0
            for i in range(125):
                if drop_dup and i % 25 == 10:
                    val += 4.0   # skipped frame (2x jump)
                elif i % 25 == 11:
                    pass         # exact duplicate (0x jump)
                else:
                    val += 2.0
                frames.append(np.full(96 * 54, int(val) % 256, dtype=np.uint8))
            return b''.join(f.tobytes() for f in frames)

        class R:
            def __init__(self, b): self.stdout = b

        with patch('hybridsync.probe.subprocess.run', return_value=R(make_stream(True))):
            self.assertGreater(probe.drop_dup_ratio('x.mkv', [100]), 1.5)
        with patch('hybridsync.probe.subprocess.run', return_value=R(make_stream(False))):
            self.assertLess(probe.drop_dup_ratio('x.mkv', [100]), 1.2)


class AspectAndNoWarpTimeline(unittest.TestCase):
    def test_common_crop_matches_wider_source(self):
        from hybridsync import fingerprint
        v = {'width': 1920, 'height': 818, 'crop': '1920:818:0:0', 'sar': '1:1'}
        a = {'width': 1920, 'height': 876, 'crop': '1920:876:0:0', 'sar': '1:1'}
        self.assertEqual(fingerprint.common_crop(v, a), '1792:818:64:0')
        self.assertEqual(fingerprint.common_crop(a, v), '1920:876:0:0')
        self.assertEqual(fingerprint.common_crop_for_output(v, a, crop_bars=True), '1792:818:64:0')
        # Matching aspect ratios stay untouched
        v2 = {'width': 1920, 'height': 816, 'crop': '1920:816:0:0', 'sar': '1:1'}
        self.assertEqual(fingerprint.common_crop(v, v2), '1920:818:0:0')
        self.assertIsNone(fingerprint.common_crop_for_output(v, v2, crop_bars=True))

    def test_restretch_1to1_shifts_freezes_and_passes_sync_sweep(self):
        from hybridsync import timeline
        rng = np.random.default_rng(42)
        N = 180
        # Three distinct 60-frame shots with rich random frame textures so shifts are unambiguous
        base = rng.integers(20, 235, size=(N + 10, 576), dtype=np.uint8)
        A8 = base[:N].copy()
        V8 = base[:N].copy()
        # Shot 2 (frames 60..120) shifted by +3 frames in V relative to initial hk
        V8[63:123] = A8[60:120]
        # Tiny 4-frame non-gap A fill (120..124) where V has no frames (bounded by a cut at 124) should freeze onto V
        da = np.full(N, 5.0, dtype=np.float32); da[60] = 50.0; da[120] = 50.0; da[124] = 50.0
        dv = np.full(N, 5.0, dtype=np.float32); dv[63] = 50.0; dv[124] = 50.0
        mode = np.ones(N, dtype=np.int8)
        hk = np.arange(N, dtype=np.int64)
        lut = np.zeros(N, dtype=np.int16)
        mode[120:124] = 2; hk[120:124] = -1
        st = timeline._restretch_1to1(mode, hk, lut, V8, A8, dv, da, min_sim=0.55, freeze_max=12)
        self.assertEqual(st['shifted'], 1)
        self.assertEqual(st['frozen'], 1)
        self.assertTrue((mode[60:120] == 1).all())
        self.assertTrue(np.array_equal(hk[60:120], np.arange(63, 123)))
        self.assertTrue((mode[120:124] == 1).all())
        # Zero mid-shot reversals and zero sync_sweep failures
        V = timeline._nz(V8.astype(np.float32)); A = timeline._nz(A8.astype(np.float32))
        self.assertEqual(len(timeline._sync_sweep(V, A, mode, hk)), 0)


if __name__ == '__main__':
    unittest.main()
