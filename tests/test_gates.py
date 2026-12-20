"""Source scan, plan gates and every-frame scan on synthetic data (no video files). Run: python -m unittest discover tests"""
import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import framescan, gates, sourcescan

FPS = 24000 / 1001
rng = np.random.default_rng(7)


class SourceScan(unittest.TestCase):
    def steps(self, n=720):
        return (5 + rng.normal(0, 0.4, n)).astype(np.float32)

    def test_clean_film_has_no_cadence(self):
        self.assertEqual(sourcescan.cadence(self.steps())[0], None)

    def test_drop_every_25(self):                     # 25/24 speed-up made by dropping a frame each second
        d = self.steps(); d[::25] *= 2.0
        kind, cyc, _ = sourcescan.cadence(d)
        self.assertEqual((kind, cyc), ('drop', 25))

    def test_repeat_every_5(self):                    # 3:2 pulldown kept as duplicates
        d = self.steps(); d[::5] = 0.01
        kind, cyc, _ = sourcescan.cadence(d)
        self.assertEqual((kind, cyc), ('repeat', 5))
        self.assertAlmostEqual(sourcescan.repeat_share(d), 0.2, places=2)

    def test_still_footage_not_judged(self):
        self.assertEqual(sourcescan.cadence(np.full(720, 0.1, np.float32))[0], 'static')

    def row(self, t, cad=None, cyc=0, il=0.0, rep=0.0):
        return {'t': t, 'frames': 720, 'interlaced': il, 'cadence': cad, 'cycle': cyc, 'ratio': 1.0, 'repeats': rep}

    def test_summary_names_the_drop_reels(self):   # a 4K master: two reels at 25/24, the rest clean
        rows = [self.row(t) for t in range(0, 9000, 150)]
        for r in rows:
            if 3000 <= r['t'] <= 4200: r.update(cadence='drop', cycle=25)
        issues, _ = sourcescan.summarize(rows)
        self.assertEqual(len(issues), 1)
        self.assertIn('every 25', issues[0]); self.assertIn('0:50:00', issues[0]); self.assertIn('mixes cadences', issues[0])

    def test_summary_field_blended(self):
        rows = [self.row(t, il=0.6) for t in range(0, 3000, 150)]
        for r in rows: r['after_ivtc'] = 0.27
        issues, _ = sourcescan.summarize(rows)
        self.assertTrue(any('field-blended' in i for i in issues), issues)

    def test_summary_clean(self):
        self.assertEqual(sourcescan.summarize([self.row(t) for t in range(0, 3000, 150)])[0], [])

    def test_soft_pulldown_film_decodes_without_repeats(self):
        """Thalapathi's NTSC remux: 24p film on 2:3 timestamps (33/50 ms), tagged at a higher rate. A CFR decode at the
        tag padded it with a repeat every 5 frames and the brief told agents to decimate real film frames."""
        import shutil, subprocess
        if not shutil.which('ffmpeg'): self.skipTest('ffmpeg not on PATH')
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'pulldown.mkv')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=160x120:rate=60,trim=duration=6',
                            '-vf', r"select='eq(mod(n\,5)\,0)+eq(mod(n\,5)\,2)'", '-fps_mode', 'passthrough',
                            '-c:v', 'libx264', '-preset', 'ultrafast', f], check=True)
            r = sourcescan._window(f, 0, 5, idet=False)
        self.assertLessEqual(abs(r['frames'] - 120), 2, r)
        self.assertNotEqual(r['cadence'], 'repeat', r)


def cube(path, f, n=9):
    with open(path, 'w') as h:
        h.write(f'LUT_3D_SIZE {n}\n')
        for b in range(n):
            for g in range(n):
                for r in range(n):
                    h.write(' '.join(f'{f(x / (n - 1)):.5f}' for x in (r, g, b)) + '\n')


class Grade(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.d = self.td.name

    def tearDown(self):
        self.td.cleanup()

    def test_identity_lut_passes_lifted_fails(self):
        ok, bad = os.path.join(self.d, 'id.cube'), os.path.join(self.d, 'milky.cube')
        cube(ok, lambda x: x); cube(bad, lambda x: 0.08 + 0.92 * x)
        self.assertEqual(gates.lut_problems(ok), [])
        p = gates.lut_problems(bad)
        self.assertTrue(any('lifts black' in x for x in p) and any('milky' in x for x in p), p)

    def test_scene_brightening_with_black_held_passes(self):
        # example LUT: 0 -> 0.018, 0.2 -> 0.295, 0.5 -> 0.563: a darker fill brightened to the main copy
        bright, flat = os.path.join(self.d, 'bright.cube'), os.path.join(self.d, 'flat.cube')
        cube(bright, lambda x: 0.01 + 0.99 * x ** 0.78)
        cube(flat, lambda x: 0.01 + 1.45 * x if x <= 0.2 else (0.30 + (x - 0.2) * 0.2 / 0.3 if x <= 0.5 else x))
        self.assertEqual(gates.lut_problems(bright), [])
        self.assertTrue(any('milky' in x for x in gates.lut_problems(flat)))

    def test_majority_regrade_refused_when_brief_says_keep(self):
        mode, kept = np.ones(1000, np.int8), np.arange(1000)
        keep = {'output': {'grade': 'keep the WEB grade'}}
        m = {'grade': 'audio', 'shot_fix': True}
        self.assertTrue(gates.grade_problems(keep, m, mode, kept, self.d))
        self.assertEqual(gates.grade_problems({'output': {'grade': 'match the DVD colours'}}, m, mode, kept, self.d), [])
        mode2 = np.full(1000, 2, np.int8)                # the audio source's picture is the majority
        self.assertTrue(gates.grade_problems(keep, {'grade': 'video', 'luts': {}}, mode2, kept, self.d))


class Timeline(unittest.TestCase):
    N = 3000

    def plan(self):
        n = self.N
        return (np.ones(n, np.int8), np.arange(n), np.zeros(n, np.int32), np.arange(n),
                np.zeros(n, np.float32), np.zeros(n, np.float32))

    def run_(self, mode, hk, lut, kept, da, dv):
        return gates.timeline_problems(mode, hk, lut, kept, da, dv, FPS)

    def test_clean(self):
        self.assertEqual(self.run_(*self.plan()), ([], []))

    def test_short_fill_inside_a_shot_is_a_flash(self):
        mode, hk, lut, kept, da, dv = self.plan()
        mode[1000:1010] = 2; hk[1000:1010] = -1
        e, _ = self.run_(mode, hk, lut, kept, da, dv)
        self.assertTrue(any('flash of the other source' in x for x in e), e)

    def test_fill_on_shot_cuts_is_fine(self):
        mode, hk, lut, kept, da, dv = self.plan()
        mode[1000:1100] = 2; hk[1000:1100] = -1; da[[1000, 1100]] = 60
        hk[1100:] += 300; dv[1400] = 60                  # the video source resumes after a cut of its own
        self.assertEqual(self.run_(mode, hk, lut, kept, da, dv)[0], [])

    def test_rewind_and_long_freeze(self):
        mode, hk, lut, kept, da, dv = self.plan()
        hk[500:] -= 5
        hk[2000:2020] = hk[1999]
        e, _ = self.run_(mode, hk, lut, kept, da, dv)
        self.assertTrue(any('jumps back' in x for x in e), e)
        self.assertTrue(any('freezes 20 frames' in x for x in e), e)

    def test_switch_storm(self):
        mode, hk, lut, kept, da, dv = self.plan()
        for s in range(100, 1400, 120):                  # 11 fills in under a minute, each on cuts
            mode[s:s + 60] = 2; hk[s:s + 60] = -1; lut[s:s + 60] = 1
        e, _ = self.run_(mode, hk, lut, kept, da, dv)
        self.assertTrue(any('source switches within a minute' in x for x in e), e)


class CloseInShotFlashes(unittest.TestCase):
    def test_v_has_the_frames(self):                 # case 1:37-1:58: 30-frame A stretches inside source B shots
        from hybridsync.timeline import close_inshot_flashes
        n = 400
        mode, hk, lut, dv = np.ones(n, np.int8), np.arange(n), np.zeros(n, np.int32), np.zeros(n, np.float32)
        mode[100:130] = 2; hk[100:130] = -1                     # V has frames 100..129: exact
        mode[200:228] = 2; hk[200:228] = -1; hk[228:] += 2      # V has 30 frames for 28 slots: spread
        mode[300:330] = 2; hk[300:330] = -1; lut[300:330] = 4   # a restored scene: untouched
        self.assertEqual(close_inshot_flashes(mode, hk, lut, dv, 48), 2)
        self.assertTrue((mode[100:130] == 1).all() and (hk[100:130] == np.arange(100, 130)).all())
        self.assertTrue((np.diff(hk[199:229]) >= 1).all())       # no rewinds, no holds
        self.assertTrue((mode[300:330] == 2).all())
        e, _ = gates.timeline_problems(mode, hk, lut, np.arange(n), np.zeros(n, np.float32), dv, FPS)
        self.assertFalse(any('flash' in x for x in e), e)

    def test_v_lacks_the_frames_other_copy_takes_the_shot(self):   # Example: source B cut 1.25 s out of shots
        from hybridsync.timeline import close_inshot_flashes
        n = 600
        mode, hk, lut, dv = np.ones(n, np.int8), np.arange(n), np.zeros(n, np.int32), np.zeros(n, np.float32)
        da = np.zeros(n, np.float32); da[[200, 400]] = 60              # the shot is 200..399 on the output
        mode[300:330] = 2; hk[300:330] = -1; hk[330:] -= 30            # V jumps straight on: it lacks those frames
        self.assertEqual(close_inshot_flashes(mode, hk, lut, dv, 48, da=da, max_shot=480), 1)
        self.assertTrue((mode[200:400] == 2).all() and (mode[:200] == 1).all() and (mode[400:] == 1).all())
        e, _ = gates.timeline_problems(mode, hk, lut, np.arange(n), da, dv, FPS)
        self.assertEqual(e, [])

    def test_cut_between_is_left(self):
        from hybridsync.timeline import close_inshot_flashes
        n = 200
        mode, hk, lut, dv = np.ones(n, np.int8), np.arange(n), np.zeros(n, np.int32), np.zeros(n, np.float32)
        mode[100:130] = 2; hk[100:130] = -1; dv[115] = 60       # V cuts inside, but has exactly these 30 frames
        self.assertEqual(close_inshot_flashes(mode, hk, lut, dv, 48), 1)   # a flash-cut shot: same edit, use V
        mode[100:130] = 2; hk[100:130] = -1; hk[130:] += 10     # V cuts inside and has 40 frames: another edit
        self.assertEqual(close_inshot_flashes(mode, hk, lut, dv, 48), 0)


class AnchorLevels(unittest.TestCase):
    def test_lifted_fill_black_is_pinned_to_the_main_copy(self):
        from hybridsync import match
        yy, xx = np.mgrid[0:match.PH, 0:match.PW]
        g = 127.5 + 127.5 * np.sin(xx / 23.0) * np.cos(yy / 17.0)          # smooth, full 0..255 range
        V = np.repeat(g[..., None], 3, 2).round().astype(np.uint8)
        A = (18 + 0.85 * V.astype(np.float32)).astype(np.uint8)          # the fill: grey blacks, dim whites
        p = np.array([0.0, 0.0, match.PW, match.PH])
        ident = lambda Z: np.clip(np.asarray(Z, np.float64), 0, 255)
        m = match.anchor_levels(ident, [(V, [A])], p)
        self.assertLess(abs(float(m(np.array([[18.0, 18.0, 18.0]]))[0, 0]) - 0.0), 4)
        self.assertLess(abs(float(m(np.array([[235.0, 235.0, 235.0]]))[0, 0]) - 255.0), 4)
        mid = float(m(np.array([[127.0, 127.0, 127.0]]))[0, 0]); self.assertAlmostEqual(mid, 127.0, delta=1)


class FillFraming(unittest.TestCase):
    def test_zoom_rect_follows_the_tilt(self):
        from hybridsync import match
        A = {'width': 1920, 'height': 876}
        early = np.array([-77.49, 17.22, 2066.4, 880.4])          # example 0:09: source A top = source B row -16
        late = early + np.array([0, -51.7, 0, 0])                  # 1:50: source A top = source B row +32
        self.assertEqual(match.zoom_rect(early, A), [0.0, 48.0, 1920.0, 818.0])
        self.assertEqual(match.zoom_rect(late, A)[1], 0.0)          # clamped inside source A frame

    def test_geometry_for_picks_the_region(self):
        from hybridsync.video import geometry_for
        m = {'geometry': [0, 48, 1920, 818], 'geometry_at': [[0, 1000, [0, 48, 1920, 818]], [1000, 10 ** 9, [0, 2, 1920, 818]]]}
        self.assertEqual(geometry_for(m, 500)['geometry'][1], 48)
        self.assertEqual(geometry_for(m, 5000)['geometry'][1], 2)
        self.assertEqual(geometry_for({'geometry': [1, 2, 3, 4]}, 5)['geometry'], [1, 2, 3, 4])


class RefineShots(unittest.TestCase):
    def test_broken_shots_found(self):
        from hybridsync.timeline import broken_shots
        n = 600
        mode, hk, lut = np.ones(n, np.int8), np.arange(n), np.zeros(n, np.int32)
        da = np.zeros(n, np.float32); da[[100, 300, 500]] = 60
        hk[150:156] = hk[149]; hk[156:] += 6                 # skip then hold inside shot 100-300
        mode[350:380] = 2; hk[350:380] = -1                  # plain A inside shot 300-500
        self.assertEqual(broken_shots(mode, hk, lut, da, 1000), [(100, 300), (300, 500)])

    def test_constant_offset_found_in_static_footage(self):
        from hybridsync.timeline import best_shot_offset
        r = np.random.default_rng(1)
        base = r.normal(size=(1, 256)); drift = r.normal(size=(1, 256))
        V = base + 0.05 * np.arange(300)[:, None] * drift + 0.01 * r.normal(size=(300, 256))
        V = (V - V.mean(1, keepdims=True)); V /= np.linalg.norm(V, axis=1, keepdims=True)
        A = V[137:237] + 0.002 * r.normal(size=(100, 256))
        A = (A - A.mean(1, keepdims=True)); A /= np.linalg.norm(A, axis=1, keepdims=True)
        off, mean, worst = best_shot_offset(A, V)
        self.assertEqual(off, 137); self.assertGreater(mean, 0.99)

    def test_static_shot_keeps_the_neighbours_offset(self):
        from hybridsync.timeline import best_shot_offset
        r = np.random.default_rng(2)
        f = r.normal(size=(1, 256)); f -= f.mean(); f /= np.linalg.norm(f)
        V = np.repeat(f, 300, 0); A = np.repeat(f, 100, 0)            # nothing moves: every offset fits
        self.assertEqual(best_shot_offset(A, V, prior=150)[0], 150)


class Detours(unittest.TestCase):
    def test_skip_then_hold_is_shown_in_order(self):     # case 1:45:43: +5 then 4 holds
        from hybridsync.timeline import straighten_detours
        n = 200
        mode, hk, dv = np.ones(n, np.int8), np.arange(n), np.zeros(n, np.float32)
        hk[100:105] = [104, 105, 105, 105, 105]; hk[105:] = np.arange(105, 200) + 1 - 1
        hk[100:] = np.r_[[104, 104, 104, 104, 104], np.arange(105, 200)]
        self.assertEqual(straighten_detours(mode, hk, dv), 1)
        self.assertTrue((np.diff(hk) == 1).all())
        e, _ = gates.timeline_problems(mode, hk, np.zeros(n, np.int32), np.arange(n), np.zeros(n, np.float32), dv, FPS)
        self.assertEqual(e, [])


class CutRepeats(unittest.TestCase):
    def test_next_shot_shown_before_the_cut_is_held_instead(self):   # case 0:49:05: V 98-101 | 97...
        from hybridsync.timeline import fix_cut_repeats
        n = 200
        mode, dv, da = np.ones(n, np.int8), np.zeros(n, np.float32), np.zeros(n, np.float32)
        hk = np.r_[np.arange(0, 102), np.arange(97, 195)]     # A cuts at 102; V's own cut is at 97
        dv[97] = 60; da[102] = 60
        e, _ = gates.timeline_problems(mode, hk, np.zeros(n, np.int32), np.arange(n), da, dv, FPS)
        self.assertTrue(any('next shot' in x for x in e), e)
        self.assertEqual(fix_cut_repeats(mode, hk, dv), 1)
        self.assertTrue((hk[97:102] == 96).all() and hk[102] == 97)
        e, _ = gates.timeline_problems(mode, hk, np.zeros(n, np.int32), np.arange(n), da, dv, FPS)
        self.assertFalse(any('next shot' in x for x in e), e)


class ForeignOutput(unittest.TestCase):
    def test_fast_check_never_overwrites_another_projects_file(self):   # Example: two projects, one output name
        from hybridsync.mux import refuse_foreign_overwrite
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'Film [FAST CHECK].mkv')
            refuse_foreign_overwrite(out, {})                            # nothing there: fine
            open(out, 'wb').close()
            with self.assertRaises(SystemExit):
                refuse_foreign_overwrite(out, {'mux': {'file': os.path.join(d, 'other.mkv')}})
            refuse_foreign_overwrite(out, {'mux_fast': {'file': out}})   # our own earlier render: fine
            from hybridsync.mux import remember_output
            remember_output(d, out)                                      # still ours after --force cleared the state
            refuse_foreign_overwrite(out, {}, d)


class WiderMainCopy(unittest.TestCase):
    def test_geometry_past_the_fill_frame_fits_only_the_shared_area(self):
        from hybridsync import match
        rng2 = np.random.default_rng(3)
        A = rng2.integers(0, 255, (876, 1920, 3)).astype(np.uint8)
        p = np.array([-77.5, 17.2, 2066.7, 880.4])           # Example: source B shows 72 px more each side than source A
        V = np.clip(match.warp(A, p), 0, 255).astype(np.uint8)
        ins = match.inside_mask(p, 876, 1920)
        self.assertFalse(ins[:, :12].any()); self.assertTrue(ins[:-8, 30:-30].all())
        blocks = match.pair_blocks([(V, [A])], p)
        self.assertEqual(len(blocks), 1)
        a, v = blocks[0]
        self.assertLess(float(np.abs(a - v).mean()), 1.0)    # only true pairs: identical colours


class FrameScan(unittest.TestCase):
    def film(self, n=1500):
        x = np.arange(framescan.PX, dtype=np.float32)
        Y = np.stack([128 + 60 * np.sin(x * 0.3 + i * 0.05) + 30 * np.sin(x * 0.07 - i * 0.03) for i in range(n)])
        Y = np.clip(Y, 0, 255).astype(np.uint8)
        M = np.stack([Y.mean(1), np.full(n, 128.0), np.full(n, 128.0)], 1).astype(np.float32)
        return Y, M

    def test_clean_passes(self):
        ok, lines = framescan.analyse(*self.film(), FPS)
        self.assertTrue(ok, lines)

    def test_jump_and_snap_back(self):               # case 0:52: one frame from elsewhere, then back
        Y, M = self.film()
        Y[700] = Y[900]
        found = framescan.flashes(Y, FPS)
        self.assertEqual([(s, L) for s, L, _ in found], [(700, 1)])
        self.assertFalse(framescan.analyse(Y, M, FPS)[0])

    def test_three_frame_flash(self):
        Y, M = self.film()
        Y[400:403] = 255 - Y[400:403]
        self.assertIn((400, 3), [(s, L) for s, L, _ in framescan.flashes(Y, FPS)])

    def test_brightness_flash_is_noted_not_failed(self):
        Y, M = self.film()
        Y[600] = np.clip(Y[600].astype(np.int16) + 60, 0, 255).astype(np.uint8)
        found = framescan.flashes(Y, FPS)
        self.assertTrue(found and all(light for _, _, light in found), found)

    def test_montage_cuts_on_the_beat_are_not_a_pulse(self):   # fast-check example 1:12: a cut every 18 frames
        Y, M = self.film()
        for k, s in enumerate(range(0, len(M), 18)):
            M[s:s + 18, 2] += 6 if k % 2 else -6             # each shot its own colour, held to the next cut
        self.assertEqual(framescan.pulses(Y, M, FPS), [])

    def test_flash_cut_in_the_footage_is_not_failed(self):
        Y, M = self.film()
        Y[700:702] = 255 - Y[700:702]
        n = len(Y)
        one_source = (np.zeros(n, np.int8), np.arange(n) + 5000)
        ok, lines = framescan.analyse(Y, M, FPS, one_source)
        self.assertTrue(ok, lines); self.assertTrue(any('in the source footage' in l for l in lines))
        sid = np.zeros(n, np.int8); sid[700:702] = 1               # the plan switched source for 2 frames
        self.assertFalse(framescan.analyse(Y, M, FPS, (sid, np.arange(n)))[0])
        jump = np.arange(n); jump[700:702] += 400                  # or jumped ahead and back
        self.assertFalse(framescan.analyse(Y, M, FPS, (np.zeros(n, np.int8), jump))[0])

    def test_green_pulse_once_a_second(self):        # case 1:01:22: one wrong-matrix frame every 24
        Y, M = self.film()
        M[::24, 1] -= 3
        ok, lines = framescan.analyse(Y, M, FPS)
        self.assertFalse(ok); self.assertTrue(any('colour (U) pulse every 24' in l for l in lines), lines)

    def test_accept_reuses_existing_verdict_without_redecoding(self):
        import tempfile
        from unittest import mock
        from hybridsync import ledger
        with tempfile.TemporaryDirectory() as td, mock.patch('hybridsync.workroot.check', lambda x: x):
            f = os.path.join(td, 'final.mkv')
            with open(f, 'wb') as fh:
                fh.write(b'0' * 1024)
            rep = os.path.join(td, 'hybridsync_work', 'reports', 'final.frame_scan.md')
            ledger.record_verdict(f, False, 'frame scan', ['FAIL 0:01:00.00: flash', 'RESULT: DO NOT DELIVER'], rep, kind='frames')
            with mock.patch.object(framescan, 'decode', side_effect=AssertionError('should not re-decode')):
                _, lines = framescan.scan_file(f, rep, accept='untouched 4K source flash cuts')
            self.assertTrue(any('ACCEPTED BY THE USER' in l for l in lines))
            v = ledger.latest(f, 'frames')
            self.assertTrue(v['ok'])


if __name__ == '__main__':
    unittest.main()
