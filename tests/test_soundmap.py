"""[align] reference = "sound" (same-mix releases whose pictures disagree by a few frames while each is in sync with its
own audio: a streaming WEB-DL vs the DVD AI upscale). Run: python -m unittest discover tests"""
import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import soundmap as S

FA = 24000 / 1001


def picture_map(n=6000):
    """Two picture runs: V 0-2999 at A offset +100, V 3000-5999 at +400 (an edit in between)."""
    o = np.r_[np.full(3000, 100), np.full(3000, 400)].astype(np.int64)
    return o, np.ones(n, bool)


def sound_windows(o, lock_d, noise=0.15, seed=3):
    """Sound windows every STEP s whose shift = picture shift + lock_d(t) frames (the releases' own lock difference)."""
    rng = np.random.default_rng(seed)
    t = np.arange(S.WIN / 2, len(o) / FA - S.WIN / 2, S.STEP)
    k = (t * FA).astype(int)
    pic = (k + o[k]) / FA - k / FA
    s = pic + (np.array([lock_d(x) for x in t]) + rng.normal(0, noise, len(t))) / FA
    return t, s, np.full(len(t), 0.9)


def timing(p, valid, truth, lock_d, cuts, noise=0.15, seed=3):
    """The sound-reference chain on a synthetic film; returns (o - truth, stats, stretch ids)."""
    t, s, c = sound_windows(truth, lock_d, noise, seed)
    m = S.smooth(p, valid); sid = S.stretches(m, valid)
    wt = S.window_table(t, s, c, sid, FA)
    o, st = S.offsets(p, m, valid, sid, S.levels(wt, FA), cuts, FA, FA)
    return o - truth, st, sid


class SoundTiming(unittest.TestCase):
    def test_lock_difference_per_section(self):
        o, valid = picture_map()
        cuts = [700, 1300, 1600, 2500, 3000, 4000]
        d, st, _ = timing(o, valid, o, lambda x: -4 if x < 60 else 3, cuts)   # 60 s = V frame 1438
        self.assertEqual(int(d[100]), -4); self.assertEqual(int(d[2000]), 3); self.assertEqual(int(d[5000]), 3)
        for a, b in zip([0] + cuts, cuts + [6000]):                         # constant inside every shot
            self.assertEqual(len(set(d[a:b].tolist())), 1)

    def test_noise_does_not_jitter_neighbouring_shots(self):
        o, valid = picture_map()
        d, st, _ = timing(o, valid, o, lambda x: 2, list(range(100, 6000, 100)), noise=1.2, seed=5)
        self.assertEqual(set(d.tolist()), {2})

    def test_picture_swings_are_not_timing(self):
        """Example: the frame-level picture offset swings 4-30 frames in 2-12 s pieces inside one continuous stretch;
        the sound says constant. The final offset must not follow the swings."""
        o, valid = picture_map(); p = o.copy()
        p[500:548] += 4; p[900:960] += 9; p[1500:1548] -= 6; p[4200:4300] += 15
        d, st, sid = timing(p, valid, o, lambda x: -3, sorted(set(range(240, 6000, 240)) | {3000}))   # the edit is a cut
        self.assertEqual(set(d.tolist()), {-3})
        self.assertEqual(len(set(sid.tolist())), 2)                        # only the real edit splits

    def test_window_across_an_edit_is_not_used(self):
        o, valid = picture_map()
        t, s, c = sound_windows(o, lambda x: 0)
        wt = S.window_table(t, s, c, S.stretches(S.smooth(o, valid), valid), FA)
        k0 = ((wt[:, 0] - S.WIN / 2) * FA).astype(int); k1 = ((wt[:, 0] + S.WIN / 2) * FA).astype(int)
        self.assertFalse(((k0 < 3000) & (k1 >= 3000)).any())

    def test_false_lock_keeps_picture_offset(self):
        o, valid = picture_map()
        d, st, _ = timing(o, valid, o, lambda x: 20 if x > 130 else 0, [])  # second stretch: 20 frames off = false lock
        self.assertTrue((d[3000:] == 0).all()); self.assertEqual(st['capped'], 1)

    def test_unmatched_frames_untouched(self):
        o, valid = picture_map(); valid[3500:4000] = False
        d, st, sid = timing(o, valid, o, lambda x: 2, [3500, 4000])
        self.assertTrue((sid[3500:4000] == -1).all()); self.assertEqual(int(d[100]), 2)


class InshotFill(unittest.TestCase):
    """timeline.close_inshot_flashes must not spread V frames off a sound map (example: 32 failing stretches)."""
    def setup(self, o_step):
        from hybridsync.timeline import close_inshot_flashes
        n = 400; mode = np.ones(n, np.int8); hk = np.arange(n) - 0; lut = np.zeros(n, np.int16)
        dv = np.zeros(n); da = np.zeros(n); dv[[0, 399]] = da[[0, 399]] = 99
        mode[150:180] = 2; hk[150:180] = -1                       # a 30-frame A stretch mid-shot
        o = np.zeros(n, np.int64); o[150:180] = o_step              # the map puts V 150-179 o_step frames later
        return close_inshot_flashes, mode, hk, lut, dv, da, (o, np.ones(n, bool))

    def test_on_map_spreads_v(self):
        f, mode, hk, lut, dv, da, om = self.setup(0)
        f(mode, hk, lut, dv, 48, da=da, max_shot=480, omap=om)
        self.assertTrue((mode[150:180] == 1).all()); self.assertEqual(int(hk[160]), 160)

    def test_off_map_whole_shot_from_other_copy(self):
        f, mode, hk, lut, dv, da, om = self.setup(8)
        f(mode, hk, lut, dv, 48, da=da, max_shot=480, omap=om)
        self.assertTrue((mode[1:399] == 2).all())                  # cut to cut: no mid-shot switch

    def test_without_map_unchanged(self):
        f, mode, hk, lut, dv, da, om = self.setup(8)
        f(mode, hk, lut, dv, 48, da=da, max_shot=480)
        self.assertTrue((mode[150:180] == 1).all())


class WidenFills(unittest.TestCase):
    """A short A fill a few frames off A's cut becomes a whole-shot A fill (plan-check: switches only at shot cuts)."""
    def test_widened_to_cuts(self):
        from hybridsync.timeline import widen_fills_to_cuts
        n = 1000; mode = np.ones(n, np.int8); hk = np.arange(n); lut = np.zeros(n, np.int16)
        da = np.zeros(n); da[[100, 300, 500]] = 99                   # A shots 100-299, 300-499
        mode[296:303] = 2; hk[296:303] = -1                         # V's step 4 frames before A's cut at 300
        self.assertEqual(widen_fills_to_cuts(mode, hk, lut, da, 48, 480), 1)
        self.assertTrue((mode[100:500] == 2).all() and (mode[:100] == 1).all() and (mode[500:] == 1).all())

    def test_bounded_or_too_long_left_alone(self):
        from hybridsync.timeline import widen_fills_to_cuts
        n = 1000; mode = np.ones(n, np.int8); hk = np.arange(n); lut = np.zeros(n, np.int16)
        da = np.zeros(n); da[[300, 310, 990]] = 99
        mode[300:310] = 2; hk[300:310] = -1                         # already cut to cut
        mode[600:605] = 2; hk[600:605] = -1                         # next cut 385 frames on: over max_shot 200
        self.assertEqual(widen_fills_to_cuts(mode, hk, lut, da, 48, 200), 0)


class HoldAtVCuts(unittest.TestCase):
    def test_step_at_v_cut_held_on_v_frames(self):
        from hybridsync.timeline import hold_at_v_cuts
        n = 400; mode = np.ones(n, np.int8); lut = np.zeros(n, np.int16)
        hk = np.r_[np.arange(0, 200), np.full(7, -1), np.arange(200, 393)]   # V continuous, A hole of 7 at V's cut 200
        mode[200:207] = 2; dv = np.zeros(n); dv[200] = 99
        self.assertEqual(hold_at_v_cuts(mode, hk, lut, dv), 1)
        self.assertTrue((mode == 1).all())
        self.assertEqual(hk[200:207].tolist(), [199] * 4 + [200] * 3)

    def test_held_frames_pass_the_sound_gate(self):
        """The held stretch must not trip sound_spans (o: V k -> A k, then k + 7 after V's cut at 200)."""
        from hybridsync.timeline import hold_at_v_cuts
        with tempfile.TemporaryDirectory() as d:
            p = Prj(d); n = 400
            o = np.r_[np.zeros(200, np.int64), np.full(193, 7)]
            np.savez(p.w('align.npz'), o=o, valid=np.ones(393, bool))
            mode = np.ones(n, np.int8); lut = np.zeros(n, np.int16); dv = np.zeros(393); dv[200] = 99
            hk = np.r_[np.arange(0, 200), np.full(7, -1), np.arange(200, 393)]; mode[200:207] = 2
            hold_at_v_cuts(mode, hk, lut, dv)
            self.assertEqual(S.sound_spans(p, mode, hk), [])

    def test_no_v_cut_or_v_missing_frames_untouched(self):
        from hybridsync.timeline import hold_at_v_cuts
        n = 400; mode = np.ones(n, np.int8); lut = np.zeros(n, np.int16); dv = np.zeros(n)
        hk = np.r_[np.arange(0, 200), np.full(9, -1), np.arange(200, 391)]; mode[200:209] = 2
        self.assertEqual(hold_at_v_cuts(mode, hk, lut, dv), 0)                # no cut in V: not a step at a cut
        hk2 = np.r_[np.arange(0, 200), np.full(9, -1), np.arange(230, 421)]; dv[230] = 99
        self.assertEqual(hold_at_v_cuts(mode, hk2, lut, dv), 0)              # V lacks frames there


class SeamsToCuts(unittest.TestCase):
    """Restored-scene edges inside a shot (V's censor edit cut mid-shot) move onto A's cuts."""
    def setup(self):
        n = 2000; mode = np.ones(n, np.int8); hk = np.arange(n) - 100; lut = np.zeros(n, np.int16)
        da = np.zeros(n); return n, mode, hk, lut, da

    def test_cut_just_after_edge_holds_v(self):
        from hybridsync.timeline import seams_to_cuts
        n, mode, hk, lut, da = self.setup(); da[[500, 1000, 1500]] = 99
        mode[498:1000] = 2; hk[498:1000] = -1; lut[498:1000] = 3        # A's cut at 500: 2 frames of V's shot
        self.assertEqual(seams_to_cuts(mode, hk, lut, da), (1, 0))
        self.assertEqual(hk[498:500].tolist(), [397, 397]); self.assertTrue((mode[500:1000] == 2).all())

    def test_mid_shot_edge_gives_a_the_whole_shot(self):
        from hybridsync.timeline import seams_to_cuts
        n, mode, hk, lut, da = self.setup(); da[[300, 1000, 1500]] = 99
        mode[450:1000] = 2; hk[450:1000] = -1; lut[450:1000] = 3        # edge 150 frames into A's shot 300..
        seams_to_cuts(mode, hk, lut, da)
        self.assertTrue((mode[300:1000] == 2).all() and (lut[300:1000] == 3).all() and (mode[:300] == 1).all())

    def test_a_to_v_edge(self):
        from hybridsync.timeline import seams_to_cuts
        n, mode, hk, lut, da = self.setup(); da[[200, 997, 1500]] = 99
        mode[200:1000] = 2; hk[200:1000] = -1; lut[200:1000] = 3        # V resumes 3 frames after A's cut at 997
        self.assertEqual(seams_to_cuts(mode, hk, lut, da), (1, 0))
        self.assertEqual(hk[997:1000].tolist(), [900, 900, 900])

    def test_on_cut_untouched(self):
        from hybridsync.timeline import seams_to_cuts
        n, mode, hk, lut, da = self.setup(); da[[500, 1000]] = 99
        mode[500:1000] = 2; hk[500:1000] = -1
        self.assertEqual(seams_to_cuts(mode, hk, lut, da), (0, 0))


class OpeningRun(unittest.TestCase):
    """timeline.build: a long leading run whose median cost is high only because of credits over dark shots stays V
    from its first well-matched 10 s; a short badly matched leading run (V's own title card) still goes."""
    def build(self, cost_head):
        from hybridsync.timeline import build
        nV, nA = 3000, 3500
        o = np.full(nV, 500, np.int64); valid = np.ones(nV, bool); valid[:100] = False
        cost = np.full(nV, 0.1, np.float32); cost[100:3000] = cost_head; cost[100:400] = 0.1   # first 300 frames good
        cost[2500:3000] = 0.1
        dv = np.zeros(nV); da = np.zeros(nA); dv[[100, 1000]] = 99; da[[600, 1500]] = 99
        gaps = [{'id': 1, 'type': 'opening', 'a0': 0, 'a1': 600}]
        return build(o, valid, dv, da, nA, gaps, {1}, cost=cost)

    def test_long_run_kept(self):
        mode, hk, lut, st = self.build(0.45)                        # median > 0.3, but it starts well matched
        self.assertTrue((mode[700:3400] == 1).all())

    def test_bad_head_run_dropped(self):
        from hybridsync.timeline import build
        nV, nA = 3000, 3500
        o = np.r_[np.full(200, 0), np.full(2800, 500)].astype(np.int64); valid = np.ones(nV, bool)
        cost = np.full(nV, 0.1, np.float32); cost[:200] = 0.6        # V's own title card matched to A's black
        dv = np.zeros(nV); da = np.zeros(nA); dv[[200, 1000]] = 99; da[[700, 1500]] = 99
        gaps = [{'id': 1, 'type': 'opening', 'a0': 0, 'a1': 700}]
        mode, hk, lut, st = build(o, valid, dv, da, nA, gaps, {1}, cost=cost)
        self.assertTrue((mode[:200] == 2).all())


class Prj:
    def __init__(self, d): self.d = d; self.cfg = {'align': {'reference': 'sound'}}
    def w(self, *p): return os.path.join(self.d, *p)


class SoundSpans(unittest.TestCase):
    def test_moved_frames_fail_kept_frames_pass(self):
        with tempfile.TemporaryDirectory() as d:
            p = Prj(d); nV = 500
            np.savez(p.w('align.npz'), o=np.full(nV, 10), valid=np.ones(nV, bool))
            nA = 510; mode = np.ones(nA, np.int8); hk = np.arange(nA) - 10
            mode[:10] = 2; hk[:10] = -1
            self.assertEqual(S.sound_spans(p, mode, hk), [])
            hk2 = hk.copy(); hk2[100:112] += 3                         # a 12-frame detour 3 frames off the map
            self.assertEqual(S.sound_spans(p, mode, hk2), [[100, 112]])
            hk3 = hk.copy(); hk3[200:202] += 2                         # a 2-frame hold at a cut: below min_len
            self.assertEqual(S.sound_spans(p, mode, hk3), [])

    def test_reference_default_is_picture(self):
        class P: cfg = {}
        self.assertEqual(S.reference(P()), 'picture')


if __name__ == '__main__':
    unittest.main()
