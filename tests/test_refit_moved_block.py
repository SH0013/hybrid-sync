"""synccheck.refit: a block the audio source's edit MOVED (a big backward jump) is a cut, not missing footage.
Run: python -m unittest discover tests

Example (YouTube dub vs WEB-DL): AMZN 0:40:21-0:48:02 sits 7 min earlier in the Telugu copy. The repair saw the
plateau there but modelled +303.6 -> -420 as 723 s of footage the audio lacks, so the whole 538 s region went silent.
"""
import os, sys, unittest
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import synccheck as SC


def fake_measure(truth):
    def measure(V, A, r, segs, pts, win=SC.WIN, reach=1.5, wide=12.0, guesses=(), workers=4):
        out = []
        for v in pts:
            o = next(s for a, b, s in truth if a <= v < b)
            out.append((v, o, o, 0.95, 0.1) if o is not None else (v, o, None, 0.0, 0.0))
        return out
    return measure


class RefitMovedBlock(unittest.TestCase):
    def test_moved_block_becomes_cuts_not_silence(self):
        truth = [(0, 2421, 303.6), (2421, 2882, -420.0), (2882, 99999, -157.0)]
        segs = [(0.0, 2385.0, 303.6), (2385.0, 2923.0, None), (2923.0, 7547.0, -157.0)]
        with mock.patch.object(SC, 'measure', fake_measure(truth)), \
             mock.patch.object(SC.RT, '_cut_by_picture', lambda V, A, r, lo, hi, s1, s2: (lo + hi) / 2), \
             mock.patch.object(SC, '_cut_with_gap', lambda V, A, r, lo, hi, s1, s2: lo):
            new, _ = SC.refit(None, None, 1.0, segs, 2385.0, 2923.0, 7547.0, guesses=(303.6, -420.0, -157.0))
        silent = sum(b - a for a, b, s in new if s is None)
        self.assertLess(silent, SC.LONG_GAP, new)
        self.assertTrue(any(s is not None and abs(s + 420.0) < 0.05 and b - a > 400 for a, b, s in new), new)

    def test_big_step_with_unmatched_stretch_stays_silence(self):
        # Example 0:12:24-0:16:27: +20 until 789, nothing matches for 108 s, then -132.6 (step 152.8 s > the 108 s room):
        # the unmatched frames must not play audio from minutes earlier
        truth = [(0, 789, 20.161), (789, 897, None), (897, 99999, -132.599)]
        segs = [(0.0, 744.0, 20.161), (744.0, 987.0, None), (987.0, 5000.0, -132.599)]
        with mock.patch.object(SC, 'measure', fake_measure(truth)), \
             mock.patch.object(SC.RT, '_cut_by_picture', lambda V, A, r, lo, hi, s1, s2: lo), \
             mock.patch.object(SC, '_cut_with_gap', lambda V, A, r, lo, hi, s1, s2: 789.0):
            new, _ = SC.refit(None, None, 1.0, segs, 744.0, 987.0, 5000.0, guesses=(20.161, -132.599))
        for a, b, s in new:
            if s is not None and abs(s + 132.599) < 0.05:
                self.assertGreaterEqual(a, 880.0, new)               # -132.6 only where its picture matches
        self.assertTrue(any(s is None and b - a > 60 for a, b, s in new), new)

    def test_real_gap_still_silence(self):
        # 60 s of footage the audio lacks between plateaus 60 s apart in shift: still silence
        truth = [(0, 1000, 10.0), (1000, 1060, None), (1060, 99999, -50.0)]
        segs = [(0.0, 950.0, 10.0), (950.0, 1110.0, None), (1110.0, 5000.0, -50.0)]
        with mock.patch.object(SC, 'measure', fake_measure(truth)), \
             mock.patch.object(SC.RT, '_cut_by_picture', lambda V, A, r, lo, hi, s1, s2: (lo + hi) / 2), \
             mock.patch.object(SC, '_cut_with_gap', lambda V, A, r, lo, hi, s1, s2: 1000.0):
            new, _ = SC.refit(None, None, 1.0, segs, 950.0, 1110.0, 5000.0, guesses=(10.0, -50.0))
        self.assertTrue(any(s is None and abs((b - a) - 60.0) < 1.0 for a, b, s in new), new)


class ShortGaps(unittest.TestCase):
    # Example 1:12-1:16: shifts -128.559 -> -355.2 need 226.6 s of silence; it was 91.5 s, so ~2 min of the song repeated
    SEGS = [(3387.0, 4413.5, -128.559), (4413.5, 4505.0, None), (4505.0, 4723.0, -355.2), (4723.0, 7547.0, -340.28)]

    def test_detects_short_silence(self):
        bad = SC.short_gaps(self.SEGS)
        self.assertEqual(len(bad), 1)
        i, j, D, g = bad[0]
        self.assertAlmostEqual(D, 226.641, places=2); self.assertAlmostEqual(g, 91.5, places=2)

    def test_full_length_silence_is_fine(self):
        segs = [(0.0, 475.17, 37.401), (475.17, 492.41, None), (492.41, 744.5, 20.161)]
        self.assertEqual(SC.short_gaps(segs), [])

    def test_fix_places_full_silence_where_picture_says(self):
        # the frames stop matching at 4327 (truth): the placement search returns that
        with mock.patch.object(SC, '_cut_with_gap', lambda V, A, r, lo, hi, s1, s2: 4327.0):
            segs, lines = SC.fix_short_gaps(None, None, 1.0, list(self.SEGS), 7547.0)
        self.assertEqual(SC.short_gaps(segs), [])
        gap = [x for x in segs if x[2] is None]
        self.assertEqual(len(gap), 1)
        self.assertAlmostEqual(gap[0][0], 4327.0); self.assertAlmostEqual(gap[0][1] - gap[0][0], 226.641, places=2)
        self.assertTrue(lines)
        for a, b in zip(segs, segs[1:]): self.assertAlmostEqual(a[1], b[0])


if __name__ == '__main__':
    unittest.main()
