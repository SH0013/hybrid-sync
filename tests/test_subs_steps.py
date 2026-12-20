"""Subtitles authored for another cut are off in steps at the songs: fit steps, not a smooth curve."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync.subs import step_offsets, offset_at


class StepOffsets(unittest.TestCase):
    def test_steps_land_in_the_song_gaps(self):
        # dialogue cues every 4 s, with two songs (no cues) at 1200-1500 s and 3000-3240 s
        cues = [(float(t), t + 2.0, '') for t in range(0, 4800, 4) if not (1200 <= t < 1500 or 3000 <= t < 3240)]
        truth = lambda x: 0.0 if x < 1350 else (-1.9 if x < 3120 else 1.5)
        pts = [(float(t), truth(t)) for t in range(150, 4700, 30) if not (1230 < t < 1470 or 3000 < t < 3240)]
        pts[10] = (pts[10][0], 4.0)                               # one stray window
        st = step_offsets(pts, cues)
        self.assertEqual([round(o, 1) for _, o in st], [0.0, -1.9, 1.5])
        self.assertTrue(1200 <= st[1][0] <= 1500 and 3000 <= st[2][0] <= 3240, st)
        self.assertAlmostEqual(offset_at(st, 100), 0.0)
        self.assertAlmostEqual(offset_at(st, 2000), -1.9)
        self.assertAlmostEqual(offset_at(st, 4000), 1.5)

    def test_too_few_windows(self):
        self.assertIsNone(step_offsets([(10.0, 0.5)], [(0.0, 1.0, '')]))


if __name__ == '__main__':
    unittest.main()
