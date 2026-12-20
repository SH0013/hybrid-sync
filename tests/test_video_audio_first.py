"""[make] video_audio_first: the video source's own audio goes first (example: Tamil original on top, Telugu after).
Every index that follows the track order (maps, titles, default flag, audio QA seams, the final check) uses the same
offsets. Run: python -m unittest discover tests"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import make


class Offsets(unittest.TestCase):
    def test_default_new_tracks_first(self):
        self.assertEqual(make.audio_offsets({}, 2, 2), (0, 2))
        self.assertEqual(make.audio_offsets({'video_audio_first': False}, 2, 2), (0, 2))

    def test_video_audio_first(self):
        self.assertEqual(make.audio_offsets({'video_audio_first': True}, 2, 2), (2, 0))
        self.assertEqual(make.audio_offsets({'video_audio_first': True}, 1, 3), (3, 0))

    def test_no_video_audio_kept(self):
        self.assertEqual(make.audio_offsets({'video_audio_first': True}, 2, 0), (0, 2))

    def test_template_and_load_know_the_key(self):
        self.assertIn('video_audio_first = false', make.TEMPLATE)


if __name__ == '__main__':
    unittest.main()
