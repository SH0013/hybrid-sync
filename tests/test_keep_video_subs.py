"""[make] keep_video_subs: the video source's own subtitle tracks stay beside the retimed ones (example: Blu-ray PGS
plus the DVD's English subs). Run: python -m unittest discover tests"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import make

V = {'subs': [{'language': 'eng', 'codec': 'hdmv_pgs_subtitle'}]}


class VideoSubs(unittest.TestCase):
    def test_subs_from_video_keeps_them(self):
        self.assertEqual(len(make.video_subs({'subs_from': 0}, V)), 1)

    def test_subs_from_audio_source_drops_them_by_default(self):
        self.assertEqual(make.video_subs({'subs_from': 1}, V), [])
        self.assertEqual(make.video_subs({'subs_from': 1, 'keep_video_subs': False}, V), [])

    def test_keep_video_subs_keeps_them_beside_the_retimed(self):
        self.assertEqual(len(make.video_subs({'subs_from': 1, 'keep_video_subs': True}, V)), 1)

    def test_video_without_subs(self):
        self.assertEqual(make.video_subs({'subs_from': 0, 'keep_video_subs': True}, {}), [])

    def test_template_knows_the_key(self):
        self.assertIn('keep_video_subs = false', make.TEMPLATE)


if __name__ == '__main__':
    unittest.main()
