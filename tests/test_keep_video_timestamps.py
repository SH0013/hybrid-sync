"""Final mux keeps the picture's source timestamps (example: ffmpeg's stream copy of a Blu-ray remux whose B-frames
have no decode timestamps moved 64,428 frame PTS; the packets stayed bit-identical, so only deliver-check saw it).
make.keep_source_video_timestamps re-muxes the picture with mkvmerge when the PTS differ.
Run: python -m unittest discover tests"""
import os, shutil, subprocess, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import make


def run(*a):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-nostdin', *a], check=True)


class NoChange(unittest.TestCase):
    def test_same_pts_leaves_the_file_alone(self):
        calls = []
        self.assertFalse(make.keep_source_video_timestamps('a', 'b', 't', 'tam', pts=lambda p: calls.append(p) or ['0', '42']))
        self.assertEqual(calls, ['a', 'b'])


@unittest.skipUnless(shutil.which('ffmpeg') and make.mkvmerge_exe(), 'needs ffmpeg and mkvmerge')
class Restore(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='hs_vts_', dir=os.path.dirname(os.path.abspath(__file__)))

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_shifted_picture_pts_restored_other_tracks_kept(self):
        src, out = os.path.join(self.d, 'src.mkv'), os.path.join(self.d, 'out.mkv')
        run('-f', 'lavfi', '-i', 'testsrc2=s=320x240:r=24000/1001:d=3', '-c:v', 'libx264', '-bf', '3', '-g', '24', src)
        # "final mux" whose picture timestamps were moved, plus two audio tracks of its own
        run('-i', src, '-f', 'lavfi', '-i', 'sine=f=440:d=3', '-f', 'lavfi', '-i', 'sine=f=880:d=3',
            '-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'copy', '-c:a', 'ac3', '-bsf:v', 'setts=pts=PTS+not(N-5)',
            '-metadata:s:a:0', 'language=tam', '-metadata:s:a:1', 'language=tel', out)
        self.assertNotEqual(make.video_pts(src), make.video_pts(out))
        before = subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-map', '0:a', '-c', 'copy', '-f', 'streamhash', '-'],
                                capture_output=True, text=True).stdout
        self.assertTrue(make.keep_source_video_timestamps(src, out, 'Film (2013)', 'tam'))
        self.assertEqual(make.video_pts(src), make.video_pts(out))
        after = subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-map', '0:a', '-c', 'copy', '-f', 'streamhash', '-'],
                               capture_output=True, text=True).stdout
        self.assertEqual(before, after)                                   # audio packets untouched, same order
        langs = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type:stream_tags=language', '-of', 'csv=p=0', out],
                               capture_output=True, text=True).stdout.split()
        self.assertEqual(langs, ['video,tam', 'audio,tam', 'audio,tel'])


if __name__ == '__main__':
    unittest.main()
