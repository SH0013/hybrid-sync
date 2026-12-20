"""audio-qa --file without --seams scans only the joins next to the file (or in --dir), never other films' joins in
<video folder>\\hybridsync_work (Example encode: 114 foreign joins failed an untouched Blu-ray Tamil track).
Run: python -m unittest discover tests"""
import os, shutil, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import audioqa


class DefaultSeams(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='hs_seams [x] ', dir=os.path.dirname(os.path.abspath(__file__)))
        os.makedirs(os.path.join(self.d, 'hybridsync_work', 'other_film'))
        self.mine = os.path.join(self.d, 'film.ac3.seams.json')
        self.other = os.path.join(self.d, 'hybridsync_work', 'other_film', 'retime_0.ac3.seams.json')
        for p in (self.mine, self.other): open(p, 'w').write('{"seams": [1.0]}')
        self.file = os.path.join(self.d, 'Film (2013) [1080p].mkv')

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_only_next_to_the_file(self):
        self.assertEqual(audioqa.default_seams(self.file), [self.mine])

    def test_work_dir_is_searched_recursively(self):
        w = os.path.join(self.d, 'hybridsync_work')
        self.assertEqual(audioqa.default_seams(self.file, w), [self.other])


if __name__ == '__main__':
    unittest.main()
