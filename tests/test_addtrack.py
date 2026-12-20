"""add-track: a synced, checked track goes into another release of the same picture (example: Telugu from the remux
hybrid into an HEVC encode of the same Blu-ray) as one stream copy - timeline proven, packets proven identical, the
track's own QA carried, the base's untouched tracks never decoded. Run: python -m unittest discover tests"""
import os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import addtrack, ledger, retag

HAVE_FF = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
B = [{'index': 0, 'codec_type': 'video'}, {'index': 1, 'codec_type': 'audio', 'disposition': {'default': 1}}, {'index': 2, 'codec_type': 'audio'},
     {'index': 3, 'codec_type': 'subtitle'}, {'index': 4, 'codec_type': 'video', 'disposition': {'attached_pic': 1}}]
Q = lambda *a: None


def ff(*a):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-nostdin', *a], check=True)


class Plan(unittest.TestCase):
    def test_default_goes_after_the_last_audio_and_is_not_default(self):
        src, pos, opts = addtrack.plan(B, 7)
        self.assertEqual(src, [(0, 0), (0, 1), (0, 2), (1, 7), (0, 3)])
        self.assertEqual(pos, 2)
        self.assertEqual(opts, ['-disposition:a:0', 'default', '-disposition:a:1', '0', '-disposition:a:2', '0'])

    def test_after_default_and_tags(self):
        src, pos, opts = addtrack.plan(B, 7, after=1, default=1, titles={2: 'Telugu DD 5.1'}, langs={2: 'tel'})
        self.assertEqual(src, [(0, 0), (0, 1), (1, 7), (0, 2), (0, 3)])
        self.assertEqual(opts[:6], ['-disposition:a:0', 'default', '-disposition:a:1', '0', '-disposition:a:2', '0'])
        self.assertIn('title=Telugu DD 5.1', opts); self.assertIn('language=tel', opts)

    def test_refusals(self):
        for kw in ({'after': 3}, {'after': -1}, {'default': 4}, {'titles': {4: 'x'}}):
            with self.assertRaises(SystemExit): addtrack.plan(B, 7, **kw)

    def test_pts_agree(self):
        a = [i * 1001 / 24000 for i in range(100)]
        self.assertTrue(addtrack.pts_agree(a, [round(x, 3) for x in a])[0])          # Matroska 1 ms rounding
        self.assertFalse(addtrack.pts_agree(a, a[:-1])[0])                             # a frame missing
        self.assertFalse(addtrack.pts_agree(a, [x + 0.042 for x in a])[0])             # one frame late


@unittest.skipUnless(HAVE_FF, 'needs ffmpeg')
class RealFiles(unittest.TestCase):
    def setUp(self):
        self.p = mock.patch('hybridsync.workroot.check', lambda x: x); self.p.start()
        self.d = tempfile.mkdtemp()
        j = lambda n: os.path.join(self.d, n)
        self.remux, self.final, self.encode = j('remux.mkv'), j('final.mkv'), j('encode.mkv')
        # the disc: picture + original audio (tam)
        ff('-f', 'lavfi', '-i', 'testsrc2=size=320x240:rate=24000/1001:duration=6', '-f', 'lavfi', '-i', 'sine=440:duration=6',
           '-map', '0', '-map', '1', '-c:v', 'libx264', '-bf', '0', '-g', '24', '-c:a', 'ac3', '-metadata:s:a:0', 'language=tam', self.remux)
        # our hybrid: the disc's picture + tam + the synced tel track
        ff('-i', self.remux, '-f', 'lavfi', '-i', 'sine=880:duration=6', '-map', '0:v', '-map', '0:a', '-map', '1:a', '-c:v', 'copy',
           '-c:a:0', 'copy', '-c:a:1', 'ac3', '-metadata:s:a:1', 'language=tel', '-metadata:s:a:1', 'title=Telugu DD 2.0', self.final)
        # an encode of the same disc: re-encoded picture, the same tam audio packets
        ff('-i', self.remux, '-map', '0', '-c:v', 'mpeg4', '-q:v', '4', '-c:a', 'copy', '-disposition:a:0', 'default', self.encode)

    def tearDown(self):
        self.p.stop(); shutil.rmtree(self.d, ignore_errors=True)

    def _gate(self, ok=True):                                  # what make's audio QA gate records for the built track
        ledger.record_verdict(self.final, ok, 'audio QA gate', ['track a:1: 2 ch, 6.000 s decoded end-to-end',
                                                                'RESULT: ' + ('PASS' if ok else 'DO NOT DELIVER')])

    def test_adds_track_proves_packets_and_carries_its_qa(self):
        self._gate(True)
        out, qa = addtrack.run(self.encode, self.final, from_track=2, out='film.mkv', log=Q)
        self.assertTrue(qa)
        st = [s for s in retag.probe_streams(out) if s['codec_type'] == 'audio']
        self.assertEqual([s['tags']['language'] for s in st], ['tam', 'tel'])
        self.assertEqual([s['disposition']['default'] for s in st], [1, 0])
        he, hf, ho = retag.stream_hashes(self.encode), retag.stream_hashes(self.final), retag.stream_hashes(out)
        self.assertEqual((ho[0], ho[1], ho[2]), (he[0], he[1], hf[2]))
        self.assertTrue(ledger.deliver_check(out, kinds=('audio',))[0])
        self.assertTrue(os.path.exists(self.encode) and os.path.exists(self.final))      # inputs kept

    def test_verdict_for_another_track_is_not_carried(self):
        ledger.record_verdict(self.final, True, 'audio-qa track a:0', ['track a:0: 2 ch', 'RESULT: PASS'])
        out, qa = addtrack.run(self.encode, self.final, from_track=2, out='film.mkv', log=Q)
        self.assertFalse(qa)
        self.assertFalse(ledger.deliver_check(out, kinds=('audio',))[0])

    def test_failed_verdict_is_not_carried(self):
        self._gate(False)
        self.assertFalse(addtrack.run(self.encode, self.final, from_track=2, out='film.mkv', log=Q)[1])

    def test_without_shared_audio_the_picture_decides(self):
        bare = os.path.join(self.d, 'bare.mkv')
        ff('-i', self.encode, '-map', '0:v', '-c', 'copy', bare)
        out, _ = addtrack.run(bare, self.final, from_track=2, out='bare+tel.mkv', log=Q)
        self.assertEqual(len([s for s in retag.probe_streams(out) if s['codec_type'] == 'audio']), 1)

    def test_other_timeline_refused_nothing_written(self):
        late = os.path.join(self.d, 'late.mkv')                # one frame later: same pictures, other timeline
        ff('-i', self.encode, '-map', '0', '-c', 'copy', '-output_ts_offset', '0.0417', late)
        with self.assertRaises(SystemExit): addtrack.run(late, self.final, from_track=2, out='x.mkv', log=Q)
        self.assertFalse(os.path.exists(os.path.join(self.d, 'x.mkv')))

    def test_changed_packets_refused_and_output_deleted(self):
        real = addtrack.stream_hashes
        def fake(p):
            h = real(p)
            if os.path.basename(p) == 'y.mkv': h[2] = '0' * 32
            return h
        with mock.patch.object(addtrack, 'stream_hashes', fake):
            with self.assertRaises(SystemExit): addtrack.run(self.encode, self.final, from_track=2, out='y.mkv', log=Q)
        self.assertFalse(os.path.exists(os.path.join(self.d, 'y.mkv')))

    def test_refuses_to_overwrite_an_input(self):
        with self.assertRaises(SystemExit): addtrack.run(self.encode, self.final, from_track=2, out='encode.mkv', log=Q)


if __name__ == '__main__':
    unittest.main()
