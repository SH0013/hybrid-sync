"""retag: a metadata-only edit (track order, default, titles, languages, drop) is one stream copy, proven
packet-identical stream by stream, and keeps the input's QA verdicts - no decode, no re-check (example: "Tamil first"
took a code change and a 15-minute audio QA re-run). Run: python -m unittest discover tests"""
import os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybridsync import ledger, retag

HAVE_FF = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
S = [{'index': 0, 'codec_type': 'video'}, {'index': 1, 'codec_type': 'audio'}, {'index': 2, 'codec_type': 'audio'},
     {'index': 3, 'codec_type': 'subtitle'}, {'index': 4, 'codec_type': 'audio'}, {'index': 5, 'codec_type': 'video',
     'disposition': {'attached_pic': 1}}]


class Plan(unittest.TestCase):
    def test_audio_block_reordered_in_place_cover_left_out(self):
        src, keep, opts = retag.plan(S, order=[3, 1, 2], default=1)
        self.assertEqual(src, [0, 4, 1, 2, 3])
        self.assertEqual(keep, [3, 1, 2])
        self.assertEqual(opts[:6], ['-disposition:a:0', 'default', '-disposition:a:1', '0', '-disposition:a:2', '0'])

    def test_drop_and_tags(self):
        src, keep, opts = retag.plan(S, drop=[2], titles={1: 'Tamil DTS'}, langs={2: 'tel'})
        self.assertEqual((src, keep), ([0, 1, 4, 3], [1, 3]))
        self.assertIn('title=Tamil DTS', opts); self.assertIn('-metadata:s:a:1', opts)

    def test_refusals(self):
        for kw in ({'order': [1, 2]}, {'order': [1, 1, 2]}, {'drop': [4]}, {'default': 4}, {'drop': [1, 2, 3]},
                   {'titles': {5: 'x'}}):
            with self.assertRaises(SystemExit): retag.plan(S, **kw)


@unittest.skipUnless(HAVE_FF, 'needs ffmpeg')
class RealFile(unittest.TestCase):
    def setUp(self):
        self.p = mock.patch('hybridsync.workroot.check', lambda x: x); self.p.start()
        self.d = tempfile.mkdtemp()
        self.f = os.path.join(self.d, 'film.mkv')
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=160x90:rate=24:duration=3',
                        '-f', 'lavfi', '-i', 'sine=440:duration=3', '-f', 'lavfi', '-i', 'sine=880:duration=3',
                        '-map', '0', '-map', '1', '-map', '2', '-c:v', 'mpeg4', '-c:a', 'ac3', '-b:a', '192k',
                        '-metadata:s:a:0', 'language=tel', '-metadata:s:a:1', 'language=tam',
                        '-disposition:a:0', 'default', '-disposition:a:1', '0', self.f], check=True)

    def tearDown(self):
        self.p.stop(); shutil.rmtree(self.d, ignore_errors=True)

    def test_reorder_keeps_packets_and_verdicts(self):
        ledger.record_verdict(self.f, True, 'audio QA gate', ['PASS'])
        out, carried = retag.run(self.f, 'film tamil first.mkv', order='2,1', default='1', log=lambda *a: None)
        self.assertEqual(carried, ['audio'])
        st = [s for s in retag.probe_streams(out) if s['codec_type'] == 'audio']
        self.assertEqual([s['tags']['language'] for s in st], ['tam', 'tel'])
        self.assertEqual([s['disposition']['default'] for s in st], [1, 0])
        hi, ho = retag.stream_hashes(self.f), retag.stream_hashes(out)
        self.assertEqual((ho[0], ho[1], ho[2]), (hi[0], hi[2], hi[1]))
        ok, msg = ledger.deliver_check(out, kinds=('audio',))
        self.assertTrue(ok, msg)
        self.assertTrue(os.path.exists(self.f))                       # the input is kept

    def test_failed_input_verdict_not_carried(self):
        ledger.record_verdict(self.f, False, 'audio QA gate', ['FAIL'])
        out, carried = retag.run(self.f, 'x.mkv', order='2,1', log=lambda *a: None)
        self.assertEqual(carried, [])
        self.assertFalse(ledger.deliver_check(out, kinds=('audio',))[0])

    def test_changed_packets_refused_and_output_deleted(self):
        real = retag.stream_hashes
        def fake(p):
            h = real(p)
            if os.path.basename(p) == 'y.mkv': h[1] = '0' * 32         # as if a stream had been re-encoded
            return h
        with mock.patch.object(retag, 'stream_hashes', fake):
            with self.assertRaises(SystemExit): retag.run(self.f, 'y.mkv', order='2,1', log=lambda *a: None)
        self.assertFalse(os.path.exists(os.path.join(self.d, 'y.mkv')))

    def test_refuses_to_overwrite(self):
        with self.assertRaises(SystemExit): retag.run(self.f, 'film.mkv', log=lambda *a: None)


if __name__ == '__main__':
    unittest.main()
