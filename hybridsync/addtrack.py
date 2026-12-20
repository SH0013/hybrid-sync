"""add-track: put an audio track that is already synced and checked (in one release) into another release of the SAME
picture timeline - an encode of the same Blu-ray, a re-mux - as ONE stream copy, proven packet-identical, keeping its QA.

Example: the synced Telugu track (in the Blu-ray remux hybrid) had to go into an HEVC encode of the same Blu-ray. Done
by hand that took two redone muxes (mkvmerge rewrote HEVC packets; a cover was dropped) and full audio QA decodes of
untouched Tamil tracks. Here the work is:
  1. same timeline: the two pictures' frame timestamps agree (same count, every one within 1.5 ms), AND either an audio
     track is packet-identical in both (the same disc's audio = the same A/V lock) or, failing that, at 5 spots across
     the film the base's frame matches the other's frame at the same time better than one frame either side;
  2. one ffmpeg stream copy: every stream of the base in its order, the new track inserted in the audio block,
     chapters, attachments and cover kept; then every stream is proven packet-identical (base streams to the base, the
     new track to its source) and the picture's timestamps identical to the base's (mkvmerge fallback);
  3. QA: the base's own tracks are untouched copies (nothing of ours to check); the new track's audio QA PASS is carried
     from its source file only when that verdict covers exactly that track. Without one: run audio-qa on that track.

  python -m hybridsync add-track --file BASE.mkv --from SYNCED.mkv [--from-track 2] [--after 2] [--default 1]
                                 [--title-a 3="Telugu DD 5.1"] [--lang-a 3=tel] [--out "Film (2013) [...].mkv"]
Numbers are 1-based audio numbers: --from-track in the source file; --after (insert after this base audio track;
default: after the last), --default, --title-a, --lang-a in the OUTPUT.
"""
import os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from .retag import probe_streams, _side, stream_hashes, _pairs

PTS_TOL = 0.0015                                                          # Matroska rounds to 1 ms


def video_pts_times(path):
    """Sorted presentation times (s) of the first non-cover video stream."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    out = []
    for x in r.stdout.split():
        try: out.append(float(x))
        except ValueError: pass
    return sorted(out)


def pts_agree(a, b, tol=PTS_TOL):
    """(ok, message) for two sorted frame-time lists."""
    if not a or not b: return False, 'no video frame timestamps read'
    if len(a) != len(b): return False, f'frame counts differ: {len(a)} vs {len(b)}'
    worst = max(abs(x - y) for x, y in zip(a, b))
    return worst <= tol, f'{len(a)} frames, timestamps within {worst * 1000:.1f} ms' + ('' if worst <= tol else f' (limit {tol * 1000:.1f} ms)')


def _gray_center(path, t, shift_frames, fps):
    """One 320x120 gray patch from the picture's centre at time t + shift frames (exact: decoded from 3 s before)."""
    seek = max(0.0, t - 3)
    ts = max(0.0, t - seek + shift_frames / fps)
    vf = (f'trim=start={ts:.4f},setpts=PTS-STARTPTS,select=eq(n\\,0),'
          'crop=iw*0.8:ih*0.5:iw*0.1:ih*0.25,scale=320:120,format=gray')
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{seek:.4f}', '-i', path, '-map', '0:v:0',
                        '-vf', vf, '-frames:v', '1', '-f', 'rawvideo', '-'], capture_output=True)
    return r.stdout if len(r.stdout) == 320 * 120 else None


def picture_spots(base, other, duration, fps, spots=5):
    """[(t, best shift in -1/0/+1)] : which frame of `other` around time t looks most like base's frame at t."""
    import numpy as np
    out = []
    for k in range(spots):
        t = duration * (k + 1) / (spots + 1)
        b = _gray_center(base, t, 0, fps)
        if b is None: continue
        bb = np.frombuffer(b, np.uint8).astype(np.float32); bb -= bb.mean()
        best = None
        for s in (-1, 0, 1):
            o = _gray_center(other, t, s, fps)
            if o is None: continue
            oo = np.frombuffer(o, np.uint8).astype(np.float32); oo -= oo.mean()
            c = float((bb * oo).sum() / (np.sqrt((bb * bb).sum() * (oo * oo).sum()) + 1e-9))
            if best is None or c > best[1]: best = (s, c)
        if best: out.append((t, best[0], best[1]))
    return out


def audio_verdict_for_track(path, aindex):
    """The newest audio verdict for these exact bytes that names track a:<aindex> (make's gate and audio-qa both log
    "track a:N: ..."), or None. A newer verdict on another track does not hide it; a newer one on this track wins."""
    from . import ledger
    fp = ledger.file_print(path)
    tag = f'track a:{aindex}:'
    same = [v for v in ledger._verdicts(path) if v.get('size') == fp['size'] and v.get('sha256_ends') == fp['sha256_ends']
            and v.get('kind', 'audio') == 'audio']
    for v in reversed(same):
        if any(tag in (l or '') for l in v.get('lines') or []): return v
    return None


def out_path(base, out):
    if not out: return os.path.splitext(base)[0] + ' [add-track].mkv'
    if not os.path.dirname(out): out = os.path.join(os.path.dirname(os.path.abspath(base)), out)
    return out if out.lower().endswith('.mkv') else out + '.mkv'


def plan(base_streams, src_stream, after=None, default=None, titles=None, langs=None):
    """([(input, stream index)] per output stream, output audio position of the new track (0-based), ffmpeg options)."""
    audio = [s['index'] for s in base_streams if s.get('codec_type') == 'audio']
    n = len(audio)
    pos = n if after is None else int(after)
    if not 0 <= pos <= n: raise SystemExit(f'add-track: --after {after}: the base has audio 1..{n} (0 = first)')
    m = n + 1
    for what, d in (('--title-a', titles or {}), ('--lang-a', langs or {})):
        if any(not 1 <= k <= m for k in d): raise SystemExit(f'add-track: {what}: the output has audio 1..{m}')
    if default is not None and not 1 <= int(default) <= m: raise SystemExit(f'add-track: --default {default}: the output has audio 1..{m}')
    block = [(0, i) for i in audio]; block.insert(pos, (1, src_stream))
    src, placed = [], False
    for s in base_streams:
        if s.get('codec_type') == 'audio':
            if not placed: src += block; placed = True
            continue
        if _side(s): continue
        src.append((0, s['index']))
    if not placed: src += block                                            # a base with no audio at all
    opts = []
    if default is not None:
        flags = [i == int(default) - 1 for i in range(m)]
    else:                                                                  # the base's own flags; the added track is not default
        dflt = {s['index']: bool((s.get('disposition') or {}).get('default')) for s in base_streams}
        flags = [dflt.get(j, False) if i == 0 else False for i, j in block]
    for i, f in enumerate(flags): opts += [f'-disposition:a:{i}', 'default' if f else '0']   # all explicit: ffmpeg drops
                                                                                             # copied flags once one is set
    for k, t in (titles or {}).items(): opts += [f'-metadata:s:a:{k - 1}', f'title={t}']
    for k, l in (langs or {}).items(): opts += [f'-metadata:s:a:{k - 1}', f'language={l}']
    return src, pos, opts


def run(base, src, from_track=1, after=None, default=None, titles=None, langs=None, out=None, log=print):
    from . import ledger
    from .make import keep_source_video_timestamps
    base, src = os.path.abspath(base), os.path.abspath(src)
    for p in (base, src):
        if not os.path.exists(p): raise SystemExit(f'add-track: file not found: {p}')
    dst = out_path(base, out)
    if os.path.abspath(dst) in (base, src): raise SystemExit('add-track: --out must differ from both inputs (they are kept)')
    if os.path.exists(dst): raise SystemExit(f'add-track: {dst} already exists: pick another --out or move it first')
    bs, ss = probe_streams(base), probe_streams(src)
    s_audio = [s for s in ss if s.get('codec_type') == 'audio']
    k = int(from_track)
    if not 1 <= k <= len(s_audio): raise SystemExit(f'add-track: --from-track {k}: {os.path.basename(src)} has audio 1..{len(s_audio)}')
    new = s_audio[k - 1]
    plan_src, pos, opts = plan(bs, new['index'], after, default, _pairs(titles, '--title-a'), _pairs(langs, '--lang-a'))

    # 1. same timeline? (both files read once each, in parallel with the frame-time reads)
    log(f'add-track: checking that {os.path.basename(src)} is on the same picture timeline as {os.path.basename(base)}...')
    with ThreadPoolExecutor(4) as ex:
        f_hb, f_hs = ex.submit(stream_hashes, base), ex.submit(stream_hashes, src)
        f_pb, f_ps = ex.submit(video_pts_times, base), ex.submit(video_pts_times, src)
        h_base, h_src, p_base, p_src = f_hb.result(), f_hs.result(), f_pb.result(), f_ps.result()
    ok_pts, msg = pts_agree(p_base, p_src)
    log(f'  picture timestamps: {msg}')
    if not ok_pts: raise SystemExit('add-track REFUSED: the two pictures are not on the same timeline (' + msg + '): '
                                   'sync the track to this release with make instead')
    shared = [(b['index'], s['index']) for b in bs if b.get('codec_type') == 'audio' for s in s_audio
              if h_base.get(b['index']) and h_base.get(b['index']) == h_src.get(s['index'])]
    if shared:
        log(f'  audio lock: base audio stream {shared[0][0]} is packet-identical to the source\'s stream {shared[0][1]}')
        evidence = f'{len(p_base)} frame times within 1.5 ms; audio stream {shared[0][0]} packet-identical to the source\'s {shared[0][1]}'
    else:
        fps = (len(p_base) - 1) / (p_base[-1] - p_base[0]) if len(p_base) > 1 and p_base[-1] > p_base[0] else 24000 / 1001
        spots = picture_spots(base, src, p_base[-1], fps)
        for t, s, c in spots: log(f'  picture at {t:8.1f} s: best match at {s:+d} frame (corr {c:.3f})')
        good = sum(1 for _, s, _ in spots if s == 0)
        if good < 4: raise SystemExit(f'add-track REFUSED: only {good} of {len(spots)} picture spots line up frame-exact: '
                                      'not proven the same timeline; sync the track with make instead')
        evidence = f'{len(p_base)} frame times within 1.5 ms; {good}/{len(spots)} picture spots frame-exact'

    # 2. one stream copy
    pics = [s['index'] for s in bs if _side(s) and s.get('codec_type') != 'attachment']
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', base, '-i', src]
    cmd += sum((['-map', f'{i}:{j}'] for i, j in plan_src), []) + sum((['-map', f'0:{j}'] for j in pics), [])
    cmd += ['-map', '0:t?', '-c', 'copy', '-map_metadata', '0', '-map_chapters', '0', '-max_interleave_delta', '0'] + opts + [dst]
    log(f'add-track: audio {k} of {os.path.basename(src)} -> output audio {pos + 1}; writing {dst}')
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        if os.path.exists(dst): os.remove(dst)
        raise SystemExit(f'add-track: stream copy failed: {r.stderr.strip()[:500]}')
    vs = [s for s in bs if s.get('codec_type') == 'video' and not _side(s)]
    if vs:                                                                 # ffmpeg can move PTS while packets stay identical
        ftitle = ''
        try:
            import json
            ftitle = (json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags=title', '-of', 'json', base],
                                                capture_output=True, text=True).stdout or '{}').get('format', {}).get('tags') or {}).get('title', '')
        except ValueError:
            pass
        try:
            keep_source_video_timestamps(base, dst, ftitle, (vs[0].get('tags') or {}).get('language') or 'und')
        except SystemExit:
            if os.path.exists(dst): os.remove(dst)
            raise
    h_out = stream_hashes(dst)
    so = probe_streams(dst)
    main = [s['index'] for s in so if not _side(s)]
    bad = []
    if len(main) != len(plan_src): bad.append(f'{len(main)} audio/video/subtitle streams in the output, {len(plan_src)} planned')
    for o, (i, j) in zip(main, plan_src):
        want = (h_base if i == 0 else h_src).get(j)
        if not want or h_out.get(o) != want: bad.append(f'output stream {o} differs from {"the base" if i == 0 else "the source"} stream {j}')
    opics = sorted(h_out.get(s['index']) or '' for s in so if _side(s) and s.get('codec_type') != 'attachment')
    if opics != sorted(h_base.get(j) or '' for j in pics): bad.append('cover art differs')
    if bad:
        os.remove(dst)
        raise SystemExit('add-track REFUSED: ' + '; '.join(bad) + '. Output deleted.')
    log(f'add-track: all {len(main) + len(pics)} streams packet-identical to their sources; picture timestamps identical to the base')

    # 3. QA: carry the new track's own verdict, nothing else to check
    a_src = [s['index'] for s in ss if s.get('codec_type') == 'audio'].index(new['index'])
    v = audio_verdict_for_track(src, a_src)
    if v and v.get('ok'):
        lines = [f'output audio {pos + 1} = audio {k} of {src}, packet MD5 {h_src.get(new["index"])}: carried PASS "{v.get("check")}" '
                 f'({v.get("time")})', f'every other stream packet-identical to {base} (untouched source tracks: nothing of ours to check)',
                 f'same timeline: {evidence}', f'track a:{pos}: carried'] + list(v.get('lines') or [])
        ledger.record_verdict(dst, True, f'add-track: audio QA of the added track carried from {os.path.basename(src)}', lines,
                              v.get('report'))
        log(f'add-track: audio QA PASS of that track carried over ({v.get("check")}, {v.get("time")})')
        qa = True
    else:
        why = 'it FAILED there' if v else 'no audio QA verdict there names that track'
        log(f'add-track: audio QA NOT carried ({why}). Run: python -m hybridsync audio-qa --file "{dst}" --track {pos} '
            f'--seams <that track\'s seams.json>')
        qa = False
    for j, s in enumerate([s for s in so if s.get('codec_type') == 'audio'], 1):
        t = s.get('tags') or {}; d = (s.get('disposition') or {}).get('default')
        log(f'  audio {j}: {t.get("title", s.get("codec_name"))} ({t.get("language", "und")}){"  default" if d else ""}'
            f'{"  <- added" if j == pos + 1 else ""}')
    log(f'next: python -m hybridsync deliver-check --file "{dst}" --video "{base}"   (both inputs are kept)')
    return dst, qa
