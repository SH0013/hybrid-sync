"""Audio-only mode: the video source's picture is STREAM-COPIED (never decoded or re-encoded) and the
audio source's tracks are laid onto its timeline.

  1. picture: 2 fps thumbnails of both files -> speed ratio r and rough offset  (A_time = r * V_time + c)
  2. sound:   100 Hz loudness envelopes of both audios -> offset of the audio source against the video
              source's own audio every 2 s (10 ms resolution); the audio source is first conformed by r
  3. cuts:    piecewise-constant offset (small trims / extra scenes between the releases) -> segments;
              each cut is placed on the picture cut (big steps) or on the quietest spot (small steps)
  4. tracks: pass through eligible compressed frames or continuously decode, conform speed
              and encode to the original codec or 24-bit FLAC
  5. mux:     video + every other stream copied from the video source, retimed tracks added first

work/retime.json (segments, ratio), work/retime_<n>.<ext>, reports/retime.md
"""
import hashlib, json, os, re, subprocess, tempfile, threading
import numpy as np
from . import workroot, continuity, pcm
from .util import log, run as sh, first_pts, write_report, hms
from .audio import ENC, EXT, RAW, DEFAULT_LAYOUT, describe, pick_tracks

SR = 48000
ER = 100           # envelope rate (Hz)
THUMB = 2304       # 64 x 36 gray
FPS_OUT = 24       # frame rate of the video source (union mode)
INNER = False      # picture mode: match only the centre 72% (logos, watermarks and bars sit at the edges)


# ------------------------------------------------------------------ picture
# Every picture check reads thumbnails from a per-file cache: the whole film decoded ONCE (GPU when it can) to 64x36 gray
# at CACHE_FPS, instead of one ffmpeg seek + 4K decode per window (a 4K sync check went from ~45 min to minutes).
THUMB_CACHE = True
_cache, _cache_lock = {}, threading.Lock()


def _thumb_vf(src, fps, pre=''):
    cw, ch, cx, cy = src['crop'].split(':')
    return pre + ('yadif,' if src['kind'] == 'telecine' else '') + f'crop={cw}:{ch}:{cx}:{cy},' \
        + ('crop=iw*0.72:ih*0.72:iw*0.14:ih*0.14,' if INNER else '') + f'fps={fps},scale=64:36:flags=area,format=gray'


def _cache_fps(src):
    return 48 if src['height'] <= 576 else 24          # SD decodes cheaply: 48 fps for half-frame offsets


def _cache_file(src):
    st = os.stat(src['path']); fps = _cache_fps(src)
    key = hashlib.md5(f'{os.path.abspath(src["path"])}|{st.st_size}|{st.st_mtime_ns}|{src["crop"]}|{src["kind"]}|{INNER}|{fps}'.encode()).hexdigest()[:12]
    d = workroot.sub(src['path'], '_cache', 'thumbs')
    return os.path.join(d, f'{os.path.splitext(os.path.basename(src["path"]))[0][:40]}_{key}.u8'), fps


def _build_cache(src, path, fps):
    """Decode the whole file once. GPU (NVDEC) path: decode + downscale on the GPU, the crop scaled to match."""
    tmp = path + '.part'
    cw, ch, cx, cy = (int(x) for x in src['crop'].split(':'))
    if src['kind'] != 'telecine' and src['height'] > 576 and _has_cuda():
        k = 640 / src['width']; w, h = 640, int(round(src['height'] * k / 2)) * 2
        crop = ':'.join(str(int(round(v * k))) for v in (cw, ch, cx, cy))
        cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda', '-i', src['path'],
               '-map', '0:v:0', '-vf', f'scale_cuda={w}:{h}:format=yuv420p,hwdownload,format=yuv420p,'
               + _thumb_vf({**src, 'crop': crop}, fps), '-f', 'rawvideo', tmp]
        if subprocess.run(cmd).returncode == 0: os.replace(tmp, path); return
        log('GPU decode failed; decoding on the CPU')
    sh(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', src['path'], '-map', '0:v:0', '-vf', _thumb_vf(src, fps), '-f', 'rawvideo', tmp])
    os.replace(tmp, path)


def _has_cuda():
    r = subprocess.run(['ffmpeg', '-hide_banner', '-hwaccels'], capture_output=True, text=True)
    return 'cuda' in r.stdout


def thumb_cache(src):
    """uint8 [frames, 2304] memmap of the whole file at the cache rate (built on first use)."""
    with _cache_lock:
        path, fps = _cache_file(src)
        if path not in _cache:
            if not os.path.exists(path):
                log(f'picture cache: decoding {os.path.basename(src["path"])} once ({fps} fps thumbnails)...')
                _build_cache(src, path, fps)
            _cache[path] = (np.memmap(path, np.uint8, 'r').reshape(-1, THUMB), fps)
        return _cache[path]


def prefetch(*srcs):
    """Build the caches of several files at the same time (GPU 4K and CPU DVD decodes overlap)."""
    if not THUMB_CACHE: return
    ts = [threading.Thread(target=thumb_cache, args=(s,)) for s in srcs]
    for t in ts: t.start()
    for t in ts: t.join()


def _thumbs(src, start=None, dur=None, fps=2):
    if THUMB_CACHE:
        c, cf = thumb_cache(src); t0 = start or 0.0
        n = int(np.ceil((dur if dur else len(c) / cf - t0) * fps - 1e-6))
        idx = np.round((t0 + np.arange(max(n, 0)) / fps) * cf).astype(int); idx = idx[(idx >= 0) & (idx < len(c))]
        x = c[idx].astype(np.float32)
    else:
        cmd = ['ffmpeg', '-v', 'error', '-nostdin'] + (['-ss', f'{start:.3f}'] if start else []) + (['-t', f'{dur:.3f}'] if dur else []) \
            + ['-i', src['path'], '-map', '0:v:0', '-vf', _thumb_vf(src, fps), '-f', 'rawvideo', '-']
        x = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8)
        x = x[:len(x) // THUMB * THUMB].reshape(-1, THUMB).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-3), np.sqrt((x ** 2).mean(1))


def picture_fit(V, A):
    """A_time = r * V_time + c from the picture alone (robust line through confident matches)."""
    tv, nv = _thumbs(V); ta, _ = _thumbs(A)
    best = np.zeros(len(tv), int); bc = np.zeros(len(tv), np.float32)
    for i in range(0, len(tv), 1000):
        c = tv[i:i + 1000] @ ta.T; best[i:i + 1000] = c.argmax(1); bc[i:i + 1000] = c.max(1)
    t = np.arange(len(best)) / 2.0; a = best / 2.0
    m = (bc > 0.9) & (nv > 5)
    if m.sum() < 200:
        raise SystemExit('Too few confident picture matches: the two files do not look like the same film.')
    x, y = t[m], a[m]; keep = np.ones(len(x), bool); p = np.polyfit(x, y, 1)
    for _ in range(10):
        p = np.polyfit(x[keep], y[keep], 1); keep = np.abs(y - np.polyval(p, x)) < 1.5
    return float(p[0]), float(p[1]), int(keep.sum())


# ------------------------------------------------------------------ sound
def _env(path, aindex, tag):
    """Loudness envelope at 100 Hz of one audio track (mono mix, 8 kHz). Returns (env, first_pts).
    FRONTS: FL+FR only - a dub's dialogue sits in the centre and differs, its music/effects in the fronts are shared."""
    def dec(mix):
        mix = ['-af', ASYNC + (',' + mix[1] if mix[0] == '-af' else '')] + (mix if mix[0] != '-af' else [])
        return subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', f'0:a:{aindex}', *mix, '-ar', '8000',
                               '-f', 's16le', '-'], capture_output=True).stdout
    raw = dec(['-af', 'pan=mono|c0=0.5*FL+0.5*FR']) if FRONTS else b''
    x = np.frombuffer(raw or dec(['-ac', '1']), np.int16).astype(np.float32); n = len(x) // 80
    e = np.log1p(np.sqrt((x[:n * 80].reshape(n, 80) ** 2).mean(1))).astype(np.float64)
    _RAW[tag] = x
    return e, first_pts(path, f'a:{aindex}')


_RAW = {}
# decode on the container's timestamps: a capture with dropped packets (HDTV) has holes in its pts; a plain decode closes
# them, so offsets measured on it drift from the times -ss seeks to (track ended 4 s late). Holes become silence.
ASYNC = 'aresample=async=1:min_hard_comp=0.01'


def pts_holes(path, aindex, min_len):
    """(start, end) in file time of timestamp holes >= min_len s in an audio track (packets lost in a capture)."""
    o = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', f'a:{aindex}', '-show_entries', 'packet=pts_time,duration_time',
                        '-of', 'csv=p=0', path], capture_output=True, text=True).stdout
    r = [l.split(',') for l in o.split() if l.count(',') >= 1 and 'N/A' not in l]
    if len(r) < 3: return []
    t = np.array([float(x[0]) for x in r]); d = float(np.median(np.diff(t)))
    return [(float(t[k] + d), float(t[k + 1])) for k in np.nonzero(np.diff(t) - d >= min_len)[0]]


FRONTS = False    # [audio] envelope = "fronts": sound alignment on FL+FR (dubbed multichannel sources)
MIN_PEAK = 'auto'  # [audio] picture_min_peak: frame-exact window accepted above this match; "auto" = auto_peak (a
                   # differently graded transfer peaks ~0.75 everywhere; the margin test still rejects ambiguous windows)


def pitch_ratio(wt0, wt1, at0, at1):
    """Frequency of the video source's audio relative to the audio source's over the same stretch of film
    (1.0 = pitch kept by the speed change, = speed ratio = plain speed-up). Long-term spectra compared on a log axis."""
    return spectral_pitch(_RAW['v'][int(wt0 * 8000):int(wt1 * 8000)],
                          _RAW['a'][int(at0 * 8000):int(at1 * 8000)])


def spectral_pitch(reference, source):
    """Compare two 8 kHz PCM windows without changing the alignment cache."""
    def ltas(x, n=8192):
        nf = len(x) // n; X = x[:nf * n].reshape(nf, n) * np.hanning(n)
        S = np.abs(np.fft.rfft(X, axis=1)).mean(0)
        lf = np.exp(np.linspace(np.log(150), np.log(3400), 2000)); y = np.log(np.interp(lf, np.fft.rfftfreq(n, 1 / 8000), S) + 1e-3)
        return y - np.convolve(y, np.ones(61) / 61, 'same')
    a, b = ltas(reference), ltas(source)
    step = np.log(3400 / 150) / 1999; best = (-2, 0)
    for sh in range(-150, 151):
        cc = np.corrcoef(a[sh:], b[:len(b) - sh])[0, 1] if sh >= 0 else np.corrcoef(a[:sh], b[-sh:])[0, 1]
        if cc > best[0]: best = (cc, sh)
    return float(np.exp(best[1] * step)), float(best[0])


def _xcorr(a, b, L):
    """Normalised correlation of `a` (len L, z-scored) against every position of `b`."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    cc = np.fft.irfft(np.conj(np.fft.rfft(a, n)) * np.fft.rfft(b - b.mean(), n), n)[:len(b) - L + 1]
    cs = np.cumsum(np.r_[0, b]); cs2 = np.cumsum(np.r_[0, b * b])
    mu = (cs[L:L + len(cc)] - cs[:len(cc)]) / L
    var = np.maximum((cs2[L:L + len(cc)] - cs2[:len(cc)]) / L - mu * mu, 1e-9)
    return cc / np.sqrt(var * L * L)


def shift_series(we, de, a0, r, c, win, step, prior=None, span=6.0, minstd=0.05):
    """For every `win`-second window of the video source's envelope: offset (s) of the conformed audio
    source against it ('shift' = conformed_audio_time - video_time) and the correlation."""
    u = np.arange(0, len(de) / ER / r + 5, 1 / ER)                       # conformed-audio time axis
    ds = np.interp(u * r * ER - a0 * ER, np.arange(len(de), dtype=np.float64), de, left=0, right=0)
    L = int(win * ER); S = int((span or 0) * ER); out = []
    for t0 in np.arange(0, len(we) / ER - win, step):
        a = we[int(t0 * ER):int(t0 * ER) + L]
        if a.std() < minstd: continue
        a = (a - a.mean()) / a.std()
        if span is None: s0, s1 = 0, len(ds)                                 # global search: no assumption at all
        else:
            p = prior(t0 + win / 2) if prior else c / r
            s0 = int((t0 + p) * ER) - S; s1 = s0 + 2 * S + L
        if s0 < 0 or s1 > len(ds): continue
        nc = _xcorr(a, ds[s0:s1], L); i = int(nc.argmax())
        out.append((t0 + win / 2, (s0 + i) / ER - t0, float(nc[i])))
    return np.array(out), ds


def _plausible(co, total):
    """Confident windows only, with offsets a real edit could produce, that agree with a neighbour (a lone match is a false lock)."""
    co = co[(co[:, 2] > 0.5) & (abs(co[:, 1]) < max(250.0, 0.1 * total))]
    s = co[:, 1]; same = abs(s[1:] - s[:-1]) < 0.5
    return co[np.r_[same, False] | np.r_[False, same]]


def ratio_by_diag(V, A, sc, t, a, total, n=600, win=4.0, gap=6.0):
    """Speed ratio from LOCAL frame-exact drift. The 2 fps histogram score is biased towards 1.0: offsets quantised to
    0.5 s keep one bin for 12 s even under a 4 % drift, while a/r - t of the right ratio jitters across bins (Vaishali BD
    vs Eeram DVD: 1.0=1104 beat 0.96=999 although every shot runs at 0.96; heavily cut dubs leave no long plateau to
    show the drift). Here: frame-exact offsets (ratio 1) of two short windows `gap` s apart; their slope votes for
    the conform it matches (0.96 -> -0.04/s, 1.0417 -> +0.0417/s). Only the big conforms are decided here (1.001-type
    ratios are left to the histogram). `sc` = [(histogram score, ratio)]. Returns the winner (within a family such as
    0.96 / 0.95904, the one the histogram scores higher), or None when the vote is thin or not decisive."""
    big = [1.0, 25 / 24, 24 / 25]
    votes = {r: 0 for r in big}
    for v in np.linspace(60, total - win - gap - 60, n):
        k = (t >= v - 2) & (t < v + win + gap + 2)
        if k.sum() < 4: continue
        d = a[k] - t[k]
        if np.ptp(d) > 2.5: continue                                                  # a cut with a big step inside
        g = float(np.median(d)); o = []
        for w in (float(v), float(v + gap)):
            x = diag_offset(V, A, 1.0, w, win, g, 1.5)
            if x is None or x[1] < 0.6 or x[2] < 0.015: break
            o.append(x[0])
        if len(o) < 2: continue
        sl = (o[1] - o[0]) / gap; r = min(big, key=lambda c: abs(sl - (c - 1)))
        if abs(sl - (r - 1)) < 0.012: votes[r] += 1
    log('  frame-level drift votes (pairs of windows %.0f s apart): ' % gap + ', '.join(f'{r:.5f}={n_}' for r, n_ in votes.items()))
    rank = sorted(votes, key=votes.get, reverse=True)
    if votes[rank[0]] < 15 or votes[rank[0]] < 2 * votes[rank[1]]: return None        # thin or not decisive: keep the histogram
    if rank[0] == 1.0: return None                                                    # 1.0 vs 1.001: the histogram decides
    return max((s, c) for s, c in sc if abs(c - rank[0]) < 0.002)[1]


def picture_shifts(V, A, total):
    """Dubbed/other-language video source: align by PICTURE only. 2 fps thumbnails of both files are matched
    globally; the speed ratio is the standard conform that makes the offsets collapse into flat plateaus.
    Returns (ratio, t, shift) with shift = A_time / r - V_time for every confident sample."""
    tv, nv = _thumbs(V); ta, _ = _thumbs(A)
    best = np.zeros(len(tv), int); bc = np.zeros(len(tv), np.float32)
    for i in range(0, len(tv), 1000):
        cc = tv[i:i + 1000] @ ta.T; best[i:i + 1000] = cc.argmax(1); bc[i:i + 1000] = cc.max(1)
    t = np.arange(len(best)) / 2.0; a = best / 2.0
    m = (bc > 0.8) & (nv > 3)
    t, a = t[m], a[m]
    log(f'  picture: {m.sum()} of {len(m)} samples match confidently')
    if m.sum() < 300: raise SystemExit('Too few confident picture matches: the two files do not look like the same film.')
    def score(r):
        h, _ = np.histogram(a / r - t, bins=np.arange(-total, total, 0.25)); return float(np.sort(h)[-60:].sum())
    cands = [1.0, 24 / 23.976, 23.976 / 24, 25 / 24, 24 / 25, 25 / 23.976, 23.976 / 25]
    sc = [(score(x), x) for x in cands]; r = max(sc)[1]
    log('  ratio scores: ' + ', '.join(f'{x:.5f}={v:.0f}' for v, x in sc) + f'  -> {r:.5f}')
    r2 = ratio_by_diag(V, A, sc, t, a, total)
    if r2 is not None and abs(r2 - r) > 0.01: log(f'  frame-level check overrides the histogram: {r2:.5f}'); r = r2
    # plausible shifts: up to the runtime difference (a heavily cut dub: Eeram DVD runs 24 min ahead of the Vaishali BD
    # by the end; the old 10 %-of-runtime cap dropped every sample after ~1:25 and froze the map from there to the end)
    def lim(r): return max(250.0, 0.1 * total, abs(float(A.get('duration') or 0) / r - total) + 120.0)
    for _ in range(3):
        s = a / r - t; ok = abs(s) < lim(r)
        tt, ss = t[ok], s[ok]
        same = abs(ss[1:] - ss[:-1]) < 0.75; keep = np.r_[same, False] | np.r_[False, same]; tt, ss = tt[keep], ss[keep]
        B = 600.0                                                          # long baseline: the offsets are quantised to 0.5 s
        j = np.minimum(np.searchsorted(tt, tt + B), len(tt) - 1); good = abs(tt[j] - tt - B) < 5
        if good.sum() < 20: break
        d = (ss[j] - ss)[good] / (tt[j] - tt)[good]
        slope = float(np.median(d))
        # do not tilt a standard conform off-standard on the coarse 2 fps grid when one-sided edits bias the 600 s median;
        # sub-0.04% speed differences are measured frame-exactly inside clean plateaus by picture_plateaus()
        if abs(slope) < 4e-4: break
        if abs(slope) > 2e-3: log(f'  ignoring an implausible drift estimate ({slope:+.4f}); keeping {r:.5f}'); break
        r *= 1 + slope; log(f'  speed ratio refined from the picture: {r:.6f}')
    for cand in cands:
        if abs(r / cand - 1) < 3e-5: r = cand; break
    s = a / r - t; ok = abs(s) < lim(r); t, s = t[ok], s[ok]
    same = abs(s[1:] - s[:-1]) < 0.75; keep = np.r_[same, False] | np.r_[False, same]
    return r, t[keep], s[keep]


def picture_refine(V, A, r, plateaus, t, s, win=30.0, per=6):
    """Frame-exact offset of every plateau: match ~700 video frames per window to the audio source's frames
    (48 fps thumbnails) and take the median over several windows. `plateaus` = [(i0, i1)] index ranges of t/s."""
    out = []; slopes = []
    for i0, i1 in plateaus:
        lo, hi = t[i0] + 6, t[i1 - 1] - win - 6
        s0 = float(np.median(s[i0:i1])); est = []; at = []
        starts = [lo] if hi <= lo else list(np.linspace(lo, hi, per))
        for v0 in starts:
            if hi <= lo and t[i1 - 1] - t[i0] < win + 12: v0 = max(0.0, t[i0] + 2)
            tv, _ = _thumbs(V, v0, win, 24)
            a0_ = max(0.0, r * (v0 + s0) - 3.0); ta, _ = _thumbs(A, a0_, r * win + 6.0, 48)
            if len(tv) < 100 or len(ta) < 200: continue
            cc = tv @ ta.T; e = []
            for i in range(len(tv)):
                j0 = int((r * (v0 + i / 24.0 + s0) - a0_) * 48); lo_, hi_ = max(0, j0 - 96), min(len(ta), j0 + 96)
                if hi_ <= lo_: continue
                j = lo_ + int(np.argmax(cc[i, lo_:hi_]))
                if cc[i, j] > 0.85: e.append((a0_ + j / 48.0) / r - (v0 + i / 24.0))
            if len(e) > 100: est.append(float(np.median(e))); at.append(v0 + win / 2)
        out.append(float(np.median(est)) if est else s0)
        if len(est) >= 3 and at[-1] - at[0] >= 120:                        # drift inside one plateau = speed error, not an edit
            slopes.append((float(np.polyfit(at, est, 1)[0]), at[-1] - at[0]))
    return out, slopes


def diag_offset(V, A, r, v, win, guess, reach):
    """Frame-exact offset (conformed audio-source time - video time) of one window from the WHOLE window at once: every
    candidate offset on the 48 fps grid scores the mean match of all frames along its diagonal. Per-frame argmax wanders
    on static shots (neighbouring frames look alike) and biased plateau offsets by 1-5 frames. Returns (offset, peak, margin)."""
    tv, nv = _thumbs(V, v, win, 24)
    a0_ = max(0.0, r * (v + guess - reach)); ta, _ = _thumbs(A, a0_, r * (win + 2 * reach), 48)
    i = np.nonzero(nv > 3)[0]
    if len(i) < 0.5 * win * 24 or len(ta) < 48: return None
    cc = tv @ ta.T; offs = guess + np.arange(-int(reach * 48), int(reach * 48) + 1) / 48.0; sc = np.full(len(offs), -1.0)
    for k, o in enumerate(offs):
        j = np.round((r * (v + i / 24.0 + o) - a0_) * 48).astype(int); m = (j >= 0) & (j < len(ta))
        if m.mean() > 0.9: sc[k] = float(cc[i[m], j[m]].mean())
    b = int(np.argmax(sc)); o = float(offs[b]); far = np.abs(np.arange(len(sc)) - b) > 3
    if 0 < b < len(sc) - 1:
        y0, y1, y2 = sc[b - 1], sc[b], sc[b + 1]; den = y0 - 2 * y1 + y2
        if den < 0: o += 0.5 * (y0 - y2) / den / 48.0
    return o, float(sc[b]), float(sc[b] - sc[far].max()) if far.any() else 0.0


def auto_peak(res):
    """Acceptance threshold for diagonal windows (offset, peak, margin): 0.8, or for a differently graded / softer transfer
    (a DVD of a dub peaks ~0.75 on every shot) the typical unambiguous peak minus 0.08, never below 0.65."""
    pk = [p for _, p, m in res if m > 0.03]
    return 0.8 if len(pk) < 20 else float(min(0.8, max(0.65, np.median(pk) - 0.08)))


def picture_dense(V, A, r, plateaus, t, s, step=30.0, win=10.0, reach=0.75, workers=4):
    """Diagonal offsets every `step` s inside every plateau (confident: peak > 0.8, margin > 0.02).
    Returns (med, slopes, dense) like picture_refine; dense[k] = [(centre, offset)] of plateau k."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for k, (i0, i1) in enumerate(plateaus):
        lo, hi = t[i0] + 2, t[i1 - 1] - win - 2; s0 = float(np.median(s[i0:i1]))
        st = min(step, max(8.0, (hi - lo) / 4))                            # short plateaus still get 4-5 looks
        for v in (np.arange(lo, hi + 1e-6, st) if hi > lo else [max(0.0, t[i0])]): jobs.append((k, float(v), s0))
    with ThreadPoolExecutor(workers) as ex:                              # ffmpeg decodes and numpy matmuls release the GIL
        res = list(ex.map(lambda j: diag_offset(V, A, r, j[1], win, j[2], reach), jobs))
    dense = [[] for _ in plateaus]
    thr = auto_peak([x for x in res if x is not None]) if MIN_PEAK == 'auto' else float(MIN_PEAK)
    if thr < 0.8: log(f'  this transfer matches weakly (typical peak {thr + 0.08:.2f}): windows accepted above {thr:.2f}')
    for (k, v, s0), x in zip(jobs, res):
        if x is not None and x[1] > thr and x[2] > 0.02: dense[k].append((v + win / 2, x[0]))
    med, slopes, fb = [], [], 0
    for k, (i0, i1) in enumerate(plateaus):
        d = np.array(dense[k]) if dense[k] else np.zeros((0, 2))
        if len(d): med.append(float(np.median(d[:, 1])))
        else:                                                              # no confident look: the old per-frame refine,
            med.append(picture_refine(V, A, r, [(i0, i1)], t, s)[0][0]); fb += 1   # never the 0.5 s-quantised coarse value
        if len(d) >= 4 and d[-1, 0] - d[0, 0] >= 120:
            # robust Theil-Sen median of pairwise slopes (pairs >= 60 s apart): immune to an unsplit sub-0.5 s edit inside the plateau
            pw = [(d[j, 1] - d[i, 1]) / (d[j, 0] - d[i, 0])
                  for i in range(len(d)) for j in range(i + 1, len(d)) if d[j, 0] - d[i, 0] >= 60.0]
            if len(pw) >= 3:
                slopes.append((float(np.median(pw)), float(d[-1, 0] - d[0, 0])))
    log(f'  dense picture check: {sum(map(len, dense))} of {len(jobs)} windows frame-exact; {fb} plateaus refined the old way')
    return med, slopes, dense


def change_points(o, minw=2, tol=0.045):
    """Indices j where the dense offsets o step: the medians before/after differ by > tol (about 1 frame), each side
    >= minw windows; binary segmentation, recursive (a stretch in the middle of a plateau gives two)."""
    best = None
    for j in range(minw, len(o) - minw + 1):
        d = abs(np.median(o[:j]) - np.median(o[j:]))
        if d > tol and (best is None or d > best[0]): best = (d, j)
    if best is None: return []
    j = best[1]
    return change_points(o[:j], minw, tol) + [j] + [j + x for x in change_points(o[j:], minw, tol)]


def split_picture(t, segs, med, dense, win=10.0):
    """A step smaller than the 2 fps stage can see (< 0.5 s) leaves part of a plateau 1+ frames off: split the plateau
    at the change points of its dense offsets. The index ranges keep a gap spanning the two windows around each step,
    so the cut search (_cut_by_picture) covers the whole stretch where the step can be."""
    out_s, out_m = [], []
    for (i0, i1), m, d in zip(segs, med, dense):
        c = np.array([x[0] for x in d]); o = np.array([x[1] for x in d])
        cps = change_points(o) if len(d) >= 4 else []
        if not cps:
            out_s.append((i0, i1)); out_m.append(m); continue
        edges = [0] + cps + [len(o)]; at = i0
        for q in range(len(edges) - 1):
            ja, jb = edges[q], edges[q + 1]
            end = i1 if jb == len(o) else max(at + 1, int(np.searchsorted(t, c[jb - 1] - win / 2)))
            out_s.append((at, end)); out_m.append(float(np.median(o[ja:jb])))
            if jb < len(o): at = max(end, int(np.searchsorted(t, c[jb] + win / 2)))
        log(f'  plateau {hms(t[i0])}-{hms(t[i1 - 1])}: split at {len(cps)} step(s) the 2 fps stage could not see')
    return out_s, out_m


def picture_cuts(V, A, r, t, segs, med, total, reach=20.0):
    """Picture mode: frame-exact cut between consecutive plateaus. The 2 fps stage can misplace the boundary of a small
    step (< 0.5 s, below its resolution) by 20 s, so those are searched +-reach (at most 40 % of either plateau); big steps
    it places right, and a wide search there can wander into a held frame that matches both offsets."""
    cuts = []
    for k in range(len(segs) - 1):
        a_end, b_start = segs[k][1] - 1, segs[k + 1][0]
        if segs[k][1] < segs[k + 1][0] or t[b_start] - t[a_end] > 12: lo, hi = t[a_end], t[b_start]
        elif abs(med[k + 1] - med[k]) >= 0.5: lo, hi = t[a_end] - 4.0, t[b_start] + 4.0
        else:
            w = min(reach, 0.4 * (t[segs[k][1] - 1] - t[segs[k][0]]), 0.4 * (t[segs[k + 1][1] - 1] - t[segs[k + 1][0]]))
            lo, hi = t[a_end] - max(4.0, w), t[b_start] + max(4.0, w)
        lo, hi = max(0.0, lo), min(total, hi)
        cuts.append((_cut_by_picture(V, A, r, lo, hi, med[k], med[k + 1], warn_only=True) if hi - lo <= 150 else (lo + hi) / 2, med[k + 1] - med[k], 'picture cut'))
    return cuts


def picture_plateaus(V, A, r, t, s, segs):
    """Picture mode: frame-exact plateau offsets. Returns (r, segs, med).
    Offsets are 'conformed' (A_time / r - V_time): with r off by 8e-4 a constant real offset slides ~0.5 s across a long
    plateau, so every measurement is re-anchored to the final r AT ITS OWN TIME before any median is taken (a median of
    the sliding values converted at the plateau centre was off by up to 2-3 frames)."""
    r_in = r
    med, slopes, dense = picture_dense(V, A, r, segs, t, s)
    cen = [(t[a] + t[b - 1]) / 2 for a, b in segs]; slope = 0.0
    if slopes:
        o = sorted(slopes); cw = np.cumsum([w for _, w in o]); slope = o[int(np.searchsorted(cw, cw[-1] / 2))][0]
    if abs(slope) > 2e-5:                                                  # speed ratio not exact: fold the drift into r
        r *= 1 + slope; log(f'  speed ratio refined from the plateaus: {r:.6f}')
    # within 1.5e-4 of a standard conform, check whether that conform is consistent with the intra-plateau slopes:
    # the passthrough copies each segment at r, so a noisy off-standard r tilts every long plateau and invents fake cuts
    for cand in (1.0, 24 / 23.976, 23.976 / 24, 25 / 24, 24 / 25, 25 / 23.976, 23.976 / 25):
        if abs(r / cand - 1) < 8e-5 and r != cand:
            log(f'  speed ratio {r:.6f} snapped to {cand:.6f}'); r = cand; break
    dense = [[(x, r_in * (x + o) / r - x) for x, o in d] for d in dense]
    med = [float(np.median([o for _, o in d])) if d else r_in * (m + cc) / r - cc for d, m, cc in zip(dense, med, cen)]
    segs, med = split_picture(t, segs, med, dense)
    segs, med = clean_plateaus(t, segs, med)
    k = 0                                                                  # neighbours whose refined offsets agree are one plateau
    while k < len(segs) - 1:
        if abs(med[k] - med[k + 1]) < 0.035:
            n1, n2 = segs[k][1] - segs[k][0], segs[k + 1][1] - segs[k + 1][0]
            med[k:k + 2] = [med[k] if n1 >= n2 else med[k + 1]]; segs[k:k + 2] = [(segs[k][0], segs[k + 1][1])]
        else: k += 1
    return r, segs, med


def plateau_drift(t, segs, med, min_gap=300.0):
    """Residual speed error from the refined plateau offsets: weighted median of pairwise slopes (real edits are the minority)."""
    cen = [(t[a] + t[b - 1]) / 2 for a, b in segs]; w = [t[b - 1] - t[a] for a, b in segs]
    sl, ww = [], []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if cen[j] - cen[i] >= min_gap:
                sl.append((med[j] - med[i]) / (cen[j] - cen[i])); ww.append(w[i] * w[j])
    if len(sl) < 5: return 0.0, cen
    o = np.argsort(sl); cw = np.cumsum(np.array(ww)[o]); return float(np.array(sl)[o][np.searchsorted(cw, cw[-1] / 2)]), cen


def clean_plateaus(t, segs, med, tol=1.5, max_len=45.0, tiny=8.0):
    """Absorb stretches that are too short to be real (picture matches on repeated shots): a blip that jumps away and
    back, or anything under `tiny` seconds, joins the neighbour it agrees with."""
    segs, med = list(segs), list(med)
    while True:
        for i in range(len(segs)):
            dur = t[segs[i][1] - 1] - t[segs[i][0]]; inner = 0 < i < len(segs) - 1
            run = None                                                     # plateaus i..run all away, then straight back
            for j in range(i, len(segs) - 1 if inner else i):              # (static shots lock onto several wrong offsets)
                if t[segs[j][1] - 1] - t[segs[i][0]] >= max_len or abs(med[j] - med[i - 1]) <= tol: break
                if abs(med[i - 1] - med[j + 1]) < tol: run = j; break
            if run is not None:                                            # the longer neighbour's offset (a short false
                d0 = t[segs[i - 1][1] - 1] - t[segs[i - 1][0]]; d1 = t[segs[run + 1][1] - 1] - t[segs[run + 1][0]]   # one
                keep = med[i - 1] if d0 >= d1 else med[run + 1]            # before a long plateau must not set it)
                segs[i - 1:run + 2] = [(segs[i - 1][0], segs[run + 1][1])]; med[i - 1:run + 2] = [keep]; break
            if dur < tiny and len(segs) > 1:
                nb = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)]; j = min(nb, key=lambda j: abs(med[j] - med[i]))
                lo, hi = min(i, j), max(i, j); keep = med[j]
                segs[lo:hi + 1] = [(segs[lo][0], segs[hi][1])]; med[lo:hi + 1] = [keep]; break
        else:
            return segs, med


def segment(t, s, lam=0.6, grid=5, minn=2):
    """Optimal piecewise-constant offset (L1 cost + penalty per change). Returns [(i0, i1)] index ranges."""
    nodes = sorted(set(range(0, len(s), grid)) | {len(s)}); N = len(nodes)
    best = np.full(N, np.inf); prev = np.zeros(N, int); best[0] = -lam
    for j in range(1, N):
        for i in range(j):
            if (nodes[j] - nodes[i] < minn * grid) and j != N - 1: continue
            v = s[nodes[i]:nodes[j]]
            c = best[i] + np.abs(v - np.median(v)).sum() + lam
            if c < best[j]: best[j] = c; prev[j] = i
    cp = [N - 1]
    while cp[-1] != 0: cp.append(prev[cp[-1]])
    cp = cp[::-1]
    return [(nodes[a], nodes[b]) for a, b in zip(cp, cp[1:])]


def drop_blips(t, s, segs, max_len=45.0, tol=0.5):
    """A short stretch that jumps away and comes straight back (same offset on both sides) is a false lock on
    similar music/ambience, not an edit: absorb it into its neighbours."""
    segs = list(segs)
    while True:
        med = [np.median(s[a:b]) for a, b in segs]
        for i in range(1, len(segs) - 1):
            if t[segs[i][1] - 1] - t[segs[i][0]] < max_len and abs(med[i - 1] - med[i + 1]) < tol and abs(med[i] - med[i - 1]) > tol:
                segs[i - 1:i + 2] = [(segs[i - 1][0], segs[i + 1][1])]; break
        else:
            return segs


def merge_small(t, s, segs, min_step):
    """Offsets that differ by less than ~1 frame are drift, not edits: join them (keeps sync within min_step)."""
    segs = list(segs)
    while True:
        med = [np.median(s[a:b]) for a, b in segs]
        steps = [abs(med[i + 1] - med[i]) for i in range(len(segs) - 1)]
        if not steps or min(steps) >= min_step: return segs
        i = int(np.argmin(steps))
        if np.abs(s[segs[i][0]:segs[i + 1][1]] - np.median(s[segs[i][0]:segs[i + 1][1]])).max() > 2 * min_step:
            return segs                                                  # joining would leave a real error
        segs[i:i + 2] = [(segs[i][0], segs[i + 1][1])]


def split_short(t, s, c, segs, tol=0.045, min_len=8.0, conf=0.7, max_dev=0.5):
    """Sound mode: a dub's music/effects can sit at their own offset for one scene (10-20 s), shorter than segment()
    resolves. A run of >= min_len s of confident windows all tol..max_dev off the segment's median on the same side becomes
    its own segment (recursively); outer pieces of < 3 windows join the run, so neighbouring cut ranges cannot cross.
    Bigger excursions that come back are false locks on repeated music (drop_blips' rule), never scenes."""
    out, todo = [], list(segs)
    while todo:
        a, b = todo.pop(0)
        e = s[a:b] - np.median(s[a:b]); idx = [i for i in range(b - a) if c[a + i] > conf and tol < abs(e[i]) <= max_dev]
        best, k = None, 0
        while k < len(idx):
            j = k
            while j + 1 < len(idx) and np.sign(e[idx[j + 1]]) == np.sign(e[idx[k]]) and t[a + idx[j + 1]] - t[a + idx[j]] < 4 \
                    and all(c[a + x] <= conf for x in range(idx[j] + 1, idx[j + 1])): j += 1
            if t[a + idx[j]] - t[a + idx[k]] >= min_len and (best is None or idx[j] - idx[k] > best[1] - best[0]): best = (idx[k], idx[j])
            k = j + 1
        if best is None: out.append((a, b)); continue
        i0, i1 = a + best[0], a + best[1] + 1
        if i0 - a < 3: i0 = a
        if b - i1 < 3: i1 = b
        if (i0, i1) == (a, b): out.append((a, b)); continue
        todo[:0] = [p for p in ((a, i0), (i0, i1), (i1, b)) if p[1] > p[0]]
    return sorted(out)


def absorb_weak(t, s, c, segs, conf=0.7, max_len=20.0):
    """A short segment carried by weak windows only (< 3 confident) is a false lock, not a scene of its own:
    it joins the neighbour whose offset it is closest to."""
    segs = list(segs)
    while len(segs) > 1:
        med = [np.median(s[a:b]) for a, b in segs]
        weak = [i for i, (a, b) in enumerate(segs) if t[b - 1] - t[a] < max_len and (c[a:b] > conf).sum() < 3]
        if not weak: return segs
        i = weak[0]; j = min([x for x in (i - 1, i + 1) if 0 <= x < len(segs)], key=lambda x: abs(med[x] - med[i]))
        lo, hi = min(i, j), max(i, j); segs[lo:hi + 1] = [(segs[lo][0], segs[hi][1])]
    return segs


def refine_sound(t, s, c, segs):
    """Sound mode after segment(): drop weak-only false locks, split out short scenes, drop weak leftovers."""
    return absorb_weak(t, s, c, split_short(t, s, c, absorb_weak(t, s, c, segs)))


def picture_offset(V, A, r, v0, dur, guess, reach=12.0):
    """Frame-exact picture offset (conformed audio-source time - video time) of one stretch, searched +-reach around
    `guess`; None when the picture does not match confidently (titles on black, cards only one release has)."""
    tv, nv = _thumbs(V, v0, dur, 24)
    a0_ = max(0.0, r * (v0 + guess - reach)); ta, _ = _thumbs(A, a0_, r * (dur + 2 * reach), 48)
    if len(tv) < 24 * dur * 0.8 or len(ta) < 48: return None
    cc = tv @ ta.T; j = cc.argmax(1); ok = (cc[np.arange(len(tv)), j] > 0.85) & (nv > 3)
    if ok.sum() < 0.5 * len(tv): return None
    e = (a0_ + j[ok] / 48.0) / r - (v0 + np.nonzero(ok)[0] / 24.0); m = float(np.median(e))
    return m if np.median(abs(e - m)) < 0.05 else None


def picture_fallback(V, A, r, t, s, c, total, conf=0.8, min_blind=30.0, tol=0.25):
    """Sound mode: >= min_blind s without one confident window has no sound evidence (dub-only title music, silence),
    so the sound guess there is just a guess. The picture decides: picture offset + the dub's slip against the picture
    next door, used where it departs from the guess by more than tol (the scene-to-scene slip spread). Returns t, s, c."""
    global INNER
    if A.get('kind') == 'audio_only': return t, s, c                       # no picture to ask
    keep, INNER = INNER, True                                              # centre crop: logos/watermarks sit at the edges
    i = np.nonzero(c > conf)[0]                                            # evidence = confident AND a neighbour agrees
    agree = (abs(np.diff(t[i])) < 6) & (abs(np.diff(s[i])) < 0.1)          # (a lone lock is a false lock on looped music)
    i = i[np.r_[agree, False] | np.r_[False, agree]]
    ct = t[i]; edges = np.r_[0.0, ct, total]; changed = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi - lo < min_blind: continue
        lo, hi = (lo + 4 if lo > 0 else 0.0), (hi - 4 if hi < total else total)
        before = lo > 0                                                    # slip from the preceding side, else the following one
        nb = (ct >= lo - 34) & (ct <= lo - 4) if before else (ct >= hi + 4) & (ct <= hi + 34)
        sel = (c > conf) & np.isin(t, ct[nb])
        if sel.sum() < 3: continue
        nb_s = float(np.median(s[sel])); nb_v = (lo - 24) if before else (hi + 4)
        nb_p = picture_offset(V, A, r, max(0.0, nb_v), 20.0, nb_s); edge = lo == 0 or hi == total
        if nb_p is None and not edge: continue
        w = (t >= lo) & (t <= hi)
        def guess(x): return np.interp(x, t[w], s[w]) if w.sum() >= 2 else np.full(np.shape(x), nb_s)
        sub, how = [], 'picture + slip'
        if nb_p is not None:
            slip = nb_s - nb_p
            def pic(v, d):
                for g in (float(guess(v + d / 2)), nb_p):
                    p = picture_offset(V, A, r, v, d, g)
                    if p is not None: return p + slip
                return None
            vm = max(lo, (lo + hi) / 2 - 5); pm = pic(vm, min(10.0, hi - vm))   # one look first: most guesses hold
            if pm is not None and abs(pm - float(guess(vm + 5))) <= tol: continue
            sub = [(v + 5, p) for v in np.arange(lo, hi - 5, 5.0) for p in [pic(v, min(10.0, hi - v))] if p is not None]
        if not sub:
            if not edge: continue
            # start/end of the film with no evidence at all (title cards, credits only one release has): no cut, carry on
            sub, how, slip = [(lo, nb_s), (hi, nb_s)], 'neighbour offset carried', 0.0
        sv = np.array(sub); g = guess(sv[:, 0])
        if np.median(abs(sv[:, 1] - g)) <= tol: continue
        tn = np.arange(lo, hi, 2.0); sn = sv[np.abs(tn[:, None] - sv[None, :, 0]).argmin(1), 1]
        t = np.r_[t[~w], tn]; s = np.r_[s[~w], sn]; c = np.r_[c[~w], np.full(len(tn), conf + 0.01)]
        o = np.argsort(t); t, s, c = t[o], s[o], c[o]
        changed.append(f'{hms(lo)}-{hms(hi)} {float(np.median(sv[:, 1])):+.3f} s (sound guess {float(np.median(g)):+.3f}, slip {slip * 1000:+.0f} ms): {how}')
    INNER = keep
    for x in changed: log(f'  no sound evidence {x}')
    return t, s, c


def _cut_by_sound(we, ds, a0lag, lo, hi, s1, s2, require_support=False):
    """Best cut time in [lo, hi]: left of it offset s1 fits, right of it s2 fits (z-scored squared error)."""
    k0, k1 = int(lo * ER), int(hi * ER)
    a = we[k0:k1]
    refusal = f'DO NOT DELIVER: picture and sound cannot resolve the edit near {lo:.3f} s'
    if require_support and (len(a) < ER or a.std() < .05):
        raise AmbiguousCut(refusal)
    a = (a - a.mean()) / (a.std() + 1e-9)
    z = []
    for s in (s1, s2):
        b = ds[int((lo + s) * ER):int((lo + s) * ER) + len(a)]
        if require_support and (lo + s < 0 or len(b) < len(a) or b.std() < .05):
            raise AmbiguousCut(refusal)
        if len(b) < len(a): return (lo + hi) / 2
        b = (b - b.mean()) / (b.std() + 1e-9); z.append(-(a - b) ** 2)
    left = np.cumsum(np.r_[0, z[0]]); right = np.cumsum(np.r_[0, z[1]])
    sc = left + (right[-1] - right)
    k = int(np.argmax(sc))
    if require_support:
        far = np.abs(np.arange(len(sc)) - k) > ER // 10
        if min(k, len(a) - k) < ER // 4 or sc[k] - sc[far].max() < .1:
            raise AmbiguousCut(refusal)
    return lo + k / ER


class AmbiguousCut(SystemExit):
    """No defensible picture boundary for this edit."""
    def __init__(self, msg, best=None):
        super().__init__(msg)
        self.best = best


def picture_boundary(before, after, lo, shift, gap=0):
    """Score the two alignments, excluding any missing frames between them.
    Test separated alternatives and require local support on both sides of
    substantial edits. Small drift steps still go through the dense sync audit.
    """
    n = len(before) - gap
    if n <= 0:
        raise AmbiguousCut(f'DO NOT DELIVER: no picture evidence for cut near {lo:.3f} s')
    left, right = before[:n], after[gap:]
    score = np.cumsum(np.r_[0., left - right], dtype=np.float64)
    k = int(score.argmax())
    if abs(shift) >= .5 and n >= 12:
        far = np.abs(np.arange(n + 1) - k) > 2
        margin = score[k] - score[far].max()
        a, b = left[max(0, k - 24):k], right[k:k + 24]
        if margin < .015:
            raise AmbiguousCut(f'DO NOT DELIVER: ambiguous picture cut near {lo + k / 24:.3f} s '
                               f'(step {shift:+.3f} s, margin {margin:.4f}). Check the edit or align by sound.',
                               best=lo + k / 24.)
        if min(np.count_nonzero(a > .5), np.count_nonzero(b > .5)) < 3:
            log(f'  warning: weak local picture support near {lo + k / 24:.3f} s '
                f'(step {shift:+.3f} s, margin {margin:.4f}); using best cut for synccheck')
    return lo + k / 24.


def _cut_by_picture(V, A, r, lo, hi, s1, s2, warn_only=False):
    """Cut at frame accuracy: which of the two offsets matches each video frame's picture better."""
    lo = max(0.0, lo); dur = hi - lo
    tv, _ = _thumbs(V, lo, dur, 24)
    a_lo = r * (lo + min(s1, s2)) - 1.0
    ta, _ = _thumbs(A, max(0.0, a_lo), r * dur + abs(s2 - s1) * r + 3.0, 24)
    c = []
    for s in (s1, s2):
        idx = np.round((r * (lo + np.arange(len(tv)) / 24.0 + s) - max(0.0, a_lo)) * 24).astype(int)
        ok = (idx >= 0) & (idx < len(ta))
        v = np.full(len(tv), -1.0); v[ok] = (tv[ok] * ta[idx[ok]]).sum(1); c.append(v)
    gap = round((s1 - s2) * 24)
    # An insertion in the target has no picture match in its interior.
    # A larger backwards jump can instead be a reordered scene.
    try:
        return picture_boundary(*c, lo, s2 - s1, gap if 0 < gap < len(tv) else 0)
    except AmbiguousCut as e:
        if warn_only and e.best is not None:
            log(f'  warning: {e} (using best cut for synccheck)')
            return e.best
        raise


def _quiet(we, p, lo, hi, reach=0.5):
    """Move p to the quietest 100 ms within +-reach (and inside [lo, hi]): a cut there is inaudible."""
    sm = np.convolve(we, np.ones(10) / 10, 'same')
    a, b = int(max(lo, p - reach) * ER), int(min(hi, p + reach) * ER)
    return (a + int(np.argmin(sm[a:b]))) / ER if b > a else p


# ------------------------------------------------------------------ tracks
MIN_FILL = 1.0     # shorter gaps use the same track's ambience


def level_gain(out, r, a0):
    """dB to apply to the video source's audio so it sits at the audio source's loudness (median over matched stretches)."""
    v, a = _RAW['v'], _RAW['a']; g = []
    for v0, v1, s in out:
        if s is None or v1 - v0 < 80: continue
        for t in np.arange(v0 + 10, v1 - 30, max(30.0, (v1 - v0) / 6)):
            ta = r * (t + s) - a0
            if ta < 0: continue
            xv = v[int(t * 8000):int((t + 20) * 8000)]; xa = a[int(ta * 8000):int((ta + 20 * r) * 8000)]
            if len(xv) < 150000 or len(xa) < 100000: continue
            rv, ra = np.sqrt((xv.astype(np.float64) ** 2).mean()), np.sqrt((xa.astype(np.float64) ** 2).mean())
            if rv > 50 and ra > 50: g.append(20 * np.log10(ra / rv))
    # +-20 dB: a loud YouTube dub sat 15.5 dB above the AMZN 5.1 (Example: -8.1 vs -23.6 LUFS); a +-12 cap left the fills
    # 3.5 dB quiet once the whole track was brought down to the original's level
    return float(np.clip(np.median(g), -20, 20)) if len(g) >= 5 else 0.0


def fill_gain(cfg, out, r, a0):
    """[audio] fill_gain_db (measured, e.g. the R128 loudness difference) if set, else level_gain's estimate. The estimate
    is a mono 8 kHz RMS: against a 5.1 original it read 20 dB where R128 said 15.5 (example), fills 4.7 dB too loud."""
    v = cfg['audio'].get('fill_gain_db')
    return float(v) if v is not None and v != '' else level_gain(out, r, a0)


MUTE_FADE = 0.05   # s: ramps at the edges of a muted range, so the cut is not a click


def parse_ranges(spec):
    """["0-22.32", "1:00:00-1:00:05"] -> [(0.0, 22.32), (3600.0, 3605.0)]; refuses a malformed or empty range."""
    out = []
    for s in spec or []:
        try:
            a, b = (sum(float(x) * 60 ** i for i, x in enumerate(reversed(p.strip().split(':')))) for p in str(s).split('-'))
        except ValueError:
            raise SystemExit(f'[audio] mute: cannot read "{s}" (use "start-end" in seconds or h:mm:ss)')
        if b <= a: raise SystemExit(f'[audio] mute: "{s}" ends before it starts')
        out.append((a, b))
    return sorted(out)


def mute_gain(n0, n, ranges, sr=SR):
    """Gain (n,) for output samples n0..n0+n: 0 inside each muted range, 1 outside, linear MUTE_FADE ramps just outside it."""
    t = (n0 + np.arange(n)) / sr; g = np.ones(n, np.float32)
    for a, b in ranges:
        g = np.minimum(g, np.clip(np.maximum((a - t) / MUTE_FADE, (t - b) / MUTE_FADE), 0.0, 1.0).astype(np.float32))
    return g


def fill_pcm(V, t0, n, ch, gain_db):
    """n samples of the VIDEO source's own audio from time t0, upmixed to `ch`, level-matched, 10 ms fades:
    used where the audio source has no footage (extra scenes, music) instead of silence."""
    vch = int((V.get('audio') or [{}])[0].get('channels', 2))
    # a 5.1 video track fills a 5.1 gap channel for channel: the stereo-only pan dropped its centre, i.e. the dialogue
    # (filled gaps once sounded nearly silent); only a stereo track is upmixed
    pan = None if vch == ch else {1: 'pan=mono|c0=0.5*FL+0.5*FR',
                                  6: 'pan=5.1(side)|FL=0.8*FL|FR=0.8*FR|FC=0.4*FL+0.4*FR|LFE=0*FL|SL=0*FL|SR=0*FR'}.get(ch)
    af = ['aresample=48000'] + ([pan] if pan else []) + [f'volume={gain_db:.2f}dB']
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{max(t0, 0):.6f}', '-t', f'{n / SR + 0.05:.6f}', '-i', V['path'], '-map', '0:a:0',
                        '-vn', '-af', ','.join(af), '-f', 'f32le', '-ac', str(ch), '-ar', str(SR), '-'], capture_output=True)
    x = np.frombuffer(p.stdout, np.float32).reshape(-1, ch)[:n].copy()
    if len(x) < n: x = np.vstack([x, np.zeros((n - len(x), ch), np.float32)])
    k = min(int(0.01 * SR), n // 2)
    if k: x[:k] *= np.linspace(0, 1, k)[:, None]; x[-k:] *= np.linspace(1, 0, k)[:, None]
    return x.tobytes()


XF_JOIN = 0.08      # s, equal-power crossfade where the audio source meets a fill or silence (RULES.md section 4)
EDGE_IN, EDGE_OUT = 0.02, 0.12   # s, fade of the track's first / last samples: a track never starts or stops abruptly


def _ep(n):
    """Equal-power fade curves of n samples: (out, in), out**2 + in**2 = 1."""
    t = (np.arange(n) + 0.5) / max(n, 1) * (np.pi / 2)
    return np.cos(t).astype(np.float32), np.sin(t).astype(np.float32)


def side_len(n):
    """Context to decode per side. Short bridges only use the edges for fades."""
    return n if n < MIN_FILL * SR else min(int(XF_JOIN * SR), n // 2)


def hole_pcm(n, ch, tail=None, head=None, fill=None, xref=None, yref=None):
    """Audio for a hole of n output samples (footage the audio source lacks), never digital silence inside loud audio:
    tail = the audio source's own continuation past the previous piece's end, head = its pre-roll ending where the next
    piece starts (each side_len(n) samples, None at the track's start/end).
    - short interior hole: brief fades into approved matching audio or phase-randomised ambience;
    - longer hole: `fill` (the other release, level-matched; None = silence, for another language) with each side
      crossfaded equal-power into it over XF_JOIN."""
    from .audio import onset, fade_window, fade_curves
    k = side_len(n)
    # the tail must be gone before it starts a sound of its own, the head must not come in before its last one (xref /
    # yref: the audio that really plays before / after the hole)
    a = onset(tail[:k], xref) if tail is not None and xref is not None else None
    b = onset(head[-k:], yref, last=True) if head is not None and yref is not None else None
    if n < MIN_FILL * SR:
        if fill is not None and tail is not None and head is not None:
            # Only a few milliseconds of each handle: a longer fade can play
            # the next syllable early, or bring the last one back.
            y = np.array(fill, np.float32, copy=True).reshape(n, ch)
            k = min(SR // 100, n // 2)
            if k:
                fo, fi = fade_curves(k, 0, k)
                y[:k] = y[:k] * fi[:, None] + tail[:k] * fo[:, None]
                y[-k:] = y[-k:] * fo[:, None] + head[-k:] * fi[:, None]
            return y
        if tail is not None and head is not None and n > SR // 50:
            return continuity.bridge(tail[:n], head[-n:], tail if xref is None else xref,
                                     head if yref is None else yref, a, b)
        y = np.zeros((n, ch), np.float32)
        s, e = (0, n) if tail is None or head is None else fade_window(n, 0, n, a, b)
        if tail is not None and head is None: s, e = 0, n if a is None else max(a, 1)
        if head is not None and tail is None: s, e = (0 if b is None else min(b, n - 1)), n
        fo, fi = fade_curves(n, s, e)
        if tail is not None: y += tail[:n] * fo[:, None]
        if head is not None: y += head[-n:] * fi[:, None]
        return y
    y = np.zeros((n, ch), np.float32) if fill is None else np.array(fill, np.float32).reshape(n, ch).copy()
    if tail is not None:
        ka = k if a is None else max(min(a, k), 96)
        fo, fi = fade_curves(k, 0, ka); y[:k] *= fi[:, None]; y[:k] += tail[:k] * fo[:, None]
    else:
        fo, fi = _ep(k); y[:k] *= fi[:, None]
    if head is not None:
        kb = 0 if b is None else min(b, k - 96)
        fo, fi = fade_curves(k, kb, k); y[n - k:] *= fo[:, None]; y[n - k:] += head[-k:] * fi[:, None]
    else:
        fo, fi = _ep(k); y[n - k:] *= fo[:, None]
    return y


def mirror_bridge(pre, post, m, ch):
    """m samples for a timestamp hole (packets the source lost): `pre`'s end played backwards fades out while `post`'s
    start, played backwards up to it, fades in (equal power). Starts at pre's last sample and ends at post's first: no
    digital silence, no step. Replaces the zeros aresample=async wrote there (example DTS: 15 ms dropout)."""
    def ext(x, rev_end):
        if x is None or not len(x): return None
        x = x[::-1] if rev_end else x
        if len(x) < m: x = np.pad(x, ((0, m - len(x)), (0, 0)), mode='symmetric')
        x = x[:m]
        return x if rev_end else x[::-1]
    a = ext(pre, True)                                    # pre[-1], pre[-2], ...
    b = ext(post[:m] if post is not None else None, False)  # ..., post[1], post[0]
    if a is None and b is None: return np.zeros((m, ch), np.float32)
    if b is None: return (a * _ep(m)[0][:, None]).astype(np.float32)
    if a is None: return (b * _ep(m)[1][:, None]).astype(np.float32)
    fo, fi = _ep(m)
    return (a * fo[:, None] + b * fi[:, None]).astype(np.float32)


def plan_pieces(segs, total):
    """segs (v0, v1, shift|None) in seconds -> contiguous [(n0, n1, shift|None)] in output samples covering [0, total]:
    the gaps between segments become holes (None), adjacent holes merge."""
    N = round(total * SR); out = []; pos = 0
    def add(a, b, s):
        if b <= a: return
        if s is None and out and out[-1][2] is None: out[-1] = (out[-1][0], b, None)
        else: out.append((a, b, s))
    for v0, v1, s in segs:
        n0, n1 = min(round(v0 * SR), N), min(round(v1 * SR), N)
        if n0 > pos: add(pos, n0, None); pos = n0
        if n1 > pos: add(pos, n1, s); pos = n1
    if pos < N: add(pos, N, None)
    return out


def limiter_af(limit_db):
    """Sample-peak ceiling at limit_db dBFS: lookahead limiter with its delay compensated (latency=1; without it the
    track comes out `attack` ms late) and auto-levelling off (level=0 would otherwise renormalise the whole track)."""
    return f'alimiter=limit={10 ** (limit_db / 20):.6f}:attack=5:release=50:level=0:latency=1'


def use_video_fill(v, trk, n, interior):
    """v is only supplied if fill is enabled. Short gaps require a positive
    same-language match, never just a pair of missing language tags."""
    if v is None: return False
    if n >= MIN_FILL * SR: return True
    lang = (trk.get('language') or '').lower()
    ref = ((v.get('audio') or [{}])[0].get('language') or '').lower()
    return interior and n > SR // 50 and lang not in ('', 'und') and lang == ref


def tempo_filters(rate, pitch, rb):
    """For modest pitch-neutral corrections use waveform overlap-add. The
    phase vocoder gave sustained vowels a metallic tail on Ye Maaya Chesave."""
    if pitch == rate:
        return pcm.speed_filters(rate)
    if pitch == 1. and .94 <= rate <= 1.06:
        return [f'atempo={rate:.8f}']
    return [f'rubberband=tempo={rate:.8f}:pitch={pitch:.8f}:{rb}']


def build_track(A, trk, segs, total, r, out, pts0, rb, pitch=1.0, V=None, gain=0.0, gain_db=0.0, mute=(), limit_db=None):
    """gain_db: [audio] gain_db, applied to the whole track before the encoder (headroom for an already clipped source:
    a YouTube AAC track peaked 1.51 and the 0.96 stretch + re-encode pushed it to 1.705, past the audio QA limit).
    limit_db: [audio] limit_db, a peak ceiling after the gain (example: the DVD's Telugu AC3 sat 14 dB under the Tamil
    original; its louder DTS mix, brought to the original's level, still had a few overs)."""
    from .audio import ENC_DELAY, DEFAULT_BR, MIN_BR, source_dialnorm
    ch = trk['channels']; layout = trk['layout'] or DEFAULT_LAYOUT.get(ch, f'{ch}c')
    if trk['codec'] == 'flac':
        name, extra = 'flac', ['-sample_fmt', 's32', '-bits_per_raw_sample', '24']
    else:
        name, extra = ENC[trk['codec']]
    br = trk['bitrate'] or {**DEFAULT_BR, 'dts': 768000}.get(trk['codec'], 256000)
    br = max(br, MIN_BR.get(trk['codec'], 0))
    if trk['codec'] == 'dts': br = 1509000 if br > 1000000 else 768000
    N = round(total * SR)
    dn = source_dialnorm(A['path'], trk.get('own_aindex', trk['aindex']), trk['codec'])   # [audio] track_source: this track's own
    edge = f'afade=t=in:d={EDGE_IN}:curve=qsin,afade=t=out:st={max(0.0, N / SR - EDGE_OUT):.6f}:d={EDGE_OUT}:curve=qsin'
    if limit_db is not None:
        edge = limiter_af(limit_db) + ',' + edge
    if gain_db:
        edge = f'volume={gain_db:.2f}dB,' + edge
    if trk['codec'] in ENC_DELAY:
        edge += f',atrim=start_sample={ENC_DELAY[trk["codec"]]},asetpts=N/SR/TB'
    enc_cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'f32le', '-ar', str(SR), '-ch_layout', layout, '-i', '-',
               '-af', edge, '-c:a', name, *extra]
    if name != 'flac':
        enc_cmd += ['-b:a', str(br)]
    else:
        br = 0
    if trk['codec'] in ('ac3', 'eac3') and dn is not None:
        enc_cmd += ['-dialnorm', str(dn)]
    # decoded sample-continuous: this track's own timestamp holes are bridged below (aresample=async wrote digital
    # zeros into them: a DTS stream lost one packet, a 15 ms dropout inside dialogue)
    holes = [h for h in pts_holes(A['path'], trk['aindex'], 0.005) if h[1] > h[0]]
    pos = 0                                                                # output samples written
    recent = np.zeros((0, ch), np.float32)                                 # the last ~0.1 s written (what plays before a cut)
    def put(x):
        nonlocal pos, recent
        x = np.ascontiguousarray(x, np.float32)
        if mute and any(a - MUTE_FADE < (pos + len(x)) / SR and b + MUTE_FADE > pos / SR for a, b in mute):
            x = x * mute_gain(pos, len(x), mute)[:, None]                  # [audio] mute: user-asked silent ranges
        enc.stdin.write(x.tobytes()); pos += len(x)
        recent = np.concatenate([recent, x])[-4800:]

    def stream(t, n, r):
        """n output samples of the audio source from its file time t (speed-conformed), in blocks; zeros before it
        starts or after it ends; its timestamp holes bridged (mirror_bridge) at their place on the file clock."""
        t_end = t + n * r / SR; runs = []; gaps = []; cur = 0
        for h0, h1 in holes:
            if h1 <= t or h0 >= t_end: continue
            a = max(cur, min(n, round((h0 - t) / r * SR))); b = max(a, min(n, round((h1 - t) / r * SR)))
            runs.append((cur, a)); gaps.append(b - a); cur = b
        runs.append((cur, n))
        pre = None
        for i, (s0, s1) in enumerate(runs):
            blocks = decode(t + s0 / SR * r, s1 - s0, r) if s1 > s0 else iter(())
            last = []
            if i > 0 and gaps[i - 1] > 0:
                m = gaps[i - 1]; head = []; got = 0
                for x in blocks:
                    head.append(x); got += len(x)
                    if got >= m: break
                after = np.concatenate(head) if head else None
                if m > SR // 50 and pre is not None and after is not None:
                    yield continuity.bridge(np.broadcast_to(pre[-1], (m, ch)), np.broadcast_to(after[0], (m, ch)),
                                            pre, after)
                else:
                    yield mirror_bridge(pre, after, m, ch)
                for x in head:
                    last.append(x[-SR // 10:]); last = last[-2:]; yield x
            for x in blocks:
                last.append(x[-SR // 10:]); last = last[-2:]; yield x
            pre = np.concatenate(last)[-SR // 10:] if last else pre

    def decode(t, n, rate):
        # Decoded PCM excludes lost packets. stream() restores those holes
        # once, at their file timestamps, with the existing bridge policy.
        missing = sum(max(0., min(t, end) - begin) for begin, end in holes)
        start = round((t - pts0 - missing) * SR / r)
        if rate == r:
            yield from reader.blocks(start, n)
        else:
            yield from reader.stretch(start, n, rate / r)

    ramps = {round(x['start'] * SR): x['tempo'] for x in trk.get('ramps', [])}
    # Splitting a continuous run for analysis must not crossfade it with
    # itself (an equal-power mix of identical audio would boost it by 3 dB).
    pieces = []
    for a, b, shift in plan_pieces(segs, total):
        if pieces and shift == pieces[-1][2] and a not in ramps and pieces[-1][0] not in ramps:
            pieces[-1] = (pieces[-1][0], b, shift)
        else:
            pieces.append((a, b, shift))
    seams = []; filled = []; bridged = []
    pending = None                                                         # (hole n, tail, at) waiting for the next piece's head
    tail = None                                                            # the last piece's continuation into the hole after it
    def flush(n, tail, head, at, yref=None):
        fill = None
        if use_video_fill(V, trk, n, tail is not None and head is not None):
            fill = np.frombuffer(fill_pcm(V, at / SR, n, ch, gain), np.float32).reshape(n, ch); filled.append((at / SR, n / SR))
        elif n < MIN_FILL * SR and (tail is not None or head is not None): bridged.append((at / SR, n / SR))
        put(hole_pcm(n, ch, tail, head, fill, xref=recent if len(recent) >= 960 else None,
                     yref=yref if yref is not None and len(yref) >= 960 else None))
    filters = tempo_filters(r, pitch, rb)
    with pcm.Reader(A['path'], trk['aindex'], ch, filters) as reader, subprocess.Popen(
            enc_cmd + [out], stdin=subprocess.PIPE) as enc:
        for k, (n0, n1, s) in enumerate(pieces):
            if s is None:
                if k > 0: seams.append(n0 / SR)
                if k == len(pieces) - 1: flush(n1 - n0, tail, None, n0)
                else: pending = (n1 - n0, tail, n0)
                tail = None; continue
            if k > 0: seams.append(n0 / SR)
            pre = side_len(pending[0]) if pending else 0
            nxt = pieces[k + 1] if k + 1 < len(pieces) else None
            need = n1 - n0
            if nxt is not None and nxt[2] is None: post = side_len(nxt[1] - nxt[0])   # continuation into the next hole
            elif nxt is not None: post = min(int(XF_JOIN * SR), nxt[1] - nxt[0])     # a direct cut: crossfades into the next piece
            else: post = 0
            # a direct cut from the previous piece: its continuation fades out over this piece's first samples (equal power)
            xin = tail if pending is None and tail is not None else None
            if xin is not None:                                                # ... gone before it starts a sound of its own
                from .audio import onset
                kx = min(len(xin), need); a_ = onset(xin[:kx], recent) if len(recent) >= 960 else None
                if a_ is not None: kx = max(min(kx, a_), min(96, kx))
                xfo, xfi = _ep(kx); xin = xin[:kx]
            tot = pre + need + post
            rate = r * ramps.get(n0, 1.)
            t0 = r * (n0 / SR + s) - rate * pre / SR
            buf_head = []; got = 0; tail_parts = []
            for x in stream(t0, tot, rate):
                a, b = got, got + len(x); got = b
                if a < pre: buf_head.append(x[:pre - a])
                if pending is not None and got >= pre:
                    hn, ht, hat = pending; pending = None
                    flush(hn, ht, np.concatenate(buf_head)[:pre] if pre else None, hat, yref=x[max(0, pre - a):][:4800])
                lo, hi = max(a, pre), min(b, pre + need)
                if hi > lo:
                    y = x[lo - a:hi - a]
                    if xin is not None and lo - pre < kx:                      # inside the crossfade window of the cut
                        i0, i1 = lo - pre, min(hi - pre, kx); y = y.copy()
                        y[:i1 - i0] = y[:i1 - i0] * xfi[i0:i1, None] + xin[i0:i1] * xfo[i0:i1, None]
                    put(y)
                if b > pre + need: tail_parts.append(x[max(a, pre + need) - a:])
            tail = np.concatenate(tail_parts)[:post] if post and tail_parts else None
        if pending is not None: flush(pending[0], pending[1], None, pending[2])
        if trk['codec'] in ENC_DELAY:
            enc.stdin.write(np.zeros((ENC_DELAY[trk['codec']], ch), np.float32).tobytes())
    if enc.returncode: raise SystemExit(f'audio encode failed ({trk["codec"]})')
    if pos != N: raise SystemExit(f'audio build: wrote {pos} samples, expected {N} - report this')
    with open(out + '.seams.json', 'w') as sf:
        json.dump({'codec': trk['codec'], 'filters': filters, 'seams': [round(t, 3) for t in seams], 'filled': filled,
                   'bridged': bridged, **trk.get('continuity', {})}, sf)
    log(f'  {len(seams)} joins (equal-power crossfades); {len(bridged)} short holes bridged with the audio source\'s own sound'
        + (f', {len(filled)} filled from the video source\'s audio ({sum(d for _, d in filled):.1f} s)' if filled else ''))
    return pos / SR, br


def passthrough_track(A, trk, segs, total, out, pts0, V=None, gain=0.0, r=1.0, env=None, a0=0.0):
    """Same speed: copy the original DTS/AC3/E-AC3 frames bit-for-bit, cut on codec-frame boundaries
    (within half a frame = 16 ms for AC3/E-AC3, 5 ms for DTS); gaps are properly encoded silent frames."""
    from .audio import _packets, _exact_fdur, silent_frame
    raw = out + '.src'
    sh(['ffmpeg', '-y', '-v', 'error', '-nostdin', '-i', A['path'], '-map', f'0:a:{trk["aindex"]}', '-c', 'copy', '-f', RAW[trk['codec']], raw])
    rows = _packets(A['path'], f'a:{trk["aindex"]}')
    sizes = np.array([int(x[1]) for x in rows]); first = float(rows[0][0]); fdur = _exact_fdur(rows)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    data = open(raw, 'rb').read(); os.remove(raw)
    if len(data) != offs[-1]: raise SystemExit(f'raw stream size mismatch for {trk["codec"]}; cannot pass through')
    if trk['codec'] == 'ac3':                                              # re-encoded frames carry the source's mix levels
        from .audio import ac3_bsi
        trk = dict(trk, bsi=ac3_bsi(data[:offs[1]]))
    silence = silent_frame(trk, int(np.median(sizes)), fdur, out + '.sil'); produced = 0
    ch = trk['channels']; layout = trk['layout'] or DEFAULT_LAYOUT.get(ch, f'{ch}c'); fb = len(silence)
    name, extra = ENC[trk['codec']]; br = int(round(fb * 8 / fdur))

    from .audio import ac3_dialnorm as _a3dn, eac3_dialnorm as _e3dn, encode_with_drc, ac3_meta_opts
    src_dn = (_a3dn if trk['codec'] == 'ac3' else _e3dn)(data[:offs[1]]) if trk['codec'] in ('ac3', 'eac3') else None
    fills = {}                                                             # id(fill array) -> (t0, n): gets the source's DRC below

    def gap(t0, n, dbs=None):                                              # n frames of the video source's audio, same codec/bitrate/layout
        if V is None or n * fdur < MIN_FILL: return silence * n
        pcm = np.frombuffer(fill_pcm(V, t0, int(round(n * fdur * SR)), ch, gain), np.float32).reshape(-1, ch)
        trkx = dict(trk, layout=layout)
        e = encode_with_drc(pcm, trkx, br, src_dn, out + '.fill', 0, n, dbs or [None] * n) if trk['codec'] in ('ac3', 'eac3') else None
        if e is None:                                                      # encoder gave fewer frames (or not AC3/E-AC3): as before
            e = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'f32le', '-ar', str(SR), '-ch_layout', layout, '-i', '-', '-c:a', name, *extra,
                                '-b:a', str(br)] + (['-dialnorm', str(src_dn)] if src_dn is not None else [])
                               + (ac3_meta_opts(trk.get('bsi')) if trk['codec'] == 'ac3' else []) + ['-f', RAW[trk['codec']], '-'],
                               input=pcm.tobytes(), capture_output=True).stdout[:n * fb]
        e = e[:n * fb]
        return e + silence * ((n * fb - len(e)) // fb)
    sm = np.convolve(env, np.ones(5) / 5, 'same') if env is not None and len(env) else None
    # Keep the speed correction below a single codec frame, including search
    # slack. In particular a DTS frame can be only 10.67 ms.
    interval = min(15., 0.7 * fdur / max(abs(r - 1), 1e-9))
    radius = round(min(1.5, interval / 5) * 100)

    def chunks(v0, v1, s):
        """Speed differs by a hair (e.g. 24 vs 23.976): keep the original frames and re-sync periodically, each time
        at the quietest spot of the track, so a dropped/repeated frame (<= 1 codec frame) is inaudible."""
        if abs(r - 1) * (v1 - v0) <= 0.008 or sm is None or s is None: return [(v0, v1, s)]
        # x0.99972 is 85 ms over a 5-min segment
        pts = [v0]; v = v0
        while v1 - v > 1.3 * interval:
            i = int((r * (v + interval + s) - a0) * 100)
            lo, hi = max(0, i - radius), min(len(sm), i + radius)
            if hi <= lo: break
            v = (a0 + (lo + int(np.argmin(sm[lo:hi]))) / 100.0) / r - s; pts.append(v)
        pts.append(v1); return [(pts[k], pts[k + 1], s) for k in range(len(pts) - 1)]
    segs = [x for seg in segs for x in chunks(*seg)]
    from .audio import FrameArr, xf_capable, xf_join, xf_bridge, ac3_dialnorm, eac3_dialnorm, XF_FRAMES, XF_MS
    fmt = RAW[trk['codec']]; SRC = FrameArr(data, offs, fmt)
    pieces = []                                                            # (array, first frame, end frame, output frame of first, is_short_gap)

    def add(arr, lo, hi, at, is_short=False):
        if hi <= lo: return
        if not is_short and pieces and not pieces[-1][4] and pieces[-1][0] is arr and pieces[-1][2] == lo:
            pieces[-1] = (arr, pieces[-1][1], hi, pieces[-1][3], False)    # contiguous: no join
        else:
            pieces.append((arr, lo, hi, at, is_short))

    def add_gap(t0, n, at):
        short = n * fdur < MIN_FILL
        b = gap(t0, n); arr = FrameArr.fixed(b, fb, fmt); add(arr, 0, len(b) // fb, at, is_short=short)
        if V is not None and not short: fills[id(arr)] = (t0, n)
    for v0, v1, s in segs:
        n = round(v1 / fdur) - produced
        if n <= 0: continue
        if s is None: add_gap(produced * fdur, n, produced)
        else:
            k0 = round((r * (produced * fdur + s) - first) / fdur)         # source frame that plays at output frame `produced`
            lo, hi = max(k0, 0), min(k0 + n, len(sizes))
            pre = max(0, min(n, -k0)); post = n - pre - max(0, hi - lo)
            if pre: add_gap(produced * fdur, pre, produced)
            if hi > lo: add(SRC, lo, hi, produced + pre, is_short=False)
            if post > 0: add_gap((produced + pre + max(0, hi - lo)) * fdur, post, produced + pre + max(0, hi - lo))
        produced += n
    # A single frame may be shared by rounding / the periodic speed correction.
    packets = [(first + lo * fdur, first + hi * fdur, at * fdur)
               for arr, lo, hi, at, _ in pieces if arr is SRC]
    continuity.audit(packets, tolerance=fdur)
    for i, (arr, lo_, hi_, at_, sh_) in enumerate(pieces):               # fills play at the DRC of the source around them
        if id(arr) not in fills or trk['codec'] != 'ac3': continue
        d0 = pieces[i - 1][0].drc(pieces[i - 1][2] - 1) if i > 0 else None
        d1 = pieces[i + 1][0].drc(pieces[i + 1][1]) if i + 1 < len(pieces) else None
        if d0 is None and d1 is None: continue
        t0_, n_ = fills[id(arr)]
        d0, d1 = (d1 if d0 is None else d0), (d0 if d1 is None else d1)
        b = gap(t0_, n_, [d0 + (d1 - d0) * (k + 0.5) / n_ for k in range(n_)])
        pieces[i] = (FrameArr.fixed(b, fb, fmt), lo_, hi_, at_, sh_)
    K = XF_FRAMES; joins = {}; bridges = {}; plain = []
    can = xf_capable(trk, fdur)
    if can:
        dn = (ac3_dialnorm if trk['codec'] == 'ac3' else eac3_dialnorm)(data[:offs[1]]); brr = int(round(fb * 8 / fdur))
        # First pass: short ambience bridges, without looping the surrounding dialogue.
        for g in range(1, len(pieces) - 1):
            if not pieces[g][4] or pieces[g - 1][4] or pieces[g + 1][4]:
                continue
            (X, xl, xh, xa, _), (_, gl, gh, ga, _), (Y, yl, yh, ya, _) = pieces[g - 1], pieces[g], pieces[g + 1]
            xs = xl + (K if (g - 2 in bridges) else 0)
            if xh - xs < K or yh - yl < K:
                continue
            e = xf_bridge(trk, X, xh, Y, yl, gh - gl, brr, dn, out + '.xf', K=K)
            if e is not None:
                bridges[g] = e
        # Second pass: equal-power crossfade every remaining adjacent pair of pieces
        for i in range(len(pieces) - 1):
            if i in bridges or (i + 1) in bridges:
                continue
            (X, xl, xh, xa, _), (Y, yl, yh, ya, _) = pieces[i], pieces[i + 1]
            xs = xl + (K if (i - 1 in joins or i - 1 in bridges) else 0)   # head already taken by previous join/bridge
            ye = yh - (K if (i + 2 in bridges) else 0)                     # tail already reserved for a bridge after Y
            if xh - xs < K or ye - yl < K:
                plain.append(ya); continue                                 # a piece shorter than the crossfade: plain splice
            e = xf_join(trk, X, xh, Y, yl, brr, dn, out + '.xf')
            if e is None: plain.append(ya)
            else: joins[i] = e
    else:
        plain = [p[3] for p in pieces[1:]]
    # the track must neither start nor stop abruptly: fade the first frames in and the last frames out when they are not silent
    head = tail = None
    if can and pieces:
        from .audio import edge_fade
        arr0, lo0, hi0, _, _ = pieces[0]; arrN, loN, hiN, _, _ = pieces[-1]
        def loud(arr, k0, k1):
            x = arr.pcm(k0, k1, ch); return x is not None and len(x) and float(np.sqrt((x ** 2).mean())) > 1e-3
        if hi0 - lo0 >= 2 * K + 1 and loud(arr0, lo0, lo0 + 1):
            head = edge_fade(trk, arr0, lo0, hi0, False, brr, dn, out + '.ef', fade_ms=20)
        if hiN - loN >= 2 * K + 1 and loud(arrN, hiN - 1, hiN):
            tail = edge_fade(trk, arrN, loN, hiN, True, brr, dn, out + '.ef', fade_ms=120)
    with open(out, 'wb') as f:
        for i, (arr, lo, hi, at, _) in enumerate(pieces):
            if i in bridges:
                f.write(bridges[i]); continue
            s_ = lo + (K if (i - 1 in joins or i - 1 in bridges or (i == 0 and head)) else 0)
            e_ = hi - (K if (i in joins or i + 1 in bridges or (i == len(pieces) - 1 and tail)) else 0)
            if i == 0 and head: f.write(head)
            if e_ > s_: f.write(arr.data[arr.offs[s_]:arr.offs[e_]])
            if i in joins: f.write(joins[i])
            if i == len(pieces) - 1 and tail: f.write(tail)
    if trk['codec'] == 'ac3':                                              # refuse a stream whose metadata flips at joins
        from .audio import ac3_meta_mismatch
        bad = ac3_meta_mismatch(data, open(out, 'rb').read())
        if bad:
            raise SystemExit(f'{os.path.basename(out)}: re-encoded AC3 frames carry header metadata the source has not '
                             f'(first at {bad[0][0] * fdur:.3f} s: {bad[0][1]}); players would re-initialise at every join '
                             f'and drift. Report this.')
    seam_times = [round(p[3] * fdur, 3) for i, p in enumerate(pieces) if i > 0]
    with open(out + '.seams.json', 'w', encoding='utf-8') as sf:
        json.dump({'codec': trk['codec'], 'frame_s': fdur, 'seams': seam_times,
                   'crossfaded': [round(pieces[i + 1][3] * fdur, 3) for i in sorted(joins)],
                   'bridged': [round(pieces[g][3] * fdur, 3) for g in sorted(bridges)],
                   'plain': [round(p * fdur, 3) for p in plain], **trk.get('continuity', {}),
                   'packet_spans': packets}, sf)
    log(f'  {len(joins)} joins crossfaded, {len(bridges)} short holes bridged ({XF_MS} ms, {2 * K} frames re-encoded each)' +
        (f'; plain splices at {[round(p * fdur, 1) for p in plain][:8]}' if plain else '') +
        ('' if can else f'; {trk["codec"]} cannot be crossfaded losslessly (verify with audio-qa)'))
    return produced * fdur, trk['bitrate'] or int(np.median(sizes) * 8 / fdur)


def _has_interior_short_hole(segs, total):
    """True when the timeline has an interior gap shorter than MIN_FILL between two real audio pieces."""
    pieces = plan_pieces(segs, total)
    return any(pieces[i][2] is None and 0 < (pieces[i][1] - pieces[i][0]) / SR < MIN_FILL
               for i in range(1, len(pieces) - 1) if pieces[i - 1][2] is not None and pieces[i + 1][2] is not None)


def _can_passthrough(trk, segs, total, r, codec_cfg):
    """Bit-exact passthrough is safe when speed is within 0.3 %, the codec is cuttable, and either it can crossfade
    and bridge short holes losslessly (ac3/eac3) or there are no interior short holes that would become digital silence."""
    if abs(r - 1) > 3e-3 or trk['codec'] not in RAW or codec_cfg != 'copy':
        return False
    if trk['codec'] not in ('ac3', 'eac3') and _has_interior_short_hole(segs, total):
        return False
    return True


# ------------------------------------------------------------------ stage
def _per_track(v, n):
    """A per-track [audio] value: a list (one entry per kept track; "" = not set for that one) or one value for all."""
    if isinstance(v, list): v = v[n] if n < len(v) else ''
    return None if v is None or v == '' else v


def track_opts(acfg, n, trk, A):
    """(source track to decode, gain dB, peak limit dBFS or None) for output track n.
    [audio] track_source: audio-stream index (of the audio source) whose sound this track carries, encoded in this
    track's own codec/bitrate - Example: the DVD's AC3 was a quiet master 14 dB under the original, its DTS the same dub
    mixed louder, so the AC3 was made from the DTS. [audio] track_gain_db overrides gain_db per track; limit_db sets a
    peak ceiling (one value or per track)."""
    s = _per_track(acfg.get('track_source'), n); src = trk
    if s is not None:
        s = int(s)
        if s != trk['aindex']:
            src = next((t for t in A.get('audio') or [] if t.get('aindex') == s), None)
            if src is None:
                raise SystemExit(f'[audio] track_source: the audio source has no audio stream {s} (track {n})')
            if src.get('channels') != trk.get('channels'):
                raise SystemExit(f'[audio] track_source: stream {s} has {src.get("channels")} channels, track {n} '
                                 f'{trk.get("channels")} - the channel layout would be wrong')
    g = _per_track(acfg.get('track_gain_db'), n)
    gain_db = float(g) if g is not None else float(acfg.get('gain_db', 0.0) or 0.0)
    lim = _per_track(acfg.get('limit_db'), n)
    return src, gain_db, (float(lim) if lim is not None else None)


def make_tracks(prj, A, out, total, r, rb, pitch, Vf, gain, de, a0, measure=None):
    """Build every audio-source track on the output timeline `out` (list of (v0, v1, shift|None)) -> work/retime_<n>.*, audio.json"""
    tracks = []
    base = [(a, b, sh) for a, b, sh in out]
    matched_fill = prj.cfg['audio'].get('matched_fill', False)
    if matched_fill:
        from .synccheck import _mono, SOUND_SR
        best = pick_tracks(A, 'best')[0]
        if not use_video_fill(Vf, best, SR // 2, True):
            raise SystemExit('matched_fill requires enabled video fill and matching language tags')
        ref, lead = _mono(Vf['path'], 'a:0')
        offset = round(lead * SOUND_SR)
        ref = np.pad(ref, (offset, 0)) if offset > 0 else ref[-offset:]
        src_pcm, src_lead = _mono(A['path'], f'a:{best["aindex"]}')
        base = continuity.matched_fills(base, r, ref, src_pcm, SOUND_SR, src_lead)
        del ref, src_pcm
    plans = continuity.ramps(base, measure)
    from .util import speech_envelope
    for n, trk in enumerate(pick_tracks(A, prj.cfg['audio']['keep'])):
        flac = prj.cfg['audio']['codec'] == 'flac' or trk['codec'] == 'flac'
        if not flac and trk['codec'] not in ENC:      # used to log "skipping" and go on: an MP2 track vanished, final said PASS
            raise SystemExit(f'audio track {n} ({describe(trk)}): no encoder for {trk["codec"]} in this pipeline - '
                             f'the track would be left out. Add the codec to audio.ENC (and EXT) first.')
        ext = 'flac' if flac else EXT[trk['codec']]
        f = prj.w(f'retime_{n}.{ext}')
        src, gain_db, limit_db = track_opts(prj.cfg['audio'], n, trk, A)   # a gain/limit/other source needs a re-encode
        if matched_fill and not use_video_fill(Vf, src, SR // 2, True):
            raise SystemExit('matched_fill: each track must match the video audio language')
        track_gain = _per_track(prj.cfg['audio'].get('track_fill_gain_db'), n)
        fill_db = gain if track_gain is None else float(track_gain)
        pts0 = first_pts(A['path'], f'a:{src["aindex"]}')
        mute = parse_ranges(prj.cfg['audio'].get('mute', []))              # so does a muted range
        if src is not trk:
            how_src = f', decoded from audio track {src["aindex"]} ({describe(src)})'
            trk = {**trk, 'aindex': src['aindex'], 'own_aindex': trk['aindex']}   # codec/bitrate/channels stay its own
        else: how_src = ''
        if flac:
            trk = dict(trk, codec='flac', bitrate=None)
        segs, edits, env = base, [], None
        if next(continuity.boundaries(base), None) is not None or (abs(r - 1) > 1e-5 and abs(r - 1) <= 3e-3):
            env = speech_envelope(A['path'], src['aindex'], src['channels'], follow_pts=True)
            segs, edits = continuity.place_cuts(base, env, r, plans)
        segs = continuity.apply_ramps(segs, plans)
        tempos = {p['start']: p['tempo'] for p in plans}
        spans = [(r * (a + s), r * (a + s + (b - a) * tempos.get(a, 1.)), a)
                 for a, b, s in segs if s is not None]
        continuity.audit(spans)
        trk = dict(trk, ramps=plans, continuity=dict(source_spans=spans, ramps=plans, moved=edits))
        if not plans and not gain_db and not mute and limit_db is None and not how_src and \
                _can_passthrough(trk, segs, total, r, prj.cfg['audio']['codec']):
            levels, start = (env, 0.) if env is not None and len(env) else (de, a0)
            dur, br = passthrough_track(A, trk, segs, total, f, pts0, Vf, fill_db, r, levels, start)
            how = 'passthrough' + (f' (re-synced at quiet spots for the {abs(r - 1) * 100:.3f} % speed difference)' if abs(r - 1) > 1e-5 else '')
        else:
            why = ' (time-stretched)' if plans or abs(r - 1) > 3e-4 else ''
            dur, br = build_track(A, trk, segs, total, r, f, pts0, rb, pitch, Vf, fill_db, gain_db, mute, limit_db=limit_db)
            how = (('24-bit FLAC' if flac else f're-encoded {trk["codec"]} {br // 1000} kbps') + why + how_src
                   + (f', gain {gain_db:+.1f} dB' if gain_db else '')
                   + (f', peaks limited to {limit_db:.1f} dBFS' if limit_db is not None else '')
                   + (', muted ' + ', '.join(f'{hms(a)}-{hms(b)}' for a, b in mute) if mute else ''))
        log(f'track {n}: {describe(trk)} -> {how}, {dur:.2f} s, {len(plans)} local stretches, {len(edits)} edits moved to quiet spots')
        tracks.append({'file': f, 'title': describe(trk), 'channels': trk['channels'], 'requires_seams': True,
                       'language': prj.cfg['movie']['audio_language'] or trk['language'] or lang_from_name(A['path']) or 'und'})
    with open(prj.w('audio.json'), 'w', encoding='utf-8') as fp:
        json.dump({'tracks': tracks, 'requested_codec': prj.cfg['audio']['codec']}, fp, indent=1)
    return tracks


LANG_WORDS = {'tamil': 'tam', 'telugu': 'tel', 'hindi': 'hin', 'malayalam': 'mal', 'kannada': 'kan', 'english': 'eng',
              'bengali': 'ben', 'marathi': 'mar', 'punjabi': 'pan', 'gujarati': 'guj'}


def lang_from_name(path):
    """Untagged tracks (common in web releases): the one language named in the file or folder name, else ''."""
    found = {LANG_WORDS[w] for w in re.findall(r'[a-z]+', os.path.basename(path).lower()) if w in LANG_WORDS}
    return found.pop() if len(found) == 1 else ''


def reference_index(video, lang, overrides=()):
    """Use a matching programme stream when a multilingual target has one."""
    from .v2 import language
    want = language(lang)
    for i, trk in enumerate(video.get('audio', [])):
        tag = (overrides[i] if i < len(overrides) else '') or trk.get('language')
        if want and language(tag) == want and not re.search(
                r'commentary|audio description|visually impaired', trk.get('title') or '', re.I):
            return trk.get('aindex', i)
    return (video.get('audio') or [{}])[0].get('aindex', 0)


def run(prj):
    global INNER, FRONTS, MIN_PEAK
    prj.need('probe')
    MIN_PEAK = prj.cfg['audio'].get('picture_min_peak', 'auto')
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    cfg = prj.cfg
    FRONTS = cfg['audio'].get('envelope', 'mix') == 'fronts'
    offset = cfg['audio'].get('offset_ms', 0) / 1000.0
    align = cfg['audio'].get('align', 'auto')
    if A.get('kind') == 'audio_only' and align != 'sound':
        log(f'  the audio source has no picture: align "{align}" -> "sound" (synccheck then verifies by sound, same mix only)')
        align = 'sound'
    INNER = align == 'picture'
    if INNER: prefetch(V, A)
    if INNER or align == 'sound': r, c, n = 1.0, 0.0, 0   # sound mode tries every standard ratio itself
    else:
        log('picture fit (2 fps thumbnails of both files)...')
        r, c, n = picture_fit(V, A)
    log(f'  A_time = {r:.5f} * V_time + {c:.2f}  ({n} matches);  audio source must be time-stretched x{1 / r:.5f}' if abs(r - 1) > 3e-4
        else f'  same speed (ratio {r:.5f})')
    if abs(r - 1) > 3e-4 and abs(1 / r - 25 / 24) > 0.003 and abs(1 / r - 24 / 25) > 0.003 and abs(r * 1.001 - 1) > 3e-3:
        log(f'  note: ratio {1 / r:.4f} is not a plain 25<->24 conform; check the sources are the same film')
    mode = 'picture' if align == 'picture' else 'sound'; ds = None
    want_fill = cfg['audio'].get('fill_gaps', 'video' if mode == 'sound' else 'none') == 'video'
    we = wp = None
    a_lang = cfg['movie'].get('audio_language') or pick_tracks(A, 'best')[0].get('language')
    v_aindex = reference_index(V, a_lang, cfg['audio'].get('reference_languages', []))
    if mode != 'picture' or want_fill:
        log('sound: loudness envelopes...')
        if V.get('audio'):
            we, wp = _env(V['path'], v_aindex, 'v')
        elif mode == 'sound':
            mode = 'picture'; log('  video source has no audio track: aligning by picture')
        de, a0 = _env(A['path'], pick_tracks(A, 'best')[0]['aindex'], 'a')
    else:
        a0 = first_pts(A['path'], f'a:{pick_tracks(A, "best")[0]["aindex"]}')
        de = None
    if mode == 'sound':
        log('sound: offset every 2 s (coarse, then fine)...')
    if mode == 'sound':
        # the picture fit is biased by edits (or fails on a re-graded/upscaled copy): let the sound choose among the
        # usual conform ratios, then refine (global search, no prior)
        tot = float(V['duration']); best = (-1, r)
        for cand in [r, 1.0, 25 / 24, 24 / 25, 25 / 23.976, 23.976 / 25, 24 / 23.976, 23.976 / 24]:
            co, _ = shift_series(we, de, a0, cand, c, 20, 60, span=None)
            n = len(_plausible(co, tot)) if len(co) else 0
            log(f'  ratio {cand:.5f}: {n} confident windows')
            if n > best[0] + 2: best = (n, cand)
        if best[0] < 25 and align == 'auto':
            mode = 'picture'; log('  the soundtracks barely correlate (dubbed?): aligning by picture')
    if mode == 'sound':
        r = best[1]
        for it in range(4):
            coarse, _ = shift_series(we, de, a0, r, c, 20, 10, span=None)
            coarse = _plausible(coarse, float(V['duration']))
            if len(coarse) < 50: raise SystemExit('The two soundtracks do not correlate (different mixes/languages?).')
            # edits only add steps; the typical slope of the offset between nearby windows is the speed error
            # 5 min baseline: offsets are quantised to 10 ms, so over 30 s the median slope snaps to 3.3e-4 (0.96 -> 0.96032,
            # i.e. a false drift the segments then chased with dozens of tiny cuts)
            K = 30; dt = coarse[K:, 0] - coarse[:-K, 0]; ok = (dt > 270) & (dt < 330)
            if ok.sum() < 15: break
            slope = float(np.median((coarse[K:, 1] - coarse[:-K, 1])[ok] / dt[ok]))
            if abs(slope) < 5e-5: break
            r = r * (1 + slope); log(f'  speed ratio refined from the sound: {r:.6f}')
        for cand in (25 / 24, 25 / 23.976, 24 / 23.976, 24 / 25, 23.976 / 25, 23.976 / 24, 1.0):
            if abs(r / cand - 1) < 3e-5:
                if abs(r - cand) > 1e-6: log(f'  snapped to the standard conform {cand:.6f}')
                r = cand; break
        coarse, _ = shift_series(we, de, a0, r, c, 20, 10, span=None)
        coarse = _plausible(coarse, float(V['duration']))
        def prior(t): return float(coarse[np.argmin(abs(coarse[:, 0] - t)), 1])
        fine, ds = shift_series(we, de, a0, r, c, 8, 2, prior=prior, span=2.5, minstd=0.15)
        fine = fine[fine[:, 2] > 0.5]; t, s, cf = fine[:, 0], fine[:, 1], fine[:, 2]
        t, s, cf = picture_fallback(V, A, r, t, s, cf, float(V['duration']))
        np.save(prj.w('retime_fine.npy'), np.c_[t, s, cf])
    else:
        INNER = True
        r, t, s = picture_shifts(V, A, float(V['duration']))
    raw = drop_blips(t, s, segment(t, s, lam=0.6 if mode == 'sound' else 4.0), tol=0.5 if mode == 'sound' else 1.0)
    segs0 = merge_small(t, s, raw, 0.035 if mode == 'sound' else 0.2)
    if mode == 'sound':
        n0 = len(segs0); segs0 = refine_sound(t, s, cf, segs0)
        log(f'  sound segments: {n0} -> {len(segs0)} (short scenes at their own offset split out, weak-only false locks dropped)')
    med = [float(np.median(s[a:b])) for a, b in segs0]
    if mode == 'picture':
        log(f'refining {len(segs0)} plateaus frame-exactly (picture)...')
        np.save(prj.w('retime_coarse.npy'), np.c_[t, s])
        r, segs0, med = picture_plateaus(V, A, r, t, s, segs0)
    total = float(V['duration'])
    # cut positions
    cuts = picture_cuts(V, A, r, t, segs0, med, total) if mode == 'picture' else []
    for k in range(len(segs0) - 1 if mode == 'sound' else 0):
        a_end, b_start = segs0[k][1] - 1, segs0[k + 1][0]
        lo = max(0.0, t[a_end] - 4.0); hi = min(total, t[b_start] + 4.0)
        if segs0[k][1] < segs0[k + 1][0] or t[b_start] - t[a_end] > 12: lo, hi = t[a_end], t[b_start]   # window gap
        s1, s2 = med[k], med[k + 1]
        if (abs(s2 - s1) >= 0.5 or mode == 'picture') and hi - lo <= 150 and A.get('kind') != 'audio_only':
            try:
                p = _cut_by_picture(V, A, r, lo, hi, s1, s2, warn_only=(ds is None))
                how = 'picture cut'
            except AmbiguousCut:
                if ds is None:
                    raise
                p = _cut_by_sound(we, ds, 0, lo, hi, s1, s2, require_support=True)
                how = 'ambiguous picture, measured by sound'
        else:
            p = (lo + hi) / 2 if ds is None else _cut_by_sound(we, ds, 0, lo, hi, s1, s2); p = _quiet(we, p, lo, hi); how = 'quiet spot'
        cuts.append((p, s2 - s1, how))
    # segments on the video timeline: (v0, v1, shift) ; a negative step (video has extra footage) = silence
    out = []; v0 = 0.0; cur = med[0] - offset; eff = []; k = 0
    while k < len(cuts):
        p, d, how = cuts[k]; j = k
        # a silence running past the next cut: the plateau between is too short to hold its own offset (a held frame
        # matching both sides) - take both steps at the next cut, the silence ending there (segments must not overlap:
        # build_track writes them back to back, an overlap shifted everything after it)
        while d < 0 and j + 1 < len(cuts) and p - d > cuts[j + 1][0]:
            j += 1; d = med[j + 1] - med[k]
        if j > k:
            q, how = cuts[j][0], cuts[j][2]; e = max(p, q + d) if d < 0 else q
            out.append((v0, e, cur))
            if d < 0: out.append((e, q, None))
            v0 = q; eff.append((e, d, how))
        else:
            out.append((v0, p, cur))
            if d < 0:                                                     # video-only footage of |d| s: silence
                out.append((p, p + (-d), None)); v0 = p + (-d)
            else: v0 = p
            eff.append((p, d, how))
        cur = med[j + 1] - offset; k = j + 1
    out.append((v0, total, cur))
    out = [(a, min(b, total), s) for a, b, s in out]                       # a silence step near the end must not run past the video
    out = [x for x in out if x[1] > x[0]]
    holes = pts_holes(A['path'], pick_tracks(A, 'best')[0]['aindex'], MIN_FILL)
    for h0, h1 in holes:                                                   # packets the capture lost: no audio there, treat as a gap
        for k, (a, b, sft) in enumerate(out):
            if sft is None: continue
            va, vb = h0 / r - sft, h1 / r - sft
            if a < va and vb < b:
                out[k:k + 1] = [(a, va, sft), (va, vb, None), (vb, b, sft)]; break
    if holes: log(f'  {len(holes)} timestamp holes >= {MIN_FILL:.0f} s in the audio source (lost packets): treated as missing footage')
    if any(b[0] < a[1] - 1e-6 for a, b in zip(out, out[1:])):
        raise SystemExit('retime: audio segments overlap (cuts out of order) - report this')
    cuts = eff
    lines = [f'speed ratio audio/video = {r:.8f} (x{1 / r:.8f} stretch)' if r != 1 else 'no speed change',
             f'offset correction: {-offset * 1000:+.0f} ms', f'{len(out)} audio segments, {len(cuts)} cuts:']
    for p, d, how in cuts:
        lines.append(f'- {hms(p)}  audio {"skips" if d > 0 else "gains silence of"} {abs(d):.3f} s  ({how})')
    lines.append(f'first segment offset {out[0][2]:+.3f} s (audio-source audio is shifted by this much against the video)')
    json.dump({'ratio': r, 'segments': out, 'total': total, 'pts0': a0}, open(prj.w('retime.json'), 'w'), indent=1)
    write_report(prj.r('retime.md'), 'Audio retime', ['- ' + x if not x.startswith('-') else x for x in lines])
    log('\n'.join(lines))
    rb = 'transients=mixed:detector=compound:phase=laminar:window=standard:smoothing=off:channels=together'
    # sound mode fills by default; picture mode (dubs) only when fill_gaps = "video" (optionally from [audio] fill_source)
    fill_on = cfg['audio'].get('fill_gaps', 'video' if mode == 'sound' else 'none') == 'video'
    fill_src = cfg['audio'].get('fill_source') or ''
    if fill_on and fill_src and os.path.exists(fill_src):
        from .util import ffprobe
        st_f = [s for s in ffprobe(fill_src, '-show_streams', '-select_streams', 'a')['streams']]
        fch = int(st_f[0].get('channels', 2)) if st_f else 2
        _env(fill_src, 0, 'v')
        if 'a' not in _RAW:
            de, a0 = _env(A['path'], pick_tracks(A, 'best')[0]['aindex'], 'a')
        Vf = {'path': fill_src, 'audio': [{'aindex': 0, 'channels': fch}]}
    else:
        Vf = V if fill_on and V.get('audio') else None
    gain = fill_gain(cfg, out, r, a0) if Vf is not None else 0.0
    if Vf is not None: log(f'  filling footage the audio source lacks from {os.path.basename(Vf["path"])} ({gain:+.1f} dB to match levels)')
    else: log('  footage the audio source lacks stays silent (video soundtrack is a different language/mix)')
    pitch = 1.0
    if abs(r - 1) > 3e-4:
        if 'v' not in _RAW and V.get('audio'):
            _env(V['path'], v_aindex, 'v')
        if 'a' not in _RAW:
            de, a0 = _env(A['path'], pick_tracks(A, 'best')[0]['aindex'], 'a')
        if 'v' in _RAW and 'a' in _RAW:
            k = max(range(len(med)), key=lambda i: t[segs0[i][1] - 1] - t[segs0[i][0]]); a, b = segs0[k]
            mid = (t[a] + t[b - 1]) / 2; w0 = max(t[a], mid - 600); w1 = min(t[b - 1], mid + 600)
            f, cc = pitch_ratio(w0, w1, r * (w0 + med[k]) - a0, r * (w1 + med[k]) - a0)
        else:
            f, cc = 1.0, 0.0
        if cc < (0.9 if mode == 'sound' else 0.85):
            if A.get('kind') in ('pal', 'audio_only') and abs(r - 24 / 25) < 3e-3:        # 25 fps TV/streaming copy of a 24 fps film: plain speed-up, pitch raised
                pitch = r; log(f'  pitch check unsure (corr {cc:.2f}); the audio source is a 25 fps speed-up: lowering pitch with the speed (x{r:.4f})')
            else: log(f'  pitch check unsure (corr {cc:.2f}); assuming pitch kept')
        elif abs(f - r) < abs(f - 1) and abs(f - r) < 0.012:   # picture and sound both just sped up/slowed: pitch follows
            pitch = r
            log(f'  the video source plays its audio with the speed change (pitch x{r:.4f}): matching it')
        lines.append(f'pitch: video-source audio is {"sped up with the picture" if pitch != 1.0 else "pitch-corrected"} (freq ratio {f:.4f}, corr {cc:.2f})')
        write_report(prj.r('retime.md'), 'Audio retime', ['- ' + x if not x.startswith('-') else x for x in lines])
    built = mode != 'picture'                          # picture mode: synccheck builds the tracks ONCE on its final segments
    json.dump({**json.load(open(prj.w('retime.json'))), 'pitch': pitch, 'gain': gain, 'fill': Vf is not None, 'tracks_built': built},
              open(prj.w('retime.json'), 'w'), indent=1)
    from .report import gaps_html
    gaps_html(prj)                                     # reports/gaps.html: every fill / skipped stretch with contact sheets
    if built:
        def sound_measure(centre, guess):
            k = int(np.argmin(abs(t - centre)))
            if abs(t[k] - centre) <= 1.05 and cf[k] >= 0.8:
                return float(s[k] - offset)
        tracks = make_tracks(prj, A, out, total, r, rb, pitch, Vf, gain, de, a0, measure=sound_measure)
        prj.mark('retime', tracks=len(tracks), ratio=r)
    else:
        log('tracks are built after the sync check (synccheck), on the checked segments')
        prj.mark('retime', tracks=0, ratio=r)


def resplice(prj):
    """Union mode: re-add the audio source's scenes that the video source lacks (songs cut from a dub). The video source
    stays a stream copy except around the joins (splice.py); the audio tracks are rebuilt on the longer timeline;
    work/retime.json is rewritten with the union segments (the original is kept as retime_base.json)."""
    prj.need('retime')
    from . import splice
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    base = prj.w('retime_base.json')
    if os.path.exists(base): rt = json.load(open(base))
    else:
        rt = json.load(open(prj.w('retime.json'))); json.dump(rt, open(base, 'w'), indent=1)
    r, segs = rt['ratio'], rt['segments']; min_ins = float(prj.cfg['output'].get('min_insert', 30.0))
    out, ins, add = [], [], 0.0
    for k, (v0, v1, s) in enumerate(segs):
        out.append((v0 + add, v1 + add, None if s is None else s - add))
        if k + 1 < len(segs):
            s2 = segs[k + 1][2]
            if s is not None and s2 is not None and s2 - s >= min_ins:     # the audio source has d seconds here that the video lacks
                a0_, a1_ = r * (v1 + s), r * (v1 + s2)
                d = round((a1_ - a0_) * 25.0) / FPS_OUT                    # the inserted picture is a whole number of frames: use ITS length
                ins.append({'orig': v1, 'at': v1 + add, 'a0': a0_, 'a1': a1_, 'len': d})
                out.append((v1 + add, v1 + add + d, s - add)); add += d     # same audio continues through the insert
    if not ins:
        log('nothing to re-add'); prj.mark('resplice', video=None, inserts=0); return
    for i, x in enumerate(ins, 1):
        log(f'insert {i}: {hms(x["orig"])} of the video source <- {hms(x["a0"])}-{hms(x["a1"])} of the audio source ({x["len"]:.0f} s)')
    plateaus = [(a, b, sh) for a, b, sh in segs if sh is not None]
    video = splice.splice(prj, V, A, r, ins, plateaus)
    total = rt['total'] + add
    json.dump({**rt, 'segments': out, 'total': total, 'inserts': ins, 'union': True}, open(prj.w('retime.json'), 'w'), indent=1)
    best = pick_tracks(A, 'best')[0]
    de, a0 = _env(A['path'], best['aindex'], 'a')
    rb = 'transients=mixed:detector=compound:phase=laminar:window=standard:smoothing=off:channels=together'
    make_tracks(prj, A, out, total, r, rb, rt.get('pitch', 1.0), None, 0.0, de, a0)
    open(prj.r('resplice.md'), 'w', encoding='utf-8').write('# Re-added scenes\n\n' + '\n'.join(
        f'- {hms(x["at"])} (output time): {x["len"]:.0f} s from {hms(x["a0"])} of the audio source' for x in ins) + '\n')
    prj.mark('resplice', video=video, inserts=len(ins), added=add)


def resubs(prj):
    """Subtitles of the AUDIO source (e.g. the Telugu DVD) onto the video source's timeline: the video source's
    own subtitle track may belong to another version (dub) and read differently. DVD bitmap subs are OCR'd,
    cleaned, drift-corrected against the dialogue, then mapped through the same segments as the audio."""
    prj.need('retime')
    from . import subs as S
    if not prj.cfg['subtitles']['enabled']:                              # remux keeps the video source's own subtitles
        log('subtitles disabled ([subtitles] enabled = false)'); prj.mark('subs', cues=0); return
    pr = json.load(open(prj.w('probe.json'))); A = pr['audio']
    rt = json.load(open(prj.w('retime.json'))); r = rt['ratio']; segs = rt['segments']
    want = prj.cfg['movie']['subtitle_language']
    cand = [s for s in A['subs'] if s['codec'] in ('subrip', 'ass', 'ssa', 'webvtt', 'mov_text', 'dvd_subtitle')]
    ext = next((os.path.join(prj.root, f) for f in os.listdir(prj.root) if f.lower().endswith('.srt') and 'input' in f.lower()), None)
    if ext:
        kind = 'srt-file'; cues = S.read_srt(open(ext, encoding='utf-8-sig', errors='replace').read())
    elif cand:
        cand.sort(key=lambda s: (s['codec'] == 'dvd_subtitle', s['language'] not in (want, ''), s['codec'] != 'subrip')); s = cand[0]; kind = s['codec']   # text tracks beat OCR
        if kind == 'dvd_subtitle': cues = S.dvd_cues(prj, A, s['sindex'])
        else:
            x = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', A['path'], '-map', f'0:s:{s["sindex"]}', '-f', 'srt', '-'], capture_output=True)
            cues = S.read_srt(x.stdout.decode('utf-8', 'replace'))
            alt = [c for c in cand if c['codec'] == 'dvd_subtitle']
            if len(cues) < 20 and alt:                                      # a stub track (site ad): OCR the real bitmap subs
                log(f'text subtitle track has only {len(cues)} cues; using the DVD bitmap subtitles instead')
                kind = 'dvd_subtitle'; cues = S.dvd_cues(prj, A, alt[0]['sindex'])
    else:
        log('the audio source has no subtitle track; put an "*input*.srt" in the project folder to use one')
        prj.mark('subs', cues=0); return
    if kind == 'dvd_subtitle':
        for c in cues: c[2] = '\n'.join(x for x in (S.clean_line(l) for l in c[2].split('\n')) if x)
        cues = [c for c in cues if re.search(r'[A-Za-z0-9]', c[2])]
    trk = max(A['audio'], key=lambda a: (a['channels'], a['bitrate'] or 0))
    log('measuring subtitle drift against the dialogue...')
    co, nwin, sd = S.fit_drift(cues, S.speech_envelope(A['path'], trk['aindex'], trk['channels']))
    drift = None
    if co is not None:
        vals = [float(np.polyval(co, t)) for t in np.linspace(0, max(c[1] for c in cues), 50)]
        if max(abs(v) for v in vals) > 0.12 and sd < 0.3:
            for c in cues:
                L = float(np.polyval(co, c[0])); c[0] += L; c[1] += L
            drift = (min(vals), max(vals))
    off = prj.cfg['audio'].get('offset_ms', 0) / 1000.0
    out = []
    for a, b, text in cues:                                              # file time of the audio source -> video-source time
        ua, ub = a / r, b / r
        for v0, v1, sh in segs:
            if sh is None or not (v0 <= ua - sh < v1): continue
            s0 = ua - sh + off; s1 = min(ub - sh, v1) + off
            out.append([s0, max(s1, s0 + 0.3), text]); break
    out = S.tidy_cues(out)
    u1, o20 = S.reading_stats(out)
    S.write_srt(prj.w('subs_draft.srt'), out)
    pf = prj.cfg['subtitles']['proofread']
    rows = [(n, c) for n, c in enumerate(out, 1) if pf == 'all' or (pf == 'flagged' and kind == 'dvd_subtitle' and S.suspicious(c[2]))]
    with open(prj.r('subs_review.tsv'), 'w', encoding='utf-8') as f:
        f.write('# n<TAB>time<TAB>text (lines joined with " / "). Copy lines that need fixing into work/subs_fixes.tsv as n<TAB>corrected text.\n')
        for n, c in rows: f.write(f'{n}\t{hms(c[0])}\t{" / ".join(c[2].split(chr(10)))}\n')
    msg = (f'subtitle source: audio source {kind}; {len(out)} of {len(cues)} cues on the video timeline ({len(cues) - len(out)} fall in footage the '
           f'video source lacks); ' + (f'drift corrected {drift[0]:+.2f}..{drift[1]:+.2f} s; ' if drift else 'no drift correction; ')
           + f'reading speed: {u1} under 1 s, {o20} over 20 chars/s; {len(rows)} cues to review')
    with open(prj.r('subs.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Subtitles\n\n- ' + msg + '\n')
    prj.mark('subs', cues=len(out), review=len(rows), drift=drift, under_1s=u1, over_20cps=o20)
    log(msg)


def mux(prj):
    """Video and every other stream copied from the video source; retimed tracks go first."""
    prj.need('retime')
    from .mux import LANG, res_label, safe
    from .report import gaps_html
    gaps_html(prj)                                     # refresh with the final (sync-checked) segments
    pr = json.load(open(prj.w('probe.json'))); V = pr['video']
    au = json.load(open(prj.w('audio.json')))['tracks']
    from . import naming
    mv = prj.cfg['movie']; name = f'{mv["title"]} ({mv["year"]})' if mv['year'] else (mv['title'] or 'movie')
    st = prj.state()
    srt = prj.w('subs_final.srt') if 'subs_apply' in st else (prj.w('subs_draft.srt') if st.get('subs', {}).get('cues') else None)
    vid = (st.get('resplice') or {}).get('video')                        # union mode: spliced picture replaces the source's
    vaud = [] if vid else V.get('audio', [])
    named = [(t['language'], t['title']) for t in au] + [(a.get('language') or 'und', describe(a)) for a in vaud]
    groups = []
    for lang, title in named:
        lname = LANG.get(lang, lang); short = ' '.join(title.split(' ')[:2])
        if groups and groups[-1][0] == lname: groups[-1][1].append(short)
        else: groups.append((lname, [short]))
    label = ' + '.join(f'{n} ' + ' + '.join(s) for n, s in groups)
    tag = naming.source_tag(V['path'], prj.cfg['output'].get('source_tag', ''))
    folder = prj.cfg['output']['folder'] or os.path.dirname(os.path.abspath(V['path']))
    has_sub = bool(srt) or bool(V.get('subs'))
    out = os.path.join(folder, naming.final_name(mv['title'], mv['year'], res_label(V['width'], V['height']), tag, label, esub=has_sub) + '.mkv')
    cov = naming.cover_for(prj.root, prj.cfg['cover']['file'], V['path'], prj.work, keep_source=True)   # None = keep the source's own
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-i', V['path']]
    for t in au: cmd += ['-i', t['file']]
    if srt: cmd += ['-sub_charenc', 'UTF-8', '-i', srt]
    if vid: cmd += ['-i', vid]
    cmd += ['-map', f'{len(au) + (2 if srt else 1)}:v:0' if vid else '0:v:0']
    for i in range(len(au)): cmd += ['-map', f'{i + 1}:a:0']
    # -max_interleave_delta 0: without it ffmpeg writes the raw audio files after the whole video (an 11 GB seek
    # between picture and sound), which hangs PotPlayer / MPC
    if not vid: cmd += ['-map', '0:a?']                                 # the video source's own audio no longer fits the longer picture
    if srt: cmd += ['-map', f'{len(au) + 1}:0']                         # subtitles of the audio source replace the video source's
    else: cmd += ['-map', '0:s?']
    if not cov: cmd += ['-map', '0:t?']                                 # no project cover: keep the video source's own artwork
    cmd += ['-c', 'copy', '-max_interleave_delta', '0', '-map_chapters', '-1' if vid else '0',
            '-map_metadata', '-1', '-metadata', f'title={name}'] + naming.attach_args(cov)   # no uploader tags, same as make/full
    if srt:
        sl = prj.cfg['movie']['subtitle_language'] or 'eng'
        cmd += ['-c:s', 'srt', '-metadata:s:s:0', f'language={sl}', '-metadata:s:s:0', f'title={LANG.get(sl, sl)}', '-disposition:s:0', 'default']
    for i, t in enumerate(au):
        cmd += [f'-metadata:s:a:{i}', f'title={LANG.get(t["language"], t["language"])} {t["title"]} [synced]'.strip(),
                f'-metadata:s:a:{i}', f'language={t["language"]}', f'-disposition:a:{i}', 'default' if i == 0 else '0']
    for j, a in enumerate(vaud):
        lang = (a.get('language') or 'und').lower()
        cmd += [f'-metadata:s:a:{len(au) + j}', f'title={LANG.get(lang, lang)} {describe(a)}'.strip(),
                f'-metadata:s:a:{len(au) + j}', f'language={lang}', f'-disposition:a:{len(au) + j}', '0']
    cmd += [out]
    sh(cmd)
    prj.mark('remux', file=out)
    log(f'final file: {out}')


def verify(prj):
    """Envelope check of the finished file's first new track against the video source's own audio."""
    global FRONTS
    FRONTS = prj.cfg['audio'].get('envelope', 'mix') == 'fronts'
    st = prj.state(); out = st['remux']['file']; V = json.load(open(prj.w('probe.json')))['video']
    ins = json.load(open(prj.w('retime.json'))).get('inserts', [])
    if not V.get('audio'):
        lines = ['skipped sound cross-check: video source has no audio track']
        with open(prj.r('retime_check.md'), 'w', encoding='utf-8') as fh:
            fh.write('# Retime check\n\n' + '\n'.join('- ' + x for x in lines) + '\n')
        prj.mark('recheck', windows=0); log('\n'.join(lines)); return
    v_aindex = 0
    if len(V.get('audio', [])) > 1:
        a_lang = (json.load(open(prj.w('audio.json')))['tracks'][0].get('language') or '').lower()
        for trk in V['audio']:
            if (trk.get('language') or '').lower() == a_lang:
                v_aindex = trk.get('aindex', 0)
                break
    we, _ = _env(V['path'], v_aindex, 'v'); de, d0 = _env(out, 0, 'o')
    lags = []
    L = 20 * ER; S = 2 * ER
    for t0 in range(0, int(len(we) / ER) - 20, 30):
        a = we[t0 * ER:t0 * ER + L]
        if a.std() < 0.15: continue
        if any(t0 - 2 < x['orig'] < t0 + 22 for x in ins): continue         # window straddles a re-added scene
        add = sum(x['len'] for x in ins if x['orig'] <= t0)                 # video-source time -> output time
        a = (a - a.mean()) / a.std(); s0 = int(round((t0 + add) * ER)) - S
        if s0 < 0 or s0 + L + 2 * S > len(de): continue
        nc = _xcorr(a, de[s0:s0 + L + 2 * S], L); i = int(nc.argmax())
        if nc[i] > 0.5: lags.append((i - S) / ER)
    lags = np.array(lags)
    if not len(lags):
        lines = ['checked 0 correlating windows of 20 s (expected for dubbed / different-language video sources; see synccheck.md)']
        med_ms = worst_ms = None
    else:
        med = float(np.median(lags)); med_ms = round(med * 1000)
        p90 = float(np.percentile(np.abs(lags - med), 90)) * 1000
        worst_ms = round(float(np.abs(lags - med).max()) * 1000)
        lines = [f'checked {len(lags)} windows of 20 s',
                 f'median offset {med * 1000:+.0f} ms, 90% within +-{p90:.0f} ms, worst {worst_ms:.0f} ms']
    with open(prj.r('retime_check.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Retime check\n\n' + '\n'.join('- ' + x for x in lines) + '\n')
    prj.mark('recheck', windows=int(len(lags)), median_ms=med_ms, worst_ms=worst_ms)
    log('\n'.join(lines))

