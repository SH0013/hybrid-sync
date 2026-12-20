"""Audio-only mode: independent check of work/retime.json against the PICTURE, with automatic repair.

The retime stage can misplace a cut or lock a plateau onto a static shot; its own checks then pass while a stretch of the
film plays 0.2-1.5 s out of lip-sync (seen in practice: six such spots over two dubbed DVDs of one film). This stage looks
again, independently: a whole-window diagonal match (retime.diag_offset) around every cut and every 2 minutes. Each
stretch off by more than ~2.5 frames is re-measured densely (4 s windows every 2 s), the offsets there are re-fitted
(plateaus of agreeing windows; cuts found frame by frame; footage only the video source has becomes silence placed where
the fewest frames lose their match), the tracks are rebuilt, and the run stops while any confident window is still off
by more than 3 frames.

work/retime.json is rewritten (the retime stage's own result is kept as work/retime_tool.json); reports/synccheck.md
"""
import json, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import retime as RT
from .util import log, write_report, hms

WIN, EVERY = 6.0, 6.0              # check windows: length, spacing (back to back: the picture cache makes this cheap;
                                   # once a minute let a 10-min stretch 0.4 s off through when its samples hit slow shots)
FLAG, GATE = 0.1, 0.125            # re-measure when off by more than this (s); refuse to continue above GATE
MARGIN, PEAK = 0.03, 0.6           # a check window counts alone when its best offset is unambiguous ...
WEAK, NEAR, AGREE = 0.005, 90.0, 0.06   # ... or, on slow/static shots (broad match curve, margin 0.005-0.03), when
                                   # another window within NEAR s measures the same error (within AGREE s)
DWIN, DSTEP, DREACH = 4.0, 2.0, 2.0
SPAN, LONG_GAP, ROUNDS = 45.0, 5.0, 3
DETOUR_AGREE, DETOUR_JUMP, DETOUR_MAX = 1.0, 1.5, 600.0        # neighbours agree / the stretch jumps away / at most 10 min
RB = 'transients=mixed:detector=compound:phase=laminar:window=standard:smoothing=off:channels=together'


def seg_index(segs, v):
    for k, (a, b, s) in enumerate(segs):
        if a <= v < b: return k
    return None


def shift_at(segs, v):
    k = seg_index(segs, v)
    return None if k is None else segs[k][2]


def check_points(segs, total, lo=0.0, hi=None):
    """Window starts: every EVERY s plus four around each segment edge, each inside ONE matched segment."""
    hi = total if hi is None else hi
    pts = set(np.round(np.arange(30.0, total - 30.0, EVERY), 1))
    for a, b, s in segs[1:]:
        for d in (-14.0, -8.0, 2.0, 8.0): pts.add(round(a + d, 1))
    out = []
    for p in sorted(pts):
        if not (lo <= p < hi and 0 < p < total - WIN): continue
        k = seg_index(segs, p)
        if k is not None and segs[k][2] is not None and k == seg_index(segs, p + WIN): out.append(p)
    return out


def measure(V, A, r, segs, pts, win=WIN, reach=1.5, wide=12.0, guesses=(), workers=4):
    """[(v, applied shift, measured shift, peak, margin)]; measured None where the window has too little picture.
    A window that is ambiguous near the applied shift is searched +-wide (a plateau locked seconds away); `guesses` are
    further shifts to try (the best unambiguous one wins)."""
    def one(v):
        s = shift_at(segs, v)
        if s is None:
            near = [x[2] for x in sorted(segs, key=lambda x: min(abs(x[0] - v), abs(x[1] - v))) if x[2] is not None]
            s = near[0] if near else 0.0
        best = None
        for g, rch in [(s, reach)] + [(g, reach) for g in guesses if abs(g - s) > reach]:
            x = RT.diag_offset(V, A, r, v, win, g, rch)
            if x is not None and (best is None or (x[2] > 0.02, x[1]) > (best[2] > 0.02, best[1])): best = x
        if wide and (best is None or best[2] < MARGIN or best[1] < PEAK):
            x = RT.diag_offset(V, A, r, v, win, s, wide)
            if x is not None and x[2] >= MARGIN and x[1] >= PEAK: best = x
        return (v, s, None, 0.0, 0.0) if best is None else (v, s, best[0], best[1], best[2])
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, pts))


def confident(x):
    return x[2] is not None and x[4] >= MARGIN and x[3] >= PEAK


def weak(x):
    return x[2] is not None and x[4] >= WEAK and x[3] >= PEAK


def trusted(res):
    """Windows whose measurement counts: unambiguous ones, plus weak ones another nearby window agrees with. The other
    window must not overlap (overlapping windows see the same frames and always agree)."""
    w = sorted(v for v, x in res.items() if weak(x)); out = set(v for v in w if confident(res[v]))
    for i, v in enumerate(w):
        e = res[v][2] - res[v][1]
        for u in w[max(0, i - 12):i + 13]:
            if WIN <= abs(u - v) <= NEAR and abs((res[u][2] - res[u][1]) - e) < AGREE: out.add(v); break
    return out


def off(res, v, tr):
    return v in tr and abs(res[v][2] - res[v][1]) > FLAG


def regions(flags, segs, total):
    """+-SPAN s around each flagged window, never across footage one release lacks (silence > LONG_GAP s), merged."""
    gaps = [(a, b) for a, b, s in segs if s is None and b - a > LONG_GAP]
    out = []
    for v in flags:
        lo, hi = max(0.0, v - SPAN), min(total, v + WIN + SPAN)
        for a, b in gaps:
            if b <= v: lo = max(lo, b)
            elif a >= v + WIN: hi = min(hi, a)
        out.append([lo, hi])
    out.sort(); merged = []
    for lo, hi in out:
        if merged and lo <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], hi)
        else: merged.append([lo, hi])
    return merged


def plateaus(d):
    """Dense windows [(centre, shift, margin)] -> [(first centre, last centre, median)]: runs of windows agreeing within
    50 ms; lone windows (static shots slide, false locks jump) are dropped, neighbours that then agree are joined."""
    groups = []
    for c, o, mg in d:
        if groups and abs(o - np.median([x[1] for x in groups[-1]])) < 0.05: groups[-1].append((c, o, mg))
        else: groups.append([(c, o, mg)])
    out = []
    for g in groups:                                             # 2 windows if one is unambiguous, else 3 (slow shots)
        if len(g) < (2 if max(x[2] for x in g) > 0.02 else 3): continue
        m = float(np.median([x[1] for x in g]))
        if out and abs(out[-1][2] - m) < 0.035:
            n0 = out[-1][3]; out[-1] = (out[-1][0], g[-1][0], (out[-1][2] * n0 + m * len(g)) / (n0 + len(g)), n0 + len(g))
        else: out.append((g[0][0], g[-1][0], m, len(g)))
    return [(a, b, m) for a, b, m, _ in out]


def _cut_with_gap(V, A, r, lo, hi, s1, s2):
    """The video source has s1 - s2 s of footage the audio source lacks between two offsets: start of the silence that
    keeps the most frames matched (frames before it follow s1, frames after it and the silence follow s2)."""
    g = s1 - s2; lo = max(0.0, lo); dur = hi - lo
    tv, _ = RT._thumbs(V, lo, dur, 24)
    a_lo = max(0.0, r * (lo + s2) - 1.0); ta, _ = RT._thumbs(A, a_lo, r * dur + g * r + 3.0, 24)
    c = []
    for s in (s1, s2):
        idx = np.round((r * (lo + np.arange(len(tv)) / 24.0 + s) - a_lo) * 24).astype(int); ok = (idx >= 0) & (idx < len(ta))
        v = np.full(len(tv), -1.0); v[ok] = (tv[ok] * ta[idx[ok]]).sum(1); c.append(v)
    try:
        return RT.picture_boundary(*c, lo, s2 - s1, int(round(g * 24)))
    except RT.AmbiguousCut as e:
        if e.best is not None:
            log(f'  warning: {e} (using best cut for synccheck)')
            return e.best
        raise


def refit(V, A, r, segs, lo, hi, total, guesses=()):
    """Re-measure [lo, hi] densely and return (new segments for it, plateaus) or None when nothing confident was found.
    `guesses`: shifts the flagged windows measured (a stretch locked seconds away is searched there too)."""
    pts = list(np.arange(lo, max(lo, hi - DWIN) + 1e-6, DSTEP))
    res = measure(V, A, r, segs, pts, DWIN, DREACH, wide=0, guesses=guesses)
    d = [(v + DWIN / 2, o, m) for v, s, o, p, m in res if o is not None and m > WEAK and p > PEAK]
    pl = plateaus(d)
    if not pl: return None
    s_lo = shift_at(segs, lo - 1e-6) if lo > 0 else None; s_hi = shift_at(segs, hi) if hi < total else None
    chain = list(pl)
    if s_lo is not None:                                         # the stretch before the region continues into it
        if abs(chain[0][2] - s_lo) < 0.05: chain[0] = (chain[0][0], chain[0][1], s_lo)
        else: chain.insert(0, (lo, lo, s_lo))
    if s_hi is not None:
        if abs(chain[-1][2] - s_hi) < 0.05: chain[-1] = (chain[-1][0], chain[-1][1], s_hi)
        else: chain.append((hi, hi, s_hi))
    new, start = [], lo
    for P, Q in zip(chain, chain[1:]):
        glo = max(start, P[1] - DWIN / 2) if P[1] > lo else lo
        ghi = min(hi, Q[0] + DWIN / 2) if Q[0] < hi else hi
        d_ = Q[2] - P[2]
        # a backward step too big to fit as silence between the two matched stretches is a jump back in the audio
        # source (its edit moved a block of scenes), not missing footage: YouTube dub vs WEB-DL, a 7.7 min block
        # 7 min earlier went silent ("gap" of 723 s inside a 538 s region). Only when the two matched stretches TOUCH:
        # with a long unmatched stretch between them (a shortened song) the footage is missing, and a cut there made the
        # unmatched frames play audio from minutes earlier (Example 0:13:09-0:14:57, 1:13:33-1:15:47).
        room = max(0.0, Q[0] - P[1])
        moved = d_ < 0 and room <= 3 * DWIN and -d_ > room + 2 * DWIN
        if d_ > 0 or moved:
            p = RT._cut_by_picture(V, A, r, glo, ghi, P[2], Q[2]) if ghi > glo else glo
            p = max(start, min(p, hi))                           # the cut snaps to a frame: never past the region
            new.append((start, p, P[2])); start = p
        else:
            g = -d_; ghi = max(ghi, glo + g + 1.0)
            k1 = _cut_with_gap(V, A, r, glo, min(hi, ghi), P[2], Q[2]) if min(hi, ghi) - glo > g else glo
            k1 = max(start, min(k1, hi - g))
            # start may already be past hi - g (a short region after an earlier cut): the silence then ends at hi, not
            # beyond it - past hi it overlapped the next segment ("segments overlap", Eeram DVD -> Vaishali BD)
            e1 = min(k1 + g, hi)
            new.append((start, k1, P[2])); new.append((k1, e1, None)); start = e1
    new.append((start, hi, chain[-1][2]))
    return [x for x in new if x[1] > x[0] + 1e-6], pl


def splice(segs, lo, hi, new):
    out = []
    for a, b, s in segs:
        if b <= lo or a >= hi: out.append((a, b, s)); continue
        if a < lo: out.append((a, lo, s))
        if b > hi: out.append((hi, b, s))
    out = sorted(out + list(new))
    for x, y in zip(out, out[1:]):
        if y[0] < x[1] - 1e-6: raise SystemExit(f'synccheck: segments overlap at {hms(y[0])} - report this')
    return out


def track_seconds(path):
    """Length of an audio file read from its last frame: format=duration of a raw .dts/.ac3 is estimated from the header
    bitrate (a 754.5 kbps DVD DTS tagged 768k read 194 s short)."""
    x = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'packet=pts_time,duration_time',
                        '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.split()
    p = [v.split(',') for v in x if ',' in v]
    return float(p[-1][0]) + float(p[-1][1]) if p else 0.0


def track_durations(prj):
    return [(os.path.basename(t['file']), track_seconds(t['file'])) for t in json.load(open(prj.w('audio.json')))['tracks']]


SOUND_SR, SOUND_REACH, SOUND_PEAK, SOUND_MIN_SHARE = 4000, 1.5, 0.5, 0.3   # picture-less audio source: check by sound


def sound_lags(track, ref, sr, points, win=WIN, reach=SOUND_REACH):
    """Seek-free waveform check. `track` and `ref` are mono sample arrays on the same clock (sample i = time i / sr).
    For each window start v (s): (lag s, peak corr) where + = the track plays LATER than the reference there; None
    where the reference is silent or the window runs off either array."""
    L, M = int(win * sr), int(reach * sr); out = {}
    for v in points:
        s = int(round(v * sr))
        if s - M < 0 or s + L + M > len(track) or s + L > len(ref): out[v] = None; continue
        a = ref[s:s + L].astype(np.float64)
        if a.std() < 1e-3: out[v] = None; continue
        c = RT._xcorr((a - a.mean()) / a.std(), track[s - M:s + L + M].astype(np.float64), L)
        k = int(np.argmax(c)); out[v] = ((k - M) / sr, float(c[k]))
    return out


def band_features(x, sr):
    """Log spectral energy in six bands every 10 ms. Keep time modulation, discard carrier phase."""
    hop = sr // 100
    n = hop * 4
    if len(x) < n: return np.empty((0, 6))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    win = np.hanning(n)
    out = np.empty((len(frames), 6), np.float32)
    for i in range(0, len(frames), 4096):
        power = abs(np.fft.rfft(frames[i:i+4096] * win, axis=1)) ** 2
        # 25 Hz bins, 75 Hz .. 1925 Hz. Skip rumble and the Nyquist rolloff.
        bands = np.add.reduceat(power, [3, 8, 14, 23, 36, 53, 77], axis=1)[:, :6]
        out[i:i+len(bands)] = np.log1p(bands)
    return out


def spectral_lags(track, ref, points, win=WIN, reach=SOUND_REACH):
    """Require a unique lag in each half-window and agreement within 40 ms."""
    m, n = round(reach * 100), round(win * 50)
    def peak(a, b):
        scores = []
        for u, x in zip(a.T, b.T):
            if u.std() < .35 or x.std() < .35:
                continue
            scores.append(RT._xcorr((u-u.mean()) / u.std(), x, n))
        if len(scores) < 4:
            return None
        score = np.mean(scores, axis=0)
        k = int(score.argmax())
        if score[k] < .60 or score[k] - np.max(score[abs(np.arange(len(score)) - k) > 8], initial=-1.) < .10:
            return None
        return k - m, float(score[k])
    out = {}
    for v in points:
        i = round(v * 100)
        if i < m or i+2*n+m > len(track) or i+2*n > len(ref):
            continue
        a = ref[i:i+2*n].astype(float)
        b = track[i-m:i+2*n+m].astype(float)
        l = peak(a[:n], b[:n+2*m])
        r = peak(a[n:], b[n:])
        if l and r and abs(l[0]-r[0]) <= 4:
            out[v] = ((l[0]+r[0])/200, min(l[1],r[1]))
    return out


def _mono(path, sel, sr=SOUND_SR):
    """Whole-track mono decode from the start (never -ss), timestamp holes filled; returns (samples, first pts)."""
    from .util import first_pts
    x = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', f'0:{sel}', '-af', RT.ASYNC, '-ac', '1',
                        '-ar', str(sr), '-f', 's16le', '-'], capture_output=True).stdout
    return np.frombuffer(x, np.int16).astype(np.float32), first_pts(path, sel)


def sound_check(prj, V, total):
    """The audio source has no picture (a bare .mka/.dts), so there is nothing to match by picture: check the BUILT
    track against the video source's own audio by waveform, every EVERY s over the whole film. Only valid for a
    same-language, same-mix pair; refuses when too few windows correlate (another language, another mix).
    Returns (lines, bad windows {v: lag})."""
    if not V.get('audio'): raise SystemExit('synccheck: the audio source has no picture and the video source has no audio '
                                            '- nothing to check the sync against; report this')
    with open(prj.w('audio.json'), encoding='utf-8') as f:
        tracks = json.load(f)['tracks']
    with open(prj.w('retime.json'), encoding='utf-8') as f:
        stretched = abs(json.load(f)['ratio'] - 1) > .003
    want = prj.cfg['audio'].get('offset_ms', 0) / 1000.0
    pts = list(np.arange(SOUND_REACH, total - WIN - SOUND_REACH, EVERY))
    if not pts or not tracks:
        raise SystemExit('synccheck: no audio or no checkable windows. DO NOT DELIVER.')
    lines, bad, errs = [], {}, []
    current = None
    for track in tracks:
        index = RT.reference_index(V, track.get('language'), prj.cfg['audio'].get('reference_languages', []))
        if index != current:
            ref, p_ref = _mono(V['path'], f'a:{index}')
            lead = round(p_ref*SOUND_SR)
            ref = np.pad(ref, (lead, 0)) if lead > 0 else ref[-lead:]
            features = band_features(ref, SOUND_SR) if stretched else None
            current = index
        name = os.path.basename(track['file'])
        log(f'sound check: {name} vs the video source audio (whole-track decode, no seeks)...')
        trk, _ = _mono(track['file'], 'a:0')
        report, failures, errors = check_rendered_sound(trk, ref, pts, want, features)
        lines.extend([name] + report)
        errs.extend(errors)
        for v, error in failures.items():
            if abs(error) > abs(bad.get(v, 0)): bad[v] = error
    return lines, bad, sorted(errs)


def resolve_periodic_peak(trk, ref, track_bands, ref_bands, v, lag, band_lag):
    """A repeated bass note can produce a comb of nearly equal waveform peaks.
    Only resolve it if an independent longer waveform AND both spectral
    half-pairs agree on the alternative. No target offset enters this test."""
    if abs(lag - band_lag) < .08 or v < SOUND_REACH + 2:
        return False
    i, n, m = round(v * SOUND_SR), round(WIN * SOUND_SR), round(SOUND_REACH * SOUND_SR)
    a = ref[i:i+n].astype(float)
    b = trk[i-m:i+n+m].astype(float)
    if len(a) != n or len(b) != n+2*m or a.std() < 1e-3:
        return False
    c = RT._xcorr((a-a.mean()) / a.std(), b, n)
    best = int(c.argmax())
    away = np.abs(np.arange(len(c)) - best) / SOUND_SR
    if c[best] - c[away > .03].max() > .015 or c[best] - c[away > .10].max() > .06:
        return False
    start = v - 2.
    wave = sound_lags(trk, ref, SOUND_SR, [start], win=WIN+4)[start]
    long = spectral_lags(track_bands, ref_bands, [start], win=WIN+4).get(start)
    return bool(wave and long and wave[1] >= .45 and abs(wave[0] - band_lag) <= .02
                and abs(long[0] - band_lag) <= .02)


def check_rendered_sound(trk, ref, pts, want, features=None):
    res = sound_lags(trk, ref, SOUND_SR, pts)
    ok = {v: x for v, x in res.items() if x and x[1] >= SOUND_PEAK}
    lines = [f'picture-less audio source: checked by SOUND against the video source\'s own audio '
             f'({len(pts)} windows of {WIN:.0f} s every {EVERY:.0f} s, search +-{SOUND_REACH} s, trusted at corr >= {SOUND_PEAK})']
    if features is not None:
        # Pitch-preserving tempo correction can decorrelate carrier phase.
        # Keep every trusted waveform result, including failures. Count a
        # window once and retain the larger error when the two tests disagree.
        track_bands = band_features(trk, SOUND_SR)
        bands = spectral_lags(track_bands, features, pts)
        lines.append(f'{len(ok)} waveform matches, {len(bands)} unique spectral matches '
                     '(six bands, both halves >= 0.60, margin >= 0.10, lags agree within 40 ms)')
        for v, x in bands.items():
            if v in ok and resolve_periodic_peak(trk, ref, track_bands, features, v, ok[v][0], x[0]):
                lines.append(f'{hms(v)} ambiguous periodic waveform peak {ok[v][0]*1000:+.1f} ms, '
                             f'longer waveform and both spectral windows agree at {x[0]*1000:+.1f} ms')
                ok[v] = x
            elif v not in ok or abs(x[0] - want) > abs(ok[v][0] - want):
                ok[v] = x
        if len(ok) < len(pts) * .70 and sum(bool(x and x[1] >= SOUND_PEAK) for x in res.values()) < SOUND_MIN_SHARE * len(pts):
            raise SystemExit(f'synccheck: only {len(ok)}/{len(pts)} combined matches, need 70% when waveform '
                             'coverage is insufficient. DO NOT DELIVER.')
    if len(ok) < SOUND_MIN_SHARE * len(pts):
        raise SystemExit(f'synccheck: only {len(ok)} of {len(pts)} windows correlate with the video source\'s own audio - '
                         'the audio source has no picture, so a sound check is the only check, and it needs the same mix. '
                         'Report this; do not deliver.')
    bad = {v: x[0] - want for v, x in ok.items() if abs(x[0] - want) > GATE}
    errs = sorted(abs(x[0] - want) for x in ok.values())
    lags = np.array([x[0] for x in ok.values()])
    lines.append(f'measured lag (track vs video audio): median {np.median(lags) * 1000:+.1f} ms, '
                 f'5-95 % {np.percentile(lags, 5) * 1000:+.1f} .. {np.percentile(lags, 95) * 1000:+.1f} ms (target {want * 1000:+.0f} ms)')
    lines += [f'off at {hms(v)}: {e * 1000:+.0f} ms' for v, e in sorted(bad.items())[:50]]
    return lines, bad, errs


def run(prj, force=False):
    prj.need('retime')
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    if A.get('kind') == 'audio_only': return run_sound(prj, V, force)
    rt = json.load(open(prj.w('retime.json')))
    if rt.get('repaired'): rt = json.load(open(prj.w('retime_tool.json')))      # re-run: start from retime's own result
    else: shutil.copy(prj.w('retime.json'), prj.w('retime_tool.json'))
    r, total = rt['ratio'], rt['total']; segs = [tuple(x) for x in rt['segments']]
    RT.INNER = True; RT.prefetch(V, A)
    repair = prj.cfg['audio'].get('align', 'auto') == 'picture' and prj.cfg['audio'].get('sync_repair', True)
    segs, res, lines, changed = check_and_repair(V, A, r, segs, total, repair)
    fill_on = prj.cfg['audio'].get('fill_gaps', 'none') == 'video'
    if changed:
        json.dump({**rt, 'segments': segs, 'repaired': True, 'fill': fill_on, 'tracks_built': False}, open(prj.w('retime.json'), 'w'), indent=1)
    if force or changed or not rt.get('tracks_built', True) or not os.path.exists(prj.w('audio.json')):
        if not changed:
            json.dump({**rt, 'fill': fill_on, 'tracks_built': False}, open(prj.w('retime.json'), 'w'), indent=1)
        log('building the tracks on the ' + ('repaired' if changed else 'checked') + ' segments...')
        best = RT.pick_tracks(A, 'best')[0]
        de, a0 = RT._env(A['path'], best['aindex'], 'a')
        if abs(r - 1) > 3e-3: de = None
        Vf, gain = None, 0.0
        fill_src = prj.cfg['audio'].get('fill_source') or ''
        if fill_on and (fill_src or V.get('audio')):              # fill missing stretches from fill_source or video's own audio
            if fill_src and os.path.exists(fill_src):
                from .util import ffprobe
                st_f = [s for s in ffprobe(fill_src, '-show_streams', '-select_streams', 'a')['streams']]
                fch = int(st_f[0].get('channels', 2)) if st_f else 2
                RT._env(fill_src, 0, 'v')
                Vf = {'path': fill_src, 'audio': [{'aindex': 0, 'channels': fch}]}
                gain = RT.fill_gain(prj.cfg, segs, r, a0)
                log(f'  filling footage the audio source lacks from {os.path.basename(fill_src)} ({gain:+.1f} dB to match levels)')
            elif V.get('audio'):
                RT._env(V['path'], (V.get('audio') or [{}])[0].get('aindex', 0), 'v')
                Vf, gain = V, RT.fill_gain(prj.cfg, segs, r, a0)
                log(f'  filling footage the audio source lacks with the video source\'s own audio ({gain:+.1f} dB to match levels)')
        offset = prj.cfg['audio'].get('offset_ms', 0) / 1000.
        def picture_measure(centre, guess):
            x = RT.diag_offset(V, A, r, centre - 1, 2., guess + offset, 0.5)
            if x and x[1] >= 0.8 and x[2] >= MARGIN:
                return x[0] - offset
        RT.make_tracks(prj, A, segs, total, r, RB, rt.get('pitch', 1.0), Vf, gain, de, a0, measure=picture_measure)
        built = json.load(open(prj.w('retime.json')))                 # record what the tracks HAVE (make's final.md reads it)
        json.dump({**built, 'fill': Vf is not None, 'tracks_built': True}, open(prj.w('retime.json'), 'w'), indent=1)
    from .report import gaps_html
    if changed or force or not os.path.exists(prj.r('gaps.html')):
        gaps_html(prj)
    durs = track_durations(prj)
    tr = trusted(res)
    bad = [v for v in tr if abs(res[v][2] - res[v][1]) > GATE]
    errs = sorted(abs(res[v][2] - res[v][1]) for v in tr)
    lines.append(f'result: {len(errs)} trusted windows, median error {np.median(errs) * 1000:.0f} ms, '
                 f'{sum(e <= 0.0625 for e in errs) / max(1, len(errs)) * 100:.0f} % within 1.5 frames, worst {errs[-1] * 1000 if errs else 0:.0f} ms')
    lines += [f'track {f}: {d:.2f} s (video {total:.2f} s)' for f, d in durs]
    write_report(prj.r('synccheck.md'), 'Sync check (picture)', ['- ' + x if not x.startswith('-') else x for x in lines])
    log('\n'.join(lines))
    short = [f for f, d in durs if abs(d - total) > 0.5]
    if short: raise SystemExit(f'synccheck: track length differs from the video: {", ".join(short)} - report this')
    if bad and prj.cfg['audio'].get('sync_gate', True):
        raise SystemExit('synccheck: still out of sync at ' + ', '.join(f'{hms(v)} ({(res[v][2] - res[v][1]) * 1000:+.0f} ms)' for v in sorted(bad))
                         + ' - see reports/synccheck.md; do not deliver. ([audio] sync_gate = false to continue anyway)')
    prj.mark('synccheck', windows=len(errs), repaired=changed, worst_ms=round(errs[-1] * 1000) if errs else None)


def run_sound(prj, V, force=False):
    """synccheck for a picture-less audio source: no picture repair is possible, so the retime result is checked as
    built (by sound) and the run stops if any trusted window is off by more than GATE."""
    rt = json.load(open(prj.w('retime.json')))
    if not rt.get('repaired'): shutil.copy(prj.w('retime.json'), prj.w('retime_tool.json'))
    total = rt['total']
    if not os.path.exists(prj.w('audio.json')):
        raise SystemExit('synccheck: no built tracks (work/audio.json) - re-run retime')
    from .report import gaps_html
    if force or not os.path.exists(prj.r('gaps.html')): gaps_html(prj)
    lines, bad, errs = sound_check(prj, V, total)
    durs = track_durations(prj)
    lines.append(f'result: {len(errs)} trusted windows, median error {np.median(errs) * 1000:.0f} ms, '
                 f'{sum(e <= 0.0625 for e in errs) / max(1, len(errs)) * 100:.0f} % within 1.5 frames, worst {errs[-1] * 1000:.0f} ms')
    lines += [f'track {f}: {d:.2f} s (video {total:.2f} s)' for f, d in durs]
    write_report(prj.r('synccheck.md'), 'Sync check (sound: the audio source has no picture)',
                 ['- ' + x if not x.startswith('-') else x for x in lines])
    log('\n'.join(lines))
    short = [f for f, d in durs if abs(d - total) > 0.5]
    if short: raise SystemExit(f'synccheck: track length differs from the video: {", ".join(short)} - report this')
    if bad and prj.cfg['audio'].get('sync_gate', True):
        raise SystemExit('synccheck: still out of sync at ' + ', '.join(f'{hms(v)} ({e * 1000:+.0f} ms)' for v, e in sorted(bad.items())[:20])
                         + ' - see reports/synccheck.md; do not deliver. ([audio] sync_gate = false to continue anyway)')
    prj.mark('synccheck', windows=len(errs), repaired=False, worst_ms=round(errs[-1] * 1000), by='sound')


def detours(segs):
    """Short matched stretches whose shift jumps away from two neighbours that agree with each other (a false match on
    slow shots, framed by a fake gain + skip of the same size) -> [(lo, hi, guesses)]. Weak windows never flag these."""
    m = [x for x in segs if x[2] is not None]; out = []
    for p, c, n in zip(m, m[1:], m[2:]):
        if abs(p[2] - n[2]) < DETOUR_AGREE and abs(c[2] - p[2]) > DETOUR_JUMP and c[1] - c[0] < DETOUR_MAX:
            out.append((max(p[0], p[1] - SPAN), min(n[1], n[0] + SPAN), sorted({round(p[2], 3), round(n[2], 3), round(c[2], 3)})))
    return out


def gaps(segs):
    """Silences longer than LONG_GAP s ("footage the audio source lacks") are never checked by windows: re-measure each
    at the shifts of the matched stretches around it (e.g. a 10-min silence where the DVD had every frame)."""
    out = []
    for k, (a, b, s) in enumerate(segs):
        if s is not None or b - a <= LONG_GAP: continue
        p = next((x for x in reversed(segs[:k]) if x[2] is not None), None); n = next((x for x in segs[k + 1:] if x[2] is not None), None)
        g = sorted({round(x[2], 3) for x in (p, n) if x})
        if g: out.append((max(p[0] if p else a, a - SPAN), min(n[1] if n else b, b + SPAN), g))
    return out


AUDIT_EVERY, AUDIT_WIN, AUDIT_FPS = 20.0, 8.0, 2             # whole-file picture search: spacing, window, rate
AUDIT_SCORE, AUDIT_MARGIN = 0.5, 0.12   # whole-file search: a hit needs this score and lead over the next-best place
PEAK0, AUDIT_SCORE0, AUDIT_MARGIN0 = PEAK, AUDIT_SCORE, AUDIT_MARGIN   # DVD-quality defaults (calibrate() may lower them)


def calibrate(V, A, r, segs, total):
    """Scale the picture-match thresholds to this pair of releases. They were set on DVD/WEB pictures (true matches
    peak 0.6-0.9); a tiny soft low-res/cam (576x244) peaks 0.3-0.55 even where the mapping is right, so every window
    there was untrusted and wrong stretches of tens of seconds went unflagged (example: 57-67 min, 1:14-1:28). The typical
    peak of unambiguous windows at the applied shifts decides; neighbour agreement is still required everywhere."""
    global PEAK, AUDIT_SCORE, AUDIT_MARGIN
    PEAK, AUDIT_SCORE, AUDIT_MARGIN = PEAK0, AUDIT_SCORE0, AUDIT_MARGIN0
    pts = [p for p in check_points(segs, total) if int(p) % 60 < EVERY]
    res = measure(V, A, r, segs, pts, wide=0)
    pk = sorted(x[3] for x in res if x[2] is not None and x[4] >= MARGIN and abs(x[2] - x[1]) < 0.05)
    if len(pk) < 10: return None
    q = float(np.median(pk))
    if q >= PEAK0 / 0.8: return q                                   # a normal picture: defaults stand
    f = max(0.45, 0.8 * q / PEAK0)                                  # never below 45 % of the defaults
    PEAK, AUDIT_SCORE, AUDIT_MARGIN = PEAK0 * f, AUDIT_SCORE0 * f, max(0.1, AUDIT_MARGIN0 * f)
    return q


def audit(V, A, r, segs, total):
    """Where is each stretch of the video REALLY in the audio source? Every AUDIT_EVERY s a window is searched over the
    WHOLE audio source (picture cache, so seconds). Windows confidently found at a shift > 1 s from the applied one (or
    inside a silence) and confirmed by a neighbour -> [(lo, hi, guesses)] to re-fit. Catches what local checks cannot:
    stretches mapped seconds or minutes away, silences where the footage exists, false detours."""
    ta, _ = RT._thumbs(A, 0.0, None, AUDIT_FPS)
    hits = []
    for v in np.arange(30.0, total - 30.0, AUDIT_EVERY):
        tv, sd = RT._thumbs(V, v, AUDIT_WIN, AUDIT_FPS)
        i = np.nonzero(sd > 3)[0]
        if len(i) < len(tv) // 2: continue
        n = len(ta) - int(np.ceil(AUDIT_WIN * AUDIT_FPS * r)) - 1
        if n <= 0: continue
        cc = tv[i] @ ta.T
        k = np.arange(n)[:, None] + np.round(i[None, :] * r).astype(int)
        sc = cc[np.arange(len(i))[None, :], k].mean(1)
        b = int(np.argmax(sc)); far = np.abs(np.arange(n) - b) > 2 * AUDIT_FPS
        if sc[b] < AUDIT_SCORE or sc[b] - sc[far].max() < AUDIT_MARGIN: continue
        g = float(b / AUDIT_FPS / r - v); s = shift_at(segs, v + AUDIT_WIN / 2)
        if s is None or abs(s - g) > 1.0: hits.append((v, g))
    out = []
    for (v, g), (u, h) in zip(hits, hits[1:]):                   # two neighbouring windows agreeing on the same place
        if u - v <= 2 * AUDIT_EVERY and abs(g - h) < 0.5:
            lo, hi = max(0.0, v - SPAN), min(total, u + AUDIT_WIN + SPAN)
            near = {round(x[2], 3) for x in segs if x[2] is not None and x[1] > lo and x[0] < hi}
            if out and lo <= out[-1][1]: out[-1] = (out[-1][0], hi, sorted(set(out[-1][2]) | {round(g, 2), round(h, 2)} | near))
            else: out.append((lo, hi, sorted({round(g, 2), round(h, 2)} | near)))
    return out


def short_gaps(segs, tol=0.001):
    """(matched P, silences, matched Q) where P's shift exceeds Q's by D but the silence between them is shorter than D:
    the audio source's sound there plays TWICE (once under the frames before the silence, again after it). Example: the
    Telugu copy cut 226.6 s of a song, the silence was 91.5 s and the edges re-fitted over unmatched frames, so ~2 min of
    the song repeated; no check window saw it (the frames there match nothing). -> [(i_P, i_Q, D, silence length)]"""
    out = []
    for i, p in enumerate(segs):
        if p[2] is None: continue
        j = i + 1
        while j < len(segs) and segs[j][2] is None: j += 1
        if j == i + 1 or j >= len(segs): continue
        D = p[2] - segs[j][2]; g = segs[j][0] - p[1]
        if D > g + tol: out.append((i, j, D, g))
    return out


def fix_short_gaps(V, A, r, segs, total):
    """Re-place every silence short_gaps() finds at its full length D, where the most frames keep their match
    (searched over the silence +- the missing amount + SPAN). -> (segments, report lines)"""
    lines = []
    while True:
        merged = []
        for a, b, s in segs:
            if (merged and abs(a - merged[-1][1]) < 1e-6 and
                    ((s is None and merged[-1][2] is None) or
                     (s is not None and merged[-1][2] is not None and abs(s - merged[-1][2]) < 1e-9))):
                merged[-1] = (merged[-1][0], b, merged[-1][2])
            else:
                merged.append((a, b, s))
        segs = merged
        bad = short_gaps(segs)
        if not bad: return segs, lines
        i, j, D, g = bad[0]; P, Q = segs[i], segs[j]
        extra = D - g
        lo = max(P[0], segs[i + 1][0] - extra - SPAN); hi = min(Q[1], Q[0] + extra + SPAN)
        if hi - lo <= D + 1.0:
            lo, hi = max(P[0], lo - (D + 1.0 - (hi - lo))), min(Q[1], hi + D)
        if hi - lo <= D + 1.0:
            raise SystemExit(f'synccheck: silence at {hms(P[1])} is {g:.1f} s but the shifts around it need {D:.1f} s and '
                             f'there is no room to place it - report this')
        k1 = _cut_with_gap(V, A, r, lo, hi, P[2], Q[2])
        k1 = max(lo, min(k1, hi - D))
        new = [x for x in [(lo, k1, P[2]), (k1, k1 + D, None), (k1 + D, hi, Q[2])] if x[1] > x[0] + 1e-6]
        segs = splice(segs, lo, hi, new)
        lines.append(f'- {hms(P[1])}: silence was {g:.3f} s but the shifts need {D:.3f} s (the audio source\'s sound '
                     f'would play twice): re-placed {hms(k1)}-{hms(k1 + D)}')


def check_and_repair(V, A, r, segs, total, repair=True):
    """Check windows -> (segments, {v: measurement}, report lines, changed). No files are written."""
    fmt = lambda xs: ' | '.join(f'{hms(a)}-{hms(b)} {"silence" if s is None else f"{s:+.3f}"}' for a, b, s in xs)
    pre, changed = [], False
    q = calibrate(V, A, r, segs, total)
    cal = (f'picture match: typical peak {q:.2f}' if q is not None else 'picture match: too few unambiguous windows to calibrate') + \
          (f' -> thresholds lowered for a poor picture (peak >= {PEAK:.2f}, whole-file search score >= {AUDIT_SCORE:.2f}, '
           f'margin >= {AUDIT_MARGIN:.2f})' if PEAK < PEAK0 else ' (default thresholds)')
    log(cal); pre.append(f'- {cal}')
    for lo, hi, g in ((detours(segs) + gaps(segs) + audit(V, A, r, segs, total)) if repair else []):
        fit = refit(V, A, r, segs, lo, hi, total, guesses=g)
        if fit is None: continue
        new = fit[0]; before = [(max(a, lo), min(b, hi), s) for a, b, s in segs if b > lo and a < hi]
        if [(round(a, 2), s if s is None else round(s, 2)) for a, b, s in new] == [(round(a, 2), s if s is None else round(s, 2)) for a, b, s in before]: continue
        segs = splice(segs, lo, hi, new); changed = True
        pre.append(f'- {hms(lo)}-{hms(hi)} detour/gap re-fitted: {fmt(new)}   (was {fmt(before)})')
    if repair:
        segs, gl = fix_short_gaps(V, A, r, segs, total)
        if gl: changed = True; pre += gl
    pts = check_points(segs, total)
    log(f'checking the sync against the picture: {len(pts)} windows (around every cut and every {EVERY:.0f} s)...')
    res = {x[0]: x for x in measure(V, A, r, segs, pts)}
    tr = trusted(res)
    lines = [f'{len(pts)} windows checked, {len(tr)} trusted ({sum(map(confident, res.values()))} unambiguous alone)']
    flagged = sorted(v for v in res if off(res, v, tr))
    lines.append(f'{len(flagged)} off by more than {FLAG * 1000:.0f} ms: ' + ', '.join(f'{hms(v)} ({(res[v][2] - res[v][1]) * 1000:+.0f} ms)' for v in flagged))
    lines += pre
    for rnd in range(ROUNDS if repair else 0):
        if not flagged: break
        regs = regions(flagged, segs, total); done = []
        for lo, hi in regs:
            fit = refit(V, A, r, segs, lo, hi, total, guesses=sorted({round(res[v][2], 3) for v in flagged if lo <= v < hi}))
            if fit is None:
                lines.append(f'- {hms(lo)}-{hms(hi)}: no unambiguous picture to re-measure; left as it was'); continue
            new, pl = fit
            before = [(max(a, lo), min(b, hi), s) for a, b, s in segs if b > lo and a < hi]
            if [(round(a, 3), round(b, 3), s if s is None else round(s, 3)) for a, b, s in new] == \
               [(round(a, 3), round(b, 3), s if s is None else round(s, 3)) for a, b, s in before]: continue
            segs = splice(segs, lo, hi, new); changed = True; done.append((lo, hi))
            lines.append(f'- {hms(lo)}-{hms(hi)} re-fitted: {fmt(new)}   (was {fmt(before)})')
        for v in [v for v in res if any(lo - WIN <= v < hi for lo, hi in regs)]: res.pop(v)   # stale: re-check below
        again = sorted({p for lo, hi in regs for p in check_points(segs, total, lo - WIN, hi)}
                       | {v for v in flagged if seg_index(segs, v) is not None and shift_at(segs, v) is not None
                          and seg_index(segs, v) == seg_index(segs, v + WIN)})
        for x in measure(V, A, r, segs, again): res[x[0]] = x
        tr = trusted(res); flagged = [v for v in again if off(res, v, tr)]
        lines.append(f'round {rnd + 1}: {len(done)} stretches re-fitted, {len(again)} windows re-checked, {len(flagged)} still off')
        if not done: break
    if repair:                                                   # a re-fit above must not shorten a silence again
        segs, gl = fix_short_gaps(V, A, r, segs, total)
        if gl:
            changed = True; lines += gl
            for v in [v for v in res if shift_at(segs, v) is None or shift_at(segs, v) != res[v][1]]: res.pop(v)
    return segs, res, lines, changed
