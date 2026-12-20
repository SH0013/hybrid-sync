"""Stage 3: frame-accurate alignment of the video source (V) to the audio source (A).

Output work/align.npz:
  o[k]      A-frame offset for V frame k  (A frame = k + o[k])
  cost[k]   1 - cosine similarity at that offset
  valid[k]  V frame k confidently matched (False = V-only content such as its own titles)
  dv, da    per-frame picture-change of V and A (hard cuts = large values)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from .util import log, write_report

W = 240          # dense window (frames)
STRIDE = 120
BAND = 90        # DP search band around the dense estimate
LAM = 0.12       # DP jump penalty per frame of offset change


def _norm(X):
    X = X - X.mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-3)


def dense_match(V, A):
    S = np.vstack([V[::50], A[::50]])
    mu = S.mean(0)
    _, _, Vt = np.linalg.svd(S - mu, full_matrices=False)
    P = Vt[:40].T
    Vp, Ap = (V - mu) @ P, (A - mu) @ P
    N = 1 << int(np.ceil(np.log2(len(Ap) + W)))
    FA = np.fft.rfft(Ap.T, N, axis=1)
    res = []
    for hs in range(0, len(Vp) - W, STRIDE):
        w = Vp[hs:hs + W]
        c = np.fft.irfft((FA * np.fft.rfft(w[::-1].T, N, axis=1)).sum(0), N)[W - 1:W - 1 + len(Ap) - W + 1]
        i = int(c.argmax()); m = c[i]
        c2 = c.copy(); c2[max(0, i - 100):i + 100] = -1e9
        res.append((hs, i, i - hs, m, c2.max()))
    return np.array(res)


def groups_from_dense(r):
    ok = (r[:, 3] > 1.3 * r[:, 4]) & (r[:, 3] > 30)
    P = r[ok]
    if len(P) < 3:
        raise SystemExit('Too few confident matches: are these really the same movie?')
    groups = []; cur = [P[0]]
    for i in range(1, len(P)):
        p = P[i]
        if abs(p[2] - cur[-1][2]) >= 150:
            nxt = P[i + 1] if i + 1 < len(P) else None
            if nxt is not None and abs(nxt[2] - p[2]) < 60:
                groups.append(np.array(cur)); cur = [p]
        else:
            cur.append(p)
    groups.append(np.array(cur))
    return [g for g in groups if len(g) >= 3]


def dp_group(V, A, g):
    NV, NA = len(V), len(A)
    k0 = max(0, int(g[0, 0]) - 500); k1 = min(NV, int(g[-1, 0]) + W + 500)
    ks = np.arange(k0, k1)
    e = np.rint(np.interp(ks, g[:, 0] + W // 2, g[:, 2])).astype(int)
    ds = np.arange(-BAND, BAND + 1); S = len(ds)
    cost = np.empty((len(ks), S), np.float32)
    for c0 in range(0, len(ks), 200):
        kk = ks[c0:c0 + 200]; idx = (kk + e[c0:c0 + 200])[:, None] + ds[None, :]
        valid = (idx >= 0) & (idx < NA)
        cs = np.einsum('csf,cf->cs', A[np.clip(idx, 0, NA - 1)], V[kk])
        cost[c0:c0 + 200] = np.where(valid, 1 - cs, 2.0)
    dp = np.empty_like(cost); dp[0] = cost[0]
    iS = np.arange(S, dtype=np.float32)
    for n in range(1, len(ks)):
        prev = dp[n - 1]; de = e[n] - e[n - 1]
        sh = np.full(S, 1e6, np.float32)
        if de >= 0: sh[:S - de] = prev[de:]
        else: sh[-de:] = prev[:S + de]
        a = np.minimum.accumulate(sh - LAM * iS) + LAM * iS
        b = np.minimum.accumulate((sh + LAM * iS)[::-1])[::-1] - LAM * iS
        dp[n] = cost[n] + np.minimum(np.minimum(a, b), sh)
    d = int(dp[-1].argmin()); path = np.empty(len(ks), int); path[-1] = d
    for n in range(len(ks) - 1, 0, -1):
        o_cur = e[n] + ds[d]; o_prev = e[n - 1] + ds
        d = int((dp[n - 1] + LAM * np.abs(o_prev - o_cur)).argmin()); path[n - 1] = d
    o = e + ds[path]
    return ks, o, cost[np.arange(len(ks)), path]


def merge_groups(res, NV):
    fo = np.full(NV, -10 ** 9, np.int64); fc = np.full(NV, 9.0, np.float32)
    prev = None
    for gi, (ks, o, c) in enumerate(res):
        if prev is None:
            fo[ks] = o; fc[ks] = c; prev = (ks, o, c); continue
        pk, po, pc = prev
        lo = max(ks[0], pk[0]); hi = min(ks[-1], pk[-1]) + 1
        if hi > lo:
            a = pc[lo - pk[0]:hi - pk[0]]; b = c[lo - ks[0]:hi - ks[0]]
            sa = np.concatenate([[0], np.cumsum(a)]); sb = np.concatenate([[0], np.cumsum(b)])
            split = lo + int(np.argmin(sa + (sb[-1] - sb)))
        else:
            split = ks[0]
        sel = ks >= split
        fo[ks[sel]] = o[sel]; fc[ks[sel]] = c[sel]
        prev = (ks, o, c)
    return fo, fc


def _wpava(y, w):
    v, ww, n = [], [], []
    for yi, wi in zip(y, w):
        v.append(yi); ww.append(wi + 1e-6); n.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            a, b, c = v.pop(), ww.pop(), n.pop()
            v[-1] = (v[-1] * ww[-1] + a * b) / (ww[-1] + b); ww[-1] += b; n[-1] += c
    return np.repeat(v, n)


def regularize(fo, fc):
    """Confidence-weighted monotone smoothing. Low-confidence frames get zero weight, so junk at
    the start (titles, fades) can't drag the real offsets (the bug that cost hours once)."""
    NV = len(fo)
    sm = np.convolve(fc, np.ones(24) / 24, 'same')
    valid = (sm < 0.5) & (fc < 0.7) & (fo > -10 ** 8)
    idx = np.arange(NV); vi = idx[valid]
    if len(vi) < 100:
        raise SystemExit('alignment failed: almost nothing matched')
    filled = fo.astype(float); filled[~valid] = np.interp(idx[~valid], vi, fo[vi].astype(float))
    med = np.median(swv(np.pad(filled, (15, 15), mode='edge'), 31), axis=1)
    cuts = np.where(np.abs(np.diff(med)) >= 8)[0] + 1
    edges = [0] + list(cuts) + [NV]
    valid2 = valid.copy()
    for a, b in zip(edges[:-1], edges[1:]):
        ch = filled[a:b]
        if len(ch) > 40:
            rm = np.median(swv(np.pad(ch, (150, 150), mode='edge'), 301), axis=1)
            valid2[a:b] &= np.abs(ch - rm) < 6
    w = valid2.astype(float) / (0.15 + fc.clip(0, 1))
    out = np.empty(NV)
    for a, b in zip(edges[:-1], edges[1:]):
        out[a:b] = _wpava(med[a:b], w[a:b])
    return np.rint(out).astype(np.int64), valid


def _merge_flicker(o, valid, max_len=48, max_jump=3):
    """Runs shorter than max_len frames whose offset differs from a neighbour by <= max_jump are
    noise, not edits: snap them to the neighbouring run (the one that differs least)."""
    ks = np.where(valid)[0]
    if len(ks) == 0: return o
    o = o.copy()
    for _ in range(4):
        runs = []; start = 0                      # run-length encode over valid frames
        for i in range(1, len(ks) + 1):
            if i == len(ks) or ks[i] != ks[i - 1] + 1 or o[ks[i]] != o[ks[i - 1]]:
                runs.append((start, i)); start = i
        changed = False
        for r, (a, b) in enumerate(runs):
            if b - a >= max_len: continue
            cur = o[ks[a]]
            cand = []
            if r > 0 and ks[runs[r - 1][1] - 1] + 1 == ks[a]: cand.append(o[ks[runs[r - 1][0]]])
            if r + 1 < len(runs) and ks[b - 1] + 1 == ks[runs[r + 1][0]]: cand.append(o[ks[runs[r + 1][0]]])
            cand = [c for c in cand if abs(c - cur) <= max_jump]
            if cand:
                o[ks[a:b]] = min(cand, key=lambda c: abs(c - cur)); changed = True
        if not changed: break
    return o


def refine(o, valid, V, A, W=24, step=12, R=30, min_gain=0.03, min_run=3, persist=None):
    """Second pass on the offset path. For every 1 s window take the offset that really matches
    best within +-R frames (both directions allowed: a monotone smoother cannot follow repeated
    footage and once left minutes 0.3-0.75 s out of sync). TARGETED: the clean path is only changed
    where >= min_run consecutive windows agree that a different offset wins by min_gain; anywhere
    else similarity noise could only add flicker, so it is left alone."""
    NV, NA = len(o), len(A)
    rows = []                                   # (window start, end, current offset, best offset, gain)
    for s in range(0, NV - W, step):
        ks = np.arange(s, s + W)
        if not valid[ks].all():
            continue
        cur = int(np.median(o[ks]))
        ds = np.arange(-R, R + 1)
        idx = ks[None, :] + cur + ds[:, None]
        ok = (idx.min(1) >= 0) & (idx.max(1) < NA)
        sc = np.full(len(ds), -9.0)
        sc[ok] = np.einsum('dkf,kf->dk', A[idx[ok]], V[ks]).mean(1)
        b = int(np.argmax(sc))
        rows.append((s, s + W, cur, cur + int(ds[b]), float(sc[b] - sc[R])))
    out = o.copy()
    # only windows that clearly prefer a different offset ...
    bad = [r for r in rows if abs(r[3] - r[2]) >= 2 and r[4] >= min_gain]
    # ... and only when a run of them agrees on the same correction (min_run windows = a few seconds)
    runs, cur_run = [], []
    for r in bad:
        if cur_run and r[0] - cur_run[-1][0] <= 3 * step and abs(r[3] - cur_run[-1][3]) <= 3:
            cur_run.append(r)
        else:
            if len(cur_run) >= min_run: runs.append(cur_run)
            cur_run = [r]
    if len(cur_run) >= min_run: runs.append(cur_run)
    for run in runs:
        sel = np.arange(run[0][0], run[-1][1])
        sel = sel[valid[sel]]
        out[sel] = int(np.median([r[3] for r in run]))
    return _merge_flicker(out, valid) if runs else out


def drop_weak_islands(o, cost, valid, max_len=240, max_cost=0.4):
    """Short matched stretches that are cut off from the main body (by a big offset jump or by
    unmatched frames) and only weakly similar are usually title cards matched to other title
    cards. Treat them as V-only so they can't appear inside restored footage."""
    valid = valid.copy()
    ks = np.where(valid)[0]
    if len(ks) == 0: return valid
    brk = np.where((np.diff(ks) > 1) | (np.abs(np.diff(o[ks])) > 60))[0] + 1
    for part in np.split(ks, brk):
        if len(part) < max_len and float(np.mean(cost[part])) > max_cost:
            valid[part] = False
    return valid


def run(prj):
    from . import soundmap
    if soundmap.reference(prj) == 'sound':           # same-mix releases: picture finds the shots, sound sets their timing
        return soundmap.run(prj)
    prj.need('fingerprint')
    o, fc, keep, dv, da, fo, groups, V, A = picture_map(prj)
    vonly = ~keep
    np.savez(prj.w('align.npz'), o=o, cost=fc, valid=keep, dv=dv, da=da, raw=fo)
    steps = np.diff(o[~vonly])
    lines = [f'- V frames {len(V)}, A frames {len(A)}', f'- matched regions: {len(groups)}',
             f'- V-only frames (no match, e.g. its own titles): {int(vonly.sum())} ({vonly.sum() / 23.976:.0f} s)',
             f'- median match cost {float(np.median(fc[~vonly])):.2f} (lower is better; < 0.35 is good)',
             f'- offset steps: {int((steps > 0).sum())} forward, {int((steps < 0).sum())} backward']
    med = float(np.median(fc[~vonly]))
    if med > 0.45:
        lines.append('- WARNING: weak match overall. Check that both files are the same film.')
    write_report(prj.r('align.md'), 'Alignment', lines)
    prj.mark('align', median_cost=med)
    log('\n'.join(lines))


def picture_map(prj):
    """The picture alignment: (o, cost, valid, dv, da, raw, groups, V, A) - V, A normalised fingerprints."""
    V8 = np.load(prj.w('fp_video.npy')); A8 = np.load(prj.w('fp_audio.npy'))
    V = _norm(V8.astype(np.float32)); A = _norm(A8.astype(np.float32))
    log(f'dense matching {len(V)} x {len(A)} frames...')
    r = dense_match(V, A)
    groups = groups_from_dense(r)
    log(f'{len(groups)} matched regions; frame-level alignment...')
    res = [dp_group(V, A, g) for g in groups]
    fo, fc = merge_groups(res, len(V))
    o, valid = regularize(fo, fc)
    if not prj.cfg.get('align', {}).get('monotone', True):
        # the audio source drops frames in places (V shows ~25 frames where A has 24): the offset walks BACKWARDS
        # through whole scenes, which the monotone smoother flattens. Keep the DP path itself there.
        o = np.where(fo > -10 ** 8, fo, o)
    # long low-confidence runs = content that exists only in V (its own titles, end cards...)
    sm = np.convolve(np.where(fo > -10 ** 8, fc, 2.0), np.ones(24) / 24, 'same')
    bad = sm > 0.55
    vonly = np.zeros(len(V), bool)
    k = 0
    while k < len(V):
        if bad[k]:
            e = k
            while e < len(V) and bad[e]: e += 1
            # at the ends any 3 s+ run is V-only (titles/end cards); mid-film only long runs count,
            # short unmatched runs mid-film are usually dissolves of shared footage
            edge = k == 0 or e == len(V)
            if (edge and e - k >= 72) or e - k >= 240: vonly[k:e] = True
            k = e
        else:
            k += 1
    dv = np.r_[0, np.abs(np.diff(V8.astype(np.float32), axis=0)).mean(1)]
    da = np.r_[0, np.abs(np.diff(A8.astype(np.float32), axis=0)).mean(1)]
    keep = drop_weak_islands(o, fc, ~vonly)
    vonly = ~keep
    if not prj.cfg.get('align', {}).get('monotone', True):
        o = _merge_flicker(o, keep)
    o = refine(o, keep, V, A)
    return o, fc, keep, dv, da, fo, groups, V, A
