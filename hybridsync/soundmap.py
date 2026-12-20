"""Sound-referenced timing for SAME-MIX releases ([align] reference = "sound").

When both releases carry the same soundtrack, lip-sync is defined by each release's own picture/sound lock, and the two
pictures need not agree frame for frame: a streaming WEB-DL and the DVD AI upscale differ by -150..+170 ms by
section while each plays in sync with its own audio (the user watched test clips of both). Matching picture to picture
then puts V shots 2-4 frames off their own sound, and the picture lip-sync gate (V vs A's picture) can never pass.

How (each step replaced a version that failed on a test case):
- The PICTURE finds the content and the edits only: align.picture_map, then a 10 s rolling median; a persistent jump of
  more than EDIT frames (or unmatched frames) starts a new stretch. Its frame-level offsets are NOT used for timing:
  on a frame-rate-converted copy they swing 4-30 frames in 2-12 s pieces (noise) and the timeline sent those 34 min to
  the other copy as "clutter".
- The SOUND sets the timing: V's own audio against A's in WIN s windows (+-SPAN around the picture estimate); inside a
  stretch the offset is piecewise constant (retime.segment, a step must save LAM frames of misfit) and every V shot
  takes the level at its middle, so steps fall on V's cuts. This reproduces V's own picture/sound lock exactly.
  Offsets from the sound ALONE (no picture stretches) missed JC's edits: 1258 shots (44 min) fell back.
- A shot whose sound level is more than MAX_D frames from its picture estimate is a false sound lock; a stretch with
  no confident window: both take the stretch's picture median (constant).

The timeline follows the map as is; its gate checks that every shown V frame keeps the map (sound_spans).
Writes work/align.npz (o, cost, valid, dv, da, raw, pic, ref='sound') and work/soundmap.json.
"""
import json
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from .util import log, write_report, frac

WIN, STEP, SPAN = 6.0, 1.5, 0.5   # sound windows (s) and search around the picture estimate (s)
MED = 241                         # rolling-median length (frames) of the picture offset
EDIT = 12                         # frames: a bigger persistent jump of the picture offset is an edit (new stretch)
LAM = 12.0                        # frames of L1 misfit a level change inside one stretch must save
MAX_D = 8                         # frames: sound level this far from the picture estimate = false sound lock
CONF = 0.5
TOL = 1                           # frames a shown V frame may sit off the map


def reference(prj):
    return str(prj.cfg.get('align', {}).get('reference', 'picture'))


def smooth(p, valid, n=MED):
    """Rolling median of the picture offset over valid frames (invalid frames interpolated, then excluded again)."""
    k = np.flatnonzero(valid)
    if len(k) == 0: return p.astype(np.float64)
    f = np.interp(np.arange(len(p)), k, p[k].astype(np.float64))
    h = n // 2
    return np.median(swv(np.pad(f, (h, h), mode='edge'), n), axis=1)


def stretches(m, valid, edit=EDIT):
    """Stretch id per V frame (-1 = unmatched): breaks at unmatched frames and where the smoothed offset m jumps > edit."""
    sid = np.full(len(m), -1, np.int64); r = -1
    for k in range(len(m)):
        if not valid[k]: continue
        if k == 0 or not valid[k - 1] or abs(m[k] - m[k - 1]) > edit: r += 1
        sid[k] = r
    return sid


def window_table(t, s, c, sid, fv, win=WIN):
    """Confident sound windows lying wholly inside one stretch: rows (t, stretch id, shift s)."""
    n = len(sid); out = []
    for ti, si, ci in zip(t, s, c):
        if ci <= CONF: continue
        k0, k1 = int((ti - win / 2) * fv), int((ti + win / 2) * fv)
        if k0 < 0 or k1 >= n or sid[k0] < 0 or sid[k0] != sid[k1]: continue
        out.append((ti, int(sid[k0]), si))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def levels(wt, fa, lam=LAM):
    """Per stretch: [(t0, t1, shift s)] piecewise constant; a step must save lam FRAMES of L1 misfit."""
    from .retime import segment
    out = {}
    for r in np.unique(wt[:, 1]).astype(int):
        w = wt[wt[:, 1] == r]; w = w[np.argsort(w[:, 0])]
        if len(w) < 20:
            out[r] = [(-np.inf, np.inf, float(np.median(w[:, 2])))]; continue
        segs = segment(w[:, 0], w[:, 2] * fa, lam=lam, grid=5, minn=2)
        lv = [(float(w[a, 0]), float(w[b - 1, 0]), float(np.median(w[a:b, 2]))) for a, b in segs]
        lv[0] = (-np.inf,) + lv[0][1:]; lv[-1] = lv[-1][:1] + (np.inf, lv[-1][2])
        out[r] = lv
    return out


def offsets(p, m, valid, sid, lv, cuts, fv, fa, max_d=MAX_D):
    """Final offset per V frame: per V shot the sound level of its stretch at the shot's middle; no level or a false
    lock: the stretch's picture median. Returns (o, stats)."""
    n = len(p); o = np.rint(m).astype(np.int64)
    med_of = {}
    for r in np.unique(sid[sid >= 0]):
        med_of[int(r)] = int(np.rint(np.median(p[sid == r])))
    edges = [0] + [int(x) for x in cuts if 0 < x < n] + [n]
    st = dict(shots=0, timed=0, capped=0, picture=0)
    for k0, k1 in zip(edges, edges[1:]):
        if k1 <= k0: continue
        km = (k0 + k1) // 2; r = int(sid[km])
        if r < 0: continue
        st['shots'] += 1
        ks = np.arange(k0, k1)
        L = lv.get(r)
        if L:
            tm = km / fv
            s = min(L, key=lambda x: 0 if x[0] <= tm <= x[1] else min(abs(tm - x[0]), abs(tm - x[1])))[2]
            ob = np.rint((ks / fv + s) * fa).astype(np.int64) - ks
            if abs(float(np.median(ob)) - float(np.median(m[k0:k1]))) <= max_d:
                o[k0:k1] = ob; st['timed'] += 1; continue
            st['capped'] += 1
        else:
            st['picture'] += 1
        o[k0:k1] = med_of[r]
    return o, st


def run(prj):
    """align stage for [align] reference = "sound"."""
    from .align import picture_map
    from .retime import _env, shift_series, pick_tracks
    from .timeline import HARD
    prj.need('fingerprint')
    pr = json.load(open(prj.w('probe.json'))); Vp, Ap = pr['video'], pr['audio']
    if not Vp.get('audio'):
        raise SystemExit('soundmap: the video source has no audio; use [align] reference = "picture"')
    if Vp.get('kind') == 'pal':
        raise SystemExit('soundmap: a 25 fps speed-up source is not supported here; use [align] reference = "picture"')
    p, fc, valid, dv, da, fo, groups, V, A = picture_map(prj)
    fv, fa = float(frac(Vp['film_fps'])), float(frac(Ap['film_fps']))
    m = smooth(p, valid); sid = stretches(m, valid)
    log('sound timing: loudness envelopes of both soundtracks...')
    we, v0 = _env(Vp['path'], 0, 'v')
    de, a0 = _env(Ap['path'], pick_tracks(Ap, 'best')[0]['aindex'], 'a')
    if v0: we = np.r_[np.zeros(int(round(v0 * 100))), we]          # index = V file time

    def prior(tt):
        k = min(max(int(tt * fv), 0), len(m) - 1)
        return (k + m[k]) / fa - k / fv
    fine, _ = shift_series(we, de, a0, 1.0, 0.0, WIN, STEP, prior=prior, span=SPAN, minstd=0.15)
    wt = window_table(fine[:, 0], fine[:, 1], fine[:, 2], sid, fv)
    lv = levels(wt, fa) if len(wt) else {}
    o, st = offsets(p, m, valid, sid, lv, np.flatnonzero(dv > HARD), fv, fa)
    cost = np.full(len(o), 9.0, np.float32)
    k = np.flatnonzero(valid); j = np.clip(k + o[k], 0, len(A) - 1)
    cost[k] = 1 - (V[k] * A[j]).sum(1)
    np.savez(prj.w('align.npz'), o=o, cost=cost, valid=valid, dv=dv, da=da, raw=fo, pic=p, ref='sound')
    np.save(prj.w('soundmap_fine.npy'), fine)
    d = (o - np.rint(m).astype(np.int64))[valid]
    hist = {int(x): int((d == x).sum()) for x in np.unique(np.clip(d, -12, 12))}
    nlev = sum(len(x) for x in lv.values())
    json.dump({'fv': fv, 'fa': fa, 'shots': st, 'stretches': int(sid.max() + 1), 'levels': nlev, 'sound_minus_picture_frames': hist},
              open(prj.w('soundmap.json'), 'w'), indent=1)
    used = int(valid.sum())
    lines = ['- reference: SOUND for timing; picture for content and edits ([align] reference = "sound")',
             f'- V frames {len(V)}, A frames {len(A)}; matched by picture {used} ({used / fv:.0f} s), V-only {len(V) - used} ({(len(V) - used) / fv:.0f} s)',
             f'- continuous stretches (edit = picture jump > {EDIT} frames): {int(sid.max() + 1)}; sound levels: {nlev}',
             f'- sound windows: {len(fine)} ({WIN:.0f} s every {STEP} s, +-{SPAN} s); {len(wt)} confident inside one stretch',
             f'- V shots {st["shots"]}: timed by sound {st["timed"]}; picture median {st["picture"]} (no confident sound), '
             f'{st["capped"]} (sound more than {MAX_D} frames from the picture = false lock)',
             f'- sound minus smoothed picture (frames: V frames): {hist}',
             f'- median picture similarity at the final timing: {1 - float(np.median(cost[valid])):.2f}']
    write_report(prj.r('align.md'), 'Alignment', lines)
    prj.mark('align', median_cost=float(np.median(cost[valid])), ref='sound')
    log('\n'.join(lines))


def sound_spans(prj, mode, hk, min_len=6):
    """Stretches of output (A) frames [start, end) where the shown V frame sits more than TOL frames off the map (the
    timeline's own detours/holds moved it). The sound-reference counterpart of timeline.sync_spans."""
    al = np.load(prj.w('align.npz')); o = al['o']; valid = al['valid']
    j = np.arange(len(mode))
    h = np.clip(hk, 0, len(o) - 1)
    bad = (mode == 1) & (hk >= 0) & valid[h] & (np.abs(j - (h + o[h])) > TOL)
    spans = []; k = 0
    while k < len(bad):
        if bad[k]:
            e = k
            while e < len(bad) and bad[e]: e += 1
            if e - k >= min_len: spans.append([int(k), int(e)])
            k = e
        else:
            k += 1
    return spans
