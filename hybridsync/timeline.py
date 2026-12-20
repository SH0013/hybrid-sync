"""Stage 5: build the output timeline (continuous audio).

The output is a sequence of audio-source (A) frames. Within each kept stretch the A audio plays
untouched; picture for each A frame comes from:
  1 = the matching video-source (V) frame          (normal case)
  2 = the A frame itself, graded to match V         (restored scenes, small gaps, re-timed spots)
  3 = a blend of the neighbouring V frames          (1-2 frame drops in V)
Only removed scenes that are NOT restored become hard cuts (audio and picture together).

work/timeline.npz: kept (A frame per output frame), mode, hk (V frame), lut (region id)
work/timeline.json: audio segments [out_start, out_end, a_start] and video groups.
"""
import json
import numpy as np
from .gaps import SMALL
from .util import log, frac, FILM

HARD = 25      # picture-change threshold for a hard cut on the 32x18 fingerprints


def _runs(o, valid, k0, k1):
    out = []; k = k0
    while k < k1:
        if not valid[k]:
            k += 1; continue
        e = k
        while e < k1 and valid[e] and o[e] == o[k]: e += 1
        out.append((k, e, int(o[k]))); k = e
    return out


def _isolated_out(runs, max_len=12, jump=8):
    """Drop runs of a few frames whose offset is far from both neighbours: the aligner stepping through
    footage V lacks, not real matches. Placed on the A timeline they would flash single V frames."""
    keep = []
    for i, (a, b, off) in enumerate(runs):
        far = lambda j: not (0 <= j < len(runs)) or abs(runs[j][2] - off) > jump
        if b - a < max_len and far(i - 1) and far(i + 1):
            continue
        keep.append((a, b, off))
    return keep


def _clutter_spans(o, valid, dv, da, runs):
    """Spots where V re-timed the footage (repeats, or several skips close together).
    Replace them shot-to-shot with A footage so the picture follows the continuous audio."""
    trig = []
    for (a0, b0, o0), (a1, b1, o1) in zip(runs, runs[1:]):
        d = o1 - o0
        if -SMALL <= d <= -4: trig.append((a1, d, 'neg'))     # bigger backward jumps are moved scenes
        elif 4 <= d <= SMALL: trig.append((a1, d, 'pos'))
    sel = [t for t in trig if t[2] == 'neg' or any(u is not t and abs(u[0] - t[0]) <= 120 for u in trig)]
    spans = []
    for h, d, _ in sel:
        if spans and h - spans[-1][1] < 150: spans[-1][1] = h
        else: spans.append([h, h])
    NV = len(o); out = []
    for a, b in spans:
        ka = next((k for k in range(a, max(0, a - 900), -1) if dv[k] > HARD and len(set(o[max(0, k - 12):k])) == 1), None)
        kb = next((k for k in range(b + 2, min(NV - 12, b + 900)) if dv[k] > HARD and len(set(o[k:k + 12])) == 1), None)
        if kb is None:
            kb = next((k for k in range(b + 15, min(NV - 30, b + 200)) if len(set(o[k:k + 30])) == 1), None)
        if ka is None or kb is None or not (valid[ka - 1] and valid[kb]):
            continue
        t0 = ka - 1 + o[ka - 1]; t1 = kb + o[kb]
        w0 = np.arange(t0 - 4, t0 + 7); w0 = w0[(w0 + 1 >= 0) & (w0 + 1 < len(da))]
        if len(w0):
            c0 = w0[da[w0 + 1].argmax()]; t0 = c0 if da[c0 + 1] > 20 else t0
        w1 = np.arange(t1 - 6, t1 + 5); w1 = w1[(w1 >= 0) & (w1 < len(da))]
        if len(w1):
            c1 = w1[da[w1].argmax()]; t1 = c1 if da[c1] > 20 else t1
        if t1 > t0 + 1:
            out.append((int(t0) + 1, int(t1), int(ka), int(kb)))
    return out


def _snap(da, x, r=3):
    """Move a restored-scene boundary (A frame index) onto A's own hard cut if one is within r."""
    lo, hi = max(1, x - r), min(len(da) - 1, x + r)
    if hi <= lo: return x
    c = lo + int(np.argmax(da[lo:hi + 1]))
    return c if da[c] > 20 else x


def _hide_seams(mode, hk, lut, da, reach=48, fills=False, fill_reach=48):
    """A restored scene that starts/ends mid-shot shows a quality change. Extend it (using A
    frames) to the nearest A shot cut within `reach` frames so the source switch hides in a cut.
    fills: do the same (within fill_reach) for small A fills, when colours match (grade = "audio")."""
    NA = len(mode)
    r = (mode == 2) & ((lut > 0) | fills)
    edges = np.flatnonzero(np.diff(np.r_[0, r.astype(np.int8), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        rid = lut[s]
        rr = reach if rid > 0 else fill_reach
        if s > 0 and da[s] <= HARD:                      # start is mid-shot: walk back to a cut
            c = next((x for x in range(s - 1, max(0, s - rr), -1) if da[x] > HARD), None)
            if c is not None and (mode[c:s] != 0).all():
                mode[c:s] = 2; hk[c:s] = -1; lut[c:s] = rid
        if e < NA and da[e] <= HARD:                     # end is mid-shot: walk forward to a cut
            c = next((x for x in range(e + 1, min(NA, e + rr)) if da[x] > HARD), None)
            if c is not None and (mode[e:c] != 0).all():
                mode[e:c] = 2; hk[e:c] = -1; lut[e:c] = rid


def _snap_seams(mode, hk, lut, da, dv, r=2):
    """Put every V<->A picture switch exactly on A's shot cut. V often trims a frame or two at a shot's head or tail,
    so a switch lands 1-2 frames off the cut, and those frames show the other source: a one-frame flash. Each such
    frame gets the source of the shot it belongs to (A always has it; V continues its shot if it can, else holds)."""
    NA, NV, fixed = len(mode), len(dv), 0
    for b in np.flatnonzero((mode[1:] != mode[:-1]) & (mode[1:] > 0) & (mode[:-1] > 0) & (mode[1:] != 3) & (mode[:-1] != 3)) + 1:
        if mode[b] == mode[b - 1]: continue                       # already settled by an earlier fix
        lo, hi = max(1, b - r), min(NA - 1, b + r)
        c = lo + int(np.argmax(da[lo:hi + 1]))
        if da[c] <= HARD or c == b: continue
        tail = c > b                                              # True: b..c-1 end the old shot, else c..b-1 start the new
        idx = np.arange(b, c) if tail else np.arange(c, b)
        src, ref = (mode[b - 1], b - 1) if tail else (mode[b], b)
        if (mode[idx] == 0).any() or (mode[idx] == 3).any(): continue
        if src == 2:
            mode[idx] = 2; hk[idx] = -1; lut[idx] = lut[ref]
        else:
            base, m = int(hk[ref]), len(idx)
            cand = base + 1 + np.arange(m) if tail else base - m + np.arange(m)
            no_cut = dv[base + 1:base + m + 1] if tail else dv[cand[0] + 1:base + 1]     # V frames stay in V's shot
            same_shot = cand.min() >= 0 and cand.max() < NV and bool((no_cut <= HARD).all())
            mode[idx] = 1; lut[idx] = 0; hk[idx] = cand if same_shot else base
        fixed += 1
    # now the switch sits on A's cut, but V's own cut can still be a frame or two off (V kept a frame of the other
    # shot): hold V's nearest frame of the right shot instead of showing the wrong one
    for b in np.flatnonzero((mode[1:] != mode[:-1]) & (mode[1:] > 0) & (mode[:-1] > 0)) + 1:
        if da[b] <= HARD: continue
        if mode[b] == 1 and mode[b - 1] == 2 and dv[hk[b]] <= HARD:                 # A -> V: V's new shot starts late
            for j in (1, 2):
                if b + j < NA and (mode[b:b + j + 1] == 1).all() and hk[b + j] == hk[b] + j and dv[hk[b + j]] > HARD:
                    hk[b:b + j] = hk[b + j]; fixed += 1; break
        elif mode[b - 1] == 1 and mode[b] == 2 and b >= 3:                          # V -> A: V's new shot starts early
            for j in (1, 2):
                k = b - j
                if (mode[k - 1:b] == 1).all() and hk[b - 1] - hk[k - 1] == j and dv[hk[k]] > HARD:
                    hk[k:b] = hk[k - 1]; fixed += 1; break
    return fixed


def _nz(X):
    X = X - X.mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-3)


def _warp(S, lam=0.01):
    """Monotone frame path through a similarity matrix S (A frames x V frames) from (0, 0) to the far corner:
    every A frame advances V by 0, 1 or 2 frames (hold / play / skip; holds and skips cost lam). Dubs re-time
    inside a shot unevenly (one shot ran 20 frames ahead mid-shot and met again at both cuts)."""
    L, M = S.shape
    C = 1 - S
    D = np.full((L, M), np.inf, np.float32); D[0, 0] = C[0, 0]
    P = np.zeros((L, M), np.int8)
    for i in range(1, L):
        stay = D[i - 1] + lam
        one = np.r_[np.inf, D[i - 1, :-1]]
        two = np.r_[np.inf, np.inf, D[i - 1, :-2]] + lam
        st = np.vstack([stay, one, two]); P[i] = st.argmin(0); D[i] = st.min(0) + C[i]
    if not np.isfinite(D[-1, -1]):
        return None
    j = M - 1; path = np.empty(L, np.int64)
    for i in range(L - 1, -1, -1):
        path[i] = j; j -= int(P[i, j])
    return path if path[0] == 0 else None


SYNC_W, SYNC_R, SYNC_GAIN = 24, 16, 0.02     # lip-sync test window (frames), shift search, clear-win margin (as qa.py)


def _off_windows(V, A, idx, s, step=2):
    """1 s windows of A frames s.. (shown with V frames idx) whose picture is clearly better matched 2+ frames
    away: the same test qa.py applies to the final file (flat score curves are uninformative and skipped)."""
    L = len(idx)
    if L < SYNC_W: return 0
    ds = np.arange(-SYNC_R, SYNC_R + 1)
    # the shown V frames stay put and A's picture slides, as qa.py measures (for a warped shot that is not the same
    # as sliding V)
    ai = np.clip(s + np.arange(L)[:, None] + ds[None, :], 0, len(A) - 1)
    per = np.einsum('kdf,kf->kd', A[ai], V[idx])                                                       # frame x shift
    cs = np.vstack([np.zeros(len(ds)), np.cumsum(per, 0)])
    js = np.arange(0, L - SYNC_W + 1, step)
    sc = (cs[js + SYNC_W] - cs[js]) / SYNC_W                                                            # window x shift
    b = sc.argmax(1); top = sc.max(1)
    clear = top - np.median(sc, 1) >= 0.06
    return int((clear & (np.abs(b - SYNC_R) >= 2) & (top - sc[:, SYNC_R] >= SYNC_GAIN)).sum())


def _restretch(mode, hk, lut, V8, A8, dv, da, min_sim=0.85, max_ratio=1.25, shift=40):
    """Dubbed releases re-time shots to fit the dubbed lines: slowed (a 51-frame shot becomes 57), unevenly
    stretched inside (20 frames ahead mid-shot, back in step at both cuts), or cut differently at the edges.
    The aligner sees backward steps there: the timeline shows A's picture (half of one film) and where the steps
    pile up the offset path drifts off by seconds. So, shot by shot over the shared footage (restored scenes left
    alone), the V mapping is chosen by the lip-sync test itself: among the current mapping, constant shifts that
    stay inside one V shot, and V's copy of the shot (V cut to V cut, length within max_ratio) warped frame by
    frame onto A's length, take the one with the fewest 1 s windows off by 2+ frames, then the best match. A shot
    that no V mapping keeps in sync shows A's own picture."""
    V, A = _nz(V8.astype(np.float32)), _nz(A8.astype(np.float32))
    NA, NV = len(mode), len(V)
    vcuts = np.flatnonzero(dv > HARD)
    vshot = np.cumsum(dv > HARD)                         # V shot id per frame
    shared = (mode != 0) & (lut == 0)
    edges = np.flatnonzero(np.diff(np.r_[0, shared.astype(np.int8), 0]))
    st = dict(stretched=0, shifted=0, to_audio=0, frames=0)

    def score(idx, s, e):
        return float((V[idx] * A[s:e]).sum(1).mean())

    def shifts(s, e, g, r):
        """Constant offsets within r of g whose V frames stay within one V shot, best first."""
        out = []
        for d in range(-r, r + 1):
            idx = np.arange(s, e) - (g + d)
            if idx[0] < 0 or idx[-1] >= NV or vshot[idx[0]] != vshot[idx[-1]]: continue
            out.append((score(idx, s, e), idx, 'shifted'))
        return sorted(out, key=lambda c: -c[0])[:3]

    for s0, e0 in zip(edges[::2], edges[1::2]):
        acuts = [s0] + [x for x in range(s0 + 1, e0) if da[x] > HARD] + [e0]
        g = None                                         # A frame - V frame of the last good shot
        lost = 0                                         # A frames since then: widens the search
        for s, e in zip(acuts, acuts[1:]):
            L = e - s
            has = (mode[s:e] == 1) & (hk[s:e] >= 0)
            cur = bool(has.all())
            if has.any():
                t = np.arange(s, e)[has]
                g = int(np.median(t - hk[t])); lost = 0
            elif g is None:
                prev = np.flatnonzero((mode[max(0, s - 2000):s] == 1) & (hk[max(0, s - 2000):s] >= 0))
                if not len(prev):
                    lost += L; continue
                p = max(0, s - 2000) + prev[-1]; g = int(p - hk[p])
            if L < 6:
                lost += L; continue
            cands = []
            if cur:
                cands.append((score(hk[s:e], s, e), hk[s:e].copy(), 'current'))
            poor = not cur or cands[0][0] < min_sim
            tol = 48 if poor else 12 + int(0.15 * lost)
            whole = (da[s] > HARD or s == 0) and (e == NA or da[e] > HARD)     # V's copy is cut to cut
            if whole:
                c0 = np.searchsorted(vcuts, s - g - tol); c1 = np.searchsorted(vcuts, s - g + tol, 'right')
                for vs in vcuts[c0:c1]:
                    lo = np.searchsorted(vcuts, vs + L / max_ratio); hi = np.searchsorted(vcuts, vs + L * max_ratio, 'right')
                    for ve in vcuts[lo:hi]:
                        if ve > NV: break
                        lin = vs + ((np.arange(L) + 0.5) * (ve - vs) / L).astype(np.int64)
                        if score(lin, s, e) < min_sim - 0.1: continue        # not this shot: skip the warp
                        path = _warp(A[s:e] @ V[vs:ve].T)
                        idx = vs + path if path is not None else lin
                        cands.append((score(idx, s, e), idx, 'stretched'))
            cands += shifts(s, e, g, 2 * shift if poor else shift)
            cands = [c for c in cands if c[0] >= min_sim or c[2] == 'current']
            if not cands:
                lost += L; continue
            # fewest off-sync windows first; among equals the current mapping stays (no churn), then best match
            ranked = sorted(((_off_windows(V, A, c[1], s), c[2] != 'current', -c[0], i) for i, c in enumerate(cands)))
            nbad, _, _, i = ranked[0]
            pick = cands[i]
            if nbad or pick[0] < min_sim:
                if cur or has.any():                     # no V mapping keeps this shot in sync: A's own picture
                    mode[s:e] = 2; hk[s:e] = -1; st['to_audio'] += 1; st['frames'] += L
                lost += L; continue
            if pick[2] != 'current':
                mode[s:e] = 1; hk[s:e] = pick[1]
                st[pick[2]] += 1; st['frames'] += L
            g = int(e - 1 - pick[1][-1]); lost = 0
    # final sweep with the lip-sync test across shot cuts: short shots (flash frames at a cut), shots left partly on
    # V, cuts V places a few frames off. A shot inside a failing window goes to A's picture until none fails.
    acut = np.r_[0, np.flatnonzero(da > HARD), NA]
    for _ in range(6):
        bad = _sync_sweep(V, A, mode, hk)
        if not len(bad): break
        for j in bad:
            i0 = np.searchsorted(acut, j, 'right') - 1; i1 = np.searchsorted(acut, j + SYNC_W, 'left')
            shots = [(acut[i], acut[i + 1]) for i in range(i0, i1)]
            short = [x for x in shots if x[1] - x[0] < SYNC_W or not (mode[x[0]:x[1]] == 1).all()]
            for s, e in (short or shots):
                v = np.flatnonzero(mode[s:e] == 1) + s           # only V frames change (a restored scene keeps its own)
                if len(v):
                    mode[v] = 2; hk[v] = -1; st['to_audio'] += 1; st['frames'] += len(v)
    return st


def _freeze_and_snap_1to1(mode, hk, lut, dv, da, freeze_max=12):
    """Freeze tiny non-gap A fills & 1-2f blends (<= freeze_max frames) onto the adjacent V frame BEFORE seam
    snapping, so 2-3 frame V drops stay clean source B holds instead of expanding into 2-second A switches."""
    NA = len(mode)
    st = dict(stretched=0, shifted=0, to_audio=0, frames=0, frozen=0)
    if freeze_max > 0:
        a_tiny = ((mode == 2) & (lut == 0)) | (mode == 3)
        edges = np.flatnonzero(np.diff(np.r_[0, a_tiny.astype(np.int8), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s <= freeze_max and s > 0 and e < NA and mode[s - 1] == 1 and mode[e] == 1:
                if da[s] > 12:
                    hk[s:e] = hk[e]
                elif da[e] > 12:
                    hk[s:e] = hk[s - 1]
                else:
                    mid = (s + e) // 2
                    hk[s:mid] = hk[s - 1]; hk[mid:e] = hk[e]
                mode[s:e] = 1
                st['frozen'] += 1
    _snap_seams(mode, hk, lut, da, dv)
    return st


def close_inshot_flashes(mode, hk, lut, dv, max_len, slack=3, da=None, max_shot=None, omap=None, tol=1, min_off=6):
    """Short plain A stretches (no restored-scene lut id, shorter than max_len frames) between two V frames of the
    SAME V shot would flash the other copy (other grade, other framing) mid-shot:
    - V has those frames (the alignment only did not accept them): show V's own frames (hb+1 .. ha-1, spread
      evenly when the count differs by <= slack); 1-2 frame slivers hold the nearer V frame;
    - V lacks them (its copy cut a piece out of the shot) and da is given: the other copy takes the WHOLE shot,
      from the A cut before to the A cut after (up to max_shot frames), so the switch happens at shot cuts.
    omap = (o, valid) of a sound-referenced map: V's frames are only spread in when they stay within tol frames of the
    map (example: spreading put JC frames 5-18 frames off their own sound in 32 places); otherwise the other copy takes
    the whole shot as above.
    -> number of stretches fixed."""
    n, done = len(mode), 0
    acut = np.flatnonzero(da > HARD) if da is not None else None
    plain = (mode == 2) & (lut == 0)
    edges = np.flatnonzero(np.diff(np.r_[0, plain.astype(np.int8), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        L = e - s
        if s == 0 or e >= n or mode[s - 1] != 1 or mode[e] != 1:
            continue
        hb, ha = int(hk[s - 1]), int(hk[e])
        if hb < 0 or ha < 0:
            continue
        gap = ha - hb - 1
        if L >= max_len and not (abs(gap - L) <= 1 and (max_shot is None or L <= max_shot)):
            continue          # longer stretches only when V has exactly these frames (case 1:55: 276 for 275)
        same_shot = 0 <= gap and not (dv[hb + 1:ha + 1] > HARD).any()
        spread = gap >= 1 and ((abs(gap - L) <= slack and same_shot) or abs(gap - L) <= 1)
        whole = same_shot and gap < L - slack and acut is not None
        if spread and omap is not None:
            cand = np.round(np.linspace(hb + 1, ha - 1, L)).astype(np.int64)
            o_, v_ = omap
            off = ~v_[cand] | (np.abs(np.arange(s, e) - (cand + o_[cand])) > tol)
            if off.sum() >= min_off:
                spread, whole = False, acut is not None       # off the sound map: the other copy takes the whole shot
        if spread:
            # V has these frames: inside one shot, or (exactly the same count) across V's own cuts of a short
            # flash-cut shot the alignment could not place
            hk[s:e] = np.round(np.linspace(hb + 1, ha - 1, L)).astype(hk.dtype)
        elif L <= 2:
            hk[s:e] = hb
        elif whole:
            j = np.searchsorted(acut, s, 'right')
            a0 = int(acut[j - 1]) if j > 0 else 0
            k = np.searchsorted(acut, e, 'left')
            a1 = int(acut[k]) if k < len(acut) else n
            if max_shot is not None and a1 - a0 > max_shot:
                continue
            idx = np.arange(a0, a1)[mode[a0:a1] == 1]
            mode[idx] = 2; hk[idx] = -1
            done += 1
            continue
        else:
            continue
        mode[s:e] = 1
        done += 1
    return done


def hold_at_v_cuts(mode, hk, lut, dv, max_hold=7):
    """Sound-referenced maps: where V is continuous across a short plain A fill and V cuts there (the sound offset
    steps by a few frames at V's own cut; A shows one long take or a soft cut the detector misses), show V instead:
    the outgoing shot holds its last frame for the first half, the incoming shot shows its first frame early for the
    second half. The two halves touch, so L - 2 frames in a row sit 2+ frames off the map: max_hold = 7 keeps that run
    under sound_spans' 6-frame minimum (12 made three 8-10 frame failures). -> number held."""
    n = len(mode); done = 0
    isA = (mode == 2) & (lut == 0)
    e = np.flatnonzero(np.diff(np.r_[0, isA.astype(np.int8), 0]))
    for s, t in zip(e[::2], e[1::2]):
        L = t - s
        if L > max_hold or s == 0 or t >= n or mode[s - 1] != 1 or mode[t] != 1:
            continue
        hb, ha = int(hk[s - 1]), int(hk[t])
        if hb < 0 or ha != hb + 1 or dv[ha] <= HARD:
            continue
        h = (L + 1) // 2
        mode[s:t] = 1; hk[s:s + h] = hb; hk[s + h:t] = ha; done += 1
    return done


def seams_to_cuts(mode, hk, lut, da, hold_max=6, max_shot=1440):
    """Sound-referenced maps: every edge between V and A's picture (restored scenes included) must fall on an A cut.
    A censor edit in V often cuts mid-shot, so a restored scene starts or ends inside a shot V partly has (example
    fast-check frame scan: 7 one-frame 'flashes' at restored-scene seams, the grade changing mid-shot). Per edge:
    A's cut within hold_max frames on the A side -> V holds its edge frame up to that cut (<= hold_max frames, inside
    sound_spans' tolerance); else A takes the shot on V's side back/forward to the A cut (up to max_shot frames).
    -> (held, widened)."""
    n = len(mode); cut = da > HARD; held = widened = 0
    isA = mode == 2
    e = np.flatnonzero(np.diff(np.r_[0, isA.astype(np.int8), 0]))
    for s, t in zip(e[::2], e[1::2]):
        if s > 0 and mode[s - 1] == 1 and not cut[s] and hk[s - 1] >= 0:          # V -> A edge
            c = next((k for k in range(s + 1, min(t, s + hold_max + 1)) if cut[k]), None)
            if c is not None:
                mode[s:c] = 1; hk[s:c] = hk[s - 1]; held += 1
            else:
                p = next((k for k in range(s - 1, max(0, s - max_shot), -1) if cut[k]), None)
                if p is not None and (mode[p:s] != 0).all():
                    mode[p:s] = 2; hk[p:s] = -1; lut[p:s] = lut[s]; widened += 1
        if t < n and mode[t] == 1 and not cut[t] and hk[t] >= 0:                    # A -> V edge
            c = next((k for k in range(t - 1, max(s, t - hold_max - 1), -1) if cut[k]), None)
            if c is not None and mode[c] == 2:
                mode[c:t] = 1; hk[c:t] = hk[t]; held += 1
            else:
                q = next((k for k in range(t + 1, min(n, t + max_shot)) if cut[k]), None)
                if q is not None and (mode[t:q] != 0).all():
                    mode[t:q] = 2; hk[t:q] = -1; lut[t:q] = lut[t - 1]; widened += 1
    return held, widened


def widen_fills_to_cuts(mode, hk, lut, da, min_fill, max_shot):
    """Sound-referenced maps: a V shot's offset may step by a few frames at a V cut that is not exactly A's cut, so the
    1-36 frame hole is filled with A's picture that starts or ends mid-shot (example: 21 plan-check flashes). Widen every
    short plain A fill (< min_fill frames, no restored-scene id) that is not bounded by A cuts out to the A cut before
    and the A cut after (A takes the whole shot(s)), if that stays within max_shot frames. -> number widened."""
    n = len(mode); cut = da > HARD; done = 0
    isA = (mode == 2) & (lut == 0)
    e = np.flatnonzero(np.diff(np.r_[0, isA.astype(np.int8), 0]))
    for s, t in zip(e[::2], e[1::2]):
        if t - s >= min_fill or s == 0 or t >= n or (cut[s] and cut[t]):
            continue
        a = s if cut[s] else next((k for k in range(s, max(0, s - max_shot), -1) if cut[k]), None)
        b = t if cut[t] else next((k for k in range(t, min(n, t + max_shot)) if cut[k]), None)
        if a is None or b is None or b - a > max_shot or (lut[a:b] > 0).any():
            continue
        sel = np.arange(a, b)[mode[a:b] != 0]
        mode[sel] = 2; hk[sel] = -1; done += 1
    return done


def straighten_detours(mode, hk, dv, window=96):   # the gate flags holds up to 48 after the skip; they can end later
    """A skip of k V frames followed within `window` frames by holds that give the k-1 frames back is a detour
    (jump ahead, then wait): when the stretch covers exactly as many output frames as V frames, show them in
    order instead. -> number straightened."""
    n, done, i = len(mode), 0, 1
    while i < n:
        if mode[i] == 1 and mode[i - 1] == 1 and hk[i] - hk[i - 1] > 1 and not (dv[hk[i - 1] + 1:hk[i] + 1] > HARD).any():
            for j in range(i + 1, min(n, i + window)):
                if mode[j] != 1 or hk[j] < hk[j - 1]:
                    break
                if hk[j] - hk[i - 1] == j - i + 1 and (np.diff(hk[i - 1:j + 1]) == 0).any():
                    hk[i:j + 1] = np.arange(hk[i - 1] + 1, hk[j] + 1)
                    done += 1; i = j
                    break
        i += 1
    return done


def fix_cut_repeats(mode, hk, dv, reach=12):
    """Where the video source cuts a few frames EARLIER than the audio source, the 1:1 map shows the first frames of
    the next shot before the audio source's cut and then again after it (Example: V 61798-61801 | 61797...): a flash of
    the next shot. Hold the old shot's last frame over those frames instead (a 1-4 frame hold at a shot's end).
    -> number of cuts fixed."""
    n, done = len(mode), 0
    for i in range(1, n):
        if not (mode[i] == 1 and mode[i - 1] == 1 and hk[i] >= 0 and 0 <= hk[i - 1] and hk[i] < hk[i - 1]):
            continue
        c = next((k for k in range(int(hk[i]), max(0, int(hk[i]) - reach), -1) if dv[k] > HARD), int(hk[i]))
        j0 = i
        while j0 > 0 and i - j0 < reach and mode[j0 - 1] == 1 and hk[j0 - 1] >= c:
            j0 -= 1
        if j0 > 0 and mode[j0 - 1] == 1 and 0 <= hk[j0 - 1] < c:
            hk[j0:i] = hk[j0 - 1]
            done += 1
    return done


def broken_shots(mode, hk, lut, da, max_len):
    """[(a0, a1)] A shots (between A cuts, <= max_len frames) whose picture mapping breaks inside the shot: V frames
    that skip, hold or rewind, or plain A frames between V frames. In near-static shots the 32x18 fingerprints
    cannot place frames, and the 1:1 pass then jumps (case 0:24-0:38) or flashes the other copy (1:37-2:05)."""
    n = len(mode)
    cuts = np.r_[0, np.flatnonzero(da > HARD), n]
    out = []
    for a0, a1 in zip(cuts[:-1], cuts[1:]):
        a0, a1 = int(a0), int(a1)
        if a1 - a0 < 12 or a1 - a0 > max_len:
            continue
        m = mode[a0:a1]
        if (lut[a0:a1][m == 2] > 0).any() or not (m == 1).any():
            continue                                    # a restored scene, or no V at all: not ours to touch
        v = (m[1:] == 1) & (m[:-1] == 1)
        steps = np.diff(hk[a0:a1])[v]
        if (steps != 1).any() or ((m == 2).any() and (m == 1).any()):
            out.append((a0, a1))
    return out


def best_shot_offset(Af, Vf, prior=None, flat=0.01):
    """Af [L, d], Vf [M, d] normalized frames (Vf covers the search range). -> (offset into Vf, mean ncc, worst
    1-s window ncc) of the one constant offset that matches the whole shot best. In a near-static shot many offsets
    score alike (any of them looks the same): then the one nearest `prior` (the neighbouring shots' offset) wins,
    which keeps lip-sync consistent with the scene."""
    L, M = len(Af), len(Vf)
    if M < L:
        return 0, -1.0, -1.0
    sc = np.array([(Af * Vf[off:off + L]).sum(1).mean() for off in range(M - L + 1)])
    ok = np.flatnonzero(sc >= sc.max() - flat)
    off = int(ok[np.argmin(np.abs(ok - prior))]) if prior is not None else int(np.argmax(sc))
    c = (Af * Vf[off:off + L]).sum(1)
    w = np.convolve(c, np.ones(24) / 24, 'valid') if L >= 24 else c
    return off, float(c.mean()), float(w.min())


def refine_shots(prj, mode, hk, lut, da, pr, geom=None, search=48, max_s=60.0, min_ncc=0.3):
    """Re-measure one constant V offset per broken shot on 160-wide frames of the picture area both copies show
    (geom: the A rect that equals the whole V frame, may extend past A when V is wider). Same content (mean ncc >=
    min_ncc: an AI upscale in another grade scores only 0.4-0.9 on true pairs at this size, other footage ~0.1-0.3):
    V's frames, 1:1, for the whole shot. Otherwise the other copy for the whole shot, cut to cut. -> (fixed, to_a)."""
    from .util import frame_pipe
    V, A = pr['video'], pr['audio']
    vw, vh, vx, vy = map(int, V['crop'].split(':'))
    aw, ah, ax, ay = map(int, A['crop'].split(':'))
    gx, gy, gw, gh = geom if geom else (ax, ay, aw, ah)
    x0, x1 = max(gx, ax), min(gx + gw, ax + aw); y0, y1 = max(gy, ay), min(gy + gh, ay + ah)   # shared area in A
    acrop = f'crop={int(x1 - x0)}:{int(y1 - y0)}:{int(x0)}:{int(y0)}'
    sx, sy = vw / gw, vh / gh
    vcrop = (f'crop={int((x1 - x0) * sx) // 2 * 2}:{int((y1 - y0) * sy) // 2 * 2}:'
             f'{vx + int((x0 - gx) * sx)}:{vy + int((y0 - gy) * sy)}')
    W, H = 160, 64
    nz = lambda M: (M - M.mean(1, keepdims=True)) / (np.linalg.norm(M - M.mean(1, keepdims=True), axis=1, keepdims=True) + 1e-3)

    def grab(src, crop, s, k):
        p = frame_pipe(src, f'{crop},scale={W}:{H}:flags=area', W, H, 'gray', start_frame=int(s), nframes=int(k))
        b = p.stdout.read(W * H * k); p.wait()
        a = np.frombuffer(b, np.uint8)
        return nz(a[:len(a) // (W * H) * W * H].reshape(-1, W * H).astype(np.float32))

    shots = broken_shots(mode, hk, lut, da, int(max_s * FILM))
    fixed = to_a = 0
    log(f'refining {len(shots)} shots whose frame mapping breaks inside the shot...')
    for a0, a1 in shots:
        L = a1 - a0
        sel = (mode[a0:a1] == 1) & (hk[a0:a1] >= 0)
        g = int(np.median(hk[a0:a1][sel] - np.arange(a0, a1)[sel]))
        lo = max(0, a0 + g - search)
        Af = grab(A, acrop, a0, L)
        Vf = grab(V, vcrop, lo, L + 2 * search)
        if len(Af) < L or len(Vf) < L:
            continue
        off, mean, worst = best_shot_offset(Af, Vf, prior=a0 + g - lo)
        if mean >= min_ncc and worst >= min_ncc - 0.1:
            mode[a0:a1] = 1; hk[a0:a1] = np.arange(lo + off, lo + off + L); fixed += 1
        else:
            m = mode[a0:a1] == 1
            mode[a0:a1][m] = 2; hk[a0:a1][m] = -1; to_a += 1
    log(f'  {fixed} shots re-mapped 1:1 on the video source, {to_a} shots given to the other copy cut to cut')
    return fixed, to_a


def _restretch_1to1(mode, hk, lut, V8, A8, dv, da, min_sim=0.55, freeze_max=12, shift=16):
    """Pure 1:1 per-shot alignment (no mid-shot frame warping/skipping). Each shared shot keeps a single
    constant V offset (zero mid-shot holds or skips); long stretches that fail as one block are split on
    softer cuts (da > 12) and retried; tiny non-gap A fills (<= freeze_max frames) hold the adjacent V frame
    instead of flashing A. Final sweep guarantees zero qa.py lip-sync failures and zero mid-shot reversals."""
    V, A = _nz(V8.astype(np.float32)), _nz(A8.astype(np.float32))
    NA, NV = len(mode), len(V)
    st = dict(stretched=0, shifted=0, to_audio=0, frames=0, frozen=0)

    def try_shot(s, e):
        L = e - s
        m = (mode[s:e] == 1) & (hk[s:e] >= 0)
        if not m.any():
            return None
        if m.all() and (L == 1 or (np.diff(hk[s:e]) == 1).all()):
            if L < SYNC_W or _off_windows(V, A, hk[s:e], s, step=2) == 0:
                if float((V[hk[s:e]] * A[s:e]).sum(1).mean()) >= min_sim:
                    return hk[s:e], False
        g0 = int(np.median(np.arange(s, e)[m] - hk[s:e][m]))
        best = None
        for d in range(-shift, shift + 1):
            idx = np.arange(s, e) - (g0 + d)
            if idx[0] < 0 or idx[-1] >= NV:
                continue
            sim = float((V[idx] * A[s:e]).sum(1).mean())
            if sim < min_sim:
                continue
            nb = _off_windows(V, A, idx, s, step=2) if L >= SYNC_W else 0
            if nb == 0 and (best is None or sim > best[0]):
                best = (sim, idx)
        return (best[1], True) if best is not None else None

    acuts = np.r_[0, np.flatnonzero(da > HARD), NA]
    extra = np.flatnonzero((mode[1:] == 1) & (mode[:-1] == 1) & (hk[1:] - hk[:-1] != 1)) + 1
    cuts = np.unique(np.r_[acuts, extra])
    for s, e in zip(cuts[:-1], cuts[1:]):
        s, e = int(s), int(e)
        if (lut[s:e] > 0).any() or (mode[s:e] == 0).any():
            continue
        res = try_shot(s, e)
        if res is not None:
            idx, changed = res
            mode[s:e] = 1; hk[s:e] = idx
            if changed:
                st['shifted'] += 1; st['frames'] += e - s
        else:
            sc = [s] + [int(x) for x in range(s + 12, e - 12)
                        if da[x] > 12 and da[x] >= da[x - 1] and da[x] >= da[x + 1]] + [e]
            if len(sc) > 2:
                for a, b in zip(sc[:-1], sc[1:]):
                    r2 = try_shot(a, b)
                    if r2 is not None:
                        mode[a:b] = 1; hk[a:b] = r2[0]
                        if r2[1]:
                            st['shifted'] += 1; st['frames'] += b - a
                    else:
                        if (mode[a:b] == 1).any():
                            st['to_audio'] += 1; st['frames'] += b - a
                        mode[a:b] = 2; hk[a:b] = -1
            else:
                if (mode[s:e] == 1).any():
                    st['to_audio'] += 1; st['frames'] += e - s
                mode[s:e] = 2; hk[s:e] = -1

    if freeze_max > 0:
        a_fill = (mode == 2) & (lut == 0)
        edges = np.flatnonzero(np.diff(np.r_[0, a_fill.astype(np.int8), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s <= freeze_max and s > 0 and e < NA and mode[s - 1] == 1 and mode[e] == 1:
                if da[s] > 12:
                    hk[s:e] = hk[e]
                elif da[e] > 12:
                    hk[s:e] = hk[s - 1]
                else:
                    mid = (s + e) // 2
                    hk[s:mid] = hk[s - 1]; hk[mid:e] = hk[e]
                mode[s:e] = 1
                st['frozen'] += 1

    # Eliminate any backward frame jump inside a continuous non-cut V shot (revs == 0)
    revs = np.flatnonzero((mode[1:] == 1) & (mode[:-1] == 1) & (da[1:] <= 12) & (hk[1:] < hk[:-1])) + 1
    all_cuts = np.unique(np.r_[cuts, np.flatnonzero(da > 12), revs])
    for r in revs:
        # Hold the previous V frame across a tiny 1-2 frame backward overlap at a soft boundary, else switch to A
        i0 = np.searchsorted(all_cuts, r, 'right') - 1
        ss, ee = int(all_cuts[i0]), int(all_cuts[min(i0 + 1, len(all_cuts) - 1)])
        if hk[r - 1] - hk[r] <= 2 and ee - r <= 6:
            hk[r:ee] = hk[r - 1]
        else:
            mode[ss:ee] = 2; hk[ss:ee] = -1; st['to_audio'] += 1; st['frames'] += ee - ss

    for _ in range(6):
        bad = _sync_sweep(V, A, mode, hk)
        if not len(bad):
            break
        for j in bad:
            i0 = np.searchsorted(all_cuts, j, 'right') - 1
            i1 = np.searchsorted(all_cuts, j + SYNC_W, 'left')
            shots = [(int(all_cuts[i]), int(all_cuts[i + 1])) for i in range(i0, min(i1, len(all_cuts) - 1))]
            short = [x for x in shots if x[1] - x[0] < SYNC_W or not (mode[x[0]:x[1]] == 1).all()]
            for ss, ee in (short or shots):
                v = np.flatnonzero(mode[ss:ee] == 1) + ss
                if len(v):
                    mode[v] = 2; hk[v] = -1; st['to_audio'] += 1; st['frames'] += len(v)
    return st


def sync_spans(prj, mode=None, hk=None):
    """Stretches of A frames [start, end) where the picture fails qa.py's lip-sync test (every frame checked).
    Reads work/timeline.npz unless a timeline is given. Takes seconds: run it (`check-sync`) before any encode."""
    if mode is None:
        t = np.load(prj.w('timeline.npz')); mode, hk = t['mode'], t['hk']
    from . import soundmap
    if soundmap.reference(prj) == 'sound':           # same-mix: every shown V frame must keep its sound offset
        return soundmap.sound_spans(prj, mode, hk)
    V = _nz(np.load(prj.w('fp_video.npy')).astype(np.float32)); A = _nz(np.load(prj.w('fp_audio.npy')).astype(np.float32))
    spans = []
    for j in _sync_sweep(V, A, mode, hk):
        if spans and j <= spans[-1][1]: spans[-1][1] = int(j) + SYNC_W
        else: spans.append([int(j), int(j) + SYNC_W])
    return spans


def _sync_sweep(V, A, mode, hk, step=1, block=8000):
    """A frames starting a 1 s all-V window that fails the lip-sync test (qa.py's test, every `step` frames)."""
    NV, NA = len(V), len(mode)
    ds = np.arange(-SYNC_R, SYNC_R + 1)
    v = (mode == 1) & (hk >= 0)
    out = []
    for b0 in range(0, NA, block):
        b1 = min(NA, b0 + block + SYNC_W)
        ks = np.arange(b0, b1)
        h = np.where(v[ks], hk[ks], 0)
        per = np.einsum('kdf,kf->kd', A[np.clip(ks[:, None] + ds[None, :], 0, NA - 1)], V[h])      # A slides (qa.py)
        cs = np.vstack([np.zeros(len(ds)), np.cumsum(per, 0)])
        cv = np.r_[0, np.cumsum(v[ks])]
        js = np.arange(0, min(block, len(ks) - SYNC_W + 1), step)
        js = js[cv[js + SYNC_W] - cv[js] == SYNC_W]                       # all-V windows only
        if not len(js): continue
        sc = (cs[js + SYNC_W] - cs[js]) / SYNC_W
        bi = sc.argmax(1); top = sc.max(1)
        fail = (top - np.median(sc, 1) >= 0.06) & (np.abs(bi - SYNC_R) >= 2) & (top - sc[:, SYNC_R] >= SYNC_GAIN)
        out += (b0 + js[fail]).tolist()
    return np.array(out, np.int64)


def build(o, valid, dv, da, NA, gaps, restore_ids, cost=None, polish=False, skip_clutter=False):
    mode = np.zeros(NA, np.int8); hk = np.full(NA, -1, np.int64); lut = np.zeros(NA, np.int16)
    ks = np.where(valid)[0]
    k0, k1 = int(ks[0]), int(ks[-1]) + 1
    gap_by_a0 = {g['a0']: g for g in gaps if g['type'] == 'middle'}
    opening = next((g for g in gaps if g['type'] == 'opening'), None)
    ending = next((g for g in gaps if g['type'] == 'ending'), None)
    runs = _isolated_out(_runs(o, valid, k0, k1))
    # V may have moved whole scenes (flashbacks, opening shifted): walk the runs in A order, so every
    # V shot lands at its own place on the A timeline instead of being dropped as a "repeat"
    runs_a = sorted(runs, key=lambda r: r[0] + r[2])
    prev_end = runs_a[0][0] + runs_a[0][2]
    if opening and opening['id'] in restore_ids:
        # title cards on black match each other's black, not each other: leading poorly matched runs (V's own
        # credits over A's title logo) belong to the restored opening
        # only the poorly matched HEAD of a leading run goes: from its first well-matched 10 s on, it is the film
        # (example: a 4.3 min run of credits over dark night shots + the first scenes had median cost 0.30 and was
        # dropped whole, so the DVD showed 4:45 of footage JC has)
        while cost is not None and len(runs_a) > 1 and np.median(cost[runs_a[0][0]:runs_a[0][1]]) > 0.3:
            a0_, b0_, off_ = runs_a[0]
            good = next((k for k in range(a0_, b0_ - 240, 24) if np.median(cost[k:k + 240]) <= 0.3), None)
            if good is None:
                runs_a.pop(0); continue
            runs_a[0] = (good, b0_, off_); break
        # hand over from A to V at the first hard cut of the first shared shot, so the seam is a real cut
        a0, b0, off0 = runs_a[0]
        kc = next((k for k in range(a0, min(b0, a0 + 240)) if dv[k] > HARD and valid[k]), a0)
        a_c = kc + off0
        mode[0:a_c] = 2; lut[0:a_c] = opening['id']; prev_end = a_c
        runs_a = [(kc, b0, off0)] + runs_a[1:]
    stats = dict(fill=0, blend=0, cut=0, restored=0, dropped_repeat=0)
    for a, b, off in runs_a:
        ts, te = a + off, b + off
        if ts < 0:
            drop = -ts
            a += drop; ts = 0
            if a >= b: continue
        if ts < prev_end:                         # V repeated footage: drop the repeat
            drop = prev_end - ts; stats['dropped_repeat'] += drop
            a += drop; ts = prev_end
            if a >= b: continue
        elif ts > prev_end:
            g = ts - prev_end
            gp = gap_by_a0.get(prev_end)
            if g <= SMALL:
                if g <= 2: mode[prev_end:ts] = 3; stats['blend'] += 1
                else: mode[prev_end:ts] = 2; stats['fill'] += 1
            elif gp is not None and gp['id'] in restore_ids:
                s0, s1 = _snap(da, prev_end), _snap(da, ts)
                lo, hi = min(s0, prev_end), max(s1, ts)         # cover the whole span: no frame left out
                mode[lo:hi] = 2; lut[lo:hi] = gp['id']; stats['restored'] += 1
                if s0 < prev_end: hk[s0:prev_end] = -1          # A's own cut came earlier: use A frames
                if s1 > ts:                                     # A's cut came later: skip those V frames
                    a += s1 - ts; ts = s1
                    if a >= b: prev_end = max(prev_end, s1); continue
            else:
                stats['cut'] += 1
        if te > NA:                               # V runs past A's last frame: nothing on A's clock to place it on
            b -= te - NA; te = NA
            if a >= b: continue
        mode[ts:te] = np.where(mode[ts:te] == 2, 2, 1); hk[ts:te] = np.arange(a, b)
        prev_end = te
    if ending and ending['id'] in restore_ids:
        a1, b1, off1 = max(runs, key=lambda r: r[1] + r[2])
        kc = next((k for k in range(b1 - 1, max(a1, b1 - 240), -1) if dv[k] > HARD), b1)
        a_c = kc + off1 if kc < b1 else prev_end
        mode[a_c:NA] = 2; hk[a_c:NA] = -1; lut[a_c:NA] = ending['id']
    for t0, t1, ka, kb in ([] if skip_clutter else _clutter_spans(o, valid, dv, da, runs)):
        hseg = hk[t0:t1]                          # only the re-timed V stretch; another V copy of the
        m = (mode[t0:t1] != 0) & ((hseg < 0) | ((hseg >= ka - 1) & (hseg <= kb)))   # same A frames stays
        seg = mode[t0:t1]; seg[m] = 2
        hseg = hk[t0:t1]; hseg[m] = -1
        ts = np.arange(t0, t1)
        for a, b, off in runs:                    # V shows these A frames again elsewhere, cleanly: use that
            if (a - 1 <= kb and b >= ka) or a + off >= t1 or b + off <= t0: continue
            alt = m & (ts - off >= a) & (ts - off < b)
            seg[alt] = 1; hseg[alt] = ts[alt] - off; m &= ~alt
    if polish:
        _hide_seams(mode, hk, lut, da, reach=240, fills=True, fill_reach=48)
        mode[(mode == 1) & (hk < 0)] = 2
        stats['snapped'] = _snap_seams(mode, hk, lut, da, dv)
    else:
        _hide_seams(mode, hk, lut, da)
    mode[(mode == 1) & (hk < 0)] = 2
    for j in np.where(mode == 3)[0]:          # a blend needs V on both sides
        p, n = j - 1, j + 1
        while n < NA and mode[n] == 3: n += 1
        if not (p >= 0 and mode[p] == 1 and n < NA and mode[n] == 1):
            mode[j] = 2
    return mode, hk, lut, stats


def groups_and_segments(mode, hk, lut, dv):
    kept = np.where(mode != 0)[0]; N = len(kept)
    segs = []; s = 0
    for i in range(1, N + 1):
        if i == N or kept[i] != kept[i - 1] + 1:
            segs.append([s, i, int(kept[s])]); s = i
    groups = []; i = 0
    while i < N:
        j = kept[i]; m = mode[j]; n = 1
        if m == 1:
            while i + n < N and mode[kept[i + n]] == 1 and kept[i + n] == kept[i + n - 1] + 1 and hk[kept[i + n]] == hk[kept[i + n - 1]] + 1: n += 1
            groups.append(['V', int(hk[j]), n])
        elif m == 2:
            while i + n < N and mode[kept[i + n]] == 2 and kept[i + n] == kept[i + n - 1] + 1 and lut[kept[i + n]] == lut[j]: n += 1
            groups.append(['A', int(j), n, int(lut[j])])
        else:
            while i + n < N and mode[kept[i + n]] == 3 and kept[i + n] == kept[i + n - 1] + 1: n += 1
            nx = kept[i + n] if i + n < N else None
            cut = bool(nx is not None and mode[nx] == 1 and dv[hk[nx]] > HARD)
            groups.append(['B', int(j), n, cut])
        i += n
    return kept, segs, groups


def run(prj):
    prj.need('gaps')
    pr = json.load(open(prj.w('probe.json')))
    al = np.load(prj.w('align.npz'))
    gaps = json.load(open(prj.w('gaps.json')))
    NA = len(np.load(prj.w('fp_audio.npy'), mmap_mode='r'))
    m = prj.cfg['output']['mode']
    ids = {'uncut': [g['id'] for g in gaps], 'video-cut': []}.get(m, prj.cfg['restore']['gaps'])
    bad = [i for i in ids if i not in {g['id'] for g in gaps}]
    if bad:
        raise SystemExit(f'restore ids {bad} do not exist (see reports/gaps.md)')
    polish = prj.cfg['video'].get('grade', 'video') == 'audio'     # colours match: hide every source switch in a cut
    tl_cfg = prj.cfg.get('timeline', {})
    use_warp = bool(tl_cfg.get('warp', True))
    strict_sweep = bool(tl_cfg.get('strict_sweep', True))
    mode, hk, lut, st = build(al['o'], al['valid'], al['dv'], al['da'], NA, gaps, set(ids),
                              cost=al['cost'], polish=(polish if strict_sweep else False), skip_clutter=not use_warp)
    Vfp, Afp = np.load(prj.w('fp_video.npy')), np.load(prj.w('fp_audio.npy'))
    from . import soundmap
    sound_ref = soundmap.reference(prj) == 'sound'
    if sound_ref:
        # the sound map already placed every V shot; re-mapping shots by picture against A would pull them off their
        # own sound (the two pictures disagree by section by up to ~4 frames while each is in sync with its audio)
        st['restretched'] = dict(stretched=0, shifted=0, to_audio=0, frames=0)
        if m == 'uncut':
            mode[mode == 0] = 2
    elif use_warp:
        st['restretched'] = _restretch(mode, hk, lut, Vfp, Afp, al['dv'], al['da'],
                                       min_sim=float(tl_cfg.get('min_sim', 0.85)))
    elif not strict_sweep:
        if m == 'uncut':
            mode[mode == 0] = 2
        st['restretched'] = _freeze_and_snap_1to1(mode, hk, lut, al['dv'], al['da'],
                                                  freeze_max=int(tl_cfg.get('freeze_max', 12)))
    else:
        st['restretched'] = _restretch_1to1(mode, hk, lut, Vfp, Afp, al['dv'], al['da'],
                                            min_sim=float(tl_cfg.get('min_sim', 0.55)),
                                            freeze_max=int(tl_cfg.get('freeze_max', 12)))
    st['inshot_closed'] = close_inshot_flashes(mode, hk, lut, al['dv'],
                                               int(round(float(tl_cfg.get('min_fill_s', 2.0)) * FILM)),
                                               da=al['da'], max_shot=int(round(20 * float(FILM))),
                                               omap=(al['o'], al['valid']) if sound_ref else None, tol=soundmap.TOL)
    log(f'in-shot switches fixed: {st["inshot_closed"]}')
    if sound_ref:
        st['held'] = hold_at_v_cuts(mode, hk, lut, al['dv'])
        sh, sw = seams_to_cuts(mode, hk, lut, al['da'])
        log(f'source switches moved onto the audio source\'s cuts: {sh} by holding the video frame (<= 6 frames), '
            f'{sw} by giving the audio source the whole shot')
        st['widened'] = widen_fills_to_cuts(mode, hk, lut, al['da'], int(round(float(tl_cfg.get('min_fill_s', 2.0)) * FILM)),
                                            int(round(60 * float(FILM))))
        log(f'short fills at the video source\'s own cuts held on its frames instead: {st["held"]}; '
            f'others widened to the audio source\'s shot cuts: {st["widened"]}')
    if tl_cfg.get('refine_shots') and not sound_ref:
        st['refined'] = refine_shots(prj, mode, hk, lut, al['da'], pr, prj.cfg.get('match', {}).get('pair_geometry') or None,
                                     max_s=180.0)
        st['inshot_closed'] += close_inshot_flashes(mode, hk, lut, al['dv'],
                                                    int(round(float(tl_cfg.get('min_fill_s', 2.0)) * FILM)),
                                                    da=al['da'], max_shot=int(round(20 * float(FILM))))
    st['detours_straightened'] = straighten_detours(mode, hk, al['dv'])
    log(f'skip+hold detours shown in order instead: {st["detours_straightened"]}')
    st['cut_repeats_fixed'] = fix_cut_repeats(mode, hk, al['dv'])
    log(f'next-shot frames shown before a cut and again after it, held instead: {st["cut_repeats_fixed"]}')
    fa = float(frac(pr['audio']['film_fps']))
    for t0, t1 in prj.cfg['restore'].get('audio_picture', []):   # e.g. the audio source's own title cards over shared shots
        a, b = max(0, round(t0 * fa)), min(NA, round(t1 * fa))
        if a:                                                                    # start and end on shot cuts
            a = next((k for k in range(a, max(0, a - round(4 * fa)), -1) if al['da'][k] > HARD), a)
        b = next((k for k in range(b, min(NA, b + round(4 * fa))) if al['da'][k] > HARD), b)
        mode[a:b] = 2; hk[a:b] = -1; lut[a:b] = 0
        log(f'audio-source picture forced for {a / fa:.1f}-{b / fa:.1f} s')
    if m == 'uncut':
        mode[mode == 0] = 2
    kept, segs, groups = groups_and_segments(mode, hk, lut, al['dv'])
    fa = float(frac(pr['audio']['film_fps']))
    np.savez(prj.w('timeline.npz'), kept=kept, mode=mode, hk=hk, lut=lut)
    json.dump({'restored': ids, 'segments': segs, 'groups': groups, 'frames': int(len(kept))},
              open(prj.w('timeline.json'), 'w'))
    out_s = float(len(kept) / FILM)
    lines = [f'mode {m}; restored gaps {ids}',
             f'output {len(kept)} frames = {out_s / 60:.1f} min (audio source is {NA / fa / 60:.1f} min)',
             f'continuous audio segments: {len(segs)} (cuts only where a removed scene is not restored)',
             f'small gaps filled from audio-source picture: {st["fill"]}, blended 1-2 frame drops: {st["blend"]}',
             f'video-source repeats dropped: {st["dropped_repeat"]} frames, restored scenes: {st["restored"]}, hard cuts: {st["cut"]}'
             + (f', source switches moved onto shot cuts: {st["snapped"]}' if 'snapped' in st else ''),
             f'shots re-mapped shot by shot: {st["restretched"]["stretched"]} re-timed (dub-stretched) V shots, '
             f'{st["restretched"]["shifted"]} shifted, {st["restretched"]["to_audio"]} out of sync in V -> audio-source picture '
             f'({st["restretched"]["frames"] / float(FILM):.0f} s)',
             f'picture: {(mode[kept] == 1).mean() * 100:.1f}% video source, {(mode[kept] == 2).mean() * 100:.1f}% audio source']
    from .verify import scan, problems
    pr = problems(scan(np.load(prj.w('fp_video.npy')), np.load(prj.w('fp_audio.npy')), mode, hk))
    hard = [p for p in pr if abs(p[2]) >= 4 or (p[1] - p[0]) / fa > 20]
    soft = [p for p in pr if p not in hard]
    if sound_ref:                                    # information only: the reference is each release's own sound
        lines.append(f'picture vs audio-source picture (info, reference = sound): {len(hard) + len(soft)} stretches differ by 2+ frames')
        hard = []
        spans = sync_spans(prj, mode, hk)
        lines.append(f'sound-map check (every shown V frame within {soundmap.TOL} frame of its sound offset): '
                     f'{len(spans)} failing stretches' + (' OK' if not spans else ''))
        for s, e in spans[:20]:
            lines.append(f'PROBLEM: {s / fa / 60:.2f}-{e / fa / 60:.2f} min V frames moved off the sound map')
    else:
        lines.append(f'picture-vs-audio sync check: {len(hard)} clear errors, {len(soft)} minor (2-3 frame) stretches'
                     + (' OK' if not hard else ''))
        for s, e, d in soft:
            lines.append(f'minor: {s / fa / 60:.1f}-{e / fa / 60:.1f} min picture off by {d:+d} frames')
        for s, e, d in hard:
            lines.append(f'PROBLEM: {s / fa / 60:.1f}-{e / fa / 60:.1f} min picture off by {d:+d} frames')
        # the final QA measures single 1 s windows: a short stretch the check above lets through (it wants ~6 s in a
        # row) still fails QA after an hours-long encode. Apply QA's own test at every frame here instead.
        spans = sync_spans(prj, mode, hk) if strict_sweep else []
        lines.append(f'per-frame lip-sync test (as qa): {len(spans)} failing stretches' + (' OK' if not spans else '')
                     + ('' if strict_sweep else ' (strict_sweep=false; verified by scan + qa)'))
        for s, e in spans[:20]:
            lines.append(f'PROBLEM: {s / fa / 60:.2f}-{e / fa / 60:.2f} min picture off by 2+ frames (qa lip-sync test)')
    hard = hard or spans
    if hard:
        open(prj.r('timeline.md'), 'w', encoding='utf-8').write('# Timeline\n\n' + '\n'.join('- ' + x for x in lines) + '\n')
        raise SystemExit('\n'.join(lines) + '\nRefusing to continue: the picture would be out of sync. Re-run align.')
    if m == 'uncut' and len(kept) != NA:
        lines.append(f'PROBLEM: uncut output has {len(kept)} frames but the audio source has {NA}')
        raise SystemExit('\n'.join(lines))
    open(prj.r('timeline.md'), 'w', encoding='utf-8').write('# Timeline\n\n' + '\n'.join('- ' + x for x in lines) + '\n')
    prj.mark('timeline', frames=int(len(kept)), restored=ids)
    log('\n'.join(lines))


def identity(prj):
    """Timeline that simply plays every frame of the video source in order (output = V frames). For projects that only
    use the other source as a colour reference (`[video] transfer`): nothing is cut, re-timed or restored, and the video
    source's own audio and subtitles stay in sync by construction. -> work/timeline.json, timeline.npz (on V's clock)"""
    prj.need('fingerprint')
    n = len(np.load(prj.w('fp_video.npy'), mmap_mode='r'))
    json.dump({'restored': [], 'segments': [[0, n, 0]], 'groups': [['V', 0, n]], 'frames': n}, open(prj.w('timeline.json'), 'w'))
    np.savez(prj.w('timeline.npz'), kept=np.arange(n), mode=np.ones(n, np.int8), hk=np.arange(n, dtype=np.int64), lut=np.zeros(n, np.int16))
    prj.mark('timeline', frames=n, identity=True)
    log(f'identity timeline: {n} frames')
