"""Stage 6: make audio-source (A) footage look like video-source (V) footage.

Fits, from matched frame pairs:
  geometry: which rectangle of the A frame corresponds to V's active picture (crop + non-uniform scale)
  colour:   a 3D LUT (robust 3x3 matrix + per-channel curves); a local one per restored region
            when it beats the global one on held-out frames.
-> work/match.json, work/lut_<id>.cube
"""
import json, os, random
import numpy as np
from .util import frame_pipe, frame_size, read_exact, log, frac, FILM

PW, PH = 480, 224         # V active picture is compared at this size
FILM_F = float(FILM)


def matrix_of(src):
    cs = (src['color'] or {}).get('color_space') or ''
    if cs in ('bt709',): return 'bt709'
    if cs in ('smpte170m', 'bt470bg', 'bt601'): return 'bt470bg'
    return 'bt709' if src['height'] >= 720 else 'bt470bg'


def _rgb_vf(src):
    return f'scale=in_range=tv:in_color_matrix={matrix_of(src)}:flags=accurate_rnd,format=rgb24'


def grab_v(V, k):
    cw, ch, cx, cy = map(int, V['crop'].split(':'))
    vf = f'crop={V["crop"]},scale={PW}:{PH}:flags=area,' + _rgb_vf(V)
    p = frame_pipe(V, vf, PW, PH, 'rgb24', start_frame=k, nframes=1)
    b = read_exact(p.stdout, PW * PH * 3); p.kill()
    return None if b is None else np.frombuffer(b, np.uint8).reshape(PH, PW, 3)


def grab_a(A, j, n=7):
    w, h = A['width'], A['height']
    p = frame_pipe(A, _rgb_vf(A), w, h, 'rgb24', start_frame=max(0, j - n // 2), nframes=n)
    out = []
    for _ in range(n):
        b = read_exact(p.stdout, w * h * 3)
        if b is None: break
        out.append(np.frombuffer(b, np.uint8).reshape(h, w, 3))
    p.kill()
    return out


def bilinear(img, xs, ys):
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 2); y0 = np.clip(np.floor(ys).astype(int), 0, h - 2)
    fx = np.clip(xs - x0, 0, 1); fy = np.clip(ys - y0, 0, 1)
    if img.ndim == 3: fx = fx[..., None]; fy = fy[..., None]
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


GY, GX = np.mgrid[0:PH, 0:PW]


def warp(img, p):
    x0, y0, w, h = p
    im = img if img.dtype == np.float32 else img.astype(np.float32)
    return bilinear(im, x0 + (GX + 0.5) * w / PW, y0 + (GY + 0.5) * h / PH)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def collect_pairs(V, A, al, ks):
    pairs = []
    for k in ks:
        v = grab_v(V, int(k))
        cands = grab_a(A, int(k + al['o'][k]))
        if v is None or not cands: continue
        pairs.append((v, cands))
    return pairs


def fit_geometry(pairs, A):
    cw, ch, cx, cy = map(int, A['crop'].split(':'))
    p = np.array([cx, cy, cw, ch], float)
    sub = pairs[::2][:30]
    gray = [(v.mean(2).astype(np.float32), [c.mean(2).astype(np.float32) for c in cs]) for v, cs in sub]
    AW, AH = A['width'], A['height']
    best_pairs = [(vg, max(cg, key=lambda c: ncc(vg, warp(c, p)))) for vg, cg in gray]

    def score(q):
        if q[0] < 0 or q[1] < 0 or q[2] > AW or q[3] > AH or q[0] + q[2] > AW or q[1] + q[3] > AH:
            return -1e9
        return float(np.mean([ncc(vg, warp(c, q)) for vg, c in best_pairs]))
    best = score(p)
    for step in (8, 4, 2, 1, 0.5, 0.25):
        improved = True
        iters = 0
        while improved and iters < 30:
            improved = False
            iters += 1
            for d in range(4):
                for s in (-1, 1):
                    q = p.copy(); q[d] += s * step
                    sc = score(q)
                    if sc > best + 1e-5:
                        best, p, improved = sc, q, True
                        break
                if improved: break
    return p, best


def inside_mask(p, ah, aw):
    """V-grid pixels whose A sample lies inside the A frame. A geometry may extend past the A frame when V shows
    MORE picture than A (a wider main copy): those V pixels have no A counterpart and are left out of the fit."""
    xs = p[0] + (np.arange(PW) + 0.5) * p[2] / PW; ys = p[1] + (np.arange(PH) + 0.5) * p[3] / PH
    return ((ys >= 0) & (ys <= ah - 1))[:, None] & ((xs >= 0) & (xs <= aw - 1))[None, :]


def pair_blocks(pairs, p):
    out = []
    ps = p if isinstance(p, list) else [p] * len(pairs)         # one rect, or each pair's own (drifting framing)
    for (v, cs), p in zip(pairs, ps):
        ins = inside_mask(p, *cs[0].shape[:2])
        vg = v.mean(2)
        best = max(cs, key=lambda c: ncc(vg[ins], warp(c, p).mean(2)[ins]))
        if ncc(vg[ins], warp(best, p).mean(2)[ins]) < 0.88: continue
        t = warp(best, p); vv = v.astype(np.float32)
        pool = lambda a: a.reshape(PH // 8, 8, PW // 8, 8, 3).mean((1, 3))[1:-1, 1:-1].reshape(-1, 3)
        keep = ins.reshape(PH // 8, 8, PW // 8, 8).all((1, 3))[1:-1, 1:-1].reshape(-1)
        out.append((pool(t)[keep], pool(vv)[keep]))
    return out


def fit_lut(blocks):
    X = np.concatenate([a for a, b in blocks]); Y = np.concatenate([b for a, b in blocks])
    Am = np.c_[X, np.ones(len(X))]; w = np.ones(len(X))
    for _ in range(5):
        sol = np.linalg.lstsq(Am * w[:, None], Y * w[:, None], rcond=None)[0]
        r = np.abs(Am @ sol - Y).mean(1); w = (r < np.percentile(r, 85)).astype(float)
    P = Am @ sol; curves = []
    for c in range(3):
        bins = np.linspace(0, 255, 33); cen = (bins[:-1] + bins[1:]) / 2; med = []
        for a, b in zip(bins[:-1], bins[1:]):
            s = (P[:, c] >= a) & (P[:, c] < b)
            med.append(np.median(Y[s, c]) if s.sum() > 60 else np.nan)
        med = np.array(med); ok = ~np.isnan(med)
        f = np.maximum.accumulate(np.interp(cen, cen[ok], med[ok]))
        f = np.convolve(np.pad(f, 2, mode='edge'), np.array([1, 4, 6, 4, 1]) / 16, 'valid')
        # pooled blocks rarely reach true black or white: past the last measured bins continue the curve along its
        # own slope instead of holding it flat (flat ends lifted black to grey and pulled white down)
        i0, i1 = np.flatnonzero(ok)[[0, -1]]
        k0, k1 = min(i0 + 3, i1), max(i1 - 3, i0)
        s0 = max(0.0, (f[k0] - f[i0]) / max(cen[k0] - cen[i0], 1)); s1 = max(0.0, (f[i1] - f[k1]) / max(cen[i1] - cen[k1], 1))
        f[:i0] = f[i0] - s0 * (cen[i0] - cen[:i0]); f[i1 + 1:] = f[i1] + s1 * (cen[i1 + 1:] - cen[i1])
        x = np.r_[0.0, cen, 255.0]
        f = np.clip(np.r_[f[0] - s0 * cen[0], f, f[-1] + s1 * (255 - cen[-1])], 0, 255)
        curves.append((x, np.maximum.accumulate(f)))

    def model(Z):
        Q = np.c_[Z, np.ones(len(Z))] @ sol; o = np.empty_like(Q)
        for c in range(3): o[:, c] = np.interp(Q[:, c], *curves[c])
        return np.clip(o, 0, 255)
    return model


def anchor_levels(model, pairs, p, q=(0.5, 99.5), span=64.0):
    """Pin the LUT's ends to the main copy's own black and white: matched PIXELS (blocks never reach true black)
    give, per channel, the 0.5% / 99.5% levels of the corrected fill and of the main copy; the difference is applied
    fully at 0 / 255 and fades out over `span` levels, so the mid-tones of the fit are untouched."""
    got, want = [], []
    ps = p if isinstance(p, list) else [p] * len(pairs)
    for (v, cs), p in zip(pairs, ps):
        ins = inside_mask(p, *cs[0].shape[:2])
        vg = v.mean(2)
        best = max(cs, key=lambda c: ncc(vg[ins], warp(c, p).mean(2)[ins]))
        if ncc(vg[ins], warp(best, p).mean(2)[ins]) < 0.88: continue
        got.append(warp(best, p)[ins].reshape(-1, 3)); want.append(v[ins].reshape(-1, 3).astype(np.float32))
    if not got:
        return model
    G = model(np.concatenate(got)[::7]); Wt = np.concatenate(want)[::7]
    gl, gh = np.percentile(G, q[0], 0), np.percentile(G, q[1], 0)
    lo = np.percentile(Wt, q[0], 0) - gl
    hi = np.percentile(Wt, q[1], 0) - gh

    def anchored(Z):
        o = model(Z)
        wl = np.clip(1 - (o - gl) / span, 0, 1); wh = np.clip(1 - (gh - o) / span, 0, 1)   # full at the fill's own
        return np.clip(o + wl * lo + wh * hi, 0, 255)                                      # black / white

    return anchored


def measure_drift(V, A, mode, hk, p, every_s=150.0, reach=120, step=8):
    """The framing of two transfers can drift by reel (Example: source B pans ~70 px and tilts ~40 px against
    source A between 0:20 and 1:40). Scale held at p's, the offset is searched (+-reach A px) on a matched frame pair
    every `every_s`. -> [(A frame, local rect)] with the offset median-smoothed over neighbours."""
    n = len(mode)
    ok = (mode == 1) & (hk >= 0)
    run = np.convolve(ok.astype(np.int32), np.ones(25, np.int32), 'same') == 25        # inside 25 matched frames
    picks = []
    for t in np.arange(every_s / 2, n / FILM_F, every_s):
        a = int(t * FILM_F)
        c = np.flatnonzero(run[a:a + int(every_s * FILM_F / 2)])
        if len(c): picks.append(a + int(c[0]))
    out = []
    for a in picks:
        v = grab_v(V, int(hk[a])); cs = grab_a(A, a, n=1)
        if v is None or not cs: continue
        vg = v.mean(2).astype(np.float32); ag = cs[0].mean(2).astype(np.float32)
        best = (-2.0, 0, 0)
        for dy in range(-reach, reach + 1, step):
            for dx in range(-reach, reach + 1, step):
                q = p + np.array([dx, dy, 0, 0]); ins = inside_mask(q, *ag.shape)
                if ins.mean() < 0.6: continue
                c = ncc(vg[ins], warp(ag, q)[ins])
                if c > best[0]: best = (c, dx, dy)
        if best[0] > 0.8:
            out.append((a, best[1], best[2]))
    if not out:
        return []
    d = np.array([[x, y] for _, x, y in out], float)
    sm = np.array([np.median(d[max(0, i - 1):i + 2], 0) for i in range(len(d))])     # one odd frame does not count
    return [(a, p + np.array([sx, sy, 0, 0])) for (a, _, _), (sx, sy) in zip(out, sm)]


def zoom_rect(q, A):
    """The fill shown at the main copy's full width ("zoomed" fill): A's full width, V's aspect, vertically centred
    on where the main frame's centre falls in A (clamped inside A)."""
    aw, ah = A['width'], A['height']
    h = round(aw * q[3] / q[2] / 2) * 2
    cy = q[1] + q[3] / 2
    return [0.0, float(min(max(0, round(cy - h / 2)), ah - h)), float(aw), float(h)]


def mae(model, blocks):
    return float(np.mean([np.abs((model(a) if model else a) - b).mean() for a, b in blocks]))


def write_cube(model, path):
    g = np.linspace(0, 255, 33)
    B, G, R = np.meshgrid(g, g, g, indexing='ij')
    out = model(np.stack([R.ravel(), G.ravel(), B.ravel()], 1)) / 255.0
    with open(path, 'w') as f:
        f.write('LUT_3D_SIZE 33\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        f.writelines('%.6f %.6f %.6f\n' % tuple(r) for r in out)


CHUNK = 24 * 60 * 6      # V frames per grading chunk (~6 min); chunk edges snap to V's own hard cuts
CUT = 25                 # fingerprint change that marks a hard cut (timeline.HARD)


def _chunks(dv, n):
    """[c0, c1) V frame ranges of ~CHUNK frames, each edge moved onto the nearest hard cut so a LUT change is never seen."""
    edges = [0]
    while edges[-1] + CHUNK * 1.5 < n:
        t = edges[-1] + CHUNK
        cuts = np.flatnonzero(dv[t - 1200:t + 1200] > CUT)
        edges.append(int(t - 1200 + cuts[np.argmin(np.abs(cuts - 1200))]) if len(cuts) else t)
    return list(zip(edges, edges[1:] + [n]))


def _grade_to_audio(prj, V, A, al, stable, rnd, p, gblocks):
    """[video] grade = "audio": keep the audio source's colours. V footage is taken to A's grade; A footage is used
    ungraded, so restored scenes join by construction. A global LUT plus a local one per ~6 min chunk (blended with
    the global data, kept only when it beats it on held-out frames) follows scene-to-scene grading differences;
    chunks change only at hard cuts, so a LUT switch is never visible mid-shot."""
    chunks = _chunks(al['dv'], len(al['o']))
    per = []
    log(f'grade V -> A (audio-source colours): collecting frame pairs in {len(chunks)} chunks...')
    for c0, c1 in chunks:
        s = stable[(stable >= c0) & (stable < c1)]
        pick = s[np.linspace(0, len(s) - 1, min(48, len(s))).astype(int)] if len(s) else s
        per.append([(b, a) for a, b in pair_blocks(collect_pairs(V, A, al, pick), p)])      # V -> A
    allb = [(b, a) for a, b in gblocks] + [x for c in per for x in c]
    tr = [b for i, b in enumerate(allb) if i % 5]; va = [b for i, b in enumerate(allb) if i % 5 == 0]
    gm = fit_lut(allb)
    log(f'global LUT: held-out error {mae(None, va):.1f} -> {mae(fit_lut(tr), va):.1f} on {len(allb)} frame pairs')
    write_cube(gm, prj.w('lut_v.cube'))
    out = []
    for n, ((c0, c1), lb) in enumerate(zip(chunks, per)):
        path = prj.w('lut_v.cube'); how = 'global'
        if len(lb) >= 8:
            t2 = [b for i, b in enumerate(lb) if i % 4]; v2 = [b for i, b in enumerate(lb) if i % 4 == 0]
            rest = [x for x in allb if not any(x is y for y in v2)]
            e_g, e_l = mae(fit_lut(rest), v2), mae(fit_lut(t2 * 3 + rest), v2)
            if e_l < e_g:
                path = prj.w(f'lut_v{n}.cube'); write_cube(fit_lut(lb * 3 + allb), path); how = 'local'
            how += f' (held-out {e_g:.1f} global vs {e_l:.1f} local, {len(lb)} pairs)'
        log(f'  chunk {n}: V {c0 / 25 / 60:.1f}-{c1 / 25 / 60:.1f} min -> {how}')
        out.append([int(c0), int(c1), path])
    m = {'geometry': p.tolist(), 'luts': {}, 'lut_v': prj.w('lut_v.cube'), 'lut_v_chunks': out, 'grade': 'audio',
         'matrix_v': matrix_of(V), 'matrix_a': matrix_of(A)}
    if not prj.cfg['video'].get('transfer'):           # with [video] transfer every frame is re-graded by repair.py: no per-shot fit
        m['shot_fix'] = _shot_fix(prj, V, A, al, m)
    json.dump(m, open(prj.w('match.json'), 'w'), indent=1)
    prj.mark('match', geometry=p.tolist(), grade='audio', local=sum(c[2] != prj.w('lut_v.cube') for c in out))


SW, SH = 240, 102        # stats size for the per-shot fit
FIX_LIM = {'a': (0.8, 1.25), 'b': (-80, 80), 'c': (0.75, 1.35), 'du': (-40, 40), 'dv': (-40, 40)}


def _shot_fix(prj, V, A, al, m):
    """Per-shot residual grade on top of the LUTs: the audio source's grade drifts from scene to scene (warmer here,
    flatter there) more than any LUT follows. For every V shot on the output timeline, the rendered V frame (LUT applied)
    is compared with the A frame shown at that moment, exactly as the render produces both, and a 5-number correction
    is fitted in 10-bit YUV: luma gain/offset (contrast, brightness), chroma gain (saturation), Cb/Cr offsets (tint).
    Constant within a shot, so it changes only at a cut. -> {'starts': V frames, 'params': [[a, b, c, du, dv], ...]}"""
    from concurrent.futures import ThreadPoolExecutor
    from .video import lut_chain, insert_chain, out_geometry
    tl = np.load(prj.w('timeline.npz')); mode, hk = tl['mode'], tl['hk']
    dv = al['dv']; NV = len(dv)
    inv = np.full(NV, -1, np.int64); used = np.flatnonzero((mode == 1) & (hk >= 0)); inv[hk[used]] = used
    # a real cut is a one-frame spike; fast motion raises dv over several frames and must not split a shot
    # (the correction would then change mid-shot)
    near = np.maximum.reduce([np.r_[dv[1:], 0], np.r_[0, dv[:-1]], np.r_[dv[2:], 0, 0], np.r_[0, 0, dv[:-2]]])
    starts = [0] + [int(k) for k in np.flatnonzero((dv > CUT) & ((dv > 2.5 * near) | (dv > 80))) if k > 0]
    shots = list(zip(starts, starts[1:] + [NV]))
    crop_bars = prj.cfg['output']['crop_black_bars']
    W, H, vcrop = out_geometry(V, crop_bars)
    small = f',scale={SW}:{SH}:flags=area,format=yuv444p10le'
    lut_of = lambda k: next((c[2] for c in m['lut_v_chunks'] if c[0] <= k < c[1]), m['lut_v'])
    sd = prj.cfg['video'].get('sd_cleanup', True)
    orig_cwd = os.getcwd()
    os.chdir(prj.work)                            # LUT files are referenced by bare name
    jobs = []
    for si, (s, e) in enumerate(shots):
        ks = [k for k in range(s, e) if inv[k] >= 0]
        if len(ks) < 8: continue
        for f in ((0.5,) if len(ks) < 48 else (0.25, 0.75) if len(ks) < 240 else (0.2, 0.5, 0.8)):
            jobs.append((si, ks[int(len(ks) * f)]))

    def grab(src, vf, k):
        pf = frame_pipe(src, vf, SW, SH, 'yuv444p10le', start_frame=int(k), nframes=1)
        b = read_exact(pf.stdout, SW * SH * 3 * 2); pf.kill(); pf.wait()
        return None if b is None else np.frombuffer(b, np.uint16).reshape(3, SH, SW).astype(np.float32)

    def stats(x):
        y, u, v = (q[SH // 10:-SH // 10, SW // 10:-SW // 10] for q in x)
        return (y.mean(), *np.percentile(y, (10, 90)), u.mean(), v.mean(), np.abs(u - u.mean()).mean() + np.abs(v - v.mean()).mean())

    def fit(job):
        si, k = job
        x = grab(V, ','.join(q for q in (vcrop, lut_chain(lut_of(k), m['matrix_v'], m['matrix_v'])) if q) + small, k)
        z = grab(A, insert_chain(A, V, m, None, W, H, crop_bars, sd) + small, inv[k])
        # frames are already synced; this only rejects garbage (an upscale's texture keeps true pairs near 0.7)
        if x is None or z is None or ncc(x[0], z[0]) < 0.5: return si, None
        (ym, y10, y90, um, vm, cd), (Ym, Y10, Y90, Um, Vm, Cd) = stats(x), stats(z)
        a = (Y90 - Y10) / max(y90 - y10, 8); b = Ym - a * ym
        c = Cd / max(cd, 2)
        return si, [a, b, c, Um - (512 + c * (um - 512)), Vm - (512 + c * (vm - 512))]
    log(f'per-shot colour match: {len(jobs)} frame pairs over {len(shots)} V shots...')
    try:
        with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as ex:
            res = list(ex.map(fit, jobs))
    finally:
        os.chdir(orig_cwd)
    per = {}
    for si, pr in res:
        if pr is not None: per.setdefault(si, []).append(pr)
    lim = list(FIX_LIM.values())
    own = {si: [float(np.clip(np.median([q[i] for q in v]), *lim[i])) for i in range(5)] for si, v in per.items()}
    P = np.array(list(own.values())) if own else np.array([[1.0, 0.0, 1.0, 0.0, 0.0]])
    glob = np.median(P, 0).tolist()
    mk = np.array(sorted(own)); mid = np.array([(shots[s][0] + shots[s][1]) / 2 for s in mk]) if len(mk) else np.zeros(0)
    params = []
    for si, (s, e) in enumerate(shots):
        if si in own:
            params.append([round(x, 4) for x in own[si]]); continue
        # unmeasured (short) shot: the scene's grade from the measured shots around it (+-10 s), else the film's median
        j = np.searchsorted(mk, si); cand = [mk[q] for q in range(max(0, j - 2), min(len(mk), j + 2))
                                              if abs(mid[q] - (s + e) / 2) < 250]
        g = np.median([own[q] for q in cand], 0).tolist() if cand else glob
        params.append([round(x, 4) for x in g])
    log(f'  fitted {len(per)} shots; median correction: contrast x{np.median(P[:, 0]):.3f}, saturation x{np.median(P[:, 2]):.3f}, '
        f'Cb {np.median(P[:, 3]):+.1f}, Cr {np.median(P[:, 4]):+.1f} (10-bit; Cr < 0 = less red)')
    return {'starts': [s for s, e in shots], 'params': params}


def run(prj):
    prj.need('timeline')
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    al = np.load(prj.w('align.npz'))
    tl = json.load(open(prj.w('timeline.json')))
    gaps = {g['id']: g for g in json.load(open(prj.w('gaps.json')))}
    good = np.where(al['valid'] & (al['cost'] < 0.22))[0]
    good = good[(good > 30) & (good < len(al['o']) - 30)]
    stable = good[(al['o'][good] == al['o'][good - 30]) & (al['o'][good] == al['o'][good + 30])]
    rnd = random.Random(7)
    log('collecting matched frame pairs (global)...')
    gpairs = collect_pairs(V, A, al, sorted(rnd.sample(list(stable), min(60, len(stable)))))
    mc = prj.cfg.get('match', {})
    if mc.get('pair_geometry'):            # measured by hand (e.g. V wider than A, which fit_geometry cannot express)
        p = np.array(mc['pair_geometry'], float)
        log(f'geometry for the colour fit (project.toml): A rect x={p[0]:.2f} y={p[1]:.2f} w={p[2]:.2f} h={p[3]:.2f}')
    else:
        p, sc = fit_geometry(gpairs, A)
        log(f'geometry: A rect x={p[0]:.2f} y={p[1]:.2f} w={p[2]:.2f} h={p[3]:.2f}  (match {sc:.3f})')
    rg = np.array(mc['geometry'], float) if mc.get('geometry') else p     # the A rect the render shows (inside A)
    if mc.get('geometry'):
        log(f'render geometry (project.toml): A rect {rg.tolist()}')
    geometry_at, gp, rect_at = [], p, None
    if mc.get('fill_framing') == 'zoom':           # fills at the main copy's full width, framing measured by region
        tlz = np.load(prj.w('timeline.npz'))
        drift = measure_drift(V, A, tlz['mode'], tlz['hk'], p)
        if drift:
            at = np.array([a for a, _ in drift])
            rect_at = lambda a: drift[int(np.argmin(np.abs(at - a)))][1]
            mids = np.r_[0, (at[1:] + at[:-1]) // 2, 10 ** 9]
            geometry_at = [[int(mids[i]), int(mids[i + 1]), zoom_rect(q, A)] for i, (_, q) in enumerate(drift)]
            rg = np.array(zoom_rect(np.median([q for _, q in drift], 0), A))
            log(f'framing measured at {len(drift)} points: offset x {min(q[0] for _, q in drift):.0f}..'
                f'{max(q[0] for _, q in drift):.0f}, y {min(q[1] for _, q in drift):.0f}..{max(q[1] for _, q in drift):.0f} '
                f'(A px); fill crops y {min(g[2][1] for g in geometry_at):.0f}..{max(g[2][1] for g in geometry_at):.0f}')
            ks = sorted(rnd.sample(list(stable), min(60, len(stable))))
            gpairs, gp = [], []
            for k in ks:                            # pairs with their own local framing
                pp = collect_pairs(V, A, al, [k])
                if pp: gpairs += pp; gp.append(rect_at(int(k + al['o'][k])))
    gblocks = pair_blocks(gpairs, gp)
    if prj.cfg['video'].get('grade', 'video') == 'audio':
        return _grade_to_audio(prj, V, A, al, stable, rnd, p, gblocks)
    tr = [b for i, b in enumerate(gblocks) if i % 5]; va = [b for i, b in enumerate(gblocks) if i % 5 == 0]
    gm = fit_lut(tr)
    log(f'global LUT: held-out error {mae(None, va):.1f} -> {mae(gm, va):.1f}')
    log(f'global LUT with black/white anchored to the video source: held-out error '
        f'{mae(anchor_levels(gm, gpairs, gp), va):.1f}')
    write_cube(anchor_levels(fit_lut(gblocks), gpairs, gp), prj.w('lut_0.cube'))
    luts = {'0': prj.w('lut_0.cube')}
    for gid in tl['restored']:
        g = gaps[gid]
        # grade from the scene right next to the seam first (same lighting), widen only if needed
        for win in (1500, 6000, 25000):
            near = stable[np.abs(stable - g['v_at']) < win]
            if len(near) >= 15 * 30: break        # enough distinct frames (stable is per-frame)
        if len(near) < 20:
            continue
        pick = near[np.linspace(0, len(near) - 1, min(40, len(near))).astype(int)]
        if rect_at:
            lpairs, lp = [], []
            for k in pick:
                pp = collect_pairs(V, A, al, [k])
                if pp: lpairs += pp; lp.append(rect_at(int(k + al['o'][k])))
        else:
            lpairs, lp = collect_pairs(V, A, al, pick), p
        lb = pair_blocks(lpairs, lp)
        if len(lb) < 8: continue
        t2 = [b for i, b in enumerate(lb) if i % 4]; v2 = [b for i, b in enumerate(lb) if i % 4 == 0]
        e_g, e_l = mae(gm, v2), mae(fit_lut(t2 * 3 + gblocks), v2)
        log(f'region {gid}: pairs within {win / 24:.0f} s; held-out error global {e_g:.1f} vs scene-local {e_l:.1f}')
        if e_l < e_g:
            both = (lp if isinstance(lp, list) else [lp] * len(lpairs)) + (gp if isinstance(gp, list) else [gp] * len(gpairs))
            write_cube(anchor_levels(fit_lut(lb * 3 + gblocks), lpairs + gpairs, both), prj.w(f'lut_{gid}.cube')); luts[str(gid)] = prj.w(f'lut_{gid}.cube')
    vg = np.concatenate([v.mean(2).ravel() for v, _ in gpairs]) if gpairs else np.zeros(1)
    levels = [round(float(np.percentile(vg, 0.5)) / 255, 4), round(float(np.percentile(vg, 99.5)) / 255, 4)]
    log(f'video source levels (0.5% / 99.5%): {levels[0]:.3f} / {levels[1]:.3f}')
    json.dump({'geometry': rg.tolist(), 'geometry_at': geometry_at, 'luts': luts, 'matrix_v': matrix_of(V),
               'matrix_a': matrix_of(A), 'v_levels': levels}, open(prj.w('match.json'), 'w'), indent=1)
    prj.mark('match', geometry=rg.tolist())
