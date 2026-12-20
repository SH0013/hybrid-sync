"""Logo masking: hide a burned-in logo in one release (V) with the same picture area from another release (C) that is
clean there. Neither picture is re-timed: C only has to be the same film at the same frame rate (different upload,
cut, framing, size or grade is fine).

  mask-find  --video V                            where are the static logos? (boxes + marked frame images)
  mask       --video V --clean C --box X,Y,W,H    plan: frame map V->C, geometry + colour fit, per-shot decision,
             [--exclude 0-97.6,11008.3-]          report + before/after images. Decode only, no encode.
  mask ... --preview START --seconds N            render a slice from the plan (check copy)
  mask ... --render [--crop W:H:X:Y] [--crf 17]   encode the whole film from the plan, then mux V's audio/subs

Rules this follows (see SKILL.md): a shot is patched as a whole or filled as a whole (no source switch inside a
shot); frames C does not have, or where C disagrees around the logo, get a soft fill from the surroundings; titles /
credits the user excludes stay untouched; the raw pipe into x265 is range-tagged (no hidden 16-level shift).
"""
import hashlib, json, os, queue, re, subprocess, sys, tempfile, threading, time
from fractions import Fraction
import numpy as np
from . import workroot

FEATHER, RINGW, RING_MAX, PASS_RATE = 6, 12, 10.0, 0.7
TW, TH = 64, 28                       # thumbnail of the ACTIVE picture area


def log(*a): print(*a, flush=True)


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode: raise SystemExit(f'command failed: {" ".join(map(str, cmd))[:300]}\n{r.stderr.decode("utf-8", "replace")[-1500:]}')
    return r


def probe(path):
    j = json.loads(_run(['ffprobe', '-v', 'error', '-of', 'json', '-show_streams', '-show_format', path]).stdout)
    v = [s for s in j['streams'] if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')][0]
    a, b = v['r_frame_rate'].split('/')
    fps = Fraction(int(a), int(b))
    depth = 10 if '10' in v.get('pix_fmt', '') else 8
    if depth == 8 and v.get('pix_fmt') not in ('yuv420p', 'yuvj420p'):
        raise SystemExit(f'{path}: pixel format {v.get("pix_fmt")} not supported (need yuv420p or yuv420p10le)')
    streams = {s['index']: float(s.get('start_time', 0) or 0) for s in j['streams']}
    return dict(path=path, w=int(v['width']), h=int(v['height']), fps=fps, depth=depth, vstart=float(v.get('start_time', 0) or 0),
                dur=float(j['format'].get('duration', 0)), minstart=min(streams.values()), streams=j['streams'])


def active_area(src):
    """Largest cropdetect rectangle over 7 points of the film (letterbox / pillarbox removed)."""
    best = None
    for f in np.linspace(0.1, 0.9, 7):
        r = subprocess.run(['ffmpeg', '-v', 'info', '-ss', f'{src["dur"] * f:.1f}', '-i', src['path'], '-t', '4', '-map', '0:v:0',
                            '-vf', 'cropdetect=24:2:0', '-f', 'null', '-'], capture_output=True, text=True, errors='replace')
        m = re.findall(r'crop=(\d+):(\d+):(\d+):(\d+)', r.stderr)
        if m:
            c = tuple(map(int, m[-1]))
            if best is None or c[0] * c[1] > best[0] * best[1]: best = c
    return best or (src['w'], src['h'], 0, 0)


def _tag(*parts):
    return hashlib.md5('|'.join(map(str, parts)).encode()).hexdigest()[:12]


def thumbs(src, act):
    """Gray 64x28 thumbnails of the active area, every frame (cached in <video folder>\\hybridsync_work\\_cache)."""
    st = os.stat(src['path'])
    cache = os.path.join(workroot.cache_dir(src['path']), f'maskthumb_{_tag(os.path.abspath(src["path"]).lower(), st.st_size, st.st_mtime, act)}.u8')
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        log(f'  thumbnails of {os.path.basename(src["path"])} (one full decode) ...')
        w, h, x, y = act
        _run(['ffmpeg', '-v', 'error', '-y', '-i', src['path'], '-map', '0:v:0', '-an', '-sn', '-vf',
              f'crop={w}:{h}:{x}:{y},scale={TW}:{TH}:flags=area,format=gray', '-f', 'rawvideo', cache + '.part'])
        os.replace(cache + '.part', cache)
    return np.memmap(cache, np.uint8, 'r').reshape(-1, TH, TW)


def z(x):
    x = np.asarray(x, np.float32)
    return (x - x.mean((-1, -2), keepdims=True)) / (x.std((-1, -2), keepdims=True) + 4)


# ------------------------------------------------------------------ frame map V -> C
def frame_map(TV, TC, fps):
    """C frame = i + off[i], or -1 (C lacks this picture). Coarse search every 30 s, then a Viterbi over offsets
    (+ a 'no match' state) with a jump penalty, so 1-frame match noise never moves the map."""
    nv, nc = len(TV), len(TC)
    ZC = z(TC)
    def search(i, lo, hi, L):
        a = z(TV[i:i + L]); best = (9.0, 0)
        for o in range(lo, hi + 1):
            j = i + o
            if j < 0 or j + L > nc: continue
            c = float(np.abs(a - ZC[j:j + L]).mean())
            if c < best[0]: best = (c, o)
        return best
    step = int(min(30 * fps, max(48, nv // 40))); rng = int(min(max(nv, nc), 20 * 60 * fps)); pts = []; prev = None; fails = 0
    for i in range(int(min(5 * fps, nv // 20)), nv - 48, step):
        b = search(i, prev - 240, prev + 240, 48) if prev is not None else (9.0, 0)
        if b[0] > 0.35 and (prev is None or fails >= 3):       # lost: full search (not on every missing scene)
            b = search(i, -rng, rng, 24); b = search(i, b[1] - 3, b[1] + 3, 48); fails = 0
        if b[0] <= 0.35: prev = b[1]; fails = 0
        else: fails += 1
        pts.append((i, b[1], b[0]))
    P = np.array(pts, float); good = P[:, 2] <= 0.35
    if good.sum() < 3: raise SystemExit('the two videos do not look like the same film (too few picture matches)')
    nomatch = float(np.clip(4 * np.median(P[good, 2]), 0.6, 1.2))
    states = np.array(sorted({int(o) + d for o in P[good, 1] for d in (-2, -1, 0, 1, 2)}))
    S = len(states); BIG = 3.0
    C = np.full((nv, S + 1), BIG, np.float32); C[:, S] = nomatch
    blk = int(60 * fps)
    for b0 in range(0, nv, blk):
        b1 = min(nv, b0 + blk); near = P[(np.abs(P[:, 0] - b0) < 4 * blk) & good, 1]
        a = z(TV[b0:b1]); kk = np.arange(b0, b1)
        for si, v in enumerate(states):
            if not np.any(np.abs(near - v) <= 2): continue
            j = kk + v; ok = (j >= 0) & (j < nc)
            c = np.full(len(kk), BIG, np.float32)
            if ok.any(): c[ok] = np.abs(a[ok] - ZC[j[ok]]).mean((1, 2))
            C[b0:b1, si] = c
    PEN = 8.0; back = np.zeros((nv, S + 1), np.int16); acc = C[0].astype(np.float64)
    for i in range(1, nv):
        m = int(np.argmin(acc)); jump = acc[m] + PEN; uj = jump < acc
        back[i] = np.where(uj, m, np.arange(S + 1)); acc = np.where(uj, jump, acc) + C[i]
    path = np.zeros(nv, int); path[-1] = int(np.argmin(acc))
    for i in range(nv - 1, 0, -1): path[i - 1] = back[i, path[i]]
    off = np.where(path < S, states[np.minimum(path, S - 1)], 0)
    cidx = np.where(path < S, np.arange(nv) + off, -1)
    cost = C[np.arange(nv), path]
    return cidx, cost, nomatch


def shot_cuts(TV):
    Z = z(TV); d = np.zeros(len(Z), np.float32); d[1:] = np.abs(Z[1:] - Z[:-1]).mean((1, 2))
    cuts = [0]
    for i in range(1, len(d)):
        loc = np.median(d[max(0, i - 12):i + 12])
        if d[i] > 0.4 and d[i] >= 3 * loc and i - cuts[-1] >= 3: cuts.append(i)
    return np.array(cuts + [len(d)])


# ------------------------------------------------------------------ frame readers (pts-indexed)
class Reader:
    """Sequential raw yuv420 frames (optionally cropped/scaled by `vf`) with each frame's index taken from its pts,
    so a seek that lands early or late can never shift the frame numbering."""
    def __init__(self, src, w, h, vf=None, from_frame=0, keep=900):
        self.src, self.w, self.h, self.vf, self.keep = src, w, h, vf, keep
        self.fps, self.t0 = float(src['fps']), src['vstart']
        self.fs = w * h * 3 // 2 * (1 if src['depth'] == 8 else 2)
        self.p = None
        self._start(from_frame)

    def _start(self, from_frame):
        self.close()
        ss = max(0.0, from_frame / self.fps - 3.0)
        pix = 'yuv420p' if self.src['depth'] == 8 else 'yuv420p10le'
        chain = (self.vf + ',' if self.vf else '') + 'showinfo'
        cmd = ['ffmpeg', '-v', 'info', '-nostats'] + (['-ss', f'{ss:.3f}'] if ss > 0 else []) + \
              ['-copyts', '-i', self.src['path'], '-map', '0:v:0', '-an', '-sn', '-vf', chain, '-fps_mode', 'passthrough',
               '-f', 'rawvideo', '-pix_fmt', pix, '-']
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.fs * 4)
        self.q = queue.Queue(); self.cache = {}; self.idx = -1; self.eof = False
        threading.Thread(target=self._err, args=(self.p, self.q), daemon=True).start()

    def _err(self, proc, q):
        for line in proc.stderr:
            if b'showinfo' in line:
                m = re.search(rb'pts_time:\s*([-\d.]+)', line)
                if m: q.put(float(m.group(1)))

    def get(self, want):
        """Frame bytes, or None if unavailable; re-seeks automatically on backward jumps (e.g. reordered scenes)."""
        if want in self.cache: return self.cache[want]
        if want < self.idx:
            self._start(want)
        if self.eof: return None
        while True:
            b = self.p.stdout.read(self.fs)
            if not b or len(b) < self.fs: self.eof = True; return None
            self.idx = int(round((self.q.get(timeout=120) - self.t0) * self.fps))
            self.cache[self.idx] = b
            if len(self.cache) > self.keep:
                for old in sorted(self.cache)[:len(self.cache) - self.keep]: del self.cache[old]
            if self.idx == want: return b
            if self.idx > want: return None

    def close(self):
        if self.p is None: return
        try:
            self.p.kill(); self.p.wait(timeout=5)
        except OSError:
            pass
        self.p = None


def planes(b, w, h, depth):
    f = np.frombuffer(b, np.uint8 if depth == 8 else np.uint16)
    Y = f[:w * h].reshape(h, w).astype(np.float32)
    UV = f[w * h:w * h * 3 // 2].reshape(2, h // 2, w // 2).astype(np.float32)
    return Y, UV


# ------------------------------------------------------------------ geometry: V = s * C + t (per axis)
def even(x): return int(x) // 2 * 2


class Geo:
    def __init__(self, sx, sy, tx, ty): self.sx, self.sy, self.tx, self.ty = sx, sy, tx, ty
    def as_list(self): return [self.sx, self.sy, self.tx, self.ty]


def c_crop(geo, R, csrc, pad=10):
    """Integer crop of C covering V rectangle R=(x0,y0,x1,y1), and the ffmpeg chain that crops + scales it to V scale."""
    x0, y0, x1, y1 = R
    cx0 = even(max(0, (x0 - geo.tx) / geo.sx - pad)); cy0 = even(max(0, (y0 - geo.ty) / geo.sy - pad))
    cx1 = min(csrc['w'], int((x1 - geo.tx) / geo.sx + pad) + 2); cy1 = min(csrc['h'], int((y1 - geo.ty) / geo.sy + pad) + 2)
    wc, hc = even(cx1 - cx0), even(cy1 - cy0)
    ws, hs = max(2, even(round(wc * geo.sx))), max(2, even(round(hc * geo.sy)))
    return dict(x=cx0, y=cy0, w=wc, h=hc, ws=ws, hs=hs, vf=f'crop={wc}:{hc}:{cx0}:{cy0},scale={ws}:{hs}:flags=lanczos')


def grids(geo, R, cc):
    """Sample positions in the scaled C crop for every V pixel of R (luma) and every chroma sample (separable)."""
    x0, y0, x1, y1 = R
    def lum(v, s, t, o, n, ns): return (((v - t) / s - o + 0.5) * ns / n - 0.5)
    gx = lum(np.arange(x0, x1) + 0.0, geo.sx, geo.tx, cc['x'], cc['w'], cc['ws'])
    gy = lum(np.arange(y0, y1) + 0.0, geo.sy, geo.ty, cc['y'], cc['h'], cc['hs'])
    cxv = np.arange(x0 // 2, x1 // 2) * 2 + 0.5; cyv = np.arange(y0 // 2, y1 // 2) * 2 + 0.5
    gxc = (lum(cxv, geo.sx, geo.tx, cc['x'], cc['w'], cc['ws']) + 0.5) / 2 - 0.5
    gyc = (lum(cyv, geo.sy, geo.ty, cc['y'], cc['h'], cc['hs']) + 0.5) / 2 - 0.5
    return gx, gy, gxc, gyc


def bilin(S, gx, gy):
    h, w = S.shape
    gx = np.clip(gx, 0, w - 1.001); gy = np.clip(gy, 0, h - 1.001)
    x0 = gx.astype(int); y0 = gy.astype(int); fx = (gx - x0)[None, :]; fy = (gy - y0)[:, None]
    a = S[y0][:, x0]; b = S[y0][:, x0 + 1]; c = S[y0 + 1][:, x0]; d = S[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def masks(R, box, act):
    """alpha (1 on the logo box, feathered outwards), ring (band around it used for checks/colour), both on R."""
    x0, y0, x1, y1 = R; bx, by, bw, bh = box
    xx = np.arange(x0, x1)[None, :]; yy = np.arange(y0, y1)[:, None]
    dx = np.maximum(np.maximum(bx - xx, xx - (bx + bw - 1)), 0); dy = np.maximum(np.maximum(by - yy, yy - (by + bh - 1)), 0)
    dist = np.maximum(dx, dy).astype(np.float32)
    alpha = np.clip(1 - dist / (FEATHER + 1), 0, 1)
    ax, ay, aw, ah = act[2], act[3], act[0], act[1]
    inside = (xx >= ax + 2) & (xx < ax + aw - 2) & (yy >= ay + 2) & (yy < ay + ah - 2)
    ring = (dist > FEATHER + 1) & (dist <= FEATHER + 1 + RINGW) & inside
    ac = alpha.reshape(alpha.shape[0] // 2, 2, alpha.shape[1] // 2, 2).mean((1, 3))
    rc = ring.reshape(ring.shape[0] // 2, 2, ring.shape[1] // 2, 2).all((1, 3))
    return alpha, ring, ac, rc


def fit_geometry(vsrc, csrc, actv, actc, box, cidx, cost, fps):
    """Initial guess from the active areas, refined (scale + shift per axis) on ~10 well-matched frames in a region
    around the logo box (the box itself excluded; trimmed error so C's own overlays do not pull the fit)."""
    sx = actv[0] / actc[0]; sy = actv[1] / actc[1]
    geo = Geo(sx, sy, actv[2] - sx * actc[2], actv[3] - sy * actc[3])
    bx, by, bw, bh = box; m = max(bw, bh)
    G = (even(max(actv[2], bx - m)), even(max(actv[3], by - m)), even(min(actv[2] + actv[0], bx + bw + m)), even(min(actv[3] + actv[1], by + bh + m)))
    keep = np.ones((G[3] - G[1], G[2] - G[0]), bool)
    keep[max(0, by - FEATHER - 4 - G[1]):by + bh + FEATHER + 4 - G[1], max(0, bx - FEATHER - 4 - G[0]):bx + bw + FEATHER + 4 - G[0]] = False
    ok = np.where((cidx >= 0) & (cost < np.percentile(cost[cidx >= 0], 40)))[0]
    picks = ok[np.linspace(0, len(ok) - 1, 14).astype(int)[1:-1]] if len(ok) > 20 else ok[:10]
    big = Geo(geo.sx, geo.sy, geo.tx, geo.ty)
    cc = c_crop(big, (G[0] - 40, G[1] - 40, G[2] + 40, G[3] + 40), csrc, pad=24)
    pairs = []
    for i in picks:
        rv = Reader(vsrc, G[2] - G[0], G[3] - G[1], f'crop={G[2]-G[0]}:{G[3]-G[1]}:{G[0]}:{G[1]}', i, keep=4)
        rc = Reader(csrc, cc['ws'], cc['hs'], cc['vf'], int(cidx[i]), keep=4)
        bv, bc = rv.get(int(i)), rc.get(int(cidx[i])); rv.close(); rc.close()
        if bv is None or bc is None: continue
        yv = planes(bv, G[2] - G[0], G[3] - G[1], vsrc['depth'])[0]; yc = planes(bc, cc['ws'], cc['hs'], csrc['depth'])[0]
        if yv[keep].std() > 6 * (1 if vsrc['depth'] == 8 else 4): pairs.append((yv, yc))
    if len(pairs) < 3: raise SystemExit('could not find enough textured matching frames around the logo to fit the geometry')
    def err(g):
        gx, gy, _, _ = grids(g, G, cc); e = []
        for yv, yc in pairs:
            w = bilin(yc, gx, gy); a, b = np.polyfit(w[keep], yv[keep], 1); r = np.abs(yv[keep] - (a * w[keep] + b))
            e.append(np.mean(np.sort(r)[:int(len(r) * 0.8)]))
        return float(np.mean(e))
    p = np.array(geo.as_list(), float); best = err(Geo(*p))
    steps = np.array([0.01, 0.01, 4.0, 4.0])
    for _ in range(40):
        improved = False
        for k in range(4):
            for sgn in (1, -1):
                q = p.copy(); q[k] += sgn * steps[k]; e = err(Geo(*q))
                if e < best: best, p, improved = e, q, True
        if not improved:
            steps /= 2
            if steps[2] < 0.06: break
    unit = 1 if vsrc['depth'] == 8 else 4
    return Geo(*p), best / unit, len(pairs)


# ------------------------------------------------------------------ patching (shared by plan images, preview, render)
def fill_hole(P, hole):
    """Soft fill of the logo hole from its surroundings (OpenCV Telea if available, else Laplace relaxation)."""
    try:
        import cv2
        mx = float(P.max()) if P.size else 255.0; sc = 255.0 / max(mx, 255.0)
        out = cv2.inpaint(np.clip(P * sc, 0, 255).astype(np.uint8), hole.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32) / sc
        return np.where(hole, out, P)
    except ImportError:
        Q = P.copy(); Q[hole] = P[~hole].mean() if (~hole).any() else P.mean()
        for _ in range(400):
            n = (np.roll(Q, 1, 0) + np.roll(Q, -1, 0) + np.roll(Q, 1, 1) + np.roll(Q, -1, 1)) / 4
            Q[hole] = n[hole]
        return Q


class Patcher:
    def __init__(self, plan):
        self.R = tuple(plan['R']); self.box = tuple(plan['box']); self.act = tuple(plan['act_v'])
        self.geo = Geo(*plan['geo']); self.cc = plan['cc']
        self.alpha, self.ring, self.ac, self.rc = masks(self.R, self.box, self.act)
        self.gx, self.gy, self.gxc, self.gyc = grids(self.geo, self.R, self.cc)
        self.hole, self.hole_c = self.alpha > 0.02, self.ac > 0.02

    def warp(self, cb, depth):
        Yc, UVc = planes(cb, self.cc['ws'], self.cc['hs'], depth)
        return bilin(Yc, self.gx, self.gy), np.stack([bilin(UVc[c], self.gxc, self.gyc) for c in range(2)])

    def measure(self, Y, UV, cw, depth=None):
        """ring error + colour fit of C to V on the ring: luma gain/offset, chroma offsets."""
        wy, wuv = cw; r = self.ring; rc = self.rc
        unit = (1 if depth == 8 else 4) if depth is not None else (4 if float(Y.max()) > 255 else 1)
        # a gain needs contrast on the ring: on a flat ring (sky, wall) polyfit is ill-conditioned and clamps, and the
        # offset then compensates for a bogus gain -> gain 1 there (NaN marks "no usable gain" for the shot vote)
        if r.sum() > 20 and float(wy[r].std()) >= 6 * unit:
            a = float(np.polyfit(wy[r], Y[r], 1)[0]); a = float(np.clip(a, 0.85, 1.15)) if 0.85 < a < 1.15 else float('nan')
        else: a = float('nan')
        ag = 1.0 if np.isnan(a) else a
        b = float(np.median(Y[r] - ag * wy[r])) if r.any() else 0.0
        ou = [float(np.median(UV[c][rc] - wuv[c][rc])) if rc.any() else 0.0 for c in range(2)]
        e = float(np.abs(Y[r] - (ag * wy[r] + b)).mean()) if r.any() else 99.0
        means = (float(Y[r].mean()), float(wy[r].mean())) if r.any() else (0.0, 0.0)
        return e, a, b, ou, means

    def apply(self, Y, UV, mode, cw=None, col=None):
        """Y/UV are the R-region planes of V (modified copy returned). mode 1 = patch from C, 2 = soft fill."""
        A, AC = self.alpha, self.ac
        if mode == 1:
            a, b, ou = col; wy, wuv = cw
            Y = Y * (1 - A) + (a * wy + b) * A
            UV = np.stack([UV[c] * (1 - AC) + (wuv[c] + ou[c]) * AC for c in range(2)])
        elif mode == 2:
            Y = Y * (1 - A) + fill_hole(Y, self.hole) * A
            UV = np.stack([UV[c] * (1 - AC) + fill_hole(UV[c], self.hole_c) * AC for c in range(2)])
        return Y, UV


def parse_ranges(s, fps):
    out = []
    for part in filter(None, (s or '').split(',')):
        a, _, b = part.partition('-')
        def t(x):
            x = x.strip()
            if not x: return None
            sec = 0.0
            for p in x.split(':'): sec = sec * 60 + float(p)
            return sec
        ta, tb = t(a), t(b)
        out.append((int(round((ta or 0) * fps)), int(round(tb * fps)) if tb is not None else 1 << 40))
    return out


def workdir(args):
    if args.dir: d = workroot.check(args.dir)
    else:
        d = workroot.sub(args.video, 'mask_' + _tag(os.path.abspath(args.video).lower(), os.path.abspath(args.clean).lower(), args.box))
    os.makedirs(d, exist_ok=True); workroot.confine_temp(d); return d


# ------------------------------------------------------------------ commands
def find(args):
    """Static-overlay finder: pixels whose edges persist over ~300 frames spread through the film."""
    src = probe(args.video); act = active_area(src); w, h, ax, ay = act
    W = 480; Hs = even(round(h * W / w))
    edges = None; n = 0
    for f in np.linspace(0.03, 0.97, 300):
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{src["dur"] * f:.2f}', '-i', src['path'], '-frames:v', '1', '-map', '0:v:0',
                            '-vf', f'crop={w}:{h}:{ax}:{ay},scale={W}:{Hs}:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True)
        if len(r.stdout) != W * Hs: continue
        g = np.frombuffer(r.stdout, np.uint8).reshape(Hs, W).astype(np.float32)
        e = np.zeros_like(g); e[1:-1, 1:-1] = np.abs(g[1:-1, 2:] - g[1:-1, :-2]) + np.abs(g[2:, 1:-1] - g[:-2, 1:-1])
        e = e > 24; edges = e.astype(np.float32) if edges is None else edges + e; n += 1
    pers = edges / max(n, 1)
    mask = pers > 0.55
    seen = np.zeros_like(mask); boxes = []
    for y0 in range(Hs):
        for x0 in range(W):
            if mask[y0, x0] and not seen[y0, x0]:
                st = [(y0, x0)]; seen[y0, x0] = True; ys, xs = [], []
                while st:
                    y, x = st.pop(); ys.append(y); xs.append(x)
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            yy, xx = y + dy, x + dx
                            if 0 <= yy < Hs and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]: seen[yy, xx] = True; st.append((yy, xx))
                if len(ys) >= 12: boxes.append((min(xs), min(ys), max(xs), max(ys), len(ys)))
    sc = w / W; out = []
    for x0, y0, x1, y1, npx in sorted(boxes, key=lambda b: -b[4]):
        bx, by = even(ax + x0 * sc - 8), even(ay + y0 * sc - 8); bw, bh = even((x1 - x0 + 1) * sc + 16), even((y1 - y0 + 1) * sc + 16)
        if bw * bh > 0.15 * w * h: continue
        out.append((bx, by, bw, bh, npx))
    d = workroot.sub(args.video, 'maskfind_' + _tag(os.path.abspath(args.video).lower()))
    draw = ','.join(f'drawbox=x={b[0]}:y={b[1]}:w={b[2]}:h={b[3]}:color=red@0.9:t=3' for b in out[:6]) or 'null'
    for f in (0.25, 0.5, 0.75):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{src["dur"] * f:.1f}', '-i', src['path'], '-frames:v', '1', '-vf', draw,
                        os.path.join(d, f'logos_{int(f * 100)}.png')], capture_output=True)
    log(f'active picture {w}x{h} at {ax},{ay}; {n} frames sampled')
    for b in out[:6]: log(f'  candidate --box {b[0]},{b[1]},{b[2]},{b[3]}   ({b[4]} persistent edge px)')
    if not out: log('  no static overlay found (logo may be faint, animated, or not always on screen)')
    log(f'marked frames: {d}\\logos_25.png, logos_50.png, logos_75.png')


def plan(args):
    t0 = time.time()
    V, Cs = probe(args.video), probe(args.clean)
    if abs(float(V['fps']) - float(Cs['fps'])) > 0.01:
        raise SystemExit(f'frame rates differ ({float(V["fps"]):.3f} vs {float(Cs["fps"]):.3f}): put the clean copy on the '
                         'same frame rate first (e.g. retime it with the pipeline), then mask')
    fps = float(V['fps']); d = workdir(args)
    box = tuple(int(x) for x in args.box.split(','))
    log('active areas ...'); av, ac = active_area(V), active_area(Cs)
    log(f'  video {av[0]}x{av[1]} at {av[2]},{av[3]}; clean {ac[0]}x{ac[1]} at {ac[2]},{ac[3]}')
    TV, TC = thumbs(V, av), thumbs(Cs, ac)
    log('frame map ...'); cidx, cost, nomatch = frame_map(TV, TC, fps); nv = len(TV)
    cuts = shot_cuts(TV)
    log(f'  {np.mean(cidx >= 0) * 100:.1f}% of frames found in the clean copy; {len(cuts) - 1} shots')
    log('geometry ...'); geo, gerr, npairs = fit_geometry(V, Cs, av, ac, box, cidx, cost, fps)
    log(f'  V = {geo.sx:.5f}*Cx {geo.tx:+.2f}, {geo.sy:.5f}*Cy {geo.ty:+.2f}  (residual {gerr:.2f} levels on {npairs} frames)')
    bx, by, bw, bh = box; mg = FEATHER + RINGW + 4
    R = (even(max(0, bx - mg)), even(max(0, by - mg)), min(V['w'], even(bx + bw + mg + 1)), min(V['h'], even(by + bh + mg + 1)))
    cc = c_crop(geo, R, Cs)
    P = dict(video=os.path.abspath(args.video), clean=os.path.abspath(args.clean), box=list(box), R=list(R), act_v=list(av),
             act_c=list(ac), geo=geo.as_list(), cc=cc, fps=fps, frames=nv)
    pt = Patcher(P); unit = 1 if V['depth'] == 8 else 4
    # ---- measure every frame (decode of the two small crops only)
    log('measuring the logo area in every frame ...')
    rw, rh = R[2] - R[0], R[3] - R[1]
    rv = Reader(V, rw, rh, f'crop={rw}:{rh}:{R[0]}:{R[1]}')
    rc = Reader(Cs, cc['ws'], cc['hs'], cc['vf'])
    E = np.full(nv, 99.0, np.float32); COL = np.zeros((nv, 4), np.float32); M = np.zeros((nv, 2), np.float32)
    samples = {}; every = max(1, nv // 200)
    for i in range(nv):
        bv = rv.get(i)
        if bv is None: continue
        Y, UV = planes(bv, rw, rh, V['depth'])
        if cidx[i] >= 0:
            cb = rc.get(int(cidx[i]))
            if cb is not None:
                cw = pt.warp(cb, Cs['depth']); e, a, b, ou, mm = pt.measure(Y, UV, cw, depth=V['depth'])
                E[i] = e / unit; COL[i] = (a, b, ou[0], ou[1]); M[i] = mm
                if i % every == 0 or (E[i] > RING_MAX and i % 48 == 0 and len(samples) < 600): samples[i] = (bv, cb)
        if i % every == 0 and i not in samples: samples[i] = (bv, None)
        if i % int(600 * fps) == 0: log(f'  {i / fps / 60:6.1f} min  ({(time.time() - t0) / 60:.1f} min elapsed)')
    rv.close(); rc.close()
    # ---- decisions per shot
    excl = parse_ranges(args.exclude, fps)
    mode = np.zeros(nv, np.int8); shots = []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        fr = np.arange(s0, s1); ex = np.zeros(len(fr), bool)
        for a, b in excl: ex |= (fr >= a) & (fr < b)
        if ex.all(): shots.append((s0, s1, 0, 1.0)); continue
        rate = float(np.mean(E[fr[~ex]] <= RING_MAX)); m = 1 if rate >= PASS_RATE else 2
        mode[fr[~ex]] = m; shots.append((s0, s1, m, rate))
        if m == 1:                                 # smooth colour inside the shot (no flicker): shot-median gain from
            sel = fr[~ex]; good = sel[E[sel] <= RING_MAX]  # frames with a usable gain (else 1), every frame's offset
            ga = COL[good, 0]; ga = ga[~np.isnan(ga)]      # re-derived for THAT gain from its ring means, then
            g = float(np.median(ga)) if len(ga) >= max(3, len(good) // 4) else 1.0   # median-filtered over 9 frames
            COL[sel, 0] = g; COL[sel, 1] = M[sel, 0] - g * M[sel, 1]
            for c in (1, 2, 3):
                v = COL[sel, c].copy(); COL[sel, c] = [np.median(v[max(0, k - 4):k + 5]) for k in range(len(v))]
    COL[:, 0][np.isnan(COL[:, 0])] = 1.0           # soft-fill / unmatched frames: never let a NaN gain reach render
    np.save(os.path.join(d, 'mode.npy'), mode); np.save(os.path.join(d, 'cidx.npy'), cidx); np.save(os.path.join(d, 'col.npy'), COL)
    np.save(os.path.join(d, 'ring_err.npy'), E); np.save(os.path.join(d, 'ring_means.npy'), M)
    P.update(exclude=args.exclude or '', depth_v=V['depth'], depth_c=Cs['depth'], created=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(P, open(os.path.join(d, 'plan.json'), 'w'), indent=1)
    # ---- report + before/after images
    imgs = report_images(P, pt, samples, mode, COL, V, Cs, d)
    nm = lambda m: int((mode == m).sum())
    lines = [f'# Logo mask plan', '', f'- video: `{V["path"]}`', f'- clean: `{Cs["path"]}`', f'- box: {box} (R region {R})',
             f'- geometry: V = {geo.sx:.5f}*Cx {geo.tx:+.2f}, {geo.sy:.5f}*Cy {geo.ty:+.2f}; fit residual {gerr:.2f} levels',
             f'- frames: {nv}; in clean copy {np.mean(cidx >= 0) * 100:.1f}%; shots {len(shots)}',
             f'- **patched from the clean copy: {nm(1)} frames; soft fill: {nm(2)} frames ({nm(2) / fps:.1f} s); untouched (excluded): {nm(0)}**',
             f'- ring check: median {np.median(E[mode == 1]) if nm(1) else 0:.2f} levels (limit {RING_MAX}); a shot is patched when >= {int(PASS_RATE * 100)}% of its frames pass', '',
             '## Soft-filled shots (the clean copy lacks them or disagrees around the logo)', '']
    for s0, s1, m, rate in shots:
        if m == 2: lines.append(f'- {s0 / fps / 60:7.2f}-{s1 / fps / 60:7.2f} min ({(s1 - s0) / fps:5.1f} s)  pass rate {rate * 100:3.0f}%'
                                + ('  (not in clean copy)' if (cidx[s0:s1] < 0).mean() > 0.5 else ''))
    lines += ['', f'Before/after images (left = video as it is, right = result): {imgs}', '',
              'Check the images and a preview slice before the full render:',
              '`HS mask --video ... --clean ... --box ... --preview <seconds> --seconds 20`']
    open(os.path.join(d, 'mask_plan.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    log('\n'.join(lines[6:9]))
    log(f'PLAN DONE in {(time.time() - t0) / 60:.1f} min. Report: {os.path.join(d, "mask_plan.md")}')


def report_images(P, pt, samples, mode, COL, V, Cs, d):
    """Contact sheets: R region of V before | after (2x zoom), patched samples and soft-fill samples."""
    R = P['R']; rw, rh = R[2] - R[0], R[3] - R[1]; out = []
    def sheet(idx, name):
        if not idx: return
        tiles = []
        for i in idx:
            bv, cb = samples[i]; Y, UV = planes(bv, rw, rh, V['depth'])
            if mode[i] == 1 and cb is not None:
                Y2, UV2 = pt.apply(Y, UV, 1, pt.warp(cb, Cs['depth']), (COL[i, 0], COL[i, 1], COL[i, 2:]))
            else: Y2, UV2 = pt.apply(Y, UV, int(mode[i]) or 0)
            tiles.append((np.concatenate([Y, Y2], 1), np.concatenate([UV, UV2], 2)))
        cols = 3; rows = (len(tiles) + cols - 1) // cols; th, tw = tiles[0][0].shape
        SY = np.full((rows * (th + 4), cols * (tw + 4)), 16 * (1 if V['depth'] == 8 else 4), np.float32)
        SUV = np.full((2, SY.shape[0] // 2, SY.shape[1] // 2), 128 * (1 if V['depth'] == 8 else 4), np.float32)
        for n, (ty, tuv) in enumerate(tiles):
            r, c = divmod(n, cols); y0, x0 = r * (th + 4), c * (tw + 4)
            SY[y0:y0 + th, x0:x0 + tw] = ty; SUV[:, y0 // 2:y0 // 2 + th // 2, x0 // 2:x0 // 2 + tw // 2] = tuv
        SY = np.repeat(np.repeat(SY, 2, 0), 2, 1); SUV = np.repeat(np.repeat(SUV, 2, 1), 2, 2)
        if V['depth'] > 8: SY, SUV = SY / 4, SUV / 4
        raw = np.concatenate([np.clip(np.round(SY), 0, 255).astype(np.uint8).ravel(), np.clip(np.round(SUV), 0, 255).astype(np.uint8).ravel()])
        f = os.path.join(d, name)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{SY.shape[1]}x{SY.shape[0]}',
                        '-color_range', 'tv', '-colorspace', 'bt709', '-i', '-', '-frames:v', '1', f], input=raw.tobytes(), capture_output=True)
        out.append(f)
    ks = sorted(samples)
    pat = [i for i in ks if mode[i] == 1 and samples[i][1] is not None]
    fil = [i for i in ks if mode[i] == 2]
    sheet([pat[j] for j in np.linspace(0, len(pat) - 1, min(12, len(pat))).astype(int)] if pat else [], 'mask_patched.png')
    sheet([fil[j] for j in np.linspace(0, len(fil) - 1, min(12, len(fil))).astype(int)] if fil else [], 'mask_softfill.png')
    return ', '.join(out) or '(none)'


def render(args, preview=None):
    d = workdir(args); pf = os.path.join(d, 'plan.json')
    if not os.path.exists(pf): raise SystemExit('no plan yet: run `mask` (without --render/--preview) first and check its report')
    P = json.load(open(pf)); V, Cs = probe(P['video']), probe(P['clean'])
    mode, cidx, COL = np.load(os.path.join(d, 'mode.npy')), np.load(os.path.join(d, 'cidx.npy')), np.load(os.path.join(d, 'col.npy'))
    pt = Patcher(P); fps = P['fps']; nv = P['frames']; R = P['R']; rw, rh = R[2] - R[0], R[3] - R[1]
    f0, f1 = (int(preview[0] * fps), min(nv, int((preview[0] + preview[1]) * fps))) if preview else (0, nv)
    crop = tuple(int(x) for x in args.crop.split(':')) if args.crop else (V['w'], V['h'], 0, 0)
    cw_, ch_, cx_, cy_ = crop
    if cw_ % 2 or ch_ % 2 or cx_ % 2 or cy_ % 2: raise SystemExit('--crop values must be even')
    out = args.out or os.path.splitext(P['video'])[0] + ('.mask-preview.mkv' if preview else '.logo-masked.mkv')
    out = os.path.abspath(out)                      # the encoder runs with cwd = work dir
    vid = out if preview else os.path.join(d, 'video_only.mkv')
    if os.path.exists(out): raise SystemExit(f'output exists: {out}')
    w, h, dv = V['w'], V['h'], V['depth']
    first_c = int(cidx[f0:f1][cidx[f0:f1] >= 0].min()) if (cidx[f0:f1] >= 0).any() else 0
    pin = 'yuv420p' if dv == 8 else 'yuv420p10le'; dt = np.uint8 if dv == 8 else np.uint16; mx = 255 if dv == 8 else 1023
    xp = 'aq-mode=3:no-sao=1:deblock=-1,-1:psy-rd=2.0:psy-rdoq=1.0:log-level=error'
    br = getattr(args, 'bitrate', None)
    passes = [1, 2] if br else [None]               # 2-pass: the same patched picture is fed to both passes
    stf = os.path.join(d, 'x265_2pass' + ('_preview' if preview else '') + '.log')
    for ps in passes:
        rate = ['-b:v', f'{int(br)}k'] if br else ['-crf', str(args.crf)]
        if ps: xps = f'{xp}:pass={ps}:stats={os.path.basename(stf)}'    # encoder runs with cwd = work dir
        else: xps = xp
        dst = (['-f', 'matroska', 'NUL'] if os.name == 'nt' else ['-f', 'matroska', '/dev/null']) if ps == 1 else [vid]
        log(f'encode {"pass " + str(ps) if ps else "(crf " + str(args.crf) + ")"} ...')
        stats = _encode_pass(V, Cs, P, pt, mode, cidx, COL, R, f0, f1, first_c, fps, crop, pin, dt, mx, w, h,
                             ['-c:v', 'libx265', '-preset', args.preset, *rate, '-pix_fmt', 'yuv420p10le', '-x265-params', xps,
                              '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv', *dst],
                             cwd=d)
    n = int(json.loads(_run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_packets', '-of', 'json', vid]).stdout)['streams'][0]['nb_read_packets'])
    if n != f1 - f0: raise SystemExit(f'encoded {n} frames, expected {f1 - f0}')
    if preview:
        log(f'PREVIEW DONE: {out}  ({n} frames from {preview[0]:.1f} s)  {stats}'); return
    # mux: V's own audio/subs/chapters, keeping their offset to V's picture
    voff = V['vstart'] - V['minstart']
    subc = ['-c:s', 'srt'] if out.lower().endswith('.mkv') and any(s.get('codec_name') == 'mov_text' for s in V['streams']) else []
    cmd = ['ffmpeg', '-v', 'error', '-itsoffset', f'{voff:.6f}', '-i', vid, '-i', P['video'], '-map', '0:v:0', '-map', '1:a?', '-map', '1:s?',
           '-map_chapters', '1', '-c', 'copy', *subc, '-disposition:v:0', 'default', out]
    _run(cmd)
    log(f'RENDER DONE: {out}  ({n} frames)  {stats}')


def _encode_pass(V, Cs, P, pt, mode, cidx, COL, R, f0, f1, first_c, fps, crop, pin, dt, mx, w, h, enc_args, cwd=None):
    """One encode of frames f0..f1 of V with the logo patched per the plan, piped raw into ffmpeg/x265."""
    cw_, ch_, cx_, cy_ = crop
    rv = Reader(V, w, h, None, f0, keep=2); rc = Reader(Cs, P['cc']['ws'], P['cc']['hs'], P['cc']['vf'], first_c)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pin, '-s', f'{cw_}x{ch_}',
                            '-framerate', str(Fraction(fps).limit_denominator(1001)), '-color_range', 'tv', '-colorspace', 'bt709',
                            '-color_primaries', 'bt709', '-color_trc', 'bt709', '-i', '-', *enc_args],
                           stdin=subprocess.PIPE, bufsize=w * h * 4, cwd=cwd)
    t0 = time.time(); stats = {'patched': 0, 'soft fill': 0, 'untouched': 0, 'missing clean frame -> fill': 0, 'pts hole -> repeat': 0}
    prev = None
    for i in range(f0, f1):
        b = rv.get(i)
        if b is None and not rv.eof and prev is not None:   # pts hole in the video (frame never existed): repeat the
            b = prev; stats['pts hole -> repeat'] += 1     # previous one so the timeline keeps the source's length
        if b is None: raise SystemExit(f'video frame {i} could not be read (decode ended early)')
        prev = b
        f = np.frombuffer(b, dt)
        Y = f[:w * h].reshape(h, w).astype(np.float32); UV = f[w * h:].reshape(2, h // 2, w // 2).astype(np.float32)
        m = int(mode[i]); ys, xs = slice(R[1], R[3]), slice(R[0], R[2]); cys, cxs = slice(R[1] // 2, R[3] // 2), slice(R[0] // 2, R[2] // 2)
        if m == 1:
            cb = rc.get(int(cidx[i]))
            if cb is None: m = 2; stats['missing clean frame -> fill'] += 1
            else:
                Y[ys, xs], UV[:, cys, cxs] = pt.apply(Y[ys, xs], UV[:, cys, cxs], 1, pt.warp(cb, Cs['depth']), (COL[i, 0], COL[i, 1], COL[i, 2:]))
                stats['patched'] += 1
        if m == 2:
            Y[ys, xs], UV[:, cys, cxs] = pt.apply(Y[ys, xs], UV[:, cys, cxs], 2); stats['soft fill'] += 1
        if m == 0: stats['untouched'] += 1
        Y = Y[cy_:cy_ + ch_, cx_:cx_ + cw_]; UV = UV[:, cy_ // 2:(cy_ + ch_) // 2, cx_ // 2:(cx_ + cw_) // 2]
        enc.stdin.write(np.concatenate([np.clip(np.round(Y), 0, mx).astype(dt).ravel(), np.clip(np.round(UV), 0, mx).astype(dt).ravel()]).tobytes())
        if (i - f0) % int(fps * 300) == 0 and i > f0:
            r = (i - f0) / (time.time() - t0); log(f'  {i / fps / 60:6.1f} min  {r:.1f} fps  eta {(f1 - i) / r / 60:.0f} min  {stats}')
    enc.stdin.close(); rc_ = enc.wait(); rv.close(); rc.close()
    if rc_: raise SystemExit(f'encoder failed ({rc_})')
    return stats
