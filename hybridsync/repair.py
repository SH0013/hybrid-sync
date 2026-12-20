"""Repair of a damaged stretch of the video source (V) from the audio source (A): e.g. reels that came from a worn
print (faded colour, dust, heavy grain) while A has a clean transfer of the same frames.

Per V frame, with A's matched frame registered onto it (section geometry + per-frame phase correlation):
  dust:   specks that are on one frame only (the frames either side agree with each other) are filled from them
  colour: a colour guided filter on a 1/4-size grid fits out = M(x) * V + b(x) against A, so tone and colour come
          from A frame by frame while all of V's detail stays; where V has no local detail M falls back to the
          frame's global colour matrix. M and b are averaged over +-2 frames within a shot (no flicker, no
          change at a cut)
  grain:  light hqdn3d of the repaired frames only
Shots with no usable A match are logged to work/repair_shots.tsv.
Config: [video] repair = [[start_s, end_s], ...] on V's clock (edges should sit on cuts; `repair-scan` reports them).
"""
import json, os, subprocess, threading, queue
import numpy as np
import cv2
from .util import frame_pipe, read_exact, log, write_report, hms, FILM
from . import match

LS = 4                       # colour model grid = 1/LS of V's active picture
R = 6                        # guided-filter radius on that grid (24 px at 1080p)
EPS = 2e-3                   # local variance below which a pixel follows the frame's global colour matrix
TW = np.array([1, 2, 3, 2, 1], np.float32)      # temporal weights of the colour model (frames -2..+2, same shot)
CUT = 25                     # fingerprint change that marks a hard cut (match.CUT)
WARM = 12                    # frames decoded before the first output frame (dust neighbours, denoiser history)
SPOT_T, SPOT_AGREE = 0.05, 0.03                 # dust: deviation from both neighbours / neighbours' agreement
SPOT_MIN, SPOT_MAX, SPOT_SIDE = 3, 600, 40       # dust blob: area range (px), longest side (px)
SPOT_RING = 0.015                               # max neighbour mismatch just around a speck (motion estimate trusted)
SPOT_PEAK = 0.065                               # a blob's strongest pixel must be this far outside both neighbours (grain is not dust)
DENOISE = 'hqdn3d=1.5:2:3:4'


def ranges(prj):
    """[video] repair as V frame ranges [k0, k1)."""
    return [(int(round(a * FILM)), int(round(b * FILM))) for a, b in prj.cfg['video'].get('repair', [])]


def _rgb48(src, m):
    return f'scale=in_range=tv:in_color_matrix={m}:out_range=pc:flags=accurate_rnd,format=rgb48le'


def _box(x):
    return cv2.boxFilter(x, -1, (2 * R + 1, 2 * R + 1), borderType=cv2.BORDER_REFLECT)


REF_SEARCH = 2                  # reference frames tried on each side of the aligned one (best picture match wins)
BLEED_GUARD = True              # where the reference does not line up with the picture, use the frame's global colour map


def _registration(a, b, k=9):
    """0..1 per pixel: how well the reference b lines up with the picture a around that pixel. Windows with no structure
    count as fine (nothing to leak across); structured windows need a good local correlation."""
    f = lambda x: cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)
    ma, mb = f(a), f(b); va, vb = f(a * a) - ma * ma, f(b * b) - mb * mb; cov = f(a * b) - ma * mb
    ncc = cov / np.sqrt(np.maximum(va * vb, 1e-12))
    tex = np.clip((np.sqrt(np.maximum(va, 0)) - 0.012) / 0.02, 0, 1)         # 0 in flat windows, 1 where there is real structure
    good = np.clip((ncc - 0.4) / 0.35, 0, 1)
    return cv2.GaussianBlur(1 - tex * (1 - good), (0, 0), 1.2)


def guided(I, P, conf=None):
    """Colour guided filter (He et al.): per-pixel 3x3 matrix + offset taking I to P, regularised towards the
    frame's global matrix. conf (0..1 per pixel, see _registration) pulls the model back to the global matrix where the
    reference is not trusted, so colour cannot bleed across edges. -> (LH, LW, 12): M[c][k] row-major, then b[c]."""
    h, w, _ = I.shape
    mI = np.dstack([_box(I[..., k]) for k in range(3)]); mP = np.dstack([_box(P[..., c]) for c in range(3)])
    S = np.empty((h, w, 3, 3), np.float32); C = np.empty((h, w, 3, 3), np.float32)
    for k in range(3):
        for l in range(k, 3):
            S[..., k, l] = S[..., l, k] = _box(I[..., k] * I[..., l]) - mI[..., k] * mI[..., l]
        for c in range(3):
            C[..., k, c] = _box(I[..., k] * P[..., c]) - mI[..., k] * mP[..., c]
    Ig = I.reshape(-1, 3)[::7]; Pg = P.reshape(-1, 3)[::7]
    Ig = Ig - Ig.mean(0); Pg = Pg - Pg.mean(0)
    X0 = np.linalg.solve(Ig.T @ Ig / len(Ig) + 1e-3 * np.eye(3), Ig.T @ Pg / len(Ig) + 1e-3 * np.eye(3))
    X = np.linalg.solve(S + EPS * np.eye(3, dtype=np.float32), C + EPS * X0.astype(np.float32))     # [k][c]
    b = mP - np.einsum('hwk,hwkc->hwc', mI, X)
    if conf is not None:
        cf = conf.astype(np.float32)
        bg = (P.reshape(-1, 3)[::7].mean(0) - I.reshape(-1, 3)[::7].mean(0) @ X0).astype(np.float32)
        X = cf[..., None, None] * X + (1 - cf[..., None, None]) * X0.astype(np.float32)
        b = cf[..., None] * b + (1 - cf[..., None]) * bg
    out = np.concatenate([X.transpose(0, 1, 3, 2).reshape(h, w, 9), b], 2)
    return np.dstack([_box(out[..., i]) for i in range(12)])


def _pack(planes):
    """3 float planes (0..1) -> interleaved rgb48le bytes."""
    return cv2.merge([cv2.min(cv2.max(cv2.multiply(x, 65535.0), 0.0), 65535.0).astype(np.uint16) for x in planes]).tobytes()


class Frame:
    """V frame as 3 float32 planes (R, G, B; 0..1), the blurred luma the dust check uses and a half-size 8-bit luma for
    motion estimation."""

    def __init__(self, b, W, H, dust=True):
        self.p = [x.astype(np.float32) * (1 / 65535) for x in cv2.split(np.frombuffer(b, np.uint16).reshape(H, W, 3))]
        self.W, self.H = W, H
        self._y = self._small = None

    @property
    def y(self):                                 # blurred luma, only built when a detector asks for it
        if self._y is None:
            y = cv2.addWeighted(cv2.addWeighted(self.p[0], 0.25, self.p[2], 0.25, 0), 1, self.p[1], 0.5, 0)
            self._y = cv2.GaussianBlur(y, (0, 0), 1.0)
        return self._y

    @property
    def small(self):
        if self._small is None:
            y = cv2.addWeighted(cv2.addWeighted(self.p[0], 0.25, self.p[2], 0.25, 0), 1, self.p[1], 0.5, 0)
            self._small = (cv2.resize(y, (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
        return self._small


_TLS = threading.local()                         # a DIS flow object is not thread-safe: one per thread


def _onto(Ft, Fo):
    """Pixel maps that pull frame Fo onto Ft's grid (dense optical flow at half size, upsampled)."""
    if not hasattr(_TLS, 'dis'):
        _TLS.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f = _TLS.dis.calc(Ft.small, Fo.small, None)
    H, W = Ft.H, Ft.W
    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) * 2
    gx, gy = _grid(W, H)
    return gx + f[..., 0], gy + f[..., 1]


_GRIDS = {}


def _grid(W, H):
    """Pixel-coordinate maps for a frame size, built once (building them per call cost as much as the flow itself)."""
    if (W, H) not in _GRIDS:
        _GRIDS[(W, H)] = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return _GRIDS[(W, H)]


SPOT_BIG_AREA, SPOT_BIG_SIDE = SPOT_MAX, SPOT_SIDE      # no blotch bigger than dust: a large blob that is only on one frame is usually a fast mover
_DISK5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_DISK7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_DISK11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_DISK15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
_warp = lambda img, mx, my: cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def find_specks(Fa, Ft, Fb, offs=(-1, 1), permissive=False, rejects=None, fa=None, fb=None):
    """Dust that is on Ft only. Fa and Fb are two other frames of the same shot (normally t-1 and t+1; at a shot edge
    both on the same side, `offs` says which frame offsets they are). Each is motion-compensated onto Ft with optical flow;
    a speck is a compact blob where Ft departs from both the same way while they agree with each other (real motion makes
    them disagree or follows it), and the ring around it lines up with both (the motion estimate is good right there).
    -> list of dicts: x, y, w, h, m (packed blob mask), nbo (frame offset of the best neighbour), dx, dy (where to sample
    it), err (ring mismatch), area. `permissive` skips the ring check (used to count what a strict pass leaves behind)."""
    (ax, ay), (bx, by) = fa or _onto(Ft, Fa), fb or _onto(Ft, Fb)       # fa/fb: flows already computed by the caller
    ya, yb = _warp(Fa.y, ax, ay), _warp(Fb.y, bx, by)
    hi = np.maximum(ya, yb); lo = np.minimum(ya, yb)
    m = (((Ft.y - hi > SPOT_T) | (lo - Ft.y > SPOT_T)) & (hi - lo < SPOT_AGREE)).astype(np.uint8)
    m[:4] = 0; m[-4:] = 0; m[:, :4] = 0; m[:, -4:] = 0          # picture edge: the bar boundary shimmers, never dust
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    w_, h_, a_ = st[:, 2], st[:, 3], st[:, 4]
    side = np.maximum(w_, h_)
    cand = np.flatnonzero((a_ >= SPOT_MIN) & (a_ <= SPOT_BIG_AREA) & (side <= SPOT_BIG_SIDE) & (a_ >= 0.25 * w_ * h_))
    cand = cand[cand > 0]                 # dust is a compact blob; thin lines are moving edges
    if len(cand) and not permissive:
        # most blobs at the detection threshold are just grain: keep those whose peak is clearly above it (vectorised)
        ys, xs = np.nonzero(m)                                   # only the few pixels that passed the threshold
        peak = np.zeros(n, np.float32)
        np.maximum.at(peak, lab[ys, xs], np.maximum(Ft.y[ys, xs] - hi[ys, xs], lo[ys, xs] - Ft.y[ys, xs]))
        cand = cand[peak[cand] >= SPOT_PEAK]
    H, W = m.shape; out = []
    for i in cand:
        x, y, w, h = (int(v) for v in st[i, :4])
        big = a_[i] > SPOT_MAX or side[i] > SPOT_SIDE
        rad = 7 if a_[i] <= 30 else (15 if a_[i] <= 150 else 31)      # how far from the blob a similar feature in a neighbour counts
        mg = max(9, rad // 2 + 2)
        x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(W, x + w + mg), min(H, y + h + mg)
        b = (slice(y0, y1), slice(x0, x1))
        blob = (lab[b] == i).astype(np.uint8)
        ring = (cv2.dilate(blob, _DISK15) > 0) & (cv2.dilate(blob, _DISK5) == 0)
        if not ring.any():
            continue
        ea = float(np.abs(Ft.y[b] - ya[b])[ring].mean()); eb = float(np.abs(Ft.y[b] - yb[b])[ring].mean())
        err = (ea + eb) / 2
        if not permissive and err >= SPOT_RING * (0.6 if big else 1.0):
            if rejects is not None: rejects.append((x, y, w, h, round(err, 4), int(a_[i])))
            continue                      # (a big blotch needs the neighbours to match very well around it)
        if not permissive:
            # real dust has nothing like it NEAR that spot in the neighbours; a sharp letter or edge the flow is a pixel off on does
            yt = Ft.y[b]; mb = float(yt[blob > 0].mean()); mr = float(yt[ring].mean()); c = abs(mb - mr)
            nr = cv2.dilate(blob, _DISK7 if rad == 7 else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad, rad))) > 0
            if mb > mr: near_feat = max(float(ya[b][nr].max()), float(yb[b][nr].max())) - mr > 0.7 * c
            else: near_feat = mr - min(float(ya[b][nr].min()), float(yb[b][nr].min())) > 0.7 * c
            if near_feat:
                if rejects is not None: rejects.append((x, y, w, h, round(err, 4), int(a_[i])))
                continue
        k = 0 if ea <= eb else 1
        gx = np.arange(x0, x1, dtype=np.float32)[None, :]; gy = np.arange(y0, y1, dtype=np.float32)[:, None]
        mx, my = (ax, ay) if k == 0 else (bx, by)
        out.append(dict(x=x, y=y, w=w, h=h, m=np.packbits((lab[y:y + h, x:x + w] == i)).tobytes(), nbo=offs[k],
                        dx=float((mx[b] - gx)[ring].mean()), dy=float((my[b] - gy)[ring].mean()), err=err, area=int(a_[i])))
    return out


def _same_spot(s, q, pad=4):
    return (abs((s['x'] + s['w'] / 2) - (q['x'] + q['w'] / 2)) < (s['w'] + q['w']) / 2 + pad
            and abs((s['y'] + s['h'] / 2) - (q['y'] + q['h'] / 2)) < (s['h'] + q['h']) / 2 + pad)


def find_all(raw, t, shot, rejects=None, fl=None, Ft=None, first_only=False):
    """Every speck of frame t. The normal pass uses t-1 and t+1 (the first/last frame of a shot the two frames on the side
    that has them). Specks that last two frames cannot be seen that way (one neighbour has them too), so two more passes
    compare against t-1 / t+2 (speck on t and t+1) and t-2 / t+1 (speck on t-1 and t). The flows are computed once (`fl`
    lets a later round reuse them; `Ft` is then the partly cleaned frame). `raw` maps frame -> Frame, `shot` frame -> shot."""
    ok = lambda o: (t + o) in raw and shot.get(t + o) == shot[t]
    fl = {} if fl is None else fl
    src = raw[t]
    Ft = Ft or src
    flow = lambda o: fl.setdefault(o, _onto(src, raw[t + o]))
    passes = []
    if ok(-1) and ok(1): passes.append((-1, 1))
    elif ok(1) and ok(2): passes.append((1, 2))
    elif ok(-1) and ok(-2): passes.append((-1, -2))
    if ok(-1) and ok(2) and (-1, 1) in passes: passes.append((-1, 2))
    if ok(-2) and ok(1) and (-1, 1) in passes: passes.append((-2, 1))
    if first_only: passes = passes[:1]
    out = []
    for i, (oa, ob) in enumerate(passes):
        for s in find_specks(raw[t + oa], Ft, raw[t + ob], (oa, ob), rejects=rejects if i == 0 else None, fa=flow(oa), fb=flow(ob)):
            if not any(_same_spot(s, q) for q in out): out.append(s)
    return out


def find_all_rounds(raw, t, shot, rejects=None, rounds=3):
    """find_all, repeated on the frame with the specks found so far already filled: a speck sitting next to another one
    fails the ring check (its ring contains the other speck) and only shows once the others are gone."""
    fl = {}
    sp = find_all(raw, t, shot, rejects, fl)
    for _ in range(rounds - 1):
        if not sp: break
        Fc = _frame_of(fill_specks(raw[t], {o: raw.get(t + o) for o in {s['nbo'] for s in sp}}, sp, seed=t), raw[t].W, raw[t].H)
        more = [s for s in find_all(raw, t, shot, None, fl, Ft=Fc, first_only=True) if not any(_same_spot(s, q) for q in sp)]
        if not more: break
        sp = sp + more
    return sp


def _frame_of(planes, W, H):
    F = Frame.__new__(Frame); F.p = planes; F.W, F.H = W, H; F._y = F._small = None
    return F


def fill_specks(Ft, nbs, specks, seed=0):
    """Fill specks so the repair cannot be seen. The patch is a piece of ONE real neighbouring frame (its own grain,
    not an average with less grain), moved to where the speck is, brightness/colour shifted by the mean difference on
    the ring around it, and blended with a feathered mask wider than the speck (no edge, no halo). Done on the raw frame,
    before the film-wide denoise and sharpen, so the same filtering touches the patch and everything around it.
    `nbs` maps a frame offset to its Frame. -> planes (the input planes untouched when there is nothing to fill)."""
    if not specks:
        return Ft.p
    H, W = Ft.H, Ft.W; out = [x.copy() for x in Ft.p]
    for s in specks:
        x, y, w, h = s['x'], s['y'], s['w'], s['h']; N = nbs.get(s['nbo'])
        if N is None:
            continue
        x0, y0, x1, y1 = max(0, x - 10), max(0, y - 10), min(W, x + w + 10), min(H, y + h + 10)
        rw, rh = x1 - x0, y1 - y0
        blob = np.zeros((rh, rw), np.uint8)
        blob[y - y0:y - y0 + h, x - x0:x - x0 + w] = np.unpackbits(np.frombuffer(s['m'], np.uint8))[:w * h].reshape(h, w)
        ring = (cv2.dilate(blob, _DISK11) > 0) & (cv2.dilate(blob, _DISK5) == 0)
        mk = np.minimum(1.0, cv2.GaussianBlur(cv2.dilate(blob, _DISK7).astype(np.float32), (0, 0), 1.5) * 1.3)
        gxm = (np.arange(x0, x1, dtype=np.float32)[None, :] + np.float32(s['dx'])) * np.ones((rh, 1), np.float32)
        gym = (np.arange(y0, y1, dtype=np.float32)[:, None] + np.float32(s['dy'])) * np.ones((1, rw), np.float32)
        rng = np.random.default_rng((seed * 1000003 + x * 2003 + y * 7) & 0xFFFFFFFF)       # same fill every time it is made
        inner = mk > 0.5
        for c in range(3):
            o = out[c][y0:y1, x0:x1]
            patch = cv2.remap(N.p[c], gxm, gym, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if ring.any():
                patch = patch + float((o - patch)[ring].mean())
            # moving a patch by a fraction of a pixel smooths it: put back the grain that is missing, so it is exactly as
            # grainy as the pixels around it
            if ring.any() and inner.sum() >= 16:
                s_ring = float((o - cv2.GaussianBlur(o, (0, 0), 2.0))[ring].std())
                s_patch = float((patch - cv2.GaussianBlur(patch, (0, 0), 2.0))[inner].std())
                if s_ring > s_patch:
                    nz = cv2.GaussianBlur(rng.standard_normal((rh, rw)).astype(np.float32), (0, 0), 0.6)
                    patch = patch + nz / (nz.std() + 1e-6) * np.float32(np.sqrt(s_ring ** 2 - s_patch ** 2))
            o += mk * (patch - o)
    return out


def despeckle(Fp, Ft, Fn):
    """find_specks + fill_specks on t-1 / t / t+1. -> (planes, number of specks)."""
    sp = find_specks(Fp, Ft, Fn)
    return fill_specks(Ft, {-1: Fp, 1: Fn}, sp), len(sp)


class DustCache:
    """Speck lists written by `dust-scan`: work/dust/<a>_<b>.pkl = {frame: [speck, ...]} for V frames a..b."""

    def __init__(self, prj, sub='dust'):
        import glob, re
        self.blocks = []
        for f in glob.glob(prj.w(sub, '*.pkl')):
            m = re.match(r'(\d+)_(\d+)\.pkl$', os.path.basename(f))
            if m: self.blocks.append((int(m.group(1)), int(m.group(2)), f))
        self.blocks.sort(); self.cur = None

    def get(self, t):
        for a, b, f in self.blocks:
            if a <= t < b:
                if self.cur is None or self.cur[0] != f:
                    import pickle
                    self.cur = (f, pickle.load(open(f, 'rb'))['frames'])
                return self.cur[1].get(t, [])
        return None                      # not scanned: detect on the fly


class _Denoise:
    """rgb48 in -> hqdn3d -> yuv420p10le out (V's matrix, tv range), in order, on a reader thread."""

    def __init__(self, W, H, matrix, denoise=DENOISE):
        self.fs = W * H * 3
        self.p = subprocess.Popen(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{W}x{H}', '-i', '-',
                                   '-vf', f'scale=out_color_matrix={matrix}:out_range=tv:flags=accurate_rnd,format=yuv444p16le,'
                                   + (f'{denoise},' if denoise else '') + 'format=yuv420p10le', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=10 ** 7)
        self.q = queue.Queue()               # unbounded: the caller drains it after every write, so it stays short
        self.t = threading.Thread(target=self._read, daemon=True); self.t.start()

    def _read(self):
        while True:
            b = read_exact(self.p.stdout, self.fs)
            self.q.put(b)
            if b is None: return

    def kill(self):
        try: self.p.kill()
        except OSError: pass


def _hist_match(Wl, Dl):
    """Wl recoloured so each Lab channel has Dl's distribution (quantile mapping): Dl's colours with Wl's shapes."""
    Wa, Da = cv2.cvtColor(Wl, cv2.COLOR_RGB2Lab), cv2.cvtColor(Dl, cv2.COLOR_RGB2Lab)
    q = np.linspace(0.5, 99.5, 41)
    for c in range(3):
        src, dst = np.percentile(Wa[..., c], q), np.percentile(Da[..., c], q)
        src = np.maximum.accumulate(src + np.arange(len(q)) * 1e-4)
        Wa[..., c] = np.interp(Wa[..., c], src, np.maximum.accumulate(dst))
    return np.clip(cv2.cvtColor(Wa, cv2.COLOR_Lab2RGB), 0, 1)


def _flow_align(Wl, Dl):
    """Dl warped onto Wl's shapes with dense optical flow: a reference frame a field or a frame off in motion (a DVD's
    interlaced cells, a song edit) lines up with V again, so local colours land on the right objects. Brightness is
    matched first (the two grades differ) because the flow assumes it is constant."""
    if not hasattr(_TLS, 'dism'):
        _TLS.dism = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    y = lambda F: F[..., 0] * 0.25 + F[..., 1] * 0.5 + F[..., 2] * 0.25
    a, b = y(Wl), y(Dl)
    q = np.linspace(0.5, 99.5, 41)
    b = np.interp(b, np.maximum.accumulate(np.percentile(b, q) + np.arange(41) * 1e-5), np.percentile(a, q))
    to8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
    f = _TLS.dism.calc(to8(a), to8(b), None)
    h, w = a.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(Dl, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _deghost(Wl, Dl, r=4):
    """Reference for the guided filter from a reference that is not always the same picture (a song edit a frame off the
    film in fast motion, or another take for a moment): where Wl and Dl agree locally the reference is used as is (exact
    colours); where they don't, Wl recoloured by distribution matching (the same colours, no foreign shapes to copy)."""
    y = lambda F: F[..., 0] * 0.25 + F[..., 1] * 0.5 + F[..., 2] * 0.25
    a, b = y(Wl), y(Dl); k = (2 * r + 1, 2 * r + 1)
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    cov = cv2.blur(a * b, k) - ma * mb
    va, vb = cv2.blur(a * a, k) - ma * ma, cv2.blur(b * b, k) - mb * mb
    ncc = cov / np.sqrt(np.maximum(va * vb, 1e-10))
    flat = (va < 2e-4) & (vb < 2e-4)                   # no structure on either side: brightness must still agree
    ncc = np.where(flat, 1 - np.minimum(np.abs(ma - mb) * 10, 1), ncc)
    w = cv2.GaussianBlur(np.clip((ncc - 0.5) / 0.35, 0, 1), (0, 0), 2)[..., None]
    return (w * Dl + (1 - w) * _hist_match(Wl, Dl)).astype(np.float32)


class _Reader:
    """Frames of a reference source in order (rgb48 -> float, blurred for sampling onto the colour grid)."""

    def __init__(self, src, vf, w, h, sigma):
        self.src, self.vf, self.w, self.h, self.sigma = src, vf, w, h, sigma
        self.p = None; self.pos = None; self.buf = {}

    def get(self, j):
        if j in self.buf: return self.buf[j]
        if self.p is None or j < self.pos or j - self.pos > 600:
            self.kill()
            self.p = frame_pipe(self.src, self.vf, self.w, self.h, 'rgb48le', start_frame=max(0, j - 2), nframes=10 ** 9)
            self.pos = max(0, j - 2); self.buf = {}
        while self.pos <= j:
            b = read_exact(self.p.stdout, self.w * self.h * 6)
            if b is None: return None
            f = np.frombuffer(b, np.uint16).reshape(self.h, self.w, 3).astype(np.float32) / 65535
            self.buf[self.pos] = cv2.GaussianBlur(f, (0, 0), self.sigma) if self.sigma > 0 else f
            self.buf.pop(self.pos - 8, None); self.pos += 1      # frames are asked for in order, a few back at most
        return self.buf[j]

    def kill(self):
        if self.p: self.p.kill(); self.p = None


def apply_lut(x, lut):
    """Trilinear 3D LUT on (..., 3) values in 0..1; lut[r, g, b] -> rgb."""
    n = lut.shape[0] - 1
    f = np.clip(x, 0, 1) * n; i = np.minimum(f.astype(np.int32), n - 1); d = f - i
    r, g, b = i[..., 0], i[..., 1], i[..., 2]; dr, dg, db = d[..., :1], d[..., 1:2], d[..., 2:]
    c = lambda a, bb, cc: lut[r + a, g + bb, b + cc]
    c00 = c(0, 0, 0) * (1 - dr) + c(1, 0, 0) * dr; c01 = c(0, 0, 1) * (1 - dr) + c(1, 0, 1) * dr
    c10 = c(0, 1, 0) * (1 - dr) + c(1, 1, 0) * dr; c11 = c(0, 1, 1) * (1 - dr) + c(1, 1, 1) * dr
    return ((c00 * (1 - dg) + c10 * dg) * (1 - db) + (c01 * (1 - dg) + c11 * dg) * db).astype(np.float32)


def transfer_on(prj):
    return prj.cfg['video'].get('transfer', '') in ('dvd', 'reference')


def ref_picture_on(prj):
    return prj.cfg['video'].get('transfer') == 'reference' and bool(prj.cfg['video'].get('reference_picture', False))


def segments(prj, n):
    """V frame ranges rendered by Repair: (k0, k1, clean, refpic). With [video] transfer the whole film is covered (colour
    from the reference frame by frame); dust removal + the heavier denoise (clean) only inside [video] repair ranges.
    With [video] reference_picture, shots the reference covers (the songs) are their own ranges (refpic): the reference's restored picture is
    shown there, so a range edge is always a cut."""
    rr = [(min(a, n), min(b, n), True) for a, b in ranges(prj) if a < n]      # a range may be given past the last frame
    if not transfer_on(prj):
        return [(a, b, c, False) for a, b, c in rr]
    base, pos = [], 0
    for a, b, _ in sorted(rr):
        if a > pos: base.append((pos, a, False))
        base.append((a, b, True)); pos = b
    if pos < n: base.append((pos, n, False))
    if not ref_picture_on(prj):
        return [(a, b, c, False) for a, b, c in base]
    song = ref_plan(prj, np.load(prj.w('align.npz')))[0][:n] >= 0
    out = []
    for a, b, c in base:
        ed = np.r_[a, a + 1 + np.flatnonzero(song[a + 1:b] != song[a:b - 1]), b]
        out += [(int(x), int(y), c, bool(song[x])) for x, y in zip(ed, ed[1:])]
    return out


class Repair:
    """Frames of one range [k0, k1), cropped to V's active picture, as yuv420p10le bytes: colour transferred frame by frame
    from a reference (A, i.e. the DVD, taken through the reference look LUT when [video] transfer = "reference"; the reference's own frame
    inside the songs it released), plus dust removal and light denoise when `clean`."""

    def __init__(self, prj, V, A, al, m, k0, k1, W, H, clean=True, refpic=False):
        from .video import deint_chain
        self.prj, self.V, self.A, self.al, self.k0, self.k1, self.W, self.H = prj, V, A, al, k0, k1, W, H
        self.clean, self.ref_pic = clean, refpic
        vc = prj.cfg['video']                    # picture cleanup after the colour transfer (none on the reference's own picture)
        mode = vc.get('dust', 'repair')          # dust/scratch removal: "all" (whole film), "repair" (repair ranges only), "off"
        self.dust = not refpic and (mode == 'all' or (mode == 'repair' and clean))
        self.dustc = DustCache(prj) if self.dust else None
        if self.dustc is not None and not self.dustc.blocks: self.dustc = None
        self.filt = None if refpic else (vc.get('repair_filter', DENOISE) if clean else vc.get('film_filter', '')) or None
        self.pics = {}
        if (W, H) != tuple(map(int, V['crop'].split(':')[:2])):
            raise SystemExit('[video] repair needs [output] crop_black_bars = true')
        self.LW, self.LH = W // LS, H // LS
        self.vend = len(al['o'])
        di = deint_chain(V); da = deint_chain(A)
        self.vvf = ','.join(x for x in (di, f'crop={V["crop"]}', _rgb48(V, m['matrix_v'])) if x)
        self.mv = m['matrix_v']
        self.geom = self._geometry(m) if clean else np.array(m['geometry'], float)
        x0, y0, w, h = self.geom; fx, fy = w / self.LW, h / self.LH
        self.m_dvd = np.array([[fx, 0, x0 + 0.5 * fx - 0.5], [0, fy, y0 + 0.5 * fy - 0.5]], np.float32)
        self.dvd = _Reader(A, ','.join(x for x in (da, _rgb48(A, m['matrix_a'])) if x), A['width'], A['height'], 0.3 * fx)
        use_ref = prj.cfg['video'].get('transfer') == 'reference'
        self.look = np.load(prj.w('ref_look.npy')) if use_ref else None
        self.song, self.sframe, self.songs = ref_plan(prj, al) if use_ref else (None, None, [])
        self.readers = {}
        self.gen = None; self.next = None

    def _geometry(self, m):
        """A rectangle matching V's picture, fitted on this section only (a print-sourced reel can be framed
        differently from the rest of the film); the film-wide fit is the starting point and the fallback."""
        r0, r1 = next(((a, b) for a, b in ranges(self.prj) if a <= self.k0 < b), (self.k0, self.k1))   # the whole repair range
        path = self.prj.w(f'repair_geom_{r0}_{r1}.json')
        if os.path.exists(path):
            return np.array(json.load(open(path)))
        al = self.al; k = np.arange(r0 + 30, r1 - 30)
        k = k[al['valid'][k] & (al['cost'][k] < 0.3) & (al['o'][k] == al['o'][k - 24]) & (al['o'][k] == al['o'][k + 24])]
        p = np.array(m['geometry'], float)
        if len(k) >= 20:
            pairs = match.collect_pairs(self.V, self.A, al, k[np.linspace(0, len(k) - 1, 30).astype(int)])
            A2 = dict(self.A, crop='%d:%d:%d:%d' % (round(p[2]), round(p[3]), round(p[0]), round(p[1])))
            q, sc = match.fit_geometry(pairs, A2)
            log(f'repair geometry for {hms(self.k0 / float(FILM))}-{hms(self.k1 / float(FILM))}: '
                f'x={q[0]:.2f} y={q[1]:.2f} w={q[2]:.2f} h={q[3]:.2f} (film-wide {p.round(2).tolist()}, match {sc:.3f})')
            if sc > 0.8: p = q
        json.dump(p.tolist(), open(path, 'w'))
        return p

    # ------------------------------------------------------------------ reference frames
    def _ref(self, t):
        """(reference frame, its grid->pixel map, through the reference look?, key) for V frame t, or None."""
        if self.song is not None and self.song[t] >= 0:
            sid, crop, M = self.songs[self.song[t]]
            if sid not in self.readers:
                src = ref_src(self.prj, sid)
                self.readers[sid] = _Reader(src, 'scale=in_range=tv:in_color_matrix=bt709:out_range=pc:flags=accurate_rnd,format=rgb48le',
                                            src['width'], src['height'], 0.3 * float(np.hypot(*M[0, :2])))
            D = self.readers[sid].get(int(self.sframe[t]))
            return None if D is None else (D, M, False, sid)
        if not self.al['valid'][t]: return None
        j = int(t + self.al['o'][t])
        D = [c for c in (self.dvd.get(j + d) for d in range(-REF_SEARCH, REF_SEARCH + 1)) if c is not None]    # picked in _model
        return None if not D else (D, self.m_dvd, self.look is not None, 'dvd')

    def _warp(self, D, M, sx, sy):
        M = M.copy(); M[:, 2] += M[:, :2] @ np.array([sx, sy], np.float32)
        return cv2.warpAffine(D, M, (self.LW, self.LH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def _model(self, t, Wc, st):
        """Colour model of frame t (despeckled Wc) against its reference frame, or None when it can't be trusted."""
        ref = self._ref(t)
        if ref is None: return None
        D, M, look, key = ref
        if key != self.ref_key:                  # registration history belongs to one reference source
            self.shifts = []; self.ref_key = key
        Wl = cv2.merge([cv2.resize(x, (self.LW, self.LH), interpolation=cv2.INTER_AREA) for x in Wc])
        y = lambda F: F[..., 0] * 0.25 + F[..., 1] * 0.5 + F[..., 2] * 0.25
        if key == 'dvd':                         # an interlaced source sampled at the film rate is often a field off: best of the nearby frames
            wy = y(Wl); D = D[int(np.argmax([match.ncc(wy, y(self._warp(c, M, 0, 0))) for c in D]))]
        (sx, sy), resp = cv2.phaseCorrelate(y(Wl), y(self._warp(D, M, 0, 0)), self.han)
        if resp > 0.08 and abs(sx) < 3 and abs(sy) < 3:
            self.shifts.append((sx, sy)); self.shifts = self.shifts[-9:]
        s = np.median(self.shifts, 0) if self.shifts else (0.0, 0.0)
        Dl = self._warp(D, M, float(s[0]), float(s[1]))
        st['shift'] = (float(s[0]), float(s[1]))
        if look:
            Dl = apply_lut(Dl, self.look)
        if key == 'dvd':                         # the DVD can sit a field/frame off in motion: line its shapes up with V
            Dl = _flow_align(Wl, Dl)
        else:                                    # a song edit can be another take for a moment: flow can't fix that
            Dl = _deghost(Wl, _flow_align(Wl, Dl))
        st['ref'] = key
        C = guided(Wl, Dl, _registration(y(Wl), y(Dl)) if BLEED_GUARD else None)
        fit = np.einsum('hwck,hwk->hwc', C[..., :9].reshape(self.LH, self.LW, 3, 3), Wl) + C[..., 9:]
        err = float(np.abs(fit - Dl).mean())
        st.update(resp=float(resp), err=err)
        return C if err < 0.08 else None

    def _apply(self, Wc, C, pack=True):
        """out_c = sum_k M[c][k] * V_k + b_c with the model upsampled to full size. -> rgb48 bytes (or the planes)."""
        H, W = self.H, self.W
        if C is None:
            return _pack(Wc) if pack else list(Wc)
        up = [cv2.resize(np.ascontiguousarray(C[..., i]), (W, H), interpolation=cv2.INTER_LINEAR) for i in range(12)]
        out = []
        for c in range(3):
            o = up[9 + c]
            for k in range(3):
                cv2.accumulateProduct(up[3 * c + k], Wc[k], o)
            out.append(o)
        return _pack(out) if pack else out

    def _ref_picture(self, u, graded, st):
        """the reference's restored picture of V frame u (its 4K file scaled to the size the framing was fitted at), placed on V's
        grid; the thin bands the reference's tighter crop leaves out keep the graded V picture (same colours by construction)."""
        sid, crop, M = self.songs[self.song[u]]
        if sid not in self.pics:
            src = ref_src(self.prj, sid, uhd=True); ref = ref_src(self.prj, sid)
            vf = (f'scale={ref["width"]}:{ref["height"]}:flags=lanczos,'
                  'scale=in_range=tv:in_color_matrix=bt709:out_range=pc:flags=accurate_rnd,format=rgb48le')
            self.pics[sid] = (_Reader(src, vf, ref['width'], ref['height'], 0), ref)
        rd, ref = self.pics[sid]
        S = rd.get(int(self.sframe[u]))
        if S is None:
            return graded
        sh = np.array(st.get('shift', (0.0, 0.0)), np.float32)
        Mf = np.empty((2, 3), np.float32)                 # V pixel -> reference pixel (M maps the 1/LS grid)
        Mf[:, :2] = M[:, :2] / LS
        Mf[:, 2] = M[:, 2] + M[:, :2] @ (np.float32(0.5 / LS - 0.5) + sh)
        warp = lambda x, bv: cv2.warpAffine(x, Mf, (self.W, self.H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
        cw, ch, cx, cy = map(int, crop.split(':'))
        cover = np.zeros(S.shape[:2], np.float32); cover[cy + 2:cy + ch - 2, cx + 2:cx + cw - 2] = 1   # the reference's active picture only
        a = cv2.GaussianBlur(warp(cover, 0), (0, 0), 1.5)
        planes = cv2.split(S)
        return [a * warp(np.ascontiguousarray(planes[c]), 0) + (1 - a) * graded[c] for c in range(3)]

    # ------------------------------------------------------------------ frame stream
    def _frames(self, s):
        al, k1 = self.al, self.k1
        s0 = max(self.k0, s - WARM); e = min(k1 + 1, self.vend)
        fs = self.W * self.H * 6
        vp = frame_pipe(self.V, self.vvf, self.W, self.H, 'rgb48le', start_frame=s0, nframes=e - s0)
        den = _Denoise(self.W, self.H, self.mv, self.filt)
        self.han = cv2.createHanningWindow((self.LW, self.LH), cv2.CV_32F); self.shifts = []; self.ref_key = None
        raw, clean, coef, shot, stats = {}, {}, {}, {}, {}
        sent = []                                # frame ids written to the denoiser, in order

        def prep(t):                             # dust + colour model of frame t (needs frames up to t+2)
            st = stats[t] = {'shot': shot[t], 'dust': 0}
            same = lambda a: a in raw and shot.get(a) == shot[t]
            clean[t] = raw[t].p
            if self.dust:
                sp = self.dustc.get(t) if self.dustc else None          # None: this frame was not scanned, find them now
                if sp is None:
                    sp = find_all_rounds(raw, t, shot)
                if sp:
                    clean[t] = fill_specks(raw[t], {o: raw.get(t + o) for o in {s['nbo'] for s in sp}}, sp, seed=t)
                    st['dust'] = len(sp)
            coef[t] = self._model(t, clean[t], st)

        def emit(u):
            near = [(TW[d + 2], coef[u + d]) for d in range(-2, 3)
                    if coef.get(u + d) is not None and shot.get(u + d) == shot[u]]
            if near:
                C = sum(w * c for w, c in near) / sum(w for w, _ in near); self.lastC = (shot[u], C)
            elif self.lastC is not None:         # no usable A frame near: keep the last model (logged per shot)
                C = self.lastC[1]
            else:
                C = None
            stats[u]['ok'] = bool(near)
            planes = self._apply(clean[u], C, pack=False)
            if self.ref_pic:
                planes = self._ref_picture(u, planes, stats[u])
            try:
                den.p.stdin.write(_pack(planes)); sent.append(u)
            except OSError:
                raise SystemExit(f'repair cleanup ffmpeg ended at frame {u} (exit code {den.p.wait()}; filter: {self.filt})')

        self.lastC = None
        try:
            k = s0
            while k < e:
                b = read_exact(vp.stdout, fs)
                if b is None:
                    if k < self.vend - 3: raise SystemExit(f'video source ended at {k}')
                    break
                raw[k] = Frame(b, self.W, self.H)
                shot[k] = shot.get(k - 1, 0) + (1 if k > s0 and al['dv'][k] > CUT else 0)
                if k - 2 >= s0: prep(k - 2)
                if s0 <= k - 4 < k1: emit(k - 4)
                k += 1
                for old in [x for x in raw if x < k - 7]:
                    raw.pop(old); clean.pop(old, None); coef.pop(old, None)
                while not den.q.empty():
                    yield from self._take(den, sent, s)
            e = k                                # end of stream: the last frames have no frames after them
            for t in range(max(s0, e - 2), e):
                if t not in coef: prep(t)
            for u in range(max(s0, e - 4), min(e, k1)):
                if u not in sent: emit(u)
            den.p.stdin.close()
            while self._got < len(sent):
                yield from self._take(den, sent, s)
        finally:
            vp.kill(); den.kill()
            for r in [self.dvd, *self.readers.values(), *(p[0] for p in self.pics.values())]:
                r.kill()                         # reference decoders too: they restart on demand if needed again
            self._log(stats)

    def _take(self, den, sent, s):
        b = den.q.get()
        if b is None: raise SystemExit('repair denoiser ended early')
        u = sent[self._got]; self._got += 1
        if u >= s: yield u, b

    def _log(self, stats):
        """Shots where no A frame could be used (picture left uncorrected apart from dust/grain)."""
        bad = {}
        for t, st in stats.items():
            if 'ok' in st: bad.setdefault(st['shot'], []).append((t, st['ok']))
        rows = [(v[0][0], v[-1][0], sum(not ok for _, ok in v) / len(v)) for v in bad.values()]
        rows = [r for r in rows if r[2] > 0.5]
        dust = sum(st['dust'] for st in stats.values())
        log(f'repair: {len(stats)} frames, {dust} dust specks removed, {len(rows)} shot(s) without a usable DVD match')
        if rows:
            with open(self.prj.w('repair_shots.tsv'), 'a') as f:
                f.writelines(f'{a}\t{b}\t{hms(a / float(FILM))}\t{hms(b / float(FILM))}\n' for a, b, _ in rows)

    def get(self, idx):
        if self.gen is None or idx != self.next:
            if self.gen: self.gen.close()
            self._got = 0
            self.gen = self._frames(idx)
        k, b = next(self.gen)
        if k != idx: raise SystemExit(f'repair stream out of step ({k} != {idx})')
        self.next = idx + 1
        if self.next >= self.k1: self.gen.close(); self.gen = None
        return b

    def close(self):
        if self.gen: self.gen.close(); self.gen = None
        for r in [self.dvd, *self.readers.values(), *(p[0] for p in self.pics.values())]: r.kill()


# ---------------------------------------------------------------------- Reference remaster (official reference remasters (e.g. restored song clips))
# work/ref_map.json (from mapping each song's frames onto V): {video id: {crop, pairs: [[song frame, V frame, score]]}}.
# The song files sit in <project>/reference/<id>.mp4 (25 fps: one song frame per film frame).
REF_MIN_PAIRS = 2000            # songs that matched fewer frames are reframed/re-edited: not used


def ref_src(prj, sid, uhd=False):
    """Probe dict of a song file: the 1080p one (framing and colours are fitted on it) or, with uhd, its 4K download in
    reference/4k (the picture shown), falling back to the 1080p file."""
    import glob
    path = os.path.join(prj.root, 'reference', f'{sid}.mp4')
    if uhd:
        path = (glob.glob(os.path.join(prj.root, 'reference', '4k', f'{sid}.*')) or [path])[0]
    s = [x for x in json.loads(subprocess.run(['ffprobe', '-v', 'error', '-of', 'json', '-show_streams', '-select_streams', 'v:0', path],
                                              capture_output=True, text=True).stdout)['streams']][0]
    return {'path': path, 'width': s['width'], 'height': s['height'], 'fps': '25', 'film_fps': '25', 'kind': 'pal', 'vindex': 0}


def _ref_clips(prj):
    sm = json.load(open(prj.w('ref_map.json')))
    return {sid: v for sid, v in sm.items() if len(v['pairs']) >= REF_MIN_PAIRS and prj.cfg['video'].get('reference_prefer', {}).get(sid) not in sm}


def ref_plan(prj, al):
    """Per V frame: which song (index into songs, -1 = none) and which song frame. Decided per shot, so the reference
    only changes at a cut: a shot is taken from the reference when most of its frames matched a song frame. -> (song, sframe, songs)"""
    geo = json.load(open(prj.w('ref_geom.json')))
    songs = [(sid, v['crop'], np.array(geo[sid], np.float32)) for sid, v in _ref_clips(prj).items() if sid in geo]
    path = prj.w('ref_plan.npz')
    if os.path.exists(path):
        z = np.load(path)
        if list(z['ids']) == [s[0] for s in songs]: return z['song'], z['sframe'], songs
    NV = len(al['o']); dv = al['dv']
    song = np.full(NV, -1, np.int16); sframe = np.full(NV, -1, np.int32)
    starts = np.r_[0, np.flatnonzero(dv > CUT)]; ends = np.r_[starts[1:], NV]
    sm = json.load(open(prj.w('ref_map.json')))
    for si, (sid, crop, M) in enumerate(songs):
        P = np.array(sm[sid]['pairs']); n = int(P[:, 0].max()) + 1
        off = np.full(NV, np.iinfo(np.int32).min, np.int64); off[P[:, 1].astype(int)] = P[:, 0].astype(int) - P[:, 1].astype(int)
        for a, b in zip(starts, ends):
            o = off[a:b]; o = o[o > np.iinfo(np.int32).min]
            if len(o) < 0.6 * (b - a) or (song[a:b] >= 0).any(): continue
            d = int(np.median(o)); ko = off[a:b]
            # each frame its own matched song frame (song edits drop/repeat the odd frame); unmatched ones follow the shot
            s = np.arange(a, b) + np.where((ko > np.iinfo(np.int32).min) & (np.abs(ko - d) <= 3), ko, d)
            if s.min() < 0 or s.max() >= n: continue
            song[a:b] = si; sframe[a:b] = s
    np.savez(path, song=song, sframe=sframe, ids=np.array([s[0] for s in songs]))
    for si, (sid, _, _) in enumerate(songs):
        k = np.flatnonzero(song == si)
        if len(k): log(f'  Reference {sid}: V {hms(k[0] / float(FILM))}-{hms(k[-1] / float(FILM))}, {len(k)} frames from the reference')
    return song, sframe, songs


def prepare_ref(prj, per_song=150):
    """Fit each song's framing onto V (affine, ECC) and the reference look: a 3D LUT taking the DVD's colours (as the transfer
    sees them) to the reference's, fitted on every matched song. -> work/ref_geom.json, work/ref_look.npy"""
    from concurrent.futures import ThreadPoolExecutor
    from .video import deint_chain
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    al = np.load(prj.w('align.npz')); m = json.load(open(prj.w('match.json')))
    W, H = map(int, V['crop'].split(':')[:2]); LW, LH = W // LS, H // LS
    x0, y0, gw, gh = m['geometry']; fx = gw / LW; fy = gh / LH
    m_dvd = np.array([[fx, 0, x0 + 0.5 * fx - 0.5], [0, fy, y0 + 0.5 * fy - 0.5]], np.float32)
    avf = ','.join(x for x in (deint_chain(A), _rgb48(A, m['matrix_a'])) if x)
    svf = 'scale=in_range=tv:in_color_matrix=bt709:out_range=pc:flags=accurate_rnd,format=rgb48le'

    def one(src, vf, j, w, h):
        p = frame_pipe(src, vf, w, h, 'rgb48le', start_frame=int(j), nframes=1); b = read_exact(p.stdout, w * h * 6); p.kill()
        return None if b is None else np.frombuffer(b, np.uint16).reshape(h, w, 3).astype(np.float32) / 65535

    def warp(D, M, sigma):
        return cv2.warpAffine(cv2.GaussianBlur(D, (0, 0), sigma), M, (LW, LH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    g = lambda x: x[..., 0] * 0.25 + x[..., 1] * 0.5 + x[..., 2] * 0.25
    pool = lambda a: a.reshape(LH // 8, 8, LW // 8, 8, 3).mean((1, 3))[1:-1, 1:-1].reshape(-1, 3) * 255
    geo, blocks, pixels = {}, {}, {}
    for sid, info in _ref_clips(prj).items():
        src = ref_src(prj, sid); P = np.array(info['pairs'])
        pick = P[np.linspace(0, len(P) - 1, per_song).astype(int)]
        cw, ch, cx, cy = map(int, info['crop'].split(':'))
        s = cw / W                                       # same picture width: song px per V px
        M0 = np.array([[s * LS, 0, cx + 0.5 * s * LS - 0.5], [0, s * LS, cy - (H * s - ch) / 2 + 0.5 * s * LS - 0.5]], np.float32)

        def grab(row):
            k = int(row[1])
            Wl = one(V, f'crop={V["crop"]},scale={LW}:{LH}:flags=area,' + _rgb48(V, m['matrix_v']), k, LW, LH)
            S = one(src, svf, int(row[0]), src['width'], src['height'])
            D = None
            if al['valid'][k] and Wl is not None:
                # the reference frame can be a field/frame off (an interlaced source sampled at the film rate): take the best of +-3
                j = max(0, int(k + al['o'][k]) - 3)
                p = frame_pipe(A, avf, A['width'], A['height'], 'rgb48le', start_frame=j, nframes=7)
                cands = []
                for _ in range(7):
                    b = read_exact(p.stdout, A['width'] * A['height'] * 6)
                    if b is None: break
                    cands.append(np.frombuffer(b, np.uint16).reshape(A['height'], A['width'], 3).astype(np.float32) / 65535)
                p.kill()
                if cands:
                    wg = g(Wl); D = cands[int(np.argmax([match.ncc(wg, g(warp(c, m_dvd, 0.3 * fx))) for c in cands]))]
            return Wl, S, D
        with ThreadPoolExecutor(8) as ex:
            got = [x for x in ex.map(grab, pick) if x[0] is not None and x[1] is not None and x[2] is not None]
        Ms = []
        for Wl, S, D in got[::max(1, len(got) // 12)]:
            try:
                _, R = cv2.findTransformECC(g(Wl), g(warp(S, M0, 0.3 * s * LS)), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
                Ms.append(np.c_[M0[:, :2] @ R[:, :2], M0[:, :2] @ R[:, 2] + M0[:, 2]])
            except cv2.error:
                pass
        M = np.median(Ms, 0).astype(np.float32) if Ms else M0
        geo[sid] = M.tolist()
        bl, px = [], []
        for Wl, S, D in got:
            Sl = warp(S, M, 0.3 * s * LS); Dl = warp(D, m_dvd, 0.3 * fx)
            if match.ncc(g(Wl), g(Sl)) > 0.85:                  # the song frame is the film frame (reliable)
                # colour DISTRIBUTIONS need no pixel registration: the reference frame only has to show the same moment
                if match.ncc(g(Wl), g(Dl)) > 0.3:
                    px.append((Dl.reshape(-1, 3)[::8] * 255, Sl.reshape(-1, 3)[::8] * 255))
                if match.ncc(g(Wl), g(Dl)) > 0.85:
                    bl.append((pool(Dl), pool(Sl)))
        blocks[sid] = bl; pixels[sid] = px
        log(f'Reference {sid}: framing from {len(Ms)} frames, {len(px)} frames for the colour distributions, {len(bl)} exactly registered pairs')
    json.dump(geo, open(prj.w('ref_geom.json'), 'w'))
    allb = [b for v in blocks.values() for b in v]
    skin_w = int(prj.cfg['video'].get('look_skin_weight', 1))      # faces count this many times when the look is fitted

    def lab_of(rgb):                                     # block means (N,3) 0..255 -> Lab, and a skin mask from YCrCb
        f = (np.clip(rgb, 0, 255).astype(np.float32) / 255).reshape(-1, 1, 3)
        ycc = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
        skin = (ycc[:, 1] >= 140) & (ycc[:, 1] <= 175) & (ycc[:, 2] >= 85) & (ycc[:, 2] <= 125) & (ycc[:, 0] > 50)
        return cv2.cvtColor(f, cv2.COLOR_RGB2Lab).reshape(-1, 3), skin

    def with_skin(bl, w=None):                           # repeat the blocks that are skin (in the reference's frame) w times
        w = skin_w if w is None else w
        out = []
        for X, Y in bl:
            out.append((X, Y))
            if w > 1:
                sk = lab_of(Y)[1]
                if sk.sum() >= 3: out += [(X[sk], Y[sk])] * (w - 1)
        return out
    def curves(px):                                      # per-channel quantile mapping DVD -> reference over all frames of all given songs
        Dp = np.concatenate([d for d, s_ in px]); Sp = np.concatenate([s_ for d, s_ in px]); q = np.linspace(0, 1, 257); cur = []
        for c in range(3):
            dq = np.maximum.accumulate(np.quantile(Dp[:, c], q) + np.arange(len(q)) * 1e-4)
            cur.append((dq, np.maximum.accumulate(np.quantile(Sp[:, c], q))))

        def model(Z):
            out = np.empty(Z.shape, np.float32)
            for c in range(3): out[:, c] = np.interp(Z[:, c], *cur[c])
            return np.clip(out, 0, 255)
        return model

    def stats_of(rgb):                                   # whole-frame and face colour of a pool of pixels (needs no registration)
        lab, sk = lab_of(rgb)
        return np.array([lab[:, 1].mean(), lab[:, 2].mean(), lab[sk][:, 1].mean() if sk.sum() > 50 else np.nan, lab[sk][:, 2].mean() if sk.sum() > 50 else np.nan,
                         np.percentile(lab[:, 0], 50)])
    fit_lut_pairs = lambda sids, w=None: match.fit_lut(with_skin([b for o in sids for b in blocks[o]], w)) if sum(len(blocks[o]) for o in sids) >= 8 else None

    def curves_then_pairs(sids):                         # distribution curves first, then the registered pairs fix what is left
        cm = curves([p for o in sids for p in pixels[o]])
        bl = [(cm(X), Y) for o in sids for X, Y in blocks[o]]
        if len(bl) < 8: return None
        lm = match.fit_lut(with_skin(bl, 3))
        return lambda Z: lm(cm(Z))
    makers = {'none': lambda sids: (lambda Z: Z), 'curves': lambda sids: curves([p for o in sids for p in pixels[o]])}
    if all(len(v) >= 3 for v in blocks.values()):
        makers['pairs'] = fit_lut_pairs
        makers['pairs+faces'] = lambda sids: fit_lut_pairs(sids, 4)
        makers['curves+pairs'] = curves_then_pairs
    err = {k: [] for k in makers}; tab = {k: [] for k in makers}; ref = []
    for sid, px in pixels.items():                       # honest check: each song with the look fitted on the OTHER songs
        D = np.concatenate([d for d, s_ in px]); Sy = np.concatenate([s_ for d, s_ in px]); ys = stats_of(Sy); ref.append(ys)
        for k, mk in makers.items():
            mo = mk([o for o in pixels if o != sid])
            if mo is None: continue
            st = stats_of(mo(D)); tab[k].append(st)
            face = np.nanmean([abs(st[2] - ys[2]), abs(st[3] - ys[3])]); whole = np.mean([abs(st[0] - ys[0]), abs(st[1] - ys[1]), abs(st[4] - ys[4]) / 3])
            err[k].append((face, whole))
    ref = np.nanmean(ref, 0)
    log(f'  held-out colour check (distributions, mean over songs; reference = a* {ref[0]:.1f} b* {ref[1]:.1f} | faces a* {ref[2]:.1f} b* {ref[3]:.1f} | mid L {ref[4]:.1f})')
    best, best_score = 'none', 1e9
    for k in makers:
        if not err[k]: continue
        t = np.nanmean(tab[k], 0); fe, we = np.nanmean([e[0] for e in err[k]]), np.mean([e[1] for e in err[k]])
        log(f'    {k:7s}: whole a* {t[0]:.1f} b* {t[1]:.1f} | faces a* {t[2]:.1f} b* {t[3]:.1f} | mid L {t[4]:.1f}   face error {fe:.1f}, whole error {we:.1f}')
        if k != 'none' and 2 * fe + we < best_score: best, best_score = k, 2 * fe + we      # faces count double
    log(f'  -> the look is built with: {best}   (face error target <= 2)')
    model = makers[best](list(pixels))
    gr = np.linspace(0, 255, 33)
    Rr, Gg, Bb = np.meshgrid(gr, gr, gr, indexing='ij')
    lut = (model(np.stack([Rr.ravel(), Gg.ravel(), Bb.ravel()], 1)) / 255).reshape(33, 33, 33, 3).astype(np.float32)
    np.save(prj.w('ref_look.npy'), lut)
    for f in ('ref_plan.npz',):
        if os.path.exists(prj.w(f)): os.remove(prj.w(f))
    log(f'reference look fitted on {len(allb)} frame pairs -> {prj.w("ref_look.npy")}')
    ref_plan(prj, al)


def scan(prj, from_s=0.0, step=6):
    """How far V's look departs from A's over time (colourfulness, black level, fit error) -> reports/repair_scan.md.
    A sudden lasting drop in colour ratio is where print-sourced footage starts; edges are reported at hard cuts."""
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    al = np.load(prj.w('align.npz')); m = json.load(open(prj.w('match.json')))
    k0 = int(from_s * FILM); n = len(al['o'])
    LW, LH = 240, 104
    vp = frame_pipe(V, f'crop={V["crop"]},scale={LW}:{LH}:flags=area,' + _rgb48(V, m['matrix_v']), LW, LH, 'rgb48le', start_frame=k0, nframes=n - k0)
    x0, y0, w, h = m['geometry']; fx, fy = w / LW, h / LH
    M = np.array([[fx, 0, x0 + 0.5 * fx - 0.5], [0, fy, y0 + 0.5 * fy - 0.5]], np.float32)
    aw, ah = A['width'], A['height']; ap = None; apos = 0; acur = None
    colourful = lambda F: np.hypot((F[..., 0] - F[..., 1]).std(), (0.5 * (F[..., 0] + F[..., 1]) - F[..., 2]).std())
    rows = []
    log(f'scanning {hms(from_s)} -> end for print damage...')
    for k in range(k0, n):
        b = read_exact(vp.stdout, LW * LH * 6)
        if b is None: break
        if (k - k0) % step or not al['valid'][k]: continue
        j = int(k + al['o'][k])
        if ap is None or j < apos or j - apos > 400:
            if ap: ap.kill()
            ap = frame_pipe(A, _rgb48(A, m['matrix_a']), aw, ah, 'rgb48le', start_frame=j, nframes=10 ** 9); apos = j
        while apos <= j:
            ab = read_exact(ap.stdout, aw * ah * 6); apos += 1
            if ab is None: break
            acur = ab
        if acur is None: continue
        D = cv2.warpAffine(np.frombuffer(acur, np.uint16).reshape(ah, aw, 3).astype(np.float32) / 65535, M, (LW, LH),
                           flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
        Wf = np.frombuffer(b, np.uint16).reshape(LH, LW, 3).astype(np.float32) / 65535
        cd = colourful(D)
        if cd < 0.03: continue                    # near-monochrome or dark frames say nothing about fading
        yW, yD = Wf.mean(2), D.mean(2)
        rows.append((k, colourful(Wf) / cd, np.percentile(yW, 2) - np.percentile(yD, 2)))
    vp.kill()
    if ap: ap.kill()
    r = np.array(rows)
    lines = ['| time | colour ratio V/A | black lift |', '|---|---|---|']
    for t in range(int(r[0, 0] // 240), int(r[-1, 0] // 240) + 1):        # 10 s bins
        s = r[(r[:, 0] // 240) == t]
        if len(s): lines.append(f'| {hms(t * 10)} | {np.median(s[:, 1]):.2f} | {np.median(s[:, 2]) * 255:+.1f} |')
    np.save(prj.w('repair_scan.npy'), r)
    write_report(prj.r('repair_scan.md'), 'Print-damage scan', lines)
    log(f'wrote {prj.r("repair_scan.md")}')


# ---------------------------------------------------------------------- dust scan (offline, resumable, whole film)
DUST_BLOCK = 14400                  # V frames per scan block (10 min at 24 fps)


def _vcuts(prj):
    """Picture change between consecutive V frames from the fingerprints (> CUT = hard cut); same numbers align.py stores as dv."""
    fp = np.load(prj.w('fp_video.npy'), mmap_mode='r')
    return np.r_[0, np.abs(np.diff(np.asarray(fp).astype(np.int16), axis=0)).mean(1)].astype(np.float32)


def dust_blocks(n):
    return [(a, min(a + DUST_BLOCK, n)) for a in range(0, n, DUST_BLOCK)]


def _v_frames(prj, V, a, b):
    """(frame index, Frame) for V frames a-2 .. b+1 as the render sees them (deinterlaced if needed, active picture, RGB48)."""
    from .video import deint_chain
    W, H = map(int, V['crop'].split(':')[:2])
    vf = ','.join(x for x in (deint_chain(V), f'crop={V["crop"]}', _rgb48(V, match.matrix_of(V))) if x)
    nv = len(np.load(prj.w('fp_video.npy'), mmap_mode='r'))
    k0, k1 = max(0, a - 2), min(nv, b + 2)
    p = frame_pipe(V, vf, W, H, 'rgb48le', start_frame=k0, nframes=k1 - k0)
    try:
        for k in range(k0, k1):
            buf = read_exact(p.stdout, W * H * 6)
            if buf is None: return
            yield k, Frame(buf, W, H)
    finally:
        p.kill()


def dust_scan_block(prj, a, b, sub='dust'):
    """Specks of V frames [a, b): frame t is compared with t-1 and t+1 of its shot (the first/last frame of a shot with the two
    frames on the side that has them). -> work/dust/<a>_<b>.pkl {'frames': {t: [speck]}, 'rejects': {t: [(x,y,w,h,err,area)]}}"""
    import pickle
    V = json.load(open(prj.w('probe.json')))['video']; dv = _vcuts(prj)
    raw, shot, frames, rejs = {}, {}, {}, {}
    last = [a]

    def work(t):
        rj = []
        sp = find_all_rounds(raw, t, shot, rejects=rj)
        if sp: frames[t] = sp
        if rj: rejs[t] = rj
        last[0] = t + 1

    for k, F in _v_frames(prj, V, a, b):
        raw[k] = F; shot[k] = shot.get(k - 1, 0) + (1 if k > max(0, a - 2) and dv[k] > CUT else 0)
        if a <= k - 2 < b: work(k - 2)
        for old in [x for x in raw if x < k - 4]: raw.pop(old)
    for t in range(last[0], b):
        if t in raw: work(t)
    os.makedirs(prj.w(sub), exist_ok=True)
    out = prj.w(sub, f'{a}_{b}.pkl')
    pickle.dump({'frames': frames, 'rejects': rejs, 'n': b - a}, open(out + '.part', 'wb'))
    os.replace(out + '.part', out)
    log(f'dust block {a}..{b}: {sum(len(v) for v in frames.values())} specks on {len(frames)} frames, '
        f'{sum(len(v) for v in rejs.values())} candidates rejected')


def dust_scan(prj):
    """Whole-film speck scan in parallel worker processes (like the video stage); resumable per block."""
    import subprocess, sys, time
    from .video import _kill_tree, _prio
    nv = len(np.load(prj.w('fp_video.npy'), mmap_mode='r'))
    blocks = dust_blocks(nv)
    todo = [x for x in blocks if not os.path.exists(prj.w('dust', f'{x[0]}_{x[1]}.pkl'))]
    log(f'dust scan: {len(blocks) - len(todo)}/{len(blocks)} blocks already done')
    workers = max(1, int(prj.cfg['video'].get('workers', 1)))
    running, tries = {}, {}
    os.makedirs(prj.w('dust'), exist_ok=True)
    try:
        while todo or running:
            while todo and len(running) < workers:
                a, b = todo.pop(0); tries[a] = tries.get(a, 0) + 1
                lp = prj.w('dust', f'{a}_{b}.try{tries[a]}.log'); fh = open(lp, 'w')
                running[a] = (subprocess.Popen([sys.executable, '-m', 'hybridsync', 'dust-scan-block', prj.root, '--frames', f'{a}:{b}'], stdout=fh,
                                               stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                               creationflags=_prio(prj)), fh, lp, b)
                log(f'block {a}..{b} started')
            time.sleep(3)
            for a, (p, fh, lp, b) in list(running.items()):
                if p.poll() is None: continue
                del running[a]; fh.close()
                if p.returncode:
                    _kill_tree(p)
                    if tries[a] < 3:
                        log(f'block {a}..{b} failed (try {tries[a]}), retrying; see {lp}'); todo.insert(0, (a, b)); continue
                    raise SystemExit(f'block {a}..{b} failed 3 times, see {lp}')
                log(f'block {a}..{b} done')
    finally:
        for p, fh, _, _ in running.values():
            _kill_tree(p); fh.close()
    prj.mark('dust', blocks=len(blocks))


# ---------------------------------------------------------------------- Reference clip <-> V frame map
def ref_map(prj):
    """Map every frame of each Reference clip video in <project>/reference/*.mp4 (25 fps: one song frame = one film frame) onto the
    video source's frames by picture fingerprints. -> work/ref_map.json {id: {crop, pairs: [[song frame, V frame, score]]}}"""
    import glob
    from concurrent.futures import ThreadPoolExecutor
    from . import align
    from .probe import _crop
    files = sorted(glob.glob(os.path.join(prj.root, 'reference', '*.mp4')))
    if not files: raise SystemExit(f'no reference clips (*.mp4) in {os.path.join(prj.root, "reference")}')
    Vn = align._norm(np.load(prj.w('fp_video.npy')).astype(np.float32))

    def fp(path):
        import subprocess
        from collections import Counter
        dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout)
        crops = Counter(c for c in (_crop(path, dur * x) for x in (0.2, 0.5, 0.8)) if c)
        crop = crops.most_common(1)[0][0]
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'crop={crop},scale=32:18:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True)
        return os.path.splitext(os.path.basename(path))[0], crop, align._norm(np.frombuffer(r.stdout, np.uint8).reshape(-1, 576).astype(np.float32))
    with ThreadPoolExecutor(6) as ex:
        songs = list(ex.map(fp, files))
    out = {}
    for sid, crop, S in songs:
        r = align.dense_match(S, Vn)                       # windows of song frames -> best film offset
        ok = (r[:, 3] > 1.2 * r[:, 4]) & (r[:, 3] > 30)
        offs = r[ok, 2].astype(int); starts = r[ok, 0]
        pairs = []
        for s in range(len(S)):                            # per frame: best of the nearby window offsets, +-3 frames
            near = offs[np.abs(starts + align.W // 2 - s) < 600] if ok.any() else []
            best = (-1, None)
            for o in set(int(x) for x in near):
                for d in range(-3, 4):
                    k = s + o + d
                    if 0 <= k < len(Vn):
                        c = float(Vn[k] @ S[s])
                        if c > best[0]: best = (c, k)
            if best[1] is not None and best[0] > 0.9: pairs.append([s, best[1], round(best[0], 3)])
        p = np.array(pairs) if pairs else np.zeros((0, 3))
        log(f'{sid}: {len(S)} frames, matched {len(p)} ({len(p) / max(1, len(S)) * 100:.0f}%)'
            + (f', film {p[:, 1].min() / 24 / 60:.1f}-{p[:, 1].max() / 24 / 60:.1f} min' if len(p) else ''))
        out[sid] = {'crop': crop, 'pairs': pairs}
    json.dump(out, open(prj.w('ref_map.json'), 'w'))


# ---------------------------------------------------------------------- dust check (offline validation gate, no encode needed)
def _luma(planes):
    return planes[0] * 0.25 + planes[1] * 0.5 + planes[2] * 0.25


def dust_check(prj, sub='dust', max_edge=250, max_uniform=250, max_worst=80, seed=5):
    """Validate the scanned specks on the frames that matter, without encoding: every shot-first/last frame (capped), 1 in 24,
    and the frames with the most specks. Per sampled frame the fills are applied exactly as the render does, then:
      left      specks a strict re-detection still finds on the cleaned frame (target ~0)
      rejected  candidate blobs the strict pass refused (ring did not line up): suspicious, shown on a sheet to judge
      two-frame specks present on t and t+1 (found only against t-1 / t+2) that the normal pass cannot see
      scratch    thin vertical lines that stay put over t-2..t+2
      grain / edge   grain level and edge energy at each fill vs the pixels around it (1.0 = invisible)
    Writes reports/dust_check.md and sheets reports/dust_fills.png, dust_worst.png, dust_rejects.png."""
    import pickle
    rng = np.random.default_rng(seed)
    V = json.load(open(prj.w('probe.json')))['video']; W, H = map(int, V['crop'].split(':')[:2])
    dv = _vcuts(prj); nv = len(dv)
    cache = DustCache(prj, sub)
    if not cache.blocks: raise SystemExit(f'no scanned blocks in work/{sub}: run dust-scan (or dust-scan-block --sub {sub})')
    covered = np.zeros(nv, bool); counts = {}
    for a, b, f in cache.blocks:
        covered[a:b] = True
        d = pickle.load(open(f, 'rb'))['frames']; counts.update({t: len(s) for t, s in d.items()})
    starts = np.flatnonzero(dv > CUT); edges = np.unique(np.r_[starts, starts - 1]); edges = edges[(edges >= 2) & (edges < nv - 2)]
    edges = edges[covered[edges]]; uni = np.flatnonzero(covered)[::24]; uni = uni[(uni >= 2) & (uni < nv - 2)]
    worst = np.array(sorted(counts, key=counts.get, reverse=True)[:max_worst], int)
    pick = lambda arr, k: arr if len(arr) <= k else np.sort(rng.choice(arr, k, replace=False))
    sample = sorted(set(pick(edges, max_edge).tolist()) | set(pick(uni, max_uniform).tolist()) | set(worst.tolist()))
    log(f'dust check: {len(sample)} frames ({len(pick(edges, max_edge))} shot edges, {len(pick(uni, max_uniform))} uniform, {len(worst)} worst) from {covered.sum()} scanned frames')
    vf = None
    from .video import deint_chain
    vf = ','.join(x for x in (deint_chain(V), f'crop={V["crop"]}', _rgb48(V, match.matrix_of(V))) if x)
    rows, fills, rejs_all, scr_frames, lefts = [], [], [], [], []
    def crop8(P, cx, cy):                        # 48x48 8-bit BGR crop around a point (keeps memory small)
        x0, y0 = min(max(0, cx - 24), W - 48), min(max(0, cy - 24), H - 48)
        return (cv2.merge([P[2][y0:y0 + 48, x0:x0 + 48], P[1][y0:y0 + 48, x0:x0 + 48], P[0][y0:y0 + 48, x0:x0 + 48]]) * 255).clip(0, 255).astype(np.uint8)
    for t in sample:
        k0 = t - 2
        p = frame_pipe(V, vf, W, H, 'rgb48le', start_frame=k0, nframes=5)
        raw = {}
        for k in range(k0, k0 + 5):
            b = read_exact(p.stdout, W * H * 6)
            if b is None: break
            raw[k] = Frame(b, W, H)
        p.kill()
        if t + 2 not in raw: continue
        shot = {k0: 0}
        for k in range(k0 + 1, k0 + 5): shot[k] = shot[k - 1] + (1 if dv[k] > CUT else 0)
        sp = cache.get(t) or []
        rj = []
        Ft = raw[t]
        clean = fill_specks(Ft, {o: raw.get(t + o) for o in {s['nbo'] for s in sp}}, sp, seed=t)
        Fc = _frame_of(clean, W, H)
        # what a strict re-detection still finds on the cleaned frame (target ~0), and the candidates the strict pass refused
        raw2 = dict(raw); raw2[t] = Fc
        left_sp = find_all(raw2, t, shot)
        left = len(left_sp)
        for s in left_sp[:6]: lefts.append(crop8(clean, s['x'] + s['w'] // 2, s['y'] + s['h'] // 2))
        find_all(raw, t, shot, rejects=rj)
        two = sum(1 for s in sp if abs(s['nbo']) == 2)           # fills only possible thanks to the two-frame passes
        same = lambda x: x in raw and shot[x] == shot[t]
        # scratch: thin vertical line at the same x on all 5 frames
        cols = []
        for k in range(t - 2, t + 3):
            if k not in raw or not same(k): continue
            y = raw[k].y; hp = y - cv2.blur(y, (21, 1)); cols.append(np.median(hp[8:-8], axis=0))
        scr = 0
        if len(cols) >= 4:
            c = np.array(cols); mn = c.min(0); mx = c.max(0)
            persist = ((mn > 0.012) | (mx < -0.012))
            scr = int(persist[3:-3].sum() > 0 and persist[3:-3].sum() <= 6)
            if scr: scr_frames.append(t)
        # patch visibility
        yc = _luma(clean); hp = yc - cv2.GaussianBlur(yc, (0, 0), 2.0)
        gx = cv2.Sobel(yc, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(yc, cv2.CV_32F, 0, 1, ksize=3); gm = np.hypot(gx, gy)
        for s in sp:
            x, y0, w, h = s['x'], s['y'], s['w'], s['h']
            xa, ya, xb, yb = max(0, x - 18), max(0, y0 - 18), min(W, x + w + 18), min(H, y0 + h + 18)
            blob = np.zeros((yb - ya, xb - xa), np.uint8)
            blob[y0 - ya:y0 - ya + h, x - xa:x - xa + w] = np.unpackbits(np.frombuffer(s['m'], np.uint8))[:w * h].reshape(h, w)
            ins = cv2.dilate(blob, _DISK7) > 0
            bnd = (cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (cv2.dilate(blob, _DISK5) == 0)
            out = (cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0) & (cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) == 0)
            sl = (slice(ya, yb), slice(xa, xb))
            if ins.sum() < 25 or out.sum() < 60: continue
            g_in, g_out = float(hp[sl][ins].std()), float(hp[sl][out].std()) + 1e-6
            e_b, e_o = float(gm[sl][bnd].mean()), float(gm[sl][out].mean()) + 1e-6
            cx, cy = x + w // 2, y0 + h // 2
            fills.append(dict(t=t, x=x, y=y0, w=w, h=h, grain=g_in / g_out, edge=e_b / e_o, before=crop8(Ft.p, cx, cy), after=crop8(clean, cx, cy)))
        rows.append(dict(t=t, n=len(sp), left=left, rej=len(rj), two=two, scr=scr))
        for r in [q for q in rj if q[5] >= 8][:8]: rejs_all.append((t, r, crop8(Ft.p, r[0] + r[2] // 2, r[1] + r[3] // 2)))
        if len(fills) > 3000: fills = fills[-3000:]
        if len(rejs_all) > 3000: rejs_all = rejs_all[-3000:]
    # ---- report
    R = rows; nfr = len(R); tot = sum(r['n'] for r in R)
    g = np.array([f['grain'] for f in fills]); e = np.array([f['edge'] for f in fills])
    lines = [f'- frames checked: {nfr} (shot edges, 1 in 24, and the {len(worst)} worst by speck count)',
             f'- fills: {tot} specks removed ({tot / max(1, nfr):.1f} per frame on average)',
             f'- **left after fill (strict re-detection): {sum(r["left"] for r in R)}** ({sum(r["left"] for r in R) / max(1, nfr) * 100:.1f} per 100 frames; target < 1)',
             f'- rejected candidates (neighbours did not line up around them): {sum(r["rej"] for r in R)}, on {sum(1 for r in R if r["rej"])} frames: see sheet, judge missed dust vs real detail',
             f'- fills that only the two-frame passes could make: {sum(r["two"] for r in R)} ({sum(r["two"] for r in R) / max(1, tot) * 100:.1f}% of fills)',
             f'- frames with a thin vertical line that stays put over 5 frames: {len(scr_frames)} ({len(scr_frames) / max(1, nfr) * 100:.1f}%)']
    if len(g):
        lines += [f'- grain inside vs around fills (1.0 = invisible): median {np.median(g):.2f}, 5-95% {np.percentile(g, 5):.2f}-{np.percentile(g, 95):.2f}; '
                  f'{(np.abs(np.log(g)) > np.log(1.3)).mean() * 100:.1f}% outside 0.77-1.3',
                  f'- edge energy at the fill border vs around (1.0 = no seam): median {np.median(e):.2f}, 95% {np.percentile(e, 95):.2f}; {(e > 1.5).mean() * 100:.1f}% above 1.5']
    write_report(prj.r('dust_check.md'), 'Dust check', lines)

    def tile(img, f):
        return cv2.resize(np.hstack([f['before'], f['after'], np.zeros((48, 3, 3), np.uint8)]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    def sheet(tiles, path, cols=4):
        if not tiles: return
        while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    if fills:
        pick_f = [fills[i] for i in rng.choice(len(fills), min(48, len(fills)), replace=False)]
        sheet([tile(None, f) for f in pick_f], prj.r('dust_fills.png'))
        score = [max(abs(np.log(f['grain'])), np.log(max(f['edge'], 1e-3))) for f in fills]
        sheet([tile(None, fills[i]) for i in np.argsort(score)[::-1][:48]], prj.r('dust_worst.png'))
    if lefts:
        sheet([cv2.resize(np.hstack([im, np.zeros((48, 3, 3), np.uint8)]), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
               for im in [lefts[i] for i in rng.choice(len(lefts), min(48, len(lefts)), replace=False)]], prj.r('dust_left.png'), cols=6)
    if rejs_all:
        tiles = [cv2.resize(np.hstack([img, np.zeros((48, 3, 3), np.uint8)]), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                 for _, _, img in [rejs_all[i] for i in rng.choice(len(rejs_all), min(48, len(rejs_all)), replace=False)]]
        sheet(tiles, prj.r('dust_rejects.png'), cols=6)
    log('\n'.join(lines))
    return rows
