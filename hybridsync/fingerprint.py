"""Stage 2: tiny grayscale fingerprints of both sources on their film-frame grids.
work/fp_video.npy, work/fp_audio.npy : uint8 [nframes, 576] (32x18 of the active picture)."""
import json, threading
import numpy as np
from .util import frame_pipe, log, frac

FW, FH = 32, 18


def _sar(src):
    s = src.get('sar') or '1:1'
    if ':' in str(s):
        a, b = str(s).split(':', 1)
        return float(a) / max(float(b), 1e-6)
    return float(frac(s))


def common_crop(src, other, tol=0.02):
    """Active crop for `src` center-trimmed horizontally when `src` is wider than `other` by more than `tol`
    (e.g. 2.35:1 CinemaScope vs 2.19:1 overscan-cropped DVD upscale), so both fingerprints share min(ar, oar).
    Used only for 32x18 fingerprinting and QA lip-sync checks; the rendered output keeps src's full crop."""
    w, h, x, y = map(int, src['crop'].split(':'))
    ow, oh, _, _ = map(int, other['crop'].split(':'))
    sar, osar = _sar(src), _sar(other)
    ar = (w * sar) / max(h, 1)
    oar = (ow * osar) / max(oh, 1)
    if (ar - oar) / max(ar, oar, 1e-6) <= tol:
        return src['crop']
    nw = max(2, min(w, int(round(h * oar / sar)) & ~1))
    nx = x + (w - nw) // 2
    return f'{nw}:{h}:{nx}:{y}'


def common_crop_for_output(V, A, crop_bars=True, tol=0.02):
    """Crop filter string to apply to the rendered output file so qa.py's 32x18 check matches fp_audio.npy."""
    cc = common_crop(V, A, tol=tol)
    if crop_bars:
        cw, ch, cx, cy = map(int, cc.split(':'))
        vw, vh, vx, vy = map(int, V['crop'].split(':'))
        if (cw, ch) == (vw, vh):
            return None
        return f'{cw}:{ch}:{cx - vx}:{cy - vy}'
    return cc if cc != f'{V["width"]}:{V["height"]}:0:0' else None


def _grab(src, out, res, key, crop=None):
    vf = f'crop={crop or src["crop"]},scale={FW}:{FH}:flags=area,format=gray'
    p = frame_pipe(src, vf, FW, FH, 'gray')
    data = p.stdout.read()
    p.wait()
    a = np.frombuffer(data, np.uint8)
    a = a[:len(a) // (FW * FH) * FW * FH].reshape(-1, FW * FH)
    np.save(out, a)
    res[key] = len(a)


def run(prj):
    prj.need('probe')
    pr = json.load(open(prj.w('probe.json')))
    crops = {'video': common_crop(pr['video'], pr['audio']), 'audio': common_crop(pr['audio'], pr['video'])}
    for r in ('video', 'audio'):
        if crops[r] != pr[r]['crop']:
            log(f'aspect-matching {r} fingerprint crop: {pr[r]["crop"]} -> {crops[r]}')
    res = {}
    th = [threading.Thread(target=_grab, args=(pr[r], prj.w(f'fp_{r}.npy'), res, r, crops[r])) for r in ('video', 'audio')]
    log('fingerprinting both sources (a few minutes)...')
    for t in th: t.start()
    for t in th: t.join()
    for r in ('video', 'audio'):
        fps = float(frac(pr[r]['film_fps']))
        log(f'{r}: {res.get(r)} film frames ({res.get(r, 0) / fps:.0f} s at {pr[r]["film_fps"]})')
        if not res.get(r):
            raise SystemExit(f'fingerprint failed for {r} source')
    prj.mark('fingerprint', frames=res, crops=crops)
