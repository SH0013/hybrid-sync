"""Every-frame picture scan: the check that would have caught every encoding defect before an encode was started.

Earlier encodes were launched three times after "33-point sweeps" of a few hundred frames, while the picture had a
1-frame jump-and-snap-back once a second (0:52, a seek-misplaced interpolated frame), a once-a-second green pulse
(1:01:22, interpolated frames in the wrong colour matrix) and short flashes. All of these are visible in a tiny
thumbnail of every frame, so this decodes the WHOLE file once at 32x18 and looks at all of it:

- flashes: 1-8 frames that differ from both neighbours while the frames around them match each other (a pop, a
  jump ahead that snaps back, a short flash of other footage). Action films have flash cuts of their own: with the
  project's timeline, a flash on consecutive frames of one source is the footage and is listed, not failed;
- periodic pulses: a brightness, colour or motion residual that peaks at the same phase every 24/25 frames
  (inserted or repaired frames once a second);
- long freezes inside moving footage.
The verdict is stored against the file's bytes (ledger), like audio QA; deliver-check needs both.
"""
import json, os, subprocess
import numpy as np

W, H = 32, 18
PX = W * H
FLASH_MAX = 8
CYCLES = (24, 25)
WIN = 720                   # frames per periodicity window (~30 s)


def _has_cuda():
    r = subprocess.run(['ffmpeg', '-hide_banner', '-hwaccels'], capture_output=True, text=True)
    return 'cuda' in (r.stdout or '')


def _decode_cmd(cmd, progress=True):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    ys, ms, n = [], [], 0
    fs = PX * 3
    while True:
        buf = p.stdout.read(fs * 2000)
        if not buf:
            break
        k = len(buf) // fs
        a = np.frombuffer(buf[:k * fs], np.uint8).reshape(k, 3, PX)
        ys.append(a[:, 0].copy()); ms.append(a.reshape(k, 3, PX).mean(2).astype(np.float32))
        n += k
        if progress and n % 20000 < 2000:
            print(f'  frame scan: {n} frames', flush=True)
    rc = p.wait()
    if rc != 0 or not ys:
        return None
    return np.concatenate(ys), np.concatenate(ms)


def decode(path, progress=True):
    """(Y thumbs uint8 [n, 576], means float32 [n, 3]) for every frame, decoded sequentially (never seeks)."""
    if _has_cuda():
        gpu_cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
                   '-i', path, '-map', '0:v:0', '-vf',
                   f'scale_cuda=320:180:format=yuv420p,hwdownload,format=yuv420p,scale={W}:{H}:flags=area,format=yuv444p',
                   '-f', 'rawvideo', '-']
        res = _decode_cmd(gpu_cmd, progress=progress)
        if res is not None:
            return res
    cpu_cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', '0:v:0', '-vf',
               f'scale={W}:{H}:flags=area,format=yuv444p', '-f', 'rawvideo', '-']
    res = _decode_cmd(cpu_cmd, progress=progress)
    return res if res is not None else (np.zeros((0, PX), np.uint8), np.zeros((0, 3), np.float32))


def _dist(Y, k):
    """mean |Y[i+k] - Y[i]| for every i."""
    return np.abs(Y[k:].astype(np.int16) - Y[:-k].astype(np.int16)).mean(1).astype(np.float32)


def flashes(Y, fps):
    """[(first frame, length)] of 1..FLASH_MAX-frame stretches that differ from both sides while the sides match."""
    n = len(Y)
    if n < 4:
        return []
    d1 = _dist(Y, 1)                                        # d1[i] = change from frame i to i+1
    loc = np.convolve(d1, np.ones(49) / 49, 'same')
    out, taken = [], np.zeros(n, bool)
    for L in range(1, FLASH_MAX + 1):
        if n < L + 2:
            break
        across = _dist(Y, L + 1)                            # frame i vs frame i+L+1 (the frames around the stretch)
        a = d1[:n - L - 1]; b = d1[L:n - 1]                 # step into the stretch, step out of it
        T = np.maximum(3.0, 2.5 * loc[:n - L - 1])
        hit = (a > T) & (b > T) & (across < 0.35 * np.minimum(a, b))
        for i in np.flatnonzero(hit):
            s = i + 1
            if not taken[s:s + L].any():
                out.append((int(s), L, _light_only(Y[s - 1], Y[s]))); taken[s:s + L] = True
    return sorted(out)


def _light_only(prev, cur):
    """True when the frame differs mostly by overall brightness (camera flash, lightning, strobe): the picture
    content is the same once the brightness difference is taken out."""
    a, b = prev.astype(np.float32), cur.astype(np.float32)
    raw = np.abs(b - a).mean()
    k = (b.std() + 1e-3) / (a.std() + 1e-3)
    rest = np.abs((b - b.mean()) - k * (a - a.mean())).mean()
    return bool(rest < 0.35 * raw)


def pulses(Y, M, fps):
    """[(start frame, cycle, what, strength)] for windows where a residual peaks at one phase every cycle."""
    n = len(M)
    if n < 3:
        return []
    res = {}
    for c, name, floor in ((0, 'brightness', 1.0), (1, 'colour (U)', 0.4), (2, 'colour (V)', 0.4)):
        # a pulse frame differs from BOTH neighbours while they match; a shot cut (a step that stays) scores 0 here,
        # so a montage cut on the beat every 18-25 frames is not mistaken for a pulse
        p, x, q = M[:-2, c], M[1:-1, c], M[2:, c]
        r = np.zeros(n, np.float32)
        r[1:-1] = np.maximum(0, np.minimum(np.abs(x - p), np.abs(x - q)) - np.abs(p - q)); res[name] = (r, floor)
    d1 = _dist(Y, 1); d2 = _dist(Y, 2)
    q = np.zeros(n, np.float32); q[1:-1] = np.maximum(0, d1[:-1] + d1[1:] - d2) ; res['motion'] = (q, 2.0)
    out = []
    for s in range(0, n - WIN + 1, WIN // 2):
        for name, (r, floor) in res.items():
            for c in CYCLES:
                w = r[s:s + WIN]; m = len(w) // c * c
                ph = np.sort(np.median(w[:m].reshape(-1, c), axis=0))
                base = float(np.median(ph)) + 1e-3
                if ph[-1] >= floor and ph[-1] >= 3.0 * base and ph[-1] >= 1.8 * ph[-2]:
                    out.append((s, c, name, round(float(ph[-1] / base), 1)))
                    break
    merged = []
    for s, c, name, k in out:                              # neighbouring windows with the same pulse -> one stretch
        if merged and merged[-1][2] == name and s - merged[-1][1] <= WIN:
            merged[-1][1] = s + WIN
        else:
            merged.append([s, s + WIN, name, c, k])
    return merged


def freezes(Y, fps, min_len=None):
    min_len = min_len or int(round(fps))                  # a second of stillness inside moving footage
    d1 = _dist(Y, 1)
    still = d1 < 0.05
    out, i = [], 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]: j += 1
            pre, post = d1[max(0, i - 24):i], d1[j:j + 24]
            if j - i >= min_len and len(pre) and len(post) and np.median(pre) > 1.5 and np.median(post) > 1.5:
                out.append((i + 1, j - i))
            i = j
        else:
            i += 1
    return out


def _fps(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=avg_frame_rate,r_frame_rate',
                        '-of', 'json', path], capture_output=True, text=True)
    s = (json.loads(r.stdout or '{}').get('streams') or [{}])[0]
    from fractions import Fraction
    for k in ('avg_frame_rate', 'r_frame_rate'):
        try:
            v = Fraction(s.get(k, '0/1'))
            if v > 0: return float(v)
        except (ValueError, ZeroDivisionError):
            pass
    return 24000 / 1001


def plan_sources(prj):
    """(source id, source frame) per output frame from the project's timeline: 0 = video source frame hk,
    1 = audio source frame. None if there is no timeline."""
    p = prj.w('timeline.npz')
    if not os.path.exists(p):
        return None
    t = np.load(p)
    kept, mode, hk = t['kept'], t['mode'], t['hk']
    vid = np.isin(mode[kept], (1, 3))
    return np.where(vid, 0, 1).astype(np.int8), np.where(vid, hk[kept], kept).astype(np.int64)


def in_footage(s, L, plan):
    """True when the frames around and inside the flash are consecutive frames of ONE source: the plan did not make
    it (no switch, no jump); it is in that source's footage (a flash cut of the edit, or a defect of that source)."""
    sid, idx = plan
    a, b = s - 1, s + L + 1
    if a < 0 or b > len(sid):
        return False
    return bool((sid[a:b] == sid[a]).all() and (np.diff(idx[a:b]) == 1).all())


def analyse(Y, M, fps, plan=None):
    """(ok, lines). plan: plan_sources() of the project that rendered this file, to tell the edit's own flash cuts
    (consecutive frames of one source) from flashes the plan made."""
    hm = lambda i: f'{int(i / fps // 3600)}:{int(i / fps % 3600 // 60):02d}:{i / fps % 60:05.2f}'
    allf, pu, fz = flashes(Y, fps), pulses(Y, M, fps), freezes(Y, fps)
    note = []
    if plan is not None and len(plan[0]) != len(Y):
        note = [f'timeline has {len(plan[0])} frames but the file has {len(Y)}: flashes judged without the plan']
        plan = None
    src = [(s, L) for s, L, light in allf if not light and plan is not None and in_footage(s, L, plan)]
    fl = [(s, L) for s, L, light in allf if not light and (s, L) not in src]
    lit = [(s, L) for s, L, light in allf if light]
    lines = [f'{len(Y)} frames scanned ({len(Y) / fps / 60:.1f} min at {fps:.3f} fps), every frame, no seeking'] + note + [
             f'{len(fl)} short flashes / jumps, {len(pu)} stretches with a periodic pulse, {len(fz)} long freezes, '
             f'{len(lit)} brightness-only flashes (camera flash / lightning: listed, not failed)'
             + (f', {len(src)} flashes inside one source\'s consecutive frames (the edit\'s own flash cuts: listed, '
                f'not failed; the source scan judges the sources)' if plan is not None else '')]
    for s, L in src[:40]:
        lines.append(f'  note {hm(s)}: {L}-frame flash in the source footage (consecutive source frames)')
    for s, L in fl[:60]:
        lines.append(f'  FAIL {hm(s)}: {L}-frame flash/jump (differs from both sides, which match each other; '
                     f'look at it: an intentional flash cut is the user\'s call)')
    if len(fl) > 60: lines.append(f'  ... {len(fl) - 60} more flashes')
    for s, L in lit[:30]:
        lines.append(f'  note {hm(s)}: {L}-frame brightness flash')
    for s, e, name, c, k in pu[:30]:
        lines.append(f'  FAIL {hm(s)}-{hm(e)}: {name} pulse every {c} frames ({k}x the normal frame-to-frame residual)')
    for s, L in fz[:30]:
        lines.append(f'  note {hm(s)}: picture holds still for {L} frames inside moving footage (check it is intended)')
    ok = not fl and not pu
    lines.append('RESULT: ' + ('PASS' if ok else 'DO NOT DELIVER / DO NOT ENCODE'))
    return ok, lines


def scan_file(path, report=None, accept='', prj=None):
    """Scan, write the report, store the verdict against these bytes. accept: the user's reason to accept failures.
    prj: the project whose timeline rendered this file (its plan tells the edit's own flash cuts apart)."""
    from . import ledger
    if accept:
        prev = ledger.latest(path, 'frames')
        if prev is not None:
            lines = list(prev.get('lines') or [])
            ok = bool(prev.get('ok'))
            if not ok:
                lines.append(f'ACCEPTED BY THE USER despite the failures above: {accept}')
            rep = report or prev.get('report')
            if rep:
                os.makedirs(os.path.dirname(rep), exist_ok=True)
                with open(rep, 'w', encoding='utf-8') as f:
                    f.write('# Frame scan\n\n' + '\n'.join('- ' + l for l in lines) + '\n')
            ledger.record_verdict(path, True, 'frame scan' + (' (failures accepted by the user)' if not ok else ''),
                                  lines, rep, kind='frames')
            return ok, lines
    print(f'frame scan of every frame of {os.path.basename(path)} (one sequential decode)...', flush=True)
    Y, M = decode(path)
    ok, lines = analyse(Y, M, _fps(path), plan_sources(prj) if prj is not None else None)
    if not ok and accept:
        lines.append(f'ACCEPTED BY THE USER despite the failures above: {accept}')
    if report:
        os.makedirs(os.path.dirname(report), exist_ok=True)
        with open(report, 'w', encoding='utf-8') as f:
            f.write('# Frame scan\n\n' + '\n'.join('- ' + l for l in lines) + '\n')
    ledger.record_verdict(path, ok or bool(accept), 'frame scan' + (' (failures accepted by the user)' if not ok and accept else ''),
                          lines, report, kind='frames')
    return ok, lines


# fast-check renders, then muxes: every stage the mux needs is checked BEFORE the render (example: a re-run timeline
# left match/audio/subs stale, and the mux refused only after a full render)
FAST_CHECK_NEEDS = ('timeline', 'match', 'audio', 'subs')


# ------------------------------------------------------------------ the quality encode waits for the fast-check
def fast_check_status(prj):
    """(ok, message): the fast-check render passed the frame scan and the user approved it, for the current plan."""
    from . import ledger
    st = prj.state()
    f = prj.w('video_fast.mkv')
    if 'video_fast' not in st or not os.path.exists(f):
        return False, 'no current fast-check render (run: fast-check): the quality encode waits for one that passed'
    v = ledger.latest(f, 'frames')
    if v is None:
        return False, f'the fast-check render has no frame scan: python -m hybridsync frame-scan "{prj.root}"'
    if not v['ok']:
        return False, f'the fast-check render failed the frame scan ({v.get("report")}): fix the plan, re-run fast-check'
    ap = st.get('fast_check_approved') or {}
    fp = ledger.file_print(f)
    if ap.get('sha256_ends') != fp['sha256_ends'] or ap.get('size') != fp['size']:
        return False, ('the user has not approved this fast-check render: show them [FAST CHECK].mkv (and the frame '
                       f'scan report); only after they say it is right: python -m hybridsync approve-fast-check "{prj.root}"')
    return True, 'fast-check render passed the frame scan and was approved by the user'


def require_fast_check_ok(prj):
    ok, msg = fast_check_status(prj)
    if not ok:
        raise SystemExit('quality encode refused: ' + msg)


def approve(prj):
    from . import ledger
    f = prj.w('video_fast.mkv')
    st = prj.state()
    if 'video_fast' not in st or not os.path.exists(f):
        raise SystemExit('approve-fast-check: no current fast-check render')
    v = ledger.latest(f, 'frames')
    if v is None or not v['ok']:
        raise SystemExit('approve-fast-check: the fast-check render has not passed the frame scan')
    fp = ledger.file_print(f)
    prj.mark('fast_check_approved', size=fp['size'], sha256_ends=fp['sha256_ends'])
    print('fast-check approved: the quality encode may run now')
