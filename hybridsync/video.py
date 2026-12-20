"""Stage 8: render the picture (x265 10-bit by default), active picture only (no black bars).

Frames are produced in output order from three sources (see timeline.py) and piped to one encoder.
--start / --seconds render a preview slice (for checking seams and grading quickly).
-> work/video.mkv  (or work/preview.mkv)
"""
import json, os, subprocess, sys, time
import numpy as np
from .util import frame_pipe, read_exact, log, decode_args, FILM

PIX = 'yuv420p10le'   # whole picture path in 10-bit; LUT applied in 16-bit RGB (no banding)


def deint_chain(src, enabled=True):
    """Removes combing baked into a progressive file. For SD interlaced video that was upscaled without
    deinterlacing, the fields only line up at the native line count, so deinterlace there and scale back.
    idet gates it: frames without combing only make the (visually lossless) resolution round trip."""
    n = src.get('interlaced_lines')
    if not (enabled and n):
        return ''
    core = 'idet,bwdif=mode=send_frame:parity=auto:deint=interlaced'
    if n >= src['height']:
        return core
    return f"scale={src['width']}:{n}:flags=lanczos,{core},scale={src['width']}:{src['height']}:flags=spline"


def out_geometry(V, crop):
    if crop:
        w, h, x, y = map(int, V['crop'].split(':'))
        return w, h, f'crop={V["crop"]}'
    return V['width'], V['height'], None


def geometry_for(m, a):
    """match.json with the fill crop measured nearest A frame `a` (framing that drifts by reel), else as is."""
    for a0, a1, rect in m.get('geometry_at') or []:
        if a0 <= a < a1:
            return {**m, 'geometry': rect}
    return m


def insert_chain(A, V, m, lut, W, H, crop_bars, sd_cleanup=True):
    """A frame -> V's active picture rectangle, graded with `lut`.

    SD sources (DVD) are blown up ~2.5-3x. A sharp scaler then enlarges MPEG-2 blocking and
    mosquito noise, which reads as 'pixelated'. For those: light temporal denoise + deblock first,
    spline scaler, and a contrast-adaptive sharpen after (unsharp rang into halos). Nothing is
    invented; compression damage just isn't magnified. Scaling and grading run at 16 bits, so the
    LUT lifting dark DVD shadows can't stretch 8-bit steps into blotches."""
    x0, y0, w, h = m['geometry']
    vw, vh, vx, vy = map(int, V['crop'].split(':'))
    sx, sy = vw / w, vh / h
    SW, SH = max(vw, round(A['width'] * sx)), max(vh, round(A['height'] * sy))
    X, Y = max(0, min(round(x0 * sx), SW - vw)), max(0, min(round(y0 * sy), SH - vh))
    sd = sd_cleanup and A['height'] <= 576 and max(sx, sy) > 1.5
    pre = 'hqdn3d=1.5:1.5:4:4,pp7=qp=6:mode=medium,' if sd else ''
    post = ',cas=0.35' if sd else ''
    di = deint_chain(A, sd_cleanup is not None)
    pre = (di + ',' if di else '') + pre + 'format=yuv444p16le,'
    vf = (f'{pre}scale={SW}:{SH}:flags={"spline" if sd else "lanczos"},setsar=1,crop={vw}:{vh}:{X}:{Y}{post},'
          + lut_chain(lut, m['matrix_a'], m['matrix_v']))
    if not crop_bars:
        vf += f',pad={W}:{H}:{vx}:{vy}:black'
    return vf


def lut_chain(lut, m_in, m_out):
    """YUV -> 16-bit RGB -> 3D LUT (skipped when lut is None) -> 10-bit YUV."""
    return (f'scale=in_range=tv:in_color_matrix={m_in}:out_range=pc:flags=accurate_rnd,format=gbrp16le,'
            + (f'lut3d=file={os.path.basename(lut)}:interp=tetrahedral,' if lut else '')      # cwd is the work folder
            + f'scale=out_range=tv:out_color_matrix={m_out}:flags=accurate_rnd,format=yuv420p10le')


def encoder_cmd(prj, V, W, H, out, fast=False):
    """fast: the [video_fast] settings (hardware or ultrafast encode for checking sync), else [video]."""
    c = prj.cfg['video_fast'] if fast else prj.cfg['video']; col = V['color'] or {}
    cmd = ['ffmpeg', '-y', '-v', 'error', '-stats', '-f', 'rawvideo', '-pix_fmt', PIX, '-video_size', f'{W}x{H}',
           '-framerate', f'{FILM.numerator}/{FILM.denominator}', '-i', '-', '-c:v', c['encoder'], '-preset', c['preset']]
    q = str(c.get('quality', c.get('crf', 18)))
    if c['encoder'] == 'hevc_qsv':                       # Intel Quick Sync, ICQ rate control
        cmd += ['-global_quality', q, '-profile:v', 'main10']
    elif c['encoder'] == 'hevc_nvenc':
        cmd += ['-rc', 'vbr', '-cq', q, '-b:v', '0', '-profile:v', 'main10']
    elif not fast and c.get('bitrate'):                  # [video] bitrate (kbps): average-bitrate x265 for a size cap
        cmd += ['-b:v', f'{int(c["bitrate"])}k']          # (every chunk gets it, so the file lands at bitrate x runtime)
    else:
        cmd += ['-crf', q]
    cmd += ['-pix_fmt', c['pix_fmt']]
    if c['encoder'] == 'libx265' and c.get('x265_params'):
        cmd += ['-x265-params', c['x265_params']]
    for k, opt in (('color_space', '-colorspace'), ('color_transfer', '-color_trc'), ('color_primaries', '-color_primaries')):
        if col.get(k) and col[k] != 'unknown':
            cmd += [opt, col[k]]
    cmd += ['-color_range', 'tv', out]
    return cmd


CHUNK = int(600 * FILM)   # frames per independently encoded chunk (~10 min): a crash/restart costs one chunk
RCHUNK = int(150 * FILM)  # shorter chunks inside [video] repair ranges: repair is slow, so these run in parallel


def _prio(prj):
    """Process-creation flags for worker processes: below-normal priority when [video] low_priority is set (a project that
    shares the PC with other encodes); 0, i.e. unchanged behaviour, for every other project."""
    return 0x00004000 if os.name == 'nt' and prj.cfg['video'].get('low_priority') else 0


def _kill_tree(p):
    """Stop a worker and every process it started (its ffmpeg decoders and encoder)."""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], capture_output=True)
    else:
        p.kill()


def chunk_sigs(prj, edges):
    """Hash of each chunk's timeline slice (which source and frame every output frame shows)."""
    import hashlib
    t = np.load(prj.w('timeline.npz'))
    return [hashlib.md5(b''.join(np.ascontiguousarray(t[k][a:b]).tobytes() for k in ('mode', 'hk', 'lut'))).hexdigest()
            for a, b in zip(edges, edges[1:])]


def _needs_repair(prj):
    v = prj.cfg.get('video', {})
    return bool(v.get('repair') or v.get('transfer') or v.get('dust'))


def chunk_edges(prj, n):
    """Output frame edges of the encode chunks. Repair ranges (on V's clock; output = V frames in video-cut mode)
    get their own short chunks."""
    if _needs_repair(prj):
        from .repair import ranges, transfer_on
        rr = ranges(prj); tr_on = transfer_on(prj)
    else:
        rr = []; tr_on = False
    cuts = sorted({0, n} | {min(max(0, x), n) for r in rr for x in r})
    edges = [0]
    for a, b in zip(cuts, cuts[1:]):
        inside = tr_on or any(r0 <= a and b <= r1 for r0, r1 in rr)
        step = RCHUNK if inside else CHUNK
        k = max(1, round((b - a) / step))
        edges += [a + (b - a) * i // k for i in range(1, k + 1)]
    return edges


def _sig_diff(old, new):
    """What differs between two chunk signatures (JSON of [timeline state, match state, [video] settings, chunk edges])."""
    try:
        o, n = json.loads(old), json.loads(new)
    except ValueError:
        return ['(the saved signature is unreadable)']
    out = []
    for name, a, b in zip(('timeline state', 'match state'), o[:2], n[:2]):
        if a != b: out.append(f'{name} changed')
    ol, nl = o[2], n[2]
    for k in sorted(set(ol) | set(nl)):
        if k not in ol: out.append(f'[video] {k} added = {nl[k]!r}')
        elif k not in nl: out.append(f'[video] {k} removed (was {ol[k]!r})')
        elif ol[k] != nl[k]: out.append(f'[video] {k}: {ol[k]!r} -> {nl[k]!r}')
    if o[3] != n[3]: out.append('chunk boundaries changed')
    return out or ['(no difference found)']


def run(prj, start=None, seconds=None, fast=False):
    """fast: render with the [video_fast] encoder into its own chunk folder / output / state key, so the quality
    encode's chunks (and its 'video' state) are never touched."""
    prj.need('match', 'timeline')
    if start is not None:
        tl = json.load(open(prj.w('timeline.json')))
        o0 = int(start * FILM)
        o1 = o0 + int(seconds * FILM) if seconds else tl['frames']
        return render(prj, o0, o1, prj.w('preview_fast.mkv' if fast else 'preview.mkv'), mark='preview', fast=fast)
    from .gates import require_plan                # timeline + grade checked before a frame is encoded
    require_plan(prj, 'fast-check render' if fast else 'render')
    if not fast:                                   # the quality encode: only after the fast-check passed every frame
        from .framescan import require_fast_check_ok
        require_fast_check_ok(prj)
    n = json.load(open(prj.w('timeline.json')))['frames']
    cdir = prj.w('chunks_fast' if fast else 'chunks'); os.makedirs(cdir, exist_ok=True)
    edges = chunk_edges(prj, n)
    # chunks are only valid for the timeline/match/settings they were made with
    look = {k: v for k, v in prj.cfg['video'].items() if k != 'workers'}     # speed settings don't change the picture
    if fast:                                      # (the quality run's signature stays exactly as it was)
        look['_fast'] = {k: v for k, v in prj.cfg['video_fast'].items() if k != 'workers'}
    sig = json.dumps([prj.state()['timeline'], prj.state()['match'], look, edges], sort_keys=True, default=str)
    sp = os.path.join(cdir, 'signature.json')
    if not os.path.exists(sp) or open(sp).read() != sig:
        done = [f for f in os.listdir(cdir) if len(f) == 8 and f[:4].isdigit() and f.endswith('.mkv')]
        if done and os.path.exists(sp) and '--force' not in sys.argv:
            # a new [video] default (another edit of config.py) once wiped 6 finished chunks = hours of x265: never silently
            raise SystemExit(f'{len(done)} finished chunks in {cdir} were made with different settings/timeline, so the run '
                             f'would delete them:\n  ' + '\n  '.join(_sig_diff(open(sp).read(), sig)) +
                             '\nIf that change is harmless for the picture, restore it; if it is wanted, re-run with --force '
                             'to discard those chunks and render again.')
        for f in os.listdir(cdir): os.remove(os.path.join(cdir, f))
        open(sp, 'w').write(sig)
    parts = [os.path.join(cdir, f'{ci:04d}.mkv') for ci in range(len(edges) - 1)]
    # ... and each chunk for its own slice of the timeline: a re-run timeline re-renders only the chunks it changed
    csig = chunk_sigs(prj, edges)
    for f, s in zip(parts, csig):
        if os.path.exists(f) and (not os.path.exists(f + '.sig') or open(f + '.sig').read() != s):
            os.remove(f)
    todo = [ci for ci, f in enumerate(parts) if not os.path.exists(f)]
    log(f'{len(parts) - len(todo)}/{len(parts)} chunks already done')
    workers = max(1, int(prj.cfg['video_fast' if fast else 'video'].get('workers', 1)))
    if workers == 1:
        for ci in todo:
            log(f'chunk {ci + 1}/{len(parts)}: frames {edges[ci]}..{edges[ci + 1]}')
            render(prj, edges[ci], edges[ci + 1], parts[ci] + '.part.mkv', mark=None, fast=fast)
            os.replace(parts[ci] + '.part.mkv', parts[ci])
            open(parts[ci] + '.sig', 'w').write(csig[ci])
    else:
        # each chunk in its own process (a fresh interpreter sets the output rate before importing this module)
        running, tries = {}, {}
        try:
            while todo or running:
                while todo and len(running) < workers:
                    ci = todo.pop(0); tries[ci] = tries.get(ci, 0) + 1
                    cmd = [sys.executable, '-m', 'hybridsync', 'render-chunk', prj.root, '--frames', f'{edges[ci]}:{edges[ci + 1]}',
                           '--out', parts[ci] + '.part.mkv'] + (['--fast'] if fast else [])
                    lp = parts[ci] + f'.try{tries[ci]}.log'  # one log per attempt: a dying chunk's children may still hold the last one
                    fh = open(lp, 'w')
                    running[ci] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    creationflags=_prio(prj)), fh, lp)
                    log(f'chunk {ci + 1}/{len(parts)} started: frames {edges[ci]}..{edges[ci + 1]}')
                time.sleep(2)
                for ci, (p, fh, lp) in list(running.items()):
                    if p.poll() is None: continue
                    del running[ci]; fh.close()
                    if p.returncode:
                        _kill_tree(p)                # its decoders/encoder must not linger and hold memory
                        if tries[ci] < 3:            # a long parallel run can lose one process; one chunk's work is lost, not the run
                            log(f'chunk {ci + 1} failed (try {tries[ci]}), retrying; see {lp}')
                            todo.insert(0, ci); continue
                        raise SystemExit(f'chunk {ci + 1} failed 3 times, see {lp}')
                    os.replace(parts[ci] + '.part.mkv', parts[ci])
                    open(parts[ci] + '.sig', 'w').write(csig[ci])
                    log(f'chunk {ci + 1}/{len(parts)} done ({sum(os.path.exists(f) for f in parts)}/{len(parts)})')
        finally:
            for p, fh, _ in running.values():    # stopped or failed: no orphaned workers left rendering
                _kill_tree(p); fh.close()
    lst = os.path.join(cdir, 'list.txt')
    with open(lst, 'w') as fh:
        fh.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
    out = prj.w('video_fast.mkv' if fast else 'video.mkv')
    log(f'joining {len(parts)} chunks -> {out}')
    r = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('chunk join failed: ' + r.stderr[-400:])
    prj.mark('video_fast' if fast else 'video', frames=n, file=out)
    log('video done')


def render(prj, o0, o1, out, mark=None, fast=False):
    pr = json.load(open(prj.w('probe.json'))); V, A = pr['video'], pr['audio']
    tl = json.load(open(prj.w('timeline.json'))); m = json.load(open(prj.w('match.json')))
    crop_bars = prj.cfg['output']['crop_black_bars']
    W, H, vcrop = out_geometry(V, crop_bars)
    FS = W * H * 3   # yuv420p10le: 1.5 samples/pixel x 2 bytes
    orig_cwd = os.getcwd()
    os.chdir(prj.work)          # LUT files are referenced by bare name inside ffmpeg filters
    try:
        return _render_in_work(prj, V, A, tl, m, crop_bars, W, H, vcrop, FS, o0, o1, out, mark, fast)
    finally:
        os.chdir(orig_cwd)


def _render_in_work(prj, V, A, tl, m, crop_bars, W, H, vcrop, FS, o0, o1, out, mark, fast):
    log(f'rendering output frames {o0}..{o1} ({(o1 - o0) / float(FILM) / 60:.1f} min) at {W}x{H} -> {out}')
    elog = out + '.encode.log'               # per output: parallel chunks must not share one log
    efh = open(elog, 'w')
    enc = subprocess.Popen(encoder_cmd(prj, V, W, H, out, fast), stdin=subprocess.PIPE, stderr=efh)
    to_a = m.get('grade') == 'audio'          # V graded to the audio source's colours, A footage left as is
    chunks = m.get('lut_v_chunks') or ([[0, 10 ** 9, m['lut_v']]] if to_a else [[0, 10 ** 9, None]])
    di = deint_chain(V, prj.cfg['video'].get('deinterlace', 'auto') != 'off')

    def vvf_of(c):                            # chunk edges sit on V hard cuts: the LUT changes only at a cut
        lut = chunks[c][2]
        return ','.join(x for x in (di, vcrop, lut_chain(lut, m['matrix_v'], m['matrix_v']) if lut else None, 'format=' + PIX) if x)
    chunk_of = lambda idx: next((i for i, c in enumerate(chunks) if c[0] <= idx < c[1]), len(chunks) - 1)
    hp = None; hpos = 0; hchunk = -1; pending = None; last = None
    vlast = [None]                            # last V frame read (repeated if the decoder drops the file's final frame)
    V_END = len(np.load(prj.w('fp_video.npy'), mmap_mode='r'))
    if _needs_repair(prj):
        from . import repair
        segs = repair.segments(prj, V_END)
        al_np = np.load(prj.w('align.npz'))
    else:
        repair = None; segs = []; al_np = None
    reps = {(a, b): None for a, b, _, _ in segs}
    kind_of = {(a, b): (c, s) for a, b, c, s in segs}

    fix = m.get('shot_fix')                  # per-shot residual grade (match.py): constant within a shot
    fix_starts = np.array(fix['starts']) if fix else None
    NY = W * H

    def shot_fixed(b, idx):
        a, off, c, du, dv = fix['params'][int(np.searchsorted(fix_starts, idx, 'right')) - 1]
        x = np.frombuffer(b, np.uint16).astype(np.float32)
        x[:NY] = x[:NY] * a + off
        x[NY:] = (x[NY:] - 512) * c + 512
        x[NY:NY + NY // 4] += du; x[NY + NY // 4:] += dv
        np.clip(x[:NY], 64, 940, out=x[:NY]); np.clip(x[NY:], 64, 960, out=x[NY:])
        return (x + 0.5).astype(np.uint16).tobytes()

    held = [None, None]                       # last frame returned: a re-timed shot holds a V frame (no re-seek)

    def read_v(idx):
        nonlocal pending
        if pending is not None and pending[0] == idx:
            b = pending[1]; pending = None; return b
        if held[0] == idx:
            return held[1]
        b = read_v_raw(idx)
        repaired = any(k0 <= idx < k1 for k0, k1 in reps)      # already in A's colours frame by frame
        b = shot_fixed(b, idx) if fix and not repaired else b
        held[0], held[1] = idx, b
        return b

    def read_v_raw(idx):
        nonlocal hp, hpos, hchunk
        for (k0, k1), rp in reps.items():
            if k0 <= idx < k1:
                for key, other in reps.items():      # one segment at a time: a finished one releases its decoders
                    if other is not None and key != (k0, k1):
                        other.close(); reps[key] = None
                if rp is None:
                    rp = reps[(k0, k1)] = repair.Repair(prj, V, A, al_np, m, k0, k1, W, H, *kind_of[(k0, k1)])
                vlast[0] = rp.get(idx); return vlast[0]
        c = chunk_of(idx)
        if hp is None or c != hchunk or idx < hpos or idx - hpos > 2000:
            if hp: hp.kill()
            hp = frame_pipe(V, vvf_of(c), W, H, PIX, start_frame=idx, nframes=10 ** 9); hpos = idx; hchunk = c
        while hpos < idx:
            fr = read_exact(hp.stdout, FS)
            if fr is None:
                if idx < V_END - 3: raise SystemExit(f'video source ended at {hpos}')
                break
            vlast[0] = fr; hpos += 1
        b = read_exact(hp.stdout, FS)
        if b is None:
            if vlast[0] is None or idx < V_END - 3: raise SystemExit(f'video source ended at {idx}')
            return vlast[0]           # decoder drops the very last frame(s) of a file: repeat the previous one
        vlast[0] = b; hpos += 1; return b

    pos = 0
    for gi, g in enumerate(tl['groups']):
        kind, n = g[0], g[2]
        a, b = max(pos, o0), min(pos + n, o1)
        if a < b:
            skip, cnt = a - pos, b - a
            if kind == 'V':
                for q in range(cnt):
                    last = read_v(g[1] + skip + q); enc.stdin.write(last)
            elif kind == 'A':
                lut = None if to_a else m['luts'].get(str(g[3]), m['luts']['0'])
                p = frame_pipe(A, insert_chain(A, V, geometry_for(m, g[1] + skip), lut, W, H, crop_bars,
                                               prj.cfg['video'].get('sd_cleanup', True)), W, H, PIX,
                               start_frame=g[1] + skip, nframes=cnt)
                for _ in range(cnt):
                    fr = read_exact(p.stdout, FS)
                    if fr is None:                       # decoder can end a frame early at the very end of the file
                        if last is None or _ > cnt - 3: fr = last
                        else: raise SystemExit(f'audio-source picture ended in group {gi}')
                    enc.stdin.write(fr); last = fr
                p.kill()
            else:
                nxt_g = tl['groups'][gi + 1] if gi + 1 < len(tl['groups']) else None
                nxt = None
                if nxt_g and nxt_g[0] == 'V':
                    nxt = read_v(nxt_g[1]); pending = (nxt_g[1], nxt)
                if last is None:
                    last = nxt
                a8 = np.frombuffer(last, np.uint16).astype(np.float32)
                c8 = np.frombuffer(nxt if nxt is not None else last, np.uint16).astype(np.float32)
                for q in range(skip + 1, skip + cnt + 1):
                    if g[3] or nxt is None:
                        fr = last
                    else:
                        wq = q / (n + 1); fr = (a8 * (1 - wq) + c8 * wq + 0.5).astype(np.uint16).tobytes()
                    enc.stdin.write(fr)
        pos += n
        if pos >= o1: break
        if gi % 20 == 0 or gi == len(tl["groups"]) - 1:
            log(f'  group {gi}/{len(tl["groups"])}  frame {pos}/{o1} ({pos / o1 * 100:.1f}%)')
    if hp: hp.kill(); hp.wait()
    for rp in reps.values():
        if rp: rp.close()
    enc.stdin.close(); enc.wait(); efh.close()
    if enc.returncode:
        raise SystemExit(f'encoder failed, see {elog}')
    if mark:
        prj.mark(mark, frames=o1 - o0, file=out)
        log('video done')
