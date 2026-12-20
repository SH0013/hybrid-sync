"""Reusable drop+duplicate cadence repair (e.g. 25 fps masters where 1 frame/s was dropped and the next duplicated).

Workflow:
  1. Analyze the whole film: confirm the drop+duplicate phase (global_frame % cycle) across ~16 checkpoints.
  2. Render in ~10-minute resumable chunks inside <video folder>\\hybridsync_work\\...:
     - Exact PTS-anchored decode of each chunk [f0, f1) (+ 1 boundary frame on each side so edges interpolate cleanly).
     - Replace ONLY confirmed duplicate slots at `global_idx % cycle == phase` (skipping shot cuts) with the
       bidirectional motion-compensated midpoint (`minterpolate`) between frames k-1 and k+1; 24/25 frames stay untouched.
     - Encode to active-area 10-bit x265 (or chosen codec/CRF/preset) and verify exact packet count per chunk.
  3. Join chunks, mux synced audio / subtitles / chapters / cover art with clean metadata (`naming.py`), and run
     the end-to-end Audio QA gate (`audioqa.gate`).
"""
import hashlib, json, os, queue, re, subprocess, sys, threading, time
from fractions import Fraction
import numpy as np
from . import workroot, naming, audioqa
from .mux import LANG, res_label
from .audio import describe, source_dialnorm, AC3_DELAY
from .util import log, hms, write_report

DEFAULT_X265 = 'aq-mode=3:no-sao=1:deblock=-1,-1:psy-rd=2.0:psy-rdoq=1.0:open-gop=0:repeat-headers=1:log-level=error'
CHUNK_FRAMES = 7500      # 5 minutes at 25 fps (exact multiple of 25; finer resume granularity)
BATCH_FRAMES = 100       # 4 seconds per mini-batch (~410 MB RAM at 1440p)


def _even(x):
    return max(2, int(round(x)) // 2 * 2)


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        err = r.stderr.decode('utf-8', 'replace')[-1500:]
        raise SystemExit(f'command failed ({r.returncode}): {" ".join(map(str, cmd))[:260]}\n{err}')
    return r


def _kill_tree(p):
    if os.name == 'nt':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], capture_output=True)
    else:
        p.kill()


def probe_video(path):
    """Probe width, height, fps, duration, vstart, exact total frame count, and active crop."""
    j = json.loads(_run(['ffprobe', '-v', 'error', '-of', 'json', '-show_streams', '-show_format', path]).stdout)
    v = [s for s in j['streams'] if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')][0]
    a, b = v['r_frame_rate'].split('/')
    fps = Fraction(int(a), int(b))
    dur = float(j['format'].get('duration') or 0.0)
    vstart = float(v.get('start_time') or 0.0)
    nb = int(v.get('nb_frames') or (v.get('tags') or {}).get('NUMBER_OF_FRAMES') or 0)
    if not nb:
        r = _run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
                  '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', path])
        nb = int(r.stdout.decode().strip().splitlines()[-1])
    return dict(path=os.path.abspath(path), w=int(v['width']), h=int(v['height']), fps=fps,
                dur=dur, vstart=vstart, frames=nb)


def detect_crop(v):
    """Active picture crop across 5 points of the film (even dimensions)."""
    best = None
    for frac_t in (0.15, 0.32, 0.5, 0.68, 0.85):
        r = subprocess.run(['ffmpeg', '-hide_banner', '-ss', f'{v["dur"] * frac_t:.1f}', '-i', v['path'], '-t', '6',
                            '-map', '0:v:0', '-vf', 'cropdetect=24:2:0', '-an', '-f', 'null', '-'],
                           capture_output=True, text=True, errors='replace')
        m = re.findall(r'crop=(\d+):(\d+):(\d+):(\d+)', r.stderr)
        if m:
            c = tuple(map(int, m[-1]))
            if best is None or c[0] * c[1] > best[0] * best[1]:
                best = c
    if not best:
        return f'{v["w"]}:{v["h"]}:0:0'
    cw, ch, cx, cy = best
    cw -= cw % 2; ch -= ch % 2
    return f'{cw}:{ch}:{cx}:{cy}'


def analyze(v, crop, cycle=25, n_spots=16):
    """Map the drop+duplicate phase across the whole film using exact PTS-anchored global frame indices.
    Uses one single PTS-indexed decode per checkpoint so start frame and pixel diffs can never drift by 1 frame."""
    fps = float(v['fps'])
    samples = []
    W_s, H_s = 128, 54
    for ss in np.linspace(max(60.0, v['dur'] * 0.04), max(120.0, v['dur'] * 0.96), n_spots):
        f_target = int(round(float(ss) * fps))
        rdr = _PtsReader(v['path'], fps, v['vstart'], f'crop={crop},scale={W_s}:{H_s}:flags=area', W_s, H_s, f_target)
        idxs, ys = [], []
        try:
            while len(ys) < cycle * 10:
                idx, b = rdr.next_frame()
                if b is None:
                    break
                if idx < f_target:
                    continue
                idxs.append(idx)
                ys.append(np.frombuffer(b[:W_s * H_s], np.uint8).astype(np.float32))
        finally:
            rdr.close()
        if len(ys) < cycle * 3:
            continue
        f0 = idxs[0]
        a = np.array(ys)
        d1 = np.abs(np.diff(a, axis=0)).mean(1)
        n_ = len(d1) // cycle * cycle
        ph = np.median(d1[:n_].reshape(-1, cycle), axis=0)
        med_other = float(np.median(ph))
        if med_other < 0.4:
            continue
        mn = int(np.argmin(ph))
        prev_v = float(ph[(mn - 1) % cycle]); dup_v = float(ph[mn]); next_v = float(ph[(mn + 1) % cycle])
        gph = (f0 + mn) % cycle
        jr = prev_v / max(0.5 * (float(ph[(mn - 2) % cycle]) + next_v), 1e-6)
        samples.append({'ss': round(float(ss), 1), 'gph': int(gph), 'prev': round(prev_v, 2),
                        'dup': round(dup_v, 3), 'next': round(next_v, 2), 'jump_ratio': round(jr, 2)})
    if not samples:
        raise SystemExit('cadence-repair: could not find moving samples to determine duplicate phase')
    counts = {}
    for s in samples:
        counts[s['gph']] = counts.get(s['gph'], 0) + 1
    phase = max(counts, key=counts.get)
    agree = counts[phase] / len(samples)
    jr_med = float(np.median([s['jump_ratio'] for s in samples if s['gph'] == phase]))
    return {'phase': int(phase), 'agree': round(agree, 3), 'locked': agree >= 0.85,
            'jump_ratio': round(jr_med, 2), 'samples': samples}


def _interp_batch(pairs, W, H):
    """Interpolate midpoints for a list of (prev_frame, next_frame) yuv420p byte pairs in ONE ffmpeg minterpolate call."""
    if not pairs:
        return []
    fs = W * H * 3 // 2
    buf = bytearray()
    for a, b in pairs:
        buf += a; buf += b
    # Pad 2 tail frames so minterpolate flushes every midpoint
    buf += pairs[-1][1]; buf += pairs[-1][1]
    r = subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin',
        '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', '1', '-i', '-',
        '-vf', 'minterpolate=fps=2:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none',
        '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'
    ], input=bytes(buf), capture_output=True, check=True)
    out = []
    for i in range(len(pairs)):
        idx = 4 * i + 1
        off = idx * fs
        if off + fs <= len(r.stdout):
            out.append(r.stdout[off:off + fs])
        else:
            out.append(None)
    return out


class _PtsReader:
    """Exact PTS-indexed sequential frame reader for [f0, f1) with pre-roll seek."""
    def __init__(self, path, fps, vstart, vf, W, H, from_frame):
        self.fps, self.vstart = float(fps), float(vstart)
        self.fs = W * H * 3 // 2
        ss = max(0.0, from_frame / self.fps - 3.0)
        chain = (vf + ',' if vf else '') + 'showinfo'
        cmd = ['ffmpeg', '-v', 'info', '-nostats', '-nostdin'] + (['-ss', f'{ss:.3f}'] if ss > 0 else []) + [
            '-copyts', '-i', path, '-map', '0:v:0', '-an', '-sn', '-vf', chain,
            '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'
        ]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.fs * 4)
        self.q = queue.Queue()
        self.eof = False
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read_err(self):
        for line in self.p.stderr:
            if b'showinfo' in line:
                m = re.search(rb'pts_time:\s*([-\d.]+)', line)
                if m:
                    self.q.put(float(m.group(1)))

    def next_frame(self):
        b = self.p.stdout.read(self.fs)
        if not b or len(b) < self.fs:
            self.eof = True
            return None, None
        pts = self.q.get(timeout=120)
        idx = int(round((pts - self.vstart) * self.fps))
        return idx, b

    def close(self):
        try:
            self.p.kill(); self.p.wait(timeout=5)
        except OSError:
            pass


def _luma_small(frame, W, H):
    return np.frombuffer(frame[:W * H], np.uint8).reshape(H, W)[::8, ::8].astype(np.float32)


def render_chunk(video_path, fps_in, vstart, total_frames, f0, f1, out_path, crop, W, H,
                 fps_out, phase, cycle, crf, preset, x265_params=DEFAULT_X265, dup_thr=0.35, cut_thr=28.0):
    """Decode [f0, f1) (+1 boundary frame on each side), interpolate confirmed missing frames at `idx % cycle == phase`,
    and encode to 10-bit x265. Returns stats dict."""
    lo_need = max(0, f0 - 1)
    hi_need = min(total_frames, f1 + 1)
    vf = f'crop={crop},scale={W}:{H}:flags=lanczos,format=yuv420p'
    rdr = _PtsReader(video_path, fps_in, vstart, vf, W, H, lo_need)
    elog = out_path + '.encode.log'
    efh = open(elog, 'w', encoding='utf-8')
    enc = subprocess.Popen([
        'ffmpeg', '-y', '-v', 'error', '-nostdin',
        '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}',
        '-framerate', f'{fps_out.numerator}/{fps_out.denominator}',
        '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-i', '-', '-c:v', 'libx265', '-preset', preset, '-crf', str(crf), '-pix_fmt', 'yuv420p10le',
        '-x265-params', x265_params,
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
        out_path
    ], stdin=subprocess.PIPE, stderr=efh, bufsize=W * H * 3)

    stats = {'frames': 0, 'repaired': 0, 'cut_skipped': 0, 'non_dup_skipped': 0, 'pts_repeat': 0}
    buf = {}
    last_b = None
    try:
        # Advance to lo_need
        while True:
            idx, b = rdr.next_frame()
            if b is None:
                raise SystemExit(f'chunk {f0}..{f1}: decoder hit EOF before frame {lo_need}')
            last_b = b
            if idx >= lo_need:
                buf[idx] = b
                break

        def get_frame(want):
            nonlocal last_b
            while want not in buf:
                if buf and min(buf) > want:
                    # PTS hole: repeat previous available frame
                    stats['pts_repeat'] += 1
                    return last_b
                idx, b = rdr.next_frame()
                if b is None:
                    stats['pts_repeat'] += 1
                    return last_b
                last_b = b
                buf[idx] = b
                if idx > want:
                    stats['pts_repeat'] += 1
                    return last_b
            return buf[want]

        t0 = time.time()
        pos = f0
        while pos < f1:
            end = min(f1, pos + BATCH_FRAMES)
            # Load [max(lo_need, pos-1) .. min(hi_need-1, end)] into local batch
            b_lo = max(lo_need, pos - 1)
            b_hi = min(hi_need - 1, end)
            for k in range(b_lo, b_hi + 1):
                buf[k] = get_frame(k)
            # Identify missing frames in [pos, end) to interpolate
            to_fix = []
            pairs = []
            for k in range(pos, end):
                if k % cycle != phase or k <= 0 or k >= total_frames - 1:
                    continue
                if (k - 1) not in buf or (k + 1) not in buf:
                    continue
                y_prev = _luma_small(buf[k - 1], W, H)
                y_cur = _luma_small(buf[k], W, H)
                y_next = _luma_small(buf[k + 1], W, H)
                d_dup = float(np.abs(y_next - y_cur).mean())
                d_prev = float(np.abs(y_cur - y_prev).mean())
                if d_dup > dup_thr:
                    stats['non_dup_skipped'] += 1
                    continue
                if d_prev > cut_thr:
                    stats['cut_skipped'] += 1
                    continue
                to_fix.append(k)
                pairs.append((buf[k - 1], buf[k + 1]))
            mids = _interp_batch(pairs, W, H) if pairs else []
            fixed_map = {k: m for k, m in zip(to_fix, mids) if m is not None}
            stats['repaired'] += len(fixed_map)
            for k in range(pos, end):
                enc.stdin.write(fixed_map.get(k, buf[k]))
                stats['frames'] += 1
            # Prune old frames below end - 1
            for old in [x for x in buf if x < end - 1]:
                del buf[old]
            pos = end
            if (pos - f0) % 2500 == 0 or pos == f1:
                dt = max(time.time() - t0, 1e-3)
                log(f'  chunk {f0}..{f1}: {pos - f0}/{f1 - f0} frames ({(pos - f0) / dt:.2f} fps, repaired {stats["repaired"]})')
    finally:
        rdr.close()
        try:
            enc.stdin.close()
        except OSError:
            pass
        rc = enc.wait()
        efh.close()
    if rc != 0:
        raise SystemExit(f'chunk {f0}..{f1}: x265 encode failed (rc={rc}), see {elog}')
    # Verify exact frame count in the encoded chunk
    r = _run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
              '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', out_path])
    n_out = int(r.stdout.decode().strip().splitlines()[-1])
    if n_out != f1 - f0:
        raise SystemExit(f'chunk {f0}..{f1}: encoded {n_out} frames, expected {f1 - f0}')
    return stats


def verify_joined(joined_mkv, edges, fps_out, expected_frames):
    """Verify exact total packet count and smooth monotonic PTS across every chunk seam."""
    r = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
              '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', joined_mkv])
    pts = [float(x) for x in r.stdout.decode().split() if x and x != 'N/A']
    if len(pts) != expected_frames:
        raise SystemExit(f'joined video has {len(pts)} frames, expected {expected_frames}')
    pts_s = np.sort(np.array(pts, dtype=np.float64))
    dt = np.diff(pts_s)
    want_dt = 1.0 / float(fps_out)
    # Matroska timestamps are ms-quantised (+-1.5 ms jitter is normal for non-integer ms rates, 0 ms for 25 fps = 40 ms)
    bad_idx = np.where((dt < want_dt - 0.005) | (dt > want_dt + 0.005))[0]
    if len(bad_idx):
        sample = ', '.join(f'frame {i} (dt={dt[i]*1000:.1f} ms)' for i in bad_idx[:8])
        raise SystemExit(f'joined video has {len(bad_idx)} timestamp glitches across chunk seams: {sample}')
    # Explicitly verify every chunk boundary edge[1:-1]
    for e in edges[1:-1]:
        if 0 < e < len(pts_s):
            gap = (pts_s[e] - pts_s[e - 1]) * 1000.0
            if abs(gap - want_dt * 1000.0) > 5.0:
                raise SystemExit(f'chunk seam at frame {e} has bad PTS gap {gap:.2f} ms (expected {want_dt*1000:.2f} ms)')
    return len(pts), float(dt.min() * 1000.0), float(dt.max() * 1000.0)


def _join_chunks(parts, out_mkv):
    """Concatenate closed-GOP chunks cleanly (prefer mkvmerge if installed for rock-solid Matroska timestamps, else ffmpeg concat)."""
    import shutil
    mm = shutil.which('mkvmerge')
    if mm:
        cmd = [mm, '-q', '-o', out_mkv, parts[0]]
        for p in parts[1:]:
            cmd += ['+', p]
        _run(cmd)
        return 'mkvmerge'
    lst = os.path.join(os.path.dirname(parts[0]), 'list.txt')
    with open(lst, 'w', encoding='utf-8') as fh:
        fh.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
    _run(['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out_mkv])
    return 'ffmpeg-concat'


def _work_dir(video_path, out_name, explicit_dir=None):
    if explicit_dir:
        d = workroot.check(explicit_dir)
    else:
        tag = hashlib.md5(f'{os.path.abspath(video_path).lower()}|{out_name}'.encode()).hexdigest()[:8]
        d = workroot.sub(video_path, f'cadence_{tag}')
    os.makedirs(d, exist_ok=True)
    workroot.confine_temp(d)
    return d


def _probe_audio(path):
    j = json.loads(_run(['ffprobe', '-v', 'error', '-of', 'json', '-select_streams', 'a:0',
                         '-show_entries', 'stream=codec_name,channels,channel_layout,sample_rate,bit_rate:stream_tags=language',
                         path]).stdout)
    s = j['streams'][0]
    return {'codec': s.get('codec_name', ''), 'channels': int(s.get('channels', 2)),
            'layout': s.get('channel_layout', ''), 'rate': int(s.get('sample_rate', 48000)),
            'bitrate': int(s.get('bit_rate') or 0), 'language': (s.get('tags') or {}).get('language', '')}


def _scale_srt(in_srt, out_srt, factor):
    from .subs import read_srt, write_srt
    with open(in_srt, encoding='utf-8-sig', errors='replace') as fh:
        cues = read_srt(fh.read())
    scaled = [[a * factor, b * factor, t] for a, b, t in cues]
    write_srt(out_srt, scaled)
    return out_srt


def _scale_ffmeta(in_meta, out_meta, factor):
    out = []
    with open(in_meta, encoding='utf-8') as fh:
        for line in fh:
            m = re.match(r'^(START|END)=(\d+)$', line.strip())
            if m:
                out.append(f'{m.group(1)}={int(round(int(m.group(2)) * factor))}\n')
            else:
                out.append(line)
    with open(out_meta, 'w', encoding='utf-8') as fh:
        fh.writelines(out)
    return out_meta


def run_chunk_cli(args):
    """Internal worker entrypoint: render one chunk."""
    f0, f1 = map(int, args.frames.split(':'))
    cfg = json.loads(open(args.cadence_cfg, encoding='utf-8').read())
    workroot.confine_temp(cfg['work'])
    fps_in = Fraction(cfg['fps_in'])
    fps_out = Fraction(cfg['fps_out'])
    st = render_chunk(cfg['video'], fps_in, cfg['vstart'], cfg['total_frames'], f0, f1,
                      args.out, cfg['crop'], cfg['W'], cfg['H'], fps_out,
                      cfg['phase'], cfg['cycle'], cfg['crf'], cfg['preset'], cfg['x265_params'])
    with open(args.out + '.stats.json', 'w', encoding='utf-8') as fh:
        json.dump(st, fh)


def validate_inputs(args):
    """Fail fast before encoding if any requested audio, subtitle, chapter, or cover file is missing."""
    missing = []
    for label, p in (
        ('video', getattr(args, 'video', None)),
        ('subs', getattr(args, 'subs', None)),
        ('chapters', getattr(args, 'chapters', None)),
        ('cover', getattr(args, 'cover', None)),
    ):
        if p and not os.path.exists(p):
            missing.append(f'--{label}: {p}')
    for p in (getattr(args, 'audio', None) or []):
        if p and not os.path.exists(p):
            missing.append(f'--audio: {p}')
    if missing:
        raise SystemExit('input file(s) not found:\n  ' + '\n  '.join(missing))


def run_cli(args):
    """End-to-end reusable cadence-repair: analyze -> parallel chunked x265 -> join -> mux -> audio-qa."""
    t_start = time.time()
    validate_inputs(args)
    v = probe_video(args.video)
    crop = args.crop or detect_crop(v)
    cw, ch, cx, cy = map(int, crop.split(':'))
    W = _even(args.width) if args.width else cw
    H = _even(ch * W / cw) if args.width else ch
    fps_in = v['fps']
    fps_out = Fraction(str(args.out_fps)) if args.out_fps else fps_in
    cycle = 25

    title = args.title or os.path.splitext(os.path.basename(v['path']))[0]
    year = str(args.year or '')
    res = res_label(W, H)
    tag = naming.source_tag(v['path'], args.source_tag or '')
    work = _work_dir(v['path'], f'{W}x{H}_{fps_out}_crf{args.crf}_{args.preset}', args.dir)
    cdir = os.path.join(work, 'chunks')
    os.makedirs(cdir, exist_ok=True)
    reports = os.path.join(work, 'reports')
    os.makedirs(reports, exist_ok=True)

    # 1. Whole-film phase analysis (cached in work/cadence_analysis.json)
    ap_path = os.path.join(work, 'cadence_analysis.json')
    if os.path.exists(ap_path) and not args.force:
        an = json.load(open(ap_path, encoding='utf-8'))
    else:
        log(f'analyzing drop+duplicate cadence across {hms(v["dur"])} ({v["frames"]} frames)...')
        an = analyze(v, crop, cycle=cycle)
        with open(ap_path, 'w', encoding='utf-8') as fh:
            json.dump(an, fh, indent=1)
    phase = args.phase if args.phase is not None else an['phase']
    log(f'cadence: phase={phase} mod {cycle} (locked={an["locked"]}, agree={an["agree"]*100:.0f}%, jump_ratio={an["jump_ratio"]}x); '
        f'output {W}x{H} ({res}) @ {float(fps_out):.3f} fps, x265 10-bit CRF {args.crf} {args.preset}')
    if not an['locked'] and args.phase is None:
        raise SystemExit(f'cadence phase is not locked across the film ({an["agree"]*100:.0f}% agree); pass --phase to override')

    # 2. Chunked, resumable x265 render
    n_tot = v['frames']
    edges = list(range(0, n_tot, CHUNK_FRAMES))
    if edges[-1] != n_tot:
        edges.append(n_tot)
    cfg = dict(video=v['path'], work=work, fps_in=f'{fps_in.numerator}/{fps_in.denominator}',
               fps_out=f'{fps_out.numerator}/{fps_out.denominator}', vstart=v['vstart'],
               total_frames=n_tot, crop=crop, W=W, H=H, phase=int(phase), cycle=cycle,
               crf=float(args.crf), preset=args.preset, x265_params=DEFAULT_X265)
    sig = json.dumps(cfg, sort_keys=True)
    cfg_path = os.path.join(cdir, 'cadence_cfg.json')
    sig_path = os.path.join(cdir, 'signature.json')
    if os.path.exists(sig_path) and open(sig_path).read() != sig:
        if not args.force:
            raise SystemExit(f'existing chunks in {cdir} were built with different settings; re-run with --force to rebuild')
        for f in os.listdir(cdir):
            os.remove(os.path.join(cdir, f))
    with open(cfg_path, 'w', encoding='utf-8') as fh:
        json.dump(cfg, fh, indent=1)
    with open(sig_path, 'w', encoding='utf-8') as fh:
        fh.write(sig)

    parts = [os.path.join(cdir, f'{ci:04d}.mkv') for ci in range(len(edges) - 1)]
    todo = [ci for ci, f in enumerate(parts) if args.force or not os.path.exists(f)]
    log(f'{len(parts) - len(todo)}/{len(parts)} chunks already done (total {n_tot} frames)')
    workers = max(1, int(args.workers or 2))
    if workers == 1:
        for ci in todo:
            log(f'=== chunk {ci + 1}/{len(parts)}: frames {edges[ci]}..{edges[ci + 1]} ===')
            st = render_chunk(v['path'], fps_in, v['vstart'], n_tot, edges[ci], edges[ci + 1],
                              parts[ci] + '.part.mkv', crop, W, H, fps_out, int(phase), cycle,
                              float(args.crf), args.preset, DEFAULT_X265)
            os.replace(parts[ci] + '.part.mkv', parts[ci])
            with open(parts[ci] + '.stats.json', 'w', encoding='utf-8') as fh:
                json.dump(st, fh)
    else:
        running, tries = {}, {}
        repo_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        try:
            while todo or running:
                while todo and len(running) < workers:
                    ci = todo.pop(0); tries[ci] = tries.get(ci, 0) + 1
                    cmd = [sys.executable, '-m', 'hybridsync', 'cadence-chunk',
                           '--cadence-cfg', cfg_path, '--frames', f'{edges[ci]}:{edges[ci + 1]}',
                           '--out', parts[ci] + '.part.mkv']
                    lp = parts[ci] + f'.try{tries[ci]}.log'
                    fh = open(lp, 'w', encoding='utf-8')
                    running[ci] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=repo_parent), fh, lp)
                    log(f'chunk {ci + 1}/{len(parts)} started: frames {edges[ci]}..{edges[ci + 1]}')
                time.sleep(3)
                for ci, (p, fh, lp) in list(running.items()):
                    if p.poll() is None:
                        continue
                    del running[ci]; fh.close()
                    if p.returncode:
                        _kill_tree(p)
                        if tries[ci] < 3:
                            log(f'chunk {ci + 1} failed (try {tries[ci]}), retrying; see {lp}')
                            todo.insert(0, ci); continue
                        raise SystemExit(f'chunk {ci + 1} failed 3 times, see {lp}')
                    os.replace(parts[ci] + '.part.mkv', parts[ci])
                    if os.path.exists(parts[ci] + '.part.mkv.stats.json'):
                        os.replace(parts[ci] + '.part.mkv.stats.json', parts[ci] + '.stats.json')
                    done_n = sum(os.path.exists(f) for f in parts)
                    elapsed = (time.time() - t_start) / 60
                    log(f'chunk {ci + 1}/{len(parts)} done ({done_n}/{len(parts)}, {elapsed:.1f} min elapsed)')
        finally:
            for p, fh, _ in running.values():
                _kill_tree(p); fh.close()

    # 3. Join chunks and verify exact total frame count + monotonic PTS across every seam
    vid_joined = os.path.join(work, 'video_repaired.mkv')
    log(f'joining {len(parts)} closed-GOP chunks -> {vid_joined}')
    joiner = _join_chunks(parts, vid_joined)
    n_joined, min_dt, max_dt = verify_joined(vid_joined, edges, fps_out, n_tot)
    tot_repaired = sum(json.load(open(p + '.stats.json')).get('repaired', 0) for p in parts if os.path.exists(p + '.stats.json'))
    tot_cuts = sum(json.load(open(p + '.stats.json')).get('cut_skipped', 0) for p in parts if os.path.exists(p + '.stats.json'))
    log(f'video joined OK ({joiner}): {n_joined} frames, PTS dt {min_dt:.2f}..{max_dt:.2f} ms across all {len(parts)-1} seams '
        f'({tot_repaired} missing frames repaired, {tot_cuts} cuts skipped)')

    # 4. Prepare audio track(s), subtitles, chapters, cover art
    speed_factor = float(fps_in / fps_out)   # > 1.0 when slowing 25 -> 24
    aud_inputs = list(args.audio) if args.audio else [v['path']]
    req_langs = list(getattr(args, 'audio_lang', None) or [])
    aud_tracks = []   # list of dict(file, info, lang, seams)
    for ti, aud_in in enumerate(aud_inputs):
        aud_info = _probe_audio(aud_in)
        alang = ((req_langs[ti] if ti < len(req_langs) and req_langs[ti] else '')
                 or (args.default_lang if ti == 0 and args.default_lang else '')
                 or aud_info['language'] or 'und').lower()
        aud_file = aud_in
        seams = [aud_in + '.seams.json'] if os.path.exists(aud_in + '.seams.json') else []
        if abs(speed_factor - 1.0) > 1e-4:
            # Pitch-follows slowdown (e.g. 25 -> 24): asetrate + soxr, trim AC3 256-sample delay, preserve dialnorm
            codec_out = 'ac3' if aud_info['codec'] in ('ac3', 'eac3', 'dts') else 'aac'
            ext_out = 'ac3' if codec_out == 'ac3' else 'm4a'
            aud_slow = os.path.join(work, f'audio_{ti}_conformed.{ext_out}')
            dn = source_dialnorm(aud_in, 0, aud_info['codec']) if codec_out == 'ac3' else None
            new_rate = round(aud_info['rate'] / speed_factor)
            dur_out = n_tot / float(fps_out)
            af = (f'asetrate={new_rate},aresample=48000:resampler=soxr,atrim=0:{dur_out:.6f},'
                  f'afade=t=in:d=0.02:curve=qsin,afade=t=out:st={max(0.0, dur_out - 0.12):.6f}:d=0.12:curve=qsin')
            if codec_out == 'ac3':
                af += f',atrim=start_sample={AC3_DELAY},asetpts=N/SR/TB'
            enc_a = ['-c:a', codec_out, '-b:a', '640k' if codec_out == 'ac3' else '384k']
            if dn is not None:
                enc_a += ['-dialnorm', str(dn)]
            _run(['ffmpeg', '-y', '-v', 'error', '-nostdin', '-i', aud_in, '-map', '0:a:0', '-vn',
                  '-af', af, *enc_a, aud_slow])
            aud_file = aud_slow
            aud_info = _probe_audio(aud_slow)
            seams = []
        aud_tracks.append({'file': aud_file, 'info': aud_info, 'lang': alang, 'seams': seams})

    srt_file = args.subs
    if srt_file and abs(speed_factor - 1.0) > 1e-4:
        srt_file = _scale_srt(srt_file, os.path.join(work, 'subs_conformed.srt'), speed_factor)

    chap_file = args.chapters
    if chap_file and abs(speed_factor - 1.0) > 1e-4:
        chap_file = _scale_ffmeta(chap_file, os.path.join(work, 'chapters_conformed.ffmeta'), speed_factor)

    # 5. Final mux with clean naming & metadata
    groups = []
    for t in aud_tracks:
        lname = LANG.get(t['lang'], t['lang'])
        short = ' '.join(describe(t['info']).split(' ')[:2])
        if groups and groups[-1][0] == lname:
            groups[-1][1].append(short)
        else:
            groups.append((lname, [short]))
    aud_label = ' + '.join(f'{n} ' + ' + '.join(s) for n, s in groups)
    out_folder = args.out or os.path.dirname(v['path'])
    if out_folder.lower().endswith('.mkv'):
        out_mkv = os.path.abspath(out_folder)
        os.makedirs(os.path.dirname(out_mkv), exist_ok=True)
    else:
        os.makedirs(out_folder, exist_ok=True)
        fname = naming.final_name(title, year, res, tag, aud_label, extra='x265 10bit', esub=bool(srt_file)) + '.mkv'
        out_mkv = os.path.join(out_folder, fname)

    name = f'{title} ({year})' if year else title
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-i', vid_joined]
    for t in aud_tracks:
        cmd += ['-i', t['file']]
    n_in = len(aud_tracks)
    srt_idx = None
    if srt_file:
        n_in += 1; srt_idx = n_in; cmd += ['-sub_charenc', 'UTF-8', '-i', srt_file]
    chap_idx = -1
    if chap_file:
        n_in += 1; chap_idx = n_in; cmd += ['-i', chap_file]
    cmd += ['-map', '0:v:0'] + sum((['-map', f'{i + 1}:a:0'] for i in range(len(aud_tracks))), [])
    if srt_idx is not None:
        cmd += ['-map', f'{srt_idx}:0']
    cov = args.cover if (args.cover and os.path.exists(args.cover)) else None
    cmd += naming.attach_args(cov, first_index=0)
    dflt_lang = (args.default_lang or aud_tracks[0]['lang'] or 'und').lower()
    dflt_idx = next((i for i, t in enumerate(aud_tracks) if t['lang'] == dflt_lang), 0)
    cmd += ['-c', 'copy', '-max_interleave_delta', '0', '-map_chapters', str(chap_idx), '-map_metadata', '-1',
            '-fflags', '+bitexact', '-metadata', f'title={name}',
            '-metadata:s:v:0', f'title={res} x265 10bit', '-metadata:s:v:0', f'language={dflt_lang}']
    for i, t in enumerate(aud_tracks):
        lname = LANG.get(t['lang'], t['lang'])
        cmd += [f'-metadata:s:a:{i}', f'title={lname} {describe(t["info"])} [synced]'.strip(),
                f'-metadata:s:a:{i}', f'language={t["lang"]}',
                f'-disposition:a:{i}', 'default' if i == dflt_idx else '0']
    if srt_idx is not None:
        cmd += ['-c:s', 'srt', '-metadata:s:s:0', 'language=eng', '-metadata:s:s:0', 'title=English', '-disposition:s:0', 'default']
    log(f'final mux -> {out_mkv}')
    _run(cmd + [out_mkv])

    # 6. End-to-end multi-track Audio QA gate
    track_specs = [(i, t['seams']) for i, t in enumerate(aud_tracks)]
    ok, qa_lines = audioqa.gate(out_mkv, work, reports, track_specs=track_specs)
    log('\n'.join('  ' + l for l in qa_lines))
    rep_lines = [
        f'- source: `{v["path"]}` ({v["w"]}x{v["h"]} @ {float(fps_in):.3f} fps, {n_tot} frames)',
        f'- output: `{out_mkv}` ({W}x{H} active {res} @ {float(fps_out):.3f} fps, x265 10-bit CRF {args.crf} {args.preset})',
        f'- cadence repair: phase {phase} mod {cycle}, {tot_repaired} missing frames interpolated, {tot_cuts} cuts skipped ({n_tot - tot_repaired}/{n_tot} untouched)',
        f'- audio tracks: {aud_label} ({", ".join(t["file"] for t in aud_tracks)})',
        f'- subtitles: `{srt_file or "none"}`',
        f'- chapters: `{chap_file or "none"}`',
        f'- cover: `{cov or "none"}`',
        f'- audio QA: {"PASS" if ok else "DO NOT DELIVER"}',
        f'- elapsed: {(time.time() - t_start) / 60:.1f} min',
    ]
    write_report(os.path.join(reports, 'cadence_repair.md'), 'Cadence repair', rep_lines)
    if not ok:
        raise SystemExit('AUDIO QA FAILED: DO NOT DELIVER (see reports/audio_qa.md)')
    print(f'ALL DONE. Final file: {out_mkv}')
    print(f'before delivering (also after any rename or re-mux): python -m hybridsync deliver-check --file "{out_mkv}"')
    return out_mkv
