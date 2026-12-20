"""Shared helpers: ffmpeg/ffprobe wrappers, source decode chains, frame readers, envelopes.

Rule that matters most: every place that needs "frame k" of a source must decode it with the
SAME chain (decode_args). Analysis and rendering then agree frame-for-frame.
"""
import json, subprocess, sys, os, time
from fractions import Fraction
import numpy as np

FILM = Fraction(24, 1)   # output frame rate; set per project by set_output_rate() before the stages import it


def set_output_rate(prj):
    """Pick the output frame rate so the audio source plays at its own speed (its tracks stay a bit-exact copy):
    23.976 / 29.97 NTSC audio source -> 23.976, 24 or 25 (PAL film) -> 24. `[video] fps` overrides ("auto" = this rule).
    Must run before the stage modules are imported: they bind FILM with `from .util import FILM`."""
    global FILM
    want = str(prj.cfg['video'].get('fps', 'auto'))
    if want != 'auto':
        FILM = frac(want)
        return FILM
    fps = None
    for role in ('audio', 'video'):          # a picture-less audio source (.mka/.dts) plays on the video source's clock
        path = prj.cfg['sources'].get(role) or ''
        if path and not os.path.isabs(path):
            path = os.path.join(prj.root, path)
        try:
            vs = [s for s in ffprobe(path, '-show_streams', '-select_streams', 'v')['streams']
                  if s.get('disposition', {}).get('attached_pic', 0) == 0]
            fps = float(frac(vs[0].get('r_frame_rate', '24/1')))
            break
        except (SystemExit, IndexError, ValueError, ZeroDivisionError):
            continue
    fps = 24.0 if fps is None else fps
    FILM = Fraction(24000, 1001) if abs(fps - 23.976) < 0.01 or abs(fps - 29.97) < 0.05 else Fraction(24, 1)
    return FILM


def log(*a):
    print(*a, flush=True)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode != 0:
        err = r.stderr.decode('utf-8', 'replace')[-2000:] if isinstance(r.stderr, bytes) else r.stderr
        raise SystemExit(f'Command failed ({r.returncode}): {" ".join(map(str, cmd))[:300]}\n{err}')
    return r


def ffprobe(path, *args):
    r = run(['ffprobe', '-v', 'error', '-of', 'json', *args, path])
    return json.loads(r.stdout)


def frac(s):
    if isinstance(s, Fraction):
        return s
    if '/' in str(s):
        a, b = str(s).split('/')
        return Fraction(int(a), int(b)) if int(b) else Fraction(0)
    return Fraction(str(s))


# ---------------------------------------------------------------- decode chains
def decode_args(src, extra_vf=None, start_frame=None, nframes=None, margin=30):
    """ffmpeg args that decode `src` (a probe dict for one source) into film frames.

    src['kind']: 'progressive' -> constant frame rate at src['fps'] (cfr dup/drop like ffmpeg rawvideo)
                 'telecine'    -> 3:2 pulldown removed: fieldmatch + yadif(on combed only) + fps 23.976
                 'pal'         -> 1 PAL frame = 1 film frame (no drop, no dup) conformed to the output rate (FILM)
                 'pal_dup'     -> 25 fps at real speed, one repeated frame a second: decimated to 24
    start_frame/nframes select a frame range (exact, grid stays anchored at t=0 via a pre-roll seek).
    Returns (input_args, vf, output_args).
    """
    fps = frac(src['film_fps'])
    src_fps = frac(src.get('fps', fps))
    pre = []
    native = frac(src['native_fps']) if src.get('native_fps') and src.get('kind') == 'progressive' else None
    j0 = 0
    if src.get('kind') == 'pal':
        pre_f = ''
        vf = []
    elif native:
        # soft-pulldown file: every decoded frame is a distinct film frame, but its timestamps follow the
        # 3:2 field pattern (50/33 ms). Re-timing them evenly first lets the rate conversion drop only the
        # one frame in 1001 it has to, instead of repeating/skipping ~1 frame in 5 (visible judder).
        if start_frame is not None:
            j0 = min(int(round(max(0, start_frame - margin) * native / fps)), len(frame_times(src)) - 1)
        vf = [f'setpts=(N+{j0})/({native.numerator}/{native.denominator})/TB,fps={fps.numerator}/{fps.denominator}']
    else:
        pre_f = {'telecine': 'fieldmatch,yadif=deint=interlaced,', 'telecine_dup': 'decimate=cycle=5,',
                 'pal_dup': 'decimate=cycle=25,',
                 'interlaced': 'bwdif=mode=send_frame:parity=auto:deint=all,'}.get(src['kind'], '')
        vf = [pre_f + f'fps={fps.numerator}/{fps.denominator}']
    if start_frame is not None:
        ss = max(0, start_frame - margin)
        pre_frames = start_frame - ss
        seek_fps = src_fps if src.get('kind') == 'pal' else fps
        if native:
            if j0:   # seek between coded frame j0 and the one before it, by their real timestamps
                t = frame_times(src)
                pre = ['-ss', f'{max(0.0, (t[j0 - 1] + t[j0]) / 2 - _start_time(src)):.6f}']
        elif ss:
            pre = ['-ss', f'{float(Fraction(ss) / seek_fps):.6f}']
        vf.append(f'trim=start_frame={pre_frames}:end_frame={pre_frames + nframes},setpts=PTS-STARTPTS')
    if extra_vf:
        vf.append(extra_vf)
    return pre + ['-i', src['path']], ','.join(vf), []


_TIMES = {}


def frame_times(src):
    """Sorted timestamps (s) of every coded video frame. A soft-pulldown DVD is not evenly spaced in time (video-rate
    stretches mixed in: this one averages 24.03 fps), so seeking by frame number / 23.976 landed up to 20 s late by
    the end of the film. Cached in <video folder>\\hybridsync_work\\_cache."""
    path = src['path']
    if path not in _TIMES:
        import hashlib
        from . import workroot
        st = os.stat(path)
        tag = hashlib.md5(f'{os.path.abspath(path).lower()}|{st.st_size}|{st.st_mtime}'.encode()).hexdigest()[:12]
        cache = os.path.join(workroot.cache_dir(path), f'pts_{tag}.npy')
        if os.path.exists(cache):
            _TIMES[path] = np.load(cache)
        else:
            r = run(['ffprobe', '-v', 'error', '-select_streams', f'v:{src.get("vindex", 0)}', '-show_entries', 'packet=pts_time',
                     '-of', 'csv=p=0', path], text=True)
            t = np.sort(np.array([float(x) for x in r.stdout.split() if x not in ('', 'N/A')]))
            os.makedirs(os.path.dirname(cache), exist_ok=True); np.save(cache, t)
            _TIMES[path] = t
    return _TIMES[path]


def _start_time(src):
    """Container start time: input -ss positions are relative to it."""
    if 'start_time' not in src:
        src['start_time'] = float(ffprobe(src['path'], '-show_entries', 'format=start_time')['format'].get('start_time', 0) or 0)
    return src['start_time']


def frame_pipe(src, extra_vf, w, h, pix='gray', start_frame=None, nframes=None):
    """Popen yielding raw frames of size w*h (gray) or yuv420p."""
    pre, vf, out = decode_args(src, extra_vf, start_frame, nframes)
    cmd = ['ffmpeg', '-v', 'error', *pre, '-map', f'0:v:{src.get("vindex", 0)}', '-an', '-sn']
    if vf:
        cmd += ['-vf', vf]
    cmd += out + ['-f', 'rawvideo', '-pix_fmt', pix, '-']
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 7)


def frame_size(w, h, pix):
    return w * h if pix == 'gray' else (w * h * 3 // 2 if pix == 'yuv420p' else w * h * 3)


def read_exact(stream, n):
    b = stream.read(n)
    return b if b and len(b) == n else None


def first_pts(path, sel):
    """Timestamp of the first packet of stream `sel` (e.g. 'a:0', 'v:0'). Audio tracks often start
    late (a 'delay'); every audio decode must honour this or sync shifts by that amount."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', sel, '-read_intervals', '%+#1',
                        '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', path], capture_output=True, text=True)
    try:
        return float(r.stdout.split()[0])
    except (IndexError, ValueError):
        return 0.0


def av_offset(src, aindex):
    """Seconds by which audio track `aindex` starts after the video's first frame (can be negative)."""
    return first_pts(src['path'], f'a:{aindex}') - first_pts(src['path'], 'v:0')


# ---------------------------------------------------------------- audio envelopes
def speech_envelope(path, aindex, channels, rate=100, conform=None, follow_pts=False):
    """log10 RMS of the dialogue channel (centre for 5.1, else mid) at `rate` Hz, streamed.
    conform: optional (num, den) speed factor applied first (e.g. PAL 25 -> 23.976)."""
    pan = 'pan=mono|c0=FC' if channels >= 6 else 'pan=mono|c0=0.5*c0+0.5*c1' if channels >= 2 else 'anull'
    af = []
    if conform:
        af.append(f'asetrate={conform}')
    if follow_pts:
        af.append('aresample=async=1:min_hard_comp=0.01')
    af += [pan, 'aresample=8000']
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-map', f'0:a:{aindex}', '-vn', '-af', ','.join(af),
           '-f', 'f32le', '-ac', '1', '-ar', '8000', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 7)
    hop = 8000 // rate
    out = []
    rest = np.zeros(0, np.float32)
    while True:
        b = p.stdout.read(8000 * 4 * 60)
        if not b:
            break
        x = np.concatenate([rest, np.frombuffer(b, np.float32)])
        n = len(x) // hop
        blk = x[:n * hop].reshape(n, hop).astype(np.float64)
        out.append(np.sqrt((blk ** 2).mean(1)))
        rest = x[n * hop:]
    p.wait()
    env = np.concatenate(out) if out else np.zeros(0)
    # put the envelope on the file's clock (decoders drop the track's start delay)
    lead = first_pts(path, f'a:{aindex}')
    n = int(round(lead * rate))
    if n > 0:
        env = np.concatenate([np.full(n, 1e-5 if not len(env) else env.min()), env])
    elif n < 0:
        env = env[-n:]
    return np.log10(env + 1e-5).astype(np.float32)


def speech_activity(env10):
    """Boolean speech activity from a 100 Hz envelope, decimated to 10 Hz, background-relative."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    dec = env10[:len(env10) // 10 * 10].reshape(-1, 10).mean(1)
    pad = np.pad(dec, (40, 40), mode='edge')
    bg = np.percentile(swv(pad, 81), 10, axis=1)
    return (dec > bg + 0.45).astype(np.float32)


def window_lag(sub, sp, start, W, maxlag):
    """Best lag (samples) aligning speech `sp` to subtitle-on `sub` over a window. + = speech later."""
    x = sub[start:start + W] - sub[start:start + W].mean()
    if not x.any():
        return None, 0.0
    best = (-2, 0)
    for lag in range(-maxlag, maxlag + 1):
        if start + lag < 0 or start + lag + W > len(sp):
            continue
        y = sp[start + lag:start + lag + W]
        y = y - y.mean()
        c = float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))
        if c > best[0]:
            best = (c, lag)
    return best[1], best[0]


# ---------------------------------------------------------------- misc
def write_report(path, title, lines):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n' + '\n'.join(lines) + '\n')


def hms(t):
    t = max(0, t)
    return f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}'


def native_rate(src):
    """Frames per second of the source file's OWN clock, for turning a film-grid frame number into file time (seeks,
    audio, subtitles). `film_fps` is the rate we OUTPUT at: for a PAL speed-up (25 fps file of 24 fps film) the file
    plays 25/24 faster than that, so the audio must be slowed by 25/24 (pitch restored) and frame f sits at f/25 s."""
    return frac(src['fps']) if src.get('kind') == 'pal' else frac(src['film_fps'])


def contact_sheet(src, frames, out_png, cols=6, width=320, crop=None):
    """Grab the given frame indices (film grid) of a source into one PNG grid."""
    tmp = []
    for i, f in enumerate(frames):
        t = float(f / native_rate(src))
        vf = [f'crop={crop}'] if crop else []
        vf += [f'scale={width}:-2', 'setsar=1']
        p = out_png + f'.{i}.png'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', f'{t:.3f}', '-i', src['path'], '-frames:v', '1',
                        '-vf', ','.join(vf), p], capture_output=True)
        if os.path.exists(p):
            tmp.append(p)
    if not tmp:
        return False
    inputs = []
    for p in tmp:
        inputs += ['-i', p]
    n = len(tmp)
    if n == 1:
        os.replace(tmp[0], out_png)
        return True
    # xstack grid; every tile has the same size (first tile's w0/h0)
    lay = '|'.join(f'{"+".join(["w0"] * (i % cols)) or "0"}_{"+".join(["h0"] * (i // cols)) or "0"}' for i in range(n))
    subprocess.run(['ffmpeg', '-y', '-v', 'error', *inputs, '-filter_complex',
                    f'{"".join(f"[{i}:v]" for i in range(n))}xstack=inputs={n}:layout={lay}:fill=black',
                    '-frames:v', '1', out_png], capture_output=True)
    for p in tmp:
        try:
            os.remove(p)
        except OSError:
            pass
    return os.path.exists(out_png)
