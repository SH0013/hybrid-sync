"""Re-add scenes the video source lacks (e.g. songs cut from a dub) WITHOUT re-encoding the rest of the film.

For every insert (a stretch of the audio source's picture that belongs between two frames of the video source):
  * the video source stays a stream copy, except from its previous keyframe to its next keyframe around the join
  * that window = video-source frames up to the join + the inserted scene + video-source frames after the join,
    encoded as ONE closed-GOP x264 stream with the video source's profile/level/size/frame rate/bitrate
  * the inserted scene is conformed (25 -> 24 fps, one frame = one frame), scaled to the video source's frame and
    colour-matched to it: per-channel curves fitted by histogram matching on frames of the same film content on both
    sides of the insert (where both releases show the same picture)
  * copy pieces and encoded windows are joined with the concat demuxer; every keyframe carries its SPS/PPS in-band
    (dump_extra) so players switch cleanly between the original and the encoded parameter sets.
work/video_spliced.mkv (video only)
"""
import json, os, subprocess
import numpy as np
from .util import log, run as sh

FPS = 24


def keyframes(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    ks = [round(float(l.split(',')[0]) * FPS) for l in r.stdout.split() if ',K' in l]
    return sorted(set(ks))                                              # frame indices of the video source's keyframes


def _grab(path, t, crop, w=480, h=204):
    cw, ch, cx, cy = crop
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{t:.3f}', '-i', path, '-frames:v', '1',
                        '-vf', f'crop={cw}:{ch}:{cx}:{cy},scale={w}:{h}:flags=area', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], capture_output=True)
    x = np.frombuffer(r.stdout, np.uint8)
    return x.reshape(h, w, 3) if x.size == w * h * 3 else None


def colour_curves(V, A, r, plateaus, t_lo, t_hi, n=36):
    """Per-channel curves (A -> V) from histogram matching of frames showing the same moments in both releases.
    plateaus = [(v0, v1, shift)] stretches (video-source time) where the offset is known and constant."""
    vc = [int(x) for x in V['crop'].split(':')]; ac = [int(x) for x in A['crop'].split(':')]
    # use the central 70 % of the active picture on both sides (borders, logos, bars differ)
    def inner(c): return (int(c[0] * 0.7), int(c[1] * 0.7), c[2] + int(c[0] * 0.15), c[3] + int(c[1] * 0.15))
    vc, ac = inner(vc), inner(ac)
    ts = []
    for v0, v1, s in plateaus:
        lo, hi = max(v0 + 10, t_lo), min(v1 - 10, t_hi)
        if hi > lo: ts += [(float(t), s) for t in np.linspace(lo, hi, max(2, int(n * (hi - lo) / max(1.0, t_hi - t_lo))))]
    pv, pa = [[], [], []], [[], [], []]
    for t, s in ts:
        fv, fa = _grab(V['path'], t, vc), _grab(A['path'], max(0.0, r * (t + s)), ac)
        if fv is None or fa is None or fv.std() < 8: continue
        for c in range(3): pv[c].append(fv[..., c].ravel()); pa[c].append(fa[..., c].ravel())
    if not pv[0]: return None
    pts = np.linspace(0, 255, 33)
    curves = []
    for c in range(3):
        a = np.sort(np.concatenate(pa[c])); v = np.sort(np.concatenate(pv[c]))
        # CDF matching: for each input level x of A find the V level with the same cumulative fraction
        cdf_a = np.searchsorted(a, pts, side='right') / len(a)
        y = np.quantile(v, np.clip(cdf_a, 0, 1))
        y = np.maximum.accumulate(y); y[0] = min(y[0], pts[0] + 12); y[-1] = max(y[-1], pts[-1] - 12)
        curves.append((pts / 255.0, np.clip(y, 0, 255) / 255.0))
    names = ('r', 'g', 'b')
    return ':'.join(f"{names[c]}='" + ' '.join(f'{x:.4f}/{y:.4f}' for x, y in zip(*curves[c])) + "'" for c in range(3))


def _enc_args(V, crf=16):
    return ['-c:v', 'libx264', '-preset', 'slow', '-profile:v', 'high', '-level:v', '4.0', '-pix_fmt', 'yuv420p', '-crf', str(crf),
            '-maxrate', '14M', '-bufsize', '20M', '-g', '48', '-keyint_min', '48', '-sc_threshold', '0', '-bf', '3', '-refs', '4',
            '-x264-params', 'open-gop=0:scenecut=0', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
            '-color_range', 'tv', '-an', '-sn', '-f', 'mpegts']


def encode_window(V, A, r, ins, k1, k2, curves, out, W, H):
    """One closed-GOP stream: video frames [k1, J) + inserted scene + [J, k2) (frame indices of the video source)."""
    J = ins['jf']; n_ins = ins['n']
    ta0 = ins['a0']
    fc = (f"[0:v]trim=end_frame={J - k1},setpts=PTS-STARTPTS,setsar=1,format=yuv420p[a];"
          f"[1:v]trim=end_frame={n_ins},setpts=PTS-STARTPTS,scale={W}:{H}:flags=lanczos,format=gbrp" + (f',curves={curves}' if curves else '') +
          f",setsar=1,format=yuv420p,fps=25,setpts=N/({FPS}*TB)[b];[2:v]trim=end_frame={k2 - J},setpts=PTS-STARTPTS,setsar=1,format=yuv420p[c];[a][b][c]concat=n=3:v=1:a=0,setsar=1[v]")
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin',
           '-ss', f'{k1 / FPS:.6f}', '-i', V['path'], '-ss', f'{ta0:.6f}', '-i', A['path'], '-ss', f'{J / FPS:.6f}', '-i', V['path'],
           '-filter_complex', fc, '-map', '[v]', '-r', str(FPS), *_enc_args(V), out]
    sh(cmd)


def copy_piece(V, f0, f1, out):
    """Stream copy of frames [f0, f1) (f0 must be an IDR keyframe; f1 an IDR keyframe or None = to the end), as Annex-B in
    MPEG-TS (timestamps kept, SPS/PPS in front of every keyframe). Cut by packet count: exact for closed GOPs."""
    # ss = keyframe + 0.5 s: ffmpeg lands one GOP early when ss is within ~0.25 s of the keyframe (GOPs are 2 s)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-ss', f'{f0 / FPS + 0.5:.6f}', '-i', V['path'], '-map', '0:v:0', '-c', 'copy',
           '-bsf:v', 'h264_mp4toannexb'] + (['-frames:v', str(f1 - f0)] if f1 else []) + ['-an', '-sn', '-f', 'mpegts', out]
    sh(cmd)


def splice(prj, V, A, r, inserts, plateaus, only=None):
    """inserts = [{'orig': V time of the join, 'a0': A start time, 'a1': A end time, 'len': seconds}] -> work/video_spliced.mkv"""
    wd = prj.w('splice'); os.makedirs(wd, exist_ok=True)
    kf = keyframes(V['path']); total_frames = round(float(V['duration']) * FPS)
    W, H = V['width'], V['height']
    pieces = []; prev = 0
    sel = [i for i in range(len(inserts)) if only is None or i in only]
    for i in sel:
        ins = dict(inserts[i]); J = round(ins['orig'] * FPS)
        ins['jf'] = J; ins['n'] = round((ins['a1'] - ins['a0']) * 25.0)
        k1 = max(k for k in kf if k <= J); k2 = min((k for k in kf if k > J), default=total_frames)
        log(f'insert {i + 1}: join at V frame {J}, {ins["n"]} frames from the audio source, re-encoding frames {k1}..{k2}')
        curves = colour_curves(V, A, r, plateaus, ins['orig'] - 400, ins['orig'] + 400)
        if curves is None: log('  no frames to match colours on; leaving the insert ungraded')
        if k1 > prev:
            f = os.path.join(wd, f'copy_{len(pieces):02d}.ts'); copy_piece(V, prev, k1, f); pieces.append(f)
        f = os.path.join(wd, f'enc_{i:02d}.ts'); encode_window(V, A, r, ins, k1, k2, curves, f, W, H); pieces.append(f); prev = k2
    if prev < total_frames:
        f = os.path.join(wd, f'copy_{len(pieces):02d}.ts'); copy_piece(V, prev, None, f); pieces.append(f)
    lst = os.path.join(wd, 'list.txt')
    with open(lst, 'w', encoding='utf-8') as fh:
        for p in pieces: fh.write("file '" + p.replace('\\', '/').replace("'", "'\\''") + "'\n")
    out = prj.w('video_spliced.mkv')
    sh(['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out])
    for p in pieces: os.remove(p)
    return out
