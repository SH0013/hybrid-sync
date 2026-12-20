"""Stage 1: probe both sources -> work/probe.json + reports/probe.md"""
import json, os, re, subprocess
from collections import Counter
from fractions import Fraction
from .util import ffprobe, frac, log, write_report, FILM


def _idet(path, ss, extra=''):
    vf = (extra + ',' if extra else '') + 'idet'
    r = subprocess.run(['ffmpeg', '-hide_banner', '-ss', str(ss), '-i', path, '-t', '30', '-map', '0:v:0',
                        '-vf', vf, '-an', '-f', 'null', '-'], capture_output=True, text=True, errors='replace')
    m = re.findall(r'Multi frame detection: TFF:\s*(\d+) BFF:\s*(\d+) Progressive:\s*(\d+)', r.stderr)
    if not m:
        return (0, 0, 0)
    t, b, p = map(int, m[-1])
    return t, b, p


def _crop(path, ss):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-ss', str(ss), '-i', path, '-t', '20', '-map', '0:v:0',
                        '-vf', 'cropdetect=24:2:0', '-an', '-f', 'null', '-'], capture_output=True, text=True, errors='replace')
    c = re.findall(r'crop=(\d+:\d+:\d+:\d+)', r.stderr)
    return c[-1] if c else None


def dup_cadence(path, positions, secs=20, cycle=5):
    """Fraction of `cycle`-frame cycles that contain exactly one near-duplicate frame: 3:2 pulldown that
    survived into a progressive 29.97 file (cycle 5), or a 24 fps film padded to 25 fps by repeating one
    frame a second (cycle 25, YouTube-style uploads). ~1.0 for such files, ~0 for real video or film."""
    import numpy as np
    hits = tot = 0
    for ss in positions:
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(ss), '-i', path, '-t', str(secs), '-map', '0:v:0',
                            '-vf', 'scale=96:54:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True)
        a = np.frombuffer(r.stdout, np.uint8)
        a = a[:len(a) // 5184 * 5184].reshape(-1, 5184).astype(np.float32)
        if len(a) < 60: continue
        d = np.abs(np.diff(a, axis=0)).mean(1)
        if cycle == 5:
            low = d < 0.2 * np.median(d[d > 0.3] if (d > 0.3).any() else d)
        else:                       # one repeat in 25: only exact repeats count (still shots are near-duplicates too)
            low = d < 0.05
        idx = np.where(low)[0]
        if len(idx) < 10: continue
        steps = np.diff(idx)
        hits += int((steps == cycle).sum() if cycle == 5 else (steps % cycle == 0).sum()); tot += len(steps)
    return hits / tot if tot else 0.0


def drop_dup_ratio(path, positions, secs=12, cycle=25):
    """Distinguish a true 24->25 repeat (prev step ~1x, dup ~0x, next ~1x) from a broken drop+duplicate
    (prev step ~1.7-2x, dup ~0x, next ~1x -> missing frame right before the duplicate). Returns median prev/next jump ratio."""
    import numpy as np
    ratios = []
    for ss in positions:
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(ss), '-i', path, '-t', str(secs), '-map', '0:v:0',
                            '-vf', 'scale=96:54:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True)
        a = np.frombuffer(r.stdout, np.uint8)
        a = a[:len(a) // 5184 * 5184].reshape(-1, 5184).astype(np.float32)
        if len(a) < cycle * 3: continue
        d = np.abs(np.diff(a, axis=0)).mean(1)
        n = len(d) // cycle * cycle
        ph = np.median(d[:n].reshape(-1, cycle), axis=0)
        if np.median(ph) < 0.4: continue
        mn = int(np.argmin(ph))
        ref = 0.5 * (float(ph[(mn - 2) % cycle]) + float(ph[(mn + 1) % cycle]))
        if ref > 0.4:
            ratios.append(float(ph[(mn - 1) % cycle]) / ref)
    return float(np.median(ratios)) if ratios else 1.0


def coded_rate(path, positions, secs=20):
    """Coded frames per second. A 29.97 fps DVD whose MPEG-2 frames carry soft pulldown (repeat-field
    flags) codes only ~23.976 frames/s; decoded raw at 29.97 it shows the same 3:2 duplicate cadence
    as a hard-telecined file, but decimating it would throw away real film frames."""
    n = t = 0
    for ss in positions:
        r = subprocess.run(['ffprobe', '-v', 'error', '-read_intervals', f'{ss}%+{secs}', '-select_streams', 'v:0',
                            '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', path], capture_output=True, text=True)
        ts = sorted(float(x) for x in r.stdout.split() if x.replace('.', '', 1).isdigit())
        if len(ts) > 48:
            n += len(ts) - 1; t += ts[-1] - ts[0]
    return n / t if t else 0.0


def comb_scan(path, crop, dur, n_samples=12, secs=15):
    """Detect interlace combing baked into a progressive file, including SD interlaced video that was
    upscaled WITHOUT deinterlacing (comb lines then repeat every 2*H/native pixels, e.g. 3.75 px for
    576i shown at 1080). Returns the native line count to deinterlace at, or None."""
    import numpy as np
    cw, ch, cx, cy = map(int, crop.split(':'))
    w, h = min(1400, cw), min(700, ch)
    x, y = cx + (cw - w) // 2, cy + (ch - h) // 2
    counts = Counter()
    for k in range(n_samples):
        ss = max(30, dur * (k + 0.5) / n_samples)
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(ss), '-i', path, '-t', str(secs), '-map', '0:v:0',
                            '-vf', f'crop={w}:{h}:{x}:{y},format=gray', '-f', 'rawvideo', '-'], capture_output=True)
        a = np.frombuffer(r.stdout, np.uint8); F = w * h
        fr = np.fft.rfftfreq(h); per = 1 / np.maximum(fr[1:], 1e-9)
        for i in range(len(a) // F):
            img = a[i * F:(i + 1) * F].reshape(h, w).astype(np.float32)
            spec = np.abs(np.fft.rfft(img - img.mean(0), axis=0)).mean(1)[1:]
            base = np.median(spec[50:]) + 1e-6
            for native in (480, 576, 720, 1080):
                p = 2 * FULLH[0] / native
                if p < 1.99: continue
                band = (per > p * 0.94) & (per < p * 1.06)
                if band.any() and spec[band].max() / base > 8:
                    counts[native] += 1
    return counts


FULLH = [1080]


def measured_bitrate(path, ai, start=120, secs=60):
    """Audio bitrate from the packets themselves when the container carries none (a DVD remux's DTS: 754.5 kbps, not
    the 1509 guessed before)."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', f'a:{ai}', '-read_intervals', f'{start}%+{secs}',
                        '-show_entries', 'packet=pts_time,size', '-of', 'csv=p=0', path], capture_output=True, text=True)
    p = [l.split(',') for l in r.stdout.split() if l.count(',') >= 1]
    if len(p) < 50: return 0
    span = float(p[-1][0]) - float(p[0][0])
    return int(sum(int(x[1]) for x in p[:-1]) * 8 / span) if span > 0 else 0


def _audio_only_source(path, dur, info):
    """An audio-only file (.mka/.ac3/...) as an audio source: sound alignment only, no picture."""
    auds = []
    for ai, s in enumerate(x for x in info['streams'] if x['codec_type'] == 'audio'):
        auds.append({'aindex': ai, 'codec': s.get('codec_name'), 'channels': int(s.get('channels', 2)),
                     'layout': s.get('channel_layout', ''), 'rate': int(s.get('sample_rate', 48000)),
                     'bitrate': int(s.get('bit_rate', 0) or 0) or measured_bitrate(path, ai),
                     'language': s.get('tags', {}).get('language', ''), 'title': s.get('tags', {}).get('title', '')})
    return {'path': path, 'duration': dur, 'width': 0, 'height': 0, 'sar': '1', 'fps': '24', 'kind': 'audio_only',
            'film_fps': '24', 'crop': '0:0:0:0', 'vindex': None, 'interlaced_lines': None, 'native_fps': None,
            'color': {}, 'audio': auds, 'subs': [], 'notes': ['audio-only file: no picture, sound alignment only']}


def probe_source(path):
    info = ffprobe(path, '-show_streams', '-show_format')
    dur = float(info['format'].get('duration', 0) or 0)
    vs = [s for s in info['streams'] if s['codec_type'] == 'video' and s.get('disposition', {}).get('attached_pic', 0) == 0]
    if not vs:
        if not any(s['codec_type'] == 'audio' for s in info['streams']):
            raise SystemExit(f'No video or audio stream in {path}')
        return _audio_only_source(path, dur, info)
    v = vs[0]
    fps = frac(v.get('r_frame_rate', '0/1'))
    w, h = int(v['width']), int(v['height'])
    sar = frac(v.get('sample_aspect_ratio', '1:1').replace(':', '/')) if v.get('sample_aspect_ratio', '0:1') not in ('0:1', 'N/A') else Fraction(1)
    pos = [max(60, dur * x) for x in (0.2, 0.5, 0.8)]
    kind, film_fps, notes = 'progressive', fps, []
    native_fps = None
    cr = coded_rate(path, pos) if abs(float(fps) - 29.97) < 0.05 else 0.0
    if abs(float(fps) - 29.97) < 0.05 and abs(cr - float(FILM)) < 0.5:
        kind, film_fps = 'progressive', FILM
        native_fps = '24' if abs(cr - 24) < 0.02 else '24000/1001'
        notes.append('29.97 fps flag but ~23.976 coded frames/s (soft pulldown) -> decoded as 23.976 progressive, no decimation')
    elif abs(float(fps) - 29.97) < 0.05 and dup_cadence(path, pos) >= 0.7:
        kind, film_fps = 'telecine_dup', FILM
        notes.append('29.97 fps file whose frames repeat in a 3:2 pattern (telecine kept through an upscale/re-encode) '
                     '-> decimate to 23.976')
    elif abs(float(fps) - 29.97) < 0.05:
        t = b = p = 0
        for ss in pos:
            a = _idet(path, ss)
            t += a[0]; b += a[1]; p += a[2]
        if t + b > p:   # interlaced-looking: is it 3:2 pulldown (film) or true video?
            fm = [_idet(path, ss, 'fieldmatch') for ss in pos]
            prog = sum(x[2] for x in fm); inter = sum(x[0] + x[1] for x in fm)
            if prog > 3 * inter:
                kind, film_fps = 'telecine', FILM
                notes.append('3:2 pulldown detected -> inverse telecine to 23.976')
            else:
                kind = 'interlaced'
                notes.append('true interlaced video (not film); not supported in v1')
        else:
            notes.append('29.97 progressive (unusual for film)')
    elif abs(float(fps) - 25) < 0.01:
        if float(FILM) == 25:
            kind, film_fps = 'progressive', FILM
            notes.append('25 fps progressive')
        elif dup_cadence(path, pos, cycle=25) >= 0.6:
            jr = drop_dup_ratio(path, pos, cycle=25)
            if jr >= 1.35:
                kind, film_fps = 'pal', FILM
                notes.append(f'WARNING: 25 fps file has a baked-in drop+duplicate stutter (prev jump {jr:.2f}x before duplicate every 25 frames): '
                             '1 real frame/s is missing; decimation would worsen stutter (use cadence-repair to interpolate the missing frame)')
            else:
                kind, film_fps = 'pal_dup', FILM
                notes.append('25 fps file that repeats one frame a second (24 fps film at real speed, padded to 25) '
                             '-> decimate to 24')
        else:
            kind, film_fps = 'pal', FILM
            notes.append(f'25 fps PAL: film sped up {(25 / float(FILM) - 1) * 100:.2f}%, will be conformed to {float(FILM):.3f} fps (1 frame = 1 frame)')
    elif abs(float(fps) - float(FILM)) < 0.01 or abs(float(fps) - 24) < 0.01:
        kind, film_fps = 'progressive', FILM
        notes.append('film-rate progressive')
    elif 23.5 < float(fps) < 24.1:
        # ms-timebase MKV: r_frame_rate rounds to e.g. 500/21 (41/42 ms frames); the real rate is frames / duration
        nf = int((v.get('tags') or {}).get('NUMBER_OF_FRAMES', 0) or 0)
        real = nf / dur if nf and dur else float(fps)
        film_fps = Fraction(24000, 1001) if abs(real - 23.976) < 0.02 else Fraction(24, 1) if abs(real - 24) < 0.02 else fps
        kind = 'progressive'
        notes.append(f'r_frame_rate {float(fps):.4f} is a timebase rounding; {nf} frames / {dur:.1f} s = {real:.4f} fps -> film rate {float(film_fps):.4f}')
    elif float(fps) > 50:
        kind, film_fps = 'hfr', FILM            # 50/60 fps (bob-deinterlaced) rip: fine as a time reference, not for frame-exact modes
        notes.append(f'{float(fps):.2f} fps (field-rate) file; usable only by audio-only mode (time-based picture matching)')
    crops = Counter(c for c in (_crop(path, ss) for ss in pos) if c)
    crop = crops.most_common(1)[0][0] if crops else f'{w}:{h}:0:0'
    cw, ch, cx, cy = map(int, crop.split(':'))
    cw -= cw % 2; ch -= ch % 2
    interlaced_lines = None
    if kind in ('progressive', 'pal', 'pal_dup'):
        FULLH[0] = h
        cnt = comb_scan(path, f'{cw}:{ch}:{cx}:{cy}', dur)
        if cnt:
            native, n = cnt.most_common(1)[0]
            if n >= 6:
                interlaced_lines = native
                notes.append(f'interlace combing found in {n} sampled frames, field lines every {2 * h / native:.2f} px: '
                             + (f'{native}i video upscaled to {h} without deinterlacing -> will deinterlace at {native} lines'
                                if native < h else 'interlaced -> will deinterlace'))
    auds = []
    ai = 0
    for s in info['streams']:
        if s['codec_type'] != 'audio':
            continue
        auds.append({'aindex': ai, 'codec': s.get('codec_name'), 'channels': int(s.get('channels', 2)),
                     'layout': s.get('channel_layout', ''), 'rate': int(s.get('sample_rate', 48000)),
                     'bitrate': int(s.get('bit_rate', 0) or 0) or measured_bitrate(path, ai)
                                or {'dts': 1509000, 'truehd': 4000000}.get(s.get('codec_name'), 0),
                     'language': s.get('tags', {}).get('language', ''), 'title': s.get('tags', {}).get('title', '')})
        ai += 1
    subs = []
    si = 0
    for s in info['streams']:
        if s['codec_type'] != 'subtitle':
            continue
        subs.append({'sindex': si, 'codec': s.get('codec_name'), 'language': s.get('tags', {}).get('language', ''),
                     'title': s.get('tags', {}).get('title', '')})
        si += 1
    return {'path': path, 'duration': dur, 'width': w, 'height': h, 'sar': str(sar), 'fps': str(fps),
            'kind': kind, 'film_fps': str(film_fps), 'crop': f'{cw}:{ch}:{cx}:{cy}', 'vindex': 0,
            'interlaced_lines': interlaced_lines, 'native_fps': native_fps,
            'color': {k: v.get(k) for k in ('color_space', 'color_transfer', 'color_primaries', 'color_range', 'pix_fmt')},
            'audio': auds, 'subs': subs, 'notes': notes}


def speed_vote(ve, de, er=100, ratios=None, win=60.0, n=7, minstd=0.05):
    """Which playback speed links two releases' soundtracks. ve/de: loudness envelopes (er per second) of the 25 fps
    release and of the film-rate one. For every ratio (seconds of the film-rate release per second of the 25 fps one:
    1.0 = real time, 25/FILM = PAL speed-up) n windows of ve are stretched onto de's clock and searched over all of de.
    Returns {ratio: median peak correlation}."""
    import numpy as np
    from .retime import _xcorr
    ratios = ratios or (1.0, 25 / float(FILM))
    L = int(win * er); starts = np.linspace(0.1, 0.85, n) * (len(ve) - L)
    out = {}
    for r in ratios:
        peaks = []
        for s0 in starts.astype(int):
            u = np.arange(int(win * r * er))                                   # samples on the film-rate clock
            a = np.interp(s0 + u / r, np.arange(len(ve)), ve)
            if a.std() < minstd or len(a) >= len(de): continue
            peaks.append(float(_xcorr((a - a.mean()) / a.std(), de, len(a)).max()))
        out[r] = float(np.median(peaks)) if peaks else 0.0
    return out


def check_pal_speed(prj, out, vote=None):
    """A 25 fps file with no repeated frame is not always a PAL speed-up: a frame-rate CONVERSION (interpolated or
    blended frames, a streaming WEB-DL) plays the film at real speed. Treated as a speed-up, its picture drifts
    1 frame a second against the other release (timeline refused: 72 % of the picture fell back, 204 lip-sync failures).
    The soundtracks settle it: real-speed -> kind 'progressive' (resampled to the film rate by time, never conformed).
    [sources] pal_speed = "auto" (default) / "speedup" / "realtime" overrides."""
    force = str(prj.cfg.get('sources', {}).get('pal_speed', 'auto'))
    for role, other in (('video', 'audio'), ('audio', 'video')):
        s, o = out[role], out[other]
        if s['kind'] != 'pal' or o['kind'] == 'pal' or not s['audio'] or not o['audio']:
            continue
        if force == 'speedup':
            continue
        if force == 'realtime':
            verdict, txt = 'realtime', 'forced by [sources] pal_speed = "realtime"'
        else:
            from .retime import _env
            log(f'checking whether the 25 fps {role} source is a speed-up or real time (soundtracks)...')
            sc = (vote or speed_vote)(_env(s['path'], 0, 'v')[0], _env(o['path'], 0, 'a')[0])
            rt, su = sc.get(1.0, 0.0), max(v for k, v in sc.items() if k != 1.0)
            txt = f'sound match at real speed {rt:.2f}, at the 25/{float(FILM):.3f} speed-up {su:.2f}'
            verdict = 'realtime' if rt >= 0.45 and rt >= su + 0.15 else 'speedup' if su >= 0.45 and su >= rt + 0.15 else None
            if verdict is None:
                s['notes'].append(f'WARNING: could not tell speed-up from real time ({txt}); treated as a speed-up. '
                                  'Check by ear/picture and set [sources] pal_speed')
                continue
        if verdict == 'realtime':
            s['kind'], s['film_fps'] = 'progressive', str(FILM)
            s['notes'] = [n for n in s['notes'] if not n.startswith('25 fps PAL')]
            s['notes'].append(f'25 fps at REAL speed (frame-rate conversion, not a speed-up: {txt}) -> resampled to '
                              f'{float(FILM):.3f} fps by time (about 1 frame in 25 left out), audio not slowed')
        else:
            s['notes'].append(f'speed-up confirmed by sound ({txt})')


def run(prj):
    out = {}
    for role in ('video', 'audio'):
        path = prj.cfg['sources'][role]
        if not os.path.isabs(path):
            path = os.path.join(prj.root, path)
        if not os.path.exists(path):
            raise SystemExit(f'{role} source not found: {path}')
        log(f'probing {role} source: {path}')
        out[role] = probe_source(path)
    for role, s in out.items():
        if s['kind'] == 'interlaced':
            if role == 'audio' and prj.cfg['video'].get('transfer'):
                # only its colours are used (never its pixels): each frame deinterlaced and sampled at the film rate is enough
                s['film_fps'] = str(FILM)
                s['notes'].append('true interlaced video used as a colour reference only: deinterlaced (bwdif) and sampled at the film rate')
                continue
            if role == 'audio' and prj.cfg['output'].get('mode') == 'audio-only':
                # audio-only mode uses its picture as a time reference only (thumbnails sampled by time, never its pixels):
                # deinterlaced (yadif, as for telecine) is enough; hard-telecined DVDs with video-like stretches land here
                s['kind'], s['film_fps'] = 'telecine', str(FILM)
                s['notes'].append('interlaced-looking 29.97 fps picture used as a time reference only (audio-only): deinterlaced, sampled by time')
                continue
            raise SystemExit(f'{role} source is true interlaced video; v1 supports film sources only.')
        if prj.cfg['output'].get('mode') == 'audio-only' and s['kind'] == 'progressive' \
                and abs(float(frac(s['fps'])) - 29.97) < 0.05:
            # 29.97 progressive whose repeats are too irregular for telecine_dup (PAL-to-NTSC DVDs, AI-upscaled DVDs):
            # audio-only samples thumbnails by time and stream-copies the picture untouched, so film_fps is only a label here
            s['film_fps'] = str(FILM)
            s['notes'].append('29.97 progressive (irregular repeats) used as a time reference only (audio-only): sampled by time')
            continue
        if not any(abs(float(frac(s['film_fps'])) - x) < 0.01 for x in (float(FILM), 24.0, 25.0)):
            raise SystemExit(f'{role} source film rate {s["film_fps"]} not supported (need 23.976/24/25 or telecined 29.97).')
    if not out['audio']['audio']:
        raise SystemExit('audio source has no audio tracks')
    check_pal_speed(prj, out)
    json.dump(out, open(prj.w('probe.json'), 'w'), indent=1)
    lines = []
    for role, s in out.items():
        lines += [f'## {role} source', f'- file: `{s["path"]}`', f'- {s["width"]}x{s["height"]} SAR {s["sar"]}, {s["fps"]} fps -> kind **{s["kind"]}**, film rate {s["film_fps"]}',
                  f'- active picture (crop): {s["crop"]}', f'- duration {s["duration"]:.0f} s']
        lines += [f'- note: {n}' for n in s['notes']]
        for a in s['audio']:
            lines.append(f'- audio {a["aindex"]}: {a["codec"]} {a["channels"]}ch {a["bitrate"] // 1000} kbps lang={a["language"]} "{a["title"]}"')
        for t in s['subs']:
            lines.append(f'- subtitle {t["sindex"]}: {t["codec"]} lang={t["language"]} "{t["title"]}"')
        lines.append('')
    write_report(prj.r('probe.md'), 'Probe', lines)
    prj.mark('probe')
    log('\n'.join(lines))
