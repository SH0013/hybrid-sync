"""Source scan for the brief: interlacing and frame cadence measured ACROSS the whole film before any processing.

Example: a field-blended DVD (27% of frames still combed after IVTC), an AI-upscaled copy at 29.97 with 3:2 repeats,
and a 4K copy that was clean for most of the film but dropped one frame a second in two long reels (50-75 min and
the climax) were all found hours into processing. Each shows in a few seconds of decoding at the right place, so the
scan reads short windows spread over the whole runtime (every ~2.5 min), in parallel, and reports each stretch.

Per window: idet (interlaced share) on the full picture, and a 96x54 thumbnail stream for the cadence: the median
frame-to-frame change per phase of a 5/24/25-frame cycle shows a regular jump (a frame dropped every cycle) or a
regular repeat (a frame duplicated every cycle).
"""
import re, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

TW, TH = 96, 54
CYCLES = (5, 24, 25)
# each cycle is measured against its own typical step, then the per-phase median: on a 4K master the dropping reels
# show one phase at 1.54-1.81 with the next highest at ~1.07; clean stretches peak at <= 1.17 with no gap
JUMP, JUMP_GAP = 1.35, 0.30                 # a phase this high, and this far above the next highest
REPEAT, REPEAT_GAP = 0.35, 0.40             # a phase this low, and this far below the next lowest
MOTION = 0.4                                # minimum typical step to judge a cycle at all
INTERLACED = 0.10                           # share of interlaced frames that makes a window "combed"
IVTC_LEFT = 0.05                            # combed share left after standard IVTC that means field blending
REPEATS = 0.08                             # median share of repeated frames that means duplicates are baked in


def cadence(d):
    """d: frame-to-frame mean change. -> (kind, cycle, value) for the clearest regular pattern, or (None, 0, 1).
    Each cycle is divided by its own median step first, so shot changes and speed changes in the footage do not
    swamp the one phase that jumps (a frame dropped every cycle) or stands still (a frame repeated every cycle)."""
    if len(d) < 30 or float(np.median(d)) < MOTION:
        return ('static', 0, 1.0)
    found = []
    for c in CYCLES:
        n = len(d) // c * c
        if n < c * 6:
            continue
        rows = d[:n].reshape(-1, c)
        rm = np.median(rows, axis=1)
        rows = rows[rm > MOTION] / rm[rm > MOTION, None]
        if len(rows) < 6:
            continue
        ph = np.sort(np.median(rows, axis=0))
        if ph[-1] >= JUMP and ph[-1] - ph[-2] >= JUMP_GAP:
            found.append((ph[-1] - ph[-2], 'drop', c, round(float(ph[-1]), 2)))
        if ph[0] <= REPEAT and ph[1] - ph[0] >= REPEAT_GAP:
            found.append((ph[1] - ph[0], 'repeat', c, round(float(ph[0]), 2)))
    if not found:
        return (None, 0, 1.0)
    found.sort(key=lambda f: (f[2] % 5 != 0 or f[2] == 25, -f[0]))   # a /5 pattern also shows at /25: prefer /5
    return found[0][1:]


def _window(path, t, secs, idet=True):
    vf = (f'[0:v:0]split=2[a][b];[a]idet,nullsink;[b]scale={TW}:{TH}:flags=area,format=gray[o]' if idet
          else f'[0:v:0]scale={TW}:{TH}:flags=area,format=gray[o]')
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostdin', '-ss', f'{t:.3f}', '-i', path, '-t', str(secs),
                        '-filter_complex', vf, '-map', '[o]', '-an', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                       capture_output=True)   # passthrough: a CFR muxer at the tagged rate pads VFR film with repeats
    a = np.frombuffer(r.stdout, np.uint8)
    a = a[:len(a) // (TW * TH) * (TW * TH)].reshape(-1, TW * TH).astype(np.float32)
    err = r.stderr.decode('utf-8', 'replace')
    m = re.findall(r'Multi frame detection: TFF:\s*(\d+)\s+BFF:\s*(\d+)\s+Progressive:\s*(\d+)', err)
    tff, bff, prog = map(int, m[-1]) if m else (0, 0, 0)
    d = np.abs(np.diff(a, axis=0)).mean(1) if len(a) > 1 else np.zeros(0, np.float32)
    kind, cyc, ratio = cadence(d)
    tot = tff + bff + prog
    return {'t': t, 'frames': len(a), 'interlaced': (tff + bff) / tot if tot else 0.0, 'cadence': kind, 'cycle': cyc,
            'ratio': round(ratio, 2), 'repeats': repeat_share(d)}


def after_ivtc(path, t, secs):
    """Share of frames idet still calls interlaced after plain field matching + decimation (no deinterlacer to hide
    them): ~0 for a clean 3:2 telecine, high for field-blended or video-shot stretches (a field-blended DVD: 27%)."""
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostdin', '-ss', f'{t:.3f}', '-i', path, '-t', str(secs), '-map', '0:v:0',
                        '-vf', 'fieldmatch=order=auto:combmatch=full,decimate,idet', '-an', '-f', 'null', '-'],
                       capture_output=True, text=True, errors='replace')
    m = re.findall(r'Multi frame detection: TFF:\s*(\d+)\s+BFF:\s*(\d+)\s+Progressive:\s*(\d+)', r.stderr)
    if not m:
        return None
    tff, bff, prog = map(int, m[-1])
    return (tff + bff) / (tff + bff + prog) if tff + bff + prog else None


def repeat_share(d):
    """Share of frames that repeat the previous one, in a window with clear motion (None if too still to judge).
    Catches duplicates whose position drifts (an AI-upscaled 29.97 copy of a 23.976 film: ~1 in 5)."""
    med = float(np.median(d)) if len(d) else 0.0
    if med < 1.5:
        return None
    return float((d < min(0.2, 0.02 * med)).mean())


def _duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def windows_for(dur, every=150.0, secs=30.0, max_n=60):
    n = int(min(max_n, max(8, dur // every)))
    lo, hi = min(30.0, dur * 0.02), max(0.0, dur - secs - 30.0)
    return [lo + (hi - lo) * (k + 0.5) / n for k in range(n)] if hi > lo else [0.0]


def _hms(s):
    return f'{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}'


def summarize(rows, secs=30.0):
    """Windows -> (issues, lines). Neighbouring windows with the same problem merge into one stretch."""
    issues, lines = [], []
    combed = [r for r in rows if r['interlaced'] > INTERLACED]
    # raw interlaced frames carry the 3:2 field pattern, which looks like a cadence problem: judge cadence only on
    # progressive windows (an interlaced source is judged again after its IVTC)
    judged = [r for r in rows if r['cadence'] != 'static' and r['frames'] > 48 and r['interlaced'] <= INTERLACED]
    il = np.mean([r['interlaced'] for r in rows]) if rows else 0.0
    lines.append(f'{len(rows)} windows across the film ({len(judged)} with enough motion to judge cadence); '
                 f'interlaced frames {il * 100:.0f}% on average')
    if combed:
        res = [r['after_ivtc'] for r in combed if r.get('after_ivtc') is not None]
        left = float(np.mean(res)) if res else None
        issues.append(f'interlaced in {len(combed)}/{len(rows)} windows (avg {il * 100:.0f}%)'
                      + ('' if left is None else f'; still combed after standard IVTC (fieldmatch+decimate): '
                         f'{left * 100:.0f}% of frames')
                      + (': field-blended or video-shot stretches, default IVTC will leave combing; test a stronger '
                         'IVTC/deinterlace on these windows before any upscale' if left is not None and left > IVTC_LEFT
                         else ': IVTC/deinterlace needed; check the result on every stretch before any upscale'))
    for kind, what in (('drop', 'drops one frame every {c} (motion jumps once per cycle: a sped-up or bad-cadence '
                                'stretch; true rate differs here)'),
                       ('repeat', 'repeats one frame every {c} (telecine/padding kept: decimate to the real rate)')):
        bad = [r for r in judged if r['cadence'] == kind]
        if not bad:
            continue
        spans, cyc = [], bad[0]['cycle']
        for r in bad:
            if spans and r['t'] - spans[-1][1] <= 2 * 150.0 + secs:
                spans[-1][1] = r['t'] + secs
            else:
                spans.append([r['t'], r['t'] + secs])
        whole = len(bad) >= 0.8 * len(judged)
        where = 'the whole film' if whole else ', '.join(f'{_hms(a)}-{_hms(b)}' for a, b in spans)
        issues.append(f'{what.format(c=cyc)} in {len(bad)}/{len(judged)} judged windows: {where}'
                      + ('' if whole else ' (other stretches are clean: the file mixes cadences)'))
    rep = [r['repeats'] for r in rows if r.get('repeats') is not None]
    if rep and np.median(rep) >= REPEATS:
        share = float(np.median(rep))
        issues.append(f'about 1 frame in {1 / share:.0f} repeats the previous one ({share * 100:.0f}% of frames in '
                      f'{len(rep)} moving windows): duplicates baked in, the real film rate is about '
                      f'{1 - share:.0%} of the file rate; decimate and check for judder before using it')
    for r in rows:
        cad = (r['cadence'] or 'regular') + (f' /{r["cycle"]}' if r['cycle'] else '')
        rp = '' if r.get('repeats') is None else f'  repeats {r["repeats"] * 100:.0f}%'
        lines.append(f'  {_hms(r["t"])}  interlaced {r["interlaced"] * 100:3.0f}%  cadence {cad} ({r["ratio"]}){rp}')
    return issues, lines


def scan(path, workers=4, secs=30.0):
    """Scan one source; returns {'issues': [...], 'lines': [...], 'windows': n}."""
    dur = _duration(path)
    if dur <= 0:
        return {'issues': ['could not read the duration'], 'lines': [], 'windows': 0}
    ts = windows_for(dur, secs=secs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda t: _window(path, t, secs), ts))
        combed = [r for r in rows if r['interlaced'] > INTERLACED]
        for r, left in zip(combed, ex.map(lambda r: after_ivtc(path, r['t'], secs), combed)):
            r['after_ivtc'] = left
    issues, lines = summarize(rows, secs)
    return {'issues': issues, 'lines': lines, 'windows': len(rows)}
