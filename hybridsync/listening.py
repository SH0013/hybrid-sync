"""Independent decoded-output checks and a local, seekable V2 timeline."""
from difflib import SequenceMatcher
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import wave

import numpy as np

from . import evidence as ev
from .pcm import SR


def features(x, pitch=1.):
    """Level-independent spectral shape, onset sharpness and envelope modulation."""
    y = x[:, 0].astype(float)
    frames = y[:len(y)//160*160].reshape(-1, 160)
    env = np.sqrt(np.mean(frames**2, axis=1))
    spectrum = np.abs(np.fft.rfft(frames*np.hanning(160))).mean(axis=0)
    spectrum = np.interp(np.arange(2, 72)/pitch, np.arange(len(spectrum)), spectrum)
    spectrum /= max(1e-9, spectrum.sum())
    env /= max(.00001, env.mean())
    modulation = np.abs(np.fft.rfft(env-env.mean()))/len(env)
    high = modulation[np.fft.rfftfreq(len(env), .02) > 10]
    coherence = 0.
    if x.shape[1] >= 3 and min(x[:, 1].std(), x[:, 2].std()) > .0001:
        coherence = np.corrcoef(x[:, 1], x[:, 2])[0, 1]
    return spectrum, np.percentile(abs(np.diff(env)), 95), np.linalg.norm(high), coherence


def quality(x, y, pitch):
    a, b, c, d = features(x, pitch)
    e, f, g, h = features(y)
    return dict(spectral_distance=float(abs(a-e).sum()/2), transient_change=float(f-b),
                modulation_change=float(g-c), coherence_change=float(h-d),
                level_db=float(10*np.log10((np.mean(y**2)+1e-10)/(np.mean(x**2)+1e-10))))


def speech_repeat(x):
    """Screen for a repeated syllable across a join using spectral trajectories.
    Never fail delivery on this cue alone. Speakers sometimes repeat words."""
    if len(x) < 2*ev.HZ or x.std() < .002:
        return False
    f = ev.fingerprint(x)
    mid = len(f)//2
    f -= f.mean(1, keepdims=True)
    def centre(y):
        z = y - y.mean(0)
        return z / max(1e-8, np.linalg.norm(z))
    for length in (16, 28, 44):
        left = f[mid-length:mid]
        if left.std(0).mean() < .45:
            continue
        ref = centre(left)
        if any(np.sum(ref*centre(f[j:j+length])) > .91 for j in range(mid, mid+45, 2)):
            return True
    return False


def word_diff(expected, actual):
    """Compare timestamped words, preserving intentional repetitions in the reference."""
    def norm(seq):
        return [re.sub(r'[.,!?।]+', '', w[0].casefold().strip()) for w in seq]
    return [dict(change=tag, reference=expected[a:b], heard=actual[c:d])
            for tag, a, b, c, d in SequenceMatcher(None, norm(expected), norm(actual), autojunk=False).get_opcodes()
            if tag != 'equal']


def transcribe(path, clips, language):
    if not all((Path(path)/f).is_file() for f in ('model.bin', 'tokenizer.json')):
        raise SystemExit('V2 speech_model must be an existing local faster-whisper model directory')
    if not clips:
        return []
    python = os.environ.get('HYBRIDSYNC_SPEECH_PYTHON') or sys.executable
    worker = Path(__file__).with_name('speech_worker.py')
    duration = len(clips[0])//ev.HZ
    try:
        p = subprocess.run([python, '-B', '-I', worker, path, language, str(duration)],
                           input=np.stack(clips).astype('<f4').tobytes(), stdout=subprocess.PIPE,
                           timeout=60+15*len(clips), env=dict(os.environ, HF_HUB_OFFLINE='1'))
    except subprocess.TimeoutExpired:
        raise SystemExit('DO NOT DELIVER: offline speech check timed out')
    if p.returncode:
        raise SystemExit('DO NOT DELIVER: V2 offline speech check failed. Check HYBRIDSYNC_SPEECH_PYTHON.')
    result = json.loads(p.stdout)
    if len(result) != len(clips):
        raise SystemExit('DO NOT DELIVER: incomplete speech check')
    return result


def preview(path, samples):
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, ev.HZ, 0, 'NONE', ''))
        f.writeframes((np.clip(samples, -1, 1)*32767).astype('<i2').tobytes())


def true_peak(out):
    result = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-i', out,
                             '-map', '0:a:0', '-af', 'ebur128=peak=true:framelog=verbose',
                             '-f', 'null', '-'], stderr=subprocess.PIPE, check=True, text=True, errors='replace')
    peaks = re.findall(r'Peak:\s+(-?\d+(?:\.\d+)?) dBFS', result.stderr)
    return float(peaks[-1]) if peaks else None


def inspect(bank, rows, planner, out, report, name, settings):
    rendered = bank.get(dict(path=out), dict(aindex=0, channels=planner.primary.track['channels']))
    reference = planner.ref if planner.target else None
    speech_model = settings.get('speech_model')
    pairs, clips = [], []
    checks = []
    for i, row in enumerate(rows):
        a, b = row['start']/SR, row['end']/SR
        original = bank.get(dict(path=row['file']), dict(aindex=row['stream'], channels=planner.primary.track['channels']))
        rate = row['rate'] * row.get('tempo', 1.)
        # Midpoints differ from the fitting anchors. The last packet and
        # every join are also checked by the standard post-mux QA gate.
        for t in np.linspace(a, b, 1+max(1, int(np.ceil((b-a)/30))))[:-1]:
            span = (b-a)/max(1, int(np.ceil((b-a)/30)))
            length = min(3., span-.1)
            if length < .2:
                continue
            start = float(t+(span-length)/2)
            x = ev.window(original, row['source_start']+(start-a)*rate, length*rate)
            y = ev.window(rendered, start, length)
            item = dict(at=start, reviews=[])
            checks.append(item)
            if y is None or x is None or not np.isfinite(y).all():
                item['error'] = 'missing or invalid samples'
                continue
            item.update(quality(x, y, row['pitch']))
            if item['spectral_distance'] > .2 or abs(item['coherence_change']) > .25 or abs(item['modulation_change']) > .15 or abs(item['transient_change']) > .55:
                item['reviews'].append('audible change possible')
            # Check the donor relationship even for a foreign-language target.
            extended = ev.window(rendered, start-.2, length+.4)
            if extended is not None:
                for label, signal in [('original', np.interp(np.arange(len(y))*rate, np.arange(len(x)), x[:, 0])),
                                      ('target', ev.window(reference, start, length) if reference else None)]:
                    if signal is None:
                        continue
                    z = signal[:, 0] if signal.ndim == 2 else signal
                    hit = ev.lag(z, extended[:, 0], round(.2*ev.HZ))
                    if hit:
                        item[label+'_lag_ms'] = round(hit[0]*1000, 3)
                        if abs(hit[0]) > planner.gate:
                            item['error'] = label + ' timing outside profile'
        if i:
            y = ev.window(rendered, a-1., 2.)
            if y is not None:
                reviews = ['possible repeated speech'] if speech_repeat(y[:, 0]) else []
                item = dict(at=a, seam=True, reviews=reviews)
                checks.append(item)
                active = speech_activity(y[:, 0])
                item['voice_at_join'] = bool(active[48:52].any())
                if reference:
                    ref = ev.window(reference, a-1., 2.)
                    if ref is not None:
                        distance = speech_distance(ref[:, 0], y[:, 0])
                        item['speech_distance'] = distance
                        if distance is not None and distance > .55:
                            reviews.append('speech pattern changed')
                        if speech_model and (active.any() or speech_activity(ref[:, 0]).any()):
                            pair = [ev.window(sig, a-3., 6.) for sig in (reference, rendered)]
                            if all(z is not None for z in pair):
                                pairs.append(item)
                                clips.extend(z[:, 0] for z in pair)
                            else:
                                reviews.append('too close to an endpoint for word verification')
    if pairs:
        transcripts = transcribe(speech_model, clips, planner.primary.lang)
        for item, expected, actual in zip(pairs, transcripts[::2], transcripts[1::2]):
            item.update(reference_words=expected, output_words=actual)
            if not expected or not actual or max(len(expected), len(actual)) > 36:
                item['reviews'].append('unreliable transcription')
                continue
            item['words'] = word_diff(expected, actual)
            if item['words']:
                item['reviews'].append('word sequence changed')
    peak = true_peak(out)
    checks.append(dict(at=0., true_peak_dbtp=peak, reviews=['true peak above 0 dBTP'] if peak and peak > 0 else []))
    ranked = sorted(checks, key=lambda q: (bool(q.get('error')), bool(q['reviews']), q.get('seam', False),
                                          q.get('spectral_distance', 0.)), reverse=True)
    for j, q in enumerate(ranked[:20]):
        t = q['at']
        row = next((r for r in rows if r['start'] <= round(t*SR) < r['end']), None)
        if row is None:
            continue
        raw = bank.get(dict(path=row['file']), dict(aindex=row['stream'], channels=planner.primary.track['channels']))
        origin = row['source_start']+(t-row['start']/SR)*row['rate']*row.get('tempo', 1.)
        q['clips'] = {}
        for label, sig, pos in [('donor', raw, origin), ('output', rendered, t), ('target', reference, t)]:
            if sig is None:
                continue
            duration = len(sig[0])/ev.HZ
            clip = ev.window(sig, max(sig[1], min(pos-2, sig[1]+duration-4)), min(4., duration))
            if clip is not None:
                file = f'{name}_{j}_{label}.wav'
                preview(report/file, clip[:, 0])
                q['clips'][label] = file
    return checks


def save(directory, name, info):
    (directory/(name+'.json')).write_text(json.dumps(info, indent=2, allow_nan=False), encoding='utf-8')
    html = ['<!doctype html><meta charset="utf-8"><title>Hybrid Sync V2</title>',
            '<style>body{background:#101922;color:#eee;font:16px system-ui;margin:4%}a{color:#9de} '
            'summary{cursor:pointer;padding:.55em}summary:hover{background:#164650}details{margin:.2em 0}'
            'article{padding:1em;border-bottom:1px solid #567}pre{white-space:pre-wrap}audio{width:260px}</style>',
            '<h1>Hybrid Sync V2 · '+escape(info['language'] or 'unknown')+'</h1>',
            f'<a href="{name}.json">Sample map and evidence</a><h2>Timeline</h2>',
            '<input type="search" placeholder="Filter edits" oninput="filterRows(this.value)">']
    for r in info['timeline']:
        note = r.get('error') or r.get('review') or r.get('proof', '')
        html.append('<details><summary>'+escape(f"{r['start']/SR:.3f} – {r['end']/SR:.3f} s · {r['op']} · "
                     f"source {r.get('source', '?')} · {note}")+'</summary><pre>'+escape(json.dumps(r, indent=2))+'</pre></details>')
    for key, title in [('events', 'Other edits'), ('rejected', 'Rejected donors'), ('processor_trials', 'Processor comparison')]:
        if info.get(key):
            html.append('<details><summary>'+title+'</summary><pre>'+escape(json.dumps(info[key], indent=2))+'</pre></details>')
    html.append('<h2>Listening checks</h2><p>8 kHz centre or mono previews. Source 0 is the target video.</p>')
    for q in info.get('quality', []):
        if not q.get('clips') and not q.get('error') and not q['reviews']:
            continue
        html.append('<article><b>'+escape(f"{q['at']:.3f} s · {q.get('error', ', '.join(q['reviews']))}")+'</b><div>')
        for label, file in q.get('clips', {}).items():
            html.append(f'{label} <audio controls preload="none" src="{file}"></audio> ')
        html.append('</div><pre>'+escape(json.dumps({k:v for k,v in q.items() if k!='clips'}))+'</pre></article>')
    html.append("""<script>function filterRows(s){document.querySelectorAll('details').forEach(d=>
        d.hidden=!d.querySelector('summary').textContent.toLowerCase().includes(s.toLowerCase()))}</script>""")
    (directory/(name+'.html')).write_text('\n'.join(html), encoding='utf-8')


def evaluate_methods(rows, channels, default_rb):
    """Try both pitch-neutral algorithms on linked 48 kHz programme audio.
    Select once per stream and rate, only on consistent wins. No per-cut resets.
    """
    from .pcm import Reader
    groups = {}
    for row in rows:
        if (row['pitch'] == 1. and .94 <= row['rate'] <= 1.06 and abs(row['rate']-1) >= .003
                and row['end']-row['start'] >= 6*SR and 'tempo' not in row):
            groups.setdefault((row['file'], row['stream'], row['rate']), []).append(row)
    trials = []
    for (path, index, rate), sections in groups.items():
        filters = [f'atempo={rate:.8f}', f'rubberband=tempo={rate:.8f}:pitch=1.00000000:{default_rb}']
        positions = []
        for row in sorted(sections, key=lambda r: r['start']-r['end'])[:3]:
            start = row['source_start']-row['lead']
            duration = row['source_end']-row['source_start']
            positions.extend(start+t for t in np.linspace(.25, duration-4.6, min(3, int(duration/5))))
        positions = sorted(positions)
        results = []
        with Reader(path, index, channels, [], follow_pts=True) as source:
            for j in np.unique(np.linspace(0, len(positions)-1, min(3, len(positions))).astype(int)):
                t = float(positions[j])
                data = np.concatenate(list(source.blocks(round(t*SR), 4*SR)))
                def reduced(buf):
                    # Measure the centre/mono channel and shared front/surrounds.
                    z = buf.reshape(-1, channels)
                    if channels in (6, 8):
                        z = np.stack([z[:, 2], z[:, :2].mean(1), z[:, -2:].mean(1)], axis=1)
                    else:
                        z = z.mean(1, keepdims=True)
                    return z[:len(z)//6*6].reshape(-1, 6, z.shape[1]).mean(1)
                x = reduced(data)
                if x[:, 0].std() < .003:
                    continue
                scores = []
                for af in filters:
                    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'f32le', '-ar', str(SR),
                                        '-ac', str(channels), '-i', '-', '-af', af, '-f', 'f32le', '-'],
                                       input=data.tobytes(), capture_output=True)
                    if p.returncode or len(p.stdout) < 3*SR*channels*4:
                        break
                    y = reduced(np.frombuffer(p.stdout, '<f4'))
                    q = quality(x[1600:-1600], y[1600:-1600], 1.)
                    scores.append(q['spectral_distance'] + .4*abs(q['transient_change']) +
                                  abs(q['modulation_change']) + .25*abs(q['coherence_change']))
                if len(scores) == 2 and np.isfinite(scores).all():
                    results.append(dict(at=t, scores=scores))
        wins = sum(s['scores'][1] < .8*s['scores'][0] for s in results)
        choice = int(len(results) >= 2 and wins == len(results))
        trials.append(dict(file=path, stream=index, rate=rate, filters=filters, tests=results, chosen=filters[choice]))
        for r in rows:
            if (r['file'], r['stream'], r['rate'], r['pitch']) == (path, index, rate, 1.):
                r['filters'] = [filters[choice]]
    return trials


def speech_activity(x):
    """Return 20 ms voice candidates from energy, spectral flux and voicing."""
    n = len(x)//160
    if not n:
        return np.zeros(0, bool)
    y = x[:n*160].reshape(-1, 160).astype(float)
    p = np.abs(np.fft.rfft(y*np.hanning(160)))**2
    power = p.sum(1)+1e-12
    band = p[:, 3:69].sum(1)/power
    shape = p/power[:, None]
    flux = np.abs(np.diff(shape, axis=0, prepend=shape[:1])).sum(1)
    return (power > .01) & (band > .55) & (flux > .12) & (shape.max(1) > .08)


def speech_distance(x, y):
    """Compare changing vocal-tract spectra using constrained cepstral DTW.
    A review cue only. The 80 ms band cannot warp away a repeated word.
    """
    # Orthonormal DCT-II basis, omitting the overall level coefficient.
    basis = np.cos(np.pi/16 * (np.arange(16)[:, None]+.5) * np.arange(1, 13)) / np.sqrt(8)
    def cepstra(z):
        frames = np.lib.stride_tricks.sliding_window_view(z, 200)[::80]
        p = np.abs(np.fft.rfft(frames*np.hanning(200)))**2
        bands = np.add.reduceat(p, [1, 3, 5, 7, 9, 12, 15, 19, 24, 30, 37, 45, 54, 65, 78, 91], axis=1)
        c = np.log(bands+1e-7) @ basis
        c -= c.mean(axis=0)
        return c/np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-6)
    if min(len(x), len(y)) < 800 or min(speech_activity(x).sum(), speech_activity(y).sum()) < 5:
        return None
    a, b = cepstra(x), cepstra(y)
    n = min(len(a), len(b))
    cost = np.clip(1-a[:n]@b[:n].T, 0., 2.)
    dist = np.full((n+1, n+1), np.inf)
    dist[0, 0] = 0
    for i in range(1, n+1):
        for j in range(max(1, i-8), min(n+1, i+9)):
            dist[i, j] = cost[i-1, j-1] + min(dist[i-1, j-1], .1+dist[i-1, j], .1+dist[i, j-1])
    return float(dist[n, n]/n)
