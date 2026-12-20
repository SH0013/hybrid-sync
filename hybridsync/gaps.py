"""Stage 4: list footage that exists only in the audio source (A) -> work/gaps.json + reports/gaps.html

Gap types: opening (before the first shared frame), ending (after the last), middle (a scene or
song the video source removed). Tiny drops (<= SMALL frames) are not listed; they are always
filled so the audio never stutters.
"""
import json, os, html
import numpy as np
from .util import contact_sheet, log, hms, frac, native_rate

SMALL = 60   # frames (2.5 s): gaps up to this are filled automatically in every mode


def find_gaps(o, valid, NA):
    ks = np.where(valid)[0]
    ks = ks[np.argsort(ks + o[ks], kind='stable')]   # walk in A order: V may have moved scenes around
    gaps = []
    first_a = int(ks[0] + o[ks[0]])
    if first_a > 24:
        gaps.append({'type': 'opening', 'a0': 0, 'a1': first_a, 'v_at': int(ks[0])})
    prev_k = ks[0]
    for k in ks[1:]:
        if k != prev_k + 1:            # skipped V-only frames: continue from the last kept frame
            pass
        expect = prev_k + o[prev_k] + 1
        got = k + o[k]
        if got - expect > SMALL:
            gaps.append({'type': 'middle', 'a0': int(expect), 'a1': int(got), 'v_at': int(k)})
        if got >= expect - 1:          # an A frame shown twice in V must not pull `expect` back
            prev_k = k
    last_a = int(ks[-1] + o[ks[-1]]) + 1
    if NA - last_a > 24:
        gaps.append({'type': 'ending', 'a0': last_a, 'a1': int(NA), 'v_at': int(ks[-1]) + 1})
    for i, g in enumerate(gaps, 1):
        g['id'] = i
    return gaps


def run(prj):
    prj.need('align')
    pr = json.load(open(prj.w('probe.json')))
    al = np.load(prj.w('align.npz'))
    NA = len(np.load(prj.w('fp_audio.npy'), mmap_mode='r'))
    gaps = find_gaps(al['o'], al['valid'], NA)
    fa = float(frac(pr['audio']['film_fps']))
    A = pr['audio']
    os.makedirs(prj.r('gaps'), exist_ok=True)
    rows = []
    for g in gaps:
        g['seconds'] = round((g['a1'] - g['a0']) / fa, 1)
        g['a_time'] = hms(g['a0'] / float(native_rate(A)))       # position in the source FILE (PAL: frames / 25)
        n = 12 if g['a1'] - g['a0'] > 240 else 6
        frames = np.linspace(g['a0'], g['a1'] - 1, n).astype(int).tolist()
        png = prj.r('gaps', f'gap{g["id"]:02d}.png')
        contact_sheet(A, frames, png, cols=6, width=240, crop=A['crop'])
        rows.append(f'<h3>Gap {g["id"]} &mdash; {g["type"]}, {g["seconds"]} s (audio source at {g["a_time"]})</h3>'
                    f'<img src="gaps/{os.path.basename(png)}" style="max-width:100%">')
    json.dump(gaps, open(prj.w('gaps.json'), 'w'), indent=1)
    with open(prj.r('gaps.html'), 'w', encoding='utf-8') as f:
        f.write('<html><body style="font-family:sans-serif;background:#111;color:#eee">'
                '<h2>Footage only in the audio source</h2><p>Choose which to restore (custom mode): '
                'put the ids in project.toml [restore] gaps.</p>' + ''.join(rows) + '</body></html>')
    total = sum(g['seconds'] for g in gaps)
    lines = [f'{len(gaps)} gaps, {total:.0f} s total (audio-source-only footage):']
    for g in gaps:
        lines.append(f'  id {g["id"]:2d}  {g["type"]:8s} {g["seconds"]:7.1f} s   at {g["a_time"]} in the audio source')
    lines.append(f'Contact sheets: {prj.r("gaps.html")}')
    open(prj.r('gaps.md'), 'w', encoding='utf-8').write('# Gaps\n\n' + '\n'.join(lines) + '\n')
    prj.mark('gaps', count=len(gaps))
    log('\n'.join(lines))
