"""reports/gaps.html for the audio-only / make pipelines (the full pipeline writes its own in gaps.py).

Lists every stretch of the VIDEO where the audio source has no sound (filled with the video's own audio, or silent)
and every point where the audio source has footage the video lacks (skipped). One contact sheet per stretch.
"""
import json, os, html
from .util import contact_sheet, hms, log, native_rate


def gaps_html(prj):
    try:
        rt = json.load(open(prj.w('retime.json'))); pr = json.load(open(prj.w('probe.json')))
    except (OSError, ValueError):
        return None
    V = pr['video']; rate = float(native_rate(V)); segs = rt['segments']
    fill = rt.get('fill', False)
    os.makedirs(prj.r('gaps'), exist_ok=True)
    items = []
    for a, b, sft in segs:
        if sft is None and b - a >= 0.04:
            items.append(('fill' if fill else 'silent', a, b))
    # audio-only footage: a step where the shift jumps forward = audio source had footage the video lacks
    live = [(a, b, s) for a, b, s in segs if s is not None]
    for (a0, b0, s0), (a1, b1, s1) in zip(live, live[1:]):
        if s1 is not None and s0 is not None and abs(s1 - s0) > 0.04 and abs(a1 - b0) < 0.5:
            items.append(('skip' if s1 < s0 else 'step', b0, a1 if a1 > b0 else b0 + 0.04))
    items.sort(key=lambda x: x[1])
    rows = []; md = []
    for i, (kind, a, b) in enumerate(items, 1):
        n = 12 if b - a > 10 else 6
        frames = [int((a + (b - a) * j / max(1, n - 1)) * rate) for j in range(n)]
        png = prj.r('gaps', f'gap{i:02d}.png')
        contact_sheet(V, frames, png, cols=6, width=240, crop=V.get('crop'))
        what = {'fill': 'audio source has no sound here; the video\'s own audio fills it',
                'silent': 'audio source has no sound here; left silent',
                'skip': 'audio source has extra footage here that the video lacks; skipped',
                'step': 'timing step between the two releases'}[kind]
        rows.append(f'<h3>#{i} &mdash; {kind}, {b - a:.2f} s at {hms(a)} (video time)</h3><p>{html.escape(what)}</p>'
                    f'<img src="gaps/{os.path.basename(png)}" style="max-width:100%">')
        md.append(f'- #{i} {kind:6s} {b - a:8.2f} s at {hms(a)}  {what}')
    page = ('<html><head><meta charset="utf-8"></head><body style="font-family:sans-serif;background:#111;color:#eee">'
            f'<h2>Gaps and cuts ({len(items)})</h2>' + (''.join(rows) or '<p>None: the two releases line up end to end.</p>') + '</body></html>')
    with open(prj.r('gaps.html'), 'w', encoding='utf-8') as f:
        f.write(page)
    open(prj.r('gaps.md'), 'w', encoding='utf-8').write('# Gaps and cuts\n\n' + ('\n'.join(md) or 'None') + '\n')
    log(f'gaps report: {len(items)} entries -> {prj.r("gaps.html")}')
    return prj.r('gaps.html')
