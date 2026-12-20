"""Checks that run BEFORE any full render, on the plan (timeline + grade), so a bad picture is never encoded.

Example: the majority source was re-graded shot by shot (lighting jumping at 1:11:26 / 1:14:00), the fills' LUT lifted
the shadows (milky DVD next to crisp 4K), and the timeline switched sources 24 times in 4 minutes, turned 2-3 frame
gaps into 1-2 s of the other source, and made 207 skip-then-freeze detours. Each of these is visible in the plan
itself, seconds after the timeline stage, instead of after a day of encoding.

grade_problems(): the brief says "keep" -> the source that makes up most of the film may not be graded at all, and a
LUT on the other pieces may not lift black, crush white or lift the shadows.
timeline_problems(): source switches that flash (a short stretch of the other source where the main one has the
footage, or a short fill not bounded by shot cuts), too many switches per minute, and frame jumps inside a shot
(rewinds, freezes longer than freeze_max, a skip undone by a freeze right after).
"""
import json, os
import numpy as np

HARD = 25                       # timeline.HARD: fingerprint change that marks a hard cut


# ------------------------------------------------------------------ grade
def read_cube(path):
    """(N, table[N,N,N,3]) indexed [b][g][r] (R fastest in the file)."""
    n, rows = None, []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            t = line.strip()
            if not t or t[0] == '#' or t[0].isalpha():
                if t.startswith('LUT_3D_SIZE'):
                    n = int(t.split()[1])
                continue
            rows.append([float(x) for x in t.split()[:3]])
    if not n or len(rows) != n ** 3:
        raise ValueError(f'not a 3D LUT: {path}')
    return n, np.array(rows, np.float64).reshape(n, n, n, 3)


def gray_curve(n, tab, x):
    """Mean output of the LUT at neutral gray x (0..1), interpolated along the diagonal."""
    p = x * (n - 1); i = int(np.floor(p)); j = min(n - 1, i + 1); f = p - i
    return float(((1 - f) * tab[i, i, i] + f * tab[j, j, j]).mean())


def lut_problems(path, ref_levels=None):
    """A fill LUT may match colours; it may not lift black, crush white or wash out the shadows.
    ref_levels: (black, white) of the picture it is matched TO (0.5% / 99.5% gray): a main copy whose own whites
    sit at 0.93 is matched correctly by a LUT that takes white to ~0.9, but its blacks still bound the black."""
    try:
        n, tab = read_cube(path)
    except (OSError, ValueError) as e:
        return [f'{os.path.basename(path)}: unreadable ({e})']
    out = []
    rb, rw = ref_levels or (0.0, 1.0)
    bmax, wmin = max(0.03, rb + 0.03), min(0.95, rw - 0.05)
    b, w = gray_curve(n, tab, 0.0), gray_curve(n, tab, 1.0)
    if b > bmax: out.append(f'{os.path.basename(path)} lifts black to {b:.3f} (grey blacks; the main picture\'s black is {rb:.3f})')
    if w < wmin: out.append(f'{os.path.basename(path)} pulls white down to {w:.3f} (the main picture\'s white is {rw:.3f})')
    mid_lift = gray_curve(n, tab, 0.5) - 0.5
    for x in (0.1, 0.2):
        y = gray_curve(n, tab, x)
        # milky = shadows lifted MORE than the mid-tones (flattened shadow contrast). A fill that is darker than the
        # main copy in one scene is brightened throughout, blacks held (case 1:04 and 1:19): that is a match.
        if y - x > 0.06 + rb and (b > bmax or y - x - mid_lift > 0.04 or y - x > 0.15): out.append(f'{os.path.basename(path)} lifts shadows at {x:.1f} to {y:.3f} (milky/washed out)')
        if x - y > 0.08: out.append(f'{os.path.basename(path)} crushes shadows at {x:.1f} to {y:.3f}')
    return out


def shares(mode, kept):
    m = mode[kept]
    return float(np.isin(m, (1, 3)).mean()), float((m == 2).mean())


def grade_problems(brief_dict, match, mode, kept, work):
    """[] when the plan keeps the majority's grade (or the brief asked for another grade)."""
    g = str(((brief_dict or {}).get('output') or {}).get('grade', '')).strip().lower()
    if brief_dict is not None and g and not g.startswith('keep'):
        return []                                    # the user asked for a different grade: theirs to judge
    v, a = shares(mode, kept)
    out = []
    if match.get('grade') == 'audio':                # the video source is taken to the audio source's colours
        if v >= 0.5:
            out.append(f'the video source is {v:.0%} of the film and [video] grade = "audio" re-grades it'
                       + (' shot by shot (per-shot fixes)' if match.get('shot_fix') else '')
                       + ': keep its grade ([video] grade = "video")')
        luts = [match.get('lut_v')] + [c[2] for c in match.get('lut_v_chunks') or []]
    else:
        if a > 0.5:
            out.append(f'the audio source\'s picture is {a:.0%} of the film and is graded to the video source: keep the '
                       f'majority\'s grade (grade the video source instead, [video] grade = "audio", without per-shot fixes)')
        luts = list((match.get('luts') or {}).values())
    for p in sorted({x for x in luts if x}):
        p = p if os.path.isabs(p) else os.path.join(work, p)
        out += lut_problems(p, match.get('v_levels'))
    return out


# ------------------------------------------------------------------ timeline
def timeline_problems(mode, hk, lut, kept, da, dv, fps, min_fill_s=2.0, max_switches_per_min=6, freeze_max=12):
    """(errors, warnings) over the output frames."""
    errors, warns = [], []
    m, h, l = mode[kept], hk[kept], lut[kept]
    N = len(m)
    if N == 0:
        return ['empty timeline'], []
    src = np.where(m == 2, 1, 0)                     # 0 = video source (incl. 1-2 frame blends), 1 = audio source
    cut = da[np.clip(kept, 0, len(da) - 1)] > HARD
    hm = lambda i: f'{int(i / fps // 3600)}:{int(i / fps % 3600 // 60):02d}:{i / fps % 60:05.2f}'
    # runs of one source
    b = np.flatnonzero(np.diff(src)) + 1
    starts, ends = np.r_[0, b], np.r_[b, N]
    min_fill = int(round(min_fill_s * fps))
    flashes = []
    for k, (s, e) in enumerate(zip(starts, ends)):
        if src[s] != 1 or (l[s:e] > 0).any() or e - s >= min_fill:
            continue                                 # not a short plain fill (restored scenes carry a lut id)
        if k == 0 or k == len(starts) - 1:
            continue
        hb, ha = h[s - 1], h[e]                      # video frames right before and after the fill
        same_shot = hb >= 0 and ha >= 0 and 0 < ha - hb <= (e - s) + 3 and not (dv[hb + 1:ha + 1] > HARD).any()
        if same_shot:
            flashes.append((s, e, 'the same video-source shot continues on both sides (a switch inside a shot)'))
        elif not (cut[s] and (e >= N or cut[e])):
            flashes.append((s, e, 'not bounded by shot cuts'))
    for s, e, why in flashes[:40]:
        errors.append(f'{hm(s)} {(e - s) / fps:.2f} s flash of the other source: {why}')
    if len(flashes) > 40:
        errors.append(f'... {len(flashes) - 40} more short flashes')
    # switch density
    sw = b
    win = int(60 * fps)
    dense, i = [], 0
    for j in range(len(sw)):
        while sw[j] - sw[i] > win:
            i += 1
        if j - i + 1 > max_switches_per_min and (not dense or sw[i] > dense[-1][1]):
            dense.append((int(sw[i]), int(sw[j]), j - i + 1))
    for s, e, n in dense[:20]:
        errors.append(f'{hm(s)}-{hm(e)}: {n} source switches within a minute (max {max_switches_per_min}): '
                      f'the picture keeps changing source mid-scene')
    # frame jumps inside a shot (video source only)
    both = (m[1:] == 1) & (m[:-1] == 1) & (h[1:] >= 0) & (h[:-1] >= 0)
    step = h[1:] - h[:-1]
    shot_cut = cut[1:] | (dv[np.clip(h[1:], 0, len(dv) - 1)] > HARD)
    inside = both & ~shot_cut
    rew = np.flatnonzero(inside & (step < 0)) + 1
    for i in rew[:20]:
        errors.append(f'{hm(i)} picture jumps back {-step[i - 1]} frames inside a shot')
    # across a cut: the video source cut earlier, so the next shot's first frames show before the cut and again after
    rep = np.flatnonzero(both & shot_cut & (step < 0)) + 1     # (a hold across a cut, step 0, is not a repeat)
    for i in rep[:20]:
        errors.append(f'{hm(i)} shows {-step[i - 1]} frames of the next shot before the cut and again after it '
                      f'(a flash of the next shot)')
    if len(rep) > 20:
        errors.append(f'... {len(rep) - 20} more next-shot repeats at cuts')
    fr = inside & (step == 0)
    runs, i = [], 0
    while i < len(fr):
        if fr[i]:
            j = i
            while j < len(fr) and fr[j]: j += 1
            runs.append((i + 1, j - i)); i = j
        else:
            i += 1
    long_fr = [(s, n) for s, n in runs if n > freeze_max]
    for s, n in long_fr[:20]:
        errors.append(f'{hm(s)} picture freezes {n} frames inside a shot (max {freeze_max})')
    skips = np.flatnonzero(inside & (step > 1)) + 1
    detours = [i for i in skips if any(s > i and s - i <= 48 for s, _ in runs)]
    for i in detours[:20]:
        errors.append(f'{hm(i)} skips {step[i - 1] - 1} frames then freezes right after (detour): a visible jump')
    if len(detours) > 20:
        errors.append(f'... {len(detours) - 20} more skip+freeze detours')
    plain = len(skips) - len(detours)
    if plain:
        warns.append(f'{plain} places drop frames inside a shot (re-timed/stretched shots): each is a small judder; '
                     f'tell the user where and how many before rendering')
    short_fr = len(runs) - len(long_fr)
    if short_fr:
        warns.append(f'{short_fr} short freezes (<= {freeze_max} frames) inside shots (held frames for missing footage)')
    return errors, warns


# ------------------------------------------------------------------ project entry point
def check_project(prj, write_report=True):
    """(errors, warnings, lines) for the project's current timeline + match, against its brief."""
    from . import brief as briefmod
    from .util import FILM
    t = np.load(prj.w('timeline.npz')); al = np.load(prj.w('align.npz'))
    with open(prj.w('match.json'), encoding='utf-8') as f:
        match = json.load(f)
    v = prj.cfg.get('sources', {}).get('video')
    b = briefmod.load(os.path.abspath(v)) if v else None
    tl = prj.cfg.get('timeline', {})
    errors, warns = timeline_problems(t['mode'], t['hk'], t['lut'], t['kept'], al['da'], al['dv'], float(FILM),
                                      float(tl.get('min_fill_s', 2.0)), int(tl.get('max_switches_per_min', 6)),
                                      int(tl.get('freeze_max', 12)) or 12)
    gp = grade_problems(b, match, t['mode'], t['kept'], prj.work)
    errors = [f'GRADE: {x}' for x in gp] + [f'TIMELINE: {x}' for x in errors]
    va, aa = shares(t['mode'], t['kept'])
    lines = [f'picture: {va:.1%} video source, {aa:.1%} audio source; grade mode {match.get("grade", "video")}',
             f'{len(errors)} problems, {len(warns)} warnings'] + ['PROBLEM: ' + x for x in errors] + ['WARNING: ' + x for x in warns]
    if write_report:
        with open(prj.r('plan_check.md'), 'w', encoding='utf-8') as f:
            f.write('# Plan check (before any render)\n\n' + '\n'.join('- ' + x for x in lines) + '\n')
    return errors, warns, lines


def require_plan(prj, what):
    errors, warns, lines = check_project(prj)
    if errors:
        raise SystemExit(f'{what} refused: the plan would put these in the picture (reports/plan_check.md):\n  - '
                         + '\n  - '.join(errors[:30]) + '\nFix the timeline/grade (or, only if the user accepts a '
                         'specific one, note it with `note --confirmed ... --evidence "user accepted"` and change the '
                         'limit in project.toml [timeline]), then re-run.')
    for w in warns:
        print('WARNING:', w)
