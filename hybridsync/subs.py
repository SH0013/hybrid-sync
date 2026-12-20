"""Stage 9: subtitles from the audio source -> clean, drift-corrected SRT on the output timeline.

  text subs (srt/ass/webvtt/mov_text): read directly
  DVD bitmap subs: own SPU decoder (ffmpeg's drops ~10% of cues) + built-in Windows OCR + cleanup
  then: drift fit against the dialogue (windowed correlation; DVD subs are often authored off-speed),
        mapping onto the output timeline, review file for proofreading.
-> work/subs_draft.srt, reports/subs_review.tsv ; after fixes: `subs-apply` -> work/subs_final.srt
"""
import json, os, re, subprocess, collections
from fractions import Fraction
import numpy as np
from .util import log, frac, FILM, speech_envelope, speech_activity, window_lag, hms, first_pts, native_rate

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ SRT helpers
def ts(x):
    ms = int(round(max(0.0, x) * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return '%02d:%02d:%02d,%03d' % (h, m, s, ms)


def sec(s):
    h, m, r = s.strip().split(':'); a, b = r.replace('.', ',').split(','); return int(h) * 3600 + int(m) * 60 + int(a) + int(b) / 1000


def read_srt(text):
    cues = []
    for blk in re.split(r'\n\s*\n', text.strip().replace('\r', '')):
        ls = blk.split('\n')
        i = next((k for k, l in enumerate(ls) if '-->' in l), None)
        if i is None: continue
        a, b = ls[i].split('-->')
        t = '\n'.join(ls[i + 1:]).strip()
        t = re.sub(r'<[^>]+>|\{\\[^}]*\}', '', t)
        if t: cues.append([sec(a), sec(b.split()[0]), t])
    return cues


def write_srt(path, cues):
    with open(path, 'w', encoding='utf-8-sig') as f:
        for n, (a, b, t) in enumerate(cues, 1):
            f.write(f'{n}\n{ts(a)} --> {ts(b)}\n{t}\n\n')


# ------------------------------------------------------------------ DVD SPU decoding
def _hex_packets(path, sindex):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', f's:{sindex}', '-show_packets', '-show_data',
                        '-show_entries', 'packet=pts_time,duration_time,data', path], capture_output=True, text=True)
    pk, cur, data = [], None, bytearray()
    for l in r.stdout.splitlines():
        if l.startswith('[PACKET]'): cur, data = {}, bytearray()
        elif l.startswith('[/PACKET]'): cur['data'] = bytes(data); pk.append(cur)
        else:
            m = re.match(r'[0-9a-f]{8}: ((?:[0-9a-f]{4} ?)+)', l)
            if m: data += bytes.fromhex(m.group(1).replace(' ', ''))
            elif '=' in l and cur is not None:
                k, v = l.split('=', 1); cur[k] = v
    return pk


def _palette(path, sindex):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', f's:{sindex}', '-show_entries', 'stream=extradata',
                        '-show_data', path], capture_output=True, text=True)
    b = bytearray()
    for l in r.stdout.splitlines():
        m = re.match(r'[0-9a-f]{8}: ((?:[0-9a-f]{4} ?)+)', l)
        if m: b += bytes.fromhex(m.group(1).replace(' ', ''))
    m = re.search(r'palette:\s*([0-9A-Fa-f, ]+)', b.decode('latin1'))
    pal = [p for p in (m.group(1).replace(' ', '').split(',') if m else []) if len(p) == 6]
    pal = [(int(p[0:2], 16), int(p[2:4], 16), int(p[4:6], 16)) for p in pal] or [(0, 0, 0), (255, 255, 255), (128, 128, 128), (0, 0, 0)] * 4
    return [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in pal]


def spu_decode(buf, luma):
    """Tolerant DVD subpicture decoder -> (grayscale image, display seconds) or None."""
    if len(buf) < 8: return None
    cmd = (buf[2] << 8) | buf[3]
    if cmd + 4 > len(buf): return None
    p, pal4, alpha, area, offs, start, stop, blocks = cmd, (0, 1, 2, 3), (15, 15, 15, 15), None, None, None, None, 0
    while p + 4 <= len(buf) and blocks < 8:
        date = (buf[p] << 8) | buf[p + 1]; nxt = (buf[p + 2] << 8) | buf[p + 3]; q = p + 4; blocks += 1
        while q < len(buf):
            c = buf[q]; q += 1
            if c == 0xff: break
            if c in (0, 1, 2):
                if c == 1 and start is None: start = date
                if c == 2: stop = date
            elif c == 3: pal4 = (buf[q] >> 4, buf[q] & 15, buf[q + 1] >> 4, buf[q + 1] & 15); q += 2
            elif c == 4: alpha = (buf[q] >> 4, buf[q] & 15, buf[q + 1] >> 4, buf[q + 1] & 15); q += 2
            elif c == 5:
                b = buf[q:q + 6]; area = ((b[0] << 4) | (b[1] >> 4), ((b[1] & 15) << 8) | b[2], (b[3] << 4) | (b[4] >> 4), ((b[4] & 15) << 8) | b[5]); q += 6
            elif c == 6: offs = ((buf[q] << 8) | buf[q + 1], (buf[q + 2] << 8) | buf[q + 3]); q += 4
            else: break
        if nxt <= p: break
        p = nxt
    if area is None or offs is None: return None
    x1, x2, y1, y2 = area; w, h = x2 - x1 + 1, y2 - y1 + 1
    if not (0 < w <= 1920 and 0 < h <= 1080): return None
    img = np.zeros((h, w), np.uint8)
    bright = [int(luma[pal4[3 - k] % len(luma)] * alpha[3 - k] / 15.0) for k in range(4)]
    for field, off in enumerate(offs):
        pos = off * 2; y, x = field, 0

        def nib():
            nonlocal pos
            b = buf[pos >> 1] if (pos >> 1) < len(buf) else 0
            v = (b >> 4) if pos % 2 == 0 else (b & 15); pos += 1; return v
        while y < h:
            v = nib()
            if v < 4:
                v = (v << 4) | nib()
                if v < 16:
                    v = (v << 4) | nib()
                    if v < 64: v = (v << 4) | nib()
            run, col = v >> 2, v & 3
            if run == 0: run = w - x
            run = min(run, w - x); img[y, x:x + run] = bright[col]; x += run
            if x >= w:
                x = 0; y += 2
                if pos % 2: pos += 1
    disp = None if stop is None or start is None else (stop - start) * 1024 / 90000.0
    return img, disp


def _write_bmp(path, g):
    """8-bit gray -> 24-bit BMP (no PIL needed)."""
    h, w = g.shape
    rgb = np.repeat(g[::-1, :, None], 3, axis=2)
    pad = (4 - (w * 3) % 4) % 4
    rows = np.concatenate([rgb.reshape(h, w * 3), np.zeros((h, pad), np.uint8)], axis=1) if pad else rgb.reshape(h, w * 3)
    data = rows.tobytes(); size = 54 + len(data)
    hdr = b'BM' + size.to_bytes(4, 'little') + b'\0\0\0\0' + (54).to_bytes(4, 'little')
    dib = (40).to_bytes(4, 'little') + w.to_bytes(4, 'little') + h.to_bytes(4, 'little') + (1).to_bytes(2, 'little') + \
          (24).to_bytes(2, 'little') + b'\0' * 4 + len(data).to_bytes(4, 'little') + b'\x13\x0b\0\0' * 2 + b'\0' * 8
    open(path, 'wb').write(hdr + dib + data)


def _upscale3(a):
    """Linear 3x upscale (good enough for OCR)."""
    h, w = a.shape
    ys = (np.arange(h * 3) + 0.5) / 3 - 0.5; xs = (np.arange(w * 3) + 0.5) / 3 - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1); fy = np.clip(ys - y0, 0, 1)[:, None]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1); fx = np.clip(xs - x0, 0, 1)[None, :]
    a = a.astype(np.float32)
    r = (a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy
    return r.clip(0, 255).astype(np.uint8)


def dvd_cues(prj, A, sindex):
    pk = _hex_packets(A['path'], sindex); luma = _palette(A['path'], sindex)
    d = prj.w('ocr'); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d): os.remove(os.path.join(d, f))
    meta = {}
    for i, p in enumerate(pk):
        r = spu_decode(p['data'], luma)
        if r is None: continue
        img, disp = r
        dur = disp if disp and 0.2 <= disp <= 12 else (float(p['duration_time']) if p.get('duration_time') not in (None, '', 'N/A') else None)
        if not dur: continue
        ys, xs = np.where(img > 40)
        if len(ys) < 30: continue
        c = 255 - img[max(0, ys.min() - 8):ys.max() + 9, max(0, xs.min() - 8):xs.max() + 9]
        c = np.pad(_upscale3(c), 30, constant_values=255)
        _write_bmp(os.path.join(d, f'p{i:05d}.bmp'), c)
        meta[i] = (float(p['pts_time']), dur)
    log(f'DVD subtitles: {len(pk)} packets, {len(meta)} decoded cues; running Windows OCR...')
    out = prj.w('ocr.tsv')
    r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', os.path.join(HERE, 'ocr_windows.ps1'),
                        '-Folder', d, '-Out', out], capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        raise SystemExit('Windows OCR failed: ' + r.stderr[-500:])
    cues = []
    for l in open(out, encoding='utf-8'):
        k, _, t = l.rstrip('\n').partition('\t')
        i = int(k[1:])
        if i in meta and t.strip():
            s, dur = meta[i]; cues.append([s, s + dur, t.replace(' | ', '\n')])
    return sorted(cues)


# ------------------------------------------------------------------ OCR cleanup + flagging
ALLOW_N = set(('when then than been seen even open often again begin human woman women listen golden broken taken given '
               'spoken written forgotten children kitchen token hidden sudden within thin brain train rain pain main plain '
               'chain remain explain certain captain mountain curtain villain gain lesson reason season person prison '
               'poison cotton button garden burden pardon weapon lemon demon salon common column autumn damn stubborn born '
               'torn worn sworn burn turn learn earn concern govern modern eastern western southern northern stern barn horn '
               'corn thorn loan moan lean mean clean bean queen green screen teen keen between sixteen fifteen thirteen '
               'fourteen eighteen nineteen seventeen oven raven eleven heaven seven woven proven swollen stolen fallen pen '
               'ten den hen men gun sun fun run ran ban can man van fan pan tan win bin pin sin tin skin spin twin chin grin '
               'begun noon moon soon spoon down gown town crown brown drown clown frown own known shown thrown flown blown '
               'policemen gentlemen amen specimen fashion cousin dozen citizen chicken heaven seven').split())
NOTME = set('3 2 4 5 these those some many two three four five young old brave the all real other such great poor good '
            'bad most few ten fat thin strong'.split())
RULES = [(r'\.n{2,}\.?|n{2,}\.', '... '), (r'(?<=[a-z])n{3,}(?=[A-Za-z])', '... '), (r'(\.\.\.\s?)o\b', r'\1no'),
         (r'\bPm\b', "I'm"), (r'\bPve\b', "I've"), (r'\bPII\b', "I'll"), (r'\bIone\b', 'lone'),
         (r'\bIow\b', 'low'), (r'Rs-IO', 'Rs.10'), (r'Rs-I\b', 'Rs.1'), (r'Rs-(\d)', r'Rs.\1'),
         (r'Rsn(?=\d)', 'Rs.'), (r'Rs\.I\b', 'Rs.1'), (r'\beve (to|come|written|understood|taken|sacrificed|got|seen)\b', r"I've \1"),
         (r'\bnown\b', 'now'), (r'\btoon\b', 'too'), (r'\bCant\b', "Can't"), (r'\bcant\b', "can't"), (r'\bl\b', 'I'),
         (r"\bl'(ll|m|ve|d)\b", r"I'\1"), (r'OKay', 'Okay'), (r'(?<=[a-z])I(?=[a-z])', 'l'),
         ('[’‘]', "'"), ('[“”]', '"'), ('ø+', '...'), ('(?<=[A-Za-z])n„+', '...'), ('„+', '...'),
         (r'\.\.n\b', '...'), (r'(?<=[.!?,])n\b', ''), (r'[-–—]nn\b', '...'), (r'(?<=[A-Za-z.])\.?\.?-n(?=[a-z])', '... '),
         (r'\.\.n(?=[a-z])', '... '), (r'\.{4,}', '...'), (r'(?<![.])\.\.(?![.])', '...'), (r'([.?!,])-\s', r'\1 - '),
         (r'\b0k\b', 'Ok'), (r'\b0K\b', 'OK'), (r'(?:(?<=^)|(?<=[\s"\'-]))1/1/(?=[a-z])', 'W'),  # 0k, 1/1/e = We (a "W" read as 1/1/)
         (r'^_\s*', '-'),
         # apostrophe read as l/i, I as 11, ? as Q, m as rn, W as \N or IN, "you" split into y OLI / y Old
         (r'\b11m\b', "I'm"), (r'(?<=[a-z]n)l(?=t\b)', "'"), (r'(?<=[a-z]d)lve\b', "'ve"), (r'\bcanit\b', "can't"),
         (r'\b(That|What|Who|It|There|Here|He|She|Let)l[sS]\b', r"\1's"), (r'\bItis\b', "It's"), (r'\bT hat', 'That'),
         (r'\b([Tt]|[Ww])hats\b', r"\1hat's"), (r'\by Olli r e\b', "you're"), (r'\by O(?:LI|ld|lu)\b', 'you'), (r'\by Our\b', 'your'),
         (r'\bdesen/e\b', 'deserve'), (r'\bA h,', 'Ah,'),
         (r'(?i)\b(we|you|they|she|he|it|that|there)lll\b', r"\1'll"),
         (r'(?i)\b(son|mother|father|sister|brother|daughter|what|wife|husband|uncle|aunty|aunt|god|today|everyone)ls\b', r"\1's"),
         (r'\b([Hh]e|[Ss]he|[Ii]t|[Ww]hat|[Tt]hat|[Ww]ho|[Tt]here|[Hh]ere|[Ff]amily)is\b', r"\1's"),
         (r'\b([Dd]o|[Aa]re|[Ii]s|[Ww]as|[Ww]ere|[Hh]as|[Hh]ave|[Hh]ad|[Dd]oes|[Dd]id|[Cc]ould|[Ww]ould|[Ss]hould|[Mm]ust)ni(?=t\b)', r"\1n'"),
         (r'\bt irne\b', 'time'), (r'(?<=[a-z])irne\b', 'ime'), (r'\b([Ss])orne', r'\1ome'), (r'([Cc])orne\b', r'\1ome'),
         (r'\b([Ww]e|[Yy]ou|[Tt]hey)lve\b', r"\1've"),
         (r'\bIA/ h', 'Wh'), (r'\bFt-orn\b', 'From'),
         (r'\bcornplete', 'complete'), (r'forrnal', 'formal'), (r'farnil', 'famil'), (r'\bR ernernber\b', 'Remember'),
         (r'\\N', 'W'), (r'\bIN h', 'Wh'), (r'\bWh y\b', 'Why'), (r"(?<=[a-z])Q(?=\W|$)|\s+Q(?=\s|$|[.,!])|'\?", '?'),
         (r'\s*(?:•\s*)+$', '.'), (r'\s{2,}', ' ')]


def clean_line(l):
    l = l.strip().replace('|', 'I')
    for a, b in RULES:
        l = re.sub(a, b, l)
    return l.strip()


def _wrap_line(line, limit=42):
    """Wrap a single line over `limit` chars into two balanced lines without altering wording."""
    if len(line) <= limit or ' ' not in line:
        return line
    mid = len(line) / 2
    splits = [m.start() for m in re.finditer(r' ', line)]
    pos = min(splits, key=lambda i: abs(i - mid))
    a, b = line[:pos].strip(), line[pos + 1:].strip()
    return f'{a}\n{b}' if a and b else line


def tidy_cues(cues, min_dur=1.0, max_line=42):
    """Non-destructive subtitle tidy-up (wording & start times unchanged, per RULES.md / SKILL.md):
    normalize spaced ellipses, split inline multi-speaker lines, wrap lines over 42 chars, merge identical-time cues,
    and lengthen cues under 1 s up to min_dur without overlapping the next cue."""
    cleaned = []
    for a, b, text in sorted(cues, key=lambda c: (c[0], c[1])):
        t = re.sub(r'(?<!\.)\s*\.\.(?!\.)', '...', text)
        t = re.sub(r'\s+\.\.\.', '...', t)
        lines = []
        for raw in t.split('\n'):
            ln = re.sub(r'\s{2,}', ' ', raw).strip()
            if not ln:
                continue
            # split inline two-speaker lines like "- Who? - Me."
            m = re.match(r'^(- .+?[.?!])\s+(- .+)$', ln)
            if m:
                lines += [m.group(1).strip(), m.group(2).strip()]
            else:
                lines.append(ln)
        if len(lines) == 1 and len(lines[0]) > max_line:
            lines = _wrap_line(lines[0], max_line).split('\n')
        txt = '\n'.join(lines).strip()
        if not txt:
            continue
        # merge identical-timestamp cues into a dashed two-line cue
        if cleaned and abs(cleaned[-1][0] - a) < 0.02 and abs(cleaned[-1][1] - b) < 0.02:
            prev = cleaned[-1][2]
            if not prev.startswith('- '): prev = '- ' + prev
            if not txt.startswith('- '): txt = '- ' + txt
            cleaned[-1][2] = prev + '\n' + txt
        else:
            cleaned.append([a, max(b, a + 0.3), txt])
    # prevent overlaps and lengthen cues under min_dur up to the next cue (minus 20 ms gap)
    for i, c in enumerate(cleaned):
        nxt = cleaned[i + 1][0] - 0.02 if i + 1 < len(cleaned) else None
        if c[1] - c[0] < min_dur:
            target = c[0] + min_dur
            c[1] = min(target, nxt) if nxt is not None else target
            c[1] = max(c[1], c[0] + 0.3)
        if nxt is not None and c[1] > nxt:
            c[1] = max(c[0] + 0.2, nxt)
    return cleaned


def reading_stats(cues):
    """Count (cues under 1 s, cues over 20 chars/s) per RULES.md section 4."""
    under_1s = sum(1 for a, b, _ in cues if b - a < 1.0 - 1e-3)
    over_20 = sum(1 for a, b, t in cues if len(t.replace('\n', ' ')) / max(b - a, 0.05) > 20.0)
    return under_1s, over_20


SHORT_OK = {'no', 'go', 'ok', 'oh', 'hi', 'ah', 'eh', 'ha', 'me', 'so', 'yes', 'why', 'who', 'hey', 'sir', 'eat', 'run', 'man'}


def suspicious(t):
    """Only patterns that real OCR artifacts produce (keeps the review list short)."""
    for line in t.split('\n'):
        s = re.sub(r'^- ', '', line).strip()
        if re.search(r'[a-z][A-Z]', s): return True                                   # eveMhing
        if re.search(r'[A-Za-z]\d|\d[A-Za-z](?<!\ds)(?<!\dst)(?<!\dnd)(?<!\drd)(?<!\dth)', s) and not re.search(r'\d+(s|st|nd|rd|th)\b', s): return True
        if re.search(r'[^\x20-\x7Eéèáíóú—]|[•|\\_~^{}<>]', s): return True             # stray symbols
        if re.search(r'(?<=[a-z])\.n|\.nn|\bnn[a-z.]|[.!?,]n\b|[a-z]-n\b|\.\.n', s): return True   # glued 'n' artifacts
        if re.search(r'^\W*[A-Za-z]{1,2}\W*$', s) and re.sub(r'\W', '', s).lower() not in SHORT_OK: return True
        bare = re.sub(r"'\w*", '', s).lower()                                         # drop contractions
        if re.search(r'\b[b-hj-np-z]\b', bare) and not re.search(r"\b[A-Za-z]\.", s): return True   # lone letters (not a/i/o)
    return False


# ------------------------------------------------------------------ drift + mapping
def fit_drift(cues, env):
    sp = speech_activity(env)
    sub = np.zeros(len(sp), np.float32)
    for a, b, _ in cues:
        sub[int(a * 10):int(b * 10)] = 1
    W, pts = 2400, []
    for s in range(0, len(sp) - W - 100, 300):
        lag, c = window_lag(sub, sp, s, W, 80)
        if lag is not None and c > 0.25:
            pts.append(((s + W / 2) / 10.0, lag / 10.0))
    if len(pts) < 15:
        return None, len(pts), None
    p = np.array(pts); w = np.ones(len(p), bool)
    for _ in range(8):
        co = np.polyfit(p[w, 0], p[w, 1], 3); res = p[:, 1] - np.polyval(co, p[:, 0]); w = np.abs(res) < 0.45
    return co, int(w.sum()), float(res[w].std())


def step_offsets(pts, cues, tol=0.25, min_pts=3):
    """Subtitles authored for another cut are off in STEPS, each at a song or the interval (example subtitles: 0, -1.3,
    -1.9, -2.7, +1.5, +0.8, +0.4, -0.3, 0 s): a smooth curve misses them by up to 3 s. pts: [(window centre s, lag s)]
    of confident windows. -> [(from_s, offset_s)] with each step placed in the longest gap between cues where the
    lag changes (the song / interval: no dialogue), or None when fewer than two windows agree."""
    if len(pts) < min_pts:
        return None
    t = np.array([p[0] for p in pts]); lag = np.array([p[1] for p in pts])
    med = np.array([np.median(lag[max(0, i - 2):i + 3]) for i in range(len(lag))])
    groups = []                                                   # runs of windows that agree on one offset
    for i in range(len(t)):
        if groups and abs(med[i] - np.median(lag[groups[-1]])) < tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    groups = [g for g in groups if len(g) >= min_pts]
    if not groups:
        return None
    merged = [groups[0]]                                          # an outlier run between two equal ones: one run
    for g in groups[1:]:
        if abs(np.median(lag[g]) - np.median(lag[merged[-1]])) < tol: merged[-1] += g
        else: merged.append(g)
    edges = sorted((a[1], b[0]) for a, b in zip(cues, cues[1:]))
    out = [(0.0, float(np.median(lag[merged[0]])))]
    for g0, g1 in zip(merged, merged[1:]):
        lo, hi = t[g0[-1]] - 60, t[g1[0]] + 60                    # windows are 240 s wide: the step is near here
        gaps = [(b - a, (a + b) / 2) for a, b in edges if lo <= (a + b) / 2 <= hi]
        at = max(gaps)[1] if gaps else (t[g0[-1]] + t[g1[0]]) / 2
        out.append((float(at), float(np.median(lag[g1]))))
    return out


def fit_steps(cues, env):
    sp = speech_activity(env)
    sub = np.zeros(len(sp), np.float32)
    for a, b, _ in cues:
        sub[int(a * 10):int(b * 10)] = 1
    W, pts = 2400, []
    for s in range(0, len(sp) - W - 100, 300):
        lag, c = window_lag(sub, sp, s, W, 80)
        if lag is not None and c > 0.2:
            pts.append(((s + W / 2) / 10.0, lag / 10.0))
    return step_offsets(pts, cues), pts


def offset_at(steps, x):
    return next(o for s, o in reversed(steps) if x >= s) if x >= steps[0][0] else steps[0][1]


def map_to_output(cues, segs, fa, vstart=0.0):
    out = []
    for a, b, t in cues:
        fa0, fb0 = (a - vstart) * fa, (b - vstart) * fa        # file clock -> audio-source frame position
        for o0, o1, a0 in segs:
            if a0 <= fa0 < a0 + (o1 - o0):
                end = min(fb0, a0 + (o1 - o0))
                out.append([float((Fraction(fa0) - a0 + o0) / FILM), float((Fraction(end) - a0 + o0) / FILM), t]); break
    out.sort()
    for x, y in zip(out, out[1:]):
        if x[1] > y[0] - 0.02: x[1] = max(x[0] + 0.3, y[0] - 0.02)
    return out


def run(prj):
    prj.need('timeline')
    if not prj.cfg['subtitles']['enabled']:
        log('subtitles disabled'); prj.mark('subs', cues=0); return
    pr = json.load(open(prj.w('probe.json'))); A = pr['audio']; V = pr['video']
    tl = json.load(open(prj.w('timeline.json')))
    want = prj.cfg['movie']['subtitle_language']
    ext = next((os.path.join(prj.root, f) for f in os.listdir(prj.root) if f.lower().endswith('.srt') and 'input' in f.lower()), None)
    from_video = False
    if ext:
        log(f'using external subtitle {ext} (audio-source timing)'); cues = read_srt(open(ext, encoding='utf-8-sig', errors='replace').read()); kind = 'srt-file'
    else:
        cand = [s for s in A['subs'] if s['codec'] in ('subrip', 'ass', 'ssa', 'webvtt', 'mov_text', 'dvd_subtitle')]
        cand.sort(key=lambda s: (s['language'] != want, s['codec'] == 'dvd_subtitle'))
        if cand:
            s = cand[0]; kind = s['codec']
            if kind == 'dvd_subtitle':
                cues = dvd_cues(prj, A, s['sindex'])
            else:
                r = subprocess.run(['ffmpeg', '-v', 'error', '-i', A['path'], '-map', f'0:s:{s["sindex"]}', '-f', 'srt', '-'], capture_output=True)
                cues = read_srt(r.stdout.decode('utf-8', 'replace'))
        else:
            vcand = [s for s in V.get('subs', []) if s['codec'] in ('subrip', 'ass', 'ssa', 'webvtt', 'mov_text', 'dvd_subtitle')]
            vcand.sort(key=lambda s: (s['language'] != want, s['codec'] == 'dvd_subtitle'))
            if vcand:
                s = vcand[0]; kind = f"{s['codec']} (video-source)"; from_video = True
                if s['codec'] == 'dvd_subtitle':
                    cues = dvd_cues(prj, V, s['sindex'])
                else:
                    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', V['path'], '-map', f'0:s:{s["sindex"]}', '-f', 'srt', '-'], capture_output=True)
                    cues = read_srt(r.stdout.decode('utf-8', 'replace'))
            else:
                log('no usable subtitle track in audio or video sources; put an "*input*.srt" in the project folder to use one')
                prj.mark('subs', cues=0); return
    if from_video:
        al = np.load(prj.w('align.npz'))
        o = al['o']; valid = al['valid']; NV = len(o); fv = float(native_rate(V))
        vstart_v = first_pts(V['path'], 'v:0')
        a_cues = []
        for start, end, text in cues:
            if start < 15.0 and 'CBFC' in text: continue
            v0 = int(round((start - vstart_v) * fv))
            v1 = int(round((end - vstart_v) * fv))
            if v0 < 0 or v0 >= NV or not valid[v0]: continue
            v1 = min(max(v1, v0), NV - 1)
            a0 = v0 + int(o[v0])
            a1 = max(a0, v1 + int(o[v1]))
            a_cues.append([a0 / float(native_rate(A)), a1 / float(native_rate(A)), text])
        out = map_to_output(a_cues, tl['segments'], float(native_rate(A)), 0.0)
        drift = None; nwin = len(out); sd = 0.0
    else:
        if kind == 'dvd_subtitle':
            for c in cues: c[2] = '\n'.join(x for x in (clean_line(l) for l in c[2].split('\n')) if x)
            cues = [c for c in cues if re.search(r'[A-Za-z0-9]', c[2])]
        trk = max(A['audio'], key=lambda a: (a['channels'], a['bitrate'] or 0))
        log('measuring subtitle drift against the dialogue...')
        env = speech_envelope(A['path'], trk['aindex'], trk['channels'])
        co, nwin, sd = fit_drift(cues, env)
        drift = None
        steps, pts = fit_steps(cues, env)
        if steps and pts:
            pt = np.array(pts)
            r_step = float(np.median(np.abs(pt[:, 1] - [offset_at(steps, x) for x in pt[:, 0]])))
            r_poly = float(np.median(np.abs(pt[:, 1] - np.polyval(co, pt[:, 0])))) if co is not None else 9e9
            if r_step < 0.7 * r_poly and max(abs(o) for _, o in steps) > 0.12:
                for c in cues:
                    L = offset_at(steps, c[0]); c[0] += L; c[1] += L
                log('subtitle offset in steps (another cut\'s timing): ' +
                    ', '.join(f'{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d} {o:+.1f} s' for s, o in steps))
                drift = (min(o for _, o in steps), max(o for _, o in steps)); nwin = len(pts); sd = r_step
                co = None
        if co is not None:
            tmax = max(c[1] for c in cues)
            vals = [float(np.polyval(co, t)) for t in np.linspace(0, tmax, 50)]
            drift = (min(vals), max(vals))
            if max(abs(v) for v in vals) > 0.12 and sd < 0.3:
                for c in cues:
                    L = float(np.polyval(co, c[0])); c[0] += L; c[1] += L
            else:
                drift = None
        out = map_to_output(cues, tl['segments'], float(native_rate(A)), first_pts(A['path'], 'v:0'))
    out = tidy_cues(out)
    u1, o20 = reading_stats(out)
    write_srt(prj.w('subs_draft.srt'), out)
    pf = prj.cfg['subtitles']['proofread']
    rows = [(n, c) for n, c in enumerate(out, 1) if pf == 'all' or (pf == 'flagged' and (kind.startswith('dvd_subtitle')) and suspicious(c[2]))]
    with open(prj.r('subs_review.tsv'), 'w', encoding='utf-8') as f:
        f.write('# n<TAB>time<TAB>text (lines joined with " / "). Copy lines that need fixing into work/subs_fixes.tsv as n<TAB>corrected text.\n')
        for n, c in rows: f.write(f'{n}\t{hms(c[0])}\t{" / ".join(c[2].split(chr(10)))}\n')
    msg = (f'subtitle source: {kind}; {len(out)} cues on the output timeline; '
           + (f'drift corrected: {drift[0]:+.2f}..{drift[1]:+.2f} s ({nwin} windows, fit sd {sd:.2f})' if drift else
              f'no drift correction needed ({nwin} windows)')
           + f'; reading speed: {u1} under 1 s, {o20} over 20 chars/s; {len(rows)} cues to review in reports/subs_review.tsv')
    with open(prj.r('subs.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Subtitles\n\n- ' + msg + '\n')
    prj.mark('subs', cues=len(out), review=len(rows), drift=drift, under_1s=u1, over_20cps=o20)
    log(msg)


def apply_fixes(prj):
    prj.need('subs')
    cues = read_srt(open(prj.w('subs_draft.srt'), encoding='utf-8-sig').read())
    fx = prj.w('subs_fixes.tsv'); n_fix = 0
    if os.path.exists(fx):
        for l in open(fx, encoding='utf-8-sig'):
            if not l.strip() or l.startswith('#'): continue
            parts = l.rstrip('\n').split('\t')
            n, t = int(parts[0]), parts[-1]
            if 1 <= n <= len(cues):
                if t.strip().upper() == 'DELETE': cues[n - 1][2] = ''
                else: cues[n - 1][2] = '\n'.join(x.strip() for x in t.split(' / ')); n_fix += 1
    cues = [c for c in cues if c[2]]
    write_srt(prj.w('subs_final.srt'), cues)
    prj.mark('subs_apply', fixes=n_fix, cues=len(cues))
    log(f'applied {n_fix} fixes -> work/subs_final.srt ({len(cues)} cues)')
