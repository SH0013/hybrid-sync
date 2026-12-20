"""Every doubt answered BEFORE any long job, and the output standard checked before delivery.

A brief is one TOML file per film: <video folder>\\hybridsync_work\\briefs\\<video name>.toml . `brief --video V --audio A`
probes every source (cheap: ffprobe only) and writes the questions with the probed facts beside them. make, run,
cadence-repair and mask --render refuse to start until every field is answered and the user has confirmed it, listing
ALL open questions at once so they are asked in one go (a long run that starts on a wrong guess wastes days).

output_standard() is part of deliver-check: one constant frame rate (no repeated/dropped/irregular frame timestamps),
at the brief's rate; subtitles and chapters present unless the brief records that the user accepted none.
"""
import json, os, re, subprocess
from fractions import Fraction
from . import workroot

try:
    import tomllib
except ImportError:                                        # Python < 3.11
    import tomli as tomllib

OUTPUT_FIELDS = [
    ('fps', 'the ONE output frame rate, e.g. "23.976", "24" or "25" (every piece is conformed to it)'),
    ('grade', '"keep" = the grade of the video that makes up most of the film, as it is; anything else only if the user asked'),
    ('picture', 'crop / aspect / resolution, e.g. "keep 1920x800 active area"'),
    ('default_language', 'the film\'s original language, ISO 639-2 (tel, tam, hin...): its track is the default'),
    ('keep_video_audio', '"yes" / "no": keep the picture release\'s own audio'),
    ('fill_other_language', '"yes" / "no": fill a dub\'s gaps with another language'),
    ('subtitles', 'where they come from (source + track), or "none - user accepted"'),
    ('chapters', 'where they come from, or "none - user accepted"'),
    ('logo_mask', '"none", or which logo/box is masked and from which clean release'),
    ('size', 'e.g. "no bigger than the source", or a target bitrate'),
]
SOURCE_ROLES = ('picture', 'audio', 'fill', 'subs', 'grade-reference', 'unused')
NO_PICTURE_ROLES = ('audio', 'subs', 'unused')            # the source's picture never reaches the output
JOBS = ('audio-only', 're-encode')
# job = "audio-only": the picture source is stream-copied (no re-encode), so these are decided by it, not asked
COPY_FIELDS = ('fps', 'grade', 'picture', 'logo_mask', 'size')
NA_FPS = 'n/a (picture not used)'


def job_of(b):
    """'audio-only', 're-encode' or '' (not answered). Anything else non-empty counts as a re-encode (asks more)."""
    j = str((b or {}).get('job', '')).strip().lower().replace(' ', '-').replace('_', '-')
    return j if j in JOBS or not j else 're-encode'


def _probed_fps(f):
    """'23.976' / '25' from a probe() dict's video text, or ''."""
    m = re.search(r'r_frame_rate (\d+(?:/\d+)?)', str(f.get('video', '')))
    x = parse_fps(m.group(1)) if m else None
    return '' if x is None else f'{float(x):.3f}'.rstrip('0').rstrip('.')


def brief_path(video, create=False):
    d = os.path.join(os.path.dirname(os.path.abspath(video)), workroot.WORK_NAME, 'briefs')   # a lookup creates nothing
    if create:
        d = workroot.sub(video, 'briefs')
    return os.path.join(d, os.path.splitext(os.path.basename(video))[0] + '.toml')


def _q(s):
    return json.dumps(str(s), ensure_ascii=False)          # a JSON string is a valid TOML basic string


def probe(path):
    """Cheap facts for the brief: frame rates, size, audio languages, subtitle and chapter counts."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_chapters', '-of', 'json', path],
                       capture_output=True, text=True)
    try:
        j = json.loads(r.stdout or '{}')
    except ValueError:
        j = {}
    st = j.get('streams') or []
    v = next((s for s in st if s.get('codec_type') == 'video' and not (s.get('disposition') or {}).get('attached_pic')), None)
    aud = [f'{(s.get("tags") or {}).get("language", "und")} {s.get("codec_name")} {s.get("channels")}ch'
           for s in st if s.get('codec_type') == 'audio']
    return {'video': (f'{v.get("width")}x{v.get("height")}, r_frame_rate {v.get("r_frame_rate")}, '
                      f'avg_frame_rate {v.get("avg_frame_rate")}') if v else 'no video',
            'audio': aud, 'subs': sum(1 for s in st if s.get('codec_type') == 'subtitle'),
            'chapters': len(j.get('chapters') or [])}


def _scan(path):
    from . import sourcescan
    return sourcescan.scan(path)


def write_template(video, others=(), probe_fn=probe, scan_fn=_scan, roles=None, job=''):
    """roles: optional {path: role} for the other sources when already known; job: 'audio-only' / 're-encode' if known.
    A source whose role is audio/subs/unused is not scanned and its fps is not asked (its picture is not used)."""
    p = brief_path(video, create=True)
    if os.path.exists(p):
        return p, False
    job = job_of({'job': job})
    L = [f'# hybrid-sync brief for {os.path.basename(video)}',
         '# Ask the user EVERY open question here in ONE go, BEFORE any long job; write the answers in. "" = not answered.',
         '# make / run / cadence-repair / mask --render refuse to start until all are answered and confirmed_by_user = true.',
         '# Probed facts are in the comments. Measure the TRUE frame rate of each picture source (cadence, music tuning):',
         '# DVDs are normally 23.976 but some are 25 (PAL). Sources with role audio/subs/unused need no frame rate.', '',
         'confirmed_by_user = false   # true ONLY after the user has answered or approved every field below',
         f'job = {_q(job)}   # "audio-only" = picture stream-copied, no re-encode (output fps/grade/picture/logo_mask/size '
         'are then not asked); "re-encode" = the picture is rebuilt', '']
    scans, pic_fps = [], ''
    roles = {os.path.abspath(k): v for k, v in (roles or {}).items()}
    for i, src in enumerate([video] + [o for o in others if o]):
        f = probe_fn(src)
        role = 'picture' if i == 0 else str(roles.get(os.path.abspath(src), '')).strip()
        no_pic = role in NO_PICTURE_ROLES
        if i == 0:
            pic_fps = _probed_fps(f)
        L += ['[[source]]', f'path = {_q(os.path.abspath(src))}',
              f'role = {_q(role)}   # one of: {", ".join(SOURCE_ROLES)}',
              f'# probed: {f["video"]}', f'# probed audio: {", ".join(f["audio"]) or "none"}; subtitle tracks {f["subs"]}; chapters {f["chapters"]}',
              f'fps_verified = {_q(NA_FPS)}' if no_pic else
              'fps_verified = ""   # the TRUE rate after checking, e.g. "23.976" or "25 (PAL speed-up of 24)"; not asked if role is audio/subs/unused']
        if f['video'] != 'no video' and not no_pic:
            print(f'scanning {os.path.basename(src)} across the whole film (interlacing, dropped/repeated frames)...', flush=True)
            s = scan_fn(src)
            scans.append((src, s))
            L += [f'# scan: {s["lines"][0] if s["lines"] else ""}', 'scanned = true',
                  'scan_issues = [' + ', '.join(_q(x) for x in s['issues']) + ']',
                  f'scan_plan = ""   # {"how each issue above is handled (ask the user); see the scan report" if s["issues"] else "no issues found: leave empty"}']
        L.append('')
    L += ['[output]']
    copied = {'fps': f'{pic_fps} (stream copy)' if pic_fps else '', 'grade': 'keep', 'picture': 'keep: stream copy',
              'logo_mask': 'none', 'size': 'same as source (no re-encode)'}
    for k, help_ in OUTPUT_FIELDS:
        v = copied.get(k, '') if job == 'audio-only' else ''
        L.append(f'{k} = {_q(v)}   # {help_}' + ('; not asked for job = "audio-only"' if k in COPY_FIELDS else ''))
    L += ['notes = ""   # anything else the user said', '']
    with open(p, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    if scans:
        with open(p[:-5] + '.scan.txt', 'w', encoding='utf-8') as fh:
            for src, s in scans:
                fh.write(f'== {src}\n' + '\n'.join(['ISSUE: ' + x for x in s['issues']] + s['lines']) + '\n\n')
    return p, True


def load(video):
    p = brief_path(video)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8-sig') as fh:
        try:
            return tomllib.loads(fh.read())
        except tomllib.TOMLDecodeError as e:
            raise SystemExit(f'brief {p} has a syntax error: {e}')


def parse_fps(s):
    """'23.976' / '24000/1001' / '25 (PAL ...)' -> Fraction, or None."""
    tok = str(s or '').strip().split(' ')[0].split('(')[0]
    try:
        x = Fraction(tok) if '/' in tok else Fraction(tok).limit_denominator(1001)
    except (ValueError, ZeroDivisionError):
        return None
    for exact in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001)):
        if abs(float(x) - float(exact)) < 0.002:
            return exact
    return x if x > 0 else None


def open_questions(b):
    """Every unanswered item, as text; [] means the brief is complete."""
    if b is None:
        return ['there is no brief yet']
    out = []
    srcs = b.get('source') or []
    if not srcs:
        out.append('no [[source]] entries')
    for s in srcs:
        name = os.path.basename(str(s.get('path', '?')))
        role = str(s.get('role', '')).strip()
        if role not in SOURCE_ROLES:
            out.append(f'source {name}: role ({"/".join(SOURCE_ROLES)})')
        if role in NO_PICTURE_ROLES:
            continue                                       # its picture never reaches the output: no rate, no scan plan
        if not str(s.get('fps_verified', '')).strip():
            out.append(f'source {name}: fps_verified (its true frame rate, measured)')
        if s.get('scan_issues') and not str(s.get('scan_plan', '')).strip():
            out.append(f'source {name}: scan_plan - the scan found: ' + ' | '.join(s['scan_issues']))
    job = job_of(b)
    if not job:
        out.append('job: "audio-only" (picture stream-copied, no re-encode) or "re-encode"')
    o = b.get('output') or {}
    for k, help_ in OUTPUT_FIELDS:
        if job == 'audio-only' and k in COPY_FIELDS:
            continue                                       # decided by the stream-copied picture
        if not str(o.get(k, '')).strip():
            out.append(f'output.{k}: {help_}')
    if str(o.get('fps', '')).strip() and parse_fps(o.get('fps')) is None:
        out.append(f'output.fps: "{o.get("fps")}" is not a frame rate')
    if not out and b.get('confirmed_by_user') is not True:
        out.append('confirmed_by_user: show the user the answers and set it to true only after they approve')
    return out


def require(video, what):
    """Refuse a long job until the brief is complete; list every open question at once."""
    if not video:
        raise SystemExit(f'{what}: cannot find the picture source to look up its brief')
    qs = open_questions(load(video))
    if not qs:
        return
    p = brief_path(video)
    hint = (f'\nCreate it (probes every source): python -m hybridsync brief --video "{video}" --audio <each other source>'
            if not os.path.exists(p) else f'\nBrief: {p}')
    raise SystemExit(f'{what} refused: answer every open question BEFORE a long job, asking the user all of them in '
                     f'one go:\n  - ' + '\n  - '.join(qs) + hint)


def find_for(final, video=None):
    """The brief that governs a final file: the --video one, else the only brief in the file's work folder."""
    if video:
        return load(video), brief_path(video)
    d = os.path.join(os.path.dirname(os.path.abspath(final)), workroot.WORK_NAME, 'briefs')
    found = sorted(os.path.join(d, n) for n in os.listdir(d) if n.endswith('.toml')) if os.path.isdir(d) else []
    if len(found) == 1:
        with open(found[0], encoding='utf-8-sig') as fh:
            return tomllib.loads(fh.read()), found[0]
    if len(found) > 1:
        raise SystemExit(f'deliver-check: several briefs in {d}; pass --video <picture source> to pick the film')
    return None, None


# ------------------------------------------------------------------ output standard (deliver-check)
STEP_TOL = 0.0015      # s: Matroska stores ms timestamps (up to 1 ms rounding); a 25 fps frame in 23.976 is 1.7 ms off
RATE_WIN, RATE_TOL = 240, 0.0005   # ~10 s windows: 24.000 inside 23.976 is 0.1 % off, ms rounding < 0.01 %


def frame_steps(pts, nominal):
    """Irregular frame timestamps against the nominal frame duration: (time, step) for repeats, drops and other-rate
    frames, plus (time, window rate) for stretches that run at a slightly different rate (24.000 in 23.976)."""
    t = sorted(pts)
    bad = [(t[i], t[i + 1] - t[i]) for i in range(len(t) - 1) if abs((t[i + 1] - t[i]) - nominal) > STEP_TOL]
    i = 0
    while i + RATE_WIN < len(t):
        step = (t[i + RATE_WIN] - t[i]) / RATE_WIN
        if abs(step - nominal) > RATE_TOL * nominal:
            bad.append((t[i], step)); i += RATE_WIN
        else:
            i += RATE_WIN // 2
    return sorted(bad)


def _video_facts(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate,avg_frame_rate',
                        '-of', 'json', path], capture_output=True, text=True)
    s = (json.loads(r.stdout or '{}').get('streams') or [{}])[0]
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    pts = [float(x) for x in r.stdout.split() if x.strip() not in ('', 'N/A')]
    c = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-show_chapters', '-of', 'json', path],
                       capture_output=True, text=True)
    j = json.loads(c.stdout or '{}')
    subs = sum(1 for x in (j.get('streams') or []) if x.get('codec_type') == 'subtitle')
    return s, pts, subs, len(j.get('chapters') or [])


def video_md5(path):
    """MD5 of the first video stream's packet data (stream copy: the pictures, not the container), None if unreadable."""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', '0:v:0', '-c', 'copy', '-f', 'streamhash',
                        '-hash', 'md5', '-'], capture_output=True, text=True)
    m = re.search(r'MD5=([0-9a-f]{32})', r.stdout or '')
    return m.group(1) if r.returncode == 0 and m else None


def picture_source(b):
    """The brief's picture source path, or None."""
    for s in (b or {}).get('source') or []:
        if str(s.get('role', '')).strip().lower() == 'picture' and s.get('path'):
            return s['path']
    return None


def picture_copy_of(final, source, md5_fn=video_md5):
    """The video MD5 when `final`'s picture is a bit-identical stream copy of `source`'s, else None. Then the picture is
    not ours: checks of it report only what differs from the source (example: the WEB's own flash cuts and a 51 ms
    timestamp step failed a file whose picture we never touched)."""
    if not source or not os.path.exists(source) or not os.path.exists(final):
        return None
    h = md5_fn(final)
    return h if h and h == md5_fn(source) else None


def _in_source(t, d, src_bad, off):
    return any(abs(st + off - t) <= 0.002 and abs(sd - d) <= STEP_TOL for st, sd in src_bad)


def output_standard(final, b, facts_fn=_video_facts, src_pts=None):
    """(ok, lines). One constant frame rate at the brief's rate; subtitles and chapters unless the user accepted none.
    src_pts: the picture source's frame timestamps when the final's picture is a bit-identical stream copy of it:
    irregular steps the source has at the same place are listed, not failed (they are the source's, not ours)."""
    s, pts, n_subs, n_chap = facts_fn(final)
    o = (b or {}).get('output') or {}
    lines, ok = [], True
    target = parse_fps(o.get('fps')) if b else None
    rf = parse_fps(s.get('r_frame_rate'))
    if target is None:
        target = rf
        lines.append('note: job = "audio-only": the output rate is the stream-copied picture\'s own'
                     if b and job_of(b) == 'audio-only' else
                     'note: no brief for this file; the output standard is checked with strict defaults')
    if target is None:
        return False, lines + ['FAIL: cannot read the video frame rate']
    if rf is not None and abs(float(rf) - float(target)) > 0.001 * float(target):
        ok = False; lines.append(f'FAIL: video stream rate {s.get("r_frame_rate")} is not the brief\'s output rate {o.get("fps")}')
    if len(pts) < 2:
        ok = False; lines.append('FAIL: could not read the video frame timestamps')
    else:
        bad = frame_steps(pts, 1.0 / float(target))
        inherited = []
        if src_pts and len(src_pts) >= 2 and bad:
            src_bad = frame_steps(src_pts, 1.0 / float(target)); off = min(pts) - min(src_pts)
            inherited = [x for x in bad if _in_source(x[0], x[1], src_bad, off)]
            bad = [x for x in bad if x not in inherited]
        lines.append(f'{len(pts)} frame timestamps checked at {float(target):.3f} fps: {len(bad)} irregular steps'
                     + (f' (+{len(inherited)} the picture source has too: not counted)' if inherited else ''))
        for t, d in inherited[:20]:
            lines.append(f'  source: frame step of {d * 1000:.1f} ms at {t:.3f} s is in the untouched picture source too')
        for t, d in bad[:20]:
            lines.append(f'  FAIL frame step of {d * 1000:.1f} ms at {t:.3f} s (judder/stutter: repeated, dropped or mixed-rate frames)')
        if bad: ok = False
    if n_subs == 0 and not str(o.get('subtitles', '')).strip().lower().startswith('none'):
        ok = False; lines.append('FAIL: no subtitle track (the brief does not record that the user accepted none)')
    if n_chap == 0 and not str(o.get('chapters', '')).strip().lower().startswith('none'):
        ok = False; lines.append('FAIL: no chapters (the brief does not record that the user accepted none)')
    lines.append(f'subtitle tracks {n_subs}, chapters {n_chap}')
    return ok, lines
