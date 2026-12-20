"""ONE place that decides the final file name, source tag and cover art, for every pipeline (full, make, audio-only)."""
import json, os, re, subprocess

# release tags worth keeping in the name (the user keeps several releases of the same film)
# unambiguous service tags can appear anywhere; common English words/short tags only match in release-metadata context
# (after a year/resolution token or adjacent to WEB-DL/WEBRip/BluRay/HDTV/DVD) so titles like "Sample Max" or "Let It Go"
# are never mis-tagged as MAX or IT.
SERVICES_EXACT = {'AMZN', 'NF', 'DSNP', 'ZEE5', 'JC', 'SUNNXT', 'SONYLIV', 'SLIV', 'MX', 'ETV', 'HOTSTAR',
                  'JIOHOTSTAR', 'JHS', 'SMTF', 'ATVP', 'HULU', 'HMAX', 'GOLDMINES', 'GOLDMINE'}
SERVICES_CONTEXT = {'AHA', 'HS', 'WAVE', 'MG', 'YT', 'APPLE', 'MAX', 'IT'}
SERVICES = list(SERVICES_EXACT | SERVICES_CONTEXT)
KINDS = [('WEB-DL', r'web[-. ]?dl'), ('WEBRip', r'web[-. ]?rip'), ('BluRay', r'blu[-. ]?ray|bdrip|brrip|bdremux'),
         ('HDTV', r'hdtv'), ('DVD', r'dvd')]
ALIAS = {'AMAZON': 'AMZN', 'NETFLIX': 'NF', 'DISNEY': 'DSNP', 'JIOHOTSTAR': 'JHS', 'JIOCINEMA': 'JC'}
_META_ANCHOR = re.compile(r'^(?:19\d{2}|20\d{2}|2160P|1440P|1080P|720P|576P|480P|4K|UHD|WEB|WEBDL|WEBRIP|BLURAY|BDRIP|BRRIP|HDTV|DVD)$')


def source_tag(path, override=''):
    """'AMZN WEB-DL' / 'NF WEB-DL' / 'BluRay' ... read from the VIDEO source's file name; '' if unknown."""
    if override:
        return override.strip()
    base = os.path.splitext(os.path.basename(path or ''))[0]
    toks = [t.upper() for t in re.split(r'[^A-Za-z0-9]+', base) if t]
    kind = next((k for k, rx in KINDS if re.search(rx, base, re.I)), '')
    # unambiguous services win anywhere; ambiguous English words only count after a year/res/format token AND when a release kind or resolution is present
    svc = next((ALIAS.get(t, t) for t in toks if t in SERVICES_EXACT or t in ALIAS), '')
    if not svc:
        anchor = next((i for i, t in enumerate(toks) if _META_ANCHOR.match(t)), None)
        if anchor is not None:
            tail = toks[anchor + 1:]
            svc = next((t for t in tail if t in SERVICES_CONTEXT), '')
    return ' '.join(x for x in (svc, kind) if x)


def safe(s):
    return re.sub(r'[<>:"/\\|?*]', '', s).strip()


def final_name(title, year, res, src_tag, audio_label, extra='', esub=False, suffix=''):
    """{title} ({year}) [{res} {src_tag}{ extra}] [{audio_label}] [ESub]{suffix}  (no extension)."""
    name = f'{title} ({year})' if year else (title or 'movie')
    first = ' '.join(x for x in (res, src_tag, extra) if x)
    s = f'{name} [{first}] [{audio_label}]' + (' [ESub]' if esub else '') + suffix
    return safe(s)


def cover_for(project_root, cfg_file, video_for_frame, work_dir, keep_source=False):
    """cover.jpg/png/poster.* in the project folder -> else (keep_source) None = keep the video source's own image
    attachments -> else a frame grab at 30 %. Never downloads anything."""
    if cfg_file and os.path.exists(os.path.join(project_root, cfg_file)):
        return os.path.join(project_root, cfg_file)
    for n in ('cover.jpg', 'cover.jpeg', 'cover.png', 'poster.jpg', 'poster.png'):
        if os.path.exists(os.path.join(project_root, n)):
            return os.path.join(project_root, n)
    if keep_source:
        return None
    out = os.path.join(work_dir, 'cover_frame.jpg')
    try:
        dur = float(json.loads(subprocess.run(['ffprobe', '-v', 'error', '-of', 'json', '-show_format', video_for_frame],
                                              capture_output=True).stdout)['format']['duration'])
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', str(dur * 0.3), '-i', video_for_frame, '-frames:v', '1',
                        '-vf', 'scale=1000:-2', '-q:v', '3', out], capture_output=True)
    except Exception:
        return None
    return out if os.path.exists(out) else None


def attach_args(cov, first_index=0):
    """ffmpeg arguments attaching `cov` (+ small_cover next to it) as cover.<ext>."""
    if not cov:
        return []
    ext = os.path.splitext(cov)[1].lower(); mime = 'image/png' if ext == '.png' else 'image/jpeg'
    a = ['-attach', cov, f'-metadata:s:t:{first_index}', f'mimetype={mime}', f'-metadata:s:t:{first_index}', f'filename=cover{ext}']
    small = os.path.join(os.path.dirname(cov), 'small_cover' + ext)
    if os.path.exists(small):
        a += ['-attach', small, f'-metadata:s:t:{first_index + 1}', f'mimetype={mime}',
              f'-metadata:s:t:{first_index + 1}', f'filename=small_cover{ext}']
    return a
