"""retag: metadata-only edits of a finished file - audio track order, default track, track titles/languages, dropping a
track, a new name - as ONE stream copy, proven packet-identical stream by stream, keeping its QA verdicts.

Example: "put the Tamil tracks first" went through a pipeline code change, a full make re-mux and a 15-minute audio QA
decode of all four tracks, for a change that touches no sample. Nothing here decodes: the proof that only metadata
changed is the packet MD5 of every kept stream (one read of each file), and the audio QA / frame-scan PASS of the input
then holds for the output's bytes too (ledger.carry_verdicts), so deliver-check passes without a re-run.

  python -m hybridsync retag --file F [--order 3,4,1,2] [--default 1] [--drop 5] [--title-a 2="Tamil DD+ 5.1"]
                             [--lang-a 2=tam] [--out NAME]
Audio numbers are 1-based: --order and --drop use the input's numbering; --default, --title-a and --lang-a the output's.
"""
import json, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor


def probe_streams(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=index,codec_type,codec_name:stream_tags=language,title'
                        ':stream_disposition=default,attached_pic', '-of', 'json', path], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f'retag: cannot read {path}: {r.stderr.strip()[:300]}')
    return json.loads(r.stdout or '{}').get('streams') or []


def _side(s):
    """Attachments and cover art (an MKV cover reads back as a video stream with attached_pic): not part of the A/V
    stream order; the muxer may move them to the end."""
    return s.get('codec_type') == 'attachment' or (s.get('disposition') or {}).get('attached_pic') == 1


def stream_hashes(path):
    """{stream index: packet MD5} for every stream except attachments (fonts/cover files), from ONE read of the file."""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', '0', '-map', '-0:t?', '-c', 'copy',
                       '-f', 'streamhash', '-hash', 'md5', '-'], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f'retag: cannot hash {path}: {r.stderr.strip()[:300]}')
    out = {}
    for line in r.stdout.split():
        m = re.match(r'(\d+),\w+,MD5=([0-9a-f]{32})', line)
        if m: out[int(m.group(1))] = m.group(2)
    return out


def _nums(spec, what):
    try:
        return [int(x) for x in str(spec).replace(' ', '').split(',') if x]
    except ValueError:
        raise SystemExit(f'retag: {what} "{spec}" is not a list of track numbers like 3,4,1,2')


def _pairs(items, what):
    out = {}
    for it in items or []:
        k, sep, v = str(it).partition('=')
        if not sep or not k.strip().isdigit(): raise SystemExit(f'retag: {what} "{it}" must be N=value (N = output audio number)')
        out[int(k)] = v.strip().strip('"')
    return out


def plan(streams, order=None, drop=None, default=None, titles=None, langs=None):
    """(input stream index per output stream, audio input numbers in output order, ffmpeg output options).
    Non-audio streams keep their place and order; the audio block sits where the first audio stream was."""
    audio = [s['index'] for s in streams if s.get('codec_type') == 'audio']
    n = len(audio)
    drop = drop or []
    if any(not 1 <= d <= n for d in drop): raise SystemExit(f'retag: --drop {drop}: the file has audio 1..{n}')
    keep = [k for k in range(1, n + 1) if k not in drop]
    if order:
        if sorted(order) != sorted(keep):
            raise SystemExit(f'retag: --order {",".join(map(str, order))} must list every kept audio track once: '
                             f'{",".join(map(str, keep))}')
        keep = list(order)
    if not keep: raise SystemExit('retag: that would leave no audio track')
    m = len(keep)
    for what, d in (('--title-a', titles or {}), ('--lang-a', langs or {})):
        if any(not 1 <= k <= m for k in d): raise SystemExit(f'retag: {what}: the output has audio 1..{m}')
    if default is not None and not 1 <= default <= m: raise SystemExit(f'retag: --default {default}: the output has audio 1..{m}')
    src, placed = [], False
    for s in streams:
        if s.get('codec_type') == 'audio':
            if not placed: src += [audio[k - 1] for k in keep]; placed = True
            continue
        if _side(s): continue                                              # cover/fonts: mapped last, compared as a set
        src.append(s['index'])
    opts = []
    if default is not None:
        for i in range(m): opts += [f'-disposition:a:{i}', 'default' if i == default - 1 else '0']
    for k, t in (titles or {}).items(): opts += [f'-metadata:s:a:{k - 1}', f'title={t}']
    for k, l in (langs or {}).items(): opts += [f'-metadata:s:a:{k - 1}', f'language={l}']
    return src, keep, opts


def out_path(path, out):
    if not out: return os.path.splitext(path)[0] + ' [retag].mkv'
    if not os.path.dirname(out): out = os.path.join(os.path.dirname(os.path.abspath(path)), out)
    return out if out.lower().endswith('.mkv') else out + '.mkv'


def run(path, out=None, order=None, drop=None, default=None, titles=None, langs=None, log=print):
    from . import ledger
    path = os.path.abspath(path)
    if not os.path.exists(path): raise SystemExit(f'retag: file not found: {path}')
    dst = out_path(path, out)
    if os.path.abspath(dst) == path: raise SystemExit('retag: --out must differ from the input (the input is kept)')
    if os.path.exists(dst): raise SystemExit(f'retag: {dst} already exists: pick another --out or move it first')
    streams = probe_streams(path)
    src, keep, opts = plan(streams, _nums(order, '--order') if order else None, _nums(drop, '--drop') if drop else None,
                           int(default) if default else None, _pairs(titles, '--title-a'), _pairs(langs, '--lang-a'))
    pics = [s['index'] for s in streams if _side(s) and s.get('codec_type') != 'attachment']
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', path] + sum((['-map', f'0:{i}'] for i in src + pics), []) + \
          ['-map', '0:t?', '-c', 'copy', '-map_metadata', '0', '-map_chapters', '0', '-max_interleave_delta', '0'] + opts + [dst]
    log(f'retag: audio order {",".join(map(str, keep))} (input numbering) -> {dst}')
    with ThreadPoolExecutor(2) as ex:
        h_in = ex.submit(stream_hashes, path)                              # hash the input while the copy is written
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            if os.path.exists(dst): os.remove(dst)
            raise SystemExit(f'retag: stream copy failed: {r.stderr.strip()[:500]}')
        h_out = ex.submit(stream_hashes, dst)
        h_in, h_out = h_in.result(), h_out.result()
    so = probe_streams(dst)
    main = [s['index'] for s in so if not _side(s)]
    opics = sorted(h_out.get(s['index']) or '' for s in so if _side(s) and s.get('codec_type') != 'attachment')
    bad = [f'output stream {k} (input {i}) differs' for k, i in zip(main, src) if h_out.get(k) is None or h_out.get(k) != h_in.get(i)]
    if len(main) != len(src): bad.append(f'{len(main)} audio/video/subtitle streams in the output, {len(src)} planned')
    if opics != sorted(h_in.get(i) or '' for i in pics): bad.append('cover art differs')
    if bad:
        os.remove(dst)
        raise SystemExit('retag REFUSED: not a pure metadata change - ' + '; '.join(bad) + '. Output deleted.')
    vs = [s for s in streams if s.get('codec_type') == 'video' and not _side(s)]
    if vs:                                                                 # packet bytes can match while ffmpeg moved PTS
        from .make import keep_source_video_timestamps
        ftitle = (json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags=title', '-of', 'json', path],
                                            capture_output=True, text=True).stdout or '{}').get('format', {}).get('tags', {}) or {}).get('title', '')
        try:
            keep_source_video_timestamps(path, dst, ftitle, ((vs[0].get('tags') or {}).get('language') or 'und'))
        except SystemExit:
            if os.path.exists(dst): os.remove(dst)
            raise
    reason = (f'retag of {os.path.basename(path)}: all {len(src) + len(pics)} streams packet-identical (MD5); '
              f'audio now {",".join(map(str, keep))} of the input')
    carried = ledger.carry_verdicts(path, dst, reason)
    log(f'retag: {len(src)} streams packet-identical to the input')
    log(f'retag: QA verdicts carried over: {", ".join(carried) if carried else "none (the input had no PASS)"}')
    for j, s in enumerate([s for s in so if s.get('codec_type') == 'audio'], 1):
        t = s.get('tags') or {}; d = (s.get('disposition') or {}).get('default')
        log(f'  audio {j}: {t.get("title", s.get("codec_name"))} ({t.get("language", "und")}){"  default" if d else ""}')
    log(f'next: python -m hybridsync deliver-check --file "{dst}"   (the input is kept; delete it only if the user says so)')
    return dst, carried
