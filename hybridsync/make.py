"""One command for a whole hybrid: the picture of one release (stream-copied, never re-encoded) and the audio of one or
more other releases, each synced to it, checked against the picture and repaired, plus one source's subtitles -> one
final MKV with the tracks in the order given.

  python -m hybridsync make --video 4K.mkv --audio TamilDVD.mkv --audio TeluguDVD.mkv --title "Movie" --year 2008
  python -m hybridsync make "<project>"           # resume (after a checkpoint)

The project folder holds project.toml ([make]), reports/final.md and one sub-project per audio source under sources/
(each an ordinary audio-only project: probe -> retime -> synccheck -> resubs). Each sub-project's stages run in their
own process (the stage modules bind the output frame rate at import).
"""
import hashlib, json, os, re, subprocess, sys, tomllib
from .config import Project, write_template, project_work_dir
from . import workroot, naming
from .mux import LANG, res_label, safe
from .synccheck import track_seconds
from .util import log, write_report, hms

STAGES = ['probe', 'retime', 'synccheck', 'resubs']
DONE_KEY = {'resubs': 'subs'}

TEMPLATE = '''# hybrid-sync "make" project: one video source, one or more audio sources, one final file.
[make]
engine = "classic"          # "v2" enables checked multi-donor conform, with separate reports
donor_groups = []           # e.g. [[1, 2, 3]] keeps source 1 and takes missing footage from 2 then 3
same_language_video = true  # V2 last resort, only a compatible, explicitly tagged stream
sync_profile = "strict"     # V2 trusted residual limit, strict 40 ms or compatibility 125 ms
speech_model = ""           # optional local faster-whisper model directory, no automatic downloads
video = "{video}"           # the PICTURE to keep (stream-copied, never re-encoded)
audio = [{audio}]           # audio sources in track order; the first one's first track is the default
subs_from = {subs_from}     # subtitles from this audio source (1 = first); 0 = keep the video source's own subtitles
keep_video_subs = false   # true: ALSO keep the video source's own subtitle tracks (after the retimed ones)
keep_video_audio = {keep}   # keep the video source's own audio (after the new tracks); false only when asked to drop it
video_audio_first = false   # true: the video source's own audio tracks come FIRST, the synced ones after them
video_audio_language = []   # correct languages for the video source's own audio tracks (same order), e.g. ["tam"]
video_audio_fixed = []      # repaired copies of the video source's own audio tracks (same order) to mux instead of them
fill_from_video = false     # true ONLY when the user asks: footage an audio source lacks plays the video's own audio even
                            # when it is another language (level-matched, crossfaded); false = filled only for the same language
align = "{align}"           # "picture": lip-sync follows the picture (dubs); "auto": same-mix releases may align by sound
default_language = "{dlang}"  # the film's original language (e.g. "tam"): its first track is the default; blank = the first audio source's
title = "{title}"
year = "{year}"
source_tag = ""             # blank = read from the video source's file name (e.g. "AMZN WEB-DL"); set here to override
folder = ""                 # where the final file goes; blank = the video source's folder
'''


def esc(s):
    return s.replace('\\', '\\\\').replace('"', '\\"')


def create(root, video, audios, title, year, subs_from=1, keep_video_audio=True, align='picture', default_language='',
           engine='classic', donor_groups=None):
    os.makedirs(root, exist_ok=True)
    p = os.path.join(root, 'project.toml')
    if os.path.exists(p): raise SystemExit(f'{p} already exists (resume with: make "{root}")')
    with open(p, 'w', encoding='utf-8') as f:
        template = TEMPLATE.replace('engine = "classic"', f'engine = "{engine}"').replace(
            'donor_groups = []', 'donor_groups = ' + json.dumps(donor_groups or []))
        f.write(template.format(video=esc(video), audio=', '.join(f'"{esc(a)}"' for a in audios), subs_from=subs_from,
                                keep='true' if keep_video_audio else 'false', align=align, dlang=esc(default_language),
                                title=esc(title), year=esc(year)))
    return p


def load(root):
    if not os.path.exists(os.path.join(root, 'project.toml')):
        raise SystemExit(f'No project.toml in {root}. Start with: make --video V --audio A [--audio A2 ...] --title T --year Y')
    with open(os.path.join(root, 'project.toml'), encoding='utf-8-sig') as f:
        cfg = tomllib.loads(f.read())
    if 'make' not in cfg: raise SystemExit(f'{root} is not a "make" project')
    m = cfg['make']; m.setdefault('subs_from', 1); m.setdefault('keep_video_audio', True); m.setdefault('align', 'picture')
    m.setdefault('folder', ''); m.setdefault('title', ''); m.setdefault('year', ''); m.setdefault('default_language', '')
    m.setdefault('source_tag', ''); m.setdefault('video_audio_first', False); m.setdefault('keep_video_subs', False)
    m.setdefault('video_audio_fixed', []); m.setdefault('video_audio_language', []); m.setdefault('fill_from_video', False)
    if m.get('engine', 'classic') not in ('classic', 'v2'):
        raise SystemExit('make: engine must be classic or v2')
    if m.get('engine') == 'v2':
        from .v2 import groups
        groups(m)
        if type(m.get('same_language_video', True)) is not bool:
            raise SystemExit('V2 same_language_video must be true or false')
        if m.get('sync_profile', 'strict') not in ('strict', 'compatibility'):
            raise SystemExit('V2: choose sync_profile strict or compatibility')
        if m['fill_from_video']:
            raise SystemExit('V2 requires same-language fills. Disable fill_from_video or use classic.')
    return m


def is_make(root):
    p = os.path.join(root, 'project.toml')
    if not os.path.exists(p): return False
    with open(p, encoding='utf-8-sig') as f:
        return re.search(r'^\[make\]', f.read(), re.M) is not None


def sub_root(root, k, audio):
    return os.path.join(root, 'sources', f'{k}_' + re.sub(r'[^A-Za-z0-9]+', '_', os.path.splitext(os.path.basename(audio))[0])[:40].strip('_'))


def ensure_subproject(root, m, k, audio):
    """An ordinary audio-only project for audio source k (1-based)."""
    sr = sub_root(root, k, audio)
    if not os.path.exists(os.path.join(sr, 'project.toml')):
        p = write_template(sr, m['video'], audio, m['title'], m['year'], 'audio-only')
        t = open(p, encoding='utf-8').read()
        t = t.replace('offset_ms = 0 ', f'align = "{m["align"]}"     # set by make\noffset_ms = 0 ', 1)
        if k != m['subs_from']:
            t = t.replace('[subtitles]\nenabled = true', '[subtitles]\nenabled = false       # make: subtitles come from another source', 1)
        open(p, 'w', encoding='utf-8').write(t)
    return sr


def dvd_folder(path):
    """A DVD file set (a folder with VIDEO_TS, or VIDEO_TS itself) -> the folder ffmpeg's dvdvideo demuxer opens, else None."""
    if not os.path.isdir(path): return None
    if os.path.basename(os.path.normpath(path)).upper() == 'VIDEO_TS': return os.path.dirname(os.path.normpath(path))
    return path if os.path.isfile(os.path.join(path, 'VIDEO_TS', 'VIDEO_TS.IFO')) else None


def prepare(path):
    """Audio/video source as one file. A DVD folder: its longest title stream-copied (every audio and subtitle track,
    subtitle palette, chapters) into <folder>\\hybridsync_work\\dvd\\<name>_<hash>.mkv, once."""
    d = dvd_folder(path)
    if d is None: return path
    tag = hashlib.md5(os.path.abspath(d).lower().encode('utf-8', 'ignore')).hexdigest()[:8]
    out = os.path.join(workroot.sub(d, 'dvd'), f'{re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(d))[:50]}_{tag}.mkv')
    out = os.path.abspath(out)
    if os.path.exists(out) and os.path.exists(out + '.done'): return out
    best = (0.0, None)
    for title in range(1, 21):                                   # the main film is the longest title
        p = subprocess.run(['ffprobe', '-v', 'error', '-f', 'dvdvideo', '-title', str(title), '-show_entries', 'format=duration',
                            '-of', 'csv=p=0', '-i', d], capture_output=True, text=True)
        if p.returncode or not p.stdout.strip(): break
        dur = float(p.stdout.strip().splitlines()[-1] or 0)
        if dur > best[0]: best = (dur, title)
    if best[1] is None: raise SystemExit(f'{d}: no readable DVD title')
    log(f'DVD folder: title {best[1]} ({hms(best[0])}) -> {out} (stream copy, once)')
    p = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'dvdvideo', '-title', str(best[1]), '-i', d,
                        '-map', '0', '-c', 'copy', '-max_interleave_delta', '0', out])
    if p.returncode: raise SystemExit(f'{d}: could not read the DVD title (see above)')
    open(out + '.done', 'w').write(d)
    return out


def set_fill(sr, m):
    """[audio] fill_gaps of a source project: "video" when the source's language is the video's own first track's (a
    scene the source lacks then plays the video's own audio, level-matched, instead of silence), else "none"."""
    from .retime import pick_tracks, lang_from_name
    sp = Project(sr)
    if not os.path.exists(sp.w('probe.json')): return
    pr = json.load(open(sp.w('probe.json'), encoding='utf-8')); A, V = pr['audio'], pr['video']
    alang = (sp.cfg['movie'].get('audio_language') or pick_tracks(A, 'best')[0].get('language') or lang_from_name(A['path'])).lower()
    fix = m.get('video_audio_language') or []
    vl = [((fix[j] if j < len(fix) and fix[j] else a.get('language')) or '').lower() for j, a in enumerate(V.get('audio', []))]
    same = bool(alang and vl and alang == vl[0])
    want = 'video' if same or (m.get('fill_from_video') and V.get('audio')) else 'none'
    why = 'same language as the video\'s own audio' if same else ('fill_from_video = true (the user asked)' if want == 'video'
                                                                  else 'the video\'s own audio is another language')
    with open(sp.toml, encoding='utf-8-sig') as fp:
        original = t = fp.read()
    if m.get('engine') == 'v2':
        # Source analysis must not presume a fallback stream. V2 selects
        # donors only after every source has passed its own sync check.
        if not sp.cfg['audio'].get('matched_fill'):
            want, why = 'none', 'V2 plans fills after source checks'
        refs = 'reference_languages = ' + json.dumps(fix) + '   # set by make'
        if re.search(r'^reference_languages = ', t, re.M):
            t = re.sub(r'^reference_languages = .*$', lambda _: refs, t, flags=re.M)
        else:
            t = t.replace('[audio]\n', '[audio]\n' + refs + '\n', 1)
    line = f'fill_gaps = "{want}"     # set by make: {why}'
    t2 = re.sub(r'^fill_gaps = .*$', line, t, flags=re.M) if re.search(r'^fill_gaps = ', t, re.M) else \
        re.sub(r'^(align = .*)$', lambda x: x.group(1) + '\n' + line, t, count=1, flags=re.M)
    if t2 != original:
        with open(sp.toml, 'w', encoding='utf-8') as fp:
            fp.write(t2)
        log(f'{os.path.basename(sr)}: fill_gaps = "{want}"')


def built_fill(sp):
    """Whether the tracks already built for a source project carry the video's audio in its gaps (retime/synccheck record
    it in retime.json at build time). None when no tracks were built yet."""
    if not os.path.exists(sp.w('retime.json')) or not os.path.exists(sp.w('audio.json')): return None
    rt = json.load(open(sp.w('retime.json'), encoding='utf-8'))
    return bool(rt.get('fill')) if rt.get('tracks_built', True) else None


def fill_stale(sp):
    """True when [audio] fill_gaps asks for something other than what the built tracks have. Pammal K. Sambandam: the
    user's fill_from_video was written after synccheck had built the tracks, make skipped the done stage, the 8 s gap
    stayed silent and final.md still said "filled" (it read the setting, not the tracks)."""
    have = built_fill(sp)
    return have is not None and have != (sp.cfg['audio'].get('fill_gaps', 'none') == 'video')


def run_stage(stage, sr, *extra):
    """One stage of a sub-project in its own process; its output streams through."""
    log(f'--- {os.path.basename(sr)}: {stage} {" ".join(extra)} ---')
    p = subprocess.run([sys.executable, '-m', 'hybridsync', stage, *extra, sr], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if p.returncode: raise SystemExit(f'{os.path.basename(sr)}: stage {stage} failed (see above)')


def source_stages(sr, m, runner=None, fill=None):
    """Run a source project's stages that are not done yet. A finished synccheck is re-run with --force when the
    fill_gaps setting no longer matches what its tracks were built with."""
    runner = runner or run_stage; fill = fill or set_fill
    codec_changed = False
    for st in STAGES:
        if st == 'retime': fill(sr, m)
        sp = Project(sr)
        if st == 'retime' and os.path.exists(sp.w('audio.json')):
            with open(sp.w('audio.json'), encoding='utf-8') as fp:
                built_codec = json.load(fp).get('requested_codec', 'copy')
            codec_changed = built_codec != sp.cfg['audio'].get('codec', 'copy')
            if fill_stale(sp) and os.path.exists(sp.w('probe.json')):
                with open(sp.w('probe.json'), encoding='utf-8') as fp:
                    if json.load(fp)['audio'].get('kind') == 'audio_only':
                        codec_changed = True
        if codec_changed and st in ('retime', 'synccheck'):
            runner(st, sr, '--force')
            continue
        if DONE_KEY.get(st, st) in sp.state():
            if st == 'synccheck' and fill_stale(Project(sr)):              # fill setting changed after the tracks were built
                log(f'{os.path.basename(sr)}: fill_gaps changed since the tracks were built: rebuilding them')
                runner('synccheck', sr, '--force')
                if fill_stale(Project(sr)):
                    raise SystemExit(f'{os.path.basename(sr)}: tracks still built without the fill_gaps setting - report this')
            continue
        runner(st, sr)


def _read_chapters(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_chapters', '-of', 'json', path], capture_output=True, text=True)
    try:
        return json.loads(r.stdout or '{}').get('chapters') or []
    except ValueError:
        return []


def _ffmeta_esc(s):
    return re.sub(r'([=;#\\\n])', r'\\\1', str(s or ''))


def retime_chapters(v_path, a_path, rt, out_ffmeta):
    """If the video source has no chapters and the audio source has chapters, map the audio source's chapters
    through `rt` onto the video timeline and write an FFMETADATA1 file. Returns (out_ffmeta, count) or (None, 0)."""
    if _read_chapters(v_path):
        return None, 0
    chs = _read_chapters(a_path)
    if not chs:
        return None, 0
    r = rt['ratio']; segs = rt['segments']; total = float(rt['total'])
    mapped = []
    for i, ch in enumerate(chs, 1):
        a_start = float(ch.get('start_time', 0.0))
        title = (ch.get('tags') or {}).get('title') or f'Chapter {i:02d}'
        if a_start <= 0.5 and not mapped:
            v_start = 0.0
        else:
            ua = a_start / r
            v_start = None
            for v0, v1, sh in segs:
                if sh is not None and v0 <= ua - sh < v1:
                    v_start = ua - sh; break
            if v_start is None:
                continue
        v_start = max(0.0, min(v_start, total - 0.5))
        if mapped and v_start <= mapped[-1][0] + 0.5:
            continue
        mapped.append((v_start, title))
    if not mapped:
        return None, 0
    lines = [';FFMETADATA1']
    for i, (st, title) in enumerate(mapped):
        en = mapped[i + 1][0] if i + 1 < len(mapped) else total
        lines += ['[CHAPTER]', 'TIMEBASE=1/1000', f'START={int(round(st * 1000))}',
                  f'END={int(round(en * 1000))}', f'title={_ffmeta_esc(title)}']
    with open(out_ffmeta, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    return out_ffmeta, len(mapped)


def run(root):
    root = os.path.abspath(root); m = load(root)
    if not os.path.exists(m['video']): raise SystemExit(f'video source not found: {m["video"]}')
    if not m['audio']: raise SystemExit('make project has no audio sources')
    if not (0 <= int(m['subs_from']) <= len(m['audio'])):
        raise SystemExit(f'subs_from={m["subs_from"]} out of range (0..{len(m["audio"])})')
    orig_video = os.path.abspath(m['video'])
    m['video'] = prepare(m['video'])
    m['_orig_video'] = orig_video
    subs = []
    for k, audio in enumerate(m['audio'], 1):
        if not os.path.exists(audio): raise SystemExit(f'audio source {k} not found: {audio}')
        sr = ensure_subproject(root, m, k, prepare(audio)); subs.append(sr)
        source_stages(sr, m)
        sp = Project(sr); st = sp.state()
        if k == m['subs_from'] and st.get('subs', {}).get('review') and 'subs_apply' not in st:
            print(f'CHECKPOINT subtitles: proofread {sp.r("subs_review.tsv")}, write corrections to {sp.w("subs_fixes.tsv")} '
                  f'(n<TAB>corrected text, " / " between lines; an empty file = no changes), then run:\n'
                  f'  python -m hybridsync subs-apply "{sr}"\n  python -m hybridsync make "{root}"')
            return None
    out, track_specs = final_mux(root, m, subs)
    print(f'ALL DONE. Final file: {out}\nReport: {os.path.join(root, "reports", "final.md")}')
    from . import audioqa                                              # audio QA gate: same as every other pipeline
    ok, lines = audioqa.gate(out, Project(subs[0]).work, os.path.join(root, 'reports'), track_specs=track_specs)
    print('\n'.join('  ' + l for l in lines))
    if not ok: raise SystemExit('AUDIO QA FAILED: DO NOT DELIVER (see reports/audio_qa.md)')
    print(f'before delivering (also after any rename or re-mux): python -m hybridsync deliver-check --file "{out}"')
    return out


def chapters_from_sources(v_path, subs, out_ffmeta, retimer=None):
    """Chapters from the first audio source that has any, retimed onto the video (the video's own win: none written).
    Only the first source was asked once: a project with a YouTube rip (no chapters) first lost the DVD's 8 chapters."""
    retimer = retimer or retime_chapters
    for sr in subs:
        p = Project(sr)
        a_path = json.load(open(p.w('probe.json'), encoding='utf-8'))['audio']['path']
        rt = json.load(open(p.w('retime.json'), encoding='utf-8'))
        meta, n = retimer(v_path, a_path, rt, out_ffmeta)
        if n: return meta, n
    return None, 0


def check_tracks_built(sr, built):
    """Every audio source must give the final file at least one track whose file exists and is not empty
    (example: an MP2 track was skipped, the final mux held only the video's own audio and still said PASS)."""
    if not built:
        raise SystemExit(f'{os.path.basename(sr)}: no audio track was built for this audio source - the final file '
                         f'would not contain it. DO NOT DELIVER; see the retime log.')
    for t in built:
        if not os.path.exists(t['file']) or os.path.getsize(t['file']) == 0:
            raise SystemExit(f'{os.path.basename(sr)}: audio track file missing or empty: {t["file"]}')


def video_pts(path):
    """Every packet timestamp of the first video stream, in stream time-base units, in file order."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def mkvmerge_exe():
    import shutil
    for c in [shutil.which('mkvmerge'), r'C:\Program Files\MKVToolNix\mkvmerge.exe',
              os.path.expandvars(r'%LOCALAPPDATA%\Programs\mkvtoolnix\mkvtoolnix\mkvmerge.exe')]:
        if c and os.path.exists(c): return c
    return None


def keep_source_video_timestamps(src, out, title, vlang, pts=video_pts):
    """A stream copy through ffmpeg can rewrite the picture's timestamps: a Matroska source with B-pyramids and no
    decode timestamps gets guessed DTS that go backwards, and ffmpeg "repairs" them by moving B-frames' PTS (example:
    64,428 uneven steps, 5.047 -> 5.088 s; the packets themselves bit-identical). When the output's video PTS differ
    from the source's, the picture is re-muxed with mkvmerge (which copies Matroska timestamps as they are) and every
    other track taken from the ffmpeg output. Returns True when it had to."""
    a = pts(src)
    if a == pts(out): return False
    log('final mux: ffmpeg changed the picture\'s timestamps (source has B-frames without decode timestamps): '
        're-muxing the picture with mkvmerge to keep the source\'s')
    mm = mkvmerge_exe()
    if not mm: raise SystemExit('the copied picture\'s timestamps differ from the source and mkvmerge is not installed: '
                                'install MKVToolNix (it keeps Matroska timestamps exactly), then resume')
    info = lambda f: json.loads(subprocess.run([mm, '-J', f], capture_output=True, text=True, encoding='utf-8').stdout)
    vid = next(t['id'] for t in info(src)['tracks'] if t['type'] == 'video')
    rest = [t['id'] for t in info(out)['tracks'] if t['type'] != 'video']
    tmp = out + '.mkvmerge.mkv'
    cmd = [mm, '-q', '-o', tmp, '--title', title,
           '--no-audio', '--no-subtitles', '--no-attachments', '--no-chapters', '--no-global-tags', '--no-track-tags',
           '-d', str(vid), '--language', f'{vid}:{vlang}', '--track-name', f'{vid}:', '--default-track-flag', f'{vid}:yes', src,
           '--no-video', out,
           '--track-order', ','.join([f'0:{vid}'] + [f'1:{i}' for i in rest])]
    p = subprocess.run(cmd)
    if p.returncode not in (0, 1) or not os.path.exists(tmp): raise SystemExit('mkvmerge re-mux failed (see above)')
    if pts(tmp) != a:
        os.remove(tmp); raise SystemExit('mkvmerge re-mux still changed the picture\'s timestamps: not delivered')
    os.replace(tmp, out)
    log('final mux: picture timestamps now identical to the source')
    return True


def video_subs(m, V):
    """The video source's own subtitle tracks that go into the final file: all of them when no audio source supplies
    subtitles (subs_from = 0) or when [make] keep_video_subs = true (kept after the retimed ones), else none."""
    return list(V.get('subs') or []) if (int(m.get('subs_from') or 0) == 0 or m.get('keep_video_subs')) else []


def final_mux(root, m, subs):
    pr0 = json.load(open(Project(subs[0]).w('probe.json'), encoding='utf-8')); V = pr0['video']
    tracks = []                                                          # (file, language, title) in output order
    track_specs = []                                                     # (aindex, seam_files) for audioqa.gate
    orig_video = m.get('_orig_video') or os.path.abspath(m['video'])
    fresh = load(root)
    if fresh['audio'] != m['audio'] or os.path.abspath(fresh['video']) != orig_video:
        raise SystemExit('make: input paths changed during analysis. Resume to check the new sources.')
    m = {**fresh, 'video': m['video'], '_orig_video': orig_video}
    for sr in subs:
        built = json.load(open(Project(sr).w('audio.json')))['tracks']
        check_tracks_built(sr, built)
        tracks.extend(built)
    if m.get('engine') == 'v2':
        from .v2 import compile_tracks
        tracks = compile_tracks(root, m, subs, V)
        check_tracks_built(root, tracks)
    for i, t in enumerate(tracks):
        sf = t['file'] + '.seams.json'
        track_specs.append((i, [sf] if t.get('requires_seams') or os.path.exists(sf) else []))
    srt = None
    if m['subs_from']:
        sp = Project(subs[m['subs_from'] - 1]); st = sp.state()
        srt = sp.w('subs_final.srt') if 'subs_apply' in st else (sp.w('subs_draft.srt') if st.get('subs', {}).get('cues') else None)
    from .audio import describe
    vaud = V.get('audio', []) if m['keep_video_audio'] else []
    fix_l = m['video_audio_language']                                    # releases mislabel tracks ("eng" on a Tamil track)
    vlangs = [(fix_l[j] if j < len(fix_l) and fix_l[j] else a.get('language') or 'und').lower() for j, a in enumerate(vaud)]
    off_new, off_v = audio_offsets(m, len(tracks), len(vaud))           # [make] video_audio_first: the video's own first
    track_specs = [(i + off_new, s) for i, s in track_specs]
    named_new = [(t['language'], t['title']) for t in tracks]; named_v = [(l, describe(a)) for l, a in zip(vlangs, vaud)]
    named = named_v + named_new if off_new else named_new + named_v
    groups = []                                                          # "Tamil DD 5.1 + DTS 5.1 + Telugu DD+ 2.0"
    for lang, title in named:
        name = LANG.get(lang, lang); short = ' '.join(title.split(' ')[:2])
        if groups and groups[-1][0] == name: groups[-1][1].append(short)
        else: groups.append((name, [short]))
    label = ' + '.join(f'{n} ' + ' + '.join(s) for n, s in groups)
    name = f'{m["title"]} ({m["year"]})' if m['year'] else (m['title'] or 'movie')
    folder = m['folder'] or os.path.dirname(orig_video)
    os.makedirs(folder, exist_ok=True)
    tag = naming.source_tag(orig_video, m.get('source_tag', ''))
    vsubs = video_subs(m, V)
    has_esub = bool(srt) or bool(vsubs)
    out = os.path.join(folder, naming.final_name(m['title'], m['year'], res_label(V['width'], V['height']), tag, label, esub=has_esub) + '.mkv')
    work = project_work_dir(root, orig_video); os.makedirs(work, exist_ok=True)
    workroot.confine_temp(work)
    stp = os.path.join(work, 'state.json'); state = json.load(open(stp)) if os.path.exists(stp) else {}
    if os.path.exists(out) and state.get('final') != out:
        raise SystemExit(f'{out} already exists and was not written by this project: move or rename it first')
    fixed = m['video_audio_fixed'] if m['keep_video_audio'] else []
    if len(fixed) > len(V.get('audio', [])): raise SystemExit('video_audio_fixed lists more tracks than the video source has')
    chap_meta, n_chaps = chapters_from_sources(m['video'], subs, os.path.join(work, 'chapters.ffmeta'))
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-i', m['video']]
    for f in [t['file'] for t in tracks] + fixed: cmd += ['-i', f]
    n_in = len(tracks) + len(fixed)
    srt_idx = None
    if srt:
        n_in += 1; srt_idx = n_in; cmd += ['-sub_charenc', 'UTF-8', '-i', srt]
    chap_idx = 0
    if chap_meta:
        n_in += 1; chap_idx = n_in; cmd += ['-i', chap_meta]
    new_maps = sum((['-map', f'{i + 1}:a:0'] for i in range(len(tracks))), [])
    v_maps = sum((['-map', f'{len(tracks) + j + 1}:a:0' if j < len(fixed) else f'0:a:{j}'] for j in range(len(vaud))), [])
    cmd += ['-map', '0:v:0'] + (v_maps + new_maps if off_new else new_maps + v_maps)
    cmd += (['-map', f'{srt_idx}:0'] if srt else []) + (['-map', '0:s?'] if vsubs else [])
    cov = naming.cover_for(root, '', m['video'], work, keep_source=True)  # project cover.jpg/png/poster.*, else the source's own artwork
    n_att = 0
    if not cov:
        cmd += ['-map', '0:t?']                                          # keep the source's own artwork / subtitle fonts
        pr_ = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 't', '-show_entries', 'stream=index', '-of', 'csv=p=0', m['video']],
                             capture_output=True, text=True)
        n_att = len([x for x in pr_.stdout.split() if x.strip()])
    cmd += naming.attach_args(cov, first_index=n_att)
    # clean metadata: nothing inherited from the releases (titles like "@Group - Movie - Upscale by X", muxer stats),
    # only what is written below: the film's title, each track's language and name
    cmd += ['-c', 'copy', '-max_interleave_delta', '0', '-map_chapters', str(chap_idx), '-map_metadata', '-1', '-fflags', '+bitexact',
            '-metadata', f'title={name}', '-metadata:s:v:0', f'language={(m["default_language"] or "und").lower()}']
    if chap_meta:
        # -map_metadata -1 also strips the original DVD chapter titles.
        for i, ch in enumerate(_read_chapters(chap_meta)):
            title = ch.get('tags', {}).get('title')
            if title: cmd += [f'-metadata:c:{i}', f'title={title}']
    if srt: cmd += ['-c:s:0', 'srt', '-metadata:s:s:0', 'language=eng', '-metadata:s:s:0', 'title=English', '-disposition:s:0', 'default']
    langs = [t['language'] for t in tracks]; langs = vlangs + langs if off_new else langs + vlangs
    dl = (m['default_language'] or '').lower()
    dflt = next((i for i, l in enumerate(langs) if dl and (l or '').lower() == dl), 0)   # the original language's track
    for i, t in enumerate(tracks):
        cmd += [f'-metadata:s:a:{i + off_new}', f'title={LANG.get(t["language"], t["language"])} {t["title"]} [synced]'.strip(),
                f'-metadata:s:a:{i + off_new}', f'language={t["language"]}']
    for j, (a, lang) in enumerate(zip(vaud, vlangs)):
        cmd += [f'-metadata:s:a:{off_v + j}', f'title={LANG.get(lang, lang)} {describe(a)}' + (' [sync repaired]' if j < len(fixed) else ''),
                f'-metadata:s:a:{off_v + j}', f'language={lang}']
    s_off = 1 if srt else 0                                              # the video's own subtitles after the retimed ones
    for j, s in enumerate(vsubs):
        lang = s.get('language') or 'und'; k = j + s_off
        cmd += [f'-metadata:s:s:{k}', f'language={lang}', f'-metadata:s:s:{k}',
                f'title={LANG.get(lang, lang)}' + (' (video source)' if srt else '')]
        if srt: cmd += [f'-disposition:s:{k}', '0']
    for i in range(len(langs)): cmd += [f'-disposition:a:{i}', 'default' if i == dflt else '0']
    log(f'final mux -> {out}')
    p = subprocess.run(cmd + [out])
    if p.returncode: raise SystemExit('final mux failed (see above)')
    keep_source_video_timestamps(m['video'], out, name, (m['default_language'] or 'und').lower())
    state['final'] = out; json.dump(state, open(stp, 'w'), indent=1)
    verify(root, m, subs, out, tracks, srt, V, work, expected_chapters=n_chaps, n_video_audio=len(vaud))
    return out, track_specs


def audio_offsets(m, n_new, n_video):
    """(first output audio index of the new tracks, of the video's own): new tracks first by default; [make]
    video_audio_first = true puts the video's own audio first (example: user wanted the Tamil original on top)."""
    return (n_video, 0) if m.get('video_audio_first') and n_video else (0, n_new)


def _md5_stream(path, sel, tmp=None):
    """md5 of the audio PACKETS (container-independent: an AAC track re-muxed into a new .m4a never has the same file
    bytes even when every packet is identical)."""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', sel, '-c', 'copy', '-f', 'streamhash',
                        '-hash', 'md5', '-'], capture_output=True, text=True, check=True)
    return r.stdout.strip().split('=')[-1]


def _md5(path):
    return _md5_stream(path, '0:a:0')


def verify(root, m, subs, out, tracks, srt, V, work, expected_chapters=0, n_video_audio=None):
    """The final file holds exactly the checked tracks: every new audio track byte-identical to the synced one, every
    stream as long as the picture, the subtitles complete."""
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-of', 'json', '-show_streams', '-show_format', '-show_chapters', out],
                                     capture_output=True, text=True).stdout)
    total = float(info['format']['duration']); lines, bad = [f'file: `{out}`', f'runtime {hms(total)}'], []
    aud = [s for s in info['streams'] if s['codec_type'] == 'audio']
    nv = len(aud) - len(tracks) if n_video_audio is None else n_video_audio
    off_new, off_v = audio_offsets(m, len(tracks), nv)
    if len(aud) != len(tracks) + nv: bad.append(f'{len(aud)} audio tracks muxed, expected {len(tracks) + nv}')
    for i, t in enumerate(tracks):
        k = i + off_new
        same = _md5_stream(out, f'0:a:{k}') == _md5(t['file'])
        dur = track_seconds(t['file'])
        tag = aud[k].get('tags', {})
        lines.append(f'audio {k + 1}: {tag.get("title", "")} ({tag.get("language", "")}){" default" if aud[k]["disposition"]["default"] else ""}'
                     f' - {"identical to the synced track" if same else "DIFFERS from the synced track"}, {dur:.2f} s')
        if not same: bad.append(f'audio {k + 1} differs from the synced track')
        if t.get('v2_report'):
            lines.append(f'  {t["v2_fills"]} V2 fill intervals, [timeline and listening checks](v2/{t["v2_report"]}.html)')
        if abs(dur - total) > 0.5: bad.append(f'audio {k + 1} is {dur:.2f} s, the picture {total:.2f} s')
    for j, s in enumerate(aud[off_v:off_v + nv]):
        k = off_v + j; tag = s.get('tags', {})
        line = (f'audio {k + 1} (video source\'s own): {tag.get("title", "")} ({tag.get("language", "")})'
                f'{" default" if s["disposition"]["default"] else ""}')
        if j < len(m['video_audio_fixed']):
            f = m['video_audio_fixed'][j]
            same = _md5_stream(out, f'0:a:{k}') == _md5(f)
            line += f' - repaired copy, {"identical to" if same else "DIFFERS from"} `{os.path.basename(f)}`'
            if not same: bad.append(f'audio {k + 1} differs from {f}')
        elif V.get('audio') and j < len(V['audio']):
            same = _md5_stream(out, f'0:a:{k}') == _md5_stream(m['video'], f'0:a:{j}')
            line += f' - {"identical to the video source" if same else "DIFFERS from the video source"}'
            if not same: bad.append(f'audio {k + 1} differs from the video source\'s audio {j + 1}')
        lines.append(line)
    if srt:
        n_in = open(srt, encoding='utf-8-sig').read().count('-->')
        n_out = subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-map', '0:s:0', '-f', 'srt', '-'], capture_output=True).stdout.count(b'-->')
        lines.append(f'subtitles: {n_out} cues (source {n_in})')
        if n_in != n_out: bad.append(f'subtitles: {n_out} cues muxed, {n_in} in the source')
    n_sub = len([s for s in info['streams'] if s['codec_type'] == 'subtitle']); want_sub = (1 if srt else 0) + len(video_subs(m, V))
    if want_sub: lines.append(f'subtitle tracks: {n_sub} (expected {want_sub})')
    if n_sub != want_sub: bad.append(f'{n_sub} subtitle tracks muxed, expected {want_sub}')
    chaps = info.get('chapters') or []
    if expected_chapters:
        lines.append(f'chapters: {len(chaps)} retimed from audio source (expected {expected_chapters})')
        if len(chaps) != expected_chapters:
            bad.append(f'chapters: {len(chaps)} muxed, expected {expected_chapters}')
    elif chaps:
        lines.append(f'chapters: {len(chaps)} (kept from video source)')
    for k, sr in enumerate(subs, 1):
        sp = Project(sr); rt = json.load(open(sp.w('retime.json')))
        big = [(a, b, s) for a, b, s in rt['segments'] if s is None and b - a > 5]
        sc = open(sp.r('synccheck.md'), encoding='utf-8').read() if os.path.exists(sp.r('synccheck.md')) else ''
        res = re.search(r'result: (.*)', sc); fixed = len(re.findall(r're-fitted', sc))
        lines.append(f'source {k} `{os.path.basename(m["audio"][k - 1])}`: speed x{1 / rt["ratio"]:.5f}; sync check: '
                     f'{res.group(1) if res else "not run"}; {fixed} stretch(es) re-fitted')
        if big and m.get('engine') != 'v2':
            how = 'filled from the video source\'s own audio' if built_fill(sp) else 'silent'   # what the tracks have, not the setting
            lines.append(f'  {how} where this source lacks the footage ({sum(b - a for a, b, _ in big) / 60:.1f} min): '
                         + ', '.join(f'{hms(a)}-{hms(b)}' for a, b, _ in big))
    os.makedirs(os.path.join(root, 'reports'), exist_ok=True)
    write_report(os.path.join(root, 'reports', 'final.md'), 'Final file', ['- ' + x if not x.startswith(' ') else x for x in lines])
    log('\n'.join(lines))
    if bad: raise SystemExit('final check FAILED: ' + '; '.join(bad) + ' - do not deliver')
