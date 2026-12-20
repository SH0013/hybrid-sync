"""Stage 10: final MKV with clean metadata, track names, languages, cover art."""
import json, os, re, subprocess, sys
from .util import log, run as sh
from . import naming
from .naming import safe

LANG = {'tel': 'Telugu', 'tam': 'Tamil', 'hin': 'Hindi', 'kan': 'Kannada', 'mal': 'Malayalam', 'eng': 'English',
        'mar': 'Marathi', 'ben': 'Bengali', 'jpn': 'Japanese', 'kor': 'Korean', 'chi': 'Chinese', 'zho': 'Chinese',
        'fre': 'French', 'fra': 'French', 'spa': 'Spanish', 'ger': 'German', 'deu': 'German', 'ita': 'Italian', 'und': ''}


def res_label(w, h):
    return '2160p' if w >= 3200 else '1440p' if w >= 2400 else '1080p' if w >= 1700 else '720p' if w >= 1100 else f'{h}p'


def cover_file(prj, video):
    return naming.cover_for(prj.root, prj.cfg['cover']['file'], video, prj.work)


def written_list(work):
    return os.path.join(work, 'outputs_written.json')     # survives --force re-runs, which clear the stage state


def remember_output(work, out):
    p = written_list(work)
    have = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else []
    if out not in have:
        json.dump(have + [out], open(p, 'w', encoding='utf-8'), indent=1)


def refuse_foreign_overwrite(out, st, work=None):
    """Two projects on one video source get the same output name: a second project's fast-check overwrote another
    agent's [FAST CHECK].mkv (regression case). Overwrite only a file this project wrote itself."""
    if not os.path.exists(out):
        return
    files = [v['file'] for v in st.values() if isinstance(v, dict) and v.get('file')]
    if work and os.path.exists(written_list(work)):
        files += json.load(open(written_list(work), encoding='utf-8'))
    own = {os.path.normcase(os.path.abspath(f)) for f in files}
    if os.path.normcase(os.path.abspath(out)) not in own:
        sys.exit(f'refusing to overwrite {out}: another project or person wrote it. Move or rename it (ask the user), '
                 f'or set [output] folder in project.toml')


def run(prj, fast=False):
    """fast: mux the fast-check render (work/video_fast.mkv) into a file that can't overwrite the real one."""
    prj.need('video_fast' if fast else 'video', 'audio')
    pr = json.load(open(prj.w('probe.json'))); V = pr['video']
    au = json.load(open(prj.w('audio.json')))['tracks']
    video = prj.w('video_fast.mkv' if fast else 'video.mkv')
    st = prj.state()
    srt = prj.w('subs_final.srt') if 'subs_apply' in st else (prj.w('subs_draft.srt') if st.get('subs', {}).get('cues') else None)
    mv = prj.cfg['movie']
    W, H = (map(int, V['crop'].split(':')[:2]) if prj.cfg['output']['crop_black_bars'] else (V['width'], V['height']))
    W, H = int(W), int(H)
    alang = au[0]['language'] if au else 'und'
    acodec = au[0]['title'].split(' ')[0] if au else ''
    ch = {6: '5.1', 8: '7.1', 2: '2.0', 1: '1.0'}.get(au[0]['channels'], '') if au else ''
    venc = 'x265 10bit' if prj.cfg['video']['encoder'] == 'libx265' else prj.cfg['video']['encoder']
    if fast: venc = prj.cfg['video_fast']['encoder']
    title = mv['title'] or os.path.splitext(os.path.basename(prj.cfg['sources']['audio']))[0]
    name = f'{title} ({mv["year"]})' if mv['year'] else title
    tag = naming.source_tag(prj.cfg['sources']['video'], prj.cfg['output'].get('source_tag', ''))
    folder = prj.cfg['output']['folder'] or os.path.dirname(os.path.abspath(prj.cfg['sources']['video']))
    out = os.path.join(folder, naming.final_name(title, mv['year'], res_label(W, H), tag,
                                                 f'{LANG.get(alang, alang)} {acodec} {ch}'.strip(), extra=venc, esub=bool(srt),
                                                 suffix=' [FAST CHECK]' if fast else '') + '.mkv')
    refuse_foreign_overwrite(out, st, prj.work)
    cmd =['ffmpeg', '-y', '-v', 'error', '-i', video]
    for t in au: cmd += ['-i', t['file']]
    if srt: cmd += ['-sub_charenc', 'UTF-8', '-i', srt]
    chap = prj.cfg['output'].get('chapters') or ''          # FFMETADATA1 file on the OUTPUT timeline (deliver-check wants chapters)
    if chap and not os.path.exists(chap):
        sys.exit(f'[output] chapters file not found: {chap}')
    chap_idx = len(au) + 1 + bool(srt)
    if chap: cmd += ['-f', 'ffmetadata', '-i', chap]
    cmd += ['-map', '0:v:0']
    for i in range(len(au)): cmd += ['-map', f'{i + 1}:a:0']
    if srt: cmd += ['-map', f'{len(au) + 1}:0']
    cmd += ['-c', 'copy', '-map_metadata', '-1', '-map_chapters', str(chap_idx) if chap else '-1', '-metadata', f'title={name}',
            '-metadata:s:v:0', f'title={res_label(W, H)} {venc}', '-metadata:s:v:0', 'language=und']
    for i, t in enumerate(au):
        cmd += [f'-metadata:s:a:{i}', f'title={LANG.get(t["language"], t["language"])} {t["title"]}'.strip(),
                f'-metadata:s:a:{i}', f'language={t["language"]}', f'-disposition:a:{i}', 'default' if i == 0 else '0']
    if srt:
        sl = mv['subtitle_language'] or 'eng'
        cmd += ['-c:s', 'srt', '-metadata:s:s:0', f'language={sl}', '-metadata:s:s:0', f'title={LANG.get(sl, sl)} [WEB-DL]',
                '-disposition:s:0', 'default']
    cov = cover_file(prj, video)
    cmd += naming.attach_args(cov)
    cmd += [out]
    sh(cmd)
    remember_output(prj.work, out)
    prj.mark('mux_fast' if fast else 'mux', file=out, cover=cov)
    log(f'final file: {out}')
