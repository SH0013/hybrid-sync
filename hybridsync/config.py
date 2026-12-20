"""Project configuration (project.toml) and on-disk layout."""
import os, json, tomllib, hashlib
from . import workroot

TEMPLATE = '''# hybrid-sync project file. Edit values, then run the next stage.
[sources]
video = "{video}"     # source whose PICTURE we keep (better quality)
audio = "{audio}"     # source whose AUDIO / language / subtitles we keep

[movie]
title = "{title}"
year = "{year}"
audio_language = ""   # ISO 639-2 like "tel"; blank = take from audio source
subtitle_language = "eng"

[output]
# mode: "uncut"     -> full runtime of the audio source; every missing scene restored from it
#       "video-cut" -> follow the video source's edit; removed scenes are cut from audio too
#       "custom"    -> restore only the gap ids listed in [restore] (see reports/gaps.html)
#       "audio-only" -> keep the video source's file untouched (stream copy); only the audio is retimed onto it
mode = "{mode}"
folder = ""           # blank = the folder the sources are in
source_tag = ""       # blank = read from the video source's file name (e.g. "AMZN WEB-DL"); set here to override
crop_black_bars = true
insert_missing = false # audio-only mode: also re-add scenes only the audio source has (songs cut from a dub), picture included
min_insert = 30       # shortest scene to re-add, seconds (shorter trims are ignored)
work_dir = ""         # leave blank: intermediates go to <folder of the video>\\hybridsync_work\\<project>. The system temp folder and the repo are refused

[restore]
gaps = []             # custom mode only, e.g. [1, 4, 7]. Ids come from the gaps report.

[video]
encoder = "libx265"
preset = "slow"
crf = 18
pix_fmt = "yuv420p10le"
x265_params = "aq-mode=3:no-sao=1:deblock=-1,-1:psy-rd=2.0:psy-rdoq=1.0"
sd_cleanup = true     # SD (DVD) footage used in the picture: deblock + spline upscale + light sharpen
grade = "video"       # "video" = restored scenes graded to the video source; "audio" = whole film in the audio source's colours

[video_fast]          # `fast-check`: quick near-lossless render to check sync before the real encode (own chunks/output)
encoder = "hevc_qsv"  # Intel Quick Sync. Fallback without it: encoder = "libx265", preset = "ultrafast", crf = 14
preset = "veryfast"
quality = 10          # hevc_qsv ICQ: 10 = ~9 Mbps, 52.9 dB PSNR vs lossless (14 = 4.7 Mbps; below 10 gains nothing). x265/x264 use crf
pix_fmt = "p010le"    # libx265: yuv420p10le
workers = 2           # parallel chunk processes (watch free RAM)

[audio]
# which audio-source tracks to keep: "best" (highest channels/bitrate) or "all"
keep = "all" 
offset_ms = 0       # audio-only mode: nudge the retimed audio (+ = later) if lip-sync needs it
codec = "copy"        # "copy" = original DTS/DD frames passed through bit-exact (re-encoded to the same codec/bitrate only if a speed conform forces it); "flac" = lossless decode


[subtitles]
enabled = true
proofread = "flagged" # "flagged" = review only suspicious cues; "all" = review every cue
keep_bitmap = false   # also mux the original bitmap (DVD) subtitle track, retimed

[cover]
file = ""             # blank = use cover.jpg/png in the project folder, else a frame grab
'''

DEFAULTS = {
    'output': {'mode': 'custom', 'folder': '', 'source_tag': '', 'crop_black_bars': True, 'work_dir': '', 'insert_missing': False, 'min_insert': 30.0},
    'restore': {'gaps': []},
    'timeline': {'warp': True, 'min_sim': 0.85, 'freeze_max': 0, 'strict_sweep': True,
                 'min_fill_s': 2.0, 'max_switches_per_min': 6},     # plan check (gates.py) before any render
    'video': {'encoder': 'libx265', 'preset': 'slow', 'crf': 18, 'pix_fmt': 'yuv420p10le',
              'x265_params': 'aq-mode=3:no-sao=1:deblock=-1,-1:psy-rd=2.0:psy-rdoq=1.0', 'sd_cleanup': True,
              'grade': 'video'},
    'video_fast': {'encoder': 'hevc_qsv', 'preset': 'veryfast', 'quality': 10, 'pix_fmt': 'p010le', 'workers': 2},
    'audio': {'keep': 'all', 'codec': 'copy', 'offset_ms': 0},
    'subtitles': {'enabled': True, 'proofread': 'flagged', 'keep_bitmap': False},
    'cover': {'file': ''},
    'match': {'geometry': [], 'pair_geometry': []},   # optional hand-measured A rects: render / colour-fit pairing
    'movie': {'title': '', 'year': '', 'audio_language': '', 'subtitle_language': 'eng'},
}


def project_work_dir(root, video=None):
    """Per-project scratch folder: <folder of the VIDEO source>\\hybridsync_work\\<project>. Never %TEMP%, never the repo.
    Sub-projects under <parent>\\sources\\<sub> nest under <parent>\\<sub> so two projects sharing an audio source never collide."""
    abs_root = os.path.abspath(root)
    base = video or abs_root
    if video and not os.path.isabs(video):
        base = os.path.join(os.path.dirname(abs_root), video)
    name = os.path.basename(abs_root)
    parent_dir = os.path.dirname(abs_root)
    if os.path.basename(parent_dir).lower() == 'sources':
        grand = os.path.basename(os.path.dirname(parent_dir))
        if grand:
            return os.path.join(workroot.work_root(base), grand, name)
    return os.path.join(workroot.work_root(base), name)


def temp_work_dir(root):
    """Kept for old callers: the work folder of a project root (video = the project's own folder)."""
    return project_work_dir(root)


class Project:
    """A movie project folder: project.toml + work/ (intermediates) + reports/."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.toml = os.path.join(self.root, 'project.toml')
        self.reports = os.path.join(self.root, 'reports')
        os.makedirs(self.reports, exist_ok=True)
        self.cfg = self.load()
        # intermediates live in <video folder>\hybridsync_work\<project>; never %TEMP%, never the repo (see workroot.py)
        video = self.cfg.get('sources', {}).get('video')
        self.work = self.cfg['output'].get('work_dir') or project_work_dir(self.root, video)
        workroot.check(self.work)
        os.makedirs(self.work, exist_ok=True)
        workroot.confine_temp(self.work)

    def load(self):
        if not os.path.exists(self.toml):
            raise SystemExit(f'No project.toml in {self.root}. Run "init" first.')
        # utf-8-sig: Windows editors/PowerShell often add a BOM, which tomllib rejects
        with open(self.toml, encoding='utf-8-sig') as f:
            try:
                cfg = tomllib.loads(f.read())
            except tomllib.TOMLDecodeError as e:
                raise SystemExit(f'project.toml has a syntax error: {e}')
        for sec, vals in DEFAULTS.items():
            cfg.setdefault(sec, {})
            for k, v in vals.items():
                cfg[sec].setdefault(k, v)
        mode = cfg['output']['mode']
        if mode not in ('uncut', 'video-cut', 'custom', 'audio-only'):
            raise SystemExit(f'output.mode must be uncut, video-cut, custom or audio-only (got "{mode}")')
        return cfg

    def w(self, *p):
        return os.path.join(self.work, *p)

    def r(self, *p):
        return os.path.join(self.reports, *p)

    # simple JSON state so stages can be resumed / checked
    def state(self):
        p = self.w('state.json')
        return json.load(open(p)) if os.path.exists(p) else {}

    def mark(self, stage, **info):
        st = self.state()
        # re-running a stage makes everything downstream of it stale (a leftover render once got muxed after a re-sync)
        order = ['probe', 'fingerprint', 'align', 'gaps', 'timeline', 'match', 'audio', 'subs', 'video', 'mux', 'qa']
        picture = order[:order.index('audio')]                  # the stages the rendered picture depends on
        if stage in order:
            for later in order[order.index(stage) + 1:]:
                # audio / subs do not change the picture: re-timing the subtitles once threw away an approved render
                if later == 'video' and stage not in picture:
                    continue
                st.pop(later, None)
            if order.index(stage) < order.index('video'):      # a fast-check mux of old audio/subs is stale too
                for later in (('video_fast',) if stage in picture else ()) + ('mux_fast', 'qa_fast'):
                    st.pop(later, None)
        audio_only = ['probe', 'retime', 'synccheck', 'resplice', 'subs', 'subs_apply', 'remux', 'recheck']
        if self.cfg['output']['mode'] == 'audio-only' and stage in audio_only:
            for later in audio_only[audio_only.index(stage) + 1:]:
                st.pop(later, None)
        st[stage] = info
        json.dump(st, open(self.w('state.json'), 'w'), indent=1)

    def need(self, *stages):
        st = self.state()
        missing = [s for s in stages if s not in st]
        if missing:
            raise SystemExit(f'Run these stages first: {", ".join(missing)}')
        return st


def write_template(root, video, audio, title, year, mode):
    os.makedirs(root, exist_ok=True)
    p = os.path.join(root, 'project.toml')
    if os.path.exists(p):
        raise SystemExit(f'{p} already exists')
    esc = lambda s: s.replace('\\', '\\\\').replace('"', '\\"')
    with open(p, 'w', encoding='utf-8') as f:
        f.write(TEMPLATE.format(video=esc(video), audio=esc(audio), title=esc(title), year=esc(year), mode=mode))
    return p

