"""hybrid-sync: picture from one release, audio/subtitles from another, synced end to end.

  python -m hybridsync brief --video V.mkv --audio A1.mkv [--audio A2.mkv ...] [--job audio-only|re-encode]
                                                  # STEP 1 of every job: probes every source and writes the film's
                                                  # brief (all questions for the user, in one go); make / run /
                                                  # cadence-repair / mask --render refuse until it is answered + confirmed
  python -m hybridsync make --video V.mkv --audio A1.mkv [--audio A2.mkv ...] --title "Movie" --year 2004
                       [--subs-from 1] [--drop-video-audio] [--default-lang tam] [--align picture|auto] [--dir PROJECT]
                                                  # everything in one go: every audio source synced, checked against the
                                                  # picture and repaired, one final file (audio-only: no re-encode)
  python -m hybridsync make PROJECT               # resume after a checkpoint
  python -m hybridsync init --video V.mkv --audio A.mkv --title "Movie" --year 2004 --mode custom [--dir PROJECT]
  python -m hybridsync run [PROJECT]              # runs every stage, stops at checkpoints
  python -m hybridsync <stage> [PROJECT]          # probe fingerprint align gaps timeline match audio video subs
                                                  # subs-apply mux qa
  python -m hybridsync preview [PROJECT] --start 3600 --seconds 60   # quick render of a slice
  python -m hybridsync status [PROJECT]                                # also prints the film's decision record
  python -m hybridsync note --video V.mkv --confirmed|--rejected|--unverified "text" --evidence "..." [--supersedes N]
                                                  # record what this film's work established (evidence required for
                                                  # confirmed/rejected); every agent sees it in status/doctor/make
  python -m hybridsync decisions --video V.mkv    # print the film's decision record
  python -m hybridsync retag --file FINAL.mkv [--order 3,4,1,2] [--default 1] [--drop 5] [--title-a 2="..."] [--lang-a 2=tam] [--out NAME]
                                                  # metadata-only edit (track order/default/titles/languages, drop a
                                                  # track, rename): one stream copy, packets proven identical, QA verdicts
                                                  # carried - no decode, no re-check, no code change needed
  python -m hybridsync add-track --file ENCODE.mkv --from FINAL.mkv --from-track 2 [--after 2] [--title-a 3="..."] [--out NAME]
                                                  # a synced, checked audio track into another release of the SAME
                                                  # picture (an encode of the same disc): timeline proven, one stream
                                                  # copy, packets proven identical, the track's QA carried - no decode
  python -m hybridsync deliver-check --file FINAL.mkv  # exit 0 only if audio QA AND the frame scan passed on these
                                                  # exact bytes, and the output standard holds (fps, subs, chapters)
  python -m hybridsync frame-scan --file F.mkv [PROJECT] [--accept "user's reason"]   # every frame: flashes, jumps,
                                                  # pulses; with PROJECT its timeline tells the edit's own flash cuts
  python -m hybridsync frame-scan [PROJECT]       # same, on the fast-check render (fast-check runs it itself)
  python -m hybridsync approve-fast-check [PROJECT]   # the USER watched [FAST CHECK].mkv and said yes: the quality
                                                  # encode (video stage) refuses until then
  python -m hybridsync plan-check [PROJECT]       # timeline + grade checks every render runs first
  python -m hybridsync check-sync [PROJECT]                            # qa's lip-sync test on the timeline (seconds)
  python -m hybridsync fast-check [PROJECT]       # fast near-lossless render (Quick Sync) + mux + qa; separate from the real encode
  python -m hybridsync preview [PROJECT] --start 3600 --seconds 60 --fast   # same, one slice
  python -m hybridsync mask-find --video V.mkv                          # find burned-in logos (boxes + marked frames)
  python -m hybridsync mask --video V.mkv --clean C.mkv --box X,Y,W,H [--exclude 0-97.6,11008.3-]
                                                  # plan: map, geometry/colour fit, per-shot decision, report + images
  python -m hybridsync mask ... --preview 3000 --seconds 20             # check slice from the plan
  python -m hybridsync mask ... --render [--crop 1920:818:0:132] [--crf 17]   # full x265 encode + V's audio/subs

Experimental restoration commands (see docs/USAGE.md):
  python -m hybridsync repair-scan [PROJECT] --start 7200              # where V looks damaged vs A ([video] repair)
  python -m hybridsync dust-scan [PROJECT]       # whole-film dust/speck scan (parallel, resumable)
  python -m hybridsync dust-check [PROJECT]      # validation gate for the dust scan before any encode
  python -m hybridsync ref-map [PROJECT]         # map clips in <project>/reference/*.mp4 onto the video source
  python -m hybridsync ref-prepare [PROJECT]     # fit framing + a colour-look LUT from those reference clips
"""
import argparse, json, os, sys, time
from .config import Project, write_template

AUDIO_ORDER = ['probe', 'retime', 'synccheck', 'resubs', 'remux', 'recheck']
UNION_ORDER = ['probe', 'retime', 'synccheck', 'resplice', 'resubs', 'remux', 'recheck']      # [output] insert_missing = true
ORDER = ['probe', 'fingerprint', 'align', 'gaps', 'timeline', 'match', 'audio', 'subs', 'video', 'mux', 'qa']


def order_for(prj):
    return UNION_ORDER if prj.cfg['output'].get('insert_missing') else AUDIO_ORDER


def stage_fn(name):
    from . import probe, fingerprint, align, gaps, timeline, match, audio, video, subs, mux, qa, retime, synccheck
    return {'retime': retime.run, 'synccheck': synccheck.run, 'resubs': retime.resubs, 'resplice': retime.resplice, 'remux': retime.mux, 'recheck': retime.verify, 'probe': probe.run, 'fingerprint': fingerprint.run, 'align': align.run, 'gaps': gaps.run,
            'timeline': timeline.run, 'match': match.run, 'audio': audio.run, 'video': video.run,
            'subs': subs.run, 'subs-apply': subs.apply_fixes, 'mux': mux.run, 'qa': qa.run}[name]


def checkpoint(prj, after):
    """Return a message if the pipeline must stop for a human/agent decision after `after`."""
    st = prj.state()
    if after == 'gaps' and prj.cfg['output']['mode'] == 'custom' and not prj.cfg['restore']['gaps'] and not st.get('restore_confirmed'):
        return ('CHECKPOINT restore: open reports/gaps.html, decide which gap ids to restore, write them to '
                'project.toml [restore] gaps = [...] (or leave [] to restore nothing), then run: confirm-restore')
    if after in ('subs', 'resubs') and st.get('subs', {}).get('review') and 'subs_apply' not in st:
        return ('CHECKPOINT subtitles: proofread reports/subs_review.tsv, write corrections to work/subs_fixes.tsv '
                '(n<TAB>corrected text, " / " between lines), then run: subs-apply')
    return None


def make_project(root):
    from .make import is_make
    return is_make(os.path.abspath(root))


def main():
    ap = argparse.ArgumentParser(prog='hybridsync')
    ap.add_argument('cmd')
    ap.add_argument('project', nargs='?', default='.')
    ap.add_argument('--video'); ap.add_argument('--audio', action='append'); ap.add_argument('--title', default='')
    ap.add_argument('--subs-from', type=int, default=1, help='make: subtitles from this audio source (0 = the video source\'s own)')
    ap.add_argument('--engine', choices=['classic', 'v2'], help='new make project: opt into V2 editorial conform')
    ap.add_argument('--donor-group', action='append', help='new V2 make project: 1,2,3 keeps 1 and fills from 2 then 3')
    ap.add_argument('--drop-video-audio', action='store_true', help='make: leave out the video source\'s own audio (kept by default)')
    ap.add_argument('--default-lang', default='', help='make: the film\'s original language (e.g. tam): its track is the default')
    ap.add_argument('--align', default='picture', choices=['picture', 'auto'], help='make: "auto" lets same-mix releases align by sound')
    ap.add_argument('--year', default=''); ap.add_argument('--mode', default='custom', choices=['uncut', 'video-cut', 'custom', 'audio-only'])
    ap.add_argument('--dir'); ap.add_argument('--start', type=float); ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--force', action='store_true', help='re-run stages that already completed')
    ap.add_argument('--frames'); ap.add_argument('--out'); ap.add_argument('--sub', default='dust', help='dust-scan-block / dust-check: folder under work/')
    ap.add_argument('--fast', action='store_true', help='use the [video_fast] encoder (own chunks/output/state)')
    ap.add_argument('--clean', help='mask: the release that is clean where the video has its logo')
    ap.add_argument('--box', help='mask: logo box X,Y,W,H in the video\'s pixels (see mask-find)')
    ap.add_argument('--exclude', default='', help='mask: time ranges left untouched, e.g. 0-97.6,11008.3- (titles/credits)')
    ap.add_argument('--crop', help='mask --render: output crop W:H:X:Y (even values)')
    ap.add_argument('--crf', type=float, default=17); ap.add_argument('--preset', default='slow')
    ap.add_argument('--bitrate', type=float, help='mask --render/--preview: 2-pass x265 at this video bitrate (kbps) instead of --crf')
    ap.add_argument('--render', action='store_true', help='mask: encode the whole film from the plan')
    ap.add_argument('--preview', type=float, help='mask: render a check slice starting at this many seconds')
    ap.add_argument('--file', help='audio-qa: the delivered file'); ap.add_argument('--track', type=int, default=0, help='audio-qa: audio stream number')
    ap.add_argument('--ref', help='audio-qa: reference file whose audio the track must stay within 3 ms of')
    ap.add_argument('--seams', action='append', help='audio-qa: seams.json written by the builder (default: every *.seams.json next to the file)')
    ap.add_argument('--report', help='audio-qa: write the report here')
    ap.add_argument('--width', type=int, help='cadence-repair: target output width (e.g. 2560 for 1440p active area)')
    ap.add_argument('--out-fps', help='cadence-repair: output frame rate (e.g. 25 or 24; default = source fps)')
    ap.add_argument('--phase', type=int, help='cadence-repair: override global duplicate phase mod 25')
    ap.add_argument('--workers', type=int, default=2, help='cadence-repair: parallel chunk encoders')
    ap.add_argument('--subs', help='cadence-repair: SRT subtitle file to mux')
    ap.add_argument('--audio-lang', action='append', help='cadence-repair: ISO 639-2 language per --audio track (repeatable)')
    ap.add_argument('--chapters', help='cadence-repair: FFMETADATA1 chapter file to mux')
    ap.add_argument('--cover', help='cadence-repair: cover.jpg/png to attach')
    ap.add_argument('--source-tag', default='', help='cadence-repair: optional source tag override')
    ap.add_argument('--cadence-cfg', help='internal: chunk config JSON for cadence-chunk')
    ap.add_argument('--confirmed', help='note: a fact measured on this film (needs --evidence)')
    ap.add_argument('--rejected', help='note: an idea that was tried and is wrong (needs --evidence)')
    ap.add_argument('--unverified', help='note: believed but not yet checked')
    ap.add_argument('--evidence', default='', help='note: the measurement / command output / report that shows it')
    ap.add_argument('--supersedes', action='append', default=[], help='note: id of an older entry this one replaces')
    ap.add_argument('--accept', default='', help='frame-scan: the USER\'s reason to accept the listed failures')
    ap.add_argument('--job', choices=['audio-only', 're-encode'], help='brief: the job type, when already known (audio-only = picture stream-copied)')
    ap.add_argument('--order', help='retag: audio tracks in their new order, input numbering (e.g. 3,4,1,2)')
    ap.add_argument('--drop', help='retag: audio tracks to leave out, input numbering (e.g. 5)')
    ap.add_argument('--default', help='retag: output audio number that is the default track')
    ap.add_argument('--title-a', action='append', help='retag: N="title" for output audio N (repeatable)')
    ap.add_argument('--lang-a', action='append', help='retag: N=lang (ISO 639-2) for output audio N (repeatable)')
    ap.add_argument('--from', dest='from_file', help='add-track: the file holding the synced, checked track')
    ap.add_argument('--from-track', type=int, default=1, help='add-track: its audio number in --from (1-based)')
    ap.add_argument('--after', type=int, help='add-track: insert after this audio track of --file (0 = first; default: last)')
    a = ap.parse_args()

    if a.cmd == 'doctor':                                 # step 0 for every agent: where will files go, which rules apply
        from . import workroot, ledger
        ok = workroot.doctor(a.video)
        if a.video and os.path.exists(a.video): ledger.print_decisions(a.video)
        sys.exit(0 if ok else 1)
    if a.cmd in ('note', 'decisions'):
        from . import ledger
        if not a.video: sys.exit(f'{a.cmd} needs --video (the picture source the film is built on)')
        if a.cmd == 'note':
            given = [(k, getattr(a, k)) for k in ledger.KINDS if getattr(a, k)]
            if len(given) != 1: sys.exit('note takes exactly one of --confirmed / --rejected / --unverified "text"')
            e = ledger.add_decision(a.video, given[0][0], given[0][1], a.evidence, a.supersedes)
            print(f'recorded [{e["id"]}] {e["kind"]}: {e["text"]}')
        ledger.print_decisions(a.video); return
    from . import workroot
    workroot.preflight()
    if a.cmd == 'brief':                                  # step 1 of every job: all doubts answered before any long run
        from . import brief
        if not a.video: sys.exit('brief needs --video (the picture source) and --audio for every other source')
        others = [os.path.abspath(x) for x in (a.audio or [])]
        job = a.job or ''
        roles = {x: 'audio' for x in others} if job == 'audio-only' else None   # audio-only: --audio sources give sound only
        p, new = brief.write_template(os.path.abspath(a.video), others, roles=roles, job=job)
        print(('brief created: ' if new else 'brief: ') + p)
        qs = brief.open_questions(brief.load(a.video))
        if qs: print('open questions (ask the user ALL of them in one go):\n  - ' + '\n  - '.join(qs)); sys.exit(1)
        print('brief complete and confirmed by the user'); return
    if a.cmd == 'retag':                                  # metadata-only edit of a finished file: no decode, verdicts kept
        from . import retag
        if not a.file: sys.exit('retag needs --file (the finished file)')
        retag.run(a.file, a.out, a.order, a.drop, a.default, a.title_a, a.lang_a); return
    if a.cmd == 'add-track':                              # a synced, checked track into another release of the same picture
        from . import addtrack
        if not a.file or not a.from_file: sys.exit('add-track needs --file (the release to add to) and --from (the file with the track)')
        addtrack.run(a.file, a.from_file, a.from_track, a.after, a.default, a.title_a, a.lang_a, a.out); return
    if a.cmd == 'deliver-check':                          # the last step before telling the user a file is ready
        from . import ledger, brief
        if not a.file: sys.exit('deliver-check needs --file (the final file)')
        b, bp = brief.find_for(a.file, a.video)
        # a picture stream-copied bit for bit from its source is not ours: only what differs from the source is judged
        src = a.video or brief.picture_source(b); src_pts = None
        h = brief.picture_copy_of(a.file, src) if src and os.path.exists(a.file) else None
        if h:
            print(f'picture: bit-identical stream copy of {src} (video MD5 {h}): checked only where it differs from it')
            fv = ledger.latest(a.file, 'frames')
            if fv is None or not fv.get('ok'):                         # every frame is the source's own: nothing to scan
                ledger.record_verdict(a.file, True, f'picture is a bit-identical stream copy of {os.path.basename(src)}',
                                      [f'video stream MD5 {h} = {src}'] + ([f'earlier scan (source\'s own picture): {l}'
                                                                           for l in (fv or {}).get('lines', [])[-30:]]),
                                      kind='frames')
            src_pts = brief._video_facts(src)[1]
        ok, msg = ledger.deliver_check(a.file)
        print(msg)
        if bp: print(f'output standard from brief: {bp}')
        sok, lines = brief.output_standard(a.file, b, src_pts=src_pts)
        print('\n'.join('  ' + l for l in lines))
        if not sok: print('OUTPUT STANDARD FAILED: DO NOT DELIVER')
        sys.exit(0 if ok and sok else 2)
    if a.cmd == 'audio-qa':
        from . import audioqa
        if not a.file: sys.exit('audio-qa needs --file')
        audioqa.run_cli(a); return
    if a.cmd == 'frame-scan' and a.file:                  # any file: every frame, verdict bound to its bytes
        from . import framescan, brief
        # a picture we never edited is the source's own: nothing of ours to scan (Example: an agent scanned a stream-copied
        # AMZN picture, then asked the user to accept the film's own 86 flash cuts; deliver-check already skips it)
        try:
            b, _ = brief.find_for(a.file, a.video)
        except SystemExit:
            b = None
        src = a.video or brief.picture_source(b)
        h = brief.picture_copy_of(a.file, src) if src and not a.accept else None
        if h:
            print(f'frame-scan: not needed - the picture is a bit-identical stream copy of {src} (video MD5 {h}); only an '
                  f'edited picture is scanned. Run deliver-check, which records this.')
            return
        rep = a.report or os.path.join(os.path.dirname(os.path.abspath(a.file)), workroot.WORK_NAME, 'reports',
                                       os.path.splitext(os.path.basename(a.file))[0] + '.frame_scan.md')
        has_prj = os.path.exists(os.path.join(a.project, 'project.toml'))   # the final of a project: judge with its plan
        ok, lines = framescan.scan_file(a.file, rep, a.accept, Project(a.project) if has_prj else None)
        print('\n'.join(lines)); sys.exit(0 if ok or a.accept else 2)
    if a.cmd == 'cadence-repair':
        from . import cadence, brief
        if not a.video: sys.exit('cadence-repair needs --video')
        brief.require(os.path.abspath(a.video), 'cadence-repair')
        cadence.run_cli(a); return
    if a.cmd == 'cadence-chunk':
        from . import cadence
        cadence.run_chunk_cli(a); return

    if a.cmd in ('mask-find', 'mask'):
        from . import mask
        if not a.video: sys.exit(f'{a.cmd} needs --video')
        if a.cmd == 'mask-find': mask.find(a); return
        if not (a.clean and a.box): sys.exit('mask needs --video, --clean and --box X,Y,W,H')
        if a.render:
            from . import brief
            brief.require(os.path.abspath(a.video), 'mask --render')
            mask.render(a)
        elif a.preview is not None: mask.render(a, preview=(a.preview, a.seconds))
        else: mask.plan(a)
        return

    if a.cmd == 'make' or (a.cmd == 'run' and make_project(a.project)):
        from . import make, naming
        if a.video:
            if not a.audio: sys.exit('make needs --video and at least one --audio')
            v = os.path.abspath(a.video)
            slug = naming.safe(a.title or 'movie').replace(' ', '_') or 'movie'
            root = a.dir or os.path.join(os.path.dirname(v), slug + '_hybrid')
            if not make.is_make(root):
                if not a.default_lang:
                    sys.exit('make needs --default-lang: the film\'s ORIGINAL language as an ISO 639-2 code (e.g. tel, tam, '
                             'hin); its track becomes the default')
                from . import brief
                brief.require(v, 'make')
                try:
                    groups = [[int(i) for i in group.split(',')] for group in a.donor_group or []]
                except ValueError:
                    sys.exit('use --donor-group 1,2,3 with one-based source numbers')
                if groups and a.engine != 'v2':
                    sys.exit('--donor-group requires --engine v2')
                make.create(root, v, [os.path.abspath(x) for x in a.audio], a.title, a.year, a.subs_from,
                            not a.drop_video_audio, a.align, a.default_lang, a.engine or 'classic', groups)
                print(f'project created: {os.path.join(root, "project.toml")}')
            elif a.engine or a.donor_group:
                sys.exit('Existing project: set engine and donor_groups under [make] in project.toml.')
        else:
            if a.engine or a.donor_group:
                sys.exit('Existing project: set engine and donor_groups under [make] in project.toml.')
            root = a.project
        from . import ledger, brief
        v = make.load(os.path.abspath(root)).get('video')
        brief.require(os.path.abspath(v) if v else None, 'make')
        if v and os.path.exists(v): ledger.print_decisions(v, empty_note=False)
        make.run(root); return
    if a.cmd == 'init':
        from . import naming
        if not (a.video and a.audio):
            sys.exit('init needs --video and --audio')
        if len(a.audio) > 1: sys.exit('init takes one --audio (use make for several)')
        v, au = os.path.abspath(a.video), os.path.abspath(a.audio[0])
        slug = naming.safe(a.title or 'movie').replace(' ', '_') or 'movie'
        root = a.dir or os.path.join(os.path.dirname(v), slug + '_hybrid')
        p = write_template(root, v, au, a.title, a.year, a.mode)
        print(f'project created: {p}\nnext: python -m hybridsync run "{root}"')
        return
    prj = Project(a.project)
    from .util import set_output_rate
    set_output_rate(prj)
    if a.cmd == 'status':
        from . import ledger
        v = prj.cfg.get('sources', {}).get('video')
        if v and os.path.exists(v): ledger.print_decisions(v)
        st = prj.state()
        for s in (order_for(prj) if prj.cfg['output']['mode'] == 'audio-only' else ORDER + ['subs-apply']):
            k = 'subs_apply' if s == 'subs-apply' else s
            print(f'{s:12s} {"done" if k in st else "-"}  {json.dumps(st.get(k, ""))[:100]}')
        return
    if a.cmd == 'plan-check':                        # timeline + grade checks that every render runs first
        from . import gates
        errors, warns, lines = gates.check_project(prj)
        print('\n'.join(lines)); sys.exit(1 if errors else 0)
    if a.cmd == 'frame-scan':                        # every frame of the fast-check render
        from . import framescan
        f = prj.w('video_fast.mkv')
        if not os.path.exists(f): sys.exit('frame-scan: no fast-check render yet (run fast-check)')
        ok, lines = framescan.scan_file(f, prj.r('frame_scan_fast.md'), a.accept, prj)
        print('\n'.join(lines)); sys.exit(0 if ok or a.accept else 2)
    if a.cmd == 'approve-fast-check':                # the user watched [FAST CHECK].mkv and said it is right
        from . import framescan
        framescan.approve(prj); return
    if a.cmd == 'confirm-restore':
        prj.mark('restore_confirmed', gaps=prj.cfg['restore']['gaps'])
        print(f'restore confirmed: {prj.cfg["restore"]["gaps"]}'); return
    if a.cmd == 'render-chunk':                      # internal: one encode chunk (video stage with [video] workers > 1)
        from . import video
        f0, f1 = map(int, a.frames.split(':'))
        video.render(prj, f0, f1, a.out, fast=a.fast); return
    if a.cmd == 'identity-timeline':                 # play the video source as it is (colour-reference projects)
        from . import timeline
        timeline.identity(prj); return
    if a.cmd == 'ref-map':
        from . import repair
        repair.ref_map(prj); return
    if a.cmd == 'dust-scan':                         # whole-film speck scan, parallel + resumable (worker count = [video] workers)
        from . import repair
        repair.dust_scan(prj); return
    if a.cmd == 'dust-scan-block':                   # internal: one block of dust-scan
        from . import repair
        f0, f1 = map(int, a.frames.split(':'))
        repair.dust_scan_block(prj, f0, f1, a.sub); return
    if a.cmd == 'dust-check':                        # validation gate before any encode (see repair.dust_check)
        from . import repair
        repair.dust_check(prj, a.sub); return
    if a.cmd == 'ref-prepare':                      # framing + look LUT from official reference remasters (e.g. restored song clips) in <project>/reference
        from . import repair
        repair.prepare_ref(prj); return
    if a.cmd == 'repair-scan':
        from . import repair
        repair.scan(prj, a.start or 0); return
    if a.cmd == 'check-sync':                        # qa's lip-sync test on the current timeline, every frame, in seconds
        from . import timeline
        from .util import FILM
        spans = timeline.sync_spans(prj)
        for s, e in spans:
            print(f'off by 2+ frames: {s / float(FILM) / 60:.2f}-{e / float(FILM) / 60:.2f} min (A frames {s}-{e})')
        print(f'{len(spans)} failing stretches' + (' - OK to encode' if not spans else ' - fix the timeline before encoding'))
        sys.exit(1 if spans else 0)
    if a.cmd == 'preview':
        from . import video
        video.run(prj, start=a.start or 0, seconds=a.seconds, fast=a.fast); return
    if a.cmd == 'fast-check':                       # quick near-lossless render + mux + qa to check sync before the real encode
        from . import timeline, video, mux, qa
        from .util import FILM
        from .framescan import FAST_CHECK_NEEDS
        prj.need(*FAST_CHECK_NEEDS)                  # before the render, not at the mux after it
        if prj.cfg.get('timeline', {}).get('strict_sweep', True):
            spans = timeline.sync_spans(prj)
            if spans:
                sys.exit(f'{len(spans)} stretches fail the lip-sync test on the timeline (run check-sync): fix before rendering')
        t = time.time()
        for name, fn in (('video (fast)', lambda: video.run(prj, fast=True)), ('mux (fast)', lambda: mux.run(prj, fast=True)),
                         ('qa (fast)', lambda: qa.run(prj, fast=True))):
            print(f'=== {name} ===', flush=True); fn()
        from . import framescan                      # every frame, before anyone looks at it or encodes from it
        fok, flines = framescan.scan_file(prj.w('video_fast.mkv'), prj.r('frame_scan_fast.md'), prj=prj)
        print('\n'.join('  ' + l for l in flines))
        print(f'FAST CHECK DONE in {(time.time() - t) / 60:.1f} min. File: {prj.state()["mux_fast"]["file"]}; reports: '
              f'reports/qa_fast.md, reports/frame_scan_fast.md')
        if not fok:
            sys.exit('FRAME SCAN FAILED: fix the plan before any quality encode (see reports/frame_scan_fast.md)')
        print('Show the user [FAST CHECK].mkv; only after they approve it: python -m hybridsync approve-fast-check PROJECT')
        return
    if a.cmd == 'run':
        from . import brief
        v = prj.cfg.get('sources', {}).get('video')
        brief.require(os.path.abspath(v) if v else None, 'run')
        for s in (order_for(prj) if prj.cfg['output']['mode'] == 'audio-only' else ORDER):
            if {'resubs': 'subs'}.get(s, s) in prj.state() and not a.force:      # resubs records its result as 'subs'
                msg = checkpoint(prj, s)
                if msg: print(msg); return
                continue
            t = time.time(); print(f'=== {s} ===', flush=True)
            stage_fn(s)(prj)
            print(f'=== {s} done in {(time.time() - t) / 60:.1f} min ===', flush=True)
            msg = checkpoint(prj, s)
            if msg:
                print(msg); return
        st = prj.state(); final = st.get('remux', st.get('mux', {})).get('file')
        print('ALL STAGES DONE. Final file:', final)
        if final and os.path.exists(final):                       # audio QA gate: every pipeline, every time
            from . import audioqa
            specs = None
            aj = prj.w('audio.json')
            if os.path.exists(aj):
                with open(aj, encoding='utf-8') as fh:
                    trks = json.load(fh).get('tracks', [])
                if trks:
                    specs = [(i, [t['file'] + '.seams.json'] if t.get('requires_seams') or os.path.exists(t['file'] + '.seams.json') else [])
                             for i, t in enumerate(trks)]
            ok, lines = audioqa.gate(final, prj.work, prj.reports, track_specs=specs)
            print('\n'.join('  ' + l for l in lines))
            if not ok: sys.exit('AUDIO QA FAILED: DO NOT DELIVER (see reports/audio_qa.md)')
            print(f'before delivering (also after any rename or re-mux): python -m hybridsync deliver-check --file "{final}"')
        return
    if a.cmd not in ORDER + UNION_ORDER + ['subs-apply', 'synccheck']:
        sys.exit(f'unknown command {a.cmd}')
    if a.cmd == 'synccheck':
        from . import synccheck
        synccheck.run(prj, force=a.force); return
    stage_fn(a.cmd)(prj)


if __name__ == '__main__':
    main()



