---
name: hybrid-sync
description: >-
  Build a synced "hybrid" movie file from two releases of the same film - the picture from one (usually a better-quality video in another language) and the original-language audio and subtitles from the other (usually a DVD rip or WEB-DL). Handles different frame rates (PAL 25 fps, NTSC telecine), different cuts (trimmed songs/scenes), restoring missing scenes, colour matching, subtitle OCR and drift, x265 encode, clean metadata and cover art. Also has an audio-only mode (no video re-encode): sync one release's audio onto another release's video file, with speed conform between 25 and 24 fps and trim cuts. Also masks a burned-in channel logo with the same pixels from another release that is clean there (mask-find / mask). Use when the user gives two versions of a movie and wants one synced file, or wants one release's audio synced to another's video.
---

# Hybrid sync

Rules: `AGENTS.md` and `RULES.md` (repository root, or next to this file when installed). Your job: run the pipeline,
make the decisions with the user, proofread subtitles, and report.

Tool: `python "<this skill folder>/scripts/hs.py" <command> "<project folder>"`
(below, `HS` means `python "<this skill folder>/scripts/hs.py"`). Every pipeline writes `reports/gaps.html` and
`reports/audio_qa.md`; offer to delete `<video folder>\hybridsync_work` after delivery.

**Step 1, always:** `HS brief --video "<picture file>" --audio "<each other source>"`. Ask the user every open question
it lists in ONE message before any long job (RULES.md, "Before any long job"); the long commands refuse until the
brief is answered and confirmed. `job = "audio-only"` (picture stream-copied) skips output fps/grade/picture/logo_mask/size;
sources with role audio/subs/unused are not asked their frame rate or scan plan.

## Small changes to a finished file (no analysis, no re-check)

Track order, default track, track titles/languages, dropping a track, a new file name: one command, a few minutes.
```
HS retag --file "<final>" [--order 3,4,1,2] [--default 1] [--drop 5] [--title-a 2="Tamil DD+ 5.1"] [--lang-a 2=tam] [--out "<new name>"]
HS deliver-check --file "<new file>"
```
It stream-copies, proves every stream packet-identical to the input, and carries the input's QA verdicts, so
deliver-check passes without audio QA. Do not re-run `make`/audio QA, write tests or edit pipeline code for these.
(`--order`/`--drop` count the input's audio tracks; `--default`/`--title-a`/`--lang-a` the output's.) The input is kept;
delete it only when the user says so. For a new job, set `[make] video_audio_first = true` up front if the user wants
the video's own (original-language) tracks on top.

**Add a finished track to another release of the same picture** (an encode of the same Blu-ray, another remux):
```
HS add-track --file "<encode>" --from "<our final>" --from-track 2 [--after 2] [--title-a 3="Telugu DD 5.1"] [--out "<plex name>"]
HS deliver-check --file "<new file>" --video "<encode>"
```
It proves the same timeline itself:
- the frame timestamps agree;
- and either an audio track is packet-identical in both, or the picture matches frame-exact at 5 spots.

Then it makes one stream copy and proves every stream packet-identical. It carries the added track's QA, and only when that QA covers exactly that track. A refusal means the timeline differs: sync with `make` instead.

Never run audio QA on the base's own tracks: they are untouched copies, and their packets are proven identical. If the track's QA is not carried, run `audio-qa --track <its number>` on that one track only.

## The one command (default for "sync this audio to that video", any number of audio sources)

When the user wants one release's picture with the audio (and subtitles) of one or more other releases, and no
re-encode of the picture, use `make` - it does everything below in one go:

```
HS make --video "<picture file>" --audio "<audio source 1>" [--audio "<audio source 2>" ...] --title "<Title>" --year <YYYY>
        [--subs-from 1]          # subtitles from this audio source (0 = keep the video file's own)
        [--drop-video-audio]     # leave out the video file's own audio - ONLY when the user asks (default: kept, after the new tracks)
        [--default-lang tam]     # the film's ORIGINAL language: its track is the default (always pass it; blank = first --audio)
        [--align auto]           # only for same-language, same-mix releases; default "picture" (dubs: lip-sync follows the picture)
        [--dir "<project>"]
HS make "<project>"              # resume after a checkpoint
```
Tracks come out in the order of the `--audio` options (first = default). For every audio source it runs probe -> retime
-> **synccheck** -> resubs in a sub-project (`<project>/sources/<n>_...`), then one final stream-copy mux and a final check
(every new track byte-identical to the synced one, every stream as long as the picture, subtitles complete):
`reports/final.md`. `synccheck` measures the sync against the PICTURE around every cut and every 6 s, re-measures any
stretch off by > 100 ms (and any short "detour" - a fake gain + skip of the same size around 1-10 min) densely, re-fits
it, rebuilds the tracks, and refuses to continue while anything is > 125 ms off. Picture checks read a per-file thumbnail
cache built once (GPU decode for 4K): a full check takes minutes - do not hand-verify spots, the run already did.
Footage an audio source lacks: holes under 1 s are bridged with its own sound; longer ones in a dub stay silent unless
the user agrees to hear the video's own (other-language) audio there - then `[make] fill_from_video = true` and re-run
`synccheck --force` on the sub-project, then `make`. If the user reports the VIDEO file's own audio out of sync somewhere, repair a copy of that track and list it in
`[make] video_audio_fixed` (the rest of the track stays bit-exact).
Its report is `sources/<n>_.../reports/synccheck.md` - quote its `result:` line and any `re-fitted` stretches to the user.
The only stop is the subtitle checkpoint (proofread AND clean the full subtitle track as in Checkpoint B below, in that
sub-project) — do not stop at `reports/subs_review.tsv` alone; always audit `work/subs_draft.srt` for watermarks/ads
(e.g. DVD/studio branding), unflagged OCR slips (`Ilve`, `Wew`, `itls`, `softvvare`, `Til/`, `Dead'.`, `COme`, split words),
missing apostrophes, and speaker-dash / punctuation formatting before final mux. Report silent stretches (footage an
audio source lacks) from final.md. If `synccheck` refuses, show its message; do not hand-edit segments.

## Step 1 - ask the user (one message, all at once)

1. Which file has the **picture** to keep (video source) and which has the **audio/language** (audio source)?
2. Movie title and year.
3. Which **mode**:
   - `uncut` - full runtime of the audio source; every scene missing from the video source is restored
     from the audio source's picture (colour-matched).
   - `video-cut` - keep the video source's edit; scenes it removed are cut from the audio too.
   - `custom` - user picks which missing scenes to restore after seeing a contact-sheet report.
   - `audio-only` - **no video re-encode.** The video source's file is kept as is (stream copy: picture,
     its own audio, subtitles, cover) and the audio source's tracks are retimed onto it. Use this when
     the user says "just sync the audio", "no re-encode", or "keep the WEB-DL video". No scenes are
     restored; where the releases differ by a trim the audio is cut there (quiet spot / picture cut).
     Take this path whenever the user asks for audio sync only; skip the `uncut/video-cut/custom` stages.

## Step 2 - create the project

```
HS init --video "<video source>" --audio "<audio source>" --title "<Title>" --year <YYYY> --mode <mode>
```
It prints the project folder. Optional edits in `project.toml` (only if the user asks): encoder
settings, `audio.keep = "all"`, `subtitles.proofread = "all"`.

## Step 3 - run

```
HS run "<project folder>"
```
Runs every stage and stops at checkpoints. It is slow (fingerprinting ~10 min, alignment ~10 min,
the x265 encode can take several hours). Run it in a terminal that can keep running; do not
interrupt it. Re-running `run` resumes; finished stages are skipped.

After `probe`, read `reports/probe.md` and tell the user in 2-3 lines what was detected.
If a stage fails, show the error text exactly and look it up in Troubleshooting below.

**Never use an encode as a test.** The `video` stage takes hours; every check that matters can run on the
timeline in seconds. Before `video` starts (and before every re-run of it):
1. `reports/timeline.md` must say `per-frame lip-sync test (as qa): 0 failing stretches OK` (the `timeline` stage
   refuses otherwise).
2. `HS check-sync "<project>"` must print `0 failing stretches - OK to encode`. It is the same test `qa` applies to
   the final file, run at every frame (qa only samples ~60 spots).
3. If you changed something to fix a specific spot, confirm that spot's mapping actually changed (and passes)
   before encoding.
To see the real rendered result quickly (and prove the file, not just the timeline, is in sync) run
`HS fast-check "<project>"` first: a near-lossless Quick Sync render (~130 fps, ~9 Mbps, 10-bit) -> mux -> qa, into
separate files (`... [FAST CHECK].mkv`, `reports/qa_fast.md`) that never touch the real encode's chunks/state. Use
`HS preview "<project>" --start S --seconds N --fast` for one slice. It is a check copy, not the deliverable.
Every render first runs `HS plan-check` (refuses flashes of the other source, switch storms, rewinds, long freezes,
skip+freeze detours, a majority re-grade the brief did not ask for, LUTs that lift black/shadows). `fast-check` then
scans EVERY frame of its render (`reports/frame_scan_fast.md`: flashes, jump-and-back, once-a-second colour/motion
pulses). The quality encode refuses until that scan passed AND the user watched `[FAST CHECK].mkv` and said yes:
only then `HS approve-fast-check "<project>"`. Never approve on the user's behalf.
Diagnose ALL problems first, fix them together, re-run `timeline`, check again, then encode once. Encode chunks
whose part of the timeline did not change are reused automatically (only changed ~10 min chunks re-encode).

## Audio-only mode (`--mode audio-only`)

`HS run` then runs `probe -> retime -> resubs -> remux -> recheck` (about 30-40 min for a 2.5 h film).
Subtitles come from the AUDIO source (the video source's own subtitle track may belong to another
version, e.g. a Hindi dub, and read differently): `resubs` OCRs DVD bitmap subs (or reads a text track /
an `*input*.srt` in the project folder), corrects drift against the dialogue and maps the cues through
the same segments as the audio. It stops at **Checkpoint B** (proofread `reports/subs_review.tsv`
exactly as described below; typical OCR slip here: `11m` = `I'm`), then `HS subs-apply` and `HS run`.
The video source's subtitle track is replaced by them. If the user wants the video source's subtitles
instead, delete `work/state.json`'s `subs` entries before `remux`. Stages:

1. `retime` measures the speed ratio from the pictures (e.g. 1.0416 = the video source is a 25->24
   slow-down of the audio source), then the sound offset every 2 s against the video source's own
   audio, and cuts the audio wherever the releases differ by a trim. Read `reports/retime.md`.
2. Each audio-source track is rebuilt on the video timeline in the SAME codec and bitrate. If the
   speed differs it is time-stretched with pitch kept (rubberband); it therefore cannot be a bit-exact
   copy. Tell the user this plainly: the video is untouched, the audio is re-encoded once at the
   source bitrate. If the speed is the same, nothing is stretched.
3. `remux` stream-copies everything from the video source and puts the new tracks first (first one default).
4. `recheck` compares the final file's new track with the video source's own audio. Expect the median
   offset to equal `offset_ms` (default 0; ~ +-10 ms spread). Report median/worst.

**Dubbed video source** (e.g. a Kannada/Hindi YouTube rip against the Telugu DVD): the soundtracks do not
correlate, so set `[audio] align = "picture"` in `project.toml` (also chosen automatically when the sound check is
weak). The tool then aligns by PICTURE only (centre crop, 2 fps global match -> speed ratio -> plateaus -> frame-exact
refinement at 24/48 fps -> cuts at picture cuts), never fills gaps with the video source's audio (wrong language;
`[audio] fill_gaps = "none"` forces this anywhere), and the DTS/AC3/E-AC3 stays a bit-exact copy even for a 0.1 %
speed difference (re-synced every ~15 s at the quietest spot of the track). Sync is accurate to about one frame
where the picture is clear; fast-cut/dark passages measure noisier - say so in the report. `fps > 50` bobbed rips
are accepted in this mode. If the audio source's text subtitle track is only a stub (< 20 cues) the DVD bitmap
subtitles are OCR'd instead.

**Re-adding scenes the video source lacks (songs cut from a dub)**: set `[output] insert_missing = true`
(`min_insert` seconds, default 30; shorter trims are ignored) and `HS run` adds the stage `resplice`:
the video source stays a stream copy; for every stretch of the audio source's picture that is missing, the
frames from the previous to the next keyframe around the join plus the inserted scene are encoded as one closed-GOP
x264 stream matched to the video source (High@4.0, size, 24 fps, ~CRF 16), the inserted picture is conformed
(25 -> 24 fps) and colour-matched (per-channel histogram curves fitted on the same content on both sides), and
the pieces are joined as MPEG-TS and remuxed (every keyframe carries SPS/PPS). Joins are frame-exact; check
`reports/resplice.md` and look at both ends of every insert (the same shot should continue across the join). The
audio tracks are rebuilt on the longer timeline, subtitles are remapped, and the video source's own audio track is
dropped (it no longer fits). Tell the user the inserts are re-encoded and the rest is untouched.

Many small cuts (10-300 ms) are normal; big skips (several seconds) are extra footage in one release - list them in
your report.

Lip-sync: the audio-source's audio and the video source's picture were sync'd by sound, so if the
two releases are not themselves in sync, the sound reference is off by that amount. Check 2-3 dialogue
close-ups with `HS preview`-style cuts of the final file; if the audio is early/late set
`[audio] offset_ms` (+ = later) in `project.toml`, then `HS retime` and `HS remux`. Never hand-edit the code.

Notes: the audio source needs picture + audio that correlate with the video source (same film, same
language/mix family). Extra footage in the video source (logos, recap) gets silence; footage only in the
audio source (extra credits) is dropped.

## Logo masking (burned-in channel logo hidden with the other release's clean pixels)

Use when the user wants one release's picture without its burned-in logo and has another release of the same film
that is clean in that spot (a different channel's upload: its logo sits elsewhere). Only the logo area changes; the
rest of the picture stays the video's own. The clean copy only needs the same frame rate; different cut, size,
framing and grade are handled (frame map, geometry fit, per-frame colour match).

```
HS mask-find --video "<logo video>"                         # candidate boxes + marked frames (logos_25/50/75.png)
HS mask --video "<logo video>" --clean "<clean copy>" --box X,Y,W,H [--exclude 0-97.6,11008.3-]
HS mask ... --preview <seconds> --seconds 20                # check slice from the plan
HS mask ... --render [--crop W:H:X:Y] [--crf 17]            # full encode (x265 10-bit) + the video's audio/subs
```
1. Run `mask-find`, look at the marked frames, and give the user the box (or let them correct it). Make the box hug the
   logo plus a few px; the tool feathers 6 px outward and checks a 12 px ring around it.
2. Ask which stretches to leave untouched: **opening titles and end credits** usually (two languages' titles
   would mix). Pass them as `--exclude` (seconds or h:mm:ss, `a-b`, open end `a-`).
3. `mask` (decode only: two thumbnail passes + one pass over the logo area, ~1 h for a 3 h film at 1440p) writes
   `mask_plan.md`, `mask_patched.png` and `mask_softfill.png` (left = as is, right = result, 2x zoom) in its work
   folder (printed). Show the user both images and the numbers: patched / soft-fill / untouched frames and the list of
   soft-filled shots.
4. Decisions are **per shot** (source switches only at cuts): a shot is patched from the clean copy when >= 70% of its
   frames pass the ring check (mean difference around the logo <= 10 levels after colour match), else the whole shot
   gets a soft fill from its surroundings (also where the clean copy lacks the shot). Colour gain is fixed per shot and
   the offsets are median-filtered, so the patch does not flicker.
5. Look at `--preview` slices of a patched shot and a soft-filled one before `--render`. Never use the render as the test.
6. After `--render`, decode the result small and confirm the frame count equals the video's (the tool checks it) and
   that the audio still starts with the picture (`ffprobe` first packet per stream).

Refusals: `frame rates differ` -> put the clean copy on the same rate first (`make`/retime); `could not find enough
textured matching frames around the logo` -> the box is in a flat/dark area or the clean copy is a different film
there; pick another clean copy or widen the box. A geometry residual above ~4 levels means the copies are framed
differently near the logo (check `mask_patched.png` edges).

## Two releases with different A/V lock (example: JC WEB-DL picture on the DVD timeline)

Two releases of the same film can each be in sync with themselves yet sit 0.2-0.8 s apart picture-vs-sound, varying
by section. Picture alignment then puts the video source where the DVD's picture is, which is wrong when the user
says the video source plays in sync on its own. Saves days of compute:
1. **Ask early, with clips.** Before any long run, cut 20 s test clips at 2-3 dialogue spots (video source, audio
   source, original DVD) and ask which look in sync. Don't build motion maps or per-shot fits to "find out".
2. **The video source is in sync by itself -> `[align] reference = "sound"`.** The picture map finds content and edits
   (241-frame rolling median, an edit = a jump of more than 12 frames); the sound sets timing per stretch. Per-shot
   sound levels jitter: they are the noise, not timing.
3. **Re-running `timeline` makes match/audio/subs stale.** Re-run them all, then `fast-check` (it now refuses up
   front; it used to fail at the mux after a full render).
4. **Source switches only at shot cuts, restored scenes included.** A censor cut can end mid-shot: the timeline holds
   V's edge frame up to 6 frames to the next cut, or gives the whole shot to the audio source (`seams_to_cuts`). The
   frame scan's "1-frame flash/jump" at a restored-scene seam means a mid-shot switch.
5. **The leading run.** The video source's opening credits over dark shots can score badly while the run is the film
   itself; the timeline drops only the poorly matched head. If the audio source shows minutes of footage the video
   source has, check this before anything else.

**False alarms (check before telling the user).** A wrong alarm costs the user a watch and costs you a re-render:
- QA `lip-sync ... off by N frames` at one or two dark or low-detail spots: measure the final against the source frames
  directly (best frame shift of a 40-frame window, with the fill geometry crop). 0/+1 = false alarm; say so with the
  number.
- Fingerprint similarity under ~0.3 is not "wrong shot" in dark, flat or fast-cut footage: hundreds of such stretches
  showed up in the credits and the climax. Look at a frame strip (16 consecutive frames from both sources) before
  you act on it.
- Fill geometry: don't trust a hand estimate of "scale 1.0". Test candidates by NCC of edge maps on 10 matched static
  pairs; the match fit (7.5% zoom, a 1786x764 window) was right and the estimate was wrong.
- A section really off (several consecutive spots 4-6 frames off the DVD picture, as in a 1:34-1:39 montage)
  is the two releases' lock difference. Name the section and ask the user to look; don't silently pick.

**Can't watch.** The agent sees still frames and numbers, not motion. Smoothness (holds of 1-7 frames), lip-sync feel
and player lag are the user's call on the fast check: list the holds with times and lengths, longest first.

**Plex delivery.** `Title (Year) {edition-Uncut} [1080p SRC WEB-DL HEVC] [Lang DD 5.1 + DTS 5.1] [ESub].mkv`. A user's
renaming tool can strip subtitle tracks and chapter names: ffprobe the renamed file and, if needed, remux losslessly
with mkvmerge (OGM chapters from `chapters.ffmeta`, SRT `--language 0:en`, track names per codec). Then check that the
frame count and duration are unchanged.

## Lessons from hand-built hybrids (when the pipeline cannot run a source)

DVD IVTC, AI upscales (Topaz), frame repairs, master building and size-capped 2-pass x265: see
`references/restoration-runbook.md`. A hand-built file still needs `HS frame-scan --file F` and `HS audio-qa --file F`
before `deliver-check` passes.

- **VFR soft-pulldown MOV** (e.g. Topaz upscales of DVDs; `probe` reports "hfr 59.94", r_frame_rate like 19001/317):
  build a 23.976 slot grid by nearest frame CENTRE; the extra cadence frames are near-duplicates and drop out.
- **Seeking such a MOV**: `-ss` to a frame's centre lands one frame LATE; seek to frame start - 2 ms.
- **Verify every seek landing** against a thumbnail cache, and never land on a flat (black) frame: the check cannot
  tell black frames apart and accepts a wrong landing (example: 2 frames 4 late at a cut to black). Land on the nearest
  textured frame before the target and read forward.
- **OTT dubs burn in extras**: health-warning boxes (drinking/smoking), their own certificate, disclaimer, title card
  and credits. Detect the warning box over the whole film (icon correlation is cleanly bimodal) and give those whole
  shots, plus the opening, to the audio source's picture.
- **Offsets per shot**: a per-shot majority vote fails in static shots; use a whole-film Viterbi over offsets (+ a
  "no match" state, switching cheap at cuts, costly inside shots), then a temporal-difference (motion) correlation to
  pin static-background shots frame-exactly.
- **Colour-matching fills**: fit only on pixel-ALIGNED pairs (warp one side into the other's framing first); a
  misaligned cache biases the fit.
- **Final check of the encoded file**: decode it small and compare EVERY frame with its planned source frame (search
  +-8); dark fades give noisy +-1 readings that alternate, a real error is a consistent offset.

## Subtitles from another release (text SRT)

- Check the timing against the final file's dialogue (centre channel): correlate cue coverage with speech activity
  for speeds 1, 25/23.976 and 23.976/25, then confirm with speech onsets per quarter of the film. A constant offset
  (example: -0.37 s) is common; apply it, but leave cues that already fit (e.g. an opening radio voice) alone.
  Groups of 1-3 cues over music give noisy +-3 s readings; trust the large groups.
- Fix the classic OCR `l` for `I` (`lt`, `l'm`, `l'll`, `lf`, `ln`, ...) and keep the wording otherwise.
- Mux as a stream copy and confirm the video and audio stream hashes are unchanged.

## Release clean-up without re-encoding

- **Wrong aspect ratio**: measure a circle seen side-on (a wheel rim near frame centre; avoid steered or angled
  wheels and motion blur) with an ellipse fit, show the user the number, let them pick. Fix with
  `-c copy -bsf:v h264_metadata=sample_aspect_ratio=N/D -aspect W:H` (bitstream and container agree); check the
  same circle afterwards.
- **Uploader junk**: ad-only subtitle tracks, track titles and file tags ("join our channel"...) go with
  `-map_metadata -1`, keeping chapters; set clean title/language tags; confirm stream hashes unchanged. Keep the
  original download unless the user asks to delete it.

### A 25 fps release to true 24 fps (one file, no second source)

- **Diagnose before touching it**; three cases look alike at 25 fps:
  1. *Sped up 25/24*: music folded to cents around A=440 reads about -29 (native reads about 0), runtime x25/24
     matches the published one. Undo losslessly: `-itsscale 25/24 -i src ... -c:v copy -bsf:v
     h264_metadata=tick_rate=48/1 -r:v:0 24`, audio `asetrate=<24/25 of that track's own sample rate>` then
     `aresample=48000` (never hard-code 46080: a 32 kHz track comes out 44% fast and the A=440 pitch test, read mod
     100 cents, still says "in tune"). For E-AC-3 and AAC, prefer 384 kbps per track (`-b:a 384k`)
     when the source bitrate is at or below 384 kbps. If the source bitrate is higher, choose a supported
     bitrate at least as high as the source. Scale SRT times by 25/24.
  2. *One repeated frame a second*: consecutive-frame mean abs diff, normalised by the local median, dips at one
     fixed phase mod 25 (map the phase over the whole film first). Exact frame hashes miss encoded duplicates. Drop
     that phase with `select='not(eq(mod(n,25),P))',setpts=N/(24*TB)` (without the setpts ffmpeg re-fills the gap
     with a copy of the next frame) and re-encode; audio and subtitles stay as they are. `decimate` picks wrong
     frames in held shots.
  3. *Neither* (pitch about 0, no dip or blend cadence, runtime still short): possibly a pitch-corrected broadcast
     speed-up; one file cannot settle it. Leave it unless another release is available to measure against.
- **Opening health warning and anti-smoking ad** (Indian releases: certificate, warning card, about one minute of
  anti-tobacco film): find the shot cuts and black runs in the first ~100 s and the keyframes, keep the certificate
  up to a keyframe, resume at the first keyframe after the ad, and check it lands on black/silence or the film's own
  card (say what it clips). Join with `mkvmerge --split parts:00:00:00-<a>,+<b>-` (video only); an ffmpeg concat
  demuxer stream copy keeps the first segment's next keyframe as well, leaving two frames on one timestamp. mkvmerge
  may resume at a later keyframe than asked: count the cut file's frames and move the audio cut to match. Muxing the
  cut video back as its own input, ffmpeg subtracts that input's start time, so a source whose video starts after its
  audio (0.04/0.08 s) loses that lead: give the input `-itsoffset <source video start>` (applied before `-itsscale`).
  Openings differ per release (certificate, warning card, a one-minute ad, sometimes a second warning card after the
  disclaimer); find text cards on black by low-threshold frame differences, not by shot cuts. Cut every
  audio track with `atrim` at the same times (check both cut points are silent), drop subtitle cues inside the span
  and shift the rest by its length. Verify: frame count = source minus removed frames exactly, no duplicate
  timestamps, audio within +-1 ms of the slowed source at points across the film (silent end credits read as no
  match, not as an error), and the picture at those points the same frame as the source (an audio-only check passes
  while the video is a frame or two off). When seeks into a source misbehave, decode both tracks whole and compare
  without seeking.
  Encoder delays to measure and remove at the mux (seek-free lag vs the cut+slowed source): ffmpeg `dca` (DTS) adds
  462 samples (mkvmerge `--sync 0:-10` drops one 512-sample frame and keeps ~1 ms delay); AAC written to .m4a keeps its
  1024-sample priming when mkvmerge muxes it (about +21 ms late): `--sync 0:-20` drops the priming frame. If one track's
  cut graph comes out seconds long (a DVD AC3 inside a hybrid mkv did this when two `atrim` branches read it), decode
  that track to FLAC first and cut the FLAC. Input `-t` does not limit decoding reliably for multi-track mkv test runs.
- **Subtitle tidy-up** (wording unchanged): strip uploader ad cues; `..`/`word ..` to `word...`; wrap lines over 42
  characters into two balanced lines; one speaker per line (`- A? - B.` split); merge cues with identical times as
  a dashed two-line cue; lengthen cues under 1 s up to the next cue.

## Checkpoint A - which scenes to restore (custom mode only)

When `run` prints `CHECKPOINT restore`:
1. Read `reports/gaps.md`. Look at the images in `reports/gaps/` (one per gap).
2. Show the user a table: id, type (opening / middle / ending), length, what the images show
   (e.g. "song in mountains", "fight", "end credits").
3. Ask which ids to restore. Typical: opening titles, end credits, songs.
4. Write them into `project.toml`: `[restore]` `gaps = [1, 3, 9]` (or `[]` for none).
5. Run `HS confirm-restore "<project>"` then `HS run "<project>"` again.

## Checkpoint B - subtitle proofreading and full-track cleaning

When `run` / `make` prints `CHECKPOINT subtitles` (or after `subs` / `resubs` finishes, even if `reports/subs_review.tsv`
has 0 flagged cues):
1. **Proofread `reports/subs_review.tsv`** (columns: cue number, time, text; lines joined by ` / `).
2. **Clean the entire `work/subs_draft.srt`** (not just the flagged review list — `subs_review.tsv` misses many real
   DVD/OCR artifacts):
   - **Strip watermarks, DVD/release branding, and uploader ads** with `DELETE` (e.g. DVD/studio branding, streaming watermarks, URLs,
     ripper/uploader credits, especially long-duration cues > 10 s).
   - **Audit all unique tokens** (rare tokens, mixed case like `COme`/`HellO`/`IS`/`GO`, `vv` for `w`, `/` for `l`,
     `l` for `'` like `Ilve`/`itls`/`thatls`/`girlls`/`Annachils`/`youlre`/`'Sivajil`, `W` for `'ll`/`tw` like
     `Wew`/`Wvice`/`hew`, split words like `Real ly`/`Th ree`/`Cong rats`/`Don t`, fused words like `Ifa`/`ofa`,
     misread punctuation like `Dead'.` -> `Dead!`, `Valentines"` -> `Valentine's`, `IO` -> `10`).
   - **Normalize formatting & punctuation** without changing wording, line breaks (` / `), or style: fix obvious
     missing apostrophes (`dont`, `wont`, `didnt`, `arent`), replace em-dash speaker prefixes (`— `) with `- `, ensure
     consistent `- ` spacing on dialogue dashes (`-Yes.` -> `- Yes.`), and tighten spaced ellipsis punctuation
     (`... ?` -> `...?`). Do not paraphrase, translate, censor, or "improve" the English.
3. If you cannot tell what a line should be, leave it unchanged and list it for the user.
4. Write every changed or deleted cue to `work/subs_fixes.tsv`, one per line: `number<TAB>corrected text`
   (use `DELETE` as text to drop watermark/ad/garbage cues).
5. Run `HS subs-apply "<project>"` (on the sub-project for `make`), then resume `HS run "<project>"` / `HS make "<project>"`.

A `cover.jpg` in the project folder becomes the cover art (only download one with the user's permission).

## Step 4 - report

When `run`/`make` prints `ALL STAGES DONE` / `ALL DONE`, read `reports/audio_qa.md` first (it must say PASS), then
`reports/gaps.html` (every fill/cut; all pipelines) and, in the full modes only, `reports/qa.md` / `qa.html`.
After any rename or re-mux, and right before you report, run `HS deliver-check --file "<final file>"`: only exit 0 is
deliverable (it needs an audio QA PASS and a frame-scan PASS for these exact bytes, plus the output standard). When the picture is a bit-identical stream copy of its source (audio-only jobs), there is
no frame scan to run and nothing to ask the user to accept: deliver-check records that itself. Through the job, record what you measured or ruled out with `HS note --video "<picture file>" ...`
(see RULES.md, "What the film taught you"); `HS status` shows that record first, so read it before acting.
Tell the user: final file path, runtime, tracks, `PASS` or what needs attention, and the list of
subtitle lines you could not resolve. Offer `HS preview "<project>" --start <seconds> --seconds 60`
for a quick look at any spot.

## Troubleshooting

| Message | Meaning / what to do |
|---|---|
| `Too few confident matches` / `weak match overall` | The two files are probably different films or one is badly cropped. Ask the user to check the files. |
| `true interlaced video` | Source is real interlaced video, not film. Not supported yet; tell the user. |
| `film rate ... not supported` | Unusual frame rate. Tell the user; do not try to convert. |
| `Windows OCR failed` / `No Windows OCR engine` | Install the English language pack in Windows settings (OCR component), then re-run `subs`. |
| `no usable subtitle track` | Blu-ray PGS subs are not supported yet. If the user has an SRT for the audio source, save it in the project folder with `input` in its name (e.g. `input.srt`) and run `HS subs "<project>" ` again. |
| QA: `subtitles late/early by X s` at some time | Report the times to the user; it usually means the source subtitles themselves are wrong there. |
| QA: `lip-sync ... off by N frames` | Do not deliver. Run `HS check-sync` (seconds): if it lists the spot, the timeline is wrong there - report it, do not re-encode to "try" a fix. If check-sync is clean but QA is not, `work/video.mkv` is stale (rendered from an older timeline): re-run `video` (only changed chunks re-encode). |
| QA: `audio track vs audio source: ... PROBLEM` (offset or "does not follow the audio source") | Do not deliver. The audio TRACK does not match the audio source's own sound through the timeline. Known causes, both fixed: a PAL 25 fps audio source whose audio was not slowed to the 24 fps picture (offset growing to minutes, silence at the end; the audio stage now refuses when the source runs out >10 s early), and `-ss` seeks into the first ~0.2 s of an MKV landing 170 ms late (audio started early by a constant ~178 ms). A new cause: report it, do not hand-fix. Picture-only checks cannot see any of this, which is why this check exists. |
| `timeline` refuses: `picture would be out of sync` / `per-frame lip-sync test ... failing stretches` | Do not bypass the gate and do not encode. Report the listed spots. Dubbed video sources are handled shot by shot already (re-timed shots are re-mapped; shots no V mapping keeps in sync use the audio source's picture); a refusal means something new - report it. |
| timeline: `shots re-mapped shot by shot: N re-timed (dub-stretched) V shots, M shifted, K out of sync in V -> audio-source picture` | Normal for dubbed video sources: the dub slowed/re-cut those shots. Re-timed ones are mapped back onto the audio source's timing (a held/dropped frame per ~10 inside them); the K that no V mapping keeps within 1 frame show the audio source's picture. Tell the user the video-source share (`picture: X% video source`). |
| QA: `duration spread PROBLEM` | Do not deliver; report the numbers. |
| `fingerprint`/`align` give offsets that drift or jump (e.g. a constant offset over 90 min between a 24 fps and a 25->24 conformed release) | The frame aligner assumes equal speed. If the user only wants the audio synced, use `audio-only` mode, which measures the speed itself. |
| `The two soundtracks do not correlate` (audio-only) | Different mixes/languages, or different films. Ask the user to check the files. |
| `Too few confident picture matches` (audio-only) | The files do not look like the same film (or one is heavily cropped/graded). |
| audio-only: `recheck` median is far from `offset_ms` or worst > 150 ms | Look at `reports/retime.md` for large cuts; report them. Do not deliver without telling the user. |
| `encoder failed` | Show `work/encode.log` tail to the user. |
| Any Python traceback | Show it verbatim. Do not edit code. |

Run a single stage with `HS <stage> "<project>"` (stages: probe fingerprint align gaps timeline match
audio subs video mux qa). `HS status "<project>"` shows progress. `HS check-sync "<project>"` runs qa's lip-sync
test on the current timeline in seconds (exit code 1 if anything fails).
