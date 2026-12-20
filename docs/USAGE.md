# hybrid-sync usage guide

- [Concepts](#concepts)
- [Choosing a workflow](#choosing-a-workflow)
- [Command reference](#command-reference)
- [Workflows](#workflows)
- [Checkpoints](#checkpoints)
- [Reports](#reports)
- [project.toml reference](#projecttoml-reference)
- [Troubleshooting](#troubleshooting)
- [Experimental: picture restoration](#experimental-picture-restoration)

All commands are `python -m hybridsync <command> …` (or just `hybridsync <command> …` after `pip install -e .`).
When the tool runs as an agent skill, the agent calls the bundled copy: `python "<skill>/scripts/hs.py" <command> …`.

---

## Concepts

**Video source (V)** — the release whose *picture* you keep: usually the better transfer (4K, Blu-ray, WEB-DL),
often in another language or a dubbed version.

**Audio source (A)** — the release whose *audio, language and subtitles* you keep: usually the original-language DVD
or TV rip.

**Project folder** — created by `make` / `init` (by default `<video folder>\<Title>_hybrid`). It holds only:

| File | Purpose |
|---|---|
| `project.toml` | all settings; edit it to change behaviour |
| `reports/` | Markdown/HTML reports, contact sheets, subtitle review files |
| `cover.jpg` (optional) | cover art to embed; otherwise a frame from the film is used |
| `sources/<n>_…/` | (`make` only) one sub-project per audio source |

**Work folder** — every intermediate (fingerprints, alignment, rendered chunks, audio tracks, caches, `state.json`, logs)
lives in `<folder of the video source>\hybridsync_work\<project>`. The system temp folder and the repo are refused.
It is kept until you delete it (it can be many GB); re-running recreates what is needed.

**Stages and state** — each stage records its result in `state.json`. Re-running a stage invalidates every later
stage, so an old render can never be muxed by mistake. `run` / `make` skip finished stages, so re-running resumes.

---

## Choosing a workflow

| You want… | Use |
|---|---|
| The picture of one file with the audio (and subtitles) of one or more others, no picture re-encode | **`make`** |
| Same, but with scenes the video lacks (songs cut from a dub) put back from the audio source | `init --mode audio-only` + `[output] insert_missing = true` |
| The full original runtime, restoring every missing scene with matched colour | `init --mode uncut` |
| The video source's edit, audio cut to match | `init --mode video-cut` |
| To choose which missing scenes to restore from a contact sheet | `init --mode custom` |

---

## Command reference

### `make` — one command, any number of audio sources

```
hybridsync make --video V.mkv --audio A1.mkv [--audio A2.mkv ...] --title "Movie" --year 2008
                [--subs-from 1] [--drop-video-audio] [--default-lang tam] [--align picture|auto] [--dir PROJECT]
hybridsync make PROJECT          # resume after a checkpoint
```

| Option | Default | Meaning |
|---|---|---|
| `--video` | — | file whose picture is kept (stream-copied, never re-encoded) |
| `--audio` | — | an audio source; repeat for several. Track order in the output = order given |
| `--title`, `--year` | — | used for the output file name and metadata |
| `--subs-from N` | `1` | subtitles from the N-th audio source; `0` keeps the video file's own subtitles |
| `--drop-video-audio` | off | leave out the video file's own audio (kept after the new tracks by default) |
| `--default-lang` | first `--audio` | ISO 639-2 code of the film's original language; its track becomes the default |
| `--align` | `picture` | `picture`: lip-sync follows the picture (right for dubs). `auto`: same-mix releases may align by sound |
| `--dir` | `<video folder>\<Title>_hybrid` | project folder |

For each audio source it runs `probe → retime → synccheck → resubs` in a sub-project, then one stream-copy mux and a
final packet-level check (every new track byte-identical to the synced one, every stream as long as the picture,
subtitles complete). Result: `reports/final.md`.

### `init` — create a single-pair project

```
hybridsync init --video V.mkv --audio A.mkv --title "Movie" --year 2008 --mode uncut|video-cut|custom|audio-only [--dir PROJECT]
```

Writes `project.toml` and prints the folder. Edit settings if needed, then `run`.

### `run` — run every stage, stop at checkpoints

```
hybridsync run PROJECT [--force]
```

Stage order:

- `uncut` / `video-cut` / `custom`: `probe fingerprint align gaps timeline match audio subs video mux qa`
- `audio-only`: `probe retime synccheck resubs remux recheck`
- `audio-only` with `insert_missing`: `probe retime synccheck resplice resubs remux recheck`

`--force` re-runs stages that already finished. Prints `ALL STAGES DONE. Final file: …` at the end.

### Single stages

```
hybridsync <stage> PROJECT
```

Stages: `probe fingerprint align gaps timeline match audio subs video mux qa retime synccheck resplice resubs remux recheck`.

### Status and checks

| Command | What it does |
|---|---|
| `status PROJECT` | the film's decision record, then which stages are done, with a short summary of each |
| `note --video V --confirmed\|--rejected\|--unverified "text" --evidence "..." [--supersedes N]` | add to the film's decision record in `hybridsync_work\decisions\` (evidence required for confirmed/rejected; never edited, only superseded) |
| `decisions --video V` | print the decision record (also shown by `status`, `doctor --video` and at the start of `make`) |
| `deliver-check --file FINAL [--video V]` | exit 0 only if the newest audio-QA verdict AND the newest frame-scan verdict for exactly these bytes are a PASS **and** the output standard holds: every frame timestamp on one constant rate (the brief's `output.fps`; no repeated, dropped or mixed-rate frames), subtitles and chapters present unless the brief records the user accepted none. Run it last, after any rename or re-mux |
| `brief --video V --audio A [--audio A2 ...]` | step 1 of every job: probes every source and writes `hybridsync_work\briefs\<video>.toml` with every question for the user; prints what is still open. `make`, `run`, `cadence-repair` and `mask --render` refuse until it is answered and `confirmed_by_user = true` |
| `check-sync PROJECT` | the QA lip-sync test on the current timeline at every frame, in seconds. Exit code 1 if anything fails. Run before every encode |
| `fast-check PROJECT` | near-lossless Quick Sync render → mux → QA into separate files (`… [FAST CHECK].mkv`, `reports/qa_fast.md`). Proves the *file*, not just the timeline, is in sync, without touching the real encode. Then scans every frame of it (`reports/frame_scan_fast.md`) |
| `plan-check PROJECT` | checks the timeline and grade before any render (every render runs it and refuses on a problem): short flashes of the other source, more than `[timeline] max_switches_per_min` switches a minute, rewinds, freezes longer than `freeze_max`, skip+freeze detours, a re-grade of the majority source the brief did not ask for, fill LUTs that lift black or the shadows. Report: `reports/plan_check.md` |
| `frame-scan [PROJECT]` / `frame-scan --file F [--accept "reason"]` | decodes every frame once (no seeking) at 32x18 and fails on 1-8 frame flashes/jump-and-back, once-a-second brightness/colour/motion pulses; lists long freezes and brightness-only flashes. The verdict is bound to the file's bytes; `deliver-check` needs a PASS. `--accept` records the USER's reason to accept listed failures |
| `approve-fast-check PROJECT` | records that the user watched `[FAST CHECK].mkv` and approved it; the quality encode (`video` stage) refuses until the fast-check render passed the frame scan and was approved |
| `preview PROJECT --start 3600 --seconds 60 [--fast]` | render one slice for a quick look |

### Checkpoint commands

| Command | When |
|---|---|
| `confirm-restore PROJECT` | after writing the chosen gap ids to `[restore] gaps` (custom mode) |
| `subs-apply PROJECT` | after writing subtitle corrections to `work/subs_fixes.tsv` |

---

## Workflows

### 1. Two language DVDs onto a 4K picture

```powershell
hybridsync make --video "4K.mkv" --audio "TamilDVD.mkv" --audio "TeluguDVD.mkv" `
                --title "Movie" --year 2008 --default-lang tam --subs-from 1
```

Output tracks: Tamil (default), Telugu, then the 4K file's own audio. Subtitles from the Tamil DVD.

### 2. Audio only, keep the WEB-DL video untouched

```powershell
hybridsync init --video WEB-DL.mkv --audio DVD.mkv --title "Movie" --year 2008 --mode audio-only
hybridsync run "<project>"
```

`retime` measures the speed ratio from the pictures (e.g. 1.0416 = 25 → 24), the offset every 2 s, and cuts the audio
wherever the releases differ by a trim. If speeds differ the audio is time-stretched with pitch kept and re-encoded once
in the same codec and bitrate; otherwise it is a bit-exact copy. `recheck` reports the median/worst offset.

For a **dubbed** video source the soundtracks do not correlate; set `[audio] align = "picture"` (also chosen
automatically when the sound match is weak). DTS/AC3/E-AC3 then stays bit-exact even for small speed differences.

### 3. Put back songs a dub removed

In an `audio-only` project set:

```toml
[output]
insert_missing = true
min_insert = 30     # ignore trims shorter than this many seconds
```

`resplice` re-encodes only the inserted scenes plus the frames between the surrounding keyframes (closed-GOP x264
matched to the video source, 25 → 24 fps conformed, colour-matched); everything else stays a stream copy. Check
`reports/resplice.md` and look at both ends of every insert.

### 4. Full uncut hybrid with restored scenes

```powershell
hybridsync init --video BLURAY.mkv --audio DVD.mkv --title "Movie" --year 2008 --mode uncut
hybridsync run "<project>"
```

Fingerprinting and alignment take ~10 min each; the x265 encode can take hours. **Never use the encode as a test.**
Before `video`:

1. `reports/timeline.md` must say `per-frame lip-sync test (as qa): 0 failing stretches OK`.
2. `hybridsync check-sync "<project>"` must print `0 failing stretches - OK to encode`.
3. Optionally `hybridsync fast-check "<project>"` for a quick real render.

Only the ~10 minute chunks whose part of the timeline changed are re-encoded on later runs.

### 5. The video file's own audio is broken somewhere

Repair a copy of that track yourself, then list it in the `make` project:

```toml
[make]
video_audio_fixed = ["D:\\Movies\\fixed.eac3"]
video_audio_language = ["tam"]     # also fixes a mislabelled language tag
```

### 6. Lip-sync looks consistently early or late (audio-only)

```toml
[audio]
offset_ms = 40      # + = audio later
```

then `hybridsync retime "<project>"` and `hybridsync remux "<project>"`.

---

## Checkpoints

### A — which scenes to restore (`custom` mode)

`run` prints `CHECKPOINT restore`.

1. Open `reports/gaps.html` (or `gaps.md` + the images in `reports/gaps/`): one contact sheet per gap with id, type
   (opening / middle / ending) and length.
2. Write the ids to keep into `project.toml`: `[restore] gaps = [1, 3, 9]` (or `[]` for none).
3. `hybridsync confirm-restore "<project>"`, then `run` again.

### B — subtitle proofreading (DVD bitmap subtitles)

`run` / `make` prints `CHECKPOINT subtitles`.

1. Open `reports/subs_review.tsv` (cue number, time, text; lines joined by ` / `).
2. Fix **OCR mistakes only** (`Pm` → `I'm`, `rn` → `m`, `11m` → `I'm`, stray characters). Keep wording, line breaks and
   style.
3. Write only the changed cues to `work/subs_fixes.tsv`: `number<TAB>corrected text` (`DELETE` drops a garbage cue).
4. `hybridsync subs-apply "<project>"`, then `run` / `make` again.

Set `[subtitles] proofread = "all"` to review every cue rather than only suspicious ones.

---

## Reports

| Report | Read it for |
|---|---|
| `probe.md` | what was detected: frame rates, pulldown / PAL / repeated frames, interlacing, tracks |
| `retime.md` | (audio-only) speed ratio, cuts made, big skips (extra footage in one release) |
| `synccheck.md` | the `result:` line and any `re-fitted` stretches |
| `gaps.md` / `gaps.html` | scenes one release lacks, with contact sheets |
| `timeline.md` | the final map; must show `0 failing stretches` before encoding |
| `subs_review.tsv` | cues to proofread |
| `qa.md` / `qa.html` | durations, subtitle-vs-dialogue drift, end-to-end lip-sync, audio-track-vs-source check, seam images |
| `final.md` | (`make`) every track verified, silent stretches listed |

---

## project.toml reference

### `[make]` (make projects only)

| Key | Default | Meaning |
|---|---|---|
| `video` | — | picture to keep |
| `audio` | — | list of audio sources, in track order |
| `subs_from` | `1` | subtitles from this audio source; `0` = video's own |
| `keep_video_audio` | `true` | keep the video file's own audio after the new tracks |
| `video_audio_language` | `[]` | corrected language codes for the video's own tracks |
| `video_audio_fixed` | `[]` | repaired copies of the video's own tracks to mux instead |
| `align` | `"picture"` | `"picture"` or `"auto"` |
| `default_language` | `""` | original language; its first track is the default |
| `title`, `year` | — | naming and metadata |
| `folder` | `""` | output folder; blank = the video's folder |

### `[sources]` / `[movie]`

| Key | Default | Meaning |
|---|---|---|
| `sources.video`, `sources.audio` | — | the two input files |
| `movie.title`, `movie.year` | — | naming and metadata |
| `movie.audio_language` | `""` | ISO 639-2 code; blank = from the audio source (or its file name) |
| `movie.subtitle_language` | `"eng"` | subtitle language / OCR language |

### `[output]`

| Key | Default | Meaning |
|---|---|---|
| `mode` | `"custom"` | `uncut`, `video-cut`, `custom`, `audio-only` |
| `folder` | `""` | output folder; blank = the sources' folder |
| `crop_black_bars` | `true` | encode the active picture only |
| `insert_missing` | `false` | audio-only: re-add scenes only the audio source has |
| `min_insert` | `30` | shortest scene to re-add, seconds |
| `work_dir` | `""` | intermediates folder; blank = system temp |

### `[restore]`

| Key | Default | Meaning |
|---|---|---|
| `gaps` | `[]` | custom mode: gap ids to restore |
| `audio_picture` | `[]` | `[[start, end], …]` stretches where the audio source's own picture is shown (e.g. its title cards) |

### `[video]`

| Key | Default | Meaning |
|---|---|---|
| `encoder` | `"libx265"` | ffmpeg encoder |
| `preset` | `"slow"` | encoder preset |
| `crf` | `18` | quality |
| `pix_fmt` | `"yuv420p10le"` | output pixel format |
| `x265_params` | tuned defaults | extra x265 parameters |
| `sd_cleanup` | `true` | deblock + spline upscale + light sharpen for SD footage |
| `grade` | `"video"` | `"video"`: restored scenes graded to the video source; `"audio"`: whole film in the audio source's colours |
| `fps` | `"auto"` | output frame rate |
| `deinterlace` | `"auto"` | `"off"` disables combing removal |
| `workers` | `1` | parallel encode chunk processes |
| `low_priority` | `false` | run encodes at below-normal priority (Windows) |

### `[video_fast]` (for `fast-check` / `preview --fast`)

| Key | Default | Meaning |
|---|---|---|
| `encoder` | `"hevc_qsv"` | Intel Quick Sync. Without it: `"libx265"` + `preset = "ultrafast"`, `crf = 14` |
| `preset` | `"veryfast"` | |
| `quality` | `10` | QSV ICQ quality (~9 Mbps) |
| `pix_fmt` | `"p010le"` | `yuv420p10le` for libx265 |
| `workers` | `2` | parallel chunks (watch free RAM) |

### `[audio]`

| Key | Default | Meaning |
|---|---|---|
| `keep` | `"all"` | `"all"` audio-source tracks or the `"best"` one |
| `codec` | `"copy"` | `"copy"`: original frames bit-exact (re-encoded to the same codec only if a speed conform forces it); `"flac"` |
| `offset_ms` | `0` | audio-only: nudge the retimed audio (+ = later) |
| `align` | `"auto"` | `"picture"` aligns by picture only (dubs) |
| `fill_gaps` | depends | `"none"` = silence where the audio source has no footage; `"video"` = fill from the video's own audio (same-language only) |
| `envelope` | `"mix"` | `"fronts"` measures sound on the front channels only |
| `sync_repair` | `true` | let `synccheck` re-fit stretches that are off |
| `sync_gate` | `true` | refuse to continue while anything is off |

### `[subtitles]` / `[cover]`

| Key | Default | Meaning |
|---|---|---|
| `subtitles.enabled` | `true` | process subtitles |
| `subtitles.proofread` | `"flagged"` | `"flagged"` or `"all"` cues go to the review file |
| `subtitles.keep_bitmap` | `false` | also mux the original bitmap track, retimed |
| `cover.file` | `""` | cover image; blank = `cover.jpg/png` in the project folder, else a frame grab |

An SRT for the audio source can be supplied by saving it in the project folder with `input` in its name
(e.g. `input.srt`).

---

## Troubleshooting

| Message | Meaning / what to do |
|---|---|
| `Too few confident matches` / `weak match overall` | The files are probably different films, or one is heavily cropped. Check the inputs |
| `true interlaced video` | Real interlaced video, not film: not supported |
| `film rate ... not supported` | Unusual frame rate: not supported |
| `Windows OCR failed` / `No Windows OCR engine` | Install the English language pack (with OCR) in Windows Settings, then re-run `subs` |
| `no usable subtitle track` | Blu-ray PGS is not supported; save an SRT as `input.srt` in the project folder and re-run `subs` |
| `The two soundtracks do not correlate` | Different mixes/languages: set `[audio] align = "picture"` |
| `timeline` refuses: `failing stretches` | Do not encode. The listed spots are out of sync; report them |
| QA: `lip-sync ... off by N frames` | Run `check-sync`. If it is clean, the render is stale: re-run `video` (only changed chunks re-encode) |
| QA: `audio track vs audio source: ... PROBLEM` | The delivered track does not follow the audio source. Do not deliver |
| `synccheck` refuses | Show its message; do not hand-edit segments |
| `recheck` worst > 150 ms | See `retime.md` for large cuts |
| `encoder failed` | See `work/encode.log` |

---

## Experimental: picture restoration

These commands repair a damaged stretch of the video source (worn print, faded colour, dust) from a cleaner transfer,
or re-grade the whole film towards a reference. They need `opencv-python` and are slower and less tested than the sync
pipeline.

| Command / setting | What it does |
|---|---|
| `[video] repair = [[start_s, end_s], …]` | frame-by-frame colour transfer + dust removal + light denoise inside these ranges (on the video's clock; edges should sit on cuts) |
| `repair-scan PROJECT --start S` | report where the video source looks damaged compared to the audio source |
| `[video] transfer = "dvd"` | whole film: colour taken frame by frame from the audio source, detail kept from the video |
| `[video] dust = "all" \| "repair" \| "off"` | where dust/speck removal runs |
| `dust-scan PROJECT`, `dust-check PROJECT` | whole-film speck scan (parallel, resumable) and its validation gate |
| `ref-map PROJECT` | map clips in `<project>/reference/*.mp4` (official restored clips, 25 fps) onto the video source |
| `ref-prepare PROJECT` | fit each clip's framing and a colour-look LUT from the source to the reference |
| `[video] transfer = "reference"` | grade the film through that look |
| `[video] reference_picture = true` | inside the shots the reference clips cover, show the reference's own picture |
| `[video] reference_prefer = { older_id = "better_id" }` | when the same clip exists twice, skip the older copy if the better one is mapped |
