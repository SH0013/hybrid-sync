# video-audio-sync

**Frame-accurate audio, subtitle, and cut synchronization across two video releases of the same film:** keep the *picture* from one
(e.g. a 4K remaster or WEB-DL) and the *audio and subtitles* from another (e.g. an original-language DVD or Blu-ray).

`video-audio-sync` (`hybridsync` CLI) finds every difference between two releases — frame rate, speed, cuts, re-timed shots, missing scenes
— maps one onto the other frame by frame, verifies sync and dialogue continuity before writing the final file, and
muxes a clean MKV. It runs as a command-line tool or as an **agent skill** (Claude Code, Antigravity, etc.).

```powershell
python -m hybridsync brief --video "Movie.2160p.mkv" --audio "Movie.DVD.mkv" --job audio-only
python -m hybridsync make  --video "Movie.2160p.mkv" --audio "Movie.DVD.mkv" --title "Movie" --year 2008 --default-lang tel
```

## What it can do

| Problem between the two releases | What hybrid-sync does |
|---|---|
| **Different frame rates** — PAL 25 fps vs 23.976, NTSC 3:2 pulldown, 29.97p audio-only video, or 25 fps uploads with repeated frames | Detects the conversion, conforms speed (pitch restored), inverse-telecines or decimates |
| **Different cuts** — trimmed songs, removed scenes, dropped or repeated frames | Maps shot changes, shifts audio edits up to 40 ms toward quiet boundaries, and flags possible dialogue interruptions |
| **Dubbed releases** that slow down or unevenly stretch shots to fit the dub | Re-maps each shared shot frame by frame onto the original timing so you keep the better picture |
| **Scenes only one release has** | Three re-encode modes (`uncut`, `video-cut`, `custom`), plus `make` / `audio-only` when the picture stays untouched |
| **Multiple audio sources** (e.g. several language discs or backup donors) | `make` syncs and muxes every source in order; V2 editorial conform can fill missing intervals from ranked backup donors |
| **Lossless / original audio** | DTS / Dolby Digital / DD+ frames copied bit-exact on frame boundaries (honouring start delays), or decoded to 24-bit FLAC when edited |
| **Restored footage looks different** | Crop/scale geometry and colour LUTs fitted from matched frames; SD footage deblocked and upscaled; 10-bit path |
| **Interlace combing baked into upscaled SD** | Detected by its line pitch and removed at the native line count |
| **Subtitles** | Text tracks re-timed; DVD bitmap subtitles decoded and OCR'd (Windows OCR), drift measured and corrected, TSV review file generated |
| **Verification & QA gates** | Picture-to-picture sync gate (`> 125 ms` blocks delivery; `40 ms` in V2 strict mode), decoded audio continuity & seam checks (`reports/audio_qa.md`), and `deliver-check` byte-level verification |
| **Long encodes** | x265 10-bit on active picture only in ~10-minute resumable chunks, with optional Quick Sync fast-check renders |
| **Clean output** | Track names, languages, default flags, cover art, and clean metadata; intermediates stay in `hybridsync_work` next to the input video |

## Requirements

- **Windows 10/11** (uses built-in Windows OCR for DVD bitmap subtitles)
- **Python 3.11+** with `numpy>=1.24`
- **ffmpeg + ffprobe** on `PATH`, built with `libx265` (and `librubberband` for pitch-kept speed conforms; CUDA / Quick Sync optional)
- Optional extras:
  - `speech` (`faster-whisper>=1.2,<2`) for offline V2 word checks around joins
  - `restore` (`opencv-python>=4.8`) for experimental restoration commands

## Install

```powershell
git clone https://github.com/SH0013/video-audio-sync.git
cd video-audio-sync
pip install -e .                 # adds the `hybridsync` CLI (or: pip install -r requirements.txt)
pip install -e ".[speech]"       # optional: offline faster-whisper word checks for V2
pip install -e ".[restore]"      # optional: opencv-python for restoration commands
```

### As an agent skill (Claude Code, Antigravity, …)

```powershell
powershell -File install.ps1 -SkillsDir "$HOME\.claude\skills"          # Claude Code, all projects
powershell -File install.ps1 -SkillsDir "<workspace>\.agents\skills"    # Antigravity workspace
```

The installer copies [`skill/hybrid-sync/SKILL.md`](skill/hybrid-sync/SKILL.md) plus the current `hybridsync`
package. Re-run the installer after pulling updates.

## Quick start

Every job starts with `brief` (which probes all sources and records your answers before any long run), followed by `make` or `init` + `run`.

**1. Sync one or more audio sources onto a picture (no video re-encode):**

```powershell
python -m hybridsync brief --video "D:\Movies\Movie (2008) 2160p.mkv" `
                           --audio "D:\Movies\Movie (2008) DVD.mkv" `
                           --job audio-only

python -m hybridsync make  --video "D:\Movies\Movie (2008) 2160p.mkv" `
                           --audio "D:\Movies\Movie (2008) DVD.mkv" `
                           --title "Movie" --year 2008 --default-lang tam
```

`make` creates a project folder next to the video, syncs every audio source, runs the sync and audio QA gates, and
writes a final MKV plus `reports/final.md` and `reports/audio_qa.md`. If it pauses at the subtitle checkpoint,
proofread `reports/subs_review.tsv` and resume with `python -m hybridsync make "<project folder>"`.

**2. Full hybrid with a re-encoded picture** (restore missing scenes, colour-match, x265):

```powershell
python -m hybridsync brief --video BLURAY.mkv --audio DVD.mkv --job re-encode
python -m hybridsync init  --video BLURAY.mkv --audio DVD.mkv --title "Movie" --year 2008 --mode uncut
python -m hybridsync run   "D:\Movies\Movie_hybrid"      # pauses at checkpoints; run again to continue
```

**3. Verify before delivery (and edit metadata without re-decoding):**

```powershell
python -m hybridsync deliver-check --file "Movie (2008) [2160p].mkv"
python -m hybridsync retag --file "Movie (2008) [2160p].mkv" --order 2,1 --default 1
python -m hybridsync add-track --file "Encode.mkv" --from "Final.mkv" --from-track 2
```

- `deliver-check` exits `0` only if audio QA, frame scan (when picture was edited), and output standards pass on those exact bytes.
- `retag` reorders, renames, re-tags, or drops tracks in a single stream copy while preserving QA verdicts.
- `add-track` copies a synced, verified track into another encode of the exact same picture without decoding.

## Modes at a glance

| Mode | Picture | Runtime | Re-encode |
|---|---|---|---|
| `make` (one command) | video source, untouched | video source's | none (audio only re-encoded if speed/edits require it) |
| `audio-only` | video source, untouched | video source's (optionally with missing songs re-inserted) | none / only inserts |
| `uncut` | video source + restored scenes | audio source's full runtime | x265 |
| `video-cut` | video source | video source's edit | x265 |
| `custom` | video source + scenes you pick | in between | x265 |

## V2 editorial conform (opt-in)

`make` defaults to the classic pipeline. To opt into V2 with ranked backup donors for missing intervals, pass
`--engine v2 --donor-group 1,2,3` when creating a `make` project (or edit `[make]` in `project.toml` and resume with
`python -m hybridsync make PROJECT`):

```toml
[make]
engine = "v2"
donor_groups = [[1, 2, 3]]
same_language_video = true
sync_profile = "strict"      # "strict" (40 ms) or "compatibility" (125 ms)
fill_from_video = false
speech_model = ""            # optional local faster-whisper model dir
```

- **Donor groups:** One-based indices matching `--audio` order. `[[1, 2, 3]]` keeps source 1's selected tracks and checks 2, then 3, then matching-language video audio for **missing intervals only**. Use `[[1, 2], [3, 4]]` for two independent outputs.
- **Original streams only:** Each source runs its standard alignment and sync check first. V2 reads original streams directly and never chains a synthesized fill into another. Budget temporary 8 kHz analysis data in the project work folder (~461 MB/hr per 6-channel stream).
- **Language tags & safety:** Fix inaccurate language tags before running (`video_audio_language` in `[make]` or `audio_language` in a single-language source's `[movie]`). Cross-language fills are unavailable; unresolved gaps, unsupported mid-shot switches, or conflicting timing block the mux.
- **Timing & signal solver:** Compares picture matches with channel-specific waveforms/spectral fingerprints, corrects stable bias, reuses verified drift decisions, and shifts trims up to 40 ms toward quieter speech boundaries. Non-copy V2 outputs render to 48 kHz 24-bit FLAC after linked-channel FFmpeg processor checks.
- **Visual & listening reports:** Open `reports/v2/v2_s1_a0.html` (and adjacent JSON) to filter timelines, inspect decisions/rejected fills, and audition 8 kHz dialogue previews.
- **Optional offline word checks:** Point `speech_model` to a local `faster-whisper` directory (`model.bin` + `tokenizer.json`) with the `speech` extra (or `$env:HYBRIDSYNC_SPEECH_PYTHON = 'D:\speech\Scripts\python.exe'`). Never downloads weights; compares 6-second windows around joins and surfaces mismatches as listening prompts.

## Dialogue continuity & audio QA

- **Continuity audit:** Audio-only builds check for accidental source-interval reuse (including reordered scenes), shift cuts up to 40 ms toward quiet boundaries, and flag suspected 96 ms waveform repeats at joins (blocking delivery).
- **Fills & drift:** With video fill enabled, matching-language video audio can cover short interior gaps (`> 20 ms`; `[audio] matched_fill = true` extends fills for verified same-mix sources, with `track_fill_gain_db` for measured gain). Offset drifts of 55–240 ms require seven confident measurements favouring gradual drift before applying a local tempo correction (capped at 1%; `atempo` for modest pitch-neutral stretches, Rubber Band for larger/independent pitch changes, integer resampling when pitch follows speed).
- **Codec options:** Default audio-only output is `"copy"`; set `codec = "flac"` under `[audio]` in `project.toml` for 24-bit FLAC.
- **Listening QA:** Review `reports/audio_qa.md` after every build (links up to 20 short WAV seam previews per track). To rebuild a picture-aligned source cleanly, run `python -m hybridsync synccheck --force "<source project>"` before resuming `make`.

## Documentation

- **[Usage guide](docs/USAGE.md)** — every command, `project.toml` setting, checkpoints, reports, and troubleshooting
- **[Sample agent prompts](docs/AGENT_PROMPTS.md)** — example prompts for coding agents
- **[How it works](docs/HOW_IT_WORKS.md)** — pipeline stages in detail
- **[Changelog](CHANGELOG.md)**

## Limitations

- Blu-ray PGS bitmap subtitles are not OCR'd yet (supply an `.srt` instead)
- True interlaced (non-film) video is not supported
- Speed differences outside standard PAL / NTSC film conversions are not supported
- Windows only (Windows OCR, process priorities, PowerShell installer)

## Legal

hybrid-sync works on files you already have. Use it only with media you own or are licensed to use. Released under
the [MIT License](LICENSE).
