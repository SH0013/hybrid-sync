# Changelog

## Unreleased — one behaviour for every agent

- `RULES.md` + `AGENTS.md` / `GEMINI.md` / `CLAUDE.md`: the same mandatory rules for Claude Code, Codex and Antigravity
- Work files only in `<video folder>\hybridsync_work` (new `workroot.py`); the system temp folder and the repo are refused;
  TEMP/TMP of child processes (ffmpeg, x265) are redirected there. `doctor` command shows the resolved folder and which
  copy of the code is running (installed copies are snapshots; `install.ps1` now also installs the rules)
- Unified output name (with the source tag, e.g. `AMZN WEB-DL`), metadata and cover art for full, `make` and audio-only
  (`naming.py`)
- `reports/gaps.html` (contact sheets) now also for `make` and audio-only
- Bit-exact audio path (`make`, audio-only): equal-power crossfade at every cut, fill and silence join for AC3/E-AC3 and
  fade-in/out of the track ends; seam lists in `*.seams.json`
- `audio-qa` gate (`audioqa.py`), run automatically at the end of `run` and `make`: click scan at every join, dropouts,
  abrupt start/end, length, peak, optional lag against a reference; `DO NOT DELIVER` on failure
- QA verdicts are bound to the checked file (`ledger.py`): every QA run stores its result with the file's size and a
  hash of its first/last 4 MiB in `hybridsync_work\qa_verdicts`. New `deliver-check --file F` exits 0 only if the newest
  verdict for exactly those bytes is a PASS (a rename keeps it; a re-mux after QA is refused)
- Per-film decision record: `note --video V --confirmed/--rejected/--unverified "..." --evidence "..."` (evidence
  required for confirmed/rejected, `--supersedes N` replaces an entry), `decisions --video V`; printed by `status`,
  `doctor --video` and at the start of `make`, so every agent and session sees what earlier work established
- `RULES.md`: output standard (one uniform frame rate, keep the majority video's grade, subtitles + chapters)
- Up-front brief (`brief.py`): `brief --video V --audio A...` probes every source and writes every question for the user
  (roles, true frame rate per source, output rate, grade, crop, languages, fills, subs, chapters, logo, size);
  `make`, `run`, `cadence-repair` and `mask --render` refuse until it is answered and confirmed by the user, listing
  all open questions at once
- `deliver-check` also enforces the output standard: one constant frame rate at the brief's rate (per-frame timestamp
  steps + 10 s rate windows catch repeats, drops, 25-in-23.976 and 24.000-in-23.976 pieces), subtitles and chapters
  unless the user accepted none
- Gates added after whole-film encode postmortem (two days of encodes on sampled checks):
  - `brief` scans every picture source across the whole film (`sourcescan.py`: interlacing and what standard IVTC
    leaves, per-stretch drop/repeat cadence, baked-in duplicates); each finding needs a `scan_plan` before work starts
  - `plan-check` (`gates.py`), run before every render: flashes of the other source, switch storms, rewinds, long
    freezes, skip+freeze detours, a re-grade of the majority source the brief did not ask for, LUTs that lift black
  - `frame-scan` (`framescan.py`): every frame decoded once; flashes, jump-and-back, once-a-second colour/motion
    pulses. With a project, flashes on consecutive frames of one source (the edit's own flash cuts) are listed, not
    failed; shot cuts on the beat are not pulses. `fast-check` runs it; the quality encode waits for a PASS and `approve-fast-check` by the user;
    `deliver-check` needs a frame-scan PASS for the exact bytes as well as audio QA
  - `skill/hybrid-sync/references/restoration-runbook.md`: DVD IVTC, Topaz, frame repair, master and 2-pass recipes,
    with updated restoration recipes; installed by `install.ps1`
- Re-encoded / time-stretched audio path (e.g. a 25 fps dub onto a 24 fps picture): holes under 1 s are bridged with
  the audio source's own sound (equal-power), longer fills and silences crossfade 80 ms, the track fades in 20 ms / out
  120 ms, and it writes its `*.seams.json` (before: 5 ms fades into digital silence and an abrupt end)
- `[make] fill_from_video = true`: fill footage an audio source lacks with the video's own audio even in another
  language (only when the user asks)
- Fixed: `make` stages refused the work folder as "the system temp folder" (child processes inherited the redirected
  TEMP); the `make` audio QA gate scanned other films' seams from the shared work root instead of this film's
- Tests: `python -m unittest discover tests`

## 0.2.0 — first public release

- `make`: one command for any number of audio sources onto one picture, no video re-encode; packet-level final check
- `synccheck`: whole-file picture audit around every cut and every few seconds, automatic dense re-fit of stretches that
  are off, refusal while anything is > 125 ms off
- Audio-only mode with speed conform, trim cuts, bit-exact passthrough for dubs, and optional re-insertion of missing scenes
- Full hybrid modes (`uncut`, `video-cut`, `custom`) with scene restoration, colour matching, SD cleanup, x265 10-bit chunked encode
- Dubbed sources: shot-by-shot re-mapping of re-timed shots, per-frame lip-sync gate
- Frame-rate handling: PAL conform with pitch restore, inverse telecine, decimation of repeated-frame uploads
- DVD bitmap subtitles: decode + Windows OCR + automatic clean-up + drift correction + review file
- QA: lip-sync of the final file, audio track vs the audio source's own sound, durations, subtitle drift
- `fast-check` render for checking sync before the real encode
- Experimental restoration commands (`repair-scan`, `dust-scan`, `dust-check`, `ref-map`, `ref-prepare`)
- Agent skill (`skill/hybrid-sync`) with installer
