# hybrid-sync domain rules (judgment calls no check can make)

Everything checkable is enforced by the CLI and `tests/` (work folder, naming, metadata, crossfades/fades, the audio QA
gate, sync gates before an encode). These are the decisions left to you.

## Before any long job
`brief` first: ask the user ALL its questions in one message; set `confirmed_by_user` only after they approve. A doubt
found mid-run means a missed question: stop and ask, never guess and keep computing. Every source-scan finding needs a
`scan_plan` the user agreed to. `approve-fast-check` only after the user watched the fast-check file and said yes.

## Output standard
- Production grade: no join, jump or glitch a viewer would notice.
- Measure each source's TRUE frame rate (DVDs are normally 23.976, some 25 PAL) and conform all to one output rate.
- Keep the grade of the video that makes up most of the film unless the user asks; match other pieces to it.

## Sync
- Dubs (the video's audio is another language): align by PICTURE (`make` default). Use `--align auto` only when both
  releases carry the same mix.
- A release's own audio/picture lock is not proof. If two releases disagree by more than 40 ms, show the user short test
  clips and let them pick; never pick silently.
- Picture or fill switches from another release happen only at shot cuts. If the pipeline reports a mid-shot switch, or
  a hand-built step would need one, tell the user where.
- Fix spots on the timeline and prove them with `check-sync`; never use an encode as a test. Re-read `project.toml`
  right before a long run: other sessions edit it.

## Verifying by hand
- Decode tracks whole; never `-ss` seek into AC3/E-AC3 (seeks fake 1-2 ms offsets and start up to 170 ms late).
- A click the gate flags at a join can be the source's own sound: align the source on the audio AFTER the join and
  compare before repairing.
- Check a 25 fps source for a 25/24 speed-up by music tuning (about -29 cents around A=440). Undo it with
  `asetrate` = 24/25 of that track's own sample rate (never a hard-coded 46080), then resample.

## Hand-built recipes (only when no command covers it; tell the user first)
- Hand-made FLAC: `-sample_fmt s32 -bits_per_raw_sample 24` (s16 rounds near-silence to zero = gate dropouts).
- Hand-made AC3: trim the encoder's 256-sample lead-in (`atrim=start_sample=256`), keep the source dialnorm.
- Never use generative speech restoration (Resemble Enhance, VoiceFixer...) on Indian-language dialogue; only
  turn-down tools (separation, de-echo, denoise) and plain DSP. Check every clean-up per 0.5 s for music that vanished.
- Grade matching: fit a 3D LUT on shots shared with the official reference, cross-check on shots it was not fitted on.
  Topaz `details` (GUI "Improve detail") invents faces: keep it <= 0.1. Test clips with zoomed faces before a full run.
- Roll (tilt) correction always crops (~9% at 2 deg): show the user the cost and a test first; measure lines on both
  sides of the picture; never rotate credits or graphics.

## What the film taught you
Record measured facts, rejected ideas and open doubts with `note`; read `status` first. One film's fact is not a rule.

## Report
`deliver-check --file FINAL` last (after any rename/re-mux); only exit 0 is deliverable. Then report: output path, what was filled/cut (seconds), the `synccheck` result line, the audio QA result, and anything
the checks could not prove (e.g. a 1-frame A/V difference between releases) with what you chose.
