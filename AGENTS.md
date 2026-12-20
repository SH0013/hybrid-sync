# Agent instructions (every agent)

`python -m hybridsync` builds hybrid movie files. The CLI refuses unsafe states itself (missing tools, work folder in
temp or this repo, no `--default-lang`, no confirmed `brief` before a long job, sync failures before an encode, a failed
audio QA gate, a `deliver-check` failure): do what its messages say. Step 1 of every job: `brief`, all questions at once.

1. Use its commands (list: `hybridsync/__main__.py` docstring). Do not edit pipeline code or hand-roll ffmpeg for a step
   a command covers; if you must, tell the user first. Match the effort to the change: a metadata edit (track order,
   default, titles, rename) is `retag` + `deliver-check`, with no analysis, tests or re-run.
2. Your own helper files also go in `<video folder>\hybridsync_work\`, never in temp or this repo.
3. Never deliver on `DO NOT DELIVER`. Never claim a check you did not run.
4. Ask the user first before downloading anything, dropping the video's own audio, or filling a dub's gaps with
   another language (`[make] fill_from_video`).
5. Kill only processes you started: other sessions run jobs too.
6. Domain rules: `RULES.md`. Workflow: `skill/hybrid-sync/SKILL.md`.
7. A recurring mistake becomes a test or a refusal in code, not more prose.
