# Sample prompts for an AI agent

With the skill installed (`powershell -File install.ps1 -SkillsDir "$HOME\.claude\skills"`), you can drive
hybrid-sync in plain language from Claude Code or any agent that loads skills. The skill tells the agent which commands
to run, when to stop and ask you, and how to read the reports. It is told never to edit the pipeline or improvise
ffmpeg fixes: if something fails, it shows you the exact message.

The paths and titles below are placeholders.

---

## Everyday jobs

### Sync one DVD's audio onto a better picture

> Sync the audio from `D:\Movies\Movie (2008) DVD.mkv` onto the 4K picture in `D:\Movies\Movie (2008) 2160p.mkv`.
> The film is *Movie*, 2008, originally in Tamil.

The agent runs `make --video … --audio … --title "Movie" --year 2008 --default-lang tam`, reports what `probe`
detected (e.g. "DVD is PAL 25 fps, conformed to 23.976 with pitch restored"), quotes the `synccheck` result, and gives
you the final file path and track list.

### Several languages in one file

> Make one file with the 4K picture and both the Tamil and Telugu DVD tracks. Tamil is the original language and
> should be the default. Use the Tamil DVD's subtitles.

→ `make` with two `--audio` options in that order, `--default-lang tam --subs-from 1`.

### Drop the video's own audio

> Same as before, but leave out the 4K file's Hindi dub — I only want the DVD tracks.

→ adds `--drop-video-audio` (the agent only does this when you ask).

### No re-encode, ever

> Just sync the audio, don't touch the video. Keep the WEB-DL as it is.

→ `make` (or `init --mode audio-only`). The agent tells you plainly whether the audio could be copied bit-exact or had
to be re-encoded once because the speeds differ.

---

## Full hybrids

### Restore everything

> Build an uncut hybrid: picture from the Blu-ray, full runtime of the DVD, restore every scene the Blu-ray is missing.

→ `init --mode uncut`, then `run`. Before the long encode the agent confirms `check-sync` reports 0 failing stretches.

### Let me choose the scenes

> Show me which scenes the Blu-ray is missing and let me pick which ones to put back.

→ `init --mode custom`, `run` until `CHECKPOINT restore`, then a table of gap ids with what each contact sheet shows
("song in the mountains", "end credits"), and it asks which ids to restore.

### Put back songs a dub cut

> The dubbed YouTube rip is missing two songs compared to the DVD. Keep the rip's picture but put the songs back from
> the DVD.

→ `audio-only` project with `[output] insert_missing = true`. The agent tells you only the inserts were re-encoded and
asks you to look at both ends of each insert.

---

## Checking and fixing

| Prompt | What the agent does |
|---|---|
| "Proofread the OCR'd subtitles." | Reads `subs_review.tsv`, fixes OCR slips only (no rewording), applies them with `subs-apply`, lists any line it could not settle |
| "What does the QA report say?" | Summarises `qa.md` / `final.md`: PASS or what needs attention, runtime, tracks |
| "Lip-sync looks late around 1:12:30." | Runs `check-sync` / looks at `synccheck.md` for that spot, renders a `preview` there, and reports — it does not hand-edit segments |
| "The audio is consistently about 40 ms early." | (audio-only) sets `[audio] offset_ms = 40`, re-runs `retime` and `remux` |
| "Show me a minute around the interval." | `preview --start <s> --seconds 60` |
| "Is it safe to start the encode?" | Confirms `timeline.md` and `check-sync` both show 0 failing stretches; offers `fast-check` |
| "Where is it up to?" | `status` |
| "The 4K file's own audio drops out at 45:10." | Asks you for a repaired copy of that track and lists it in `[make] video_audio_fixed` |
| "Add a poster as cover art." | Asks before downloading anything, then saves it as `cover.jpg` in the project folder |

---

## Decisions the agent will ask you about

1. Which file has the **picture** and which has the **audio/language** (if not obvious).
2. Title, year and the **original language**.
3. The **mode** (for full hybrids): `uncut`, `video-cut`, `custom` or `audio-only`.
4. In `custom` mode: **which scenes to restore**.
5. Any subtitle lines it could not resolve.
6. Permission before downloading cover art.

## Tips

- Long stages (fingerprinting, alignment, the x265 encode) take minutes to hours; ask the agent to run them in a
  terminal that can keep running, and to resume with the same command if interrupted.
- If you change something, ask for `check-sync` (seconds) rather than a new encode (hours).
- The work folder is `hybridsync_work` next to the video; keep it until you are happy with the result, then delete it.
