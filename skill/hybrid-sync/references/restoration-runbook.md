# Restoration runbook: DVD/HD fills, AI upscales, masters, size-capped encodes

Recipes learned by hand on DVD + WEB-DL hybrids (first written as another agent's private notes, moved here so every
agent reads one copy). The CLI gates come first: `brief` (with its whole-film source scan), `plan-check`, the frame scan
in `fast-check`, `approve-fast-check`, `deliver-check`. Nothing here replaces them; this is how to pass them.

Corrections to the original notes are marked **(corrected)**.

## 0. Before any compute
All questions go into the brief in one batch (cut and titles, active area, enhancement policy, size cap, tracks,
subs, chapters, grade). The source scan in the brief lists interlaced, field-blended, dropped/repeated-frame and
mixed-cadence stretches for the WHOLE film; each needs a `scan_plan` the user agreed to. **(corrected)** The original
notes checked 4-6 timestamps by hand; that missed a field-blended DVD and a 4K master's two 25/24 reels.

## 1. DVD and interlaced sources
- `fps=24000/1001` without `decimate` drops by timestamp, not the duplicate: 25% duplicates (skip-freeze 6x a second)
  whenever a cut shifts the 3:2 phase.
- Pure 3:2 hard telecine: `fieldmatch=order=tff:combmatch=full,bwdif=mode=send_frame:deint=interlaced,decimate=cycle=5,fps=24000/1001,crop=W:H:X:Y,setsar=1`.
- Field-blended (PAL<->NTSC) stretches stay combed after that chain (a field-blended DVD: 27% of frames). The scan reports the
  share left after IVTC; test a stronger chain on those windows. **Never** halve vertical resolution for the whole film
  (`scale=...:576,estdif`) to hide it: it softens every progressive frame.
- HD files with baked-in SD combing on a few percent of frames: fix only the combed frames (+-1 frame), selected by a
  whole-film comb scan; progressive frames stay untouched.
- Motion check on a processed clip: duplicates <= 5 per 119 frames and no reversals; `decimate` can end 1 frame short
  at EOF (pad one frame with mkvmerge rather than re-decode).

## 2. AI upscaling (Topaz Video AI, Windows + NVIDIA)
- Judge models on 100% crops of faces/eyes and one textured/macroblocked shot, never on thumbnails.
- Natural detail: `ahq-12` (`scale=1, blend=0.35`) for HD cleanup; SD fills: `setsar=1,deblock=filter=weak:block=8,tvai_up=model=ahq-12:scale=0:w=W:h=H:blend=0.25:device=0:vram=0.80:instances=0,scale=W:H:flags=lanczos,setsar=1`.
- Avoid `prob-4` with low blend on faces (plastic eyes) and `estimate=0` on macroblocked DVDs. `ghq-5` looks natural
  but runs ~3 fps (impractical for a feature).
- Topaz CLI: set `TVAI_MODEL_DIR` and `TVAI_MODEL_DATA_DIR` to its models folder; `instances=0` (ahq/amq crash with 1);
  `setsar=1` BEFORE `tvai_up`; its ffmpeg has no libx264 (use `hevc_nvenc ... -profile:v main10 -pix_fmt p010le`).
- Topaz tags `bt470bg`/unknown primaries: always write explicit BT.709 tags.
- Only upscale the DVD frames the timeline uses (+-24 frames, bridge gaps <= 96); plain Lanczos for the rest.

## 3. Frame interpolation and frame repairs
- **(corrected)** a once-a-second green pulse came from Topaz interpolated frames in a different colour matrix
  (BT.601 vs 709). In the A/B test ffmpeg `minterpolate` (mci, aobmc) beat Topaz `apo-8` and stays in the same
  matrix. Whatever the tool, match each new frame's Y/U/V means to the mean of its neighbours and check
  `dist(mid, prev) + dist(mid, next) <= 1.25 * dist(prev, next)`.
- **Never** cut frame-indexed windows with `-ss` before `-i` for a splice: container seek rounding shifts the window
  (case 0:52: a jump forward and snap back once a second). Take neighbours from one sequential decode.
- The frame scan in `fast-check` catches all three (jump-and-back, colour pulse, flashes) on every frame.

## 4. Grade
Keep the majority source's grade (`[video] grade = "video"`); `plan-check` refuses a re-grade the brief did not ask
for. Grade only the fills, from aspect-matched frame pairs, with black/white-anchored monotonic per-channel curves (or a
black-anchored regularised 3x3 checked on held-out shots). Unanchored polynomials lift blacks and turn saturated
red/gold titles magenta; `plan-check` refuses LUTs that lift black or the shadows. Look at a black title card, a skin
close-up and a seam before `fast-check`.

## 5. Masters
- Long GPU passes in packet-count-checked chunks, resumable.
- Never mkvmerge-append HEVC chunks from different encoders/presets (one CodecPrivate: CABAC errors on seek). Use one
  binary + preset, or decode every chunk into ONE rawvideo pipe feeding one encoder (tag the pipe's input range:
  see RULES.md). >100 files: `mkvmerge @options.json`.
- Seek audit: `ffmpeg -v error -ss T -i master -t 3 -f null -` at 5 points, stderr must be empty.
- Processed masters can shift by a constant frame (`estdif`/`streamselect` latency): refresh fingerprints and re-run
  `align` on the FINAL masters before `fast-check`.

## 6. Size-capped 2-pass x265
- Budget: `video_bps = (target_bytes - audio - subs - covers - ~20 MB) * 8 / seconds`, target ~200 MB under a decimal
  GB cap. Never bigger than the source unless the user asks.
- Encode from the approved `work/video_fast.mkv`; run with `cwd = work dir` so `stats=x265_2pass.log` needs no drive
  colon escaping; `no-slow-firstpass=1` on pass 1; write a `pass1.done` marker; BT.709 tags on the container AND in
  x265 VUI (`colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited`); output packets == timeline frames.

## 7. Mux and final checks
- `mux` drops chapters: add them mapped to the OUTPUT timeline (`mkvpropedit --chapters`); deliver-check refuses a
  file without chapters unless the brief says the user accepted none.
- DVD-OCR subs: title the track "English", not "[WEB-DL]".
- ISO title to clean MKV: `ffmpeg -f dvdvideo -preindex 1 -title N -i disc.iso`, then mkvmerge with chapters.
- `audio-qa` decodes the whole 5.1 track to RAM (~12 GB for 3 h): run it when RAM is free; never report it as run if
  it did not finish.
- Delete only the temporary `[FAST CHECK].mkv`; offer, never silently do, cleanup of `hybridsync_work`.
