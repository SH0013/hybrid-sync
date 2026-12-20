# How hybrid-sync works

hybrid-sync treats the problem as **mapping one release's timeline onto the other's**, decided from the *picture*
(and, for same-language releases, the sound), then proving the map is right before it writes the final file.

## Pipelines

```
make (per audio source, in a sub-project)
  probe ─► retime ─► synccheck ─► resubs ─┐
  probe ─► retime ─► synccheck ─► resubs ─┼─► final stream-copy mux ─► packet-level final check
  ...                                     ┘

audio-only
  probe ─► retime ─► synccheck ─► [resplice] ─► resubs ─► remux ─► recheck

uncut / video-cut / custom
  probe ─► fingerprint ─► align ─► gaps ─► timeline ─► match ─► audio ─► subs ─► video ─► mux ─► qa
                                     │                                     │
                              CHECKPOINT restore                   CHECKPOINT subtitles
                                (custom only)                       (bitmap subtitles)
```

## Stages

**probe** — reads both files with ffprobe and decodes samples to classify each source: film rate, PAL speed-up,
soft/hard 3:2 pulldown (`telecine_dup`), 25 fps uploads that repeat a frame each second (`pal_dup`), interlace combing
baked into an upscale, black bars, track languages (from tags, or from the file name when tags are wrong).

**fingerprint** — reduces every frame of both sources to a small picture fingerprint, so the films can be compared
frame against frame quickly. A per-file thumbnail cache (GPU decode for 4K when available) is shared by all later
picture checks.

**align** — finds, for every frame of the audio source, the matching frame of the video source: global match, then
plateaus of constant offset, then frame-exact refinement. False locks on static shots and short "jump away and back"
blips are discarded.

**gaps** — lists stretches present in only one release (missing songs, extra credits), with a contact sheet each.

**timeline** — builds the output timeline for the chosen mode. Dub-stretched shots are re-mapped shot by shot; shots
that no mapping keeps within one frame take the audio source's picture. A **sync gate** runs the QA lip-sync test at
every frame and refuses to continue if any stretch would fail.

**match** — fits crop/scale geometry and colour LUTs between the two sources from matched frames, so restored footage
blends in.

**audio** — builds the output audio track. With `codec = "copy"` the original DTS/DD/DD+ frames are passed through
bit-exact and cut only on codec-frame boundaries at scene cuts; PAL sources are slowed to film speed with pitch kept.

**subs** — reads text subtitles, or decodes DVD bitmap subtitles and OCRs them with the Windows OCR engine, applies
automatic OCR clean-ups, measures drift against the dialogue, maps the cues through the timeline, and writes a review
file for anything suspicious.

**video** — renders the picture through the timeline (inverse telecine / decimation / deinterlacing as needed, SD
cleanup and upscale for restored footage, colour LUTs) and encodes x265 10-bit in ~10 minute chunks. A chunk is tied to
its slice of the timeline, so a changed timeline re-encodes only the chunks it touched.

**mux** — writes the final MKV: track names, languages, default flags, cover art, clean metadata.

**qa** — checks the final file: stream durations, subtitle-vs-dialogue drift, end-to-end lip-sync against the audio
source's picture, and the audio *track* against the audio source's own sound (through the timeline and the speed
conform) — the last one catches errors no picture check can see.

### Audio-only stages

**retime** — measures the speed ratio from the pictures, snaps it to the standard conform (25/24, 25/23.976, …),
measures the offset every 2 s (by sound, or by picture for dubs), and cuts the audio where the releases differ: big
edits at picture cuts, small trims at the quietest spot. Each track is rebuilt in the same codec and bitrate.

**synccheck** — an independent check against the picture around every cut and every few seconds. Stretches off by more
than ~100 ms, and short "detours" whose offset jumps away from two agreeing neighbours, are re-measured densely and
re-fitted automatically; the run refuses to continue while anything is more than 125 ms off.

**resplice** (`insert_missing`) — re-inserts scenes only the audio source has: the inserted scene and the frames back to
the surrounding keyframes are encoded as one closed-GOP stream matched to the video source; everything else stays a
stream copy.

**resubs / remux / recheck** — subtitles mapped through the same segments as the audio; everything from the video source
stream-copied with the new tracks first; the final track compared with the video source's own audio.

## Safety rails

- Re-running a stage invalidates every later stage — an old render can never be muxed by mistake.
- No encode starts while the per-frame lip-sync test has failing stretches.
- Final tracks are verified byte-for-byte against the synced ones.
- Intermediates stay in `hybridsync_work` next to the input video (never the system temp folder or the repo); project folders hold only settings and reports.
