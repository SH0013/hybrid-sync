"""Audio QA gate for every pipeline: clicks / abrupt joins / dropouts / fades / length, on the DELIVERED track.

Decodes the track end-to-end (never seeks: seeked AC3/E-AC3 decodes fake offsets) and checks
  1. every known join (seams.json written by the builders) for repeated audio, possible speech interruptions,
     and clicks (max 2nd-difference in +-4 ms against the surrounding 99.9th percentile);
  2. the whole track for exact-digital-silence dropouts inside loud material and for DC / full-scale glitches;
  3. fade-in at the start and fade-out at the end (no abrupt start/stop);
  4. peak / NaN, and length against the video;
  5. (optional) lag against a reference track at ~30 points, decoded without seeking.
Result is written to reports/audio_qa.md; `ok` False means DO NOT DELIVER.
"""
import glob, json, os, subprocess
import numpy as np

SR = 48000


def _decode(path, aindex, ch, scratch=None):
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', f'0:a:{aindex}', '-vn', '-f', 'f32le',
           '-ar', str(SR), '-ac', str(ch), '-']
    if scratch:
        import tempfile
        # A single 2.5-hour 5.1 decode is over 10 GB. The mapping keeps the
        # temporary file alive only until this track's checks finish.
        with tempfile.TemporaryFile(dir=scratch) as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE)
            frames = os.fstat(f.fileno()).st_size // (4 * ch)
            if not p.returncode and frames:
                return np.asarray(np.memmap(f, dtype='<f4', mode='r', shape=(frames, ch)))
            raise RuntimeError(f'ffmpeg failed decoding a:{aindex} of {path}: {p.stderr.decode("utf8", "replace")[-400:]}')
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0 or not p.stdout:
        err = p.stderr.decode('utf-8', 'replace')[-400:].strip()
        raise RuntimeError(f'ffmpeg failed decoding a:{aindex} of {path} (rc={p.returncode}): {err}')
    raw = p.stdout[:len(p.stdout) // (4 * ch) * (4 * ch)]
    return np.frombuffer(raw, np.float32).reshape(-1, ch)


def _probe(path, aindex):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', f'a:{aindex}', '-show_entries', 'stream=channels:format=duration',
                        '-of', 'json', path], capture_output=True, text=True)
    j = json.loads(r.stdout or '{}')
    streams = j.get('streams') or []
    if not streams:
        raise RuntimeError(f'ffprobe found no audio stream a:{aindex} in {path}')
    dur = float((j.get('format') or {}).get('duration') or 0.0)
    return int(streams[0]['channels']), dur


def _d2(x):
    return np.abs(x[2:] - 2 * x[1:-1] + x[:-2])


def seam_scan(x, seams, ratio_limit=2.5):
    # calibrated on a delivered 2.4 h film: ordinary content scores up to ~2.0 at random positions, so > 2.5 is a real step
    """x (n, ch). Returns rows (t, worst_ratio, channel)."""
    rows = []
    for t in seams:
        i = int(t * SR); a, b = max(i - int(0.004 * SR), 2), min(i + int(0.004 * SR), len(x) - 2)
        ca, cb = max(i - 3 * SR, 2), min(i + 3 * SR, len(x) - 2)
        if b <= a: continue
        worst = (0.0, 0)
        for c in range(x.shape[1]):
            ctx = _d2(x[ca:cb, c]); loc = _d2(x[a:b, c]).max()
            ref = np.percentile(ctx, 99.9) + 1e-6
            if loc < 1e-3: continue                              # a step below -60 dBFS is inaudible
            worst = max(worst, (float(loc / ref), c))
        rows.append((float(t), worst[0], worst[1], worst[0] > ratio_limit))
    return rows


def dropouts(x, min_ms=2.0):
    """Runs of exact digital silence (all channels) >= min_ms with loud audio on both sides."""
    n = int(min_ms * SR / 1000); out = []
    z = np.empty(len(x), dtype=bool)
    for a in range(0, len(x), SR * 30):
        part = x[a:a + SR * 30]
        z[a:a + len(part)] = np.all(np.abs(part) < 1e-9, axis=1)
    if not z.any(): return out
    d = np.diff(np.r_[0, z.astype(np.int8), 0]); s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    for a, b in zip(s, e):
        if b - a < n or a < SR // 10 or b > len(x) - SR // 10: continue
        l = np.sqrt((x[a - 2400:a] ** 2).mean()); r = np.sqrt((x[b:b + 2400] ** 2).mean())
        if l > 0.01 and r > 0.01: out.append((a / SR, (b - a) / SR * 1000))
    return out


def edges(x):
    if not len(x):
        return float('nan'), float('nan'), 1.0, 1.0
    k = min(int(0.005 * SR), len(x))
    head = float(np.sqrt((x[:k] ** 2).mean())); tail = float(np.sqrt((x[-k:] ** 2).mean()))
    body_h = float(np.sqrt((x[SR:2 * SR] ** 2).mean())) + 1e-9 if len(x) > 2 * SR else 1.0
    body_t = float(np.sqrt((x[-2 * SR:-SR] ** 2).mean())) + 1e-9 if len(x) > 2 * SR else 1.0
    return head, tail, body_h, body_t


def lag_points(x, ref, n=30, win=2.0, rng=0.004):
    """Lag (ms) of the delivered mono mix against a reference mono mix at n points; both decoded in full."""
    m = lambda a: a.mean(1)
    out = []; R = int(rng * SR); W = int(win * SR)
    total = min(len(x), len(ref)) / SR
    lo = min(60.0, max(rng + 1.0, total * 0.1))
    hi = max(lo, total - min(60.0, max(win + rng + 1.0, total * 0.1)))
    if hi <= lo:
        return out
    for t in np.linspace(lo, hi, n):
        i = int(t * SR)
        if i - R < 0 or i + W + R > min(len(x), len(ref)):
            continue
        a = m(x[i:i + W]); b = m(ref[i - R:i + W + R])
        if a.std() < 0.003 or len(b) < W + 2 * R: continue
        c = np.correlate(b, a, 'valid'); en = np.sqrt(np.convolve(b ** 2, np.ones(W), 'valid') * (a ** 2).sum() + 1e-12)
        r = c / en; k = int(np.argmax(r)); out.append((float(t), (k - R) / SR * 1000, float(r[k])))
    return out


def _parse_hms(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        pass
    try:
        h, m, x = str(s).strip().split(':')
        return int(h) * 3600 + int(m) * 60 + float(x)
    except (ValueError, AttributeError):
        return None


def check(path, aindex=0, seam_files=(), video_dur=None, ref=None, report=None, ref_index=0, scratch=None):
    lines = []; ok = True
    try:
        ch, dur = _probe(path, aindex)
        x = _decode(path, aindex, ch, scratch) if scratch else _decode(path, aindex, ch)
    except RuntimeError as e:
        lines.append(f'FAIL: {e}')
        lines.append('RESULT: DO NOT DELIVER')
        if report:
            d = os.path.dirname(report)
            if d: os.makedirs(d, exist_ok=True)
            with open(report, 'w', encoding='utf-8') as f:
                f.write('# Audio QA\n\n' + '\n'.join('- ' + l for l in lines) + '\n')
        return False, lines
    if not len(x):
        ok = False; lines.append(f'FAIL: track a:{aindex} decoded 0 samples')
    n_nan, peak = 0, 0.
    for a in range(0, len(x), SR * 30):
        part = x[a:a + SR * 30]
        n_nan += int((~np.isfinite(part)).sum())
        peak = max(peak, float(np.abs(part).max()))
    lines.append(f'track a:{aindex}: {ch} ch, {len(x) / SR:.3f} s decoded end-to-end, peak {peak:.3f}, non-finite {n_nan}')
    # lossy codecs (AC3/E-AC3/DTS/AAC) routinely decode inter-sample peaks slightly above 1.0 (1.01-1.25);
    # only NaN/Inf or pathological glitches (> 1.5) indicate corruption
    if n_nan or peak > 1.5: ok = False; lines.append('FAIL: NaN or corrupt samples far above full scale')
    if video_dur and abs(len(x) / SR - video_dur) > 0.15:
        ok = False; lines.append(f'FAIL: track is {len(x) / SR:.3f} s, video {video_dur:.3f} s')
    h, t, bh, bt = edges(x)
    lines.append(f'start level {h:.4f} (body {bh:.4f}), end level {t:.4f} (body {bt:.4f})')
    if h > 0.25 * bh and h > 0.002: ok = False; lines.append('FAIL: the track starts abruptly (no fade-in / not silent at sample 0)')
    if t > 0.25 * bt and t > 0.002: ok = False; lines.append('FAIL: the track ends abruptly (no fade-out / not silent at the last sample)')
    seams, metadata = [], []
    for f in seam_files:
        try:
            with open(f, encoding='utf-8') as fh:
                data = json.load(fh)
                metadata.append(data)
                seams += data.get('seams', [])
        except (OSError, ValueError):
            ok = False
            lines.append(f'FAIL unreadable seam report: {f}')
    if seams or metadata:
        from .continuity import inspect
        passed, notes = inspect(x, seams, metadata, aindex, os.path.dirname(os.path.abspath(report)) if report else None)
        ok &= passed
        lines.extend(notes)
    rows = seam_scan(x, sorted(set(seams)))
    bad = [r for r in rows if r[3]]
    lines.append(f'{len(rows)} joins scanned for clicks: {len(bad)} suspect')
    for t_, r_, c_, _ in bad[:40]:
        lines.append(f'  FAIL click-like step at {t_:.3f} s (ch {c_}, {r_:.1f}x the surrounding peak steps)')
    if bad: ok = False
    if not seam_files: lines.append('note: no seams.json found, joins were not individually scanned')
    dr = dropouts(x)
    lines.append(f'{len(dr)} digital-silence dropouts inside loud audio')
    for t_, ms in dr[:30]: lines.append(f'  FAIL dropout {ms:.1f} ms at {t_:.3f} s')
    if dr: ok = False
    if ref:
        rch, _ = _probe(ref, ref_index); rx = _decode(ref, ref_index, rch)
        lp = lag_points(x, rx)
        good = [abs(l) for _, l, c in lp if c > 0.8]
        worst = max(good, default=0.0)
        lines.append(f'lag vs reference: {len(good)}/{len(lp)} matched points, worst {worst:.2f} ms (corr > 0.8 only)')
        if not good:
            ok = False; lines.append('FAIL: reference track did not correlate at any tested point')
        elif worst > 3.0:
            ok = False; lines.append('FAIL: delivered track drifts from the reference by more than 3 ms')
    lines.append('RESULT: ' + ('PASS' if ok else 'DO NOT DELIVER'))
    if report:
        d = os.path.dirname(report)
        if d: os.makedirs(d, exist_ok=True)
        with open(report, 'w', encoding='utf-8') as f:
            f.write('# Audio QA\n\n' + '\n'.join('- ' + l for l in lines) + '\n')
    return ok, lines


def video_duration(path):
    """Video stream duration (s). Matroska streams omit stream=duration ('N/A') and store stream_tags=DURATION or format=duration."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                        '-show_entries', 'stream=duration:stream_tags=DURATION:format=duration', '-of', 'json', path],
                       capture_output=True, text=True)
    try:
        j = json.loads(r.stdout or '{}')
    except ValueError:
        return None
    streams = j.get('streams') or []
    if streams:
        s = streams[0]
        for cand in (s.get('duration'), (s.get('tags') or {}).get('DURATION')):
            v = _parse_hms(cand)
            if v is not None and v > 0:
                return v
    return _parse_hms((j.get('format') or {}).get('duration'))


def gate(final, work, reports_dir, track_specs=None):
    """Run after the final mux of ANY pipeline: scan every synced audio track of `final`, write
    reports/audio_qa.md, return (ok, lines).
    track_specs: optional list of (aindex, seam_files) for multi-track outputs; defaults to [(0, all *.seams.json in work)]."""
    vdur = video_duration(final)
    if track_specs is None:
        seams = sorted(glob.glob(os.path.join(work, '**', '*.seams.json'), recursive=True))
        track_specs = [(0, seams)]
    all_ok = True
    all_lines = []
    for aindex, seams in track_specs:
        import shutil
        scratch = work if work and os.path.isdir(work) and vdur and shutil.disk_usage(work).free > vdur * SR * 4 * 10 else None
        ok, lines = check(final, aindex, seams, vdur, None, os.path.join(reports_dir, f'audio_qa_a{aindex}.md'),
                          scratch=scratch)
        all_ok &= ok
        all_lines += lines[:-1]
    all_lines.append('RESULT: ' + ('PASS' if all_ok else 'DO NOT DELIVER'))
    report = os.path.join(reports_dir, 'audio_qa.md')
    os.makedirs(reports_dir, exist_ok=True)
    with open(report, 'w', encoding='utf-8') as f:
        f.write('# Audio QA\n\n' + '\n'.join('- ' + l for l in all_lines) + '\n')
    from . import ledger                                     # bind the verdict to these exact bytes (deliver-check)
    ledger.record_verdict(final, all_ok, 'audio QA gate', all_lines, report)
    return all_ok, all_lines


def default_seams(file, work_dir=None):
    """Joins to scan when --seams is not given: a project's work folder (--dir) searched recursively, else only the
    *.seams.json files right next to the file. Never the video folder's subfolders: there hybridsync_work holds every
    other film's joins (Example encode: 114 foreign joins were scanned in an untouched Blu-ray track -> false FAIL)."""
    if work_dir: return sorted(glob.glob(os.path.join(glob.escape(work_dir), '**', '*.seams.json'), recursive=True))
    return sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.abspath(file))), '*.seams.json')))


def run_cli(args):
    seams = args.seams or default_seams(args.file, args.dir)
    ok, lines = check(args.file, args.track, seams, video_duration(args.file), args.ref, args.report)
    print('\n'.join(lines))
    from . import ledger                                     # bind the verdict to these exact bytes (deliver-check)
    ledger.record_verdict(args.file, ok, f'audio-qa track a:{args.track}' + (' vs reference' if args.ref else ''),
                          lines, args.report)
    raise SystemExit(0 if ok else 2)
