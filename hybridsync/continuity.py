"""Audio-only edits. Times are seconds on the output clock unless marked source."""
import numpy as np

SR = 48000


def audit(spans, tolerance=0.001):
    """Sort by source time, so a moved scene is legal but using it twice isn't.
    Each span is (source start, source end, output start). Excludes fade handles.
    """
    end = -float('inf')
    for a, b, at in sorted(spans):
        overlap = min(end, b) - a
        if overlap > tolerance + 1e-8:
            raise SystemExit(f'DO NOT DELIVER: source audio repeated for {1000 * overlap:.1f} ms '
                             f'at output {at:.3f} s (source {a:.3f} s). Check edit boundaries.')
        end = max(end, b)


def ambience(left, right, n):
    """Quiet, phase-randomised room tone. Never loop a syllable. Share phase
    across channels, retain spectral colour and keep silent channels silent."""
    ref = np.concatenate((left[-4800:], right[:4800])).astype(np.float32)
    ref -= ref.mean(axis=0)
    size = max(n, len(ref))
    spectrum = np.fft.rfft(ref, n=size, axis=0)
    phase = np.random.default_rng(n).uniform(-np.pi, np.pi, (len(spectrum), 1))
    bed = np.fft.irfft(spectrum * np.exp(1j * phase), n=size, axis=0)[:n]
    peak = np.sqrt(np.mean(ref ** 2, axis=0)).max()
    return (bed * np.sqrt(size / len(ref)) * min(0.15, 0.003 / max(peak, 1e-8))).astype(np.float32)


def bridge(tail, head, left, right, a=None, b=None):
    """Continuation/pre-roll can be the next/previous word. Allow only a
    sub-phoneme fade at each edge, respecting the original onset guards."""
    n = len(tail)
    out = ambience(left, right, n)
    k = min(n // 2, SR // 100)
    l = min(k, max(1, a)) if a is not None else k
    r = min(k, max(1, n - b)) if b is not None else k
    for dst, src, count in ((out, tail, l), (out[::-1], head[::-1], r)):
        if count:
            w = np.cos(np.arange(count) * (np.pi / 2 / count))[:, None]
            dst[:count] = dst[:count] * (1 - w) + src[:count] * w
    return out


def boundaries(segs):
    previous = None
    for i, (_, _, s) in enumerate(segs):
        if s is None:
            continue
        if previous is not None:
            yield previous, i
        previous = i


def matched_fills(segs, r, ref, src, sr, lead=0.):
    """For a verified same mix, surround uncertain edits with matching audio.
    A quiet spot alone can be seconds away from the true discontinuity. Keep
    the timeline intact outside the two closest confirmed matching windows.
    """
    from .synccheck import band_features, spectral_lags
    out = list(segs)
    for i, j in reversed(list(boundaries(segs))):
        a, p, s = out[i]
        q, b, t = out[j]
        if not .09 <= abs(t - s) <= .95 or q-p > 1 or j > i+2:
            continue
        def anchor(edge, sign, shift, available):
            # 1.2 s evidence around the proposed fade, search +/-0.8 s.
            for distance in np.arange(.75, min(10., available - .6), .25):
                centre = edge + sign * distance
                lo = round((centre - 1.5) * sr)
                hi = lo + 3 * sr
                idx = (np.arange(lo, hi) + shift * sr) * r - lead * sr
                if lo < 0 or hi > len(ref) or idx[0] < 0 or idx[-1]+1 >= len(src):
                    continue
                k = idx.astype(int)
                x = src[k] + (src[k+1]-src[k]) * (idx-k)
                m = spectral_lags(band_features(x, sr), band_features(ref[lo:hi], sr), [.9],
                                  win=1.2, reach=.8).get(.9)
                if m and abs(m[0]) <= .055 and m[1] >= .68:
                    return float(centre)
        l = anchor(p, -1, s, p-a)
        h = anchor(q, 1, t, b-q)
        if l is not None and h is not None:
            out[i:j+1] = [(a, l, s), (l, h, None), (h, b, t)]
    return out


def ramps(segs, measure):
    """Accept only well-supported continuous drift. Compare against a hard edit
    at ANY sample boundary, not just the proposed cut. The endpoints stay fixed.
    measure(centre, guess) returns an unambiguous offset or None."""
    result = []
    if measure is None:
        return result
    for i, j in boundaries(segs):
        a, p, s = segs[i]
        q, b, t = segs[j]
        delta = t - s
        if not 0.055 <= abs(delta) <= 0.24:
            continue
        # Do not swallow separate missing footage or slide a moved block.
        if j > i + 2 or abs((q - p) - max(0., -delta)) > .001:
            continue
        mid = (p + q) / 2
        half = min(15., mid - a - 0.5, b - mid - 0.5)
        if half < 7 or abs(delta) > 0.02 * half or (result and mid - half <= result[-1]['end'] + 0.5):
            continue
        fractions = (np.arange(7) + 0.5) / 7
        expected = s + fractions * delta
        values = [measure(float(mid + (2 * f - 1) * half), float(g)) for f, g in zip(fractions, expected)]
        if None in values:
            continue
        err = np.abs(np.array(values) - expected)
        step = min(np.mean((np.array(values) - np.where(np.arange(7) < k, s, t)) ** 2) for k in range(8))
        if err.max() > 0.025 or np.mean(err ** 2) >= 0.35 * step:
            continue
        result.append(dict(start=mid - half, end=mid + half, shift=s, tempo=1 + delta / (2 * half),
                           first=i, last=j, residual_ms=float(err.max() * 1000)))
    return result


def apply_ramps(segs, plans):
    """Replace each proven drift step with a single continuous source read."""
    out = list(segs)
    for plan in reversed(plans):
        i, j = plan['first'], plan['last']
        a, _, s = out[i]
        _, b, t = out[j]
        l, h = plan['start'], plan['end']
        out[i:j + 1] = [(a, l, s), (l, h, s), (h, b, t)]
    return out


def place_cuts(segs, env, ratio, plans):
    """Move an edit by at most 40 ms, only when BOTH source boundaries
    are quiet together. Never move an approved fill or a reordered block."""
    out, edits = list(segs), []
    protected = {p['first'] for p in plans}
    for i, j in boundaries(out):
        a, p, s = out[i]
        q, b, t = out[j]
        if i in protected or j > i + 2 or q - p >= 1 or min(p - a, b - q) < 0.2:
            continue
        if q + t < p + s - 0.001 or (j == i + 1 and abs(t - s) < 0.001):
            continue
        ends = [round(100 * ratio * x) for x in (p + s, q + t)]
        if min(ends) < 8 or max(ends) + 8 >= len(env):
            continue
        def score(d):
            return max(float(env[k + d - 1:k + d + 2].max()) for k in ends)
        choices = [d for d in range(-4, 5) if abs(d) <= 4 * ratio]
        best = min(choices, key=lambda d: score(d) + 0.03 * abs(d))
        # log10 RMS. Require a 9 dB improvement and a quiet destination.
        if score(best) > -2 or score(best) > score(0) - 0.45:
            continue
        dt = best / (100 * ratio)
        out[i] = a, p + dt, s
        out[j] = q + dt, b, t
        if j == i + 2:
            out[i + 1] = p + dt, q + dt, None
        edits.append(dict(at=p, moved_ms=dt * 1000))
    return out, edits


def dialogue(x):
    """FFmpeg's standard decoded 5.1/7.1 order has FC at index two."""
    if x.shape[1] >= 6 and np.max(np.abs(x[:, 2])) > 0.001:
        return x[:, 2]
    return x[:, :2].mean(axis=1)


def content(x):
    """Conservative listening cues, not speech recognition. Look for
    syllabic modulation, voice-band power and simultaneous surround activity."""
    n = len(x) // 960
    if n < 4:
        return 'unknown'
    blocks = dialogue(x[:n * 960]).reshape(n, 960)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    lo, hi = np.percentile(rms, [15, 90])
    if hi < 0.001:
        return 'quiet'
    power = np.abs(np.fft.rfft(blocks * np.hanning(960), axis=1)) ** 2
    band = power[:, 2:70].sum() / max(power.sum(), 1e-12)
    if band > 0.55 and hi > max(0.005, lo * 2):
        if x.shape[1] >= 6 and np.mean(x[:, :2] ** 2) > 0.2 * hi ** 2:
            return 'mixed speech'
        return 'speech'
    if np.mean(power.max(axis=1) / (power.sum(axis=1) + 1e-12)) > 0.15:
        return 'tonal/music'
    return 'background'


def repeated(x, at):
    """Find a distinctive waveform repeated across a seam. Search both
    directions for a 96 ms patch, allowing 1 s of lag. Reject periodic tones
    and repeated beats with competing matches. Return lag and correlation."""
    centre = round(at * SR)
    radius = SR * 6 // 5
    if centre < SR // 10 or len(x) - centre < SR // 10:
        return None
    start = max(0, centre - radius)
    mono = dialogue(x[start:centre + radius]).astype(np.float64)
    # Low-pass before decimation. Refine at sample precision for arbitrary
    # codec delays, including non-integral milliseconds.
    step, width = 6, 768
    size = len(mono) // step
    y = mono[:size * step].reshape(size, step).mean(axis=1)
    mid = (centre - start) // step
    for z, m, full in ((y, mid, mono), (y[::-1], size - mid, mono[:size * step][::-1])):
        for pad in (0, 320):
            end = m - pad
            if end < width or m + width > len(z):
                continue
            ref = z[end - width:end]
            ref = ref - ref.mean()
            energy = ref @ ref
            if energy < width * 0.003 ** 2:
                continue
            search = z[m:end + 8001]
            if len(search) < width:
                continue
            sums = np.r_[0., search.cumsum()]
            sq = np.r_[0., (search * search).cumsum()]
            var = sq[width:] - sq[:-width] - (sums[width:] - sums[:-width]) ** 2 / width
            scores = np.correlate(search, ref) / np.sqrt(energy * np.maximum(var, 1e-12))
            k = int(np.argmax(scores))
            if scores[k] < 0.72 or np.any(scores[np.abs(np.arange(len(scores)) - k) > 40] > scores[k] - 0.08):
                continue
            first = full[(end - width) * step:end * step]
            for pos in range((m + k) * step - 3, (m + k) * step + 4):
                second = full[pos:pos + len(first)]
                if len(second) != len(first) or second.std() < 0.002:
                    continue
                corr = float(np.corrcoef(first, second)[0, 1])
                if corr > 0.96:
                    return (pos - (end - width) * step) / SR, corr
    return None


def audit_timeline(rows, samples):
    """Check the actual decoded length and each donor separately after mux."""
    groups = {}
    cursor = 0
    for r in rows:
        if (r.get('error') or r.get('start') != cursor or r.get('end', -1) <= cursor
                or not all(k in r for k in ('file', 'stream', 'source_start', 'source_end', 'rate'))):
            raise SystemExit('DO NOT DELIVER: invalid V2 source map')
        expected = (r['end'] - cursor) * r['rate'] * r.get('tempo', 1.) / SR
        if abs(r['source_end'] - r['source_start'] - expected) > 1/SR:
            raise SystemExit('DO NOT DELIVER: V2 source duration differs from the plan')
        key = (r['file'], r['stream'])
        groups.setdefault(key, []).append((r['source_start'], r['source_end'], cursor/SR))
        cursor = r['end']
    if cursor != samples:
        raise SystemExit(f'DO NOT DELIVER: V2 planned {cursor} samples, decoded {samples}')
    for spans in groups.values():
        audit(spans, tolerance=1/SR)


def inspect(x, seams, metadata, track, directory=None):
    """Audit the edit plan and the decoded delivery independently."""
    lines, failed, clips = [], False, []
    ramps, moved, bridges, cuts = [], [], [], []
    audited = 0
    for data in metadata:
        try:
            audit(data.get('source_spans', []))
            audit(data.get('packet_spans', []), data.get('frame_s', 0.001))
            if 'timeline' in data:
                audit_timeline(data['timeline'], len(x))
                audited += len(data['timeline'])
                cuts.extend(row['start']/SR for row in data['timeline'][1:])
            audited += len(data.get('source_spans', []))
        except SystemExit as e:
            failed = True
            lines.append(f'FAIL {e}')
        ramps.extend(data.get('ramps', []))
        moved.extend(data.get('moved', []))
        spans = data.get('source_spans', [])
        for prev, curr in zip(spans, spans[1:]):
            if abs(prev[1] - curr[0]) > 0.02:
                cuts.append(curr[2])
        bridges.extend(b[0] if isinstance(b, (tuple, list)) else b for b in data.get('bridged', []))
    if audited:
        lines.append(f'{audited} source intervals checked for reuse')
    else:
        lines.append('Source interval audit unavailable for this track')
    maximum = max((abs(p['tempo'] - 1) for p in ramps), default=0.)
    lines.append(f'{len(ramps)} local stretches (max {maximum:.3%}), {len(moved)} edits moved to quiet spots, '
                 f'{len(bridges)} bridges')
    for p in ramps:
        lines.append(f"  {p['start']:.3f}-{p['end']:.3f} s tempo {p['tempo']:.6f}, "
                     f"worst anchor residual {p['residual_ms']:.1f} ms")
    for e in moved:
        lines.append(f"  {e['at']:.3f} s moved {e['moved_ms']:+.1f} ms")
    repeats = 0
    for at in sorted(set(seams)):
        i = round(at * SR)
        if not 0 < i < len(x):
            continue
        hit = repeated(x, at)
        label = content(x[max(0, i - SR // 2):i + SR // 2])
        if hit:
            repeats += 1
            failed = True
            lines.append(f'FAIL repeated waveform at {at:.3f} s ({hit[0]*1000:.1f} ms apart, r={hit[1]:.3f}, {label})')
        elif 'speech' in label and (any(abs(at - b) <= 0.002 for b in bridges)
                                    or (any(abs(at - b) <= 0.033 for b in cuts)
                                        and np.mean(dialogue(x[max(0, i - 960):i + 960]) ** 2) > 1e-4)):
            lines.append(f'REVIEW possible {label} interruption at {at:.3f} s')
        else:
            continue
        clips.append((not hit, i))
    lines.append(f'{repeats} repeated waveform candidates, {len(clips) - repeats} possible speech interruptions '
                 '(heuristic, only at known joins)')
    if directory and clips:
        import os, wave
        os.makedirs(directory, exist_ok=True)
        for _, i in sorted(clips)[:20]:
            name = f'listen_a{track}_{i}.wav'
            clip = x[max(0, i - 2 * SR):i + 2 * SR]
            with wave.open(os.path.join(directory, name), 'wb') as f:
                f.setparams((x.shape[1], 2, SR, 0, 'NONE', 'not compressed'))
                f.writeframes((np.clip(clip, -1, 1) * 32767).astype('<i2').tobytes())
            lines.append(f'[{i / SR:.3f} s listening preview]({name})')
    return not failed, lines
