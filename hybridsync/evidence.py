"""V2 local alignment evidence. Audio features are calculated on the file clock."""
import os
import subprocess
import tempfile

import numpy as np

from . import retime as rt
from .util import first_pts

HZ = 8000


class Bank:
    """Keep analysis PCM on disk, independent of the output render and codec."""
    def __init__(self, stack, work):
        self.stack, self.work, self.cache = stack, work, {}

    def get(self, src, track):
        path, index = src['path'], track['aindex']
        key = path, index
        if key not in self.cache:
            f = self.stack.enter_context(tempfile.TemporaryFile(dir=self.work))
            ch = track['channels']
            # Separate dialogue, fronts, surrounds and bass. Never process
            # different channels on different clocks in the renderer.
            af = 'asetpts=PTS-STARTPTS,aresample=8000:async=1:min_hard_comp=0.005'
            if ch in (6, 8):
                af += f',pan=4c|c0=c2|c1=0.5*c0+0.5*c1|c2=0.5*c{ch-2}+0.5*c{ch-1}|c3=c3'
                ch = 4
            else:
                ch = 1
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-map', f'0:a:{index}',
                            '-af', af, '-ac', str(ch), '-f', 'f32le', '-'], stdout=f, check=True)
            if not os.fstat(f.fileno()).st_size:
                raise SystemExit(f'DO NOT DELIVER: empty audio stream {index} in {path}')
            data = np.memmap(f, dtype='<f4', mode='r').reshape(-1, ch)
            self.stack.callback(data._mmap.close)
            self.cache[key] = (data, first_pts(path, f'a:{index}'))
        return self.cache[key]


def window(signal, t, seconds):
    x, lead = signal
    a = round((t - lead) * HZ)
    b = a + round(seconds * HZ)
    return x[a:b] if 0 <= a < b <= len(x) else None


def fingerprint(x):
    """Temporal pattern of log energy in speech, music and attack bands."""
    frames = len(x) // 80
    p = np.abs(np.fft.rfft(x[:frames*80].reshape(-1, 80) * np.hanning(80))) ** 2
    return np.log1p(1e5 * np.add.reduceat(p, [0, 2, 4, 8, 14, 23], axis=1))


def lag(ref, donor, reach):
    """Return uniquely supported residual in seconds, or abstain for repeats."""
    n = len(ref)
    if n < 800 or ref.std() < .0003 or donor.std() < .0003:
        return None
    def peak(c, radius):
        j = int(np.argmax(c))
        far = np.abs(np.arange(len(c)) - j) > radius
        if not far.any() or c[j] < .63 or c[j] - c[far].max() < .06:
            return None
        return j, float(c[j])
    a = ref.astype(float)
    b = donor.astype(float)
    wave = peak(rt._xcorr((a-a.mean()) / a.std(), b, n), HZ // 50)
    if wave:
        return (wave[0] - reach) / HZ, wave[1], 'wave'
    if n < HZ:
        return None
    x, y = fingerprint(a), fingerprint(b)
    bands = [rt._xcorr((u-u.mean()) / u.std(), v, len(u))
             for u, v in zip(x.T, y.T) if u.std() > .2 and v.std() > .2]
    if len(bands) >= 3:
        spec = peak(np.mean(bands, axis=0), 4)
        if spec:
            return spec[0] / 100 - reach / HZ, spec[1], 'bands'


def observe(video, source, ref, donor, rate, shift, start, length, same_language, offset=0.):
    """Measure competing sources of evidence independently around an anchor."""
    votes = []
    if source.get('kind') != 'audio_only':
        picture = rt.diag_offset(video, source, rate, start, length, shift + offset, .4)
        if picture and picture[1] >= .65 and picture[2] >= .03:
            votes.append(('picture', picture[0] - shift - offset, picture[1]))
    if ref is None:
        return votes
    reach = .2
    a = window(ref, start, length)
    b = window(donor, (start + shift - reach)*rate, (length + 2*reach)*rate)
    if a is None or b is None:
        return votes
    labels = ('voice', 'fronts', 'surrounds', 'bass') if min(a.shape[1], b.shape[1]) > 1 else ('mix',)
    idx = rate * np.arange(len(a) + round(2*reach*HZ))
    for i, label in enumerate(labels):
        if not same_language and i == 0:
            continue
        y = np.interp(idx, np.arange(len(b)), b[:, i])
        hit = lag(a[:, i], y, round(reach*HZ))
        if hit:
            votes.append((label + '-' + hit[2], hit[0], hit[1]))
    return votes


def solve(observations):
    """Viterbi over observed residuals plus the checked picture map.
    A stable run beats an isolated correlation peak. Penalise new edits,
    large local slopes and tampering with an already supported map.
    """
    layers = []
    for t, votes in observations:
        candidates = sorted({0., *(round(v, 6) for _, v, _ in votes)})
        states = {}
        for delta in candidates:
            cost = abs(delta) * 2
            for label, v, confidence in votes:
                weight = 2 if label == 'picture' or label.startswith('voice') else .35 if label.startswith('bass') else 1
                cost += weight * confidence * min(2., abs(v-delta)/.025)
            prev = None
            if layers:
                dt = max(.1, t - layers[-1][0])
                penalty, prev = min((acc + min(2.5, abs(delta-d) * (12 + 60/dt)), d)
                                    for d, (acc, _) in layers[-1][1].items())
                cost += penalty
            states[delta] = cost, prev
        layers.append((t, states))
    if not layers:
        return []
    d = min(layers[-1][1], key=lambda k: layers[-1][1][k][0])
    path = []
    for _, states in reversed(layers):
        path.append(d)
        d = states[d][1]
    return path[::-1]


def pitch_votes(ref, donor, rate, shift, a, b):
    """Compare tuning in independent sections of the same-language mix."""
    if ref is None or abs(rate-1) < .003 or b-a < 9:
        return []
    duration = min(24., (b-a)/3)
    votes = []
    for t in np.linspace(a, b-duration, max(3, int(np.ceil((b-a)/120)))):
        x = window(ref, t, duration)
        y = window(donor, (t+shift)*rate, duration*rate)
        if x is None or y is None:
            continue
        for i in range(min(2, x.shape[1], y.shape[1])):
            if min(x[:, i].std(), y[:, i].std()) < .001:
                continue
            ratio, score = rt.spectral_pitch(x[:, i]*32768, y[:, i]*32768)
            if score > .88 and min(abs(ratio-1), abs(ratio-rate)) < min(.012, abs(rate-1)*.4):
                votes.append((float(t), rate if abs(ratio-rate) < abs(ratio-1) else 1., score))
    return votes


def choose_pitch(votes, default):
    if len({t for t, _, _ in votes}) < 2:
        return default
    choices = [p for _, p, _ in votes]
    best = max(sorted(set(choices)), key=choices.count)
    return best if choices.count(best) >= .75 * len(choices) else None
