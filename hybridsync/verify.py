"""Picture-vs-audio-source alignment check.

For every stretch of output frames that come from the video source, compare the V frames we use
against the audio-source frames they must match, and also against small shifts. If a shift matches
clearly better over a window, the picture is out of sync with the audio there. This is the check
that catches lip-sync errors (subtitle checks cannot).
"""
import numpy as np

W = 24          # frames per test window (1 s)
STEP = 48       # test every 2 s
SEARCH = 40     # frames either side


def _nz(X):
    X = X - X.mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-3)


def scan(V8, A8, mode, hk):
    """Return list of (A frame, used offset, best offset, gain) for every tested window."""
    V, A = _nz(V8.astype(np.float32)), _nz(A8.astype(np.float32))
    out = []
    for j in range(0, len(mode) - W, STEP):
        ks = np.arange(j, j + W)
        if not (mode[ks] == 1).all():
            continue
        used = int(j - hk[j])
        if not ((ks - hk[ks]) == used).all():
            continue                                   # offset changes inside the window
        base = float((V[hk[ks]] * A[ks]).sum(1).mean())
        best = (base, used)
        for d in range(-SEARCH, SEARCH + 1):
            if d == 0: continue
            hv = ks - (used + d)
            if hv.min() < 0 or hv.max() >= len(V): continue
            s = float((V[hv] * A[ks]).sum(1).mean())
            if s > best[0]: best = (s, used + d)
        out.append((j, used, best[1], best[0] - base, base))
    return out


def problems(rows, min_gain=0.03, min_shift=2, min_run=3):
    """Stretches where a different offset is consistently better (>= min_run windows in a row)."""
    bad = [(j, b - u) for j, u, b, g, base in rows if abs(b - u) >= min_shift and g >= min_gain]
    runs, cur = [], []
    for j, d in bad:
        if cur and j - cur[-1][0] <= 2 * STEP and abs(d - cur[-1][1]) <= 3:
            cur.append((j, d))
        else:
            if len(cur) >= min_run: runs.append(cur)
            cur = [(j, d)]
    if len(cur) >= min_run: runs.append(cur)
    return [(r[0][0], r[-1][0] + W, int(np.median([d for _, d in r]))) for r in runs]
