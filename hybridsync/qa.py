"""Stage 11: QA report on the FINAL file (reports/qa.html + qa.md).

Checks: stream durations agree; subtitle vs dialogue drift on the final audio (windowed, unbiased);
contact strips across every seam where picture source changes for a restored scene.
"""
import json, os, subprocess
import numpy as np
from .util import log, speech_envelope, speech_activity, window_lag, hms, contact_sheet, FILM
from .subs import read_srt


def _streams(path):
    r = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-of', 'json', '-show_entries',
                                   'stream=index,codec_type,codec_name,channels:stream_tags=DURATION,title,language', path],
                                  capture_output=True).stdout)
    return r['streams']


def audio_vs_source(prj, final):
    """The picture checks say nothing about the audio TRACK. Compare the final file's audio with the audio source's own
    (dialogue-envelope correlation in 20 s windows, through the timeline segments and the speed conform). Catches a
    missing 25->24 slowdown (offset growing to minutes, silence at the end), a wrong start offset, wrongly cut audio:
    the failures that every picture-only check passes. Returns (report lines, ok)."""
    from .audio import pick_tracks
    from .util import native_rate, first_pts
    pr = json.load(open(prj.w('probe.json'))); A = pr['audio']
    segs = json.load(open(prj.w('timeline.json')))['segments']
    au = json.load(open(prj.w('audio.json')))['tracks'][0]
    src = pick_tracks(A, prj.cfg['audio']['keep'])[0]
    fa, film = float(native_rate(A)), float(FILM)
    vstart = first_pts(A['path'], 'v:0')
    ef = np.asarray(speech_envelope(final, 0, au['channels']), np.float64)
    es = np.asarray(speech_envelope(A['path'], src['aindex'], src['channels']), np.float64)
    W, R = 2000, 500                                           # 20 s windows, +-5 s search (envelope at 100 Hz)
    cand = []
    for o0, o1, a0 in segs:
        t0, t1 = o0 / film, o1 / film
        if t1 - t0 < 30: continue
        n = max(1, min(40, int((t1 - t0) // 90)))
        cand += [(t0 + 5 + (t1 - t0 - 30) * (k + 0.5) / n, o0, a0) for k in range(n)]
    if len(cand) > 90: cand = cand[::len(cand) // 90 + 1]
    rows = []
    for ts, o0, a0 in cand:
        k0 = int(ts * 100)
        pos = (vstart + a0 / fa + (np.arange(k0 - R, k0 + W + R) / 100.0 - o0 / film) * (film / fa)) * 100.0   # source samples
        if pos[0] < 0 or pos[-1] >= len(es) - 1 or k0 + W > len(ef): continue
        y = np.interp(pos, np.arange(len(es)), es)
        x = ef[k0:k0 + W] - ef[k0:k0 + W].mean()
        if x.std() < 0.05: continue
        best = (-2.0, 0)
        for lag in range(-R, R + 1, 2):
            yy = y[R + lag:R + lag + W]; yy = yy - yy.mean()
            c = float((x * yy).sum() / (np.sqrt((x * x).sum() * (yy * yy).sum()) + 1e-9))
            if c > best[0]: best = (c, lag)
        rows.append((ts, best[1] / 100.0, best[0]))
    lock = [r for r in rows if r[2] > 0.5]
    if len(rows) < 5:
        return [f'- audio track vs audio source: only {len(rows)} usable windows, not measured'], True
    bad = [r for r in lock if abs(r[1]) > 0.08]        # 2 frames; this measure reproduced a 178 ms bug to within 1 ms
    lags = np.array([r[1] for r in lock]) if lock else np.zeros(1)
    ok = len(lock) >= 0.5 * len(rows) and not bad
    lines = [f'- audio track vs audio source: {len(lock)}/{len(rows)} windows lock, median offset {np.median(lags):+.3f} s, '
             f'worst {lags[np.abs(lags).argmax()]:+.2f} s ' + ('OK' if ok else 'PROBLEM')]
    if len(lock) < 0.5 * len(rows):
        lines.append(f'  - the audio track does not follow the audio source (wrong speed conform or offset?)')
    lines += [f'  - at {hms(t)}: audio off by {l:+.2f} s' for t, l, c in bad[:8]]
    return lines, ok


def run(prj, fast=False):
    """fast: check the fast-check file (state mux_fast) and write reports/qa_fast.* so qa.md stays the real one's."""
    key = 'mux_fast' if fast else 'mux'; sfx = '_fast' if fast else ''
    st = prj.need(key)
    final = st[key]['file']
    lines, ok = [], True
    durs = []
    for s in _streams(final):
        d = s.get('tags', {}).get('DURATION')
        if d and s['codec_type'] in ('video', 'audio'):
            h, m, x = d.split(':'); durs.append(int(h) * 3600 + int(m) * 60 + float(x))
        lines.append(f'- stream {s["index"]}: {s["codec_type"]} {s["codec_name"]} {s.get("tags", {}).get("language", "")} "{s.get("tags", {}).get("title", "")}"')
    spread = max(durs) - min(durs) if durs else 0
    lines.append(f'- video/audio duration spread: {spread:.3f} s ' + ('OK' if spread < 0.2 else 'PROBLEM'))
    ok &= spread < 0.2
    srt = prj.w('subs_final.srt') if os.path.exists(prj.w('subs_final.srt')) else prj.w('subs_draft.srt')
    drift_rows = []
    if os.path.exists(srt):
        cues = read_srt(open(srt, encoding='utf-8-sig').read())
        a0 = next(s for s in _streams(final) if s['codec_type'] == 'audio')
        env = speech_envelope(final, 0, a0.get('channels', 2))
        sp = speech_activity(env); sub = np.zeros(len(sp), np.float32)
        for a, b, _ in cues: sub[int(a * 10):int(b * 10)] = 1
        for s in range(0, len(sp) - 2500, 6000):
            lag, c = window_lag(sub, sp, s, 2400, 80)
            if lag is not None and c > 0.25: drift_rows.append((s / 10, lag / 10, c))
        bad = [r for r in drift_rows if abs(r[1]) > 0.4]
        lines.append(f'- subtitle vs dialogue: {len(drift_rows)} windows measured, {len(bad)} off by more than 0.4 s ' + ('OK' if not bad else 'CHECK'))
        lines += [f'  - at {hms(t)}: subtitles {"late" if l < 0 else "early"} by {abs(l):.1f} s' for t, l, c in bad]
        ok &= not bad
    # end-to-end lip-sync check: the FINAL picture vs the audio source's own picture
    pr = json.load(open(prj.w('probe.json')))
    tlz = np.load(prj.w('timeline.npz'))
    kept = tlz['kept']; A = pr['audio']
    from .fingerprint import common_crop_for_output
    qa_crop = common_crop_for_output(pr['video'], A, prj.cfg['output']['crop_black_bars'])
    qa_vf = (f'crop={qa_crop},' if qa_crop else '') + 'scale=32:18:flags=area,format=gray'
    e2e, bad_e2e = 0, []
    FA = np.load(prj.w('fp_audio.npy')).astype(np.float32).reshape(-1, 576)
    nz = lambda M: (M - M.mean(1, keepdims=True)) / (np.linalg.norm(M - M.mean(1, keepdims=True), axis=1, keepdims=True) + 1e-3)
    FA = nz(FA)
    from . import soundmap
    if soundmap.reference(prj) == 'sound':
        # same-mix build: the reference is each release's own sound, so the final picture must show exactly the PLANNED
        # frame (V's where the plan shows V, A's elsewhere); comparing with A's picture would flag the two releases'
        # own 2-4 frame disagreement, which is not an error here
        FV = nz(np.load(prj.w('fp_video.npy')).astype(np.float32).reshape(-1, 576))
        md, hkk = tlz['mode'], tlz['hk']
        def planned(i):
            j = int(kept[i]); return FV[hkk[j]] if md[j] == 1 and hkk[j] >= 0 else FA[j]
        ref_rows = lambda lo, hi: np.stack([planned(i) for i in range(lo, hi)])
    else:
        ref_rows = None
    for q in np.linspace(0.02, 0.98, 60):
        oi = int(q * (len(kept) - 30))
        if not (np.diff(kept[oi:oi + 24]) == 1).all():
            continue
        t = float(oi / FILM)
        f = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.4f}', '-i', final, '-frames:v', '24', '-map', '0:v:0',
                            '-vf', qa_vf, '-f', 'rawvideo', '-'], capture_output=True).stdout
        aj = int(kept[oi])
        # reference = the audio source's sequential fingerprints (a seeked re-decode can shift telecine/decimate frame phase)
        lo = max(0, aj - 12)
        Y = FA[lo:aj + 36]
        if ref_rows is not None:                             # planned frames, indexed by output frame
            if oi < 12 or oi + 36 > len(kept): continue
            lo, aj = oi - 12, oi; Y = ref_rows(lo, oi + 36)
        X = np.frombuffer(f, np.uint8)[:24 * 576].reshape(-1, 576).astype(np.float32)
        if len(X) < 24 or len(Y) < 36: continue
        X = nz(X)
        sc = np.array([float((X * Y[d:d + 24]).sum(1).mean()) for d in range(0, len(Y) - 23)])
        best = int(np.argmax(sc)) - (aj - lo)
        if X.std() < 1e-3 or sc.max() - sc[aj - lo] < 0.0 and False: continue
        if sc.max() - np.median(sc) < 0.06: continue          # flat score curve (static scene / repeating motion): uninformative
        if abs(best) <= 1 or sc.max() - sc[aj - lo] < 0.02: best = 0     # inside noise
        e2e += 1
        if abs(best) > 1: bad_e2e.append((t, best))
    what = 'final picture vs the planned frames (reference = sound)' if ref_rows is not None else 'final picture vs audio-source picture'
    lines.append(f'- lip-sync ({what}): {e2e} spots measured, {len(bad_e2e)} off by more than 1 frame ' + ('OK' if not bad_e2e else 'PROBLEM'))
    lines += [f'  - at {hms(t)}: picture off by {d:+d} frames' for t, d in bad_e2e]
    ok &= not bad_e2e
    al, aok = audio_vs_source(prj, final)
    lines += al; ok &= aok
    # seams of restored scenes
    tl = json.load(open(prj.w('timeline.json')))
    pr = json.load(open(prj.w('probe.json')))
    fin = {'path': final, 'film_fps': f'{FILM.numerator}/{FILM.denominator}'}
    os.makedirs(prj.r('seams' + sfx), exist_ok=True)
    pos, imgs = 0, []
    for g in tl['groups']:
        if g[0] == 'A' and g[3] != 0 and g[2] >= 24:
            for edge in (pos, pos + g[2]):
                png = prj.r('seams' + sfx, f'seam_{edge}.png')
                if contact_sheet(fin, list(range(max(0, edge - 3), edge + 3)), png, cols=6, width=240):
                    imgs.append((edge, os.path.basename(png)))
        pos += g[2]
    html = ['<html><body style="font-family:sans-serif;background:#111;color:#eee"><h2>QA: ' + os.path.basename(final) + '</h2><pre>'
            + '\n'.join(lines) + '</pre><h3>Seams of restored scenes (3 frames before / after)</h3>']
    html += [f'<p>{hms(float(e / FILM))}</p><img src="seams{sfx}/{p}" style="max-width:100%">' for e, p in imgs]
    open(prj.r(f'qa{sfx}.html'), 'w', encoding='utf-8').write(''.join(html) + '</body></html>')
    lines.insert(0, f'**Overall: {"PASS" if ok else "NEEDS ATTENTION"}**')
    open(prj.r(f'qa{sfx}.md'), 'w', encoding='utf-8').write('# QA' + (' (fast check)' if fast else '') + '\n\n' + '\n'.join(lines)
                                                           + f'\n\nSeam images: reports/qa{sfx}.html\n')
    prj.mark('qa_fast' if fast else 'qa', ok=bool(ok))
    log('\n'.join(lines))
