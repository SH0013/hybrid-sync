"""Opt-in editorial conform for make. Only original streams can be donors."""
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from . import audio, continuity, evidence, pcm, retime as rt, synccheck
from .config import Project
from .mux import LANG
from .pcm import SR
from .util import log


def language(tag):
    value = (tag or '').strip().lower().replace('_', '-').split('-')[0]
    names = {name.lower(): code for code, name in LANG.items() if name}
    names.update(dict(ta='tam', te='tel', hi='hin', en='eng', ml='mal', kn='kan',
                      bn='ben', ja='jpn', ko='kor', de='deu', ger='deu', fr='fra',
                      fre='fra', zh='zho', chi='zho', es='spa', it='ita', mr='mar'))
    value = names.get(value, value)
    return value if re.fullmatch('[a-z]{3}', value) and value not in ('und', 'mul', 'zxx', 'mis') else ''


def groups(m):
    """Source numbers are one-based. Unlisted sources retain their own output."""
    ids = set(range(1, len(m['audio'])+1))
    result = m.get('donor_groups', [])
    if not isinstance(result, list) or any(not isinstance(g, list) or not g or
            any(type(i) is not int or i not in ids for i in g) or len(set(g)) != len(g) for g in result):
        raise SystemExit('V2 donor_groups requires lists of distinct one-based audio source numbers')
    primaries = {g[0]: g for g in result}
    if len(primaries) != len(result):
        raise SystemExit('V2: duplicate primary source in donor_groups')
    used = {i for g in result for i in g[1:]}
    return [primaries.get(i, [i]) for i in sorted(ids) if i in primaries or i not in used]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@dataclass
class Feed:
    number: int
    source: dict
    track: dict
    lang: str
    timing: dict
    offset: float = 0.

    @property
    def key(self):
        return self.number, self.track['aindex']

    @property
    def rate(self):
        return self.timing['ratio']


def candidates(feeds, primary):
    """Preserve caller order. Only compare like speaker layouts."""
    def layout(track):
        value = track.get('layout') or audio.DEFAULT_LAYOUT.get(track['channels'])
        return '5.1' if value == '5.1(side)' else value
    return [f for f in feeds if primary.lang and primary.lang == f.lang
            and primary.track['channels'] == f.track['channels']
            and layout(primary.track) and layout(primary.track) == layout(f.track)
            and not re.search(r'commentary|audio description|descriptive audio|visually impaired',
                              f.track.get('title') or '', re.I)]


def routes(primary, alternatives, total, verify):
    """Intersect donor coverage with genuine holes only. No recursively filled tracks."""
    plan = []
    intervals = [(f, rt.plan_pieces(f.timing['segments'], total)) for f in candidates(alternatives, primary)]
    def add(a, b, f, s, reason):
        if (plan and plan[-1][1] == a and plan[-1][2] is f and plan[-1][3] == s
                and not (f and f.timing.get('ramps'))):
            plan[-1][1] = b
        else:
            plan.append([a, b, f, s, reason])
    for start, end, shift in rt.plan_pieces(primary.timing['segments'], total):
        if shift is not None:
            add(start, end, primary, shift, 'preferred')
            continue
        remaining = [(start, end)]
        parts = []
        for feed, spans in intervals:
            if not remaining:
                break
            for lo, hi, s in spans:
                if s is None or lo >= end or hi <= start:
                    continue
                pending = []
                for a, b in remaining:
                    x, y = max(a, lo), min(b, hi)
                    proof = verify(feed, x, y, s) if y > x else None
                    if not proof:
                        pending.append((a, b))
                        continue
                    parts.append((x, y, feed, s, proof))
                    if a < x:
                        pending.append((a, x))
                    if y < b:
                        pending.append((y, b))
                remaining = pending
        parts.extend((a, b, None, None, 'no verified same-language donor') for a, b in remaining)
        for part in sorted(parts, key=lambda p: p[0]):
            add(*part)
    return plan


def feeds(number, sp, video, gate):
    pr = read(sp.w('probe.json'))
    src = pr['audio']
    timing = read(sp.w('retime.json'))
    status = sp.state().get('synccheck', {})
    if (not os.path.samefile(pr['video']['path'], video['path']) or
            not os.path.samefile(sp.cfg['sources']['audio'], src['path']) or
            abs(timing['total'] - float(video['duration'])) > 1/SR or
            'synccheck' not in sp.state() or not timing.get('tracks_built', True)):
        raise SystemExit(f'DO NOT DELIVER: source {number} needs a current checked map for this video')
    if not status.get('windows') or status.get('worst_ms') is None or status['worst_ms'] > gate:
        raise SystemExit(f'DO NOT DELIVER: source {number} needs trusted sync evidence within {gate} ms. '
                         f'Check {sp.r("synccheck.md")}.')
    cfg = sp.cfg['audio']
    result = []
    for n, trk in enumerate(audio.pick_tracks(src, cfg['keep'])):
        actual, _, _ = rt.track_opts(cfg, n, trk, src)
        lang = language(sp.cfg['movie'].get('audio_language') or actual.get('language'))
        result.append(Feed(number, src, actual, lang, timing, cfg.get('offset_ms', 0)/1000))
    return result


def video_feeds(m, video):
    overrides = m.get('video_audio_language', [])
    total = float(video['duration'])
    timing = dict(total=total, ratio=1., pitch=1., segments=[(0., total, 0.)])
    return [Feed(0, video, trk, language((overrides[i] if i < len(overrides) else '') or trk.get('language')), timing)
            for i, trk in enumerate(video['audio'])]


def anchors(a, b, every=30.):
    length = min(4., b-a)
    if length < .1:
        return []
    return [(float(t), length) for t in np.linspace(a, b-length, 1+int(np.ceil((b-a-length)/every)))]


def level(signal, t):
    x = evidence.window(signal, t, 2.)
    if x is not None:
        power = np.mean(x[:, :2]**2)
        if power > 1e-7:
            return float(10*np.log10(power))


def match_gain(bank, primary, donor):
    """Estimate level only from programme material both sources actually share."""
    ref = bank.get(primary.source, primary.track)
    alt = bank.get(donor.source, donor.track)
    diffs = []
    for a, b, s in primary.timing['segments']:
        if s is None:
            continue
        for c, d, q in donor.timing['segments']:
            if q is None or min(b, d)-max(a, c) < 5:
                continue
            for t in np.arange(max(a, c)+1, min(b, d)-3, 60):
                x = level(ref, (t+s)*primary.rate)
                y = level(alt, (t+q)*donor.rate)
                if x is not None and y is not None:
                    diffs.append(x-y)
    return float(np.clip(np.median(diffs), -20, 20)) if diffs else 0.


class Planner:
    def __init__(self, bank, video, primary, targets, gate):
        self.bank, self.video, self.primary, self.gate = bank, video, primary, gate
        self.target = next(iter(candidates(targets, primary)), None)
        other = self.target or next(iter(targets), None)
        self.ref = bank.get(other.source, other.track) if other else None
        self.rejected = []
        self.gains = {primary.key: 0.}

    def measure(self, f, a, b, s, every, tempo=1.):
        if f.number == 0:
            return []
        donor = self.bank.get(f.source, f.track)
        return [(t, evidence.observe(self.video, f.source, self.ref, donor, f.rate,
                                     s + (t+dt/2-a)*(tempo-1),
                                     t, dt, self.target is not None, f.offset))
                for t, dt in anchors(a, b, every)]

    def verify(self, f, start, end, s):
        a, b = start/SR, end/SR
        x = self.bank.get(f.source, f.track)
        t = (a+s)*f.rate
        clip = evidence.window(x, t, (b-a)*f.rate)
        if clip is None or np.max(np.abs(clip)) < .0001:
            self.rejected.append([a, b, f.key, 'missing or silent samples'])
            return None
        if f.number == 0:
            return 'same-language target stream'
        obs = self.measure(f, a, b, s, 6.)
        if not obs or not all(any(abs(v) <= self.gate and not label.startswith('bass')
                                  for label, v, _ in votes) for _, votes in obs):
            self.rejected.append([a, b, f.key, 'insufficient local support'])
            return None
        if any(abs(d) > self.gate for d in evidence.solve(obs)):
            self.rejected.append([a, b, f.key, 'timing conflict'])
            return None
        return 'independent local match'

    def decide(self, route):
        start, end, f, s, proof = route
        a, b = start/SR, end/SR
        if f is None:
            return dict(start=start, end=end, op='UNKNOWN', error=proof)
        donor = self.bank.get(f.source, f.track)
        ramp = next((p for p in f.timing.get('ramps', []) if round(p['start']*SR) == start), None)
        tempo = ramp['tempo'] if ramp else 1.
        obs = self.measure(f, a, b, s, 30., tempo)
        path = evidence.solve(obs)
        pitches = evidence.pitch_votes(self.ref if self.target else None, donor, f.rate, s, a, b)
        pitch = evidence.choose_pitch(pitches, f.timing.get('pitch', 1.))
        if f.key not in self.gains:
            self.gains[f.key] = match_gain(self.bank, self.primary, f)
        # Only correct a stable, supported bias. Never chase an isolated peak.
        supported = [d for d, (_, votes) in zip(path, obs) if votes]
        correction = 0.
        if (f is self.primary and not f.offset and not f.timing.get('ramps') and len(supported) >= 3 and np.ptp(supported) < .012
                and abs(np.median(supported)) <= self.gate and
                all(any(k.endswith('-wave') for k, _, _ in votes) for _, votes in obs)):
            correction = float(np.median(supported))
        origin = f.rate*(a+s+correction)
        row = dict(start=start, end=end, source=f.number, stream=f.track['aindex'], file=f.source['path'],
                   source_start=origin, source_end=origin+(b-a)*f.rate*tempo, rate=f.rate, pitch=pitch,
                   op='INSERT' if f is not self.primary else 'SPEED' if f.rate != 1 else 'MATCH',
                   proof=proof, gain_db=self.gains[f.key], residuals=path, evidence=obs, tuning=pitches,
                   correction=correction, lead=donor[1])
        if ramp:
            row.update(op='DRIFT', tempo=tempo, drift_evidence=ramp)
        if pitch is None:
            row['error'] = 'inconsistent pitch evidence'
        if any(abs(d-correction) > self.gate for d in path):
            row['error'] = 'residual above sync gate'
        if not supported and f.number:
            row['review'] = 'no independent local evidence, using source sync check'
        if origin < donor[1]-.04 or row['source_end'] > donor[1]+len(donor[0])/evidence.HZ+.04:
            row['error'] = 'source does not cover this interval'
        return row


def restore_drift(primary, previous):
    """Re-use only the checked seven-anchor drift decisions, never a fill."""
    plans = previous.get('ramps', [])
    if not plans:
        return primary
    segments = primary.timing['segments']
    for p in plans:
        if (not 0 <= p['first'] < p['last'] < len(segments) or abs(p['tempo']-1) > .010001
                or p['end']-p['start'] > 30.001 or p['residual_ms'] > 25
                or segments[p['first']][2] != p['shift']
                or segments[p['last']][2] is None or
                abs(p['shift'] + (p['tempo']-1)*(p['end']-p['start']) - segments[p['last']][2]) > .001):
            raise SystemExit('DO NOT DELIVER: stale drift decision. Rebuild the source sync check.')
    timing = dict(primary.timing, segments=continuity.apply_ramps(segments, plans), ramps=plans)
    return Feed(primary.number, primary.source, primary.track, primary.lang, timing, primary.offset)


def prepare_edits(rows, video, total, bank, primary):
    """Preserve verified local ramps and move direct trims away from speech."""
    from collections import defaultdict
    spans = defaultdict(list)
    events = []
    for i, row in enumerate(rows):
        if row.get('error'):
            continue
        prev = rows[i-1] if i else None
        if prev and not prev.get('error'):
            at = row['start']/SR
            if (prev['source'], prev['stream']) != (row['source'], row['stream']):
                frames, _ = rt._thumbs(video, max(0., at-.12), .25, 24)
                if len(frames) < 2 or np.max(np.linalg.norm(np.diff(frames, axis=0), axis=1)) < .6:
                    row['error'] = f'fill switch at {at:.3f} s lacks a shot cut'
                    continue
            elif row['source'] == primary.number:
                jump = row['source_start']-prev['source_end']
                if jump < -.001:
                    row['op'] = 'MOVE'
                elif jump > .001:
                    events.append(dict(op='DELETE', at=row['start'], seconds=jump))
                    # Score both sides of the cut using centre-channel energy.
                    signal = bank.get(primary.source, primary.track)
                    costs = []
                    for step in range(-4, 5):
                        power = []
                        for origin in (prev['source_end'], row['source_start']):
                            x = evidence.window(signal, origin+step*.01*row['rate']-.015, .03)
                            if x is not None:
                                power.append(float(np.mean(x[:, 0]**2)))
                        if len(power) == 2:
                            costs.append((max(power), step))
                    if len(costs) == 9 and 'tempo' not in row and 'tempo' not in prev:
                        p, step = min(costs)
                        if p < min(.0001, costs[4][0]*.1) and min(row['end']-row['start'], prev['end']-prev['start']) > SR//4:
                            shift = step*(SR//100)
                            row['start'] += shift
                            prev['end'] += shift
                            row['source_start'] += shift*row['rate']/SR
                            prev['source_end'] += shift*prev['rate']/SR
                            events[-1].update(at=row['start'], moved_ms=step*10)
    for i, row in enumerate(rows):
        if row.get('error'):
            continue
        if row['op'] == 'INSERT':
            if i and i+1 < len(rows):
                p, q = rows[i-1], rows[i+1]
                if (p.get('source') == q.get('source') == primary.number and not p.get('error')
                        and not q.get('error') and q['source_start'] - p['source_end'] > .08):
                    row['op'] = 'REPLACE'
            a, b = row['start']/SR, row['end']/SR
            if .2 <= b-a <= 15:
                frames, contrast = rt._thumbs(video, a, b-a, 24)
                if len(frames) > 3 and np.min(contrast) > 3 and np.min(frames @ frames[0]) > .999:
                    events.append(dict(op='FREEZE', at=row['start'], end=row['end']))
        spans[(row['file'], row['stream'])].append((row['source_start'], row['source_end'], row['start']/SR))
    for blocks in spans.values():
        continuity.audit(blocks, tolerance=1/SR)
    if not rows or rows[0]['start'] != 0 or rows[-1]['end'] != round(total*SR) or any(
            a['end'] != b['start'] for a, b in zip(rows, rows[1:])):
        raise SystemExit('DO NOT DELIVER: V2 map does not cover the output')
    return events


def render(rows, track, out, gain, limit, mute):
    """One linked decoder per original stream and speed mode. No inherited fills."""
    ch = track['channels']
    layout = track.get('layout') or audio.DEFAULT_LAYOUT.get(ch, f'{ch}c')
    total = rows[-1]['end']
    af = [f'volume={gain}dB']
    if limit is not None:
        af.append(rt.limiter_af(limit))
    af.extend(['afade=t=in:d=0.02:curve=qsin', f'afade=t=out:st={max(0., total/SR-.12)}:d=0.12:curve=qsin'])
    cmd = ['ffmpeg', '-y', '-nostdin', '-v', 'error', '-f', 'f32le', '-ar', str(SR),
           '-ch_layout', layout, '-i', '-', '-af', ','.join(af), '-c:a', 'flac',
           '-sample_fmt', 's32', '-bits_per_raw_sample', '24', out]
    readers = {}
    with ExitStack() as stack, subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i, row in enumerate(rows):
            key = row['file'], row['stream'], row['rate'], row['pitch']
            rate = row['rate']
            filters = row.get('filters') or rt.tempo_filters(rate, row['pitch'], synccheck.RB)
            row['filters'] = filters
            if key not in readers:
                readers[key] = stack.enter_context(pcm.Reader(*key[:2], ch, filters, follow_pts=True))
            reader = readers[key]
            origin = round((row['source_start']-row['lead'])*SR/rate)
            n = row['end']-row['start']
            written = 0
            padded = reader.padded
            # A short fade confined to each side never borrows a word from
            # beyond the approved interval. All channels share the same gain.
            fade = min(240, n//2)
            row['fade_samples'] = fade
            blocks = (reader.stretch(origin, n, row['tempo']) if 'tempo' in row else reader.blocks(origin, n))
            for block in blocks:
                x = block * np.float32(10**(row['gain_db']/20))
                if fade and (written < fade or written+len(x) > n-fade):
                    idx = np.arange(written, written+len(x))
                    if i:
                        x *= np.minimum(idx/fade, 1.)[:, None]
                    if i+1 < len(rows):
                        x *= np.minimum((n-1-idx)/fade, 1.)[:, None]
                if mute:
                    x *= rt.mute_gain(row['start'] + written, len(x), mute)[:, None]
                enc.stdin.write(x.tobytes())
                written += len(x)
            if written != n or reader.padded - padded > .04*SR:
                raise SystemExit(f'DO NOT DELIVER: incomplete V2 donor at {row["start"]/SR:.3f} s')
    if enc.returncode:
        raise SystemExit('DO NOT DELIVER: V2 encoder failed')


def compile_track(sp, primary, n, alternatives, targets, video, bank, m, report):
    from . import listening
    cfg = sp.cfg['audio']
    trk = audio.pick_tracks(primary.source, cfg['keep'])[n]
    _, gain, limit = rt.track_opts(cfg, n, trk, primary.source)
    mute = rt.parse_ranges(cfg.get('mute', []))
    existing = read(sp.w('audio.json'))['tracks'][n]
    previous = read(existing['file']+'.seams.json')
    primary = restore_drift(primary, previous)
    total = primary.timing['total']
    gate = .040 if m.get('sync_profile', 'strict') == 'strict' else .125
    planner = Planner(bank, video, primary, targets, gate)
    plan = routes(primary, alternatives, total, planner.verify)
    rows = [planner.decide(route) for route in plan]
    events = prepare_edits(rows, video, total, bank, primary)
    name = f'v2_s{primary.number}_a{n}'
    info = dict(language=primary.lang, preferred=primary.number, sample_rate=SR, timeline=rows,
                events=events, rejected=planner.rejected, gain_db=gain, limit_db=limit, mute=mute,
                sync_limit_ms=gate*1000, speech_model_enabled=bool(m.get('speech_model')))
    listening.save(report, name, info)
    if any(row.get('error') for row in rows):
        raise SystemExit(f'DO NOT DELIVER: unresolved V2 edits. See {report / (name+".html")}')
    reusable = ('packet_spans' in previous and primary.rate == 1 and
                all(r['source'] == primary.number and not r['correction'] for r in rows)
                and not any(e.get('moved_ms') for e in events) and not previous.get('filled')
                and not previous.get('bridged') and not previous.get('moved') and not mute
                and not gain and limit is None and cfg['codec'] == 'copy')
    if reusable:
        out = existing['file']
        result = dict(existing)
        info['render'] = 'checked packet conform'
    else:
        out = sp.w(name+'.flac')
        info['processor_trials'] = listening.evaluate_methods(rows, trk['channels'], synccheck.RB)
        render(rows, trk, out, gain, limit, mute)
        meta = dict(codec='flac', seams=[row['start']/SR for row in rows[1:]],
                    filled=[[row['start']/SR, (row['end']-row['start'])/SR] for row in rows
                            if row['source'] != primary.number], timeline=rows)
        Path(out+'.seams.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
        result = dict(existing, file=out, title=audio.describe(dict(trk, codec='flac', bitrate=None)), requires_seams=True)
        info['render'] = '24-bit FLAC'
    info['output'] = out
    info['quality'] = listening.inspect(bank, rows, planner, out, report, name, m)
    listening.save(report, name, info)
    if any(q.get('error') for q in info['quality']):
        raise SystemExit(f'DO NOT DELIVER: V2 quality gate. See {report / (name+".html")}')
    return dict(result, language=primary.lang or 'und', v2_report=name,
                v2_fills=sum(row['source'] != primary.number for row in rows))


def compile_tracks(root, m, subs, video):
    if not os.path.samefile(m['video'], video['path']):
        raise SystemExit('DO NOT DELIVER: checked video differs from make input')
    projects = {i: Project(sr) for i, sr in enumerate(subs, 1)}
    gate = 40 if m.get('sync_profile', 'strict') == 'strict' else 125
    sources = {i: feeds(i, sp, video, gate) for i, sp in projects.items()}
    for i, path in enumerate(m['audio'], 1):
        if not sources.get(i) or (os.path.isfile(path) and not os.path.samefile(path, sources[i][0].source['path'])):
            raise SystemExit(f'DO NOT DELIVER: source {i} does not match its checked input')
    targets = video_feeds(m, video)
    report = Path(root)/'reports'/'v2'
    report.mkdir(parents=True, exist_ok=True)
    tracks = []
    for group in groups(m):
        sp = projects[group[0]]
        other = [f for i in group[1:] for f in sources[i]]
        if m.get('same_language_video', True):
            other += targets
        for n, primary in enumerate(sources[group[0]]):
            log(f'V2: source {group[0]} track {n} ({primary.lang or "unknown"})')
            with ExitStack() as stack:
                bank = evidence.Bank(stack, sp.work)
                tracks.append(compile_track(sp, primary, n, other, targets, video, bank, m, report))
    return tracks
