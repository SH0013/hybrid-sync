"""What a film's work has established, and which file a QA verdict was for. Both live in the work folder, so every
agent (Claude, Codex, Gemini) and every later session sees them.

1. Decision record: <video folder>\\hybridsync_work\\decisions\\<video name>.json
   confirmed   - a fact measured on this film, with the evidence ("DVD is 25 fps PAL: ffprobe r_frame_rate 25/1")
   rejected    - an idea that was tried and is wrong, with the evidence, so the next session does not try it again
   unverified  - believed but not yet checked
   An entry is never edited or deleted: a newer entry supersedes it. Confirmed and rejected entries need evidence.

2. QA verdict bound to the file: <folder of the checked file>\\hybridsync_work\\qa_verdicts\\*.json
   Written by every audio QA run (the gate after run / make / cadence-repair, and audio-qa). deliver-check matches a
   file to its verdict by size + hash of its first and last 4 MiB (name-independent: a rename keeps the verdict, a
   re-mux does not) and refuses a file that has no PASS for exactly these bytes.
"""
import datetime, glob, hashlib, json, os
from . import workroot

KINDS = ('confirmed', 'rejected', 'unverified')
NEEDS_EVIDENCE = ('confirmed', 'rejected')
CHUNK = 4 << 20


def _now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def _write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


# ------------------------------------------------------------------ decision record
def decisions_path(video, create=False):
    d = os.path.join(os.path.dirname(os.path.abspath(video)), workroot.WORK_NAME, 'decisions')   # a lookup creates nothing
    if create:
        d = workroot.sub(video, 'decisions')
    return os.path.join(d, os.path.splitext(os.path.basename(video))[0] + '.json')


def load_decisions(video):
    p = decisions_path(video)
    if not os.path.exists(p):
        return {'video': os.path.abspath(video), 'entries': []}
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def add_decision(video, kind, text, evidence='', supersedes=None):
    """Append one entry; returns it. Refuses an unsupported claim or a dangling supersedes id."""
    if kind not in KINDS:
        raise SystemExit(f'note: kind must be one of {", ".join(KINDS)}')
    text, evidence = (text or '').strip(), (evidence or '').strip()
    if not text:
        raise SystemExit('note: empty text')
    if kind in NEEDS_EVIDENCE and not evidence:
        raise SystemExit(f'note: a {kind} entry needs --evidence (the measurement, command output or report that shows it)')
    d = load_decisions(video)
    ids = {e['id'] for e in d['entries']}
    sup = []
    for s in (supersedes or []):
        s = int(s)
        if s not in ids:
            raise SystemExit(f'note: --supersedes {s}: no such entry (see: python -m hybridsync decisions --video ...)')
        sup.append(s)
    e = {'id': max(ids, default=0) + 1, 'kind': kind, 'text': text, 'evidence': evidence, 'supersedes': sup, 'time': _now()}
    d['entries'].append(e)
    _write_json(decisions_path(video, create=True), d)
    return e


def active(entries):
    gone = {s for e in entries for s in e.get('supersedes', [])}
    return [e for e in entries if e['id'] not in gone]


def format_decisions(video):
    """Lines describing the live entries; [] if nothing was recorded."""
    d = load_decisions(video)
    live = active(d['entries'])
    if not live:
        return []
    out = [f'decision record: {decisions_path(video)}']
    for kind in KINDS:
        rows = [e for e in live if e['kind'] == kind]
        if not rows:
            continue
        out.append(f'  {kind.upper()}:')
        for e in rows:
            out.append(f'    [{e["id"]}] {e["text"]}' + (f'  (evidence: {e["evidence"]})' if e['evidence'] else ''))
    return out


def print_decisions(video, empty_note=True):
    lines = format_decisions(video)
    if lines:
        print('\n'.join(lines))
    elif empty_note:
        print(f'decision record: nothing recorded yet for {os.path.basename(video)} '
              f'(python -m hybridsync note --video ... --confirmed/--rejected/--unverified "..." --evidence "...")')


# ------------------------------------------------------------------ QA verdict bound to the file
def file_print(path):
    st = os.stat(path)
    h = hashlib.sha256(str(st.st_size).encode())
    with open(path, 'rb') as f:
        h.update(f.read(CHUNK))
        if st.st_size > CHUNK:
            f.seek(max(CHUNK, st.st_size - CHUNK))
            h.update(f.read(CHUNK))
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256_ends': h.hexdigest()}


def verdict_dir(path):
    return workroot.sub(path, 'qa_verdicts')


KINDS_NEEDED = {'audio': 'python -m hybridsync audio-qa --file "{f}"',
                'frames': 'python -m hybridsync frame-scan --file "{f}"'}


def record_verdict(path, ok, check, lines=(), report=None, kind='audio'):
    """Store the QA result together with the fingerprint of the exact file that was checked.
    kind: 'audio' (audio QA) or 'frames' (every-frame picture scan); deliver-check needs a PASS of each."""
    fp = file_print(path)
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')          # orders verdicts within the same second
    v = {'file': os.path.abspath(path), 'name': os.path.basename(path), 'ok': bool(ok), 'check': check, 'kind': kind,
         'report': report, 'time': _now(), 'stamp': stamp, **fp, 'lines': list(lines)[-60:]}
    _write_json(os.path.join(verdict_dir(path), f'{fp["sha256_ends"][:12]}-{stamp}.json'), v)
    return v


def _verdicts(path):
    out = []
    for p in glob.glob(os.path.join(verdict_dir(path), '*.json')):
        try:
            with open(p, encoding='utf-8') as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            pass
    return sorted(out, key=lambda v: v.get('stamp', ''))


def latest(path, kind):
    """The newest verdict of this kind for exactly these bytes, or None."""
    fp = file_print(path)
    same = [v for v in _verdicts(path) if v.get('size') == fp['size'] and v.get('sha256_ends') == fp['sha256_ends']
            and v.get('kind', 'audio') == kind]
    return same[-1] if same else None


def carry_verdicts(src, dst, reason):
    """Copy src's PASS verdicts (each kind) to dst's bytes. Only for a dst whose every stream was proven packet-identical
    to src's (retag): the samples and pictures the verdicts judged are the same. A failed/missing verdict is not carried."""
    carried = []
    for kind in KINDS_NEEDED:
        v = latest(src, kind)
        if v is None or not v.get('ok'): continue
        record_verdict(dst, True, f'{reason} - carried: {v.get("check")}', [f'carried from {v.get("file")} ({v.get("time")})']
                       + list(v.get('lines') or []), v.get('report'), kind=kind)
        carried.append(kind)
    return carried


def deliver_check(path, kinds=tuple(KINDS_NEEDED)):
    """(ok, message). ok only when, for every kind, the newest verdict for these exact bytes is a PASS."""
    if not os.path.exists(path):
        return False, f'NOT DELIVERABLE: file not found: {path}'
    msgs, ok = [], True
    named = [v for v in _verdicts(path) if v.get('name') == os.path.basename(path)]
    for kind in kinds:
        v = latest(path, kind)
        run = KINDS_NEEDED[kind].format(f=path)
        if v is None:
            ok = False
            changed = [x for x in named if x.get('kind', 'audio') == kind]
            msgs.append(f'DO NOT DELIVER: this file changed after its last {kind} check ({changed[-1]["time"]}): that '
                        f'verdict no longer applies. Run: {run}' if changed else
                        f'DO NOT DELIVER: no {kind} check for this file in {verdict_dir(path)} (never checked, or moved '
                        f'after the check). Run: {run}')
        elif not v.get('ok'):
            ok = False
            msgs.append(f'DO NOT DELIVER: the last {kind} check of this file ({v["time"]}, {v["check"]}) failed; see {v.get("report")}')
        else:
            note = ' (renamed since)' if v.get('name') != os.path.basename(path) else ''
            msgs.append(f'{kind}: PASS for these exact bytes at {v["time"]} ({v["check"]}){note}; report {v.get("report")}')
    return ok, '\n'.join(msgs) + ('\nDELIVERABLE (checks passed for these exact bytes)' if ok else '')
