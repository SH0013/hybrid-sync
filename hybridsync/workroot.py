"""The ONE rule for where hybrid-sync (and any agent driving it) may write intermediate files.

Everything goes in  <folder of the input VIDEO>\\hybridsync_work\\ . Never the system temp folder, never the
hybrid-sync repository. The work folder is visible and is kept until the user deletes it.
"""
import os, sys, tempfile

WORK_NAME = 'hybridsync_work'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYS_TEMP_ENV = 'HYBRIDSYNC_SYS_TEMP'
# captured before we redirect TEMP; a child process (make runs every stage in its own) inherits the redirected TEMP,
# so it reads the real one from SYS_TEMP_ENV - else it takes the work folder for the system temp folder and refuses it
_SYS_TEMP = os.path.abspath(os.environ.get(SYS_TEMP_ENV) or tempfile.gettempdir())


def _norm(p):
    return os.path.normcase(os.path.abspath(p))


def _inside(p, base):
    p, base = _norm(p), _norm(base)
    return p == base or p.startswith(base.rstrip('\\/') + os.sep)


def check(path):
    """Refuse a work/cache location that is in the system temp folder or inside the repo."""
    if _inside(path, _SYS_TEMP):
        raise SystemExit(f'Work files must live next to the input video in "{WORK_NAME}", not in the system temp folder: {path}')
    if _inside(path, REPO):
        raise SystemExit(f'Work files must live next to the input video in "{WORK_NAME}", not inside the hybrid-sync repo: {path}')
    return path


def work_root(media_path):
    """<folder of the media file>\\hybridsync_work (created)."""
    d = os.path.join(os.path.dirname(os.path.abspath(media_path)), WORK_NAME)
    check(d)
    os.makedirs(d, exist_ok=True)
    return d


def sub(media_path, *parts):
    """A folder under the work root of media_path (created)."""
    d = os.path.join(work_root(media_path), *parts)
    os.makedirs(d, exist_ok=True)
    return d


def cache_dir(media_path):
    """Shared per-folder cache (thumbnails, pts) for media files in this folder."""
    return sub(media_path, '_cache')


def confine_temp(path):
    """Point TEMP/TMP (this process and all child processes: ffmpeg, x265...) at `path`."""
    check(path)
    os.makedirs(path, exist_ok=True)
    os.environ[SYS_TEMP_ENV] = _SYS_TEMP
    for k in ('TEMP', 'TMP', 'TMPDIR'):
        os.environ[k] = path
    tempfile.tempdir = path
    return path


def preflight():
    """Run before every command (replaces the old "run doctor first" instruction): refuse to start without the tools."""
    import shutil
    missing = [t for t in ('ffmpeg', 'ffprobe') if not shutil.which(t)]
    try:
        import numpy  # noqa: F401
    except ImportError:
        missing.append('numpy (pip install numpy)')
    if missing:
        raise SystemExit('hybrid-sync cannot run: missing ' + ', '.join(missing) + '. Run: python -m hybridsync doctor')


def doctor(video=None):
    """Print what an agent must know before starting; return False if anything is wrong."""
    import hashlib, shutil
    ok = True
    print('hybrid-sync repo :', REPO)
    print('system temp      :', _SYS_TEMP, '(never used for work files)')
    for tool in ('ffmpeg', 'ffprobe'):
        found = shutil.which(tool)
        if not found:
            print(f'PROBLEM: {tool} not found on PATH'); ok = False
    try:
        import numpy  # noqa: F401
    except ImportError:
        print('PROBLEM: numpy is not installed'); ok = False
    if video:
        if not os.path.exists(video):
            print(f'PROBLEM: video path does not exist: {video}'); ok = False
        w = os.path.join(os.path.dirname(os.path.abspath(video)), WORK_NAME)
        print('work folder      :', w)
        try:
            check(w)
        except SystemExit as e:
            print('PROBLEM:', e); ok = False
    here = os.path.dirname(os.path.abspath(__file__))
    in_repo = os.path.isdir(os.path.join(REPO, '.git'))
    print('code running from:', here, '(the repo)' if in_repo else '(an INSTALLED COPY: a snapshot, re-run install.ps1 after repo changes)')
    h = hashlib.sha1()
    for n in sorted(os.listdir(here)):
        if n.endswith('.py'):
            with open(os.path.join(here, n), 'rb') as fh:
                h.update(fh.read())
    print('code sha1        :', h.hexdigest()[:12])
    rules = os.path.join(REPO, 'RULES.md')
    if not os.path.exists(rules): rules = os.path.join(os.path.dirname(REPO), 'RULES.md')   # installed copy: next to scripts/
    if os.path.exists(rules):
        with open(rules, 'rb') as fh:
            print('RULES.md sha1    :', hashlib.sha1(fh.read()).hexdigest()[:12])
    else:
        print('PROBLEM: RULES.md missing'); ok = False
    return ok
