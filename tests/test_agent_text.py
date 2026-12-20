"""Lints for the text agents read (AGENTS.md, RULES.md, the skill, docs) and for the rules that used to be prose only.

Each check replaces a sentence that agents were asked to remember: if it can be checked, it is checked here.
Run: python -m unittest discover tests
"""
import os, re, subprocess, sys, unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from hybridsync import workroot  # noqa: E402

AGENT_TEXT = ['AGENTS.md', 'CLAUDE.md', 'GEMINI.md', 'RULES.md', 'skill/hybrid-sync/SKILL.md']
DOCS = ['README.md', 'docs/USAGE.md', 'docs/HOW_IT_WORKS.md', 'docs/AGENT_PROMPTS.md']
ROOT_BUDGET = 1600          # bytes: AGENTS.md + CLAUDE.md + GEMINI.md together (loaded into every agent's context)
RULES_BUDGET = 4500         # bytes: RULES.md holds only what no check can catch


def _read(rel):
    p = os.path.join(REPO, rel)
    if not os.path.exists(p):
        return ''
    with open(p, encoding='utf-8') as f:
        return f.read()


def _code():
    out = ''
    for n in sorted(os.listdir(os.path.join(REPO, 'hybridsync'))):
        if n.endswith('.py'):
            out += _read(os.path.join('hybridsync', n))
    return out


def known_commands():
    src = _read('hybridsync/__main__.py')
    cmds = set(re.findall(r"a\.cmd == '([a-z-]+)'", src))
    for grp in re.findall(r"a\.cmd in \(([^)]*)\)", src):
        cmds |= set(re.findall(r"'([a-z-]+)'", grp))
    for lst in re.findall(r"^[A-Z_]+ = \[([^\]]*)\]", src, re.M):
        cmds |= set(re.findall(r"'([a-z-]+)'", lst))
    return cmds | {'subs-apply', 'confirm-restore'}


class AgentTextDoesNotDrift(unittest.TestCase):
    """Commands, config keys and files named in agent text must exist: a stale instruction is worse than none."""

    def files(self):
        return [r for r in AGENT_TEXT + DOCS if _read(r)]

    def test_commands_exist(self):
        cmds = known_commands()
        self.assertIn('make', cmds); self.assertIn('check-sync', cmds)
        bad = []
        for rel in self.files():
            for m in re.finditer(r'(?:\bHS|python -m hybridsync|hs\.py"?)\s+([a-z][a-z-]+)', _read(rel)):
                if m.group(1) not in cmds and m.group(1) not in ('command', 'stage'):
                    bad.append(f'{rel}: {m.group(0)}')
        self.assertEqual(bad, [], 'agent text names commands the CLI does not have')

    def test_config_keys_exist(self):
        code = _code(); bad = []
        for rel in self.files():
            for sec, key in re.findall(r'`\[([a-z_]+)\]\s+([a-z_]+)', _read(rel)):
                if f"'{sec}'" not in code and f'[{sec}]' not in code:
                    bad.append(f'{rel}: [{sec}]')
                elif f"'{key}'" not in code and f'\n{key} ' not in code and f'{key} =' not in code:
                    bad.append(f'{rel}: [{sec}] {key}')
        self.assertEqual(bad, [], 'agent text names project.toml keys the code never reads')

    def test_referenced_files_exist(self):
        bad = []
        for rel in AGENT_TEXT:
            for ref in re.findall(r'`((?:[\w.-]+/)*[\w-]+\.(?:md|py|ps1|toml))`', _read(rel)):
                if ref.split('/')[0] in ('docs', 'skill', 'hybridsync', 'tests') or ref in ('RULES.md', 'AGENTS.md', 'SKILL.md', 'install.ps1'):
                    cands = [os.path.join(REPO, ref), os.path.join(REPO, 'skill', 'hybrid-sync', ref)]
                    if not any(os.path.exists(c) for c in cands):
                        bad.append(f'{rel}: {ref}')
        self.assertEqual(bad, [])

    def test_root_instructions_are_small_and_single_source(self):
        size = sum(len(_read(r).encode('utf-8')) for r in ('AGENTS.md', 'CLAUDE.md', 'GEMINI.md'))
        self.assertLessEqual(size, ROOT_BUDGET, 'root instructions grew: add a test or a code check instead of prose')
        if _read('RULES.md'):
            self.assertLessEqual(len(_read('RULES.md').encode('utf-8')), RULES_BUDGET)
        for alias in ('CLAUDE.md', 'GEMINI.md'):          # pointers only: one source of rules for every agent
            t = _read(alias)
            if t:
                self.assertIn('AGENTS.md', t); self.assertLess(len(t.splitlines()), 6, alias)

    def test_installer_ships_what_the_skill_needs(self):
        ps = _read('install.ps1')
        for rel in ('AGENTS.md', 'CLAUDE.md', 'GEMINI.md', 'RULES.md'):
            if _read(rel):
                self.assertIn(f"'{rel}'", ps, f'install.ps1 does not copy {rel}')
        if os.path.isdir(os.path.join(REPO, 'skill', 'hybrid-sync', 'references')):
            self.assertIn(r'skill\hybrid-sync\references', ps, 'install.ps1 does not copy the skill references')


class RepoStaysClean(unittest.TestCase):
    """'Never put work files in this repo' as a check: media, work folders and scratch dirs fail the suite."""
    MEDIA = ('.mkv', '.mp4', '.mka', '.ac3', '.eac3', '.dts', '.wav', '.flac', '.m2ts', '.vob', '.sup', '.pcm')

    def test_no_work_files_in_repo(self):
        bad = []
        for d, dirs, files in os.walk(REPO):
            rel = os.path.relpath(d, REPO)
            dirs[:] = [x for x in dirs if x not in ('.git', '__pycache__', '.claude')]
            for x in dirs:
                if x in (workroot.WORK_NAME, 'jobs', 'scratch', 'work') or x.endswith('_hybrid'):
                    bad.append(os.path.join(rel, x))
            for f in files:
                if f.lower().endswith(self.MEDIA) or f in ('state.json', 'project.toml'):
                    bad.append(os.path.join(rel, f))
        self.assertEqual(bad, [], 'work files inside the repo: they belong in <video folder>\\hybridsync_work')

    def test_no_loose_scripts_at_root(self):
        loose = [f for f in os.listdir(REPO) if f.endswith(('.py', '.bat', '.cmd')) or
                 (f.endswith('.ps1') and f != 'install.ps1')]
        self.assertEqual(loose, [], 'helper scripts at the repo root: put them in the work folder')


class CliEnforcesRules(unittest.TestCase):
    """Rules that are now refusals instead of sentences."""

    def run_cli(self, *args, env=None):
        return subprocess.run([sys.executable, '-m', 'hybridsync', *args], cwd=REPO, capture_output=True, text=True,
                              env=env, timeout=60)

    def test_make_requires_original_language(self):
        d = os.path.join(os.path.expanduser('~'), 'hs_no_such_dir_for_test')
        p = self.run_cli('make', '--video', os.path.join(d, 'v.mkv'), '--audio', os.path.join(d, 'a.mkv'),
                         '--title', 'X', '--year', '2000', '--dir', os.path.join(d, 'p'))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('--default-lang', p.stderr)
        self.assertFalse(os.path.exists(d), 'make created files before refusing')

    def test_preflight_refuses_without_ffmpeg(self):
        with mock.patch('shutil.which', return_value=None):
            with self.assertRaises(SystemExit) as e:
                workroot.preflight()
        self.assertIn('ffmpeg', str(e.exception))

    def test_every_final_mux_strips_uploader_metadata(self):
        for mod in ('make.py', 'mux.py', 'retime.py', 'cadence.py'):
            src = _read(os.path.join('hybridsync', mod))
            self.assertIn("'-map_metadata', '-1'", src, mod)
            self.assertIn('naming.', src, f'{mod} must name the file through naming.py')

    def test_every_pipeline_ends_in_the_audio_gate(self):
        self.assertIn('audioqa.gate(', _read('hybridsync/__main__.py'))
        self.assertIn('audioqa.gate(', _read('hybridsync/make.py'))
        self.assertIn("sys.exit('AUDIO QA FAILED", _read('hybridsync/__main__.py'))

    def test_naming_never_downloads(self):
        src = _read('hybridsync/naming.py')
        for bad in ('urllib', 'requests', 'http://', 'https://'):
            self.assertNotIn(bad, src)


if __name__ == '__main__':
    unittest.main()
