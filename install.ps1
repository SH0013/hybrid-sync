param(
    # Folder that should receive the skill, e.g. an Antigravity workspace's .agents\skills,
    # or $HOME\.claude\skills for Claude Code, or the Codex skills folder.
    [Parameter(Mandatory = $true)][string]$SkillsDir
)
# Copies the skill (SKILL.md + RULES.md + AGENTS.md + scripts + the CURRENT pipeline code) into $SkillsDir\hybrid-sync.
# Re-run this after every change to the repo: an installed copy is a snapshot, and an agent that runs an old
# snapshot does not get new rules or fixes. `python -m hybridsync doctor` prints which copy is running.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dst = Join-Path $SkillsDir 'hybrid-sync'
if (Test-Path (Join-Path $dst 'scripts\hybridsync')) { Remove-Item (Join-Path $dst 'scripts\hybridsync') -Recurse -Force }
New-Item -ItemType Directory -Force (Join-Path $dst 'scripts\hybridsync') | Out-Null
Copy-Item (Join-Path $here 'skill\hybrid-sync\SKILL.md') $dst -Force
foreach ($f in 'RULES.md', 'AGENTS.md', 'GEMINI.md', 'CLAUDE.md') { Copy-Item (Join-Path $here $f) $dst -Force }
Copy-Item (Join-Path $here 'skill\hybrid-sync\scripts\hs.py') (Join-Path $dst 'scripts') -Force
New-Item -ItemType Directory -Force (Join-Path $dst 'references') | Out-Null
Copy-Item (Join-Path $here 'skill\hybrid-sync\references\*.md') (Join-Path $dst 'references') -Force
Copy-Item (Join-Path $here 'hybridsync\*') (Join-Path $dst 'scripts\hybridsync') -Force -Exclude '__pycache__'
Write-Output "installed hybrid-sync skill to $dst"
Write-Output "rules: $(Join-Path $dst 'RULES.md')  (point Codex/Antigravity at AGENTS.md / GEMINI.md in that folder or in the repo)"
