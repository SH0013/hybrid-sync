"""Entry point used by the skill: runs the bundled hybridsync package (or the repo checkout)."""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
if not os.path.isdir(os.path.join(_here, 'hybridsync')):
    _repo = os.path.abspath(os.path.join(_here, '..', '..', '..'))
    if os.path.isdir(os.path.join(_repo, 'hybridsync')):
        sys.path.insert(0, _repo)
from hybridsync.__main__ import main

if __name__ == '__main__':
    main()
