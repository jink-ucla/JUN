"""Path bootstrap of the JUN pipeline (standard library only).

Every script and test starts with the standard header

    import os, sys
    _HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
    import _paths  # noqa: E402

which works from src/NN_<stage>/ and tests/ (one of the two inserted folders is src/). Importing this module
inserts every src/NN_<stage>/ folder into sys.path right after the script's own folder,
so that modules import their siblings by bare name (import jun2lib, import e_eval as E). The digit-led folder names cannot
be imported as packages, so nothing here can shadow an installed package; every shipped module basename is unique
(tests/test_imports.py checks this).

Roots:
  SRC      this folder (src/)
  REPO     the repository root
  PROMPTS  <repo>/prompts                       frozen prompt templates
  CONFIGS  <repo>/configs                       registries, declarations, corpora template, checksums
  SPEC     $JUN_SPEC, default <repo>/configs/spec_w05.json   the settings behind the numbers of the article
  CC3_SPEC $JUN_CC3_SPEC, default <repo>/configs/cc3_w05.json   the same for the item-level checks
  WORK     $JUN_WORK, default <repo>/work       data and outputs (zones private/, public/, qual/, results/); gitignored
  PRIV     $JUN_WORK/private                    restricted per-item data and outputs
  RES      $JUN_WORK/results                    aggregate results (JSON)
  CKPT     $JUN_CKPT, default $JUN_WORK/checkpoints   trained adapters and merged checkpoints (<tag>/adapter, <tag>/merged)
  STRICT   True when JUN_STRICT=1: the output leak gate runs in strict mode (see 00_common/safeio.py)
  work(*parts)  a path under WORK
Importing this module changes sys.path only; it creates no directory.
"""
import os
import re
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SRC)
PROMPTS = os.path.join(REPO, 'prompts')
CONFIGS = os.path.join(REPO, 'configs')
SPEC = os.path.abspath(os.path.expanduser(os.environ.get('JUN_SPEC') or os.path.join(CONFIGS, 'spec_w05.json')))
CC3_SPEC = os.path.abspath(os.path.expanduser(os.environ.get('JUN_CC3_SPEC') or os.path.join(CONFIGS, 'cc3_w05.json')))
WORK = os.path.abspath(os.path.expanduser(os.environ.get('JUN_WORK') or os.path.join(REPO, 'work')))
PRIV = os.path.join(WORK, 'private')
RES = os.path.join(WORK, 'results')
CKPT = os.path.abspath(os.path.expanduser(os.environ.get('JUN_CKPT') or os.path.join(WORK, 'checkpoints')))
STRICT = os.environ.get('JUN_STRICT') == '1'


def work(*parts):
    """A path under WORK."""
    return os.path.join(WORK, *parts)


STAGE = re.compile(r'\d\d_[A-Za-z0-9_]+')
STAGES = sorted(d for d in os.listdir(SRC) if STAGE.fullmatch(d) and os.path.isdir(os.path.join(SRC, d)))
_folders = [os.path.join(SRC, d) for d in STAGES]


def _install():
    """Insert the stage folders right after sys.path[0] (the script's own folder), each once, in stage order."""
    have = {os.path.normcase(os.path.realpath(p)) for p in sys.path[1:] if p}
    new = [p for p in _folders if os.path.normcase(os.path.realpath(p)) not in have]
    sys.path[1:1] = new


_install()
