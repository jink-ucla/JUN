#!/usr/bin/env bash
# One-time setup of the radeval environment (replaces the as-run install, NLTK and warm-up steps):
#   1. create the environment from requirements/radeval.txt (skipped when ENV already has a python);
#   2. download the NLTK tokenizers punkt and punkt_tab into $NLTK_DATA;
#   3. run src/08_comparators/b2_radeval.py once on made-up pairs built from tests/synthetic_reports.py, with network access, so
#      that stanza's resources and every RadEval metric model are downloaded into the caches ($HF_HOME, stanza_resources, and the
#      folders chexbert and radgraph in ~/.cache or, if set, $XDG_CACHE_HOME).
#      Later runs reuse them: b2_radeval.py runs stanza with REUSE_RESOURCES and run_private.py sets the Hugging Face offline flags.
# RadGraph: with the exact pins of requirements/radeval.txt, radeval 2.2.1's RadGraph imports as is; if it fails with
# ModuleNotFoundError, see docs/COMPARATORS.md, section 3 (RadGraph import).
# Usage: scripts/setup_radeval.sh [ENV]   (default envs/radeval; needs uv for step 1)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE")
ENV=${1:-$REPO/envs/radeval}; PY=$ENV/bin/python
: "${NLTK_DATA:?set NLTK_DATA (see env.example)}"
if [ ! -x "$PY" ]; then
  uv venv --python 3.11 "$ENV"
  uv pip install --python "$PY" -r "$REPO/requirements/radeval.txt"
fi
mkdir -p "$NLTK_DATA"
"$PY" -c "import nltk, os; [nltk.download(p, download_dir=os.environ['NLTK_DATA'], quiet=True) for p in ('punkt', 'punkt_tab')]"
W=${JUN_WORK:-$REPO/work}; T=$W/private/setup; mkdir -p "$T"
"$PY" - "$REPO/tests" "$T/synthetic_pairs.jsonl" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
from synthetic_reports import REPORTS                                         # author-written synthetic paragraphs
rows = [{'pair_uid': f'syn-{i:02d}', 'reference': a[2], 'candidate': b[2]} for i, (a, b) in enumerate(zip(REPORTS, REPORTS[1:] + REPORTS[:1]))]
open(sys.argv[2], 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
PY
JUN_WORK=$W "$PY" "$REPO/src/08_comparators/b2_radeval.py" --manifest "$T/synthetic_pairs.jsonl" --out-dir "$T/radeval_warmup" --dataset synthetic
echo "AGG step=setup_radeval phase=done"
