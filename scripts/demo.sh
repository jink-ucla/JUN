#!/usr/bin/env bash
# JUN on demonstration pairs (Figure 1 and Tables 2 and 3 of the paper).
#   scripts/demo.sh gpu   the frozen adapters on the fictional demo pair: examples/demo/make_demo.py writes the JL2 and ENUM
#                         manifests to $JUN_WORK/qual/JUN2_demo, scripts/infer_jun.sh runs the trace adapter rt2_s1702 and the
#                         list adapter rl1_s1703 on them, and src/10_paper/show_frozen_demo.py prints the numbered sentences,
#                         the trace items with their policy weights, the list, T, L, S = 0.5 T + 0.5 L, the adapter agreement
#                         and the reconciled list, and writes $JUN_WORK/qual/JUN2_demo/frozen_demo.json. Needs one GPU, the
#                         vllm environment and the two merged checkpoints ($JUN_CKPT/rt2_s1702/merged, $JUN_CKPT/rl1_s1703/merged;
#                         the adapters will be distributed through PhysioNet, see NOTICE.md). supplement/S8_demo_outputs.json
#                         holds the frozen JUN's outputs on the same pair, for comparison.
#   scripts/demo.sh cpu   no GPU and no model: one made-up pair with hand-written outputs in the two adapters' formats (they are
#                         NOT model outputs) goes through the same parser, policy, fusion and reconciliation
#                         (show_frozen_demo.py), to show how T, L, S and the reconciled list are computed. Needs only Python
#                         (requirements/core.txt).
# Environment: JUN_WORK, JUN_CKPT, JUN_PY_VLLM (gpu), JUN_PY_RADEVAL or python (CPU steps).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE")
W=${JUN_WORK:-$REPO/work}; CK=${JUN_CKPT:-$W/checkpoints}; D=$W/qual/JUN2_demo; CPU=${JUN_PY_RADEVAL:-python}
export JUN_WORK=$W
case "${1:-cpu}" in
  gpu)
    [ -f "$REPO/examples/demo/make_demo.py" ] || { echo "examples/demo/make_demo.py not found" >&2; exit 66; }
    "$CPU" "$REPO/examples/demo/make_demo.py"
    bash "$HERE/infer_jun.sh" trace "$CK/rt2_s1702/merged" "$D/demo_jl2.jsonl"  "$D/rt2_s1702.demo_jl2.jsonl"
    bash "$HERE/infer_jun.sh" list  "$CK/rl1_s1703/merged" "$D/demo_enum.jsonl" "$D/rl1_s1703.demo_enum.jsonl"
    "$CPU" "$REPO/src/10_paper/show_frozen_demo.py" --policy P1 --w 0.5 --json "$D/frozen_demo.json" ;;
  cpu)
    S=$D/synthetic; mkdir -p "$S"
    "$CPU" - "$REPO/src" "$S" <<'PY'
import json, os, sys
sys.path.insert(1, sys.argv[1]); import _paths  # noqa: F401
import jun2lib as J
out = sys.argv[2]
ref = 'Heart size is normal. Small left pleural effusion. No pneumothorax.'          # made-up example, written for this demo
cand = 'Heart size is normal. Large left pleural effusion. Right lower lobe opacity.'
txt, nr, nc = J.format_input(ref, cand)
uid = 'synthetic-1'
trace = '\n'.join(['R1: cardiomegaly | absent | - | MATCH C1',                 # hand-written in the trace adapter's format
                   'R2: pleural effusion | present | left, small | SEVERITY C2',
                   'R3: pneumothorax | absent | - | MISSING',
                   'C3: opacity | present | right lower lobe | ADDED'])
lst = {'discrepancies': [                                                        # hand-written in the list adapter's format
    {'category': 'D', 'candidate_quote': 'Large left pleural effusion', 'reference_quote': 'Small left pleural effusion', 'clinically_significant': True},
    {'category': 'A', 'candidate_quote': 'Right lower lobe opacity', 'reference_quote': '', 'clinically_significant': True},
    {'category': 'B', 'candidate_quote': '', 'reference_quote': 'No pneumothorax', 'clinically_significant': False}], 'total': 3}
def w(name, rows):
    with open(os.path.join(out, name), 'w') as f: f.write(''.join(json.dumps(r) + '\n' for r in rows))
w('demo_jl2.jsonl', [{'pair_uid': uid, 'reference': ref, 'candidate': cand, 'jun_input': txt, 'n_ref_sent': nr, 'n_cand_sent': nc}])
w('demo_enum.jsonl', [{'pair_uid': uid, 'reference': ' '.join(J.segment(ref)), 'candidate': ' '.join(J.segment(cand))}])
w('trace.jsonl', [{'pair_uid': uid, 'gens': [{'text': trace, 'finish_reason': 'stop'}]}])
w('list.jsonl', [{'pair_uid': uid, 'gens': [{'text': json.dumps(lst), 'finish_reason': 'stop'}]}])
PY
    "$CPU" "$REPO/src/10_paper/show_frozen_demo.py" --jl2-manifest "$S/demo_jl2.jsonl" --enum-manifest "$S/demo_enum.jsonl" \
      --trace-raw "$S/trace.jsonl" --list-raw "$S/list.jsonl" --policy P1 --w 0.5 --json "$S/synthetic_demo.json" ;;
  *) echo "usage: scripts/demo.sh [cpu|gpu]" >&2; exit 64 ;;
esac
