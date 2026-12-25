#!/usr/bin/env bash
# The Qwen3.8-27B-FP8 teacher as atomizer: every row of an atomizer manifest (rows {pair_uid, numbered, n}: the numbered
# sentences of one report text) becomes a JSON list of findings constrained by prompts/atomize_schema_v1.json (vLLM structured
# outputs), with prompts/atomize_system_v1.txt and atomize_task_v1.txt; greedy, thinking off, at most 2048 new tokens,
# max-model-len 4096, max-num-seqs 96, gpu-memory-utilization 0.92, chunk 512, seed 0 (the settings of the MDEV atomizer run).
# Atomizer manifests and the output names the pipeline reads (paths under $JUN_WORK/private/JUN2):
#   training pool   pool/atomize_manifest.jsonl (g1_pool.py)        -> atoms/atoms_v1.shard<i>.jsonl (read by g3_augment.py, G3_ATOMS=v1)
#   MDEV texts      mdev/atomize_mdev.jsonl (r_mdev_build.py)        -> atoms/oracle_rmdev_v1.jsonl (r_targets.py; or scripts/mdev_teacher.sh)
#   test texts      m_oracle.py --manifest manifests/rtest924.jsonl  -> the path of the gold-pipeline row in configs/spec_w05.json
#   item checks     manifests/atomize_cc3.jsonl (p_cc3_views.py)     -> atoms/oracle_cc3_v1.jsonl (cc3lib.ATOMS)
# Usage: scripts/teacher_atomize.sh MANIFEST OUT [extra jun2_infer.py arguments, e.g. --shard 0/2]
# Environment: JUN_PY_VLLM, JUN_TEACHER_MODEL (default $JUN_HF_MODELS/Qwen--Qwen3.8-27B-FP8).
# Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE"); PR=$REPO/prompts
[ $# -ge 2 ] || { sed -n '11p' "${BASH_SOURCE[0]}" >&2; exit 64; }
MAN=$1; OUT=$2; shift 2
TEACHER=${JUN_TEACHER_MODEL:-${JUN_HF_MODELS:-models}/Qwen--Qwen3.8-27B-FP8}
mkdir -p "$(dirname "$OUT")"
"${JUN_PY_VLLM:-python}" "$REPO/src/05_infer/jun2_infer.py" --model "$TEACHER" --manifest "$MAN" --system "$PR/atomize_system_v1.txt" \
  --task "$PR/atomize_task_v1.txt|$OUT|2048" --json-schema "$PR/atomize_schema_v1.json" \
  --chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"language_model_only": true}' --tp 1 --max-model-len 4096 \
  --max-num-seqs 96 --gpu-mem 0.92 --seed 0 --logprobs -1 --temperature 0 --n 1 --chunk 512 "$@"
