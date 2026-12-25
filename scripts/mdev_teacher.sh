#!/usr/bin/env bash
# The teacher guards on MDEV (Appendix B): the Qwen3.8-27B-FP8 atomizer on every distinct MDEV text (main and extension pairs;
# target y_oracle), then two greedy ENUM runs on the MDEV pairs with the teacher-label settings, the second in reverse order so
# that batch composition differs (target y_enum; run 1 is also the list teacher's MDEV reading q27e1).
#   main:      private/JUN2/mdev/atomize_mdev.jsonl   -> private/JUN2/atoms/oracle_rmdev_v1.jsonl
#              private/JUN2/mdev/judge_mdev_pairs.jsonl -> private/JUN2/mdev/raw/q27.enum.run{1,2}.jsonl
#   x (only when r_targets.py says the variance extension is due):
#              private/JUN2/mdev/judge_mdevx_pairs.jsonl -> private/JUN2/mdev/raw/q27.enum.run{1,2}.x.jsonl
# Settings: atomizer as scripts/teacher_atomize.sh; ENUM at most 1024 new tokens, thinking off, prefix caching, max-model-len 4096,
# max-num-seqs 256, gpu-memory-utilization 0.92, chunk 2048, seed 0.
# Usage: scripts/mdev_teacher.sh [x]
# Environment: JUN_PY_VLLM, JUN_WORK, JUN_TEACHER_MODEL (default $JUN_HF_MODELS/Qwen--Qwen3.8-27B-FP8).
# Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE"); PR=$REPO/prompts
W=${JUN_WORK:-$REPO/work}; P=$W/private/JUN2; PY=${JUN_PY_VLLM:-python}
TEACHER=${JUN_TEACHER_MODEL:-${JUN_HF_MODELS:-models}/Qwen--Qwen3.8-27B-FP8}
case "${1:-}" in
  '') PAIRS=$P/mdev/judge_mdev_pairs.jsonl; X= ;;
  x)  PAIRS=$P/mdev/judge_mdevx_pairs.jsonl; X=.x ;;
  *)  echo "usage: scripts/mdev_teacher.sh [x]" >&2; exit 64 ;;
esac
for f in system_enum_v1.txt prompt_enum_v1.txt; do [ -s "$PR/$f" ] || { echo "missing prompts/$f" >&2; exit 66; }; done
if [ -z "$X" ]; then
  bash "$HERE/teacher_atomize.sh" "$P/mdev/atomize_mdev.jsonl" "$P/atoms/oracle_rmdev_v1.jsonl"
fi
mkdir -p "$P/mdev/raw"
for RUN in 1 2; do
  REV=(); [ "$RUN" = 2 ] && REV=(--reverse)
  "$PY" "$REPO/src/05_infer/jun2_infer.py" --model "$TEACHER" --manifest "$PAIRS" --system "$PR/system_enum_v1.txt" \
    --task "$PR/prompt_enum_v1.txt|$P/mdev/raw/q27.enum.run$RUN$X.jsonl|1024" ${REV[@]+"${REV[@]}"} --chat-kwargs '{"enable_thinking": false}' \
    --engine-kwargs '{"language_model_only": true, "enable_prefix_caching": true}' --tp 1 --max-model-len 4096 --max-num-seqs 256 \
    --gpu-mem 0.92 --seed 0 --logprobs -1 --temperature 0 --n 1 --chunk 2048
done
echo "AGG step=mdev_teacher phase=done"
