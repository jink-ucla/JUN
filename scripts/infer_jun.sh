#!/usr/bin/env bash
# JUN adapter inference with the paper's evaluation settings: greedy vLLM generation through src/05_infer/jun2_infer.py on
# one GPU, thinking off, language model only, max-model-len 6144, max-num-seqs 128, gpu-memory-utilization 0.85, chunked
# prefill of 512 rows, seed 0.
#   trace: prompts/jl2_system_v1.txt + jl2_task_v1.txt, at most 2048 new tokens, --logprobs -1 --token-logprobs 8
#   list:  prompts/system_enum_v1.txt + prompt_enum_v1.txt (the frozen ENUM prompt), at most 1024 new tokens, --logprobs -1
# The same commands produced every adapter output of the paper: MDEV (rinf_t0|t1|t2, rinf_enum), the test sets (rtest924,
# renum_test924, rtest_<set>, renum_test_<set>), the item-level checks (rtest_cc3, renum_test_cc3), ReEvalMed
# (rtest_reevalmed, renum_test_reevalmed) and the demo pairs. Outputs are named <tag>.<manifest>.n1.jsonl as run, e.g.
# $JUN_WORK/private/JUN2/raw/rt2_s1702.rtest924.n1.jsonl; configs/spec_w05.json names these files.
#
# Usage:
#   scripts/infer_jun.sh trace CHECKPOINT MANIFEST OUT [extra jun2_infer.py arguments]
#   scripts/infer_jun.sh list  CHECKPOINT MANIFEST OUT [extra jun2_infer.py arguments]
#   scripts/infer_jun.sh --timing [OUT_DIR]
# CHECKPOINT is a merged checkpoint folder ($JUN_CKPT/<tag>/merged, see src/04_train/m_merge.py); MANIFEST a JL2 manifest
# (trace) or an ENUM manifest (list); OUT the output JSONL (resumed if it exists with the same settings).
# --timing runs, one after another on one GPU, the frozen trace adapter on rtest924, the frozen list adapter and the
# Qwen3.8-27B-FP8 teacher on renum_test924 (outputs in OUT_DIR, default $JUN_WORK/private/JUN2/raw/timing), and prints the
# wall seconds of each step as AGG lines. Run it through run_private.py and keep the receipt for src/06_eval/k_throughput.py:
#   python src/00_common/run_private.py --wp JUN2 --step timing -- bash scripts/infer_jun.sh --timing \
#       > $JUN_WORK/private/JUN2/timing_receipt.json
#   python src/06_eval/k_throughput.py --record $JUN_WORK/private/JUN2/timing_receipt.json --gpu 'NVIDIA H100 NVL'
# Environment: JUN_PY_VLLM (the vllm environment's python; default python), JUN_WORK, JUN_CKPT, JUN_TEACHER_MODEL /
# JUN_HF_MODELS (timing only). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE")
PY=${JUN_PY_VLLM:-python}
W=${JUN_WORK:-$REPO/work}; CK=${JUN_CKPT:-$W/checkpoints}; PR=$REPO/prompts
RUN=("$PY" "$REPO/src/05_infer/jun2_infer.py")
C=(--chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"language_model_only": true}' --tp 1 --max-model-len 6144
   --max-num-seqs 128 --gpu-mem 0.85 --seed 0 --temperature 0 --n 1 --chunk 512)
usage() { sed -n '12,15p' "${BASH_SOURCE[0]}" >&2; exit 64; }
trace() { local ck=$1 man=$2 out=$3; shift 3
  "${RUN[@]}" --model "$ck" --manifest "$man" --system "$PR/jl2_system_v1.txt" --task "$PR/jl2_task_v1.txt|$out|2048" \
    --logprobs -1 --token-logprobs 8 "${C[@]}" "$@"; }
list() { local ck=$1 man=$2 out=$3; shift 3
  for f in system_enum_v1.txt prompt_enum_v1.txt; do [ -s "$PR/$f" ] || { echo "missing prompts/$f" >&2; exit 66; }; done
  "${RUN[@]}" --model "$ck" --manifest "$man" --system "$PR/system_enum_v1.txt" --task "$PR/prompt_enum_v1.txt|$out|1024" \
    --logprobs -1 "${C[@]}" "$@"; }
step() { local name=$1; shift; local t0; t0=$(date +%s); "$@"; echo "AGG step=timing task=$name wall_s=$(( $(date +%s) - t0 ))"; }
case "${1:-}" in
  trace|list)
    [ $# -ge 4 ] || usage
    mode=$1; shift; mkdir -p "$(dirname "$3")"; "$mode" "$@" ;;
  --timing)
    O=${2:-$W/private/JUN2/raw/timing}; M=$W/private/JUN2/manifests; mkdir -p "$O"
    TT=${TRACE_TAG:-rt2_s1702}; LT=${LIST_TAG:-rl1_s1703}
    TEACHER=${JUN_TEACHER_MODEL:-${JUN_HF_MODELS:-models}/Qwen--Qwen3.8-27B-FP8}
    step trace   trace "$CK/$TT/merged" "$M/rtest924.jsonl"     "$O/$TT.rtest924.jsonl"
    step list    list  "$CK/$LT/merged" "$M/renum_test924.jsonl" "$O/$LT.renum_test924.jsonl"
    step teacher list  "$TEACHER"       "$M/renum_test924.jsonl" "$O/q27fp8.renum_test924.jsonl"
    echo "AGG step=timing phase=done" ;;
  *) usage ;;
esac
