#!/usr/bin/env bash
# The LIST adapter's training data: the Qwen3.8-27B-FP8 teacher lists the discrepancies of every training pair of a build with
# the frozen ENUM prompt (prompts/system_enum_v1.txt + prompt_enum_v1.txt; greedy, thinking off, at most 1024 new tokens,
# prefix caching, max-model-len 4096, max-num-seqs 256, gpu-memory-utilization 0.92, chunk 2048, seed 0), then
# src/02_data/g5_enum.py turns the lists into ENUM training rows.
#   1. g5_enum.py manifest SRC_TAG    -> $JUN_WORK/private/JUN2/manifests/enumlab_<SRC_TAG>.jsonl (train + val pairs)
#   2. the teacher                    -> $JUN_WORK/private/JUN2/raw/enum27.enumlab_<SRC_TAG>.jsonl
#   3. g5_enum.py build SRC_TAG RAW OUT_TAG -> $JUN_WORK/private/JUN2/train/<OUT_TAG>_{train,val}.jsonl
# As run: SRC_TAG v1, OUT_TAG v1e (the list adapters rl1_*). The one-adapter builds were then merged:
#   g5_enum.py merge rv1d v1 v1e;  g5_enum.py merge rv1a2xd v1a2x v1e
# Usage: scripts/teacher_enum_labels.sh [SRC_TAG [OUT_TAG]]   (defaults v1 v1e)
# Environment: JUN_PY_VLLM (teacher), JUN_PY_RADEVAL (CPU steps), JUN_TEACHER_MODEL (default $JUN_HF_MODELS/Qwen--Qwen3.8-27B-FP8).
# Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE"); PR=$REPO/prompts
SRC=${1:-v1}; OUT=${2:-v1e}
W=${JUN_WORK:-$REPO/work}; P=$W/private/JUN2; CPU=${JUN_PY_RADEVAL:-python}
TEACHER=${JUN_TEACHER_MODEL:-${JUN_HF_MODELS:-models}/Qwen--Qwen3.8-27B-FP8}
for f in system_enum_v1.txt prompt_enum_v1.txt; do [ -s "$PR/$f" ] || { echo "missing prompts/$f" >&2; exit 66; }; done
"$CPU" "$REPO/src/02_data/g5_enum.py" manifest "$SRC" "$P/manifests/enumlab_$SRC.jsonl"
mkdir -p "$P/raw"
"${JUN_PY_VLLM:-python}" "$REPO/src/05_infer/jun2_infer.py" --model "$TEACHER" --manifest "$P/manifests/enumlab_$SRC.jsonl" \
  --system "$PR/system_enum_v1.txt" --task "$PR/prompt_enum_v1.txt|$P/raw/enum27.enumlab_$SRC.jsonl|1024" \
  --chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"language_model_only": true, "enable_prefix_caching": true}' \
  --tp 1 --max-model-len 4096 --max-num-seqs 256 --gpu-mem 0.92 --seed 0 --logprobs -1 --temperature 0 --n 1 --chunk 2048
"$CPU" "$REPO/src/02_data/g5_enum.py" build "$SRC" "$P/raw/enum27.enumlab_$SRC.jsonl" "$OUT"
