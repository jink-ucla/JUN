#!/usr/bin/env bash
# Train one candidate adapter with the paper's recipe (LoRA on Qwen3.5-4B, src/04_train/t_train.py), then optionally run its
# MDEV inference (scripts/infer_jun.sh). The merged checkpoint goes to $JUN_CKPT/<TAG>/merged; training is skipped when it
# already exists.
#
# Usage: scripts/train_adapter.sh TAG FAMILY SEED [--a8] [--data DATA_TAG] [--infer]
#   FAMILY  rt0 | rt1 | rt2 (trace adapters with gold T0, T1, T2x) | rl1 (list adapter) | rda | rdb (one adapter for both tasks)
#   SEED    1701 | 1702 | 1703 (replacements 1704, 1705); TAG is <FAMILY>_s<SEED> as run (e.g. rt2_s1702)
#   --a8    train on the A8-filtered build <data>a8 when r_text_check.py --write a8 wrote one (as run), else on <data>
#   --data  another training build under $JUN_WORK/private/JUN2/train (<DATA_TAG>_{train,val}.jsonl)
#   --infer then run the MDEV inference of the family: trace -> rinf_<gold>, list -> rinf_enum, both for rda / rdb
# Training data as run (docs/PIPELINE.md, stage S3): seed 1701 trains on the stored build, seed s > 1701 on the G3 draw
# g<s - 1700> (G3_SEED = 20261029 + 100 (s - 1701)):
#   rt0 -> rv1n, rv1ng2, rv1ng3   rt1 -> v1, rv1g2, rv1g3   rt2 -> v1a2x, rv1a2xg2, rv1a2xg3   rl1 -> v1e   rda -> rv1d   rdb -> rv1a2xd
# The frozen JUN is rt2_s1702 (trace, build rv1a2xg2, A8-filtered) with rl1_s1703 (list, build v1e, A8-filtered).
# Recipe: --epochs 1 --batch 32 --lr 2e-4 --rank 64 --alpha 128 --max-tokens 16000 --seed SEED (base: $JUN_BASE_MODEL, else
# Qwen/Qwen3.5-4B). Environment: JUN_PY_TRAIN (train environment), JUN_PY_VLLM (for --infer), JUN_WORK, JUN_CKPT.
# Recommended: run through src/00_common/run_private.py with a --step that names the tag, so r_health.py finds the training log:
#   python src/00_common/run_private.py --wp JUN2 --step train_rt2_s1702 -- bash scripts/train_adapter.sh rt2_s1702 rt2 1702 --a8
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE")
[ $# -ge 3 ] || { sed -n '6,11p' "${BASH_SOURCE[0]}" >&2; exit 64; }
TAG=$1; FAM=$2; SEED=$3; shift 3
A8=0; DATA=; INFER=0
while [ $# -gt 0 ]; do case "$1" in --a8) A8=1 ;; --data) DATA=$2; shift ;; --infer) INFER=1 ;; *) echo "unknown option $1" >&2; exit 64 ;; esac; shift; done
W=${JUN_WORK:-$REPO/work}; CK=${JUN_CKPT:-$W/checkpoints}; P=$W/private/JUN2
[[ "$SEED" =~ ^[0-9]+$ ]] && [ "$SEED" -ge 1701 ] || { echo "seed must be >= 1701" >&2; exit 64; }
G=; [ "$SEED" = 1701 ] || G=g$((SEED - 1700))
case "$FAM" in
  rt0) D=rv1n$G; KIND=trace; GOLD=t0 ;;
  rt1) D=${G:+rv1$G}; D=${D:-v1}; KIND=trace; GOLD=t1 ;;
  rt2) D=${G:+rv1a2x$G}; D=${D:-v1a2x}; KIND=trace; GOLD=t2 ;;
  rl1) D=v1e; KIND=list; GOLD=t1 ;;
  rda) D=rv1d; KIND=dual; GOLD=t1 ;;
  rdb) D=rv1a2xd; KIND=dual; GOLD=t2 ;;
  *) echo "unknown family $FAM" >&2; exit 64 ;;
esac
[ -n "$DATA" ] && D=$DATA
if [ "$A8" = 1 ] && [ -s "$P/train/${D}a8_train.jsonl" ]; then D=${D}a8; fi
echo "AGG step=train_adapter family=$FAM seed=$SEED variant=$D"
if [ ! -s "$CK/$TAG/merged/model.safetensors-00002-of-00002.safetensors" ]; then
  "${JUN_PY_TRAIN:-python}" "$REPO/src/04_train/t_train.py" --train "$P/train/${D}_train.jsonl" --val "$P/train/${D}_val.jsonl" \
    --out "$CK/$TAG" --epochs 1 --batch 32 --lr 2e-4 --rank 64 --alpha 128 --max-tokens 16000 --seed "$SEED"
fi
echo "AGG step=train_adapter phase=trained"
if [ "$INFER" = 1 ]; then
  M=$P/manifests; R=$P/raw
  case "$KIND" in
    trace) bash "$HERE/infer_jun.sh" trace "$CK/$TAG/merged" "$M/rinf_$GOLD.jsonl" "$R/$TAG.rinf_$GOLD.n1.jsonl" ;;
    list)  bash "$HERE/infer_jun.sh" list  "$CK/$TAG/merged" "$M/rinf_enum.jsonl" "$R/$TAG.rinf_enum.n1.jsonl" ;;
    dual)  bash "$HERE/infer_jun.sh" list  "$CK/$TAG/merged" "$M/rinf_enum.jsonl" "$R/$TAG.rinf_enum.n1.jsonl"
           bash "$HERE/infer_jun.sh" trace "$CK/$TAG/merged" "$M/rinf_$GOLD.jsonl" "$R/$TAG.rinf_$GOLD.n1.jsonl" ;;
  esac
  echo "AGG step=train_adapter phase=inferred"
fi
