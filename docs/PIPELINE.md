# Pipeline: end-to-end run order

This page lists every stage of the paper's pipeline in run order, with the commands, the main inputs and outputs (relative to
`$JUN_WORK`) and the run tags used. The frozen configuration is the trace adapter **`rt2_s1702`** with the list adapter
**`rl1_s1703`**, policy **P1** and fusion weight **w = 0.5**. Which script made which table or figure: [PAPER_MAP.md](PAPER_MAP.md).
Data placement: [DATA.md](DATA.md). Internal names: [GLOSSARY.md](GLOSSARY.md). Comparator settings: [COMPARATORS.md](COMPARATORS.md).

## Conventions

```bash
source ~/jun.env                         # a filled copy of env.example (JUN_WORK, JUN_CKPT, JUN_PY_*, ...)
umask 077                                # some commands below write restricted text with a shell redirect (cat ... > rinf_*.jsonl)
cd /path/to/JUN                          # the repository root
CPU=$JUN_PY_RADEVAL                      # CPU steps ran with the radeval environment
VLLM=$JUN_PY_VLLM; HF=$JUN_PY_HF; TRAIN=$JUN_PY_TRAIN
P=$JUN_WORK/private/JUN2; M=$P/manifests
RP="$CPU -I src/00_common/run_private.py --wp JUN2 --step"   # optional wrapper, required in strict mode
```

Every step can be wrapped as `$RP <name> -- <command>`: the command's whole output goes to a private log under
`private/logs/JUN2/`, and the wrapper prints a receipt with the exit code and the `AGG` lines that pass the leak gate. In
strict mode (`JUN_STRICT=1`) the scripts that read restricted report text refuse to run without it (two exceptions:
[DATA.md](DATA.md), section 4). Every script prints counts only; most outputs are write-once (a rerun with identical inputs
keeps them, a different rerun refuses).

The scripts read the settings of the paper's evaluation by default: `configs/spec_w05.json` and, for the item-level checks,
`configs/cc3_w05.json`. What was fixed before the final evaluation and what was set after it: [PROVENANCE.md](PROVENANCE.md),
section 3. Steps that read labels are marked **[labels]**.

## S0. Environments and data

```bash
# environments (requirements/*.txt; see the README); the radeval environment also needs its resources:
bash scripts/setup_radeval.sh envs/radeval
# data: place the datasets as docs/DATA.md says; optional strict mode: build the shingle index (docs/DATA.md, section 4)
```

## S1. Benchmark manifests, membership, secondary sets, test manifests

| Step | Command | Writes |
|---|---|---|
| 1 | `$CPU src/02_data/build_benchmark_manifests.py --rexval-reports $X/rexval-dataset/1.0.0/50_samples_gt_and_candidates.csv --rexval-errors $X/rexval-dataset/1.0.0/6_valid_raters_per_rater_error_categories.csv --radevalx-significant <RadEvalX significant table> --radevalx-insignificant <RadEvalX insignificant table> --mimic-master <sectioned MIMIC-CXR table>` (with `X=$JUN_WORK/private/external`) | `private/benchmarks/private_{rexval,radevalx,radeval_expert}.jsonl`, `quarantine.json` |
| 2 | `$CPU src/02_data/b_manifests.py` | `private/manifests/dev924.jsonl`, `results/B1/manifests.json` |
| 3 | `$CPU src/02_data/m_official_membership.py` | `private/JUN2/manifests/official_membership.jsonl`, `private/JUN2/mdev/bench_exclusion.jsonl`, `results/JUN2/TEST_REGISTRY.json`, `results/JUN2/R0_official_membership.json` |
| 4 | for `B` in `radpref radjudge rateeval`: `$CPU src/09_benchmarks/run_ingest.py --bench $B --net --check`, then without `--check`; then `--bench refisco` (local copy, `$JUN_REFISCO_CSV`) | `private/JUN2/downloads/<set>/`, `private/JUN2/manifests/bench_<set>.jsonl` (+ `bench_rateeval_t*_nonmember.jsonl`), exclusion rows, `results/JUN2/ingest_*.json` |
| 5 | `$CPU src/02_data/m_official_membership.py exclusion` | exclusion rows of every registered set; `results/JUN2/BENCH_EXCLUSION.json` (gaps must be 0) |
| 6 | `$CPU src/05_infer/m_test_manifests.py` | `rtest924`, `renum_test924`, `rtest_<set>`, `renum_test_<set>` under `private/JUN2/manifests/`; `results/JUN2/TEST_MANIFESTS.json` |
| 7 | `$CPU src/06_eval/r_registry.py check` | `results/JUN2/R0_registry.json` (label-free: counts, label sources present, the two registries agree) |
| 8 | `$CPU src/06_eval/build_rexval_raters.py` **[labels]** | `private/A8/raters.jsonl` (the ReXVal six-reader table; read at S10) |

The secondary sets are declared in `configs/test_registry.json` with role `secondary`.

## S2. Training pool and its atomization

```bash
$CPU src/02_data/g1_pool.py --source-index <eligible-study index.sqlite3>        # private/JUN2/pool/units.jsonl, atomize_manifest.jsonl
$CPU src/02_data/g1b_pool_full.py --mimic-cxr-dir $JUN_WORK/private/external/mimic-cxr/2.0.0 --exclusion-union <union.json>
                                                                                   # units_full.jsonl (boilerplate pool of A8 only)
for i in 0 1; do bash scripts/teacher_atomize.sh $P/pool/atomize_manifest.jsonl $P/atoms/atoms_v1.shard$i.jsonl --shard $i/2; done
G2_TAG=v1 $CPU src/02_data/g2_qa.py                                               # results/JUN2/G2_atoms_qa_v1.json (Appendix F, "Atoms")
```
Seeds: pool sampling 20261029 (G1_N = 16,000 studies), G1b 20261030 (G1B_N = 40,000). The source index and the exclusion union
are non-public inputs ([DATA.md](DATA.md), section 3).

## S3. Trace training pairs (G3 builds)

`src/02_data/g3_augment.py` turns pool sections into reference / candidate pairs with error operators and aligner gold. Every
build uses `G3_ATOMS=atoms_v1 G3_NTRAIN=40000 G3_NVAL=1500` and the defaults of `G3_UNITS`, `G3_PA7`, `G3_PA8`, `G3_RETRIEVAL`.

| Build (`G3_TAG`) | `G3_SEED` | `JUN2_ALIGN_FEATS` | `G3_OPS2` | Gold | Trains |
|---|---|---|---|---|---|
| `v1` | 20261029 | (empty) | 0 | T1 | `rt1_s1701` |
| `v1a2x` | 20261029 | `devpos,meas,multi,family2` | 1 | T2x | `rt2_s1701` |
| `rv1n` | 20261029 | `norestate` | 0 | T0 | `rt0_s1701` |
| `rv1g2`, `rv1g3` | 20261129, 20261229 | (empty) | 0 | T1 | `rt1_s1702`, `rt1_s1703` |
| `rv1a2xg2`, `rv1a2xg3` | 20261129, 20261229 | `devpos,meas,multi,family2` | 1 | T2x | `rt2_s1702` (frozen), `rt2_s1703` |
| `rv1ng2`, `rv1ng3` | 20261129, 20261229 | `norestate` | 0 | T0 | `rt0_s1702`, `rt0_s1703` |

```bash
# example: the frozen trace build
env G3_TAG=rv1a2xg2 G3_SEED=20261129 G3_ATOMS=atoms_v1 G3_NTRAIN=40000 G3_NVAL=1500 G3_OPS2=1 \
    JUN2_ALIGN_FEATS=devpos,meas,multi,family2 $CPU src/02_data/g3_augment.py     # private/JUN2/train/rv1a2xg2_{train,val}.jsonl
```
The paired draws use `G3_SEED = 20261029 + 100 (s - 1701)` for seed `s`.

## S4. List teacher labels, d1 builds, the A8 filter, validation manifests

```bash
bash scripts/teacher_enum_labels.sh v1 v1e                 # enumlab_v1 manifest -> 27B ENUM lists -> private/JUN2/train/v1e_{train,val}.jsonl
$CPU src/02_data/g5_enum.py merge rv1d v1 v1e              # d1 builds (one adapter, both tasks)
$CPU src/02_data/g5_enum.py merge rv1a2xd v1a2x v1e
# A8 benchmark-text filter: after every set is ingested (S1) and the exclusion gaps are 0
$CPU src/02_data/r_text_check.py --write a8                # <build>a8_{train,val}.jsonl where rows were dropped; results/JUN2/R2_bench_text_check.json
# synthetic-validation manifests of the health gate (on the a8 build when one exists)
for G in v1 v1a2x rv1n; do B=$G; [ -s $P/train/${G}a8_val.jsonl ] && B=${G}a8
  $CPU src/04_train/e_synval.py --make-manifest --val $P/train/${B}_val.jsonl --out $M/rsynval_$G.jsonl --limit 1000; done
$CPU src/02_data/g5_enum.py view $M/rsynval_v1.jsonl $M/rlistval.jsonl
```
As run, every candidate trained on the A8-filtered version of its build where `r_text_check.py` wrote one.

## S5. Training

`scripts/train_adapter.sh` maps a family and seed to its build and runs `src/04_train/t_train.py` with the fixed recipe
`--epochs 1 --batch 32 --lr 2e-4 --rank 64 --alpha 128 --max-tokens 16000 --seed S`; the trainer merges the adapter into a
vLLM-loadable checkpoint (`$JUN_CKPT/<tag>/{adapter,merged}`).

```bash
for F in rda rdb rt0 rt1 rt2 rl1; do for S in 1701 1702 1703; do
  $RP train_${F}_s$S -- bash scripts/train_adapter.sh ${F}_s$S $F $S --a8; done; done
# with the adapters from PhysioNet instead (see NOTICE.md): merge each into a checkpoint
$TRAIN src/04_train/m_merge.py $JUN_CKPT/rt2_s1702/adapter $JUN_CKPT/rt2_s1702/merged
```
Families: `rt0` / `rt1` / `rt2` trace adapters on T0 / T1 / T2x gold, `rl1` list adapters on `v1e`, `rda` / `rdb` one adapter
for both tasks on `rv1d` / `rv1a2xd`. A run that fails the health gate (S7) is replaced by seed 1704, then 1705. The `--step`
name holds the tag, so `r_health.py` finds the training log (`private/logs/*/*<tag>*.log`).

## S6. MDEV: reserve, build, known-error stratum, judges, targets

```bash
X=$JUN_WORK/private/external/mimic-cxr/2.0.0
$CPU src/03_mdev/r_mdev_reserve.py --mimic-cxr-dir $X --source-index <index> --source-metadata <metadata.jsonl> \
     --exclusion-union <union.json> --exclude-lists NAME=PATH ... --seed 20261102 --ref-share 0.15 --min-ref-patients 2880
                                                                  # reserve_sections.jsonl, mdev_refs.jsonl, results/JUN2/R1_feasibility.json
$CPU src/03_mdev/r_mdev_build.py features --parts chexbert,bertscore --mimic-cxr-dir $X     # GPU, radeval environment
for i in 0 1 2 3; do $CPU src/03_mdev/r_mdev_build.py features --parts radgraph --shard $i/4 --mimic-cxr-dir $X; done
$CPU src/03_mdev/r_mdev_build.py build --seed 20261102 --mimic-cxr-dir $X       # rmdev{,_imp,_fnd,_lc}, renum_mdev, rmdevx*, judge texts
$CPU src/03_mdev/r_mdev_k.py --mimic-cxr-dir $X --seed 20261102 --judge-sample 1500   # rmdevk, renum_mdevk, k_truth, judge_mdev.jsonl
# candidate inference manifests: MDEV + K + extension + the synthetic-validation rows of the matching build
cd $M && cat rmdev.jsonl rmdevk.jsonl rmdevx.jsonl rsynval_rv1n.jsonl > rinf_t0.jsonl \
      && cat rmdev.jsonl rmdevk.jsonl rmdevx.jsonl rsynval_v1.jsonl > rinf_t1.jsonl \
      && cat rmdev.jsonl rmdevk.jsonl rmdevx.jsonl rsynval_v1a2x.jsonl > rinf_t2.jsonl \
      && cat renum_mdev.jsonl renum_mdevk.jsonl renum_mdevx.jsonl rlistval.jsonl > rinf_enum.jsonl && cd -
```

MDEV judges (outputs in `private/JUN2/mdev/raw/`, names of `src/03_mdev/r_names.py`; settings in [COMPARATORS.md](COMPARATORS.md)):

```bash
J=$P/mdev/judge_mdev.jsonl; R=$P/mdev/raw; PR=prompts
for i in 0 1; do   # Gemma 4 31B-it (transformers), two shards
  $HF src/05_infer/llm_infer_hf.py --model <gemma-4-31B-it> --manifest $J --system $PR/system_enum_v1.txt \
      --task "$PR/prompt_direct_v1.txt|$R/g31.direct.s$i.jsonl|8" --task "$PR/prompt_enum_v1.txt|$R/g31.enum.s$i.jsonl|1024" \
      --chat-kwargs '{"enable_thinking": false}' --max-model-len 8192 --batch 8 --seed 0 --logprobs 1 --shard $i/2; done
$VLLM src/05_infer/llm_infer.py --model <Qwen3-32B> --manifest $J --system $PR/system_enum_v1.txt \
      --task "$PR/prompt_direct_v1.txt|$R/q32.direct.jsonl|8" --task "$PR/prompt_enum_v1.txt|$R/q32.enum.jsonl|1024" \
      --chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"disable_custom_all_reduce": true}' --tp 1 --max-model-len 8192 \
      --max-num-seqs 64 --gpu-mem 0.85 --seed 0 --logprobs 1 --temperature 0 --top-p 1 --n 1
$VLLM src/05_infer/llm_infer.py --model <gpt-oss-120b> --manifest $J --system $PR/system_enum_v1.txt \
      --task "$PR/prompt_direct_v1.txt|$R/gptoss.direct.jsonl|4096" --task "$PR/prompt_enum_v1.txt|$R/gptoss.enum.jsonl|4096" \
      --chat-kwargs '{"reasoning_effort": "low"}' --engine-kwargs '{}' --tp 1 --max-model-len 8192 --max-num-seqs 64 --gpu-mem 0.85 \
      --seed 0 --logprobs 1 --temperature 0 --top-p 1 --n 1                          # the blind judge
$VLLM src/05_infer/tau_infer.py --model <Qwen3.5-4B> --manifest $P/mdev/judge_mdev_pairs.jsonl --system $PR/system_enum_v1.txt \
      --task "$PR/prompt_direct_v1.txt|$R/q4b.direct.jsonl|8" --task "$PR/prompt_enum_v1.txt|$R/q4b.enum.jsonl|1536" \
      --chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"language_model_only": true}' --tp 1 --max-model-len 6144 \
      --max-num-seqs 128 --gpu-mem 0.85 --seed 0 --logprobs 20 --temperature 0 --n 1 --chunk 256
bash scripts/mdev_teacher.sh                                                          # 27B atoms (y_oracle) and two ENUM runs (y_enum)
$CPU src/03_mdev/r_targets.py        # admission, targets -> private/JUN2/mdev/rmdev_items.jsonl, results/JUN2/R3b_targets.json
```
If `R3b_targets.json` says the variance extension is due: rerun the five judges on `judge_mdevx_pairs.jsonl` with `.x` before
the shard suffix in each output name (`g31.direct.x.s0.jsonl`, `q32.enum.x.jsonl`, ...), `bash scripts/mdev_teacher.sh x`, then
`$CPU src/03_mdev/r_targets.py --parts main,ext --agg $JUN_WORK/results/JUN2/R1x_targets.json`. Add `--absent goe,god` to
`r_targets.py` if the blind judge never ran (disclosed).

## S7. MDEV inference of the candidates, health gate, selection

```bash
# MDEV inference of every candidate (or train_adapter.sh ... --infer): outputs private/JUN2/raw/<tag>.rinf_{t0,t1,t2,enum}.n1.jsonl
bash scripts/infer_jun.sh trace $JUN_CKPT/rt2_s1702/merged $M/rinf_t2.jsonl $P/raw/rt2_s1702.rinf_t2.n1.jsonl
bash scripts/infer_jun.sh list  $JUN_CKPT/rl1_s1703/merged $M/rinf_enum.jsonl $P/raw/rl1_s1703.rinf_enum.n1.jsonl
# synthetic-validation readout per trace run (descriptive), then the health gate. --val: the file behind the rsynval manifest of S4
# (rt0: rv1n; rt1, rda: v1; rt2, rdb: v1a2x; the a8 build where one exists), with the same --limit
$CPU src/04_train/e_synval.py --tag rt2_s1702 --val $P/train/v1a2xa8_val.jsonl --limit 1000 --raw $P/raw/rt2_s1702.rinf_t2.n1.jsonl
$CPU src/03_mdev/r_health.py [--runs runs.json]                  # results/JUN2/R2b_health.json
$CPU src/03_mdev/r_select.py                                      # D1-D6, delta_NI, seed controls -> results/JUN2/R_SELECT_v1.json
$CPU src/03_mdev/k_mdev_card.py                                   # resemblance card -> results/JUN2/MDEV_RESEMBLANCE.json (informs no choice);
                                       # run it after the units Q27, G31 and Q32 of S9 on dev924, whose outputs it reads
```
`runs.json` (optional; only needed when the training logs are not under `private/logs/*/*<tag>*.log`) is a list of
`{tag, family, seed, data_tag[, logs]}`, one entry per run of S5, e.g. `{"tag": "rt2_s1702", "family": "rt2", "seed": 1702,
"data_tag": "rv1a2xg2a8"}`. `x_test.py --draft OUT --select results/JUN2/R_SELECT_v1.json --base BASE.json` writes the JUN rows of
a settings file from a selection.

## S8. Test inference of JUN and its candidates

Shared engine settings (`scripts/infer_jun.sh`): greedy, thinking off, language-model-only, max-model-len 6144, max-num-seqs
128, gpu-memory 0.85, chunked prefill 512, seed 0. Trace: JL2 prompt, 2048 tokens, `--logprobs -1 --token-logprobs 8`. List:
ENUM prompt, 1024 tokens, `--logprobs -1`.

```bash
bash scripts/infer_jun.sh trace $JUN_CKPT/rt2_s1702/merged $M/rtest924.jsonl     $P/raw/rt2_s1702.rtest924.n1.jsonl
bash scripts/infer_jun.sh list  $JUN_CKPT/rl1_s1703/merged $M/renum_test924.jsonl $P/raw/rl1_s1703.renum_test924.n1.jsonl
# the same for every candidate of S5 (trace families on rtest924, list and d1 adapters on renum_test924; d1 on both), and on
# rtest_<set> / renum_test_<set> of each secondary set
```

## S9. Comparators

Run every comparator on the label-free manifests: `dev924` for the three main benchmarks, `bench_<set>` for the secondary sets, or the
combined `cmp_all6` (`$CPU src/08_comparators/mk_cmp_all6.py`; batch composition changes some outputs, so use the file that the
settings file names for exact reproduction). Zero-shot LLM judges run through `llm_infer.py` / `llm_infer_hf.py`, the untuned backbone
through `tau_infer.py` on `rtest924` / `rtest_<set>`, the trained evaluators and text metrics through the runners of
`src/08_comparators/`. Commands and settings per comparator: [COMPARATORS.md](COMPARATORS.md), which also names the three parts of the
G31 run on `dev924`. Label-free coverage check of any output: `$CPU src/06_eval/e_eval.py --items official --check-only --tag PC_<name>
--views rexval200,radevalx100,expert624 --target y_total --sys NAME=KIND:$JUN_WORK/PATH`.

vLLM puts its sockets in `TMPDIR`, which `run_private.py` sets to a folder under `$JUN_WORK`. A socket path must be shorter than about 107
characters; if `$JUN_WORK` is long, set `VLLM_RPC_BASE_PATH` to an existing folder of your own with a short path.

**GREEN, RadMatch, GEMA-Score and CheXbert** use their authors' current code or settings. Outputs: `private/B_official/`; `mk_readout.py` writes one score per pair, which `configs/spec_w05.json`
and `configs/cc3_w05.json` read. Settings and environments: [COMPARATORS.md](COMPARATORS.md), section 3.1.

```bash
SETS="dev924 rateeval_t1 rateeval_t2 radpref radjudge refisco_v0"; K=src/08_comparators
CUDA_VISIBLE_DEVICES=0 <green-0.0.13 python> $K/run_green.py --model <GREEN-RadLlama2-7b> --sets $SETS      # one visible GPU
<radeval-d412dc2 python> $K/run_chexbert.py --sets $SETS
RAD="$CPU $K/run_radmatch.py --model <gemma-4-31B-it> --server-python <vllm-gemma4 python> --radmatch-python <radmatch-0.3.9 python>"
$RAD --crimson-root <CRIMSON checkout> dev924 rateeval_t1 rateeval_t2 radpref_context radjudge refisco_v0
$RAD --workers 192 cc3_c0 cc3_c1                      # the edited pairs, after S12's p_cc3_views.py
$CPU $K/seed_findings.py cc3_c2 cc3_c3; $RAD --workers 192 cc3_c2 cc3_c3
GEM="<vllm-gemma4 python> $K/run_gema_vllm.py --model <GEMA-Score-distilled-Xray-llama> --gema-root <GEMA_score checkout>"
$GEM "mfcard dev924 t0" "mfcard rateeval_t1 t0" "mfcard rateeval_t2 t0" "mfcard radpref t0" "mfcard radjudge t0" "mfcard refisco_v0 t0"
$CPU $K/gema_first.py                                                                  # the first score of every reply
$CPU $K/mk_readout.py green radmatch gema:mfcard:t0 chexbert crimson
$CPU $K/mk_readout.py radmatch --sets cc3_c0 cc3_c1 cc3_c2 cc3_c3
```
Online Appendix D.2 compares every documented way of calling GEMA-Score's model, after `m_official_items.py` of S10 (the comparison
reads the radiologists' counts):

```bash
for v in card script chat mfcard mfscript; do $GEM "$v radevalx100 0" "$v radevalx100 1" "$v radevalx100 2" "$v radevalx100 t0"; done
$GEM "readme radevalx100 0" "readme radevalx100 1" "readme radevalx100 2"
for v in card script chat mfcard mfscript; do $GEM "$v dev924 0"; done; $GEM "card dev924 1" "card dev924 2"    # all three benchmarks
for i in 0 1; do $HF $K/run_gema.py --model <GEMA-Score-distilled-Xray-llama> --gema-root <GEMA_score checkout> \
  --variant mfcard --set radevalx100 --seed t0 --part $i/2; done                       # the same call with Hugging Face, in two parts
$CPU $K/gema_first.py; $CPU $K/gema_calls.py                                          # [labels] results/JUN2/gema_calls.json
```
`gema_calls.py` reads the runs on `radevalx100` and `dev924` only. `$GEM --auto` repeats the choice of the call; it needs the five `t0`
runs above.

**Teacher reference rows** (not comparators, except `q27_enum`, the comparator of H2). The Qwen3.8-27B-FP8 teacher as a
zero-shot judge (unit Q27 of [COMPARATORS.md](COMPARATORS.md)) gives the rows `q27_direct` and `q27_enum` (the stored ENUM run);
`q27_enum_mean3` (readout kind `enummeanb3`) is the mean of that stored run and two reruns of the same ENUM task with the same
settings; `gold_pipeline` (kind `oracle`, policy P1, aligner v2) is the teacher's atomization of the test texts scored by the
aligner, and `teacher_ens` (kind `oracleenum`) the mean of that count and the stored ENUM count.

```bash
D=$JUN_WORK/private/manifests/dev924.jsonl; Q=$JUN_WORK/private/B/Q27
QSET=(--chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"language_model_only": true}' --tp 1 --max-model-len 8192
      --max-num-seqs 64 --gpu-mem 0.85 --seed 0 --logprobs 1 --temperature 0 --top-p 1 --n 1)
$VLLM src/05_infer/llm_infer.py --model <Qwen3.8-27B-FP8> --manifest $D --system prompts/system_enum_v1.txt \
      --task "prompts/prompt_direct_v1.txt|$Q/dev924.direct.raw.jsonl|8" --task "prompts/prompt_enum_v1.txt|$Q/dev924.enum.raw.jsonl|1024" "${QSET[@]}"
for r in 2 3; do                                   # the two reruns behind q27_enum_mean3 (ENUM task only, same settings)
  $VLLM src/05_infer/llm_infer.py --model <Qwen3.8-27B-FP8> --manifest $D --system prompts/system_enum_v1.txt \
      --task "prompts/prompt_enum_v1.txt|$JUN_WORK/private/TAU/raw/rerun$r.enum_greedy.raw.jsonl|1024" "${QSET[@]}"; done
# the gold pipeline and the teacher ensemble: atomize every distinct test text with the teacher
$CPU src/05_infer/m_oracle.py --manifest $M/rtest924.jsonl $M/rtest_<set>.jsonl ... --out $M/atomize_test.jsonl
bash scripts/teacher_atomize.sh $M/atomize_test.jsonl $P/atoms/oracle_test_v1.jsonl
```
The settings file names the files each row reads (`q27_enum_mean3`: three ENUM outputs joined by `+`; `gold_pipeline`: the
atomization files, comma-separated, as run three files; `teacher_ens`: those files `+` the stored ENUM output). Use the paths
it names, or edit it to point to your outputs. On a secondary set the Q27 command runs on `bench_<set>` with the same
settings.

## S10. Official targets and the test readout **[labels]**

```bash
$CPU src/06_eval/x_test.py --validate                 # label-free: settings, coverage and parse floors -> results/JUN2/X_VALIDATE_W05.json
$CPU src/06_eval/m_official_items.py                  # private/JUN2/official_items.jsonl, results/JUN2/R7_official_items.json
$CPU src/06_eval/x_test.py                            # results/JUN2/E_W05{,_secondary,_within,_sig,_bench2}.json; draws in private/JUN2/test/
$CPU src/06_eval/k_loo5.py                            # H5, leave-one-radiologist-out on ReXVal -> results/JUN2/LOO5_W05_loo5.json
$CPU src/06_eval/k_holm2.py                           # the family (graphical Holm, NI) -> results/JUN2/HOLM_W05.json
$CPU src/06_eval/k_weight_draws.py                    # five weights; the comparison with the teacher over further draws -> results/JUN2/w05_choice.json
# the family with w = 0.25 (tag W025)
for k in x_test k_loo5 k_holm2; do $CPU src/06_eval/$k.py --spec configs/spec_w025.json; done
```
`x_test.py` reads `configs/spec_w05.json` (tag `W05`) unless `--spec` or `JUN_SPEC` names another file. The secondary sets of its
`secondary_views` are read out in the same run (`E_W05_bench2.json`, estimates with 95% CIs outside the family). Each tag is read
out once.

## S11. Secondary benchmarks and ReEvalMed

The secondary sets were ingested at S1 and read out at S10. ReEvalMed (post hoc, descriptive):

```bash
$CPU src/09_benchmarks/p_reevalmed_prep.py --release $JUN_WORK/private/external/reevalmed/1.0.0 [--source-index <index>]
$CPU src/09_benchmarks/p_reevalmed_views.py           # bench_reevalmed, rtest_reevalmed, renum_test_reevalmed
$CPU src/09_benchmarks/p_reevalmed_declare.py         # results/JUN2/REEVALMED_declared.json (systems and their ReEvalMed paths; without
                                                      # GREEN, RadMatch, GEMA-Score, CheXbert and the two counts of
                                                      # CRIMSON: private/B_official has no file for this set)
bash scripts/infer_jun.sh trace $JUN_CKPT/rt2_s1702/merged $M/rtest_reevalmed.jsonl     $P/raw/rt2_s1702.rtest_reevalmed.n1.jsonl
bash scripts/infer_jun.sh list  $JUN_CKPT/rl1_s1703/merged $M/renum_test_reevalmed.jsonl $P/raw/rl1_s1703.renum_test_reevalmed.n1.jsonl
# the declared comparators on bench_reevalmed (COMPARATORS.md), then
$CPU src/09_benchmarks/p_reevalmed_score.py --coverage
$CPU src/09_benchmarks/p_reevalmed_score.py --readout  # [labels] results/JUN2/REEVALMED_results.json
```

## S12. Item-level checks (CC3)

```bash
X=$JUN_WORK/private/external/mimic-cxr/2.0.0
$CPU src/07_item_checks/b3_exclusions.py [--refisco-labels F ... (optional inputs, docs/DATA.md)]
$CPU src/07_item_checks/b3_build_mimic.py --mimic-cxr-dir $X      # private/manifests/battery_mimic.jsonl (another battery without the optional inputs)
$CPU src/07_item_checks/b3_build_iu.py                            # public/B3_iu/manifests/battery_iu.jsonl
$CPU src/07_item_checks/m_battery_iu_filter.py                    # battery_iuf.jsonl (RadEvalX reports removed)
$CPU src/07_item_checks/m_battery_device.py $JUN_WORK/private/manifests/battery_device.jsonl
$CPU src/07_item_checks/k_repair_build2.py                        # MDEV repair set from rt2_s1702's MDEV trace
$CPU src/07_item_checks/p_cc3_views.py                            # bench_cc3*, rtest_cc3, renum_test_cc3, atomize_cc3; results/JUN2/CC3_views.json
for T in rt2_s1702 rt2_s1701; do bash scripts/infer_jun.sh trace $JUN_CKPT/$T/merged $M/rtest_cc3.jsonl $P/raw/$T.rtest_cc3.n1.jsonl; done
for T in rl1_s1703 rl1_s1702; do bash scripts/infer_jun.sh list $JUN_CKPT/$T/merged $M/renum_test_cc3.jsonl $P/raw/$T.renum_test_cc3.n1.jsonl; done
bash scripts/teacher_atomize.sh $M/atomize_cc3.jsonl $P/atoms/oracle_cc3_v1.jsonl
# the comparators on bench_cc3.jsonl, bench_cc3_c<k>.jsonl or bench_cc3sub.jsonl, at the paths of configs/cc3_w05.json
$CPU src/07_item_checks/e_battery2.py --coverage;      $CPU src/07_item_checks/e_battery2.py --readout       # results/JUN2/CC3_battery.json
$CPU src/07_item_checks/k_repair_score2.py --coverage; $CPU src/07_item_checks/k_repair_score2.py --readout   # results/JUN2/CC3_repair.json
```
`b3_exclusions.py --protected-partitions deny` and `b3_build_mimic.py --protected-partitions deny` are the as-run settings.

## S13. Analyses

```bash
$CPU src/06_eval/k_profile2.py                                    # error profiles over ReXVal's candidate sources -> results/JUN2/PROFILE_R.json
$RP timing -- bash scripts/infer_jun.sh --timing > $P/timing_receipt.json     # one GPU, trace + list + teacher on the 924 pairs
$CPU src/06_eval/k_throughput.py --record $P/timing_receipt.json --gpu 'NVIDIA H100 NVL'   # results/JUN2/THROUGHPUT_frozen.json
```

## S14. Paper values, tables and figures

```bash
bash scripts/demo.sh gpu                                          # Figure 1, Tables 2 and 3: qual/JUN2_demo/frozen_demo.json
$CPU src/10_paper/k_qual6.py; $CPU src/10_paper/k_qual4.py; $CPU src/10_paper/k_qual3.py    # Figure 4: the counts and the example pair (post hoc);
                                       # keep RadMatch's work folder of dev924 (private/B_official/work/) until then: its errors are read from it
$CPU src/10_paper/mk_paper_values.py                              # results/JUN2/PAPER_VALUES_JUN2R.{json,md}: the values of the paper
$CPU src/10_paper/mk_short_tables.py                              # Tables D.3, E.2, E.4, E.5 -> results/paper/sections/
$CPU src/10_paper/mk_fig_size.py; $CPU src/10_paper/mk_fig_family.py    # Figures 2 and 3 -> results/paper/figures/
$CPU src/10_paper/mk_fig_qual.py                                  # Figure 4 (needs the spans sidecar)
                                       # -> qual/JUN2_qual/paper/fig_qual.tex: it holds report text, so it is not shared like results/
$CPU src/10_paper/check_paper.py <PAPER_DIR>                      # every \val{key}{value} of the manuscript sources against the values file
$CPU src/10_paper/export_values_csv.py <OUT_DIR> <PAPER_DIR>      # supplement S7 and S7b
```
`mk_paper_values.py` names every file that it does not find.

## Run tags at a glance

| Tag | Meaning |
|---|---|
| `rt2_s1702` | frozen trace adapter (build `rv1a2xg2`, A8-filtered; T2x gold) |
| `rl1_s1703` | frozen list adapter (build `v1e`, A8-filtered) |
| `rt2_s1701`, `rl1_s1702` | the two-trace and two-list controls (other seeds) |
| `rt0_*`, `rt1_*`, `rt2_*`, `rl1_*`, `rda_*`, `rdb_*` with `_s1701`..`_s1703` | the candidates selected on MDEV (D1-D6) |
| `q27fp8` | the Qwen3.8-27B-FP8 teacher in the timing run |
| `W05`, `W05_loo5`, `W05_bench2` | the readouts of the paper (`configs/spec_w05.json`) |
| `W025`, `W025_loo5` | the tested comparisons with w = 0.25 (`configs/spec_w025.json`) |
| `CC3` | the item-level readouts |
