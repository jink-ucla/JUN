# JUN: a small neuro-symbolic evaluator for chest X-ray reports with faithful explanations

JUN scores a candidate chest X-ray report against a reference report. It uses one **Qwen3.5-4B** backbone with two LoRA
adapters. The **TRACE** adapter lists every finding with a status (`MATCH`, `MISSING`, `ADDED`, `CONTRADICTED`, `LOCATION`,
`SEVERITY`, `CERTAINTY`, `TEMPORAL`), anchored to numbered sentences. The **LIST** adapter lists discrepancies in ReXVal's six
error categories. A fixed policy turns the trace into a weighted count T, the list gives a count L, and the score is
**S = 0.5 T + 0.5 L**. A reconciliation step pairs trace and list items so that their contributions sum exactly to S
(Proposition 3.1): the item list explains the score faithfully by construction.

This repository holds the code of the paper *JUN: A Small Neuro-Symbolic Evaluator for Chest X-Ray Reports with Faithful
Explanations* by Jin Kim, Matthew S. Brown and Dan Ruan (University of California, Los Angeles; manuscript for ACM Transactions on Intelligent
Systems and Technology), from data construction to evaluation.

## What is here, and what is not

**Here:** the code, from the training data to the test readout and the paper's tables and figures (without the code that built a
few inputs in the authors' earlier projects, see [docs/DATA.md](docs/DATA.md), section 3); every prompt the pipeline
sends (`prompts/`); the test-set registry (`configs/test_registry.json`); the settings of the evaluation (`configs/spec_w05.json`) and of
the item-level checks (`configs/cc3_w05.json`);
the data files S6-S8 of the paper and its values file, which hold aggregates, published values and a fictional demonstration pair
(`supplement/`); synthetic tests.

**Not here:** report text, benchmark labels, the internal development set (MDEV), model weights, model outputs (except the
frozen JUN's outputs on the fictional demonstration pair, `supplement/S8_demo_outputs.json`) and logs. The
trained adapters and the Qwen3.8-27B teacher labels derive from MIMIC-CXR text and will be distributed only through PhysioNet under
credentialed access. MDEV is not released, but the code that builds it is here. See [NOTICE.md](NOTICE.md) and
[docs/DATA.md](docs/DATA.md).

## Repository map

| Folder | Content |
|---|---|
| `configs/` | test-set registry; the settings of the evaluation (`spec_w05.json`) and of the item-level checks (`cc3_w05.json`); the tested comparisons with w = 0.25 (`spec_w025.json`); corpora template, IU X-ray checksum list (no data) |
| `prompts/` | the TRACE prompts (`jl2_*`), the ENUM prompts (LIST adapter, teacher lists, zero-shot judges), the DIRECT judge prompt, the atomizer prompts and schema |
| `src/00_common/` | leak-safe writers (`safeio`), output leak gate (`leakcheck`, `textindex`), private runner (`run_private`), output parsers (`gen_parse`), cluster bootstrap |
| `src/01_core/` | the method as pure functions: atomizer parser and aligner (`atoms`), segmenter, input format, trace parser, policies (`jun2lib`), fusion and reconciliation (`reconcile`) |
| `src/02_data/` | benchmark manifests, membership and exclusion, training pool, trace pairs, LIST data, the A8 benchmark-text filter |
| `src/03_mdev/` | the development set MDEV, judge targets, health gate, configuration selection |
| `src/04_train/` | LoRA training and adapter merging |
| `src/05_infer/` | vLLM / transformers runners for JUN, the teacher, the backbone and the LLM judges; test manifests |
| `src/06_eval/` | scoring, the test readout, the hypothesis family, leave-one-radiologist-out, the check of the weight, registry, analyses |
| `src/07_item_checks/` | item-level checks on synthetic edits (batteries, repair test) |
| `src/08_comparators/` | runners of the trained evaluators and text metrics (GEMA-Score, MedVAL, chest2err, RadMatch, GREEN, CREPE, CRIMSON, RadEval). GREEN, RadMatch, GEMA-Score and CheXbert: `run_green.py`, `run_radmatch.py`, `seed_findings.py`, `run_gema_vllm.py`, `run_gema.py`, `gema_prompts.py`, `gema_first.py`, `gema_calls.py`, `run_chexbert.py`, `pairs.py`, `mk_readout.py` |
| `src/09_benchmarks/` | secondary benchmarks (RaTE-Eval, RadPref, RadJudge, ReFiSco) and ReEvalMed |
| `src/10_paper/` | paper values, tables, figures, demo display |
| `scripts/` | launchers: training, adapter inference, teacher runs, demo, RadEval setup, an HTCondor example |
| `tests/` | tests on synthetic inputs |
| `examples/` | the fictional demonstration pair of Figure 1 (`examples/demo/make_demo.py` writes its two manifests) |
| `supplement/` | data files S6-S8 of the paper (published values, checked values, the frozen JUN's outputs on the demonstration pair), the key guide of S7 and the values file |
| `docs/` | [PAPER_MAP](docs/PAPER_MAP.md), [PIPELINE](docs/PIPELINE.md), [DATA](docs/DATA.md), [GLOSSARY](docs/GLOSSARY.md), [COMPARATORS](docs/COMPARATORS.md), [PROVENANCE](docs/PROVENANCE.md) |
| `requirements/` | pinned environments |

**How imports work.** The repository is not an installed package. Each script starts with a three-line header that imports
`src/_paths.py`, which puts every `src/NN_<stage>/` folder on `sys.path`; modules then import each other by
bare name (`import jun2lib`, `import e_eval as E`). Module names are unique across folders (checked by `tests/test_imports.py`).
Run each script with the Python of the environment it needs (next section), from any working directory.

## Installation

The pipeline uses several environments, because the inference engine, the training stack and the comparators pin different
versions. Each file in `requirements/` starts with its Python version, CUDA build and the scripts that use it.

| Environment | File | Python | Used for |
|---|---|---|---|
| core | `requirements/core.txt` | 3.11 / 3.12 | tests; scoring and statistics on existing outputs (CPU) |
| radeval | `requirements/radeval.txt` | 3.11 | every CPU evaluation step as run, RadEval metrics, CREPE, MDEV retrieval features |
| train | `requirements/train.txt` | 3.12 | LoRA training and merging |
| vllm | `requirements/vllm.txt` | 3.12 | JUN adapters, the teacher, the backbone, most LLM judges (vLLM 0.17.1; only vLLM is pinned) |
| hf | `requirements/hf.txt` | 3.12 | CRIMSON, transformers-backed judges (Gemma 4), chest2err; the check of GEMA-Score with Hugging Face (`run_gema.py`) |
| green-0.0.13 | `requirements/green-0.0.13.txt` | 3.12 | GREEN |
| radmatch-0.3.9, vllm-gemma4 | `requirements/radmatch-0.3.9.txt`, `requirements/vllm-gemma4.txt` | 3.12 | RadMatch and its Gemma 4 server; GEMA-Score (vllm-gemma4) |
| radeval-d412dc2 | `requirements/radeval-d412dc2.txt` | 3.12 | CheXbert |

```bash
uv venv --python 3.12 envs/train
uv pip install --python envs/train/bin/python -r requirements/train.txt --no-deps --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128
uv venv --python 3.11 envs/radeval && uv pip install --python envs/radeval/bin/python -r requirements/radeval.txt
bash scripts/setup_radeval.sh envs/radeval      # NLTK, stanza and RadEval resources (needs NLTK_DATA)
python -m venv envs/core && envs/core/bin/pip install -r requirements/core.txt
```

## Configuration

Copy `env.example` to a private file (for example `~/jun.env`), fill it in, and `source` it.

- `JUN_WORK`: data and outputs (default `<repo>/work`), with the zones `private/` (restricted per-item data and outputs),
  `public/`, `qual/` and `results/` (aggregate JSON only). Layout: [docs/DATA.md](docs/DATA.md).
- `JUN_CKPT`: adapter checkpoints (`<tag>/adapter`, `<tag>/merged`). `JUN_BASE_MODEL`: Qwen3.5-4B (folder or hub id).
- `JUN_SPEC`, `JUN_CC3_SPEC`: optional overrides of `configs/spec_w05.json` and `configs/cc3_w05.json`.
- `JUN_PY_TRAIN`, `JUN_PY_VLLM`, `JUN_PY_RADEVAL`, `JUN_PY_HF`: the interpreters of the environments. The launchers in `scripts/` use
  the first three; the commands in [docs/PIPELINE.md](docs/PIPELINE.md) use all four.

**Open and strict mode.** By default (open mode) scripts run directly; they still print only counts (`AGG` lines) and write
per-item files with mode 600 under `$JUN_WORK/private`. With `JUN_STRICT=1`, the scripts that read restricted report text
refuse to run unless started by `src/00_common/run_private.py` (which sends all output to a private log and echoes only `AGG`
lines that pass the leak gate; two exceptions: [docs/DATA.md](docs/DATA.md), section 4), inputs and outputs must stay in their
zones, and `JUN_TEXT_INDEX` must point to a keyed shingle index of your credentialed corpora (`src/00_common/textindex.py`).
Use strict mode whenever a console or log may be seen by a hosted AI tool or by people without credentialed access.

```bash
python src/00_common/run_private.py --wp JUN2 --step mystep -- python src/06_eval/r_registry.py check
```

## Quick start

**(a) CPU only, no model.** See how T, L, S and the reconciled list are computed, on a made-up pair with hand-written outputs in
the two adapters' formats:

```bash
bash scripts/demo.sh cpu
```

**(b) Score your own pairs with the frozen JUN (one GPU).**

```bash
source ~/jun.env     # JUN_WORK, JUN_CKPT and JUN_PY_TRAIN must be set: the commands below use them
# 1. obtain the adapters rt2_s1702 (TRACE) and rl1_s1703 (LIST) from PhysioNet (once the deposit is published, see
#    NOTICE.md), then merge each into a checkpoint (train environment: m_merge.py needs torch, transformers and peft)
$JUN_PY_TRAIN src/04_train/m_merge.py $JUN_CKPT/rt2_s1702/adapter $JUN_CKPT/rt2_s1702/merged
$JUN_PY_TRAIN src/04_train/m_merge.py $JUN_CKPT/rl1_s1703/adapter $JUN_CKPT/rl1_s1703/merged
# 2. manifests for your pairs (JSONL or CSV rows: pair_uid, reference, candidate)
python src/05_infer/make_pair_manifests.py my_pairs.jsonl --name mine
# 3. the two adapters
bash scripts/infer_jun.sh trace $JUN_CKPT/rt2_s1702/merged $JUN_WORK/private/manifests/mine_jl2.jsonl  $JUN_WORK/private/raw/mine.trace.jsonl
bash scripts/infer_jun.sh list  $JUN_CKPT/rl1_s1703/merged $JUN_WORK/private/manifests/mine_enum.jsonl $JUN_WORK/private/raw/mine.list.jsonl
# 4. T, L, S and the reconciled items (prints report text: only for text you may display)
python src/10_paper/show_frozen_demo.py --jl2-manifest $JUN_WORK/private/manifests/mine_jl2.jsonl \
  --enum-manifest $JUN_WORK/private/manifests/mine_enum.jsonl --trace-raw $JUN_WORK/private/raw/mine.trace.jsonl \
  --list-raw $JUN_WORK/private/raw/mine.list.jsonl --policy P1 --w 0.5 --json $JUN_WORK/private/raw/mine.scores.json
```
Step 4 runs in open mode only: with `JUN_STRICT=1`, `show_frozen_demo.py` refuses any input outside `$JUN_WORK/qual/JUN2_demo`,
so in strict mode it runs only on the fictional demonstration pair. Its `--json` file is written with mode 600.
`scripts/demo.sh gpu` runs the same steps on the fictional demonstration pair of the paper (Figure 1); the stored outputs of the
frozen JUN on it are in `supplement/S8_demo_outputs.json`.

## Reproducing the paper

| Stage | Purpose | Entry points |
|---|---|---|
| S0 | environments and data placement | `requirements/`, `scripts/setup_radeval.sh`, [docs/DATA.md](docs/DATA.md) |
| S1 | benchmark manifests, membership, exclusion, secondary-set ingest, test manifests | `build_benchmark_manifests.py`, `b_manifests.py`, `m_official_membership.py`, `run_ingest.py`, `m_test_manifests.py` |
| S2 | MIMIC-CXR training pool and its 27B atomization | `g1_pool.py`, `g1b_pool_full.py`, `scripts/teacher_atomize.sh` |
| S3 | trace training pairs with error operators and aligner gold | `g3_augment.py` |
| S4 | teacher lists, LIST and d1 builds, the A8 benchmark-text filter | `scripts/teacher_enum_labels.sh`, `g5_enum.py`, `r_text_check.py` |
| S5 | training of every candidate (6 families x 3 seeds) | `scripts/train_adapter.sh` |
| S6 | MDEV: reserve, build, known-error stratum, judges, targets | `r_mdev_*.py`, `scripts/mdev_teacher.sh`, `r_targets.py` |
| S7 | health gate, selection of D1-D6 and delta_NI | `r_health.py`, `r_select.py` |
| S8 | test inference of JUN and its candidates | `scripts/infer_jun.sh` |
| S9 | comparators | `llm_infer*.py`, `tau_infer.py`, `src/08_comparators/*` (one score per pair: `mk_readout.py`), [docs/COMPARATORS.md](docs/COMPARATORS.md) |
| S10 | official targets, the test readout, the hypothesis family, leave-one-radiologist-out, the check of the weight | `m_official_items.py`, `x_test.py`, `k_holm2.py`, `k_loo5.py`, `k_weight_draws.py` |
| S11 | secondary benchmarks and ReEvalMed | `x_test.py` (secondary sets), `p_reevalmed_*.py` |
| S12 | item-level checks on synthetic edits | `b3_*.py`, `p_cc3_views.py`, `e_battery2.py`, `k_repair_*2.py` |
| S13 | error profiles, throughput | `k_profile2.py`, `k_throughput.py` |
| S14 | paper values, tables, figures, the check of every printed value | `mk_paper_values.py`, `mk_short_tables.py`, `mk_fig_*.py`, `check_paper.py`, `export_values_csv.py` |

Commands, inputs, outputs and run tags of every stage: [docs/PIPELINE.md](docs/PIPELINE.md). Which script made each table and
figure: [docs/PAPER_MAP.md](docs/PAPER_MAP.md). JUN is the trace adapter `rt2_s1702` with the list adapter `rl1_s1703`, policy P1
and w = 0.5. The adapters and the policy were selected on MDEV, with w = 0.25; w = 0.5 was chosen among five weights on the three
benchmarks (Section 5.2 of the paper).

Some inputs are credentialed (MIMIC-CXR, ReXVal, ReFiSco, ReEvalMed) and must be obtained from PhysioNet. A few inputs from the
authors' earlier projects are not public (the eligible-study index of the training pool, a sectioned MIMIC-CXR report table, the
exclusion lists of MDEV and of the MIMIC-CXR battery), and neither is the
code of those projects that built them: the pipeline here starts from these files. Without them the training pool, MDEV and the
battery differ from the paper's (you write the upstream files yourself, in the documented formats). Details and workarounds:
[docs/DATA.md](docs/DATA.md), section 3, and [docs/PROVENANCE.md](docs/PROVENANCE.md).

## Data access and responsible use

Obtain every dataset yourself under its terms ([NOTICE.md](NOTICE.md)). Never commit or paste restricted text (report sentences,
manifests, model outputs on credentialed pairs) in issues, pull requests, chats or logs, and do not send credentialed text to
online services: run the models locally. Only files under `$JUN_WORK/results` are meant to be shared.

## Tests

The tests use synthetic inputs only and run with a plain interpreter of the core (or radeval) environment:

```bash
for t in tests/test_*.py; do python "$t" || echo "FAILED: $t"; done
```
`tests/test_radeval_compat.py` runs only in the radeval environment and skips elsewhere.

## Citation

```bibtex
@unpublished{jun2026,
  author  = {Kim, Jin and Brown, Matthew S. and Ruan, Dan},
  title   = {{JUN}: A Small Neuro-Symbolic Evaluator for Chest X-Ray Reports with Faithful Explanations},
  year    = {2026},
  note    = {Manuscript for ACM Transactions on Intelligent Systems and Technology}
}
```

## License

The code, documentation and data files of this repository are released under the [MIT License](LICENSE). Third-party datasets,
models, prompts and packages keep their own terms; this includes the request texts that two comparator runners quote from their
authors ([NOTICE.md](NOTICE.md), sections 5 and 7).

## Questions

Please open a GitHub issue. Do not include report text or other restricted data in issues.
