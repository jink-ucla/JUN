# Provenance: how the public code relates to the code as run

The experiments of the paper ran on one server from a working tree with absolute paths, cluster job files and a private record
of the analysis plan. This repository is a cleaned copy of the code those runs used. This page lists what changed, maps the old
names to the new ones, and states what is not released.

## 1. What changed

**Unchanged.** Numeric constants, seeds (bootstrap B = 10,000; seeds such as 20261003, 20261029, 20261102, 20261105,
20261129), scoring policies, the selection rule, the statistics, output file names and JSON keys, the write-once behaviour of
the outputs, and mode-600 writes of private files. Prompts are byte-identical to the files that were sent.

**Edits applied to every file.**

- Paths. Every script finds its sibling modules through one bootstrap, `src/_paths.py` (the standard header at the top of each
  script); the old `sys.path` insertions of tool and code folders are gone. Code assets are found from the repository
  (`prompts/`, `configs/`); data and outputs from `$JUN_WORK` with the as-run relative layout (`private/JUN2/...`,
  `results/JUN2/...`), so paths cited in the supplement still match; checkpoints from `$JUN_CKPT`. No absolute machine path
  remains: each became a command-line argument or an environment variable of `env.example`.
- Renames (section 2): module, environment-variable and helper names that referred to the original working tree; the log prefix
  `AGG ` of aggregate lines.
- Runner wording. Scripts say "Recommended: run through `src/00_common/run_private.py` (enforced when `JUN_STRICT=1`)".
- The checks that tied each readout to the private record of the analysis plan are removed (section 3). Their calls are gone;
  result JSONs keep the input hashes they recorded.
- Comments, docstrings, help and error texts were rewritten without internal process references, people's names, host names or
  dates; the technical content is the same.
- Cluster scaffolding removed: job ids, host maps, GPU-assignment checks and job-list reads. A value that came from them is now
  an argument, or `null` in the output (for example the GPU class and minutes of a training run in `R2b_health.json`, the job
  placement fields of the item-level readouts).

**Changes of behaviour** (each keeps the as-run result when the as-run inputs are given):

| File | Change |
|---|---|
| `src/01_core/jun2lib.py` | imports `atoms` directly (raises if it is missing) |
| `src/00_common/safeio.py`, `leakcheck.py`, `run_private.py` | two modes: open (default; the runner and zone checks are no-ops, the structural checks of `agg` stay) and strict (`JUN_STRICT=1`: as run, and the shingle index `JUN_TEXT_INDEX` is required); the network block of `run_private.py` is opt-in (`--no-network`; always on as run) |
| `src/00_common/r_guard.py` | an inert compatibility shim (section 3) |
| `src/06_eval/k_loo5.py` | joins the per-reader table on the official items (`m_official_items.py`); `--retry` removed |
| `src/05_infer/m_oracle.py` | builds the atomizer manifest from given JL2 manifests (`--manifest ... --out`); the retired view modes are removed |
| data builders (`g1_pool.py`, `g1b_pool_full.py`, `r_mdev_reserve.py`, `b3_exclusions.py`, `b3_build_mimic.py`, `p_reevalmed_prep.py`, `build_benchmark_manifests.py`) | inputs that were fixed files of earlier projects are arguments; `r_mdev_reserve.py` refuses a missing exclusion list unless `--allow-missing-exclusions` (recorded as `skipped_rules`); `b3_exclusions.py` and `p_reevalmed_prep.py` skip a missing optional input and list it (`missing_inputs`); `--protected-partitions deny` is the as-run default; `build_benchmark_manifests.py` no longer writes a flag that no script reads |
| `src/07_item_checks/cc3lib.py` | `placements()` returns `{}` (job placements of the original runs are not available), so `mixed_hardware` is `null` |
| `src/03_mdev/r_targets.py`, `r_health.py`, `r_select.py` | the extension rerun is chosen by `--parts main,ext` and detected from `results/JUN2/R1x_targets.json` (as run, from the private record); `r_health.py` reads training logs through `--runs` / `--logs`; `r_select.py` no longer writes the record entry file or the code-declaration fields (`code_declared_files` is `null`) |
| readouts (`x_test.py`, `k_holm2.py`, `k_loo5.py`, `k_profile2.py`, `m_official_items.py`, `k_qual*.py`, `r_ingest_benchmark.py items`) | `--declared N` (the line number of the declaration in the private record; [GLOSSARY.md](GLOSSARY.md)) is optional and only recorded (`declared_line`); `e_eval.py` accepts and ignores it; `x_test.py --validate` no longer withholds candidate outputs |
| `src/02_data/m_official_membership.py`, `src/09_benchmarks/r_ingest_benchmark.py` | file locks removed; `m_official_membership.py --force` overwrites outputs that write-once would refuse; the ingest leaves a release in its staged folder (as run it was moved into a sealed archive; the seal fields of the result are `null`) |
| `src/06_eval/m_official_items.py`, `tau_common.py`, `e_eval.py`, `x_test.py`, `k_profile2.py`, `src/07_item_checks/cc3lib.py` | a second check of the cluster ids and three score kinds that no settings file uses are removed |
| `src/04_train/t_train.py`, `m_merge.py` | `--base` (default `$JUN_BASE_MODEL`, else the hub id `Qwen/Qwen3.5-4B`, resolved to its local cache) |
| `src/03_mdev/k_mdev_card.py` | default judge globs are relative to `$JUN_WORK` |
| `src/10_paper/show_frozen_demo.py` | the restriction to the demo folder applies in strict mode only (the script prints report text: use it on fictional pairs); the `--json` file is written with mode 600 |
| `src/10_paper/mk_fig_qual.py` | the highlighted report phrases are read from a sidecar file outside the repository (`--spans`) instead of a literal in the script; the output, which holds report text, goes to `qual/JUN2_qual/paper/` by default, and an output folder under `results/` is refused |
| `src/10_paper/mk_short_tables.py`, `mk_fig_size.py`, `mk_fig_family.py` | the values file and the output are options with defaults under `$JUN_WORK/results` |
| `src/10_paper/export_values_csv.py`, `check_paper.py` | the paper folder and the values file are arguments; `check_paper.py` keeps the value check of the as-run manuscript check, without its checks of manuscript wording |
| `src/10_paper/mk_paper_values.py` | keys that came from the private record of the run are not produced |
| `configs/test_registry.json` | free-text fields rewritten and label paths made relative to `$JUN_WORK` (credentialed downloads under `private/external/`); every set definition, target, statistic, design count and seed is unchanged; its sha256 therefore differs from the `registry_sha256` recorded in the as-run results |
| `src/09_benchmarks/ingest/refisco.py` | the local copy is `$JUN_REFISCO_CSV` (default `private/external/refisco/0.0/refisco-v0.csv`); the release sha256 pin is unchanged |
| `src/08_comparators/{pairs,run_*,seed_findings,gema_*,mk_readout}.py` (GREEN, RadMatch, GEMA-Score, CheXbert) | model folders, the authors' repositories and the interpreters of the servers are arguments; outputs go to `private/B_official/` |
| `src/06_eval/k_weight_draws.py` | reads its systems from the settings file |
| `src/10_paper/k_qual6.py`, `k_qual3.py`, `k_qual4.py` | `k_qual6.py` writes counts only (as run it also copied an example pair); RadMatch's errors of the example pair are read from its work folder (`run_radmatch.errors`) |
| several scripts | a few descriptive strings written into result JSONs were reworded (for example the `what`, `analysis` or `generator` fields, the `protocol` field of `k_loo5.py` and the reason recorded when `r_select.py` skips decision D4); no number or key changed |
| `src/06_eval/build_rexval_raters.py`, `src/05_infer/make_pair_manifests.py` | new: the step that builds ReXVal's six-reader table, and a helper for users' own pairs |
| `examples/demo/make_demo.py` | new: writes the JL2 and ENUM manifests of the fictional demonstration pair of Figure 1 (texts of `supplement/S8_demo_outputs.json`) with `m_test_manifests.jl2_rows` / `enum_rows`, the forms of the test manifests |

## 2. Rename map

Modules and folders (original location -> public location):

| As run | Public |
|---|---|
| `code/jun2/<name>.py` (method, data, MDEV, training, inference, evaluation, item checks, ReEvalMed, qualitative scripts) | `src/01_core/` ... `src/10_paper/` by stage (same file name) |
| `code/jun2/comp/<runner>.py`, `code/jun2/run_crepe.py`, `mk_cmp_all6.py` (a helper of `code/jun2`) | `src/08_comparators/` |
| `code/jun2/ingest/*.py` (`run_ingest.py`: `src/09_benchmarks/run_ingest.py`) | `src/09_benchmarks/ingest/` |
| `code/jun2/paper/{mk_paper_values,mk_short_tables,export_values_csv,check_paper,mk_fig_size,mk_fig_family}.py` | `src/10_paper/` |
| `code/jun2/prompts/*`, the frozen ENUM and DIRECT prompt files | `prompts/` |
| `code/jun2/test_registry.json` | `configs/test_registry.json` |
| `code/tau/tau_common.py`, `code/tau/tau_infer.py` | `src/06_eval/tau_common.py`, `src/05_infer/tau_infer.py` |
| `code/b_manifests.py`, `code/b2_radeval.py`, `code/b2b_crimson_v2.py` | `src/02_data/`, `src/08_comparators/` |
| `code/b3_{common,exclusions,build_mimic,build_iu}.py` | `src/07_item_checks/` |
| the guarded writer module of `tools/` | `src/00_common/safeio.py` |
| `tools/{leakcheck,textindex,run_private}.py` | `src/00_common/` |
| the generation parser and the vLLM / transformers runners of `tools/infer/` | `src/00_common/gen_parse.py`, `src/05_infer/llm_infer.py`, `llm_infer_hf.py` |
| `tools/battery/{battery_ops,battery_sections}.py` | `src/07_item_checks/` |
| `tools/battery/{synthetic_reports,test_battery_ops,test_battery_sections}.py`, the parser and runner tests of `tools/infer/` | `tests/` (`test_gen_parse.py`, `test_llm_infer_fake.py`) |
| `tools/radeval_compat.py` | `src/08_comparators/radeval_compat.py` |
| the earlier benchmark project's `reanalyze_secondary.py` (bootstrap helpers only), report normalization, `build_benchmark_manifests.py` | `src/00_common/cluster_bootstrap.py`, `src/02_data/report_norm.py`, `src/02_data/build_benchmark_manifests.py` |
| the job scripts of training, adapter inference and the teacher | `scripts/train_adapter.sh`, `scripts/infer_jun.sh`, `scripts/teacher_atomize.sh`, `scripts/teacher_enum_labels.sh`, `scripts/mdev_teacher.sh`, `scripts/demo.sh` |

Names inside the code:

| As run | Public |
|---|---|
| the writer, parser and runner modules named after the original working tree; the earlier bootstrap module `reanalyze_secondary` | `safeio`, `gen_parse`, `llm_infer`, `llm_infer_hf`; `cluster_bootstrap` (import aliases such as `as SP` kept) |
| the root variables of the original tree | `JUN_WORK` (`_paths.WORK`), with `_paths.PROMPTS`, `CONFIGS`, `SPEC`, `CKPT` |
| the index and private-runner variables | `JUN_TEXT_INDEX`, `JUN_RUN_PRIVATE` |
| the prefix of aggregate log lines | `AGG ` |
| the work-root helpers of `r_registry`, `x_test` and `cc3lib` | `r_registry.wpath()`, `x_test.work_path`, `cc3lib.work_root()` |
| the work-root constant of the scripts | `WORK` |

## 3. Analysis plan

The comparisons, their tests, the margin and the bootstrap of the test readout were fixed before the final evaluation, with knowledge of
how earlier versions of JUN had scored on the same benchmarks (Sections 4 and 7 of the paper). The item-level checks were specified later
(*post hoc*). On the original server the order of declaration and readout was enforced by a private, append-only record of declarations,
by sealed archives of the label files, and by checks that the reading scripts matched the sha256 recorded at declaration. That record is
internal and pins the hashes of the as-run files, so it is not released, and the checks were removed from the public code. What remains
auditable: the test readout, the held-out radiologist and the error profiles record the sha256 of the settings file that they read
(`spec_sha256`), and the item-level checks that of theirs (`declared_sha256`). `X_VALIDATE_<tag>.json` records the scoring helpers and the
registry, and `R7_official_items.json` the label files. The tests (`HOLM_*.json`) and the ReEvalMed results record no hash.

**Set after the final evaluation** (also in the field `about` of `configs/spec_w05.json`):

- **JUN's weight**, w = 0.5, chosen among five weights on the three benchmarks. The p-values do not account for this choice. The tests with
  w = 0.25, the weight selected on the development set: `configs/spec_w025.json` (online Appendix E.1).
- **The runs of GREEN, RadMatch, GEMA-Score and CheXbert** with their authors' current code or settings ([COMPARATORS.md](COMPARATORS.md),
  section 3.1). RadMatch is in no tested comparison.
- **The outputs of two evaluators in H7**: GREEN's count of all errors and GEMA-Score's score, which their authors report.
- **Further readings**, scored but not tested: the significant errors of RadMatch and GREEN and the severity-weighted count of CRIMSON.

Analyses that were added later are marked *post hoc* in the paper.

`src/00_common/r_guard.py` keeps harmless calls working (`install`, `exempt`, `require`, `gopen`, `checked`, `denied`,
`sha256_file`); any other function of the removed record raises `AttributeError`.

## 4. Environments as run

The jobs ran in the uv environments frozen in `requirements/` (train, radeval, hf, vllm-gemma4, green-0.0.13, radmatch-0.3.9,
radeval-d412dc2) and in a separate environment for vLLM 0.17.1 inference. A full freeze of this one is not available:
`requirements/vllm.txt` pins only vLLM 0.17.1. On the cluster,
each inference job also checked its GPU assignment and the sha256 of one vLLM platform file; neither check changes an output,
and the public scripts omit both.

## 5. Inputs that are not public

Some inputs came from the authors' earlier projects: the eligible-study source index of the training pool, the exclusion lists of MDEV
and of the MIMIC-CXR battery, and a sectioned MIMIC-CXR report table. [DATA.md](DATA.md), section 3, lists each one,
what it does, and how the code behaves without it. The trained adapters and the teacher labels will be distributed through PhysioNet
([NOTICE.md](../NOTICE.md)).
