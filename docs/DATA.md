# Data: sources, placement and access

The repository holds no data (the files of `supplement/` hold only aggregates, published values and a fictional pair). Every input
below is obtained by you from its source and placed under `$JUN_WORK` (default `<repo>/work`, gitignored). This page says where each
input comes from, which version the paper used, where the code expects it, and which inputs are not public. Terms of use:
[NOTICE.md](../NOTICE.md).

## 1. The work tree (`$JUN_WORK`)

The code writes and reads four zones. Paths in the code, the configs and the docs are relative to `$JUN_WORK`.

| Zone | Holds | Rules |
|---|---|---|
| `private/` | credentialed downloads (`private/external/`), every manifest with report text, every model output, per-item labels and scores, logs (`private/logs/`) | mode 600 files; never shared, never committed; in strict mode every script that reads it must run under `src/00_common/run_private.py` (two exceptions: section 4) |
| `public/` | the IU X-ray reports (openly available, CC BY-NC-ND 4.0) and outputs built only from them | not shared, not committed: the license forbids sharing changed versions, such as the edited reports in `public/B3_iu/` |
| `qual/` | inputs and outputs of the qualitative figures and the demo (the fictional demonstration pair; the RadEvalX example, CC BY-NC-SA 4.0) | text-bearing; not committed |
| `results/` | aggregate JSON only (counts, estimates, hashes); `safeio.write_agg` refuses long strings and identifiers | the only zone meant to be shared |

Checkpoints go to `$JUN_CKPT` (default `$JUN_WORK/checkpoints`): `<tag>/adapter` and `<tag>/merged`.

### Where each stage writes

| Folder (under `$JUN_WORK`) | Written by | Content |
|---|---|---|
| `private/external/<dataset>/<version>/` | you | credentialed downloads (section 2) |
| `private/benchmarks/` | `build_benchmark_manifests.py` | `private_{rexval,radevalx,radeval_expert}.jsonl`, `quarantine.json`, `provenance.json`; the RadEval Expert release under `source/` |
| `private/manifests/` | `b_manifests.py`, `b3_*`, `m_battery_device.py`, `make_pair_manifests.py` | `dev924.jsonl` (the 924 pairs of the three main benchmarks, label-free), batteries, your own pairs |
| `private/A8/raters.jsonl` | `build_rexval_raters.py` | ReXVal six-reader table (labels) |
| `private/JUN2/manifests/` | `m_official_membership.py`, `r_ingest_benchmark.py`, `m_test_manifests.py`, `r_mdev_*.py`, `e_synval.py`, `g5_enum.py`, `p_cc3_views.py`, `p_reevalmed_views.py`, `mk_cmp_all6.py` | membership, test manifests (`rtest924`, `renum_test924`, `rtest_<set>`, `renum_test_<set>`), MDEV manifests (`rmdev*`, `renum_mdev*`, `rinf_*`), synthetic-validation manifests (`rsynval_*`, `rlistval`), item-check and ReEvalMed manifests, `cmp_all6` |
| `private/JUN2/mdev/` | `m_official_membership.py`, `r_mdev_*.py`, `r_targets.py` | `bench_exclusion.jsonl`, the MDEV reserve, references, pairs, features (`feat/`), judge texts, `k_truth.jsonl`, `rmdev_items.jsonl`, judge outputs (`raw/`) |
| `private/JUN2/pool/`, `private/JUN2/atoms/`, `private/JUN2/train/` | `g1_pool.py`, `g1b_pool_full.py`, the teacher, `g3_augment.py`, `g5_enum.py`, `r_text_check.py` | the MIMIC-CXR pool, its atomizations, the training builds |
| `private/JUN2/downloads/<set>/` | `run_ingest.py` | the staged releases of the secondary sets (labels included) |
| `private/JUN2/raw/` | `scripts/infer_jun.sh`, `tau_infer.py` | adapter outputs `<tag>.<manifest>.n1.jsonl`; untuned 4B `q4b.{direct,enum}.<manifest>.jsonl` |
| `private/B/<NAME>/`, `private/B2b/CRIMSON/` | the comparator runners | comparator outputs (`<set>.<task>.raw.jsonl`, `<set>.raw.jsonl`, `<set>.v2.raw.jsonl`); the base sets use `dev924` as `<set>` |
| `private/B_official/` | `run_green.py`, `run_radmatch.py`, `run_gema*.py`, `run_chexbert.py`, `mk_readout.py` | the runs of GREEN, RadMatch, GEMA-Score and CheXbert (one folder each; `work/`: the stages of RadMatch) and one score per pair of every set (`readout/`) |
| `private/JUN2/official_items.jsonl` | `m_official_items.py` | the official targets (labels) of every set |
| `private/JUN2/test/` | `x_test.py` | bootstrap draws (`<tag>_draws.npz`) read by `k_holm2.py` |
| `private/B3/`, `public/B3_iu/` | `b3_*.py` | item-level batteries (MIMIC-CXR, IU X-ray) and the HMAC key `uid_key.bin` |
| `private/JUN2/reevalmed/` | `p_reevalmed_prep.py` | ReEvalMed manifest, labels, exposure flags |
| `qual/JUN2_demo/`, `qual/JUN2_qual/` | `scripts/demo.sh`, `k_qual*.py`, `mk_fig_qual.py` | demo inputs and outputs; qualitative examples, the `mk_fig_qual.py` spans sidecar and its output `paper/fig_qual.tex`, which holds report text and is not shared like `results/` |
| `results/JUN2/`, `results/B1/`, `results/B3/` | every step | aggregate JSON (file names in [PIPELINE.md](PIPELINE.md)) |
| `results/paper/` | `mk_short_tables.py`, `mk_fig_size.py`, `mk_fig_family.py` | generated tables and Figures 2 and 3 (values only, no report text) |

## 2. Datasets

### Credentialed (PhysioNet; obtain each under its data use agreement)

| Dataset, version | Files the code reads | Place them at (under `$JUN_WORK`) | Read by |
|---|---|---|---|
| MIMIC-CXR 2.0.0 | `mimic-cxr-reports.zip` | `private/external/mimic-cxr/2.0.0/` | `g1b_pool_full.py`, `r_mdev_*.py`, `b3_build_mimic.py` (`--mimic-cxr-dir`), `textindex.py` |
| MIMIC-CXR-JPG 2.0.0 | `mimic-cxr-2.0.0-split.csv` (no images) | next to the reports zip, `private/external/mimic-cxr/2.0.0/` | the same scripts (official split) |
| ReXVal 1.0.0 (`rexval-dataset`) | `50_samples_gt_and_candidates.csv`, `6_valid_raters_per_rater_error_categories.csv` | `private/external/rexval-dataset/1.0.0/` | `build_benchmark_manifests.py`, `build_rexval_raters.py`, `r_registry.py` (per-rater table) |
| ReFiSco 1.0 (v0 annotations; PhysioNet labelled the same release 0.0 until May 2026) | `refisco-v0.csv` (sha256 `45c331a43431cab221eb14d7f46ad3107432843153f608700eb3f65c95efce8c`, checked) | `private/external/refisco/0.0/` (the folder keeps the old label) or `$JUN_REFISCO_CSV` | `run_ingest.py --bench refisco` |
| ReEvalMed 1.0.0 | `reevalmed_dataset.json`, `SHA256SUMS.txt` (checked) | `private/external/reevalmed/1.0.0/` | `p_reevalmed_prep.py --release` |

### Openly available

| Dataset | Version | Place | Read by |
|---|---|---|---|
| IU X-ray reports (NLM Open-i, Indiana University collection) | the 3,955 report XML files (archive `https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz`; its files lie in a folder, so unpack them with `tar -xzf NLMCXR_reports.tgz -C $JUN_WORK/public/iu_src --strip-components=1`), checked against `configs/iu_xray_sha256.txt` (lines `<sha256>  <file name>`; else `public/iu_src.sha256`) | `public/iu_src/` | `b3_build_iu.py`, `m_battery_iu_filter.py` |
| RadEvalX | 1.0.0 (PhysioNet `rad-eval-x`, open access, 18 June 2024): the tables of clinically significant and insignificant errors | `private/external/radevalx/` | `build_benchmark_manifests.py --radevalx-significant --radevalx-insignificant` |
| RadEval Expert | Hugging Face `IAMJB/RadEvalExpertDataset`, revision `b4bd9d6ee75fcd155b6de466f1b7b7bd774408be`, `reader_study_final_with_annotationsv3.csv` | downloaded by `build_benchmark_manifests.py` into `private/benchmarks/source/` | the same |
| RaTE-Eval Tasks 1 and 2 | Hugging Face `Angelakeke/RaTE-Eval`, revision `939f1aa1257371372e68169d4d30ed99a60494b6` (files and git blob sha1 pinned in `ingest/rateeval.py`) | staged by `run_ingest.py --bench rateeval --net` into `private/JUN2/downloads/rateeval_t{1,2}/` | the ingest and the readouts |
| RadPref, RadJudge | GitHub `rajpurkarlab/CRIMSON`, commit `07e333152f2cb9c3429ec4d4eba12a1a7fce979e` (pinned in `ingest/radpref.py`, `ingest/radjudge.py`) | staged by `run_ingest.py --bench radpref\|radjudge --net` into `private/JUN2/downloads/<set>/` | the ingest and the readouts |

`run_ingest.py --from DIR` stages a release from a local copy instead of downloading it; every file is verified before use.
The RaTE-Eval files, RadEval Expert and RadEvalX hold report text: keep them under `private/` like the credentialed sets.

### Model inputs

The base model (Qwen3.5-4B), the teacher (Qwen3.8-27B-FP8) and the comparator models are downloaded from their publishers
(local folders or Hugging Face hub ids; `JUN_BASE_MODEL`, `JUN_TEACHER_MODEL`, `JUN_HF_MODELS`). The trained adapters of JUN will be
distributed through PhysioNet under credentialed access (see [NOTICE.md](../NOTICE.md)); place them as
`$JUN_CKPT/<tag>/adapter` and merge them with `src/04_train/m_merge.py`.

## 3. Inputs that are not public

Exact reproduction of the training pool, the MDEV reserve and some exclusions needs inputs that came
from the authors' earlier projects and are not part of this repository. They are described here by category and are
not public. Without them, the code runs with the options shown, and the outputs differ in the ways stated.

**The code that built these inputs is not included either.** The sectioned report table, the eligible-study source index,
the source metadata, the exclusion union and the lists of earlier evaluation populations were built by code of those earlier
projects, which is not part of this repository. The pipeline from these inputs onward (pool, atomization, training data,
MDEV, readouts) is here; to run it from MIMIC-CXR you write the upstream files yourself, in the formats given below and in
the docstrings of the scripts that read them.

| Input | Used by | What it is | Without it |
|---|---|---|---|
| Sectioned MIMIC-CXR report table | `build_benchmark_manifests.py --mimic-master` | a CSV with `study_id, subject_id, findings, impression` for MIMIC-CXR studies (used to map ReXVal studies to patients and report hashes) | write it yourself from `mimic-cxr-reports.zip` (FINDINGS / IMPRESSION sections; no script here builds it); ids are the same |
| Eligible-study source index | `g1_pool.py --source-index`, `r_mdev_reserve.py --source-index`, `p_reevalmed_prep.py --source-index` | a SQLite index of MIMIC-CXR studies with their sections, official split, eligibility and patient group (patients connected through identical reports): table `sources(source_group_id, payload_json, eligible, official_split)`, `payload_json` with `subject_id, study_id, findings, impression` (`g1_pool.py` docstring); `r_mdev_reserve.py` also reads its `study_id` column | `g1_pool.py` needs it, and no script here builds it; an index you build yourself gives a different pool. `p_reevalmed_prep.py` skips its section-match check |
| Source metadata and exclusion union | `r_mdev_reserve.py --source-metadata --exclusion-union`, `g1b_pool_full.py --exclusion-union` | study and subject ids excluded by earlier projects: patients connected to any benchmark, duplicate reports, an earlier benchmark quarantine, ReFiSco studies, and a case set of an earlier project (key `exposed_casebook`) | `r_mdev_reserve.py --allow-missing-exclusions` records the skipped rules; MDEV then differs. `g1b_pool_full.py`: pass a file with empty lists, `{"native924": {"subjects": [], "studies": []}, "old_quarantine": {"subjects": [], "studies": []}}` (the ids and texts of the benchmark manifests stay excluded), or skip this step: `r_text_check.py` then records the missing pool file and drops more rows |
| Earlier evaluation populations | `r_mdev_reserve.py --exclude-lists NAME=PATH ...` | MIMIC-CXR studies used by earlier evaluations (development and held-out sets, a 192-pair evaluation, protected subject lists, validation and test sets of earlier JUN versions, ReFiSco pairs) | as above |
| Earlier training and evaluation data | `b3_exclusions.py` (`--refisco-labels`, `--all924-membership`, `--protected-*`, `--train-*`, `--overlap-*`) | the studies the MIMIC-CXR battery must avoid or flag | missing inputs are skipped and listed in `results/B3/exclusions.json` (`missing_inputs`); `b3_build_mimic.py` then builds a battery that differs from the paper's and records `match: false` in `results/B3/mimic_filter.json` |
| `mk_fig_qual.py` spans sidecar | `qual/JUN2_qual/fig_qual_spans.json` | the report phrases highlighted in Figure 4 (format in the script's docstring) | write it from the example pair; it holds report text and is never committed |

## 4. Responsible use

- Never commit, attach or paste restricted text (report sentences, manifests, model outputs on credentialed pairs) in issues,
  pull requests, chats or logs. Share only `results/` files.
- Do not send credentialed text to online services. Run the models locally.
- When a console or log may be seen by a hosted AI tool or by people without credentialed access, use strict mode:
  build a keyed shingle index of your own credentialed copies and set `JUN_STRICT=1` and `JUN_TEXT_INDEX`:
  ```bash
  mkdir -p $JUN_WORK/private/index
  envsubst < configs/corpora.example.json > $JUN_WORK/private/index/corpora.json   # fills ${JUN_WORK}; edit the list as needed
  python -I src/00_common/textindex.py build $JUN_WORK/private/index/index_k8.npz --corpora $JUN_WORK/private/index/corpora.json
  export JUN_STRICT=1 JUN_TEXT_INDEX=$JUN_WORK/private/index/index_k8.npz
  ```
  Each entry must exist and be non-empty, or `textindex.py build` stops: the RadEval Expert file appears after
  `build_benchmark_manifests.py` (S1, step 1) and the RaTE-Eval files after `run_ingest.py --bench rateeval` (S1, step 4);
  remove the entries of corpora you do not hold.
  In strict mode the scripts that read restricted report text refuse to run outside `src/00_common/run_private.py`, which
  sends all output to a private log and echoes only `AGG` lines that pass the leak gate. The two steps that come before the
  index exists, `build_benchmark_manifests.py` and `textindex.py build`, are not refused; they print counts only. The index
  and its `.key` are restricted derived data: keep them under `$JUN_WORK/private`.
