# Notice: data, models and third-party material

## 1. What this repository contains

This repository holds **code and documentation**, plus the aggregate data files of the paper in `supplement/` (published values
of other papers, the paper's checked values, and the frozen JUN's outputs on a fictional demonstration pair). It contains no
radiology report text from any dataset, no benchmark labels, no model weights, no model outputs on dataset pairs and no logs.
Every dataset below must be obtained by you, from its original source, under its own
terms. The pipeline reads your copies from `$JUN_WORK` (see [docs/DATA.md](docs/DATA.md)) and writes every per-item output
under `$JUN_WORK/private` (mode 600). The `.gitignore` keeps data, weights and outputs out of the repository.

The synthetic sentences in `tests/`, the worked example of `scripts/demo.sh cpu` and the demonstration pair of Figure 1
(`examples/demo/make_demo.py`, `supplement/S8_demo_outputs.json`) were written for illustration and are not taken from any
dataset.

## 2. Credentialed datasets (PhysioNet)

These datasets require a PhysioNet credentialed account, the required training, and a signed data use agreement (DUA) for each
project. For each of them: **obtain it yourself under its DUA; do not redistribute it or anything derived from its text; do not
send its text to online services** (hosted chat assistants, translation or API services), and do not paste it into issues,
pull requests or logs. PhysioNet's responsible-use guidance for credentialed data applies to every console where the
pipeline runs; strict mode (`JUN_STRICT=1`, see the README) helps keep text out of shared consoles and logs.

| Dataset | PhysioNet project, version | Used for |
|---|---|---|
| MIMIC-CXR | `mimic-cxr` 2.0.0 (`mimic-cxr-reports.zip`) | training pool, MDEV, item-level batteries, exclusions |
| MIMIC-CXR-JPG | `mimic-cxr-jpg` 2.0.0 (`mimic-cxr-2.0.0-split.csv` only; no images are used) | official train / validate / test split |
| ReXVal | `rexval-dataset` 1.0.0 | one of the three main benchmarks (200 pairs, six radiologists) |
| ReFiSco | `refisco` 1.0 (`refisco-v0.csv`; the same release was labelled 0.0 until May 2026) | secondary test set |
| ReEvalMed | `reevalmed` 1.0.0 | post hoc analysis |

RadEval Expert and RaTE-Eval (section 3) also contain report text under data use agreements (RadEval Expert: MIMIC-CXR and other
sources; RaTE-Eval: MIMIC-IV); treat their text as restricted in the same way.

## 3. Openly available datasets

| Dataset | Source and pinned version | Terms |
|---|---|---|
| IU X-ray (Indiana University chest X-ray collection) | NLM Open-i report XML files; checksum list `configs/iu_xray_sha256.txt` | CC BY-NC-ND 4.0 (named in every report file) and the Open-i terms of the collection: non-commercial use only; changed versions, such as the edited reports that `b3_build_iu.py` writes, may not be shared |
| RadEvalX | PhysioNet `rad-eval-x` 1.0.0, open access | CC BY-NC-SA 4.0 |
| RadEval Expert | Hugging Face dataset `IAMJB/RadEvalExpertDataset`, revision `b4bd9d6ee75fcd155b6de466f1b7b7bd774408be` | MIT (its dataset card); text treated as restricted (section 2) |
| RaTE-Eval (Tasks 1 and 2) | Hugging Face dataset `Angelakeke/RaTE-Eval`, revision `939f1aa1257371372e68169d4d30ed99a60494b6` | CC BY 4.0 (its dataset card); text from MIMIC-IV, treated as restricted (section 2) |
| RadPref, RadJudge | GitHub `rajpurkarlab/CRIMSON`, commit `07e333152f2cb9c3429ec4d4eba12a1a7fce979e` (`RadPref/`, `RadJudge/`) | MIT (the repository); RadPref's reference reports come from ReXGradient-160K, whose non-commercial terms apply to them |

The ingest adapters in `src/09_benchmarks/ingest/` verify every pinned file (size and git blob sha1, or sha256) before use.

## 4. Model artifacts and labels

- The trained TRACE and LIST adapters of JUN, and the Qwen3.8-27B teacher labels (atomizations and discrepancy lists) used to
  train them, are derived from MIMIC-CXR text. They will be released **only through PhysioNet under credentialed access**
  (link: to be added when the deposit is published). They are not in this repository.
- The internal development set MDEV is built from MIMIC-CXR and is **not released**; the code that builds it is in
  `src/03_mdev/` (see [docs/PIPELINE.md](docs/PIPELINE.md)). Exact reproduction of MDEV and of the training pool also needs
  non-public inputs of the authors' earlier projects (an eligible-study index and exclusion lists), whose builder code is not
  included; they are described in [docs/DATA.md](docs/DATA.md), section 3.
- Base and teacher models are downloaded by the user from their publishers under their own licenses: Qwen3.5-4B (base of both
  adapters) and Qwen3.8-27B-FP8 (teacher). The comparator models listed in [docs/COMPARATORS.md](docs/COMPARATORS.md) are
  likewise used under their own licenses.

## 5. Third-party code, prompts and models used by the comparator runners

| Component | Where it is used | Terms |
|---|---|---|
| GEMA-Score: the requests of the repository `Zhenxuan-Zhang/GEMA_score` (commit `be3f9f2`; read from your checkout) and of the model card of `Gemascore/GEMA-Score-distilled` | `src/08_comparators/gema_prompts.py`, `run_gema_vllm.py`, `run_gema.py` | MIT (the repository); the model card names no license, but its request has the wording and the JSON format of the repository's `Distilled_Model.py` |
| MedVAL-4B quickstart prompt (model card of `stanfordmimi/MedVAL-4B`) | `src/08_comparators/medval_run.py` | MIT (the model card, and the repository `StanfordMIMI/MedVAL`: Copyright (c) 2025 Stanford MIMI Lab); the file quotes their template text |
| CREPE (`gihuncho/crepe-biomedbert`) | `src/08_comparators/run_crepe.py`, `crepe_run.py` | the authors name no license in the repository or on the model card |
| GREEN (`StanfordAIMI/GREEN-RadLlama2-7b`; `green_score` 0.0.13, repository `Stanford-AIMI/GREEN`, commit `2956704`) | `src/08_comparators/run_green.py` | MIT (`setup.py` of the repository); the model: Llama 2 license |
| CRIMSON (`crimson-score` 0.2.2, repository `rajpurkarlab/CRIMSON`) | `src/08_comparators/b2b_crimson_v2.py` | MIT (the repository); the model `rajpurkarlab/medgemma-4b-it-crimson`: [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms) |
| RadEval (`radeval` 2.2.1; for CheXbert the repository `jbdel/RadEval`, commit `d412dc2`) and the models it loads | `src/08_comparators/b2_radeval.py`, `radeval_run.py`, `radeval_compat.py`, `run_chexbert.py`; `src/03_mdev/r_mdev_build.py` | MIT (the repository); the models it loads keep their own licenses |
| RadMatch (`radmatch` 0.3.9) | `src/08_comparators/run_radmatch.py`, `seed_findings.py` | Apache-2.0 |
| chest2err (`chest2vec/chest2err`, with its bundled loader code) | `src/08_comparators/chest2err_run.py` | CC-BY-NC-4.0 |

The comparator runners call these packages and models; they do not include their code or weights. Two files quote request texts
of the authors: `medval_run.py` (the quickstart template of MedVAL's model card) and `gema_prompts.py` (the short requests of
GEMA-Score's README and model card).

The quoted texts are reproduced under the MIT License of their authors. Its permission notice is word for word the one in
[LICENSE](LICENSE); the copyright lines are `Copyright (c) 2025 Stanford MIMI Lab` (MedVAL) and `Copyright (c) [year] [fullname]`
(GEMA-Score, whose LICENSE file leaves this line unfilled).

## 6. Vendored helpers

`src/00_common/cluster_bootstrap.py`, `src/02_data/report_norm.py` and `src/02_data/build_benchmark_manifests.py` come from
the authors' earlier projects and are included here unchanged in their logic (see [docs/PROVENANCE.md](docs/PROVENANCE.md)).

## 7. License

The code, documentation and data files written for this repository are released under the MIT License ([LICENSE](LICENSE)). It
does not extend to the datasets, models and packages named above, nor to the request texts quoted from the authors of MedVAL and
GEMA-Score (section 5): these keep their own terms.
