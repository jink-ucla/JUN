# Supplement: data files S6-S8 of the paper

## 1. What is what

This folder holds the data files S6-S8 that the online appendix of the paper cites, the guide to the keys of S7, and the
values file that S7 and S7b are exported from. The prompts are in [`../prompts/`](../prompts/). The code that writes and
checks the values file, S7 and S7b is in [`../src/10_paper/`](../src/10_paper/). No script writes S6: its values were copied from the
papers and model cards that it names. `scripts/demo.sh gpu` recomputes the outputs in S8.

## 2. Files

| File | Content | Cited in |
|---|---|---|
| `S6_published_values.csv` | Published values of evaluators (37 papers and model cards, 470 rows), each with its benchmark, method, backbone, statistic as reported, interval, target, reader aggregation, subset and location in the source. Table E.6 of the online appendix is a selection from this file. | online appendix D.2, E.6 |
| `S7_checked_values.csv` | Every keyed value of the manuscript, with its check status: `key,value,status,printed_in` (section 3) | online appendix (scope note, A, E.2, E.7, Table E.2) |
| `S7b_values_nonflat.csv` | The structured blocks of the values file: `path,value`; among them the whole selection on MDEV | with S7 |
| `S7_keys.md` | The grammar of the keys of S7 and S7b: key families, sets, and system keys with their printed names | this file |
| `S8_demo_outputs.json` | The fictional example pair of Figure 1 and Tables 2 and 3 of the article with JUN's outputs on it: both reports, the trace lines with their weights, the list items, the pairing, and T, L, S and A. Fictional text only | online appendix F.2; article (Data and code availability) |
| `PAPER_VALUES_JUN2R.json` | The values file: one printed value per key in its block `flat`, and the structured blocks of S7b (aggregates only) | section 3 |

## 3. Values

In the manuscript sources every number that comes from a result is written `\val{key}{value}`. The values file
`PAPER_VALUES_JUN2R.json`, written by `src/10_paper/mk_paper_values.py` from the result files of `$JUN_WORK/results/JUN2/`,
holds, in its block `flat`, one printed value per key, rounded once from the stored result. The checker
`src/10_paper/check_paper.py` reads the macros of the article and of the online appendix (`main.tex`, `appendix.tex` and every
file that they input; the manuscript sources are not part of this repository): a macro with a flat key must print exactly the value of the file; for any
other key the printed value must occur in the file, or the macro is listed as unverified (at present every macro has a flat
key). The numbers in Figures 2 to 4 are written into the figure files by their scripts, without macros.

- `S7_checked_values.csv` has one row per flat key (status `flat`) and one row per further key and printed value of a
  macro (status `json` if the value occurs in the values file, `unverified` if it does not; at present none). The column `printed_in`
  says which documents print the key: `article`, `appendix` (the online appendix).
- `S7b_values_nonflat.csv` has the blocks `selection`, `loo5`, `mdev_card` and `secondary_extra` of the values file, one row
  per leaf.
- `S7_keys.md` explains the keys.
- Keys that end in `.p_sup` are stored unadjusted one-sided bootstrap p-values of the superiority comparison of JUN
  with a system. They are test results only for the tested comparisons (online appendix Table E.1); for every
  other row they are descriptive. None is printed in the article or in the online appendix.
- The keys `gema.*` compare the documented ways of calling GEMA-Score's released model. The checks on edited report pairs (`cc3.*`)
  cover the 52 systems that are read as a count (CRIMSON's error count on the subsample only, `cc3.*.sub.*`); [`configs/cc3_w05.json`](../configs/cc3_w05.json)
  lists them and gives the reason for every system left out: scores, risk levels and text metrics, GREEN, RadMatch's count of
  significant errors, CRIMSON's severity-weighted count, `q27_enum_mean3`. The checks on ReEvalMed (`reevalmed.*`) have no values
  for GREEN, GEMA-Score, CheXbert, RadMatch, the two counts of CRIMSON (its score is included), `two_list`, `two_trace`,
  `gold_pipeline`, `teacher_ens` and `q27_enum_mean3`.
- JUN's fusion weight is w = 0.5, chosen among five weights on the three benchmarks (article, Section 5.2). The keys `w025_<t>_<l>` and
  `r6.agg.w025.*` hold the nine seed pairs with w = 0.25, the weight selected on the development set, and `r6.holm_w025.*` the
  tested comparisons with this weight; `selection.selected.w` in S7b is also this weight.
- The keys `time.*` hold the timing of JUN against its teacher (online appendix A), computed from
  `$JUN_WORK/results/JUN2/THROUGHPUT_frozen.json`.

## 4. Names

The code and the data files keep internal names. The table gives their meaning; [docs/GLOSSARY.md](../docs/GLOSSARY.md)
lists the names of the code.

| Internal name | Meaning |
|---|---|
| `rexval200` | ReXVal: 200 pairs, 50 reference impressions |
| `radevalx100` | RadEvalX: 100 pairs |
| `expert624` | RadEval Expert: 624 pairs, 208 studies |
| `dev924`, `rtest924`, `renum_test924` | the 924 pairs of the three benchmarks: comparator manifest; JUN's trace and list test manifests |
| `radpref`, `radjudge` | RadPref, RadJudge |
| `rateeval_t1`, `rateeval_t2` | RaTE-Eval Task 1 and Task 2, official test splits |
| `refisco_v0` | ReFiSco-v0 |
| `cmp_all6` | combined comparator manifest: the 924 pairs and the five secondary sets (2,241 rows) |
| `rmdev_imp`, `rmdev_fnd`, `rmdev_lc` | MDEV views: impressions; findings and impressions; lower-cased findings (online appendix Table B.1) |
| `rmdevx_*`, `rmdevk`, `rmdevk_j` | MDEV extension reserve (never labeled); known-error stratum; its judge-admission sample |
| `y_total`, `y_sig` | benchmark targets: total errors; clinically significant errors |
| `y_panel`, `y_noenum`, `y_enum_only`, `y_gemma`, `y_qwen32`, `y_blind` | MDEV automatic targets (online appendix B) |
| `y_enum`, `y_oracle` | teacher guards on MDEV: 27B ENUM lists; 27B atomizer with an aligner version and a policy |
| `g31e`, `g31d`, `q32e`, `q32d`, `goe`, `god` | MDEV judge readings: Gemma 4 31B-it, Qwen3-32B and gpt-oss-120b with the ENUM (e) and DIRECT (d) prompts |
| T0, T1, T2x | trace gold: aligner version 1 without its restatement rule; version 1; version 2 with the device and measurement operators |
| P0, P1, P6, P8; P1sig | scoring policies (online appendix F); P1sig: P1 for clinically significant errors |
| e1, e2prime | list scale: the 27B ENUM lists of the 41,500 pairs of build v1; twice as many teacher lists (never trained; called `tier 2b` under `selection.decisions.D4` in S7b and the values file) |
| trace only, d1, two adapters | architectures: the trace adapter alone; one adapter for both tasks; a trace and a list adapter |
| `rt0`, `rt1`, `rt2`; `rl1`; `rda`, `rdb` | run families: trace adapters with gold T0, T1, T2x; list adapters (e1); d1 with version-1 or version-2 gold |
| `s1701`-`s1703` | training seeds; JUN is `rt2_s1702` with `rl1_s1703` |
| w | fusion weight: S = wT + (1 - w)L (Algorithm 1 of the article); JUN: w = 0.5 |
| `r6.*`, `mdev.*`, `cc3.*`, `train.*` | key families: the test evaluation; the development set and the selection on it; the item-level checks; the training checks of the adapters (`S7_keys.md`) |

The system keys of the values (`jun`, `q27_enum`, `green_count`, and so on) are listed with their printed names in
`S7_keys.md`.

## 5. Verifying

Commands are run from the root of the repository; `PAPER_DIR` is a folder with the manuscript sources.

**Printed values.** `python src/10_paper/check_paper.py PAPER_DIR --values supplement/PAPER_VALUES_JUN2R.json` checks
the `\val` macros (section 3). Its first line must report 0 hard mismatches and 0 macros without a flat key.

**Values files.** `python src/10_paper/export_values_csv.py --check supplement PAPER_DIR --values supplement/PAPER_VALUES_JUN2R.json`
regenerates S7 and S7b from the values file and the manuscript sources and compares them byte for byte with the files
here. The files depend on the manuscript sources (the columns `status` and `printed_in`), so they are exported again after
any change to a `.tex` file. The export prints the SHA-256 of each file; for the files of this folder:

```
S7_checked_values.csv sha256 2cbc448f3901a0327059f306f2163d99efaae9ad5c444e437763d8fcec4db564
S7b_values_nonflat.csv sha256 c442205370d0b78aae1b192f00b353c4419c3c7f333cf425aa6f1cc34cde2764
```

**Demonstration outputs.** In `S8_demo_outputs.json`, `T`, `L` and `S` equal the flat keys `demo.frozen.trace`,
`demo.frozen.list` and `demo.frozen.S` (5.5, 4 and 4.75), and the contributions of the pairing sum to `S`.
`scripts/demo.sh gpu` recomputes the outputs with the two frozen adapters (`examples/demo/make_demo.py` writes the pair).

## 6. Code and data terms

The code is in this repository. The adapters and the 27B labels are derived from MIMIC-CXR; they can be shared only
through PhysioNet under the credentialed-access license ([NOTICE.md](../NOTICE.md)).

## 7. No patient text

No file in this folder contains patient text or identifiers. S8 holds fictional text only. The files hold aggregates and
published values.
