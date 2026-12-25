# Glossary of internal names

The code, the file names and the result keys keep the names used when the experiments ran, so that every name cited in the
paper's supplement can be traced. This page gives their meaning.

## Method

| Name | Meaning |
|---|---|
| JUN | the evaluator: Qwen3.5-4B with a TRACE adapter and a LIST adapter; S = w T + (1 - w) L |
| JL2 | the trace contract: one line per finding, `R<j>: finding \| polarity \| attributes \| STATUS [C<k>]` or `C<k>: ... \| ADDED`; parsed by `jun2lib.parse_output` |
| statuses | `MATCH`, `MISSING`, `ADDED`, `CONTRADICTED`, `LOCATION`, `SEVERITY`, `CERTAINTY`, `TEMPORAL` |
| ENUM | the frozen discrepancy-list prompt (`prompts/system_enum_v1.txt`, `prompt_enum_v1.txt`): a JSON list of discrepancies in ReXVal's six categories A-F with quotes and clinical significance; used by the LIST adapter, the 27B teacher and the zero-shot judges |
| DIRECT | the frozen direct-count prompt (`prompts/prompt_direct_v1.txt`) of the zero-shot judges: one integer |
| T, L, S | the policy-weighted trace count, the number of list items, the fused score |
| w | fusion weight of the trace; 0.5 in the paper (`reconcile.fused_score`). 0.25 is the weight that was selected on MDEV |
| Algorithm 1 | scoring and reconciliation of one report pair: T, L and S, the pairing of trace and list items, and their contributions (`reconcile.py`; `e_eval` kind `jl2enuma1` for the score). Missing outputs: T counts the trace lines that parse (0 if none); if the list is missing or does not parse, S = T |
| Proposition 3.1 | the reconciled list's item contributions sum exactly to S (`reconcile.reconcile`) |
| A (agreement) | the share of S that both adapters report (`agreed_share`) |
| P0-P8, P1sig | scoring policies of `jun2lib.POLICIES`: P0 the plain count; P1 JUN's policy; P6, P8 lenient variants; P1sig clinically significant errors only; the others are development probes kept because the selection names them |
| aligner v1 / v2 / v0 | `atoms.align` switch sets: v1 none; v2 `devpos,meas,multi,family2`; v0 = v1 + `norestate` (set with `JUN2_ALIGN_FEATS`) |
| T0, T1, T2x | trace gold built with aligner v0, v1 and v2 (v2 also with the device and measurement operators `G3_OPS2=1`) |
| trace only, d1, two adapters | architectures: the trace adapter alone; one adapter trained on both tasks; a trace and a list adapter (JUN) |

## Training data and runs

| Name | Meaning |
|---|---|
| pool, `units.jsonl`, `units_full.jsonl` | the MIMIC-CXR report sections of the training pool (`g1_pool.py`) and the larger pool used only for the boilerplate rule of the A8 filter (`g1b_pool_full.py`) |
| `atoms_v1` | the 27B atomizations of the pool (`private/JUN2/atoms/atoms_v1.shard*.jsonl`) |
| builds | training sets `private/JUN2/train/<build>_{train,val}.jsonl`: `v1` (T1 gold), `v1a2x` (T2x), `rv1n` (T0), and the paired draws `rv1g2`, `rv1g3`, `rv1a2xg2`, `rv1a2xg3`, `rv1ng2`, `rv1ng3` (`g<k>`: G3 seed 20261029 + 100 (k - 1)); `v1e` the ENUM rows from the 27B lists of `v1`; `rv1d`, `rv1a2xd` the d1 builds (`g5_enum.py merge`); suffix `a8`: the same build after the A8 filter |
| A8 | the benchmark-text filter (`r_text_check.py`): training rows whose reference or candidate equals a text of any registered test set are dropped unless the text is boilerplate. Not the augmentation operator A8 (partial pairing) among the operators A1-A10 of `g3_augment.py`, which that file lists |
| e1, e2prime | list scale: the 27B lists of the 41,500 pairs of `v1`; twice as many teacher lists (never trained) |
| run families | `rt0`, `rt1`, `rt2` trace adapters on T0, T1, T2x gold; `rl1` list adapters (e1); `rda`, `rdb` d1 adapters with T1 or T2x gold |
| seeds | `s1701`-`s1703` (replacements `s1704`, `s1705`); a run tag is `<family>_s<seed>` |
| frozen JUN | trace adapter `rt2_s1702` with list adapter `rl1_s1703`, policy P1; w = 0.5 in the paper |
| `rsynval_<build>`, `rlistval` | the first 1,000 synthetic-validation pairs of a build (JL2 form) and their ENUM form; used by the health gate |

## Development set (MDEV)

| Name | Meaning |
|---|---|
| MDEV | the internal development set built from MIMIC-CXR patients outside the training pool and every benchmark connection |
| `rmdev_imp`, `rmdev_fnd`, `rmdev_lc` | MDEV views: impressions (imitates ReXVal); findings and impressions (RadEval Expert); lower-cased findings (RadEvalX) |
| `rmdev`, `rmdevx_*`, `rmdevk`, `rmdevk_j` | the main MDEV pairs; the extension reserve (labelled only if the variance rule calls for it); the known-error stratum K; its judge-admission sample |
| `rinf_t0`, `rinf_t1`, `rinf_t2`, `rinf_enum` | candidate inference manifests: MDEV + K + extension + the synthetic-validation rows of the matching build (JL2), or their ENUM forms |
| readings | MDEV judge readings (`r_names.py`): `g31e/g31d` Gemma 4 31B-it, `q32e/q32d` Qwen3-32B, `goe/god` gpt-oss-120b (blind judge), `q27e1/q27e2` the 27B teacher's two ENUM runs, `q4bd/q4be` the untuned 4B; `e` = ENUM, `d` = DIRECT |
| targets | `y_panel` (decisive for D1, D2, D6), `y_noenum` (D3, D4, D5), `y_enum_only`, `y_gemma`, `y_qwen32`, `y_blind`, `y_enum` (27B lists), `y_oracle_<v>_<P>` (27B atomizer + aligner v + policy P), `y_lomo_*`, `y_panel_z`, `y_panel_sig` |
| D1-D6 | the six configuration factors chosen on MDEV in their declared order (`r_select.py`) |
| delta_NI | the non-inferiority margin, min(0.03, 0.5 M), derived on MDEV |
| resemblance card | label-free comparison of each MDEV view with the official set it imitates (`k_mdev_card.py`) |

## Test sets and readouts

| Name | Meaning |
|---|---|
| `rexval200` | ReXVal: 200 pairs, 50 reference impressions, six radiologists (main benchmark) |
| `radevalx100` | RadEvalX: 100 pairs (main benchmark) |
| `expert624` | RadEval Expert: 624 pairs, 208 studies (main benchmark) |
| `dev924`, `rtest924`, `renum_test924` | the 924 pairs of the three main benchmarks: comparator manifest; JUN's trace and list test manifests |
| `rateeval_t1`, `rateeval_t2`, `radpref`, `radjudge`, `refisco_v0` | secondary sets: RaTE-Eval Tasks 1 and 2, RadPref, RadJudge, ReFiSco-v0 |
| `reevalmed` | ReEvalMed, a post hoc analysis |
| `cmp_all6` | the combined comparator manifest: dev924 and the five secondary sets in a fixed order |
| `y_total`, `y_sig` | benchmark targets: total errors; clinically significant errors |
| settings file, spec | a JSON file in `configs/` that names every system with its output files, readout and options, the family of tests, the bootstrap and the margins. `spec_w05.json`: the evaluation in the paper; `spec_w025.json`: its tested comparisons with w = 0.25; `cc3_w05.json`: the item-level checks |
| `--declared N`, `declared_line` | the line number of the declaration in the authors' private record of the analysis plan, which is not released ([PROVENANCE.md](PROVENANCE.md), section 3); informational only: a readout copies N into the field `declared_line` of its result JSON, and the public code does not check it |
| `W05`, `W025` | readout tags of `spec_w05.json` and `spec_w025.json`; `<tag>_loo5`: leave-one-radiologist-out (H5); `<tag>_bench2`: the secondary sets |
| H1-H8 | the tested comparisons (`k_holm2.py`) |
| `private/A8/` | an as-run folder name; it holds the ReXVal six-reader table `raters.jsonl` (`build_rexval_raters.py`), read by the leave-one-radiologist-out readout (`k_loo5.py`). Not related to the A8 filter |
| CC3 | the item-level checks on synthetic edits (batteries and the MDEV repair test) |
| `bat_mimic`, `bat_iu`, `bat_device`, `repair_mdev` | CC3 sets: MIMIC-CXR battery (validate / test patients), IU X-ray battery without RadEvalX reports, device battery, MDEV repair set |
| E1-E8, N1-N5, C2, C3, D0, D1 | battery operators: errors E1-E8 (delete, insert, negated to positive, positive to negated, laterality, severity, measurement, temporal), meaning-preserving edits N1-N5 (identical copy, reorder, format, synonym, harmless sentence added), two and three errors (C2, C3), device tip in the same (D0) or another region (D1); in lower case in the value keys |

## Output names

Some result files keep the label of their step in the original run order: `R0_` membership and registry, `R1_` MDEV reserve,
`R1b_` MDEV build, `R2_` training data and A8 filter, `R2b_` health gate, `R3b_` MDEV targets, `R1x_` MDEV extension,
`R_SELECT_v1` selection, `R7_` official items; `E_<tag>` readouts, `HOLM_<tag>`, `LOO5_<tag>`,
`CC3_*`, `REEVALMED_*`, `PAPER_VALUES_JUN2R`; `w05_choice` (`k_weight_draws.py`) and `gema_calls` (`gema_calls.py`).
Folders `JUN2`, `B`, `B1`, `B2b`, `B3` are the as-run folder names of the JUN pipeline, the comparator outputs and the batteries;
`B_official` holds the runs of GREEN, RadMatch, GEMA-Score and CheXbert.

## Value keys

Families of the keys in `PAPER_VALUES_JUN2R.json` (the `\val` macros of the paper): `r6.*` the test readout (`r6.b2.*` secondary sets,
`r6.holm.*` the family, `r6.loo5.*` H5, `r6.holm_w025.*` the family with w = 0.25, `r6.h2_draws.*` the comparison with the teacher over
further draws); `gema.*` the ways of calling GEMA-Score's model; `mdev.*` the development
set (further blocks: `selection`, `mdev_card`); `data.*` the training data; `train.*` the training check of the 18 adapter runs; `cc3.*`
item-level checks; `reevalmed.*`; `profile.*` error profiles; `qual.*` qualitative selection; `time.*` throughput; `demo.*`;
`lit.*` published values of other papers.
