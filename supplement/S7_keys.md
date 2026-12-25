# Keys of data files S7 and S7b

`S7_checked_values.csv` lists every keyed value of the manuscript with its check status: `key,value,status,printed_in`.
`S7b_values_nonflat.csv` lists the structured blocks of the values file: `path,value`.
Both are written by `src/10_paper/export_values_csv.py` from the values file `PAPER_VALUES_JUN2R.json` (written by
`src/10_paper/mk_paper_values.py` to `$JUN_WORK/results/JUN2/`) and from the manuscript sources. This file explains the keys.

A number in the manuscript sources is written `\val{key}{value}`. The checker `src/10_paper/check_paper.py` compares
the printed value of each such macro with the values file. The checker and the export read `main.tex`, `appendix.tex` and
every file that they input.

## Columns

| Column | Meaning |
|---|---|
| `key` | the key of the `\val` macro, or a key of the block `flat` of the values file |
| `value` | the value as printed (a string, rounded once from the stored result) |
| `status` | `flat`: a key of the block `flat`; a macro with this key must print exactly this value. `json`: the key is not in `flat`, and the printed value occurs elsewhere in the values file. `unverified`: the key is not in `flat` and the printed value does not occur in the values file. At present every row is `flat` |
| `printed_in` | where a macro with this key is printed: `article`, `appendix` (the online appendix), joined by `;`. Empty: no macro with this key |
| `path` (S7b) | the path of a leaf of a structured block, for example `loo5.total_pooled.per_reader[0].jun` |

## Sets

| Key | Set | Primary target | Secondary target |
|---|---|---|---|
| `rexval200` | ReXVal, 200 pairs | total errors (`y_total`) | clinically significant errors (`y_sig`) |
| `radevalx100` | RadEvalX, 100 pairs | total errors (`y_total`) | clinically significant errors (`y_sig`) |
| `expert624` | RadEval Expert, 624 pairs | clinically significant errors (`y_sig`) | total errors (`y_total`) |
| `radpref`, `radjudge`, `rateeval_t1`, `rateeval_t2`, `refisco_v0` | the five secondary sets: RadPref, RadJudge, RaTE-Eval Task 1 and Task 2, ReFiSco-v0 | descriptive | |

## Key families

`<set>` is one of the three benchmarks, `<s>` a system key (last section). `tau` is Kendall's tau-b, `ci` its 95%
interval, `d` JUN minus the system, `dci` the 95% interval of `d`.

| Family | Content | Online appendix |
|---|---|---|
| `r6.<set>.<s>.{tau,ci,d,dci,cov,p_sup}`; `r6.<set>.{g31_enum,q27_enum}.lb95` (6 keys) | pooled tau-b against the primary target of the set; `cov`: share of pairs with a parsed output; `lb95`: one-sided 95% lower bound of `d` on one set, for the per-set children of the non-inferiority hypotheses H2 (`q27_enum`) and H6 (`g31_enum`); printed in online appendix Table E.1 only | Tables D.2, E.1, E.2, E.4; D.2, text; D.3, text (`ci`); Table D.3 and A, text (`cov`) |
| `r6.mean.<s>.{tau,ci,d,dci,p_sup}` | mean of the three sets; `r6.mean.radmatch_authors.tau`: RadMatch read as by its authors (all errors on ReXVal and RadEvalX, significant errors on RadEval Expert) | Tables E.1, E.2, E.4; `r6.mean.radmatch_authors.tau`: article Table 5, note c |
| `r6.within.<set>.<s>.{tau,ci}` | within-reference tau-b (ReXVal and RadEval Expert; not defined on RadEvalX) | Table E.2; E.2, text |
| `r6.tauc.<set>.<s>.{est,ci,d,dci}` | Stuart's tau-c | Table E.2 |
| `r6.spear.<set>.{y_total,y_sig}.<s>.{rho,ci}` | Spearman's rho against each target | not printed (cited: data file S7) |
| `r6.sec.<set>.{y_sig,y_total}.<s>.{tau,ci,d,dci,p_sup}` | pooled tau-b against the secondary target of the set | Table D.2; D.2 and E.2, text |
| `r6.sig.<set>.<s>_sig.{tau,ci}` | significant-error readouts against the clinically significant error target | E.2, text |
| `r6.cat.rexval200.y_cat<k>.<s>.{tau,ci,mean_count}` | per-category agreement on ReXVal, error categories k = 1 to 6 (A to F in Table E.5) | Table E.5 |
| `r6.abs.<set>.<s>.{bias,mae,ccc,ba_low,ba_high}` | absolute agreement (systems whose readout is a count): bias, mean absolute error, concordance correlation coefficient, Bland-Altman limits | A, text (JUN) |
| `r6.common.<set>.<s>.{n,same,tau,jun_tau,d,dci,p_sup}` | sensitivity analysis on the pairs that both systems of a comparison parsed; `n`: those pairs; `same`: the system parsed every pair, so the result is the primary one | Table D.3; D.3, text |
| `r6.sens.expert624.{section,annotator}.<s>.{ci,dci,p_sup}` | RadEval Expert with the bootstrap stratified by report section or by annotator | D.3, text |
| `r6.b2.<set2>.*` | the five secondary sets: tau-b per target (`y_errors`, `y_ratio`, `y_score`, `y_errlines`), RadPref (`tau`, `r` with intervals), RadJudge (`passes`, `n`, `ci`) | Table D.2; D.1, text |
| `r6.agg.jun_seed_combinations.*`, `r6.agg.w025.*`, `r6.agg.rej_<decision>_<option>.*` | the nine seed combinations of JUN's configuration, the same nine with w = 0.25, and the options that JUN does not use: per set `tau`, `ci`, `d`, `dci`, `members`, `spread_{min,max,sd}`; `mean` over the sets | Table E.4; F.4, text |
| `r6.holm.<H>.{est,p,level}`, `r6.holm.{n_tested,n_rejected}` | the tested comparisons under the graphical Holm procedure (H1-H8, per set and on the mean). For a group, `est` and `p` belong to the member with the largest p-value: for H7 this is GREEN (also where p-values are tied), for H6 on ReXVal Qwen3.5-122B-A10B, while Table E.1 prints the differences of the members closest to JUN on the mean, CREPE and Gemma 4 31B-it | Table E.1 |
| `r6.h2_draws.{n_sets,p_min,p_max,n_above_level,p_all}` | the comparison with the teacher (H2) on the mean with 20 further sets of 10,000 bootstrap draws: number of sets, smallest and largest p-value, sets with a p-value above the level of H2, p-value over all 200,000 draws | E.1, text |
| `r6.ni.<H>:<s>.{est,lb95,smallest_margin}` | non-inferiority members: estimate, one-sided lower bound, the smallest margin at which non-inferiority would hold | Table E.1; E.2, text |
| `r6.holm_w025.*` | the tested comparisons (`r6.holm.*`) with w = 0.25 (article Section 5.2) | E.1, text |
| `r6.loo5.{total,sig}_{pooled,within}.*` | leave one reader out on ReXVal: `jun`, `jun_ci`, `radiologist`, `diff`, `diff_ci`, `p_sup`, `radiologist_ci`, and the per-reader values `reader<k>.{jun,radiologist}`, k = 1 to 6. The block `loo5` of S7b holds the same; reader k is its `per_reader[k-1]` | Tables E.1, E.3 |
| `r6.adapt.<set>.*` | adapter agreement: its mean, its relation to rank error, parsed lists, violations of Proposition 3.1 | E.5 and F, text |
| `cc3.{mimic,iu,device}[.sub][.<op>].<s>.{det,spec,exact,mae,type,loc}` | item-level checks on the known-error batteries: detection, specificity, exact count, mean absolute count error, error type, localization; `<op>`, the kind of edit (codes of the `cc3.*` keys only; `e1` and `d1` in `README.md`, section "Names", are something else). Planted errors: `e1` finding deleted, `e2` finding inserted, `e3` negated finding made positive, `e4` positive finding negated, `e5` side changed, `e6` severity changed, `e7` measurement changed, `e8` comparison word changed, `c2` and `c3` two and three of these errors. Same meaning: `n1` identical copy, `n2` sentences reordered, `n3` another format, `n4` synonym, `n5` harmless sentence added. Device sentences: `d1` tip in another region, `d0` tip in the same region; `sub`: the subsample | Table E.7; E.7, text |
| `cc3.repair[.sub].<s>.*` | repair test on MDEV (a repair corrects one error of JUN's trace in the candidate; a control reverses the order of the candidate's sentences). `lower`: share of the clean repairs (no other counted error of the trace on the edited sentence) after which the score is lower; `change`: their mean change in score; `all_lower`: the share over all repairs; `strict_lower`: the share over the repairs with no other trace line at all on the edited sentence; `same` and `ctl_change`: share of the controls with an unchanged score, and their mean change (each of these six with `_ci`); `st.<status>.{n,lower}`: the clean repairs by the status of the corrected error; `cov`: share of the pairs with a score; `cc3.repair.jun_trace.exact_item`: share of the clean repairs that lowered the trace count by the weight of the corrected error (within 0.25) | E.7, text |
| `cc3.*` (others) | sizes of the batteries and of the repair test, coverage (`cc3.bat.*`), number of systems checked and left out | E.7, text |
| `reevalmed.*` | ReEvalMed (post hoc, descriptive): per system `auroc`, `ci`, `rank`, `clean`, calibration and per-aspect values; counts | E.7, text |
| `profile.*` | error profiles on ReXVal: per system `r`, `ci`, `rank`; mean counts per category (`cat1` to `cat6`: A to F in Table E.5) of JUN and of the radiologists. The ranks are over 29 outputs (`profile.n_ranked`) | E.7, text |
| `qual.*` | `qual.uniq.<set>.<s>`: pairs that one evaluator alone gets right (article Figure 4(a)), `qual.uniq.<set>.n_eligible`: pairs with a radiologists' count of at least 1; `qual.uniq.<set>.n_reachable`: those of them counted in Figure 4(a), whose count is not halfway between two whole numbers; `qual.uniq_all.*`: the same without leaving out targets halfway between two whole numbers (not printed); `qual.worst.*`: the RadEvalX pair of Figure 4(b) (`rad.cat1` to `rad.cat8`: the radiologists' counts, 1 to 6 as in Table E.5, 7 and 8 false and omitted uncertainty); `qual.n_eligible`: the RadEvalX pairs with at least two errors, from which the pair of Figure 4(b) was taken (65 of `qual.n_pairs` = 100); `qual.n_jun_best`: those of them on which none of the other eight evaluators is closer to the radiologists' count than JUN, ties included; `qual.n_jun_best_exact`: those of these on which JUN's score equals the count (both not printed) | article Section 5.3, text; Figure 4 (counts written without macros) |
| `lit.<benchmark>.<source>.{tau,ci}` | published values copied from the cited papers; not re-estimated and compared with nothing (all rows: data file S6) | Table E.6 |
| `demo.frozen.{w,trace,list,S,agree,trace_only}` | JUN on the fictional example pair (data file S8) | F.2, text |
| `gema.<set>.<call>.<target>.{s0,s1,s2,mean,t0,hf_t0}` | GEMA-Score's released model called in each documented way (`card`: model card; `script`: request of the authors' script; `chat`: the same request in the model's chat template; `mfscript`, `mfcard`: the template of the authors' configuration file with the request of the script or of the model card), sampled at temperature 0.6 with three random seeds (`s0`, `s1`, `s2`, their `mean`) and at temperature 0 (`t0`; `hf_t0`: in Hugging Face Transformers, one pair at a time). Three seeds and `t0` exist for every call on RadEvalX only; on the other two sets `card` has three seeds, the other calls have `s0`, and `mfcard` has `t0`; `hf_t0` exists only for `mfcard` on RadEvalX, and `expert624` has only the target `y_sig`. The tables use `mfcard` at temperature 0 from one run over the pairs of all three benchmarks, whose RadEvalX values differ a little from the separate run under `gema.radevalx100.mfcard.<target>.t0` | D.2, text |
| `mdev.D<k>.*`, `mdev.derived.*`, `mdev.config.*` | the choice of the configuration on MDEV, decisions D1 to D6: `tau_bar.<target>.<option>`, and `vs_selected.<option>.{delta,ci95_lo,ci95_hi}`, the selected option minus this one. The block `selection` of S7b holds every target and view | Tables C.1, E.1; C and E.2, text |
| `mdev.card.*`, `mdev.build.*`, `mdev.judges.*` | each view of MDEV beside the benchmark it imitates (median word counts, domain classifier, lowest and highest mean count of five readings), statistics of its build (retrieval) and of the admission and reliability of its judges | B (Table B.1 and text) |
| `train.r2b.*` | training check of the 18 adapter runs: lowest and highest tau-b with their own targets (traces) or with the teacher's lists (lists) | F.3, text |
| `data.atoms.*` | counts of the training data | F.3, text |

The 23 keys `time.*` hold the timing of JUN against its teacher (online appendix A; source
`$JUN_WORK/results/JUN2/THROUGHPUT_frozen.json`).

## Stored p-values

The 1,077 keys that end in `.p_sup` are stored unadjusted one-sided bootstrap p-values of the superiority comparison of
JUN with a system. They are test results only for the tested comparisons (online appendix Table E.1; the
keys `r6.holm.<H>.{p,level}` hold the p-value and the level of each). For every other row they are descriptive, and for the
non-inferiority members the test is the one of online appendix Table E.1. No such key is printed in the article or in
the online appendix.

## Blocks of S7b

| Block | Content |
|---|---|
| `selection` | the selection on MDEV: configuration of the rule, decisions D1-D6 with every option, and the system selected there (`selection.selected`: JUN's two adapters with w = 0.25; JUN uses w = 0.5) |
| `loo5` | leave one reader out on ReXVal, with the six per-reader values |
| `mdev_card` | the resemblance card of MDEV (number of flags; the benchmark that each view is compared with) |
| `secondary_extra` | per set: `absolute` (bias, MAE, CCC, limits of agreement, means), `spearman`, `tau_c`, `per_category` (ReXVal), `adapter_agreement` |

## System keys

Names as in the block `names` of the values file and as printed in Table E.2 of the online appendix. A key ending in
`_enum` is the ENUM prompt and `_direct` the DIRECT prompt of the same model; `_count` and `_score` are the two readouts
of a trained evaluator.

| Key | Name in the values file | Row of Table E.2 | Group of Table E.2 |
|---|---|---|---|
| `jun` | JUN | JUN | JUN and the LLM judges with the enumeration prompt |
| `q36_enum` | Qwen3.6-27B | Qwen3.6-27B | JUN and the LLM judges with the enumeration prompt |
| `g31_enum` | Gemma 4 31B-it | Gemma 4 31B-it | JUN and the LLM judges with the enumeration prompt |
| `q122_enum` | Qwen3.5-122B-A10B | Qwen3.5-122B-A10B | JUN and the LLM judges with the enumeration prompt |
| `gptossl_enum` | gpt-oss-120b (reasoning low) | gpt-oss-120b (low effort) | JUN and the LLM judges with the enumeration prompt |
| `l70_enum` | Llama-3.3-70B-Instruct | Llama-3.3-70B-Instruct | JUN and the LLM judges with the enumeration prompt |
| `hua27_enum` | HuatuoGPT-3-27B | HuatuoGPT-3-27B | JUN and the LLM judges with the enumeration prompt |
| `ls32_enum` | Lingshu-32B | Lingshu-32B | JUN and the LLM judges with the enumeration prompt |
| `q32_enum` | Qwen3-32B | Qwen3-32B | JUN and the LLM judges with the enumeration prompt |
| `q14b_enum` | Qwen3-14B | Qwen3-14B | JUN and the LLM judges with the enumeration prompt |
| `g26_enum` | Gemma 4 26B-A4B | Gemma 4 26B-A4B | JUN and the LLM judges with the enumeration prompt |
| `mg27_enum` | MedGemma-27B-text | MedGemma-27B-text | JUN and the LLM judges with the enumeration prompt |
| `r1d32_enum` | DeepSeek-R1-Distill-Qwen-32B | DeepSeek-R1-Distill-Qwen-32B | JUN and the LLM judges with the enumeration prompt |
| `q8b_enum` | Qwen3-8B | Qwen3-8B | JUN and the LLM judges with the enumeration prompt |
| `nem120_enum` | Nemotron-3-Super-120B-A12B | Nemotron-3-Super-120B-A12B | JUN and the LLM judges with the enumeration prompt |
| `mg15_enum` | MedGemma-1.5-4B | MedGemma-1.5-4B | JUN and the LLM judges with the enumeration prompt |
| `gptossh_enum` | gpt-oss-120b (reasoning high) | gpt-oss-120b (high effort) | JUN and the LLM judges with the enumeration prompt |
| `q36_direct` |  | Qwen3.6-27B | LLM judges with the direct-count prompt |
| `g31_direct` |  | Gemma 4 31B-it | LLM judges with the direct-count prompt |
| `q122_direct` |  | Qwen3.5-122B-A10B | LLM judges with the direct-count prompt |
| `q27_direct` | Qwen3.8-27B-FP8, DIRECT | Qwen3.8-27B (teacher) | LLM judges with the direct-count prompt |
| `ls32_direct` |  | Lingshu-32B | LLM judges with the direct-count prompt |
| `gptossl_direct` |  | gpt-oss-120b (low effort) | LLM judges with the direct-count prompt |
| `l70_direct` |  | Llama-3.3-70B-Instruct | LLM judges with the direct-count prompt |
| `q32_direct` |  | Qwen3-32B | LLM judges with the direct-count prompt |
| `q14b_direct` |  | Qwen3-14B | LLM judges with the direct-count prompt |
| `g26_direct` |  | Gemma 4 26B-A4B | LLM judges with the direct-count prompt |
| `r1d32_direct` |  | DeepSeek-R1-Distill-Qwen-32B | LLM judges with the direct-count prompt |
| `q8b_direct` |  | Qwen3-8B | LLM judges with the direct-count prompt |
| `mg27_direct` |  | MedGemma-27B-text | LLM judges with the direct-count prompt |
| `nem120_direct` |  | Nemotron-3-Super-120B-A12B | LLM judges with the direct-count prompt |
| `mg15_direct` |  | MedGemma-1.5-4B | LLM judges with the direct-count prompt |
| `hua27_direct` |  | HuatuoGPT-3-27B | LLM judges with the direct-count prompt |
| `gptossh_direct` |  | gpt-oss-120b (high effort) | LLM judges with the direct-count prompt |
| `radmatch_count` | RadMatch (all errors) | RadMatch (all errors) | RadMatch and trained evaluators |
| `radmatch_ser` | RadMatch (significant errors) | RadMatch (significant errors) | RadMatch and trained evaluators |
| `crimson_count` | CRIMSON (error count) | CRIMSON (error count) | RadMatch and trained evaluators |
| `crepe` | CREPE | CREPE | RadMatch and trained evaluators |
| `green_count` | GREEN (all errors) | GREEN (all errors) | RadMatch and trained evaluators |
| `green_sig_all` | GREEN (significant errors) | GREEN (significant errors) | RadMatch and trained evaluators |
| `medval_risk` | MedVAL-4B (risk grade) | MedVAL-4B (risk level) | RadMatch and trained evaluators |
| `medval_count` | MedVAL-4B (error count) | MedVAL-4B (error count) | RadMatch and trained evaluators |
| `green_score` | GREEN (score) | GREEN (score) | RadMatch and trained evaluators |
| `crimson_score` | CRIMSON (score) | CRIMSON (score) | RadMatch and trained evaluators |
| `c2e_score` | chest2err (score) | chest2err (score) | RadMatch and trained evaluators |
| `c2e_count` | chest2err (error count) | the same row (equal values in every column) | RadMatch and trained evaluators |
| `crimson_wcount` | CRIMSON (severity-weighted count) | CRIMSON (severity-weighted count) | RadMatch and trained evaluators |
| `gema_score` | GEMA-Score (score) | GEMA-Score (score) | RadMatch and trained evaluators |
| `nref` | reference sentence count | reference sentence count | Text metrics and sentence counts |
| `temporal` | Temporal F1 | Temporal F1 | Text metrics and sentence counts |
| `srrbert` | SRR-BERT | SRR-BERT | Text metrics and sentence counts |
| `ncand` | candidate sentence count | candidate sentence count | Text metrics and sentence counts |
| `ratescore` | RaTEScore | RaTEScore | Text metrics and sentence counts |
| `rougel` | ROUGE-L | ROUGE-L | Text metrics and sentence counts |
| `radgraph` | RadGraph F1 (partial) | RadGraph F1 (partial) | Text metrics and sentence counts |
| `radeval_bertscore` | RadEval BERTScore | RadEval-BERTScore | Text metrics and sentence counts |
| `bertscore` | BERTScore | BERTScore | Text metrics and sentence counts |
| `bleu` | BLEU | BLEU | Text metrics and sentence counts |
| `chexbert` | CheXbert (5-condition) | CheXbert | Text metrics and sentence counts |
| `jun_trace` | JUN trace adapter only | trace adapter alone | Parts of JUN, teacher and untuned backbone |
| `jun_list` | JUN list adapter only | list adapter alone | Parts of JUN, teacher and untuned backbone |
| `jun_p0` |  | JUN, trace errors counted as 1 | Parts of JUN, teacher and untuned backbone |
| `two_list` | two list adapters (control) | two list adapters | Parts of JUN, teacher and untuned backbone |
| `two_trace` | two trace adapters (control) | two trace adapters | Parts of JUN, teacher and untuned backbone |
| `q4b_ev` | untuned Qwen3.5-4B, DIRECT expected count | untuned backbone, exp. count | Parts of JUN, teacher and untuned backbone |
| `q4b_enum` | untuned Qwen3.5-4B, ENUM | untuned backbone, enumeration | Parts of JUN, teacher and untuned backbone |
| `q4b_direct` | untuned Qwen3.5-4B, DIRECT | untuned backbone, direct count | Parts of JUN, teacher and untuned backbone |
| `q27_enum` | Qwen3.8-27B-FP8 teacher, ENUM (stored run) | teacher, enumeration | Parts of JUN, teacher and untuned backbone |
| `q27_enum_mean3` | Qwen3.8-27B-FP8 teacher, ENUM (mean of 3 runs) | teacher, enumeration (3-run mean) | Parts of JUN, teacher and untuned backbone |
| `gold_pipeline` | teacher gold pipeline (27B atomizer + aligner) | trace-target pipeline (27B) | Parts of JUN, teacher and untuned backbone |
| `teacher_ens` | teacher ensemble | mean of that and the teacher's list | Parts of JUN, teacher and untuned backbone |

Further system keys, not rows of Table E.2:

| Key | Meaning |
|---|---|
| `jun_sig`, `<s>_sig` | the significant-error readout of JUN and of a system that flags clinically significant items (family `r6.sig`) |
| `jun_combo_<t>_<l>` | JUN's configuration with trace seed `<t>` and list seed `<l>` (1701-1703); JUN is `jun_combo_1702_1703` |
| `w025_<t>_<l>` | the same with w = 0.25, the weight selected on MDEV at decision D5 |
| `rej_d1_t0_<seed>`, `rej_d1_t1_<seed>`, `rej_d2_p6_<seed>`, `rej_d2_p8_<seed>`, `rej_d3_d1_<seed>`, `rej_d3_traceonly_<seed>`, `rej_d5_w075_<t>_<l>` | runs of the options that JUN does not use, of decisions D1 (trace gold T0, T1), D2 (policies P6, P8), D3 (one adapter for both tasks; the trace adapter alone) and D5 (w = 0.75) |

Internal names that occur in values and paths (`y_panel`, `rt2_s1702`, `e2prime`, and so on): `README.md`, section "Names".
