# Comparators and judges: exact settings

Every comparator runs on label-free manifests (`pair_uid`, `reference`, `candidate`) and writes one private JSONL row per pair.
`src/06_eval/e_eval.py` reads the outputs with the readout kind and OPTION that `configs/spec_w05.json` names for each system (this
settings file is the authority on which output file and kind each reported row uses). A pair a system did not score takes the
system's no-error value; coverage is reported. Model folders below are named as on the Hugging Face Hub.

## 1. Zero-shot LLM judges (`src/05_infer/llm_infer.py`, `llm_infer_hf.py`)

Prompts: system prompt `prompts/system_enum_v1.txt` for both tasks; DIRECT task `prompts/prompt_direct_v1.txt`, ENUM task
`prompts/prompt_enum_v1.txt` (one model load serves both tasks). Readouts: DIRECT `direct_int` (first integer), ENUM `enum_n`
(number of discrepancies), significant-error readout `enum_sig`; for gpt-oss the OPTION `harmony` (only the final channel is
read), for templates that open a reasoning block in the prompt the OPTION `think_open`.

Default engine settings (vLLM, `llm_infer.py`): `--max-model-len 8192 --max-num-seqs 64 --gpu-mem 0.85 --seed 0 --logprobs 1
--temperature 0 --top-p 1 --n 1` (greedy), `--chunk 256`. Budgets: non-reasoning models 8 new tokens (DIRECT) and 1,024 (ENUM);
reasoning models 4,096 for both. Transformers twin (`llm_infer_hf.py`, for models the pinned vLLM 0.17.1 cannot load):
`--max-model-len 8192 --batch 8 --seed 0 --logprobs 1`, greedy (G31: `--batch 16`, on `dev924` as described below the table).

```bash
$JUN_PY_VLLM src/05_infer/llm_infer.py --model <MODEL> --manifest $JUN_WORK/private/manifests/dev924.jsonl \
  --system prompts/system_enum_v1.txt \
  --task "prompts/prompt_direct_v1.txt|$JUN_WORK/private/B/<NAME>/dev924.direct.raw.jsonl|8" \
  --task "prompts/prompt_enum_v1.txt|$JUN_WORK/private/B/<NAME>/dev924.enum.raw.jsonl|1024" \
  --chat-kwargs '<CHAT KWARGS>' --engine-kwargs '<ENGINE KWARGS>' --tp 1 --max-model-len 8192 --max-num-seqs 64 \
  --gpu-mem 0.85 --seed 0 --logprobs 1 --temperature 0 --top-p 1 --n 1
```

| Unit | Model | Engine | Chat kwargs | Engine kwargs | TP | Budget (DIRECT / ENUM) | Other |
|---|---|---|---|---|---|---|---|
| GPTOSSL | `openai/gpt-oss-120b` (reasoning low; also the MDEV blind judge) | vLLM | `{"reasoning_effort": "low"}` | `{}` | 1 | 4096 / 4096 | |
| GPTOSSH | `openai/gpt-oss-120b` (reasoning high) | vLLM | `{"reasoning_effort": "high"}` | `{}` | 1 | 4096 / 4096 | |
| Q36 | `Qwen/Qwen3.6-27B-FP8` | vLLM | `{"enable_thinking": false}` | `{"language_model_only": true}` | 1 | 8 / 1024 | |
| HUA27 | `FreedomIntelligence/HuatuoGPT-3-27B` | vLLM | `{"enable_thinking": true}` | `{"language_model_only": true, "disable_custom_all_reduce": true}` | 2 | 4096 / 4096 | |
| MG27 | `google/medgemma-27b-text-it` | vLLM | `{}` | `{}` | 1 | 8 / 1024 | |
| L70 | `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` | vLLM | `{}` | `{}` | 1 | 8 / 1024 | `--gpu-mem 0.92 --max-num-seqs 32` |
| LS32 | `lingshu-medical-mllm/Lingshu-32B` | vLLM | `{}` | `{"language_model_only": true}` | 1 | 8 / 1024 | |
| R1D32 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | vLLM | `{}` | `{"disable_custom_all_reduce": true}` | 2 | 4096 / 4096 | `--gpu-mem 0.92 --max-num-seqs 32` |
| G26 | `google/gemma-4-26B-A4B-it` | transformers | `{"enable_thinking": false}` | | | 8 / 1024 | |
| Q122 | `Qwen/Qwen3.5-122B-A10B-FP8` | vLLM | `{"enable_thinking": false}` | `{"language_model_only": true, "disable_custom_all_reduce": true}` | 2 | 8 / 1024 | |
| NEM120 | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` | vLLM | `{}` | `{"trust_remote_code": true, "disable_custom_all_reduce": true}` | 2 | 4096 / 4096 | environment variables `VLLM_USE_FLASHINFER_MOE_FP8=0` (vLLM's own FP8 kernels) and `MAX_JOBS=8` |
| Q32 | `Qwen/Qwen3-32B` (also an MDEV panel judge) | vLLM | `{"enable_thinking": false}` | `{"disable_custom_all_reduce": true}` | 2 | 8 / 1024 | run settings: see below |
| G31 | `google/gemma-4-31B-it` (also an MDEV panel judge) | transformers | `{"enable_thinking": false}` | | | 8 / 1024 | run settings: see below; MDEV: `--shard i/2`, two jobs, `--batch 8` |
| MG15 | `google/medgemma-1.5-4b-it` | vLLM | `{}` | `{"language_model_only": true}` | 1 | ENUM only, 4096 | output: `private/B/MG4/<set>.enum4096.raw.jsonl` |
| Q8B | `Qwen/Qwen3-8B` | vLLM | `{"enable_thinking": false}` | `{}` | 1 | 8 / 1024 | run settings: see below |
| Q14B | `Qwen/Qwen3-14B` | vLLM | `{"enable_thinking": false}` | `{}` | 1 | 8 / 1024 | run settings: see below |
| Q27 | `Qwen/Qwen3.8-27B-FP8` (the teacher model as a zero-shot judge: rows `q27_direct`, `q27_enum`) | vLLM | `{"enable_thinking": false}` | `{"language_model_only": true}` | 1 | 8 / 1024 | run settings: see below |
| MG4 | `google/medgemma-1.5-4b-it` (its DIRECT output is the MedGemma-1.5-4B DIRECT row; the ENUM row comes from MG15) | vLLM | `{}` | `{"language_model_only": true}` | 1 | 8 / 1024 | run settings: see below |

No usable outputs, so not in the paper's tables: Mistral Small 4 (`mistralai/Mistral-Small-4-119B-2603`), because `llm_infer.py` renders
prompts with the Hugging Face tokenizer, and the Mistral-format tokenizer returns token ids; and Baichuan-M3-235B
(`baichuan-inc/Baichuan-M3-235B-GPTQ-INT4`), whose reasoning was cut at the limit of 4,096 new tokens.

TP is that of the runs on the main and the secondary sets. On the edited pairs GPTOSSL, GPTOSSH, MG27, L70 and LS32 ran on two GPUs
(`--tp 2` with `disable_custom_all_reduce`), and so did G26 (`--max-mem-gib 36`). HUA27, R1D32 and two
runs of Q32 (radpref, rateeval_t2) had `NCCL_P2P_DISABLE=1` set, which only changes how the two GPUs exchange data.

Q8B, Q14B, Q32, Q27 and MG4 ran on `dev924` with the command above and the default
engine settings (no `--chunk` option, so the default 256), and their runs on the secondary sets repeat those settings. All these runs,
and those on ReEvalMed, also sent a third prompt after the DIRECT and ENUM tasks; its outputs are not used in the paper and do not
affect the two tasks before it.

G31 ran on `dev924` in three parts, whose outputs `private/B/G31/dev924.{direct,enum}.<part>.raw.jsonl` the settings
file names: `h100` (`--shard 0,1,2,3/6`, 616 pairs; `--batch 32` for DIRECT and, in a second call, `--batch 16` for ENUM), `l40a`
(`--shard 4/6`, 154 pairs, `--batch 8`, two GPUs with `--max-mem-gib 36`) and `h100b` (`--shard 5/6`, 154 pairs, `--batch 16`).

The teacher's ENUM reruns and its gold-pipeline rows: [PIPELINE.md](PIPELINE.md), stage S9.

## 2. The untuned backbone (`src/05_infer/tau_infer.py`)

`Qwen/Qwen3.5-4B` without adapters, on JUN's test manifest (`rtest924`, `rtest_<set>`; same texts as `dev924`):

```bash
$JUN_PY_VLLM src/05_infer/tau_infer.py --model <Qwen3.5-4B> --manifest $JUN_WORK/private/JUN2/manifests/rtest924.jsonl \
  --system prompts/system_enum_v1.txt \
  --task "prompts/prompt_direct_v1.txt|$JUN_WORK/private/JUN2/raw/q4b.direct.rtest924.jsonl|8" \
  --task "prompts/prompt_enum_v1.txt|$JUN_WORK/private/JUN2/raw/q4b.enum.rtest924.jsonl|1536" \
  --chat-kwargs '{"enable_thinking": false}' --engine-kwargs '{"language_model_only": true}' --tp 1 --max-model-len 6144 \
  --max-num-seqs 128 --gpu-mem 0.85 --seed 0 --logprobs 20 --temperature 0 --n 1 --chunk 256
```
Readouts: `q4b_ev` (`direct_ev`: the expected count from the first-token top-20 logprobs over the digits 0-9), `q4b_direct`
(`direct_int`), `q4b_enum` (`enum_n`).

## 3. Trained evaluators and text metrics (`src/08_comparators/`)

Every runner built on `comp_common.py` takes `--model DIR --manifest PAIRS.jsonl --output OUT.jsonl [--smoke]` plus its own options
(run it with `--help`); `radeval_run.py` has no `--model` and takes `--manifest --output [--smoke] --metrics`. Rows are `{pair_uid,
result: {count, score, ...} | null, [error], meta}`; resumable; `--smoke` runs the first 5 rows of a non-benchmark manifest.
`e_eval.py` kind `runner`, OPTION `FIELD` (a numeric field of `result`, for example `count`, `score`, `count_sig`, `sER` or
`weighted`), `inv:FIELD` (1 - value) or `neg:FIELD`.

GREEN, RadMatch, GEMA-Score and CheXbert have their own runners (section 3.1).

| Unit | Runner | Model | Environment | Engine and decoding | count / score |
|---|---|---|---|---|---|
| MEDVAL | `medval_run.py` | `stanfordmimi/MedVAL-4B` | vllm | vLLM 0.17.1; the model card's quickstart prompt with a report-to-report instruction; thinking on; temperature 0.6, top_p 0.95, top_k 20, seed 0; 8,192 new tokens; max-model-len 16384 | distinct `Error k:` items / risk grade 1-4 |
| C2E | `chest2err_run.py` | `chest2vec/chest2err` | hf | the model folder's own loader (greedy, at most 24 tuples, inputs cut at 1,280 tokens) | K_total / exp(-K_total / 3) |
| CRIMSON | `b2b_crimson_v2.py --manifest PAIRS --output OUT` | `rajpurkarlab/medgemma-4b-it-crimson` (the default of crimson-score 0.2.2 with `api='hf'`) | hf | the package's local Hugging Face backend; outputs `private/B2b/CRIMSON/<set>.v2.raw.jsonl` | score: kind `runner`, OPTION `inv:crimson_score`, from this output; error count and severity-weighted count: kind `runner`, OPTION `count` and `weighted`, from `private/B_official/readout/CRIM.<set>.jsonl`, which `mk_readout.py crimson` writes from this output; item-level checks: kind `crimson`, OPTION `count` |
| CREPE | `crepe_run.py --model <CREPE checkout> --device cpu` | `gihuncho/crepe-biomedbert` | radeval | `run_crepe.py` unchanged: pair encoding, max length 512, sum of the six category heads clamped at 0, CPU, batch 16 | crepe_error_count / none |
| RADEVAL | `radeval_run.py` | the RadEval 2.2.1 metric models | radeval | `b2_radeval.py` unchanged with nine metrics: bleu, rouge, bertscore, radeval_bertscore, f1chexbert, radgraph, ratescore, srrbert, temporal (no RadCliQ); the value of `f1chexbert` is not used (sections 3.1 and 3.2) | none / every native similarity field (`inv:<field>`) |

### 3.1 GREEN, RadMatch, GEMA-Score and CheXbert

These four use their authors' current code or settings. A pair without an output takes the no-error value, as everywhere else. The
environments are frozen in `requirements/{green-0.0.13,radmatch-0.3.9,radeval-d412dc2}.txt`; RadMatch's server and GEMA-Score run in
the environment of `requirements/vllm-gemma4.txt`. The runners take the names of the report-pair sets; those of GREEN, RadMatch and
GEMA-Score take the model folder as `--model`, and CheXbert's weights (section 6) are read from RadEval's own cache folder,
`~/.cache/chexbert` or `$XDG_CACHE_HOME/chexbert`, where `scripts/setup_radeval.sh` puts them; `mk_readout.py` turns their outputs into
one score per pair. All commands: [PIPELINE.md](PIPELINE.md), stage S9.

| Unit | Runner | Package and model | Environment | Engine and decoding | Output read |
|---|---|---|---|---|---|
| GREEN | `run_green.py` | `green_score` 0.0.13 (the authors' GitHub repository, commit `2956704`), `StanfordAIMI/GREEN-RadLlama2-7b` | green-0.0.13 (torch 2.5.1, transformers 4.40.0, numpy 1.26.4) | the package's own call `GREEN(model)(refs, hyps)` and defaults: each report cut to its first 300 words, float16, batch 8, greedy, at most 2,048 tokens for prompt and reply together (`max_length=2048`); one visible GPU (with more, the package expects a distributed launch) | errors listed as significant plus errors listed as insignificant; significant errors alone; the GREEN score. On RaTE-Eval Task 2, 4 of 370 replies have no list of significant errors (counted as no errors) and 72 have no list of matched findings, for which the package gives the score 0, the worst. Every reply on the other sets has both lists |
| RADM | `run_radmatch.py` | `radmatch` 0.3.9 (PyPI), `google/gemma-4-31B-it` as extractor and judge | radeval (`run_radmatch.py` itself); radmatch-0.3.9 (the package); vllm-gemma4 (server, vLLM 0.19.1) | `radmatch run_all --fewshot chest-xr --workers 64 --retry-passes 3` (the edited pairs: 192 workers), temperature 0; server as in the authors' README: `--quantization fp8 --kv-cache-dtype fp8 --max-model-len 65536 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'`; RadPref with `--indications` (age, sex and indication of each case), the other sets without | `aER` (all errors); `sER` (significant errors) as a further reading |
| GEMA | `run_gema_vllm.py` | `Gemascore/GEMA-Score-distilled`, subfolder `GEMA-Score-distilled-Xray-llama` | vllm-gemma4 (vLLM 0.19.1) | `run_gema_vllm.py --model DIR --gema-root DIR "mfcard <set> t0"`: the request of the model card in the template of the authors' Modelfile, float16, max-model-len 16384; temperature 0, top-p 1, at most 8,192 new tokens, as the GEMA-Score paper states for its LLM-based agents (writing stops early only after the score that is read) | the first `weighted_final_score` of the reply (`gema_first.py`) |
| CHEXBERT | `run_chexbert.py` | RadEval at commit `d412dc2` (12 August 2026), class `F1CheXbert` | radeval-d412dc2 (scikit-learn 1.10.0, torch 2.9.1, transformers 5.27.1) | CPU, defaults | accuracy over the five main conditions, per report |

The edited report pairs (`bench_cc3_c<k>.jsonl`) repeat each reference many times, and RadMatch extracts the findings of a report from its text
alone. In the third and fourth chunk, the findings that had already been extracted from an identical reference were therefore copied
(`seed_findings.py`); every candidate was extracted.

GEMA-Score's authors describe the call of this model in several places that differ, and no variant reproduces their values.
`gema_prompts.py` contains all of them: `card` (model card), `script` (`Distilled_Model.py` of the repository, commit `be3f9f2`;
repetition penalty 1.2), `chat` (the script's request in the tokenizer's chat template), `mfcard` and `mfscript` (both requests in the
template of the Modelfile), and `readme` (the README's short request; 1,024 new tokens; no reply contained a score). The seed argument
of `run_gema_vllm.py` is 0, 1 or 2 (sampled as stored with the model: temperature 0.6, top-p 0.9, at most 2,048 new tokens) or `t0`.
With `--auto` it compares the `t0` runs of `card`, `chat`, `mfcard`, `mfscript` and `script` on `radevalx100` with the published
RadEvalX values (0.45 against all errors, 0.414 against significant errors; it reads the radiologists' counts, so run
`m_official_items.py` of stage S10 first) and runs the closest call on `dev924` and the five secondary sets, unless its distance
exceeds that of the best sampled call (0.281, written in the script) by more than 0.01; then nothing is run. `run_gema.py` is the same
with Hugging Face `generate`, one pair at a time (environment `hf`). `gema_calls.py` compares all calls (online Appendix D.2), from the
runs on `radevalx100` and `dev924`; it also needs `m_official_items.py`.

### 3.2 Notes

Outputs as run: `private/B/<NAME>/<set>.raw.jsonl` (base sets: `dev924`); the four evaluators of section 3.1: `private/B_official/<NAME>/`
(paths and loader in `pairs.py`). Every row of the paper is read from the output of its runner. RadEval setup: `scripts/setup_radeval.sh` (NLTK punkt and
punkt_tab, stanza and metric resources); `radeval_compat.py` replaces a function that RadEval 2.2.1 imports from scikit-learn, because
under scikit-learn 1.9 the CheXbert metric stops with an error. With this replacement the metric runs, but its value does not depend on
the candidate report. Do not use it for CheXbert; use section 3.1. The other eight metrics do not call the function.

**RadGraph import.** With the packages of `requirements/radeval.txt`, `import radeval.metrics.radgraph` works without a patch
(checked in the as-run environment). If it fails with `ModuleNotFoundError` in another installation, a dependency of the
vendored RadGraph code is missing: install the exact pins of `requirements/radeval.txt`, not `radeval` alone.
`radeval_compat.apply()`, which `b2_radeval.py` calls before scoring, also registers `RadEval` as an alias of the `radeval`
module.

**Not pinned.** `requirements/vllm.txt` pins only vLLM 0.17.1, not the full as-run environment.

## 4. Manifests and batch composition

Batched inference is not bitwise invariant: a judge's output on a pair can change with the other pairs of its batch. To reproduce the
reported outputs exactly, run each unit on the manifest that the path in the settings file names: `dev924` (the 924 pairs of
the three main benchmarks), `bench_<set>` (one secondary set), or the combined `cmp_all6` (dev924 followed by the five secondary-set manifests in the order
of `src/08_comparators/mk_cmp_all6.py`). The item-level checks use `bench_cc3.jsonl`, its chunks `bench_cc3_c<k>.jsonl` (the slow
units, split to shorten the jobs; their batches differ from those of the whole file, so run the chunks) or the subsample
`bench_cc3sub.jsonl` (CRIMSON), at the paths of `configs/cc3_w05.json`; ReEvalMed uses `bench_reevalmed.jsonl`
(`p_reevalmed_declare.py` writes the paths).

## 5. MDEV judges

The MDEV panel and the blind judge use the settings above (G31 through `llm_infer_hf.py` in two shards, Q32 and gpt-oss-120b
reasoning low through `llm_infer.py`, the untuned 4B through `tau_infer.py`) on `private/JUN2/mdev/judge_mdev.jsonl` (the
untuned 4B and the teacher on `judge_mdev_pairs.jsonl`), with the output names of `src/03_mdev/r_names.py`; commands in
[PIPELINE.md](PIPELINE.md), stage S6. The number of GPUs of Q32's MDEV run is not recorded; the command there shows `--tp 1`. The
teacher's MDEV runs: `scripts/mdev_teacher.sh`.

## 6. Model versions

The models were local copies. This is the commit of the Hugging Face Hub, where the copy or the settings of the MDEV judges record it:

| Model | Commit |
|---|---|
| `Qwen/Qwen3.5-4B` (base of JUN) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| `Qwen/Qwen3.8-27B-FP8` (teacher) | `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` |
| `google/gemma-4-31B-it` (judge; RadMatch) | `842da3794eaa0b77d5f08bae87a17459d91ff475` |
| `google/gemma-4-26B-A4B-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| `openai/gpt-oss-120b` | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` |
| `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` |
| `lingshu-medical-mllm/Lingshu-32B` | `36b98277cacb60db86f34b75ce0540b1ea35183c` |
| `google/medgemma-1.5-4b-it` | `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b` |
| `StanfordAIMI/GREEN-RadLlama2-7b` | `832389d56bbd45a36bbd61dfa4f0be76e99f1dad` |
| `rajpurkarlab/medgemma-4b-it-crimson` (CRIMSON) | `02e8a99bb55fe427bab965222c0c60ee0e76b125` |
| `Gemascore/GEMA-Score-distilled` | `f9dae37c5d4093e44b103b5739e2f0b36cf179e8` |
| `chest2vec/chest2err` | `06de0a91b1bb8ee929808bf7012d1bea4d398d80` |
| `stanfordmimi/MedVAL-4B` | `39a1ae1584d9218886d1723337fbcaa7895c3920` |
| `StanfordAIMI/RRG_scorers` (weights of CheXbert) | `6646433b3ad83a10f6e141db76d0ece44312b236` |
| `bert-base-uncased` (tokenizer of CheXbert) | `86b5e0934494bd15c9632b12f734a8a67f723594` |

The other models that RadEval loaded, from the Hugging Face cache of the runs: `distilbert-base-uncased` `12040accade4`,
`distilroberta-base` `fb53ab880285`, `IAMJB/RadEvalModernBERT` `95c7f8b916f9`, `Angelakeke/RaTE-NER-Deberta` `66d4b8189374`,
`FremyCompany/BioLORD-2023-C` `4bb5abd13930`, `StanfordAIMI/SRR-BERT-Leaves-with-Statuses` `aaae29ea9fa9`,
`microsoft/BiomedVLP-CXR-BERT-general` `6172dbfa7c06`, `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` `e1354b7a3a09`.

Not recorded: Qwen3.6-27B-FP8, HuatuoGPT-3-27B, medgemma-27b-text-it, Llama-3.3-70B-Instruct-FP8-dynamic,
DeepSeek-R1-Distill-Qwen-32B, Qwen3.5-122B-A10B-FP8, Nemotron-3-Super-120B-A12B-FP8, Qwen3-8B, Qwen3-14B and
crepe-biomedbert.
