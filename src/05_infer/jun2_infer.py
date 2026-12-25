#!/usr/bin/env python3
"""JUN2 vLLM runner: tau_infer.py plus --json-schema (vLLM structured outputs), --lora (a PEFT adapter served through vLLM
LoRA), and --shard i/n (deterministic manifest shard). Otherwise the same.
Generic local vLLM runner for frozen prompts. GPU stage only. Prints AGG counts only.
Reads a private manifest (JSONL: pair_uid plus the fields the templates use, e.g. reference, candidate) and frozen
prompt templates whose {field} placeholders (lower-case names) are filled from each row in one pass, so text
inserted from a row is never scanned again; writes raw generations to private JSONL files (mode 600).
One model load serves every --task (prompt_file|out_file|max_tokens). Each task resumes on its own:
a partial last line is dropped, and an output written with different settings is refused.

python jun2_infer.py --model PATH --manifest PAIRS.jsonl --system SYSTEM.txt \
   --task prompt_direct_v1.txt|OUT_direct.jsonl|8 --task prompt_enum_v1.txt|OUT_enum.jsonl|1024 ... \
   [--temperature 0] [--top-p 1] [--top-k -1] [--seed 0] [--n 1] [--tp 1] [--max-model-len 8192] [--max-num-seqs 64]
   [--gpu-mem 0.85] [--chat-kwargs '{"enable_thinking": false}'] [--engine-kwargs '{}'] [--logprobs 1] [--chunk 256]
Prompts longer than max-model-len - max_tokens are not truncated: such rows are written with gens=[] and
skipped_reason='too_long' (they count as abstentions). Prompts are passed as token IDs from the chat template
(add_special_tokens=False), so the template's BOS is not doubled.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1). In strict mode the manifest and every output
must sit under $JUN_WORK/{qual,public,private}, each output at least as restricted as the manifest.
"""
import os, re, sys, json, time, argparse, hashlib
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio  # noqa: E402
PH = re.compile(r'\{([a-z_]+)\}')
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def fill(tmpl, row): return PH.sub(lambda m: str(row[m.group(1)]), tmpl)
def resume(out, meta):
    done = set()
    if not os.path.exists(out): return done
    with open(out, 'rb') as f: data = f.read()
    good = 0
    for line in data.split(b'\n'):
        if not line.strip(): good += len(line) + 1; continue
        try: r = json.loads(line)
        except Exception: break                       # partial last line after a kill: drop it
        if r.get('meta') != meta:
            sys.exit(f'existing output {os.path.basename(out)} was written with different settings; use a new path')
        done.add(r['pair_uid']); good += len(line) + 1
    if good < len(data):
        with open(out, 'r+b') as f: f.truncate(min(good, len(data)))
    return done
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--system')
    ap.add_argument('--task', action='append', required=True, help='prompt_file|out_file|max_tokens')
    ap.add_argument('--temperature', type=float, default=0.0); ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--top-k', type=int, default=-1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=1)
    ap.add_argument('--tp', type=int, default=1); ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--max-num-seqs', type=int, default=64); ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--dtype', default='auto'); ap.add_argument('--chat-kwargs', default='{}')
    ap.add_argument('--engine-kwargs', default='{}'); ap.add_argument('--logprobs', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--presence-penalty', type=float, default=0.0); ap.add_argument('--min-p', type=float, default=0.0)
    ap.add_argument('--json-schema'); ap.add_argument('--regex', help='file holding a regular expression the whole output must match')
    ap.add_argument('--lora'); ap.add_argument('--max-lora-rank', type=int, default=64)
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--reverse', action='store_true')
    ap.add_argument('--token-logprobs', type=int, default=0, help='store the top-K alternatives at every generated position')
    ap.add_argument('--skip-glob', help='skip rows already written in other files matching this glob (re-read before each chunk)')
    a = ap.parse_args(); os.umask(0o077)
    safeio.require_private_runner()
    safeio.require_zones([a.manifest], [t.split('|')[1] for t in a.task])
    rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
    si, sn = map(int, a.shard.split('/')); rows = [r for i, r in enumerate(rows) if i % sn == si]
    if a.reverse: rows = rows[::-1]
    schema = json.load(open(a.json_schema)) if a.json_schema else None
    regex = open(a.regex).read().strip() if a.regex else None
    system = open(a.system).read() if a.system else None
    ck = json.loads(a.chat_kwargs); ek = json.loads(a.engine_kwargs)
    tasks = []
    for t in a.task:
        prompt, out, mt = t.split('|')
        tmpl = open(prompt).read()
        fields = sorted(set(PH.findall(tmpl)))
        if not fields: sys.exit(f'template {os.path.basename(prompt)} has no {{field}} placeholder')
        missing = sorted({k for k in fields for r in rows if k not in r})
        if missing: sys.exit('manifest rows lack template fields: ' + ','.join(missing))
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        meta = {'model': a.model, 'prompt_sha256': sha(prompt), 'system_sha256': sha(a.system) if a.system else None,
                'manifest_sha256': sha(a.manifest), 'temperature': a.temperature, 'top_p': a.top_p, 'top_k': a.top_k, 'seed': a.seed,
                'n': a.n, 'max_tokens': int(mt), 'chat_kwargs': ck, 'engine_kwargs': ek, 'max_model_len': a.max_model_len,
                'max_num_seqs': a.max_num_seqs, 'logprobs': a.logprobs, 'add_special_tokens': False,
                'presence_penalty': a.presence_penalty, 'min_p': a.min_p, 'shard': a.shard,
                'json_schema_sha256': sha(a.json_schema) if a.json_schema else None, 'regex_sha256': sha(a.regex) if a.regex else None,
                'lora': a.lora, 'token_logprobs': a.token_logprobs,
                'lora_sha256': sha(os.path.join(a.lora, 'adapter_model.safetensors')) if a.lora else None}
        done = resume(out, meta)
        todo = [r for r in rows if r['pair_uid'] not in done]
        print(f'AGG task={os.path.basename(out)} manifest_rows={len(rows)} already_done={len(done)} todo={len(todo)}', flush=True)
        tasks.append((tmpl, out, int(mt), meta, todo))
    if not any(t[4] for t in tasks): return
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, seed=a.seed,
              gpu_memory_utilization=a.gpu_mem, dtype=a.dtype, max_num_seqs=a.max_num_seqs,
              **({'enable_lora': True, 'max_lora_rank': a.max_lora_rank, 'max_loras': 1} if a.lora else {}), **ek)
    lreq = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest('jun2', 1, a.lora)
    tok = llm.get_tokenizer()
    for tmpl, out, mt, meta, todo in tasks:
        if not todo: continue
        sp = SamplingParams(temperature=a.temperature, top_p=a.top_p, max_tokens=mt, seed=a.seed, n=a.n,
                            logprobs=(max(a.logprobs, a.token_logprobs) if (a.logprobs >= 0 or a.token_logprobs) else None), presence_penalty=a.presence_penalty, min_p=a.min_p,
                            **({'top_k': a.top_k} if a.top_k > 0 else {}),
                            **({'structured_outputs': __import__('vllm.sampling_params', fromlist=['StructuredOutputsParams']).StructuredOutputsParams(json=schema)} if schema else {}),
                            **({'structured_outputs': __import__('vllm.sampling_params', fromlist=['StructuredOutputsParams']).StructuredOutputsParams(regex=regex)} if regex else {}))
        t0 = time.time(); n_out = n_trunc = ptok = ctok = 0
        with open(out, 'a') as f:
            for i in range(0, len(todo), a.chunk):
                batch = todo[i:i + a.chunk]; prompts = []; keep = []
                if a.skip_glob:
                    import glob as _g
                    other = set()
                    for fp in _g.glob(a.skip_glob):
                        if os.path.abspath(fp) == os.path.abspath(out): continue
                        for ln in open(fp, 'rb'):
                            try: other.add(json.loads(ln)['pair_uid'])
                            except Exception: pass
                    batch = [r for r in batch if r['pair_uid'] not in other]
                    if not batch: continue
                for r in batch:
                    msgs = ([{'role': 'system', 'content': system}] if system else []) + \
                           [{'role': 'user', 'content': fill(tmpl, r)}]
                    ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ck)
                    ids = tok(ptxt, add_special_tokens=False)['input_ids']
                    if len(ids) + mt > a.max_model_len:
                        f.write(json.dumps({'pair_uid': r['pair_uid'], 'gens': [], 'skipped_reason': 'too_long', 'meta': meta}) + '\n')
                        n_out += 1; continue
                    prompts.append({'prompt_token_ids': list(ids)}); keep.append(r)
                outs = llm.generate(prompts, sp, use_tqdm=False, lora_request=lreq) if prompts else []
                for r, o in zip(keep, outs):
                    gens = []
                    for c in o.outputs:
                        g = {'text': c.text, 'finish_reason': c.finish_reason, 'n_tokens': len(c.token_ids),
                             'cum_logprob': getattr(c, 'cumulative_logprob', None)}
                        if a.token_logprobs and c.logprobs:
                            toks = []
                            for pos, tid in enumerate(c.token_ids):
                                d = c.logprobs[pos] if pos < len(c.logprobs) else {}
                                ch = d.get(tid)
                                alts = sorted([[v.decoded_token, v.logprob] for v in d.values()], key=lambda x: -x[1])[:a.token_logprobs]
                                toks.append([ch.decoded_token if ch is not None else None, alts])
                            g['tokens'] = toks
                        try:
                            first = c.logprobs[0] if c.logprobs else None
                            if first:
                                g['first_token_top'] = sorted([[v.decoded_token, v.logprob] for v in first.values()], key=lambda x: -x[1])[:a.logprobs]
                        except Exception:
                            pass
                        gens.append(g)
                    n_trunc += sum(1 for g in gens if g['finish_reason'] == 'length')
                    ptok += len(o.prompt_token_ids); ctok += sum(g['n_tokens'] for g in gens)
                    f.write(json.dumps({'pair_uid': r['pair_uid'], 'n_prompt_tokens': len(o.prompt_token_ids), 'gens': gens, 'meta': meta}) + '\n')
                    n_out += 1
                f.flush()
                print(f'AGG task={os.path.basename(out)} written={n_out}/{len(todo)} truncated={n_trunc} elapsed_s={time.time()-t0:.0f}', flush=True)
        os.chmod(out, 0o600)
        print(f'AGG task={os.path.basename(out)} phase=done written={n_out} truncated={n_trunc} prompt_tokens={ptok} completion_tokens={ctok} seconds={time.time()-t0:.0f}', flush=True)
if __name__ == '__main__': main()
