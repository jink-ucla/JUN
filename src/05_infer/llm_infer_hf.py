#!/usr/bin/env python3
"""Hugging Face transformers twin of llm_infer.py, for models the pinned vLLM 0.17.1 cannot load
(e.g. Gemma 4). Same arguments for the shared options, same output rows (pair_uid, n_prompt_tokens, gens[text,
finish_reason, n_tokens, first_token_top], meta) and the same resume rule, so e_eval.py reads its outputs unchanged.
Greedy decoding only (temperature 0); batches of --batch prompts, left-padded, sorted by length; a batch that runs
out of GPU memory is split in half and retried. meta records engine=transformers, so its outputs never mix with
vLLM outputs. GPU stage only; prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).

python llm_infer_hf.py --model PATH --manifest PAIRS.jsonl --system SYSTEM.txt \
   --task prompt_direct_v1.txt|OUT_direct.jsonl|8 --task prompt_enum_v1.txt|OUT_enum.jsonl|1024 \
   [--max-model-len 8192] [--batch 16] [--chat-kwargs '{"enable_thinking": false}'] [--logprobs 1] [--seed 0]
   [--shard 0,1,2,3/6] [--max-mem-gib 36]
--shard keeps the manifest rows (sorted by pair_uid) whose index modulo n is in the listed set, so jobs on GPUs of
different speed can take unequal shares; each job writes its own output files. The model is spread over every
visible GPU (device_map auto); --max-mem-gib caps the weights placed on each GPU, leaving room for the cache.
"""
import os, re, sys, json, time, argparse, hashlib, gc as gc_mod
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
    ap.add_argument('--temperature', type=float, default=0.0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-model-len', type=int, default=8192); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--chat-kwargs', default='{}'); ap.add_argument('--logprobs', type=int, default=1)
    ap.add_argument('--shard', default='0/1', help='i[,j...]/n: keep rows whose index modulo n is listed')
    ap.add_argument('--max-mem-gib', type=float, help='weights placed on each visible GPU at most (GiB)')
    a = ap.parse_args(); os.umask(0o077)
    if a.temperature != 0: sys.exit('llm_infer_hf.py decodes greedily only (temperature 0)')
    safeio.require_private_runner()
    safeio.require_zones([a.manifest], [t.split('|')[1] for t in a.task])
    rows = sorted((json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()), key=lambda r: r['pair_uid'])
    keep, n_sh = a.shard.split('/'); keep = {int(x) for x in keep.split(',')}; n_sh = int(n_sh)
    rows = [r for i, r in enumerate(rows) if i % n_sh in keep]
    system = open(a.system).read() if a.system else None
    ck = json.loads(a.chat_kwargs)
    tasks = []
    for t in a.task:
        prompt, out, mt = t.split('|')
        tmpl = open(prompt).read()
        fields = sorted(set(PH.findall(tmpl)))
        if not fields: sys.exit(f'template {os.path.basename(prompt)} has no {{field}} placeholder')
        missing = sorted({k for k in fields for r in rows if k not in r})
        if missing: sys.exit('manifest rows lack template fields: ' + ','.join(missing))
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        meta = {'model': a.model, 'engine': 'transformers', 'prompt_sha256': sha(prompt),
                'system_sha256': sha(a.system) if a.system else None, 'manifest_sha256': sha(a.manifest),
                'temperature': 0.0, 'seed': a.seed, 'n': 1, 'max_tokens': int(mt), 'chat_kwargs': ck,
                'max_model_len': a.max_model_len, 'logprobs': a.logprobs, 'add_special_tokens': False, 'shard': a.shard}
        done = resume(out, meta)
        todo = [r for r in rows if r['pair_uid'] not in done]
        print(f'AGG task={os.path.basename(out)} manifest_rows={len(rows)} already_done={len(done)} todo={len(todo)}', flush=True)
        tasks.append((tmpl, out, int(mt), meta, todo))
    if not any(t[4] for t in tasks): return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, GenerationConfig
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'left'
    load = {'dtype': torch.bfloat16, 'device_map': 'auto'}
    if a.max_mem_gib: load['max_memory'] = {i: f'{a.max_mem_gib}GiB' for i in range(torch.cuda.device_count())}
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, **load)
    except (ValueError, KeyError):
        model = AutoModelForImageTextToText.from_pretrained(a.model, **load)
    if any(str(d) in ('cpu', 'disk') for d in getattr(model, 'hf_device_map', {}).values()):
        sys.exit('the model does not fit on the visible GPUs (some weights were placed on cpu or disk)')
    model.eval()
    gc = GenerationConfig.from_pretrained(a.model)
    eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    pad = tok.pad_token_id if tok.pad_token_id is not None else (gc.pad_token_id or 0)
    print(f'AGG phase=loaded n_eos={len(eos)} pad={pad} n_gpu={torch.cuda.device_count()} rows={len(rows)}', flush=True)

    def run(batch, mt):
        """Greedy generation for a list of (row, ids); returns one gens list per row, splitting on GPU OOM.
        First-token scores are kept only for short tasks (max_tokens <= 16, the direct-count prompts): generate keeps
        the full-vocabulary scores of every step, which for long outputs fills the GPU."""
        scores = a.logprobs > 0 and mt <= 16
        width = max(len(ids) for _, ids in batch)
        inp = torch.full((len(batch), width), pad, dtype=torch.long)
        att = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (_, ids) in enumerate(batch):
            inp[i, width - len(ids):] = torch.tensor(ids); att[i, width - len(ids):] = 1
        o = None
        try:
            with torch.inference_mode():
                o = model.generate(input_ids=inp.to(model.device), attention_mask=att.to(model.device), max_new_tokens=mt, do_sample=False,
                                   temperature=None, top_p=None, top_k=None, eos_token_id=eos, pad_token_id=pad,
                                   output_scores=scores, return_dict_in_generate=True)
        except torch.cuda.OutOfMemoryError:
            pass
        if o is None:                                  # outside the except block, so the failed batch's tensors are freed
            gc_mod.collect(); torch.cuda.empty_cache()
            if len(batch) == 1: sys.exit('one prompt does not fit in GPU memory')
            h = len(batch) // 2
            print(f'AGG phase=oom_split batch={len(batch)}', flush=True)
            return run(batch[:h], mt) + run(batch[h:], mt)
        res = []
        first = torch.log_softmax(o.scores[0].float(), dim=-1) if scores and o.scores else None
        for i in range(len(batch)):
            new = o.sequences[i, width:].tolist()
            stop = next((j for j, t in enumerate(new) if t in eos), None)
            body = new if stop is None else new[:stop]
            g = {'text': tok.decode(body, skip_special_tokens=True), 'finish_reason': 'length' if stop is None else 'stop',
                 'n_tokens': len(new) if stop is None else stop + 1, 'cum_logprob': None}
            if first is not None:
                lp, ix = first[i].topk(a.logprobs)
                g['first_token_top'] = [[tok.decode([int(t)]), float(v)] for v, t in zip(lp.tolist(), ix.tolist())]
            res.append([g])
        return res

    for tmpl, out, mt, meta, todo in tasks:
        if not todo: continue
        t0 = time.time(); n_out = n_trunc = ptok = ctok = 0
        prepared = []
        with open(out, 'a') as f:
            for r in todo:
                msgs = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': fill(tmpl, r)}]
                ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ck)
                ids = tok(ptxt, add_special_tokens=False)['input_ids']
                if len(ids) + mt > a.max_model_len:
                    f.write(json.dumps({'pair_uid': r['pair_uid'], 'gens': [], 'skipped_reason': 'too_long', 'meta': meta}) + '\n')
                    n_out += 1; continue
                prepared.append((r, ids))
            prepared.sort(key=lambda x: -len(x[1]))
            for i in range(0, len(prepared), a.batch):
                batch = prepared[i:i + a.batch]
                for (r, ids), gens in zip(batch, run(batch, mt)):
                    n_trunc += sum(1 for g in gens if g['finish_reason'] == 'length')
                    ptok += len(ids); ctok += sum(g['n_tokens'] for g in gens)
                    f.write(json.dumps({'pair_uid': r['pair_uid'], 'n_prompt_tokens': len(ids), 'gens': gens, 'meta': meta}) + '\n')
                    n_out += 1
                f.flush()
                print(f'AGG task={os.path.basename(out)} written={n_out}/{len(todo)} truncated={n_trunc} elapsed_s={time.time()-t0:.0f}', flush=True)
        os.chmod(out, 0o600)
        print(f'AGG task={os.path.basename(out)} phase=done written={n_out} truncated={n_trunc} prompt_tokens={ptok} completion_tokens={ctok} seconds={time.time()-t0:.0f}', flush=True)
if __name__ == '__main__': main()
