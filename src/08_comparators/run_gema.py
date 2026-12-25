#!/usr/bin/env python3
"""The calls of run_gema_vllm.py with Hugging Face generate, one report pair at a time as in the authors' script (float16): the check of how much the inference engine
changes the result (article, online Appendix D.2: RadEvalX, call mfcard at temperature 0).
  run_gema.py --model DIR --gema-root DIR --variant mfcard --set radevalx100 --seed t0 [--part i/n] [--limit N]
SEED 0, 1, ...: the settings stored with the model (sampling, temperature 0.6, top-p 0.9), at most 2,048 new tokens (readme: 1,024); every pair has its own
seed, so that parts and restarts give the same reply. SEED t0: temperature 0, at most 8,192 new tokens. 'script': repetition penalty 1.2.
Environment: transformers and torch with one GPU (the article's check ran in the environment of requirements/hf.txt). Output:
$JUN_WORK/private/B_official/GEMA/<set>.<variant>.<s0|t0>[.p<i>of<n>].jsonl; a stopped run continues from <file>.part; then gema_first.py.
Prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, time, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q, gema_prompts as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--gema-root', required=True); ap.add_argument('--variant', required=True, choices=G.VARIANTS)
    ap.add_argument('--set', required=True); ap.add_argument('--seed', default='0'); ap.add_argument('--part', default='0/1'); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    safeio.require_private_runner(); os.umask(0o077); T0 = a.seed == 't0'; seed = 0 if T0 else int(a.seed); v = a.variant
    i, n = map(int, a.part.split('/')); ps = Q.load(a.set); ps = ps[:a.limit] if a.limit else ps; mine = list(enumerate(ps))[i::n]
    out = f'{Q.OUT}/GEMA/{a.set}.{v}.' + ('t0' if T0 else f's{seed}') + (f'.p{i}of{n}' if n > 1 else '') + ('.smoke' if a.limit else '') + '.jsonl'; part = out + '.part'
    if os.path.exists(out): safeio.agg(step='run_gema_hf', dataset=a.set, variant=v, status='kept'); return
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    calls = G.Calls(a.gema_root); tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map={'': 0}).eval()
    gen = dict(max_new_tokens=1024 if v == 'readme' else 2048, **({'repetition_penalty': 1.2} if v == 'script' else {}))
    if T0: gen.update(max_new_tokens=8192, do_sample=False, temperature=None, top_p=None)
    meta = {'variant': v, 'seed': seed, 'transformers': transformers.__version__, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
            'generation': dict({k: getattr(model.generation_config, k) for k in ('do_sample', 'temperature', 'top_p')}, **gen)}
    done = {r['pair_uid'] for r in Q.rows(part)} if os.path.exists(part) else set(); t = time.time()
    with Q.append(part) as f:
        for j, (k, (u, ref, cand)) in enumerate(mine):
            if u in done: continue
            torch.manual_seed(1_000_003 * seed + k); ids = torch.tensor([G.token_ids(tok, v, calls.prompt(v, ref, cand))], device=model.device)
            with torch.inference_mode(): y = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **gen, pad_token_id=tok.pad_token_id)
            reply = tok.decode(y[0][ids.shape[1]:], skip_special_tokens=True); r, strict = calls.read(tok.decode(y[0], skip_special_tokens=True)); m = G.LAST.findall(reply)
            f.write(json.dumps({'pair_uid': u, 'result': {'score': strict, 'loose': float(m[-1]) if m else None}, 'parsed': r, 'reply': reply, 'new_tokens': int(y.shape[1] - ids.shape[1]), 'meta': meta}, ensure_ascii=False) + '\n'); f.flush()
            if j % 20 == 0: safeio.agg(step='run_gema_hf', dataset=a.set, variant=v, done=j + 1, n=len(mine), seconds=round(time.time() - t))
    order = {p[0]: k for k, p in mine}; rs = sorted(Q.rows(part), key=lambda r: order[r['pair_uid']]); assert len(rs) == len(mine)
    Q.write_rows(out, rs); os.remove(part); safeio.agg(step='run_gema_hf', dataset=a.set, variant=v, n=len(rs), strict=sum(r['result']['score'] is not None for r in rs), loose=sum(r['result']['loose'] is not None for r in rs))


if __name__ == '__main__': main()
