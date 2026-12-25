#!/usr/bin/env python3
"""GEMA-Score's distilled X-ray model (Gemascore/GEMA-Score-distilled, subfolder GEMA-Score-distilled-Xray-llama) in vLLM, for every call that its
authors document (gema_prompts.py), in float16 with max-model-len 16384.
SEED 0, 1 or 2: sampled with the settings stored with the model (temperature 0.6, top-p 0.9), at most 2,048 new tokens (readme: 1,024).
SEED t0: the decoding that the GEMA-Score paper states (AAAI 2026, Evaluation Settings): temperature 0, top-p 1, at most 8,192 new tokens. Only the first
score of a reply is read, so a reply is written to 2,048 tokens and continued, up to 8,192, only while it has no score yet; at temperature 0 this is the
same reply. The calls 'script' use the script's repetition penalty 1.2.
  run_gema_vllm.py --model DIR --gema-root DIR ["VARIANT SET SEED" ...] [--auto]
The article reads "mfcard <set> t0" on every set. It was chosen on RadEvalX as the t0 call that is closest to the published values (0.45 against all errors,
0.414 against significant errors); --auto repeats this choice: it compares the t0 runs on radevalx100 and runs the chosen call on every set, unless its
distance exceeds that of the best sampled call (0.281) by more than 0.01.
--gema-root: a checkout of github.com/Zhenxuan-Zhang/GEMA_score. Environment: requirements/vllm-gemma4.txt (vLLM 0.19.1), one GPU.
Output: $JUN_WORK/private/B_official/GEMA/<set>.<variant>.<s0|s1|s2|t0>.vllm.jsonl; then gema_first.py and mk_readout.py. Prints AGG counts only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, time, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q, gema_prompts as G  # noqa: E402
PUBLISHED, SAMPLED = (0.45, 0.414), 0.281                             # RadEvalX: all errors, significant errors; distance of the best sampled call (card)


def tau_b(x, y):
    n = len(x); sg = lambda a: (a > 0) - (a < 0); num = tx = ty = 0
    for i in range(n):
        for j in range(i): a, b = sg(x[i] - x[j]), sg(y[i] - y[j]); num += a * b; tx += a != 0; ty += b != 0
    return num / (tx * ty) ** 0.5


def choose():
    it = {r['pair_uid']: r for r in Q.rows(f'{Q.P}/JUN2/official_items.jsonl')}; best = {}
    for v in ('card', 'chat', 'mfcard', 'mfscript', 'script'):
        rs = Q.rows(f'{Q.OUT}/GEMA/radevalx100.{v}.t0.vllm.jsonl'); m = [G.FIRST.findall(r['reply']) for r in rs]; x = [-(float(k[0]) if k else 1.0) for k in m]
        a, b = (tau_b(x, [it[r['pair_uid']][t] for r in rs]) for t in ('y_total', 'y_sig')); best[v] = abs(a - PUBLISHED[0]) + abs(b - PUBLISHED[1])
        safeio.agg(step='gema_choice', variant=v, tau_total=round(a, 3), tau_sig=round(b, 3), distance=round(best[v], 3), no_score=sum(not k for k in m))
    v = min(best, key=best.get); ok = best[v] <= SAMPLED + 0.01
    safeio.agg(step='gema_choice', variant=v if ok else 'none', distance=round(best[v], 3), best_sampled=SAMPLED)
    return [[v, s, 't0'] for s in Q.SETS] if ok else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--gema-root', required=True); ap.add_argument('--auto', action='store_true')
    ap.add_argument('--gpu-mem', type=float, default=0.85); ap.add_argument('jobs', nargs='*', help='"VARIANT SET SEED"'); a = ap.parse_args()
    safeio.require_private_runner(); os.umask(0o077); todo, auto = [j.split() for j in a.jobs], a.auto; assert all(len(j) == 3 and j[0] in G.VARIANTS for j in todo), 'a job is "VARIANT SET SEED"'
    import vllm
    from vllm import LLM, SamplingParams
    calls = G.Calls(a.gema_root); llm = LLM(model=a.model, dtype='float16', max_model_len=16384, gpu_memory_utilization=a.gpu_mem, seed=0, generation_config='vllm'); tok = llm.get_tokenizer()
    while todo or auto:
        if not todo: todo, auto = choose(), False; continue
        v, s, seed = todo.pop(0); T0 = seed == 't0'; seed = 0 if T0 else int(seed)
        out = f'{Q.OUT}/GEMA/{s}.{v}.' + ('t0' if T0 else f's{seed}') + '.vllm.jsonl'
        if os.path.exists(out): safeio.agg(step='run_gema', dataset=s, variant=v, status='kept'); continue
        ps = Q.load(s); t = time.time(); mt = 8192 if T0 else 1024 if v == 'readme' else 2048
        reqs = [{'prompt_token_ids': G.token_ids(tok, v, calls.prompt(v, ref, cand))} for _, ref, cand in ps]
        sps = [SamplingParams(temperature=0.0 if T0 else 0.6, top_p=1.0 if T0 else 0.9, max_tokens=min(mt, 2048), seed=1_000_003 * seed + i, repetition_penalty=1.2 if v == 'script' else 1.0,
                              stop_token_ids=[128001, 128008, 128009]) for i in range(len(ps))]
        gen = [(o.outputs[0].text, list(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in llm.generate(reqs, sps, use_tqdm=False)]
        more = [i for i, (x, k, e) in enumerate(gen) if e == 'length' and len(k) < mt and not (G.FIRST.search(x) and G.FIRST.search(x).end() < len(x))]
        if more:
            for q in more: sps[q].max_tokens = mt - len(gen[q][1])
            for q, o in zip(more, llm.generate([{'prompt_token_ids': reqs[q]['prompt_token_ids'] + gen[q][1]} for q in more], [sps[q] for q in more], use_tqdm=False)):
                k = gen[q][1] + list(o.outputs[0].token_ids); gen[q] = (tok.decode(k, skip_special_tokens=True), k, o.outputs[0].finish_reason)
        rs = []
        for (u, _, _), rq, (reply, ids, fin) in zip(ps, reqs, gen):
            r, strict = calls.read(tok.decode(rq['prompt_token_ids'], skip_special_tokens=True) + reply); m = G.LAST.findall(reply)
            rs.append({'pair_uid': u, 'result': {'score': strict, 'loose': float(m[-1]) if m else None}, 'parsed': r, 'reply': reply, 'new_tokens': len(ids), 'finish': fin,
                       'meta': {'variant': v, 'seed': seed, 'engine': 'vllm ' + vllm.__version__, 'temperature': 0.0 if T0 else 0.6, 'top_p': 1.0 if T0 else 0.9, 'max_tokens': mt, 'continued': len(more)}})
        Q.write_rows(out, rs); lo = [r['result']['loose'] for r in rs if r['result']['loose'] is not None]
        safeio.agg(step='run_gema', dataset=s, variant=v, n=len(rs), strict=sum(r['result']['score'] is not None for r in rs), loose=len(lo), mean=round(sum(lo) / max(1, len(lo)), 3),
                   mean_tokens=round(sum(r['new_tokens'] for r in rs) / len(rs)), at_limit=sum(r['finish'] == 'length' for r in rs), continued=len(more), seconds=round(time.time() - t))


if __name__ == '__main__': main()
