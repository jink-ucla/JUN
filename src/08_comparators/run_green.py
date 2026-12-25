#!/usr/bin/env python3
"""GREEN 0.0.13 as its authors release it (green_score, GitHub commit 2956704): GREEN(model)(refs, hyps). Batch size, precision, prompt and
decoding are the package's own. The errors are counted in the generated text with the package's parse_error_counts, as its
inference/run_compare_to_rexval.py does: the errors listed as significant and those listed as insignificant, per category (a) to (f).
  run_green.py --model DIR --sets dev924 rateeval_t1 rateeval_t2 radpref radjudge refisco_v0 [--limit N --tag smoke]
DIR: StanfordAIMI/GREEN-RadLlama2-7b. Environment: requirements/green-0.0.13.txt, one GPU.
Output: $JUN_WORK/private/B_official/GREEN/<set>.official.jsonl {pair_uid, result {score, n_sig, n_insig, n_total, sig, insig, ...}, green_analysis,
meta}; a stopped run continues from <file>.part. Prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when
JUN_STRICT=1)."""
import os, sys, time, json, argparse, tempfile
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--tag', default='official'); a = ap.parse_args()
    safeio.require_private_runner(); os.umask(0o077); os.makedirs(f'{Q.OUT}/work', mode=0o700, exist_ok=True)
    import torch, transformers, importlib.metadata as im
    from green_score import GREEN
    with tempfile.TemporaryDirectory(dir=f'{Q.OUT}/work') as tmp:
        g = GREEN(a.model, output_dir=tmp, compute_summary_stats=False)
        meta = {'package': 'green_score ' + im.version('green_score'), 'torch': torch.__version__, 'transformers': transformers.__version__,
                'batch_size': g.batch_size, 'max_length': g.max_length, 'dtype': str(next(g.model.parameters()).dtype), 'gpu': torch.cuda.get_device_name(0)}
        for s in a.sets:
            out = f'{Q.OUT}/GREEN/{s}.{a.tag}.jsonl'; part = out + '.part'
            if os.path.exists(out): safeio.agg(step='run_green', dataset=s, status='kept'); continue
            ps = Q.load(s)
            if a.limit: ps = ps[:a.limit]
            done = Q.rows(part) if os.path.exists(part) else []
            t = time.time(); n = len(done); assert n % 8 == 0 or n == len(ps); assert [r['pair_uid'] for r in done] == [p[0] for p in ps[:n]]
            with Q.append(part) as f:
                for i in range(n, len(ps), 80):                      # ten of the package's batches of 8 at a time, only to save progress
                    ch = ps[i:i + 80]
                    _, _, scores, _, df = g([p[1] for p in ch], [p[2] for p in ch])
                    assert len(df) == len(ch) and list(df['reference']) == [p[1] for p in ch]
                    for (u, _, _), sc, tx in zip(ch, scores, df['green_analysis']):
                        (ns, sig), (ni, ins), (m, _) = (g.parse_error_counts(tx, g.categories[k]) for k in (0, 1, 2))
                        f.write(json.dumps({'pair_uid': u, 'result': {
                            'score': None if sc is None else float(sc), 'n_sig': int(ns), 'n_insig': int(ni), 'n_total': int(ns + ni), 'sig': sig, 'insig': ins, 'matched': int(m),
                            'has_sig_block': '[Clinically Significant Errors]' in tx, 'has_insig_block': '[Clinically Insignificant Errors]' in tx,
                            'has_matched_block': '[Matched Findings]' in tx}, 'green_analysis': tx}, ensure_ascii=False) + '\n')
                    f.flush(); safeio.agg(step='run_green', dataset=s, done=i + len(ch), n=len(ps), seconds=round(time.time() - t))
            rs = Q.rows(part)
            for r in rs: r['meta'] = meta
            Q.write_rows(out, rs); os.remove(part)
            safeio.agg(step='run_green', dataset=s, n=len(rs), no_sig_block=sum(not r['result']['has_sig_block'] for r in rs), no_matched_block=sum(not r['result']['has_matched_block'] for r in rs))


if __name__ == '__main__': main()
