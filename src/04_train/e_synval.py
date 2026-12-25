#!/usr/bin/env python3
"""JUN2 synthetic-validation readout (CPU, private): JL2 generations on held-out MIMIC augmentation pairs (separate
patients) against their exact gold. Aggregates only: parse rate, count agreement (tau-b, exact), error-item precision /
recall by status, and count error by operator.
  e_synval.py --make-manifest --val VAL.jsonl --out MANIFEST.jsonl [--limit N]
  e_synval.py --tag NAME --val VAL.jsonl --raw RAW.jsonl [--limit N] [--policy P1]
--limit N: the first N rows of VAL; give the same VAL and N in both calls (as run: 1000).
Writes $JUN_WORK/results/JUN2/SV_<tag>.json. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
"""
import os, sys, json, re, argparse, collections, statistics
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK


def kendall_b(x, y):
    from scipy.stats import kendalltau
    return float(kendalltau(x, y).statistic)


def key(it):
    return (it['side'], it['sent'], it['status'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag'); ap.add_argument('--val', required=True); ap.add_argument('--raw'); ap.add_argument('--policy', default='P1')
    ap.add_argument('--make-manifest', action='store_true'); ap.add_argument('--out'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.val)]
    if a.limit: rows = rows[:a.limit]
    if a.make_manifest:
        out = []
        for r in rows:
            u = r['messages'][1]['content']
            out.append({'pair_uid': r['id'], 'jun_input': u, 'n_ref_sent': len(re.findall(r'^\[R\d+\]', u, re.M)),
                        'n_cand_sent': len(re.findall(r'^\[C\d+\]', u, re.M))})
        safeio.write_private(a.out, out); safeio.agg(step='synval', task='manifest', n=len(out)); return
    raw = {}
    for l in open(a.raw):
        r = json.loads(l); raw[r['pair_uid']] = r.get('gens') or []
    gold_s, pred_s, exact, st = [], [], 0, collections.Counter()
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    by_op = collections.defaultdict(list)
    for r in rows:
        u = r['messages'][1]['content']
        nr, nc = len(re.findall(r'^\[R\d+\]', u, re.M)), len(re.findall(r'^\[C\d+\]', u, re.M))
        gi, _ = J.parse_output(r['target'], nr, nc)
        gens = raw.get(r['id'])
        if not gens: st['missing'] += 1; pi = []
        else:
            pi, ps = J.parse_output(gens[0]['text'], nr, nc); st['bad_lines'] += ps['bad_lines']; st['lines'] += ps['lines']
            st['truncated'] += gens[0].get('finish_reason') == 'length'
        g, p = J.score(gi, a.policy)[0], J.score(pi, a.policy)[0]
        gold_s.append(g); pred_s.append(p); exact += abs(g - p) < 1e-9
        ge = collections.Counter(key(x) for x in gi if x['status'] != 'MATCH'); pe = collections.Counter(key(x) for x in pi if x['status'] != 'MATCH')
        for k in set(ge) | set(pe):
            m = min(ge[k], pe[k]); tp[k[2]] += m; fp[k[2]] += pe[k] - m; fn[k[2]] += ge[k] - m
        fam = sorted({re.sub(r'(lex|merge|omit|inject|bilat|lat|sev|zone|corpus|del|ins|swap|find|word|rand|both|cand)$', '', o) for o in r['ops']})
        for f in fam: by_op[f].append(abs(g - p))
    prf = {}
    for s in sorted(set(tp) | set(fp) | set(fn)):
        P = tp[s] / max(1, tp[s] + fp[s]); R = tp[s] / max(1, tp[s] + fn[s])
        prf[s] = {'precision': round(P, 4), 'recall': round(R, 4), 'f1': round(2 * P * R / max(1e-9, P + R), 4), 'gold': tp[s] + fn[s]}
    T = sum(tp.values()); Pn = T / max(1, T + sum(fp.values())); Rn = T / max(1, T + sum(fn.values()))
    res = {'tag': a.tag, 'n': len(rows), 'stats': dict(st), 'count_tau_b': kendall_b(pred_s, gold_s), 'exact_count': exact / len(rows),
           'mae': statistics.mean(abs(x - y) for x, y in zip(pred_s, gold_s)), 'gold_mean': statistics.mean(gold_s), 'pred_mean': statistics.mean(pred_s),
           'error_item_precision': Pn, 'error_item_recall': Rn, 'by_status': prf,
           'mae_by_op': {k: round(statistics.mean(v), 4) for k, v in sorted(by_op.items())}}
    safeio.write_agg(f'{WORK}/results/JUN2/SV_{a.tag}.json', res)
    safeio.agg(step='synval', task=a.tag, n=len(rows), tau=round(res['count_tau_b'], 4), exact=round(res['exact_count'], 3),
              prec=round(Pn, 3), rec=round(Rn, 3))


if __name__ == '__main__':
    main()
