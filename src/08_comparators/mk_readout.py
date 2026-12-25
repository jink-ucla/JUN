#!/usr/bin/env python3
"""Raw outputs of GREEN, RadMatch, GEMA-Score, CheXbert and CRIMSON -> one score per pair for the statistics (configs/spec_w05.json reads $JUN_WORK/private/B_official/readout/).
  mk_readout.py [green] [radmatch] [gema:VARIANT:SEED] [chexbert] [crimson] [--sets SET ...]
  green      count = errors listed as significant or insignificant, count_sig = significant ones, score = the GREEN score; categories = the errors per
             category (a) to (f), significant and insignificant (error profile, k_profile2.py)
  radmatch   count = aER = every error (on RadPref from the run with the case contexts), sER = errors on significant findings
  gema       score = the first weighted_final_score of the reply (gema_first.py); the article uses gema:mfcard:t0
  chexbert   accuracy over the five main conditions and over all fourteen
  crimson    no new run: severity-weighted and plain error counts from the outputs of b2b_crimson_v2.py, summed as in the authors' evaluate_reports.py
The edited-report checks read RadMatch from: mk_readout.py radmatch --sets cc3_c0 cc3_c1 cc3_c2 cc3_c3
Private in, private out; prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q  # noqa: E402
CRIMSON_KEYS = ('false_findings', 'missing_findings', 'attribute_errors')


def green(s):
    o = []
    for r in Q.rows(f'{Q.OUT}/GREEN/{s}.official.jsonl'):
        x = r['result']; cat = {f'cat_{c}': float(x['sig'][i] + x['insig'][i]) for i, c in enumerate('abcdef')}; assert sum(cat.values()) == x['n_total'], 'categories do not sum to the count'
        o.append({'pair_uid': r['pair_uid'], 'result': {'count': x['n_total'], 'count_sig': x['n_sig'], 'count_total': x['n_total'], 'score': x['score'], 'categories': cat}, 'meta': {'runner': 'run_green'}})
    return 'GREEN', o


def radmatch(s):
    o = []
    for r in Q.rows(f"{Q.OUT}/RADM/{'radpref_context' if s == 'radpref' else s}.official.jsonl"):
        x = r['result']; o.append({'pair_uid': r['pair_uid'], 'result': None if x is None else {'count': x['aER'], 'aER': x['aER'], 'sER': x['sER']}})
    return 'RADM', o


def gema(s, variant, seed):
    g = f'{variant}.{seed}.vllm.read.jsonl'                                       # dev924 is read last: the run on all three benchmarks replaces runs on one of them
    parts = [s] if s != 'dev924' else [x for x in Q.PRIMARY + ('dev924',) if os.path.exists(f'{Q.OUT}/GEMA/{x}.{g}')]
    f = {}
    for x in parts:
        for r in Q.rows(f'{Q.OUT}/GEMA/{x}.{g}'): f[r['pair_uid']] = r['result']['first']
    return 'GEMA', [{'pair_uid': u, 'result': None if f[u] is None else {'score': f[u]}} for u, _, _ in Q.load(s)]


def chexbert(s): return 'CHEXBERT', [{'pair_uid': r['pair_uid'], 'result': r['result']} for r in Q.rows(f'{Q.OUT}/CHEXBERT/{s}.d412dc2.jsonl')]


def crimson(s):
    o = []
    for r in Q.rows(f'{Q.P}/B2b/CRIMSON/{s}.v2.raw.jsonl'):
        w, c = ((r.get('result') or {}).get(k) or None for k in ('weighted_error_counts', 'error_counts'))
        o.append({'pair_uid': r['pair_uid'], 'result': None if not w and not c else {'weighted': float(sum(w[x] for x in CRIMSON_KEYS)) if w else None, 'count': float(sum(c.get(x, 0) for x in CRIMSON_KEYS)) if c else None}})
    order = {x[0]: i for i, x in enumerate(Q.load(s))}; o.sort(key=lambda r: order[r['pair_uid']]); return 'CRIM', o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('what', nargs='+'); ap.add_argument('--sets', nargs='+', default=list(Q.SETS)); a = ap.parse_args()
    safeio.require_private_runner(); os.umask(0o077)
    for w in a.what:
        k, *opt = w.split(':'); fn = {'green': green, 'radmatch': radmatch, 'gema': gema, 'chexbert': chexbert, 'crimson': crimson}[k]
        for s in a.sets:
            name, o = fn(s, *opt); p = f'{Q.OUT}/readout/{name}.{s}.jsonl'; assert [r['pair_uid'] for r in o] == [x[0] for x in Q.load(s)], 'pairs differ from the manifest'
            if os.path.exists(p): os.remove(p)                                             # derived file of this script only
            Q.write_rows(p, o); safeio.agg(step='mk_readout', system=name, dataset=s, n=len(o), scored=sum(r['result'] is not None for r in o))


if __name__ == '__main__': main()
