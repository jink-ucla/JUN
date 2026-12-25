#!/usr/bin/env python3
"""Agreement of GEMA-Score's released 8B model for every documented way of calling it (online Appendix D.2 of the article). CPU; aggregates only.
First weighted final score of a reply (gema_first.py); a reply without one takes the no-error value 1.0. The score is negated: higher = more errors. Pooled
Kendall tau_b with the radiologists' counts on the three main benchmarks.
Runs: s0, s1, s2 = sampled with the settings stored with the model (temperature 0.6, top-p 0.9), three seeds, and their mean; t0 = temperature 0;
hf_t0 = the chosen call at temperature 0 with Hugging Face generate (run_gema.py, whole or in parts, RadEvalX only).
  gema_calls.py      reads $JUN_WORK/private/B_official/GEMA/*.vllm.read.jsonl, writes $JUN_WORK/results/JUN2/gema_calls.json
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, re, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
import safeio, pairs as Q  # noqa: E402
TARGET = {'rexval200': ('y_total', 'y_sig'), 'radevalx100': ('y_total', 'y_sig'), 'expert624': ('y_sig',)}
TAIL = '.vllm.read.jsonl'


def main():
    safeio.require_private_runner(); G = f'{Q.OUT}/GEMA/'; IT = {r['pair_uid']: r for r in Q.rows(f'{Q.P}/JUN2/official_items.jsonl')}; names = set(os.listdir(G)); out = {}
    first = lambda f: {r['pair_uid']: (r['result'] or {}).get('first') for r in Q.rows(G + f)}

    def tau(rows, ks, t):                                                 # None: undefined, because no reply of this call holds a score
        v = float(kendalltau([-(1.0 if rows[k] is None else rows[k]) for k in ks], [IT[k][t] for k in ks]).statistic)
        return round(v, 6) if v == v else None

    for f in sorted(x for x in names if x.endswith(TAIL)):
        unit, call, seed = f.split('.')[:3]
        if unit not in ('dev924', 'radevalx100'): continue
        rows = first(f)
        for s, targets in TARGET.items():
            ks = [k for k in rows if IT[k]['dataset'] == s]
            if not ks or (unit == 'dev924' and f'{s}.{call}.{seed}{TAIL}' in names): continue
            o = out.setdefault(s, {}).setdefault(call, {})
            for t in targets: o.setdefault(t, {})[seed] = tau(rows, ks, t)
            o.setdefault('no_score', {})[seed] = sum(rows[k] is None for k in ks); o['n'] = len(ks)
    hf = sorted(f for f in names if re.fullmatch(r'radevalx100\.mfcard\.t0(\.p\d+of\d+)?\.read\.jsonl', f))
    if hf:
        rows = dict(kv for f in hf for kv in first(f).items()); assert len(rows) == 100, 'the Hugging Face run does not cover the 100 pairs'
        for t in TARGET['radevalx100']: out['radevalx100']['mfcard'][t]['hf_t0'] = tau(rows, sorted(rows), t)
    for s, calls in out.items():
        for c, o in calls.items():
            for t in TARGET[s]:
                x = [v for q, v in o.get(t, {}).items() if q.startswith('s')]
                if len(x) > 1 and None not in x: o[t]['mean'] = round(sum(x) / len(x), 6)
                safeio.agg(step='gema_calls', dataset=s, variant=c, target=t, **{k: v if v is None else round(v, 3) for k, v in o.get(t, {}).items()})
    safeio.write_agg(os.path.join(_paths.RES, 'JUN2', 'gema_calls.json'), out)


if __name__ == '__main__': main()
