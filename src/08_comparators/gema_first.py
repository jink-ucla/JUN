#!/usr/bin/env python3
"""Reads the stored GEMA-Score replies without the model. 'first' = the first weighted_final_score of the reply, as in the authors' script, which searches from the
start of the text and stops at the first closed object: the score that the article reads. 'last' = the last one written; 'counts_sum' = the sum of the eight error
counts written before the first score; 'strict' = what the authors' own parser returned.
  gema_first.py FILE ...     (names in $JUN_WORK/private/B_official/GEMA/; no name: every <file>.jsonl there)
Writes <file>.read.jsonl next to each file. Prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, re
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q  # noqa: E402
from gema_prompts import FIRST  # noqa: E402
COUNT = re.compile(r'(entity_name|location|severity|uncertainty) (false_prediction|omission)\\?"\s*:\s*\\?"?(\d+)')


def main():
    safeio.require_private_runner(); os.umask(0o077); D = f'{Q.OUT}/GEMA'
    for f in sys.argv[1:] or sorted(x for x in os.listdir(D) if x.endswith('.jsonl') and not x.endswith('.read.jsonl')):
        p = f'{D}/{f}'; q = p[:-len('.jsonl')] + '.read.jsonl'; rs = []
        for r in Q.rows(p):
            m = FIRST.findall(r['reply']); head = r['reply'][:FIRST.search(r['reply']).end()] if m else ''; c = {}
            for a, b, n in COUNT.findall(head): c.setdefault(f'{a} {b}', int(n))
            rs.append({'pair_uid': r['pair_uid'], 'result': {'first': float(m[0]) if m else None, 'last': float(m[-1]) if m else None, 'counts_sum': sum(c.values()) if len(c) == 8 else None, 'strict': r['result']['score']}})
        if os.path.exists(q): os.remove(q)                                                  # derived file of this script only
        Q.write_rows(q, rs); s, v, k = (f.split('.') + ['', ''])[:3]
        safeio.agg(step='gema_first', dataset=s, variant=f'{v}.{k}', n=len(rs), with_score=sum(r['result']['first'] is not None for r in rs), strict=sum(r['result']['strict'] is not None for r in rs))


if __name__ == '__main__': main()
