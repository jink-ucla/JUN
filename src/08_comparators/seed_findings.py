#!/usr/bin/env python3
"""Findings of repeated references for RadMatch on the edited-report pairs. RadMatch extracts the findings of every report on its own, at temperature 0, from
the report text alone (same prompt for references and candidates). The edited-report pairs repeat the same references many times, so a REFERENCE that was
already extracted in one of the parts cc3_c0 ... cc3_c3 is not extracted again: its stored findings are copied under the new report name, and RadMatch then
skips the reports that already have findings. Candidates are always extracted (a candidate identical to its reference would otherwise get exactly the
reference's findings, which would favor RadMatch). In the article's runs this was done for cc3_c2 and cc3_c3.
  seed_findings.py cc3_c2 cc3_c3      (before run_radmatch.py on these units)
Prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q  # noqa: E402
UNITS = [f'cc3_c{i}' for i in range(4)]


def read(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None                       # not there, or still being written


def main():
    safeio.require_private_runner(); os.umask(0o077); T = {u: Q.load(u) for u in UNITS}; conf, cache = None, {}
    d_ = lambda u, side: f'{Q.OUT}/work/radm_{u}/out/radmatch_results/findings_{side}'
    for u in UNITS:
        for side, j in (('gt', 1), ('pred', 2)):
            d = d_(u, side)
            if not os.path.isdir(d): continue
            c = read(f'{d}_config.json'); conf = conf or c; assert c is None or c == conf, 'different settings'
            have = set(os.listdir(d))
            for i, r in enumerate(T[u]):
                n = f'p{i:05d}'
                if r[j] in cache or n + '.json' not in have: continue
                f = read(f'{d}/{n}.json')
                if isinstance(f, list): cache[r[j]] = (n, f)
    safeio.agg(step='seed_findings', texts_with_findings=len(cache))
    for u in sys.argv[1:]:
        d = d_(u, 'gt'); os.makedirs(d, exist_ok=True); have = set(os.listdir(d)); k = 0
        for i, r in enumerate(T[u]):
            n = f'p{i:05d}'
            if n + '.json' in have or r[1] not in cache: continue
            n0, f = cache[r[1]]; assert all(x['finding_id'].startswith(n0) for x in f)
            t = f'{d}/.{n}.tmp'; json.dump([dict(x, finding_id=n + x['finding_id'][len(n0):]) for x in f], open(t, 'w'), ensure_ascii=False, indent=2); os.replace(t, f'{d}/{n}.json'); k += 1
        safeio.agg(step='seed_findings', dataset=u, copied=k, n=len(T[u]), already_there=len(have))


if __name__ == '__main__': main()
