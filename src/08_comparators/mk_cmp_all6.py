"""The combined comparator manifest private/JUN2/manifests/cmp_all6.jsonl (under $JUN_WORK): the input manifests
concatenated, rows unchanged and in order (label-free: pair_uid, set, cluster, reference, candidate). The default order is
the as-run one: dev924, then the five secondary-set manifests of run_ingest.py (bench_rateeval_t1, bench_rateeval_t2,
bench_radpref, bench_radjudge, bench_refisco_v0). Batch composition changes some judges' outputs (batched inference is not
bitwise invariant), so exact reproduction of the as-run comparator scores needs this combined file in this order.
Refuses an existing output or a repeated pair_uid. Prints counts and the sha256 only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  mk_cmp_all6.py [MANIFEST ...]   (paths relative to $JUN_WORK)"""
import json, os, sys, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK
DEFAULT = ['private/manifests/dev924.jsonl'] + [f'private/JUN2/manifests/bench_{s}.jsonl' for s in ('rateeval_t1', 'rateeval_t2', 'radpref', 'radjudge', 'refisco_v0')]
ap = argparse.ArgumentParser(); ap.add_argument('manifests', nargs='*', default=DEFAULT, help='input manifests in order (default: the as-run list)')
SRC = ap.parse_args().manifests
OUT = os.path.join(WORK, 'private/JUN2/manifests/cmp_all6.jsonl')
if os.path.exists(OUT): safeio.agg(step='cmp_all6', status='refused', check='exists'); sys.exit(1)
lines, ids = [], set()
for p in SRC:
    n = 0
    for l in open(os.path.join(WORK, p), encoding='utf-8'):
        if not l.strip(): continue
        u = json.loads(l)['pair_uid']
        if u in ids: safeio.agg(step='cmp_all6', status='refused', check='repeated_pair_uid'); sys.exit(1)
        ids.add(u); lines.append(l if l.endswith('\n') else l + '\n'); n += 1
    safeio.agg(step='cmp_all6', unit=os.path.basename(p).split('.')[0], rows=n)
fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w', encoding='utf-8') as f: f.writelines(lines)
safeio.agg(step='cmp_all6', rows=len(lines)); print('sha256', safeio.sha256_file(OUT))
