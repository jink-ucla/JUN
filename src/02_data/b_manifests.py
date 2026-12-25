"""Development manifest dev924 (CPU, private): ReXVal 200 + RadEvalX 100 + RadEval Expert 624 pairs, label-free
({pair_uid, reference, candidate}), from the private_<benchmark>.jsonl files of build_benchmark_manifests.py.
Write-once: an existing manifest must equal the rebuilt rows. Output: $JUN_WORK/private/manifests/dev924.jsonl and the
counts record $JUN_WORK/results/B1/manifests.json.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  b_manifests.py [--benchmarks-dir $JUN_WORK/private/benchmarks]"""
import os,sys,json,hashlib,argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import safeio  # noqa: E402
safeio.require_private_runner()
ap=argparse.ArgumentParser();ap.add_argument('--benchmarks-dir',default=os.path.join(_paths.WORK,'private','benchmarks'))
a=ap.parse_args()
S=Path(_paths.WORK);T=Path(a.benchmarks_dir)
def load(p):return [json.loads(l) for l in p.open() if l.strip()]
dev=[]
for name in ['rexval','radevalx','radeval_expert']:
 for r in load(T/f'private_{name}.jsonl'):
  dev.append({'pair_uid':r['pair_id'],'reference':r['reference'],'candidate':r['candidate']})
summary={}
for name,rows,n in [('dev924',dev,924)]:
 assert len(rows)==len({r['pair_uid'] for r in rows})==n
 path=S/f'private/manifests/{name}.jsonl'
 if path.exists():assert load(path)==rows
 else:safeio.write_private(str(path),rows)
 summary[name]={'rows':len(rows),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
safeio.write_agg(str(S/'results/B1/manifests.json'),summary)
safeio.agg(step='B1',status='manifests_ready',rows=len(dev))
