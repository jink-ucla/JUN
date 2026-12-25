"""RadEval text metrics (radeval 2.2.1, radeval environment) per pair: one resumable JSONL per metric under --out-dir,
rows {pair_uid, scores: {field: value}} (the metric's per-sample fields, flattened). Called by radeval_run.py.
Stanza and the metric resources are not downloaded here: stanza runs with REUSE_RESOURCES, so download them once with
scripts/setup_radeval.sh. radeval_compat.py (sibling) keeps RadEval's dense count_nonzero with current scikit-learn.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  b2_radeval.py --manifest PAIRS.jsonl --out-dir DIR --dataset NAME [--metrics bleu,rouge,...]"""
import os,sys,json,math,argparse,gc
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402
import safeio  # noqa: E402
safeio.require_private_runner()
# Resource downloads are done once by scripts/setup_radeval.sh; compute jobs reuse local resources.
import stanza  # noqa: E402
import inspect  # noqa: E402
import stanza.resources.common as _resources
_download_resources = _resources.download_resources_json
_download_signature = inspect.signature(_download_resources)
def _reuse_resources(*args, **kwargs):
 bound = _download_signature.bind(*args, **kwargs);bound.apply_defaults()
 model_dir = bound.arguments.get('model_dir', _resources.DEFAULT_MODEL_DIR)
 if (Path(model_dir)/'resources.json').is_file():return
 return _download_resources(*args, **kwargs)
_resources.download_resources_json = _reuse_resources
_i=stanza.Pipeline.__init__
stanza.Pipeline.__init__=lambda self,*a,**k:_i(self,*a,**{**k,'download_method':stanza.DownloadMethod.REUSE_RESOURCES})
from radeval_compat import apply
apply(cpu=False)
from radeval import RadEval
METRICS=['bleu','rouge','bertscore','radeval_bertscore','f1chexbert','radgraph','ratescore','radcliq','srrbert','temporal']
def native(v):
 if hasattr(v,'detach'):v=v.detach().cpu()
 if hasattr(v,'tolist'):v=v.tolist()
 if isinstance(v,dict):v={k:native(x) for k,x in v.items()}
 elif isinstance(v,(list,tuple)):v=[native(x) for x in v]
 return v

def columns(obj,n,prefix=''):
 obj=native(obj);out={}
 if isinstance(obj,dict):
  for key,value in obj.items():
   assert isinstance(key,str) and key and len(key)<=64
   label=prefix+'_'+key if prefix else key;v=native(value)
   if isinstance(v,(list,tuple)) and len(v)==n and all(x is None or (isinstance(x,(int,float)) and not isinstance(x,bool)) for x in v):out[label]=[float(x) if x is not None and math.isfinite(x) else None for x in v]
   elif isinstance(v,dict):out.update(columns(v,n,label))
   elif isinstance(v,(list,tuple)) and len(v)==2 and isinstance(native(v[1]),(list,tuple)) and len(native(v[1]))==n:out.update(columns({label:native(v[1])},n))
 elif isinstance(obj,(list,tuple)) and len(obj)==n and all(isinstance(r,dict) for r in obj):
  for key in obj[0]:
   vals=[r.get(key) for r in obj]
   if all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in vals):out[prefix+'_'+key if prefix else key]=[float(v) if math.isfinite(v) else None for v in vals]
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out-dir',required=True);p.add_argument('--dataset',required=True);p.add_argument('--metrics',default=','.join(METRICS));a=p.parse_args();manifest=Path(a.manifest);folder=Path(a.out_dir);metrics=a.metrics.split(',');assert all(m in METRICS for m in metrics);paths=[folder/(m+'.jsonl') for m in metrics];safeio.require_zones([str(manifest)],[str(q) for q in paths]);rows=[json.loads(l) for l in manifest.open() if l.strip()];folder.mkdir(mode=0o700,parents=True,exist_ok=True)
 for metric,path in zip(metrics,paths):
  existing=[json.loads(l) for l in path.open() if l.strip()] if path.exists() else [];done={r['pair_uid'] for r in existing};assert len(done)==len(existing) and done<={r['pair_uid'] for r in rows};todo=[r for r in rows if r['pair_uid'] not in done]
  if not todo:continue
  scorer=RadEval(metrics=[metric],per_sample=True)
  with path.open('a') as f:
   for start in range(0,len(todo),256):
    batch=todo[start:start+256];result=scorer.compute_scores(refs=[r['reference'] for r in batch],hyps=[r['candidate'] for r in batch]);vals=columns(result,len(batch));assert vals
    for i,r in enumerate(batch):f.write(json.dumps({'pair_uid':r['pair_uid'],'scores':{k:v[i] for k,v in vals.items()}})+'\n')
    f.flush();safeio.agg(step='B2',dataset=a.dataset,unit=metric,written=min(start+len(batch),len(todo)))
  path.chmod(0o600);del scorer;gc.collect()
  import torch
  if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
