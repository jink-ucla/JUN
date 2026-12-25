"""The CRIMSON comparator runner (crimson-score 0.2.2, CRIMSONScore(api='hf'): the local Hugging Face backend; hf
environment, requirements/hf.txt), with a per-pair try/except and a safe resume. Usage example: docs/COMPARATORS.md.
A pair whose native CRIMSON output cannot be parsed or scored (ValueError, KeyError, TypeError, AttributeError,
IndexError) is written as {pair_uid, result: null, error: <class name>} and the run continues; the exception message,
which quotes the model output, is never printed or stored. Other exceptions (CUDA OOM, interrupts) stop the run.
Resume skips every pair_uid already written, errors included (greedy decoding repeats them), drops a partial last line
left by a kill, and terminates an unterminated one. Rows of pairs that score are byte-identical to those of the runner
without the try/except. Each row is flushed. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1). Prints AGG counts only.
  b2b_crimson_v2.py --manifest PAIRS.jsonl --output OUT.jsonl"""
import os,sys,json,argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import safeio  # noqa: E402
safeio.require_private_runner()
from CRIMSON import CRIMSONScore  # noqa: E402
NATIVE=(ValueError,KeyError,TypeError,AttributeError,IndexError)
def resume(path):
 """(pair_uids written, rows with an error) of an existing output, cut after its last complete JSON line."""
 if not path.exists():return set(),0
 data=path.read_bytes();done=set();err=keep=0
 for line in data.splitlines(keepends=True):
  if line.strip():
   try:r=json.loads(line);done.add(r['pair_uid'])
   except Exception:break
   err+='error' in r
  keep+=len(line)
 if keep<len(data) or not data.endswith(b'\n'):
  with path.open('r+b') as f:
   f.truncate(keep)
   if keep and not data[:keep].endswith(b'\n'):f.seek(keep);f.write(b'\n')
 return done,err
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args();safeio.require_zones([a.manifest],[a.output]);rows=[json.loads(l) for l in open(a.manifest) if l.strip()];path=Path(a.output);path.parent.mkdir(mode=0o700,parents=True,exist_ok=True);done,err0=resume(path);assert done<={r['pair_uid'] for r in rows};scorer=CRIMSONScore(api="hf")
new=failed=0
with path.open('a') as f:
 for r in rows:
  if r['pair_uid'] in done:continue
  try:row={'pair_uid':r['pair_uid'],'result':scorer.evaluate(reference_findings=r['reference'],predicted_findings=r['candidate'])}
  except NATIVE as e:row={'pair_uid':r['pair_uid'],'result':None,'error':type(e).__name__};failed+=1
  f.write(json.dumps(row)+'\n');f.flush();new+=1
  if new%256==0:safeio.agg(step='B2b',unit='CRIMSON',written=len(done)+new,failed=err0+failed)
path.chmod(0o600);safeio.agg(step='B2b',unit='CRIMSON',phase='done',rows=len(rows),written=len(done)+new,new=new,failed=err0+failed)
