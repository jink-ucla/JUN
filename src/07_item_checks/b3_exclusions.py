"""MIMIC-CXR battery exclusions (CPU, private): the studies and subjects that the item-level MIMIC-CXR battery
(b3_build_mimic.py) must not use, and the studies flagged as overlapping earlier JUN training data. Inputs by category
(see docs/DATA.md); each is a JSONL file with study / subject id fields:
  benchmark manifests      private_{rexval,radevalx,radeval_expert}.jsonl (--benchmarks-dir; required): excluded
  --refisco-labels         ReFiSco labels of an earlier study: excluded
  --all924-membership      the 924-pair benchmark membership of an earlier project: excluded
  --protected-heldout, --protected-eval, --protected-origin, --protected-additive (a JSON list of subject ids)
                           protected partitions of an earlier project: excluded unless --protected-partitions allow
  --train-live, --train-v1, --train-v2, --train-v2-guard
                           training data of earlier JUN versions: excluded
  --overlap-v1-val, --overlap-v1-test, --overlap-v2-val, --overlap-v2-test
                           validation / test data of earlier JUN versions: flagged (jun_overlap), not excluded
--protected-partitions deny (default, as run) or allow. An optional input that is not given or does not exist is skipped
and listed under missing_inputs in results/B3/exclusions.json. Writes private/B3/exclusions.jsonl (under $JUN_WORK).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os,sys,json,argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import safeio  # noqa: E402
from battery_sections import norm_study,norm_subject  # noqa: E402
safeio.require_private_runner()
OPTIONAL=['refisco_labels','all924_membership','protected_heldout','protected_eval','protected_origin','train_live','train_v1','train_v2',
          'train_v2_guard','overlap_v1_val','overlap_v1_test','overlap_v2_val','overlap_v2_test','protected_additive']
ap=argparse.ArgumentParser()
ap.add_argument('--benchmarks-dir',default=os.path.join(_paths.WORK,'private','benchmarks'))
ap.add_argument('--protected-partitions',choices=('allow','deny'),default='deny',help='deny (as run): the protected partitions are excluded')
for k in OPTIONAL:ap.add_argument('--'+k.replace('_','-'),help='optional input (see the docstring)')
a=ap.parse_args()
S=Path(_paths.WORK);B=Path(a.benchmarks_dir)
given={k:getattr(a,k) for k in OPTIONAL}
missing=[k for k,v in given.items() if not v or not os.path.exists(v)]
opt=lambda k:Path(given[k])
protected=a.protected_partitions!='allow'
sources=[]
for name in ['rexval','radevalx','radeval_expert']:sources.append(('benchmark_'+name,B/f'private_{name}.jsonl','mimic_study_id','mimic_subject_id',True,False))
sources.extend([('refisco','refisco_labels','study_id','subject_id',True,False),('membership','all924_membership','study_id','subject_id',True,False)])
for label in ['heldout','eval','origin']:sources.append(('protected_'+label,'protected_'+label,'study_id','subject_id',protected,False))
for label in ['live','v1','v2','v2_guard']:sources.append(('train_'+label,'train_'+label,'study_id','subject_id',True,False))
for label in ['v1_val','v1_test','v2_val','v2_test']:sources.append(('overlap_'+label,'overlap_'+label,'study_id','subject_id',False,True))
excluded_studies=set();excluded_subjects=set();overlap=set();counts=[]
for label,path,skey,pkey,exclude,flag in sources:
 if isinstance(path,str):
  if path in missing:continue
  path=opt(path)
 n=ns=np_=0;studies=set();subjects=set()
 with path.open() as f:
  for line in f:
   if not line.strip():continue
   r=json.loads(line);n+=1;s=r.get(skey);p=r.get(pkey)
   if s is not None and str(s).strip():studies.add(norm_study(s))
   else:ns+=1
   if p is not None and str(p).strip():subjects.add(norm_subject(p))
   else:np_+=1
 if exclude:excluded_studies.update(studies);excluded_subjects.update(subjects)
 if flag:overlap.update(studies)
 counts.append({'source':label,'rows':n,'null_study':ns,'null_subject':np_,'studies':len(studies),'subjects':len(subjects),'excluded':exclude,'overlap_flag':flag})
 safeio.agg(step='B3.2',unit=label,rows=n,null_study=ns,null_subject=np_)
if 'protected_additive' not in missing:
 add=json.loads(opt('protected_additive').read_text());assert isinstance(add,list)
 if protected:excluded_subjects.update(norm_subject(v) for v in add if v is not None)
 counts.append({'source':'protected_additive','rows':len(add),'null_study':len(add),'null_subject':sum(v is None for v in add),'subjects':len({norm_subject(v) for v in add if v is not None}),'excluded':protected,'overlap_flag':False})
rows=[{'kind':'study','value':v,'excluded':v in excluded_studies,'jun_overlap':v in overlap} for v in sorted(excluded_studies|overlap)]+[{'kind':'subject','value':v,'excluded':True,'jun_overlap':False} for v in sorted(excluded_subjects)]
safeio.write_private(str(S/'private/B3/exclusions.jsonl'),rows)
res={'sources':counts,'excluded_studies':len(excluded_studies),'excluded_subjects':len(excluded_subjects),'overlap_studies':len(overlap),'protected_excluded':protected}
if missing:res['missing_inputs']=missing
safeio.write_agg(str(S/'results/B3/exclusions.json'),res)
safeio.agg(step='B3.2',status='done',sources=len(counts))
