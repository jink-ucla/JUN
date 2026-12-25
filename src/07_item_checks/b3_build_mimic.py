"""MIMIC-CXR item-level battery references (CPU, private): FINDINGS sections of the official validate/test studies
(PhysioNet MIMIC-CXR 2.0.0: --mimic-cxr-dir holds mimic-cxr-reports.zip and mimic-cxr-2.0.0-split.csv) that pass the
battery filter (20-150 words, >= 2 sentences, <= 3 de-identification masks) and are not excluded by b3_exclusions.py; then
b3_common.build. Golden counts (checked): 5077 source studies / 793 subjects, 3167 passing the filter; references and
subjects (1093, 202) with --protected-partitions deny (as run; 1023 flagged jun_overlap) or (2056, 609) with allow. Without
the non-public inputs of b3_exclusions.py (its missing_inputs) the references differ: then only the first three counts are
checked, 'match' is false in results/B3/mimic_filter.json and the battery is built.
Study and subject ids are pseudonymized with an HMAC-SHA256 key, $JUN_WORK/private/B3/uid_key.bin, generated locally on
the first run: restricted, never commit or release it (*.bin is gitignored).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  b3_build_mimic.py --mimic-cxr-dir DIR [--protected-partitions deny|allow]"""
import os,sys,json,csv,zipfile,hashlib,hmac,secrets,argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import safeio,battery_ops as B,battery_sections as Sec  # noqa: E402
from b3_common import build  # noqa: E402
safeio.require_private_runner()
ap=argparse.ArgumentParser()
ap.add_argument('--mimic-cxr-dir',required=True,help='folder with mimic-cxr-reports.zip and mimic-cxr-2.0.0-split.csv')
ap.add_argument('--protected-partitions',choices=('allow','deny'),default='deny',help='as given to b3_exclusions.py (deny as run)')
a=ap.parse_args()
S=Path(_paths.WORK);src=Path(a.mimic_cxr_dir)
exc=[json.loads(l) for l in (S/'private/B3/exclusions.jsonl').open() if l.strip()];est={r['value'] for r in exc if r['kind']=='study' and r['excluded']};esu={r['value'] for r in exc if r['kind']=='subject' and r['excluded']};overlap={r['value'] for r in exc if r['kind']=='study' and r['jun_overlap']}
split={}
with (src/'mimic-cxr-2.0.0-split.csv').open() as f:
 for r in csv.DictReader(f):
  if r['split'] in ['test','validate']:split[Sec.norm_study(r['study_id'])]=Sec.norm_subject(r['subject_id'])
assert len(split)==5077 and len(set(split.values()))==793
keyfile=S/'private/B3/uid_key.bin'
if not keyfile.exists():
 keyfile.parent.mkdir(mode=0o700,parents=True,exist_ok=True);fd=os.open(keyfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(fd,secrets.token_bytes(32));os.close(fd)
key=keyfile.read_bytes()
def uid(kind,x,n=16):return hmac.new(key,(kind+':'+x).encode(),hashlib.sha256).hexdigest()[:n]
refs=[];passing=0
with zipfile.ZipFile(src/'mimic-cxr-reports.zip') as z:
 lookup={ids[1]:name for name in z.namelist() if (ids:=Sec.ids_from_zip_member(name)) is not None}
 for study,subject in sorted(split.items()):
  text=Sec.findings(z.read(lookup[study]).decode('utf-8'))
  if not(text and 20<=len(text.split())<=150 and len(B.split_sentences(text))>=2 and text.count('___')<=3):continue
  passing+=1
  if study in est or subject in esu:continue
  refs.append({'ref_uid':uid('study',study),'cluster_uid':uid('subject',subject),'jun_overlap':int(study in overlap),'findings':text})
allow=a.protected_partitions=='allow';expected=(2056,609) if allow else (1093,202)
checks={'source_studies':len(split),'source_subjects':len(set(split.values())),'filter_passing':passing,'references':len(refs),'subjects':len({r['cluster_uid'] for r in refs}),'jun_overlap':sum(r['jun_overlap'] for r in refs),'match':passing==3167 and len(refs)==expected[0] and len({r['cluster_uid'] for r in refs})==expected[1] and (allow or sum(r['jun_overlap'] for r in refs)==1023)}
gone=json.loads((S/'results/B3/exclusions.json').read_text()).get('missing_inputs') or []
safeio.write_agg(str(S/'results/B3/mimic_filter.json'),checks);assert passing==3167,'the source reports differ from MIMIC-CXR 2.0.0'
assert checks['match'] or gone,'the references differ from the stored counts although no input of b3_exclusions.py is missing'
if gone:safeio.agg(step='B3.3',task='mimic_filter',match=checks['match'],missing_inputs=len(gone),references=len(refs))
build(refs,'battery_mimic',uid)
