"""IU X-ray item-level battery (CPU, public data): FINDINGS of the 3955 Open-i IU X-ray report XML files in
$JUN_WORK/public/iu_src (download instructions: docs/DATA.md), each checked against the sha256 list (--checksums, default
configs/iu_xray_sha256.txt, else $JUN_WORK/public/iu_src.sha256; lines '<sha256>  <file name>'); the battery filter
(20-150 words, >= 2 sentences, <= 3 de-identification masks of each kind) must keep exactly 2691 reports; 2000 are drawn with seed
20261027; then b3_common.build into $JUN_WORK/public/B3_iu.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  b3_build_iu.py [--checksums FILE]"""
import os,sys,json,hashlib,random,re,argparse,xml.etree.ElementTree as ET
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import safeio,battery_ops as B  # noqa: E402
from b3_common import build  # noqa: E402
safeio.require_private_runner()
S=Path(_paths.WORK)
_cfg=os.path.join(_paths.CONFIGS,'iu_xray_sha256.txt')
ap=argparse.ArgumentParser();ap.add_argument('--checksums',default=_cfg if os.path.exists(_cfg) else str(S/'public/iu_src.sha256'));a=ap.parse_args()
chk=Path(a.checksums)
paths=sorted((S/'public/iu_src').glob('*.xml'));assert len(paths)==3955,f'{len(paths)} XML files in {S}/public/iu_src instead of 3955 (docs/DATA.md, section 2)'
base=S/'public/B3_iu';outputs=[base/'refs_iu.jsonl',base/'manifests/battery_iu.jsonl',base/'manifests/battery_iu_tmlrfmt.jsonl',base/'pi_sample.jsonl']
safeio.require_zones([str(p) for p in paths]+([str(chk)] if safeio.zone(str(chk))!='outside' else []),[str(p) for p in outputs])   # a checksum list in configs/ is a code asset
hashes={line.split('  ',1)[1].strip():line.split('  ',1)[0] for line in chk.read_text().splitlines()};eligible=[]
for p in paths:
 data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==hashes[p.name];root=ET.fromstring(data);parts=[' '.join(el.itertext()) for el in root.iter('AbstractText') if el.get('Label')=='FINDINGS'];text=re.sub(r'\s+',' ',' '.join(parts)).strip()
 if text and 20<=len(text.split())<=150 and len(B.split_sentences(text))>=2 and text.count('___')<=3 and text.count('XXXX')<=3:eligible.append((p.name,text))
safeio.write_agg(str(S/'results/B3/iu_filter.json'),{'source':len(paths),'eligible':len(eligible),'golden_match':len(eligible)==2691});assert len(eligible)==2691
eligible.sort();random.Random(20261027).shuffle(eligible);selected=eligible[:2000]
refs=[]
for name,text in selected:
 uid=hashlib.sha256(('iu:'+name).encode()).hexdigest()[:16];refs.append({'ref_uid':uid,'cluster_uid':uid,'jun_overlap':0,'findings':text})
build(refs,'battery_iu',lambda kind,value,n:hashlib.sha256(value.encode()).hexdigest()[:n])
