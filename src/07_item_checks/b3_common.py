"""Shared builder of the item-level batteries (b3_build_mimic.py, b3_build_iu.py): known-error / known-null pairs of
battery_ops.py from findings references, quotas per operator, QC counts and a summary. Zones under $JUN_WORK:
private/B3 and private/manifests (MIMIC-CXR battery), public/B3_iu (IU X-ray battery), results/B3 (summaries).
The pair fields jun_overlap / jun_train_op refer to the training operators of an earlier JUN version; they are kept for
the as-run manifest schema. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os,sys,json,random,re,difflib,hashlib,statistics
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from pathlib import Path  # noqa: E402
import safeio,battery_ops as B  # noqa: E402
safeio.require_private_runner()
S=Path(_paths.WORK)
def write_rows(path,rows,private):
 if private:
  if path.exists():assert [json.loads(l) for l in path.open() if l.strip()]==rows
  else:safeio.write_private(str(path),rows)
 else:
  path.parent.mkdir(mode=0o700,parents=True,exist_ok=True);body=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
  if path.exists():assert path.read_text()==body
  else:path.write_text(body);path.chmod(0o600)
def build(refs,battery,uid):
 private=battery=='battery_mimic';base=S/'private/B3' if private else S/'public/B3_iu';refpath=base/('refs_mimic.jsonl' if private else 'refs_iu.jsonl');manifest=S/'private/manifests/battery_mimic.jsonl' if private else base/'manifests/battery_iu.jsonl';tmlr=manifest.with_name(manifest.stem+'_tmlrfmt.jsonl')
 refs=sorted(refs,key=lambda r:r['ref_uid']);byid={r['ref_uid']:r for r in refs};assert len(refs)==len(byid)
 donors=[{'subject':r['cluster_uid'],'text':sent} for r in refs for sent in B.split_sentences(r['findings']) if B.donor_ok(sent)]
 random.Random(20261027).shuffle(donors);donors=donors[:5000]
 if not private:assert all(d['text'] in B.split_sentences(r['findings']) for d in donors for r in refs if r['cluster_uid']==d['subject'])
 allpairs=[];app={}
 for r in refs:
  pairs=B.make_pairs(r['findings'],'b3|'+r['ref_uid'],{'donors':donors,'subject':r['cluster_uid']})
  for p in pairs:
   p={**p,'ref_uid':r['ref_uid']};allpairs.append(p);app.setdefault(p['op'],set()).add(r['ref_uid'])
 for k,seed in [(2,20261028),(3,20261029)]:
  ids=sorted(byid);random.Random(seed).shuffle(ids);made=0
  for refid in ids:
   r=byid[refid];p=B.make_compound(r['findings'],'b3|'+refid,{'donors':donors,'subject':r['cluster_uid']},k)
   if p:
    allpairs.append({**p,'ref_uid':refid});app.setdefault(p['op'],set()).add(refid);made+=1
    if made==300:break
 keep=set()
 for op in sorted({p['op'] for p in allpairs if p['family']=='error'}):
  ids=sorted(p['ref_uid'] for p in allpairs if p['op']==op);assert len(ids)==len(set(ids));random.Random(20261030).shuffle(ids);keep.update((refid,op) for refid in ids[:400])
 contributors={refid for refid,op in keep};pairs=[];qc={'n5':0,'grammar':0,'article':0};counts={};delta={};dose={}
 for p in allpairs:
  rid=p['ref_uid']
  if (p['family']=='error' and (rid,p['op']) not in keep) or (p['family']=='null' and rid not in contributors):continue
  ref=byid[rid];op=p['op'];code=op.split('_')[0];rec={**p,'pair_uid':'b3-'+uid('pair',rid+'|'+op,12),'cluster_uid':ref['cluster_uid'],'components':p.get('components',[op]),'jun_overlap':ref['jun_overlap'],'jun_train_op':'seen' if code in ['E1','E2','E3','E5','E6','N1','C2','C3'] else 'unseen','n_errors':p['n_errors'] if p['family']=='error' else 0}
  pairs.append(rec);counts[op]=counts.get(op,0)+1;delta.setdefault(op,[]).append(abs(len(p['candidate'].split())-len(p['reference'].split())));dose.setdefault('dose_'+str(rec['n_errors']),{});dose['dose_'+str(rec['n_errors'])][op]=dose['dose_'+str(rec['n_errors'])].get(op,0)+1
  if code=='N5':
   added=B.split_sentences(p['candidate'])[-1]
   for sentence,keys in B.PAD:
    if sentence==added:qc['n5']+=int(bool(keys&set(B.words(p['reference']))))
  qc['grammar']+=int(bool(re.search(r'\b(?:is|are) (?:no )?[a-z ]+ (?:is|are) (?:seen|identified|present|noted)\b',p['candidate'])))
  changed=[]
  for tag,a,b,c,d in difflib.SequenceMatcher(None,p['reference'],p['candidate'],autojunk=False).get_opcodes():
   if tag in ['replace','insert']:changed.append((c,d))
  for m in re.finditer(r'\b(?:a|an)\s+([A-Za-z]+)',p['candidate'],re.I):
   if any(m.start(1)<b and m.end(1)>a for a,b in changed):qc['article']+=int(B.article_breaks(p['candidate'][:m.start(1)],m.group(1)))
 pairs=sorted(pairs,key=lambda r:r['pair_uid']);write_rows(refpath,refs,private);write_rows(manifest,pairs,private);write_rows(tmlr,[{**r,'pair_id':r['pair_uid'],'dataset':battery} for r in pairs],private)
 matched={};ops=sorted(counts)
 for error in [op for op in ops if op.startswith(('E','C'))]:
  errorrefs={p['ref_uid'] for p in pairs if p['op']==error}
  for null in [op for op in ops if op.startswith('N')]:matched[error+'__'+null]=len(errorrefs&{p['ref_uid'] for p in pairs if p['op']==null})
  matched[error+'__pooled_n2_n5']=len(errorrefs&{p['ref_uid'] for p in pairs if p['op'].startswith(('N2','N3','N4','N5'))})
 summary={'references':len(refs),'subjects':len({r['cluster_uid'] for r in refs}),'donors':len(donors),'applicability':{op:len(ids) for op,ids in sorted(app.items())},'pairs':counts,'matched_references':matched,'median_words':statistics.median(len(r['findings'].split()) for r in refs),'mean_abs_word_difference':{op:statistics.mean(v) for op,v in sorted(delta.items())},'dose_mix':dose,'qc':qc}
 safeio.write_agg(str(S/f'results/B3/{battery}_summary.json'),summary)
 if not private:
  sample=[];rng=random.Random(20261032)
  for op in sorted(counts):
   options=sorted([p for p in pairs if p['op']==op],key=lambda r:r['pair_uid']);rng.shuffle(options);sample.extend(options[:5])
  write_rows(base/'pi_sample.jsonl',sample,False)
 safeio.agg(step='B3.5',dataset=battery,references=len(refs),pairs=len(pairs),qc=sum(qc.values()))
 return summary
