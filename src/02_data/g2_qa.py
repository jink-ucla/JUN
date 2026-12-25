#!/usr/bin/env python3
"""JUN2 G2 QA (CPU, private): aggregate quality of the 27B atomization of the training pool. Counts only.
Reads $JUN_WORK/private/JUN2/pool/units.jsonl (g1_pool.py) and every shard atoms_<TAG>.shard<i>.jsonl of
$JUN_WORK/private/JUN2/atoms/ (scripts/teacher_atomize.sh), parses each generation with atoms.parse_atoms and writes
results/JUN2/G2_atoms_qa_<TAG>.json: row counts (ok, truncated, unparsed, no generation), sentences, atoms, atoms per
sentence, share of sentences without an atom, polarity counts, the share of atoms whose finding is one of the canonical
names of prompts/atomize_task_v1.txt, and the share that is lexically grounded (a keyword of the finding occurs in its
sentence: a fixed keyword pattern for some canonical names, else the first six letters of each word longer than three
letters). Appendix F ("Atoms") prints these values (keys data.atoms.*).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  G2_TAG=v1 g2_qa.py        (G2_TAG: the atomization tag, default v1 = atoms_v1, the build that G3_ATOMS=atoms_v1 reads)"""
import os, sys, json, re, collections, statistics
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, atoms as A  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK; P = f'{WORK}/private/JUN2'; TAG = os.environ.get('G2_TAG', 'v1')
units = {json.loads(l)['uid']: json.loads(l) for l in open(f'{P}/pool/units.jsonl')}
CANON = set(re.findall(r'[a-z][a-z /-]+', open(os.path.join(_paths.PROMPTS, 'atomize_task_v1.txt')).read().split('otherwise a short lower-case noun phrase:')[1].split('\n- Normal')[0]))
CANON = {c.strip() for c in CANON if c.strip()}
KEY = {'cardiomegaly': r'cardiomegal|heart|cardiac', 'opacity': r'opaci|clear|infiltrat|airspace|lung', 'acute cardiopulmonary process': r'acute|cardiopulmonary|process|abnormal',
       'interval change': r'chang|stable|unchanged|prior|previous|interval|compar|similar|again', 'mediastinal widening': r'mediastin|contour|silhouette',
       'pulmonary edema': r'edema|congest|fluid', 'vascular congestion': r'vascular|congest|engorge|vasculature', 'enteric tube': r'tube|ng|og|dobhoff|enteric|gastric',
       'central venous catheter': r'line|catheter|cath|ij|subclavian|central|port', 'picc': r'picc|line|catheter', 'pacemaker': r'pace|lead|icd|device|generator',
       'sternotomy': r'sternotomy|wire|sternal|cabg', 'hyperinflation': r'inflat|expan|hyperexpan', 'degenerative changes': r'degenerat|spondyl|osteophyte|arthr'}
st = collections.Counter(); pol = collections.Counter(); per_sent = []; canon = 0; n_atoms = 0; grounded = 0; empty_sent = 0; n_sent = 0; topf = collections.Counter()
for sh in sorted(os.listdir(f'{P}/atoms')):
    if not sh.startswith(f'atoms_{TAG}.shard'): continue
    for l in open(f'{P}/atoms/{sh}'):
        r = json.loads(l); u = units[r['pair_uid']]; st['rows'] += 1
        g = (r.get('gens') or [None])[0]
        if not g: st['no_gen'] += 1; continue
        if g['finish_reason'] == 'length': st['truncated'] += 1; continue
        at = A.parse_atoms(g['text'], len(u['sents']))
        if at is None: st['unparsed'] += 1; continue
        st['ok'] += 1
        o = json.loads(g['text']); covered = {x['i'] for x in o['s']}
        st['missing_sentence_entries'] += len(u['sents']) - len(covered)
        for i, s in enumerate(u['sents'], 1):
            n_sent += 1; k = [a for a in at if a['s'] == i]; per_sent.append(len(k)); empty_sent += not k
            for a in k:
                n_atoms += 1; pol[a['p']] += 1; canon += a['f'] in CANON; topf[a['f'] if a['f'] in CANON else 'other'] += 1
                pat = KEY.get(a['f']) or '|'.join(re.escape(w[:6]) for w in a['f'].split() if len(w) > 3) or re.escape(a['f'])
                grounded += bool(re.search(pat, s, re.I))
res = {'rows': dict(st), 'sentences': n_sent, 'atoms': n_atoms, 'atoms_per_sentence_mean': statistics.mean(per_sent) if per_sent else None,
       'empty_sentence_frac': empty_sent / max(1, n_sent), 'polarity': dict(pol), 'canonical_frac': canon / max(1, n_atoms),
       'lexically_grounded_frac': grounded / max(1, n_atoms), 'top_canonical_counts': sorted(topf.values(), reverse=True)[:40]}
safeio.write_agg(f'{WORK}/results/JUN2/G2_atoms_qa_{TAG}.json', res)
safeio.agg(step='G2qa', n=st['rows'], ok=st['ok'], grounded=round(res['lexically_grounded_frac'], 3), canon=round(res['canonical_frac'], 3))
