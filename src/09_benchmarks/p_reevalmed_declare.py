#!/usr/bin/env python3
"""ReEvalMed post hoc declaration file (reads the settings of the readout only, configs/spec_w05.json; no private data).
Writes results/JUN2/REEVALMED_declared.json (under $JUN_WORK) before any ReEvalMed inference:
  systems  every declared system of the groups below whose outputs exist for the secondary sets, with its kind,
           option, no_error and group as declared for the test readout and its ReEvalMed path: in each '+' part of the declared path, the
           RaTE-Eval Task 1 or combined all6 file with the set renamed to reevalmed. A significant-error readout with no
           secondary file takes the files of its native sibling (same number of parts, a shared file in every part).
           Left out, with the reason: systems whose secondary outputs need other runs (multi-run teacher references,
           the two-seed controls, the seed and rejected-configuration families) and evaluators read from
           private/B_official, whose files do not include ReEvalMed: GREEN, RadMatch, GEMA-Score, CheXbert and the
           two counts of CRIMSON (its score is read from its own output and stays).
  units    null (the job lists of the original runs are not part of this release).
  p_reevalmed_declare.py [--spec configs/spec_w05.json]"""
import os, re, sys, json, hashlib, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
ap = argparse.ArgumentParser(); ap.add_argument('--spec', default=_paths.SPEC); A = ap.parse_args()
GROUPS = ('jun', 'ablation', 'C_LLM', 'C_trained', 'C_text', 'backbone', 'teacher', 'trivial')
FROZEN = ('rt2_s1702', 'rl1_s1703')
TOK = re.compile(r'rateeval_t1|/all6\.')
sub = lambda q: q.replace('rateeval_t1', 'reevalmed').replace('/all6.', '/reevalmed.')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
D = json.load(open(A.spec))
parts_of = lambda d: [part.split(',') for part in d['path'].split('+')]


def reevalmed_path(d):
    """The ReEvalMed path of a declared system, or None if a part has no secondary-set file."""
    out = []
    for part in parts_of(d):
        sec = [q for q in part if TOK.search(q)]
        if not sec: return None
        out.append(','.join(sub(q) for q in sec))
    return '+'.join(out)


systems, left_out = {}, {}
for s, d in D['systems'].items():
    g = d.get('group')
    if g not in GROUPS: left_out[s] = f'group {g}'; continue
    e = {'kind': d['kind'], 'option': d.get('option'), 'no_error': d.get('no_error', 0.0), 'group': g, 'readout': d.get('readout', 'native')}
    if d['kind'] in ('ncand', 'nref'): systems[s] = dict(e, path=d['path'], sibling=None); continue
    if any(q.startswith('private/B_official/') for part in parts_of(d) for q in part): left_out[s] = 'no readout file for this set'; continue
    p, sib = reevalmed_path(d), None
    if p is None:
        if g == 'teacher' or s.startswith('two_'): left_out[s] = 'secondary outputs need other runs'; continue
        own = parts_of(d)
        for t, e2 in D['systems'].items():
            if t == s or e2['kind'] in ('ncand', 'nref'): continue
            o2 = parts_of(e2)
            if len(o2) == len(own) and all(set(a) & set(b) for a, b in zip(own, o2)) and reevalmed_path(e2):
                sib, p = t, reevalmed_path(e2); break
        if p is None: left_out[s] = 'no secondary file and no sibling'; continue
    if g == 'ablation' and not all(any(f in q for f in FROZEN) for q in re.split('[+,]', p)): left_out[s] = 'not the frozen adapters'; continue
    systems[s] = dict(e, path=p, sibling=sib)
out = {'what': 'ReEvalMed post hoc systems and units (p_reevalmed_declare.py)', 'set': 'reevalmed', 'n_systems': len(systems),
       'systems': systems, 'left_out': left_out, 'units': None, 'unit_files_sha256': None, 'worklist_sha256': None,
       'redev_declared_sha256': sha(A.spec)}                    # key as run: the sha256 of the test declaration
os.makedirs(f'{WORK}/results/JUN2', exist_ok=True)
json.dump(out, open(f'{WORK}/results/JUN2/REEVALMED_declared.json', 'w'), indent=1, sort_keys=True)
print('systems', len(systems), 'left out', len(left_out),
      'siblings', sorted((s, e['sibling']) for s, e in systems.items() if e['sibling']))
