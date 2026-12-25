#!/usr/bin/env python3
"""JUN2 device-position battery (CPU, private). Built only from the validation split of the MIMIC pool (patients disjoint
from every training pair): a reference sentence that places a device (endotracheal or tracheostomy tube, enteric tube,
central venous catheter, PICC, pulmonary artery catheter) is replaced in the candidate by another real validation
sentence about the same device with the same side, degree and change wording, either
  D1_devpos       at a clinically different tip position (one planted location error), or
  D0_devpos_null  at the same tip-position class (a meaning-preserving substitution, no error).
Writes the battery in the format of the other batteries (op, n_errors, ref_spans, cand_spans) and records the aligner-v2
gold of every pair as a check. Counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Global state: atoms.py reads its aligner switches (JUN2_ALIGN_FEATS) once, when it is imported, so the default
devpos,meas,multi,family2 (aligner v2) is set before g3_augment / atoms are imported; and importing g3_augment loads the
atomised MIMIC pool (private/JUN2/pool and private/JUN2/atoms, with the G3_* variables of g3_augment.py; G3_ATOMS default
atoms_v1), whose validation split is the sentence pool used here.
  m_battery_device.py OUT.jsonl [--max 400] [--seed 20261031]   (as run: OUT = $JUN_WORK/private/manifests/battery_device.jsonl)"""
import os, sys, json, random, hashlib, argparse, collections
os.environ.setdefault('JUN2_ALIGN_FEATS', 'devpos,meas,multi,family2')          # before atoms is imported (see above)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio  # noqa: E402
safeio.require_private_runner()
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--max', type=int, default=400); ap.add_argument('--seed', type=int, default=20261031)
a = ap.parse_args()
import g3_augment as G, atoms as A  # noqa: E402                    # loads the atomised pool (G3_ATOMS default: atoms_v1)
rng = random.Random(a.seed); B = G.Builder('val', rng)
rows, stats = [], collections.Counter()


def span(text, piece):
    i = text.find(piece.strip().rstrip('.'))
    return [[i, i + len(piece.strip().rstrip('.'))]] if i >= 0 else []


for kind, ss, st in G.references('val'):
    if kind == 'both': continue
    for i, s in enumerate(ss):
        if len(s['atoms']) != 1: continue
        at = s['atoms'][0]
        if at['p'] != 'present' or not at.get('pos'): continue
        donors = [d for st2, d in B.by_fp.get((at['f'], 'present'), []) if st2 != st and d['atoms'][0].get('pos')
                  and d['atoms'][0]['lat'] == at['lat'] and d['atoms'][0]['chgb'] == at['chgb'] and d['atoms'][0]['sevb'] == at['sevb']
                  and d['text'] != s['text']]                      # only the tip position may differ
        bad = [d for d in donors if not A._pos_ok(at['f'], at['pos'], d['atoms'][0]['pos'])]
        same = [d for d in donors if d['atoms'][0]['pos'] == at['pos']]
        for op, pool, n_err in (('D1_devpos', bad, 1), ('D0_devpos_null', same, 0)):
            if not pool: stats[f'{op}_no_donor'] += 1; continue
            d = rng.choice(pool)
            cand = [dict(x) for x in ss]; cand[i] = {'text': d['text'], 'atoms': [dict(y) for y in d['atoms']]}
            ref_txt, cand_txt = G.render(ss), G.render(cand)
            gold = A.align(G.renumber(ss), G.renumber(cand))
            loc = any(g['status'] == 'LOCATION' and g['sent'] == i + 1 for g in gold)
            errs = sum(g['status'] != 'MATCH' for g in gold)
            stats[f'{op}_gold_ok'] += (loc and errs == 1) if n_err else (errs == 0)
            uid = 'dev-' + hashlib.sha256(f'{op}|{st}|{i}|{d["text"]}'.encode()).hexdigest()[:12]
            rows.append({'pair_uid': uid, 'reference': ref_txt, 'candidate': cand_txt, 'op': op, 'n_errors': n_err, 'device': at['f'],
                         'pos_ref': at['pos'], 'pos_cand': d['atoms'][0]['pos'], 'ref_spans': span(ref_txt, s['text']), 'cand_spans': span(cand_txt, d['text']),
                         'ref_uid': str(st)})
            stats[op] += 1
rng.shuffle(rows)
keep, per = [], collections.Counter()
for r in rows:
    if per[r['op']] < a.max: keep.append(r); per[r['op']] += 1
safeio.write_private(a.out, keep)
safeio.agg(step='battery_device', n=len(keep), d1=per['D1_devpos'], d0=per['D0_devpos_null'], d1_gold_ok=stats['D1_devpos_gold_ok'], d0_gold_ok=stats['D0_devpos_null_gold_ok'],
          d1_built=stats['D1_devpos'], d0_built=stats['D0_devpos_null'], devices=len({r['device'] for r in keep}))
