#!/usr/bin/env python3
"""The fictional demonstration pair of Figure 1 of the paper as the two inputs of scripts/infer_jun.sh (CPU; reads no data).
Both reports were written for illustration: they are fictional (no patient, study or data set record) and were used for no
training, selection or evaluation. supplement/S8_demo_outputs.json holds the frozen JUN's outputs on this pair (pair demo1).
Writes, in the forms of the test manifests (m_test_manifests.jl2_rows and enum_rows):
  <out-dir>/demo_jl2.jsonl    {pair_uid, reference, candidate, jun_input, n_ref_sent, n_cand_sent}: the trace adapter's input
  <out-dir>/demo_enum.jsonl   {pair_uid, reference, candidate}: the segmented sentences joined by one space (list adapter)
the default inputs of src/10_paper/show_frozen_demo.py. Write-once: an existing output must be identical.
  make_demo.py [--out-dir DIR]   (default $JUN_WORK/qual/JUN2_demo; scripts/demo.sh gpu runs it before the two adapters)"""
import os, sys, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir, os.pardir, 'src'))]
import _paths  # noqa: E402
import m_test_manifests as MT  # noqa: E402

# The sentences R1-R5 and C1-C5 of Figure 1 (fictional; written for this demonstration)
REFERENCE = ['Endotracheal tube tip is 4 cm above the carina.',
             'Right internal jugular catheter tip projects over the mid SVC.',
             'Moderate left pleural effusion, increased since the prior study.',
             'Mild pulmonary edema.',
             'No pneumothorax.']
CANDIDATE = ['Endotracheal tube tip is in the right mainstem bronchus.',
             'Right internal jugular catheter tip in the SVC.',
             'Small right pleural effusion.',
             'No pneumothorax.',
             'Possible left lower lobe pneumonia.']
PAIRS = {'demo1': (' '.join(REFERENCE), ' '.join(CANDIDATE))}


def write_once(path, rows):
    if os.path.exists(path):
        with open(path) as f: have = [json.loads(l) for l in f if l.strip()]
        if have != rows: sys.exit(f'make_demo: {path} exists and differs; remove it or choose another --out-dir')
        return 'kept'
    with open(path, 'w') as f: f.write(''.join(json.dumps(r) + '\n' for r in rows))
    return 'written'


def main():
    ap = argparse.ArgumentParser(description='manifests of the fictional demonstration pair of Figure 1')
    ap.add_argument('--out-dir', default=os.path.join(_paths.WORK, 'qual', 'JUN2_demo'))
    a = ap.parse_args()
    jl2 = MT.jl2_rows(list(PAIRS), PAIRS)
    for r in jl2:
        if (r['n_ref_sent'], r['n_cand_sent']) != (len(REFERENCE), len(CANDIDATE)):
            sys.exit('make_demo: the segmenter does not give the five reference and five candidate sentences of Figure 1')
    os.makedirs(a.out_dir, exist_ok=True)
    st = [write_once(os.path.join(a.out_dir, n), rows) for n, rows in (('demo_jl2.jsonl', jl2), ('demo_enum.jsonl', MT.enum_rows(jl2)))]
    print(f'AGG step=demo_manifests pairs={len(jl2)} jl2={st[0]} enum={st[1]}')


if __name__ == '__main__':
    main()
