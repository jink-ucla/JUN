#!/usr/bin/env python3
"""JUN2 G1 (CPU, private): sample MIMIC-CXR report sections for augmentation.
Source (--source-index): a read-only SQLite index of eligible MIMIC-CXR studies, table sources(source_group_id,
payload_json, eligible, official_split), one row per study; payload_json holds subject_id, study_id, findings and
impression. As run, the index was a file built by an earlier project of the authors. Eligible rows are studies of the
official train split, after removing studies of patients connected to any benchmark, the validate/test splits, duplicate
reports, an earlier benchmark quarantine and ReFiSco; source_group_id is the patient component.
This script re-verifies that no sampled patient or study occurs in the ReXVal, RadEvalX or RadEval Expert manifests
(--benchmarks-dir, the private_<benchmark>.jsonl files of build_benchmark_manifests.py). Sampling: groups in a seeded
shuffle (seed 20261029), at most two studies per group, until G1_N studies (default 16000) are picked. Groups are split
95/5 into train / synthetic validation (sha256 of the group id mod 20). Each findings or impression section becomes one
unit, segmented with jun2lib.segment (3-260 words, at most 24 sentences, at most four de-identification masks).
Exact reproduction needs the same eligible study list (see docs/DATA.md).
Writes $JUN_WORK/private/JUN2/pool/units.jsonl, the atomizer manifest and results/JUN2/G1_pool.json; prints counts only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  g1_pool.py --source-index FILE.sqlite3 [--benchmarks-dir $JUN_WORK/private/benchmarks]"""
import os, sys, json, re, random, sqlite3, hashlib, argparse, collections, statistics
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J  # noqa: E402
safeio.require_private_runner()
ap = argparse.ArgumentParser()
ap.add_argument('--source-index', required=True, help='SQLite index of eligible MIMIC-CXR official-train studies (see the docstring)')
ap.add_argument('--benchmarks-dir', default=os.path.join(_paths.WORK, 'private', 'benchmarks'))
A = ap.parse_args()
WORK = _paths.WORK
N_STUDIES, SEED = int(os.environ.get('G1_N', '16000')), 20261029
digits = lambda x: re.sub(r'\D', '', str(x or ''))
H = lambda s: hashlib.sha256(('jun2|' + s).encode()).hexdigest()[:16]

bench_subj, bench_study = set(), set()
for name in ('rexval', 'radevalx', 'radeval_expert'):
    for l in open(os.path.join(A.benchmarks_dir, f'private_{name}.jsonl')):
        r = json.loads(l)
        for k in ('mimic_subject_id', 'subject_id'):
            if r.get(k): bench_subj.add(digits(r[k]))
        for k in ('mimic_study_id', 'study_id'):
            if r.get(k): bench_study.add(digits(r[k]))
con = sqlite3.connect(f'file:{os.path.abspath(A.source_index)}?mode=ro', uri=True)
rows = con.execute("SELECT source_group_id, payload_json FROM sources WHERE eligible=1 AND official_split='train'").fetchall()
groups = collections.defaultdict(list)
for g, p in rows: groups[g].append(json.loads(p))
rng = random.Random(SEED)
order = sorted(groups); rng.shuffle(order)
picked, overlap = [], 0
for g in order:
    studies = sorted(groups[g], key=lambda r: H(digits(r['study_id']))); rng.shuffle(studies)
    for r in studies[:2]:
        if digits(r['subject_id']) in bench_subj or digits(r['study_id']) in bench_study:
            overlap += 1; continue
        picked.append((g, r))
    if len(picked) >= N_STUDIES: break
units, kinds, nsent, skipped = [], collections.Counter(), [], collections.Counter()
for g, r in picked:
    split = 'val' if int(H(g), 16) % 20 == 0 else 'train'
    secs = {}
    for kind in ('findings', 'impression'):
        t = (r.get(kind) or '').strip()
        if not t: continue
        s = J.segment(t)
        nw = len(t.split())
        if not s or nw < 3 or nw > 260 or len(s) > 24 or t.count('___') > 4:
            skipped[kind] += 1; continue
        secs[kind] = s
    for kind, s in secs.items():
        uid = H(digits(r['study_id']) + '|' + kind)
        units.append({'uid': uid, 'study': H(digits(r['study_id'])), 'group': H(g), 'split': split, 'kind': kind, 'sents': s,
                      'has_pair_section': len(secs) == 2})
        kinds[(split, kind)] += 1; nsent.append(len(s))
os.makedirs(f'{WORK}/private/JUN2/pool', exist_ok=True)
safeio.write_private(f'{WORK}/private/JUN2/pool/units.jsonl', units)
safeio.write_private(f'{WORK}/private/JUN2/pool/atomize_manifest.jsonl',
                    [{'pair_uid': u['uid'], 'numbered': '\n'.join(f'{i}. {s}' for i, s in enumerate(u['sents'], 1)), 'n': len(u['sents'])} for u in units])
res = {'eligible_train_studies': len(rows), 'eligible_groups': len(groups), 'picked_studies': len(picked), 'benchmark_overlap_dropped': overlap,
       'benchmark_subjects': len(bench_subj), 'benchmark_studies': len(bench_study), 'units': len(units),
       'units_by_split_kind': {f'{a}_{b}': n for (a, b), n in sorted(kinds.items())}, 'skipped_by_kind': dict(skipped),
       'sentences_median': statistics.median(nsent), 'sentences_p90': sorted(nsent)[int(.9 * len(nsent))], 'sentences_total': sum(nsent)}
safeio.write_agg(f'{WORK}/results/JUN2/G1_pool.json', res)
safeio.agg(step='G1', n=len(units), overlap=overlap)
