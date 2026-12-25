#!/usr/bin/env python3
"""JUN2 G1b (CPU, private): larger MIMIC-CXR pool, from the official report archive. Not a source of training pairs:
its units_full.jsonl is part of the boilerplate-exemption pool of r_text_check.py (the A8 benchmark-text filter).
Official train split only. Excluded: every subject and study in the benchmark exclusion union (--exclusion-union, as run:
a JSON file of an earlier project with keys native924 and old_quarantine, each {subjects, studies}; native924 covers the
ReXVal / RadEvalX / RadEval Expert references, their retrieved candidates' source studies and all connected patients;
old_quarantine an earlier benchmark quarantine), the benchmark manifests' own ids (--benchmarks-dir), any report whose
normalised findings or impression equals a benchmark reference or candidate text, and studies already in the v1 pool
(g1_pool.py). Sections parsed by FINDINGS / IMPRESSION headers. At most two studies per patient (seed 20261030, G1B_N
studies, default 40000); patients split 95/5 train / synthetic validation, with v1's validation patients kept in
validation.
Writes $JUN_WORK/private/JUN2/pool/units_full.jsonl, its atomizer manifest and results/JUN2/G1b_pool_full.json; prints
counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  g1b_pool_full.py --mimic-cxr-dir DIR --exclusion-union FILE.json [--benchmarks-dir $JUN_WORK/private/benchmarks]
  DIR holds mimic-cxr-reports.zip and mimic-cxr-2.0.0-split.csv (PhysioNet MIMIC-CXR / MIMIC-CXR-JPG 2.0.0)."""
import os, sys, json, re, csv, random, zipfile, hashlib, argparse, collections, statistics
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J  # noqa: E402
safeio.require_private_runner()
ap = argparse.ArgumentParser()
ap.add_argument('--mimic-cxr-dir', required=True, help='folder with mimic-cxr-reports.zip and mimic-cxr-2.0.0-split.csv')
ap.add_argument('--exclusion-union', required=True, help='JSON {native924: {subjects, studies}, old_quarantine: {subjects, studies}}')
ap.add_argument('--benchmarks-dir', default=os.path.join(_paths.WORK, 'private', 'benchmarks'))
A = ap.parse_args()
WORK = _paths.WORK
N_STUDIES, SEED = int(os.environ.get('G1B_N', '40000')), 20261030
SRC = A.mimic_cxr_dir
digits = lambda x: re.sub(r'\D', '', str(x or ''))
H = lambda s: hashlib.sha256(('jun2|' + s).encode()).hexdigest()[:16]
loose = lambda t: ' '.join(re.findall(r'[a-z0-9]+', (t or '').lower()))

u = json.load(open(A.exclusion_union))
ex_subj = {digits(x) for k in ('native924', 'old_quarantine') for x in u[k]['subjects']}
ex_study = {digits(x) for k in ('native924', 'old_quarantine') for x in u[k]['studies']}
bench_text = set()
for name in ('rexval', 'radevalx', 'radeval_expert'):
    for l in open(os.path.join(A.benchmarks_dir, f'private_{name}.jsonl')):
        r = json.loads(l)
        for k in ('reference', 'candidate'):
            if r.get(k): bench_text.add(loose(r[k]))
        for k in ('mimic_subject_id', 'subject_id'):
            if r.get(k): ex_subj.add(digits(r[k]))
        for k in ('mimic_study_id', 'study_id'):
            if r.get(k): ex_study.add(digits(r[k]))
v1 = [json.loads(l) for l in open(f'{WORK}/private/JUN2/pool/units.jsonl')]
v1_study = {x['study'] for x in v1}; v1_val_group = {x['group'] for x in v1 if x['split'] == 'val'}

split = {}
with open(f'{SRC}/mimic-cxr-2.0.0-split.csv') as f:
    for r in csv.DictReader(f):
        split[digits(r['study_id'])] = (r['split'], digits(r['subject_id']))
HDR = re.compile(r'^\s*([A-Z][A-Z /()]{2,40}):', re.M)


def sections(text):
    out, marks = {}, [(m.start(), m.end(), m.group(1).strip()) for m in HDR.finditer(text)]
    for i, (s, e, name) in enumerate(marks):
        body = text[e:marks[i + 1][0] if i + 1 < len(marks) else len(text)].strip()
        key = 'findings' if name.startswith('FINDING') else 'impression' if name in ('IMPRESSION', 'CONCLUSION', 'CONCLUSIONS') else None
        if key and body and key not in out: out[key] = body
    return out


cnt = collections.Counter(); bysubj = collections.defaultdict(list)
z = zipfile.ZipFile(f'{SRC}/mimic-cxr-reports.zip')
for n in z.namelist():
    m = re.search(r'p(\d+)/s(\d+)\.txt$', n)
    if not m: continue
    subj, st = m.group(1), m.group(2); cnt['reports'] += 1
    sp = split.get(st)
    if not sp or sp[0] != 'train': cnt['not_train'] += 1; continue
    if subj in ex_subj or st in ex_study: cnt['excluded_id'] += 1; continue
    if H(st) in v1_study: cnt['in_v1'] += 1; continue
    secs = sections(z.read(n).decode('utf-8', 'replace'))
    if any(loose(t) in bench_text for t in secs.values()): cnt['excluded_text'] += 1; continue
    if not secs: cnt['no_sections'] += 1; continue
    bysubj[subj].append((st, secs))
rng = random.Random(SEED); subs = sorted(bysubj); rng.shuffle(subs)
units, kinds, nsent, picked = [], collections.Counter(), [], 0
for subj in subs:
    if picked >= N_STUDIES: break
    g = H('subject|' + subj)
    sp = 'val' if (g in v1_val_group or int(H(subj), 16) % 20 == 0) else 'train'
    studies = sorted(bysubj[subj]); rng.shuffle(studies)
    for st, secs in studies[:2]:
        ok = {}
        for kind, t in secs.items():
            s = J.segment(t); nw = len(t.split())
            if not s or nw < 3 or nw > 260 or len(s) > 24 or t.count('___') > 4: cnt['skip_' + kind] += 1; continue
            ok[kind] = s
        if not ok: continue
        picked += 1
        for kind, s in ok.items():
            units.append({'uid': H(st + '|' + kind), 'study': H(st), 'group': g, 'split': sp, 'kind': kind, 'sents': s, 'has_pair_section': len(ok) == 2})
            kinds[(sp, kind)] += 1; nsent.append(len(s))
safeio.write_private(f'{WORK}/private/JUN2/pool/units_full.jsonl', units)
safeio.write_private(f'{WORK}/private/JUN2/pool/atomize_manifest_full.jsonl',
                    [{'pair_uid': x['uid'], 'numbered': '\n'.join(f'{i}. {s}' for i, s in enumerate(x['sents'], 1)), 'n': len(x['sents'])} for x in units])
res = {'counts': dict(cnt), 'eligible_subjects': len(bysubj), 'eligible_studies': sum(len(v) for v in bysubj.values()), 'picked_studies': picked,
       'units': len(units), 'units_by_split_kind': {f'{a}_{b}': n for (a, b), n in sorted(kinds.items())},
       'excluded_subjects': len(ex_subj), 'excluded_studies': len(ex_study), 'benchmark_texts': len(bench_text),
       'sentences_median': statistics.median(nsent), 'sentences_total': sum(nsent)}
safeio.write_agg(f'{WORK}/results/JUN2/G1b_pool_full.json', res)
safeio.agg(step='G1b', n=len(units), studies=picked)
