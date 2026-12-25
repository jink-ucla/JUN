#!/usr/bin/env python3
"""ReEvalMed (Li et al., EMNLP 2025; requires PhysioNet credentialed access): post hoc preparation after the test readout
(CPU, private; prints counts only). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1). The release stays where it was downloaded:
  --release DIR (required): the PhysioNet folder reevalmed/1.0.0/ (reevalmed_dataset.json, SHA256SUMS.txt)
1. Checks the files against SHA256SUMS.txt.
2. Splits reevalmed_dataset.json (20 significance groups x 21 GT-ME pairs) into
     private/JUN2/reevalmed/manifest.jsonl  label-free {pair_uid, set, reference = GT, candidate = ME, cluster = GT hash},
                                            sorted by pair_uid = 'reevalmed-' + 12 hex of sha256(GT, ME), which carries no
                                            label and no file position;
     private/JUN2/reevalmed/labels.jsonl    {pair_uid, significance 0-19, aspect, error_type} (mode 0400), to be read only by
                                            the declared scorer (p_reevalmed_score.py) after every system is scored.
3. Label-free exposure check of the GT passages (the reference texts) against JUN's development data:
     (a) exact section match (m_official_membership.text_sha256, raw and segmented) with every findings and impression
         section of a MIMIC-CXR source index (--source-index: the SQLite index of g1_pool.py, all splits; optional: without
         it this check is skipped, mimic_match is null and listed under missing_inputs), by official split, and whether
         the matched study is in JUN's pool (private/JUN2/pool/units.jsonl, study hash of g1_pool.py);
     (b) exact match with the unit texts of the pool (units.jsonl, units_full.jsonl) and with the reference or candidate
         of any row of the twelve A8 training builds the candidates trained on (private/JUN2/train/<tag>a8_{train,val}.jsonl,
         r_text_check.row_texts); the ME rewrites are checked the same way;
     (c) sentence overlap: GT sentences (jun2lib.segment, loose form) found among pool unit sentences, split by how many
         distinct pool studies hold the sentence (1-4: rare, >= 5: boilerplate, the rule of r_text_check.py).
   A GT passage is exposed if (a) puts its study in the pool or (b) matches it.
Writes private/JUN2/reevalmed/exposure.jsonl {pair_uid, exposed} and results/JUN2/REEVALMED_prep.json (counts and file
hashes; no text, no identifier). Paths are relative to $JUN_WORK.
  p_reevalmed_prep.py --release DIR [--source-index FILE.sqlite3]"""
import os, sys, re, json, glob, hashlib, sqlite3, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio, jun2lib as J, m_official_membership as MO, r_text_check as TC  # noqa: E402
safeio.require_private_runner()
OUT = f'{WORK}/private/JUN2/reevalmed'; RES = f'{WORK}/results/JUN2'
digits = lambda x: re.sub(r'\D', '', str(x or ''))
H = lambda s: hashlib.sha256(('jun2|' + s).encode()).hexdigest()[:16]          # g1_pool.py's study hash
ap = argparse.ArgumentParser()
ap.add_argument('--release', required=True, help='PhysioNet reevalmed/1.0.0 folder')
ap.add_argument('--source-index', help='optional SQLite MIMIC-CXR source index (all splits) for the section-match check')
a = ap.parse_args()
res = {'what': 'ReEvalMed post hoc preparation and exposure check (p_reevalmed_prep.py); counts only'}


def need(ok, why):
    if not ok:
        safeio.agg(step='reevalmed', status='refused', check=why); raise SystemExit(f'p_reevalmed_prep refused: {why}')


# ------------------------------------------------------------------------------------------------ 1. release check
sums = {}
for l in open(f'{a.release}/SHA256SUMS.txt'):
    p = l.split()
    if len(p) == 2: sums[p[1].lstrip('*')] = p[0]
ok = sum(hashlib.sha256(open(f'{a.release}/{f}', 'rb').read()).hexdigest() == h for f, h in sums.items() if os.path.exists(f'{a.release}/{f}'))
res['release'] = {'files_listed': len(sums), 'files_ok': ok, 'dataset_sha256': sums.get('reevalmed_dataset.json')}
need(ok == len(sums) and 'reevalmed_dataset.json' in sums, 'checksum')

# --------------------------------------------------------------------------------------------- 2. manifest + labels
groups = json.load(open(f'{a.release}/reevalmed_dataset.json'))
pairs, seen = [], collections.Counter()
for g in groups:
    for x in g['data']:
        gt, me = x['GT'], x['ME']
        u = 'reevalmed-' + hashlib.sha256((gt + '\x00' + me).encode()).hexdigest()[:12]
        seen[u] += 1
        if seen[u] > 1: u = f'{u}-{seen[u]}'
        pairs.append({'uid': u, 'gt': gt, 'me': me, 'sig': int(g['significance']), 'aspect': x.get('type'), 'error_type': x.get('error_type')})
pairs.sort(key=lambda p: p['uid'])
gts = sorted({p['gt'] for p in pairs}); cl = {t: hashlib.sha256(t.encode()).hexdigest()[:16] for t in gts}
os.umask(0o077); os.makedirs(OUT, exist_ok=True); os.chmod(OUT, 0o700)
man = [{'pair_uid': p['uid'], 'set': 'reevalmed', 'reference': p['gt'], 'candidate': p['me'], 'cluster': cl[p['gt']]} for p in pairs]
lab = [{'pair_uid': p['uid'], 'significance': p['sig'], 'aspect': p['aspect'], 'error_type': p['error_type']} for p in pairs]
for name, rows in (('manifest', man), ('labels', lab)):
    q = f'{OUT}/{name}.jsonl'
    if os.path.exists(q): os.chmod(q, 0o600)
    with open(q, 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
os.chmod(f'{OUT}/manifest.jsonl', 0o600); os.chmod(f'{OUT}/labels.jsonl', 0o400)
res['manifest'] = {'pairs': len(pairs), 'groups': len(groups), 'duplicate_pairs': sum(v - 1 for v in seen.values()), 'gt_passages': len(gts),
                   'me_unique': len({p['me'] for p in pairs}), 'me_equal_gt': sum(p['me'] == p['gt'] for p in pairs),
                   'sha256': {n: safeio.sha256_file(f'{OUT}/{n}.jsonl') for n in ('manifest', 'labels')}}

# ------------------------------------------------------------------------------------------------ 3. exposure check
hsh = lambda t: {MO.text_sha256(t), MO.seg_sha256(t)}
gt_h = {t: hsh(t) for t in gts}; me_h = {p['me']: hsh(p['me']) for p in pairs}
pool_studies = set()
for l in open(f'{WORK}/private/JUN2/pool/units.jsonl'):
    pool_studies.add(json.loads(l)['study'])
# (a) MIMIC-CXR sections of every split (--source-index); study ids are hashed and never leave this process
want = collections.defaultdict(set)
for t, hs in gt_h.items():
    for h in hs: want[h].add(t)
match = collections.defaultdict(list)
n_rows = 0
splits = collections.Counter()
if a.source_index:
    con = sqlite3.connect(f"file:{os.path.abspath(a.source_index)}?mode=ro", uri=True)
    for split, payload in con.execute('SELECT official_split, payload_json FROM sources'):
        n_rows += 1; r = json.loads(payload)
        for kind in ('findings', 'impression'):
            t = (r.get(kind) or '').strip()
            if not t: continue
            for h in (MO.text_sha256(t), MO.seg_sha256(t)):
                for g in want.get(h, ()):
                    match[g].append((split, kind, H(digits(r.get('study_id'))) in pool_studies))
    for t in gts:
        m = match.get(t)
        splits['unmatched' if not m else ('_and_'.join(sorted({s for s, _, _ in m})))] += 1
    res['mimic_match'] = {'source_rows': n_rows, 'gt_by_split': dict(splits),
                          'gt_matched_findings': sum(any(k == 'findings' for _, k, _ in match.get(t, [])) for t in gts),
                          'gt_study_in_pool': sum(any(p for _, _, p in match.get(t, [])) for t in gts)}
else:                                                              # no source index: check (a) skipped, reported
    res['mimic_match'] = None; res['missing_inputs'] = ['source_index']
# (b) pool unit texts and the A8 training builds
unit_h, sent_studies = set(), collections.defaultdict(set)
for name in ('units.jsonl', 'units_full.jsonl'):
    q = f'{WORK}/private/JUN2/pool/{name}'
    if not os.path.exists(q): continue
    for l in open(q):
        u = json.loads(l); unit_h.add(TC.unit_hash(u))
        for s in u.get('sents') or []: sent_studies[MO.loose(s)].add(u.get('study'))
train_h, builds, rows_n = set(), 0, 0
for tag in TC.TAGS.split(','):
    for part in ('train', 'val'):
        q = f'{WORK}/private/JUN2/train/{tag}a8_{part}.jsonl'
        if not os.path.exists(q): continue
        builds += 1
        for l in open(q):
            rt = TC.row_texts(json.loads(l)); rows_n += 1
            if rt: train_h.update(MO.text_sha256(x) for x in rt if x)
in_units = {t for t in gts if gt_h[t] & unit_h}; in_train = {t for t in gts if gt_h[t] & train_h}
res['jun_data'] = {'a8_build_files': builds, 'training_rows': rows_n, 'gt_in_pool_units': len(in_units), 'gt_in_training_rows': len(in_train),
                   'me_in_pool_units': sum(bool(h & unit_h) for h in me_h.values()), 'me_in_training_rows': sum(bool(h & train_h) for h in me_h.values())}
# (c) sentence overlap
cnt = collections.Counter()
per_gt_rare = {}
for t in gts:
    ss = [MO.loose(s) for s in J.segment(t)]; rare = 0
    for s in ss:
        k = len(sent_studies.get(s, ()))
        cnt['sentences'] += 1; cnt['absent' if k == 0 else ('rare_1to4' if k < 5 else 'boilerplate_5plus')] += 1; rare += 0 < k < 5
    per_gt_rare[t] = (rare, len(ss))
res['sentences'] = dict(cnt)
res['sentences']['gt_with_any_rare_sentence'] = sum(r > 0 for r, _ in per_gt_rare.values())
res['sentences']['gt_with_half_or_more_rare'] = sum(n and r / n >= 0.5 for r, n in per_gt_rare.values())
exposed = {t for t in gts if t in in_units or t in in_train or any(p for _, _, p in match.get(t, []))}
clean = [t for t in gts if t not in exposed]
with open(f'{OUT}/exposure.jsonl', 'w') as f:                     # per pair, for the clean-subset sensitivity analysis
    for p in pairs: f.write(json.dumps({'pair_uid': p['uid'], 'exposed': p['gt'] in exposed}) + '\n')
os.chmod(f'{OUT}/exposure.jsonl', 0o600)
res['exposure'] = {'gt_exposed': len(exposed), 'gt_clean': len(clean), 'pairs_on_clean_gt': sum(p['gt'] in set(clean) for p in pairs),
                   'clean_gt_by_split': dict(collections.Counter('unmatched' if not match.get(t) else '_and_'.join(sorted({s for s, _, _ in match[t]})) for t in clean))
                   if a.source_index else None}
safeio.write_agg(f'{RES}/REEVALMED_prep.json', res)
safeio.agg(step='reevalmed', task='prep', pairs=len(pairs), gt=len(gts), files_ok=ok, dup=res['manifest']['duplicate_pairs'], me_eq_gt=res['manifest']['me_equal_gt'])
if a.source_index:
    safeio.agg(step='reevalmed', task='mimic', rows=n_rows, findings=res['mimic_match']['gt_matched_findings'], in_pool=res['mimic_match']['gt_study_in_pool'],
              unmatched=splits.get('unmatched', 0))
else: safeio.agg(step='reevalmed', task='mimic', status='skipped')
safeio.agg(step='reevalmed', task='jun_data', builds=builds, rows=rows_n, gt_units=len(in_units), gt_train=len(in_train),
          me_units=res['jun_data']['me_in_pool_units'], me_train=res['jun_data']['me_in_training_rows'])
safeio.agg(step='reevalmed', task='exposure', exposed=len(exposed), clean=len(clean), clean_pairs=res['exposure']['pairs_on_clean_gt'],
          sents=cnt['sentences'], rare=cnt['rare_1to4'], boiler=cnt['boilerplate_5plus'], absent=cnt['absent'])
