#!/usr/bin/env python3
"""JUN2 A8 benchmark-text filter (CPU, private; run after every registered benchmark is ingested and before the candidate
adapters are trained). Finds benchmark texts in the training data, label-free:
  benchmark side  the text_sha256 and text_sha256_seg rows of private/JUN2/mdev/bench_exclusion.jsonl: every reference and
                  candidate of every registered set, primary and secondary (all ReXVal candidates included), and the
                  non-member texts a set declares (exclusion_texts, e.g. the RaTE-Eval train split); the file must be
                  complete for the registry (m_official_membership.exclusion_gaps all 0), else exit 5 (run
                  m_official_membership.py exclusion first)
  boilerplate     a benchmark text whose hash equals the unit text of at least BOILER_MIN = 5 distinct
                  MIMIC-CXR train-split studies of our pool (private/JUN2/pool/units.jsonl and units_full.jsonl, both
                  official-train studies; a unit text is its segmented sentences joined by one space); listed only as
                  sha256 values, never printed. A pool file that is absent is recorded (boilerplate.pool_missing): fewer
                  pool studies only shrink the boilerplate set, so more rows are dropped
  training side   the v1-pool unit texts (report only), and the reference and the candidate of every row of every
                  training build (private/JUN2/train/<tag>_train.jsonl and <tag>_val.jsonl): JL2 rows give the [R*] / [C*]
                  sentences of the user message, ENUM rows (g5_enum.py) the two texts of the frozen ENUM task prompt,
                  manifest rows their reference / candidate fields
each normalized as m_official_membership.text_sha256 (g1b_pool_full.py's loose form). A row matches when its reference or
its candidate equals a benchmark text. It is dropped when one of its matched texts is not boilerplate, and kept (counted
as a boilerplate match) when every matched text is boilerplate. Without --write a row to drop exits 3. With --write
SUFFIX a build with rows to drop is written again without them as <tag><SUFFIX>_{train,val}.jsonl (write-once), re-checked
to 0 rows to drop, and its sha256 recorded: the filtered tags are the ones to train on. Writes
results/JUN2/R2_bench_text_check.json (counts of matched, dropped and kept-boilerplate rows per build, the boilerplate
sha256 list, and the sha256 of every file read or written); prints counts only. No label source is read.
  r_text_check.py [--builds v1,v1a2x,...] [--units units.jsonl[,units_full.jsonl]] [--pool units.jsonl,units_full.jsonl]
                  [--write a8] [--allow-missing]
  --builds (alias --tags) defaults to the as-run list of training builds; --pool names files under
  $JUN_WORK/private/JUN2/pool (default units.jsonl,units_full.jsonl).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Exit codes: 0 clean or filtered, 2 a build is missing, 3 rows to drop without --write, 4 a row whose texts cannot be
recovered, 5 the exclusion file lacks texts or ids of a registered set."""
import os, sys, re, json, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, m_official_membership as MO  # noqa: E402
WORK = _paths.WORK; P = f'{WORK}/private/JUN2'
TAGS = 'v1,v1a2x,v1e,rv1n,rv1ng2,rv1ng3,rv1g2,rv1g3,rv1a2xg2,rv1a2xg3,rv1d,rv1a2xd'   # the as-run training builds
BOILER_MIN = 5                                                     # distinct MIMIC-CXR train-split studies of the pool
_R, _C = re.compile(r'^\[R\d+\] (.*)$', re.M), re.compile(r'^\[C\d+\] (.*)$', re.M)
ENUM = None


def enum_re():
    """The frozen ENUM task prompt (as g5_enum.py fills it) with its two text slots as groups."""
    global ENUM
    if ENUM is None:
        with open(os.path.join(_paths.PROMPTS, 'prompt_enum_v1.txt')) as f: task = f.read()
        pre, rest = task.split('{reference}', 1); mid, post = rest.split('{candidate}', 1)
        ENUM = re.compile(re.escape(pre) + r'(.*?)' + re.escape(mid) + r'(.*)' + re.escape(post) + r'\Z', re.S)
    return ENUM


def row_texts(r):
    """(reference, candidate) of a training or manifest row, or None if neither can be recovered."""
    if isinstance(r.get('messages'), list):
        u = next((m.get('content') for m in r['messages'] if isinstance(m, dict) and m.get('role') == 'user'), None)
        if not isinstance(u, str): return None
        m = enum_re().match(u)
        if m: return m.group(1), m.group(2)
        R, C = _R.findall(u), _C.findall(u)
        return (' '.join(R), ' '.join(C)) if R or C else None
    if isinstance(r.get('jun_input'), str):
        R, C = _R.findall(r['jun_input']), _C.findall(r['jun_input'])
        return (' '.join(R), ' '.join(C)) if R or C else None
    if isinstance(r.get('reference'), str) or isinstance(r.get('candidate'), str): return r.get('reference') or '', r.get('candidate') or ''
    return None


def load(path):
    with open(path) as f: return [json.loads(l) for l in f if l.strip()]


def unit_hash(u):
    return MO.text_sha256(' '.join(u.get('sents') or []))


def boilerplate(pool, B):
    """(set of benchmark text hashes that are boilerplate, {hash: distinct pool studies}) from the pool units."""
    st = collections.defaultdict(set)
    for rows in pool.values():
        for u in rows:
            h = unit_hash(u)
            if h in B and u.get('study'): st[h].add(u['study'])
    return {h for h, s in st.items() if len(s) >= BOILER_MIN}, {h: len(s) for h, s in st.items()}


def check_rows(rows, B, BP=frozenset()):
    """Counts and the indices of the rows to drop (a matched text that is not boilerplate)."""
    c = dict(rows=len(rows), ref_matches=0, cand_matches=0, rows_matched=0, rows_dropped=0, rows_kept_boilerplate=0); drop, hs, hb = [], set(), set()
    for i, r in enumerate(rows):
        t = row_texts(r)
        if t is None: c['unparsed'] = c.get('unparsed', 0) + 1; continue
        hr, hc = MO.text_sha256(t[0]), MO.text_sha256(t[1])
        mr, mc = bool(t[0]) and hr in B, bool(t[1]) and hc in B
        c['ref_matches'] += mr; c['cand_matches'] += mc
        if not (mr or mc): continue
        hit = {h for h, m in ((hr, mr), (hc, mc)) if m}; hs |= hit; c['rows_matched'] += 1
        if hit - BP: drop.append(i)
        else: c['rows_kept_boilerplate'] += 1; hb |= hit
    c.update(rows_dropped=len(drop), distinct_texts_matched=len(hs), distinct_boilerplate_texts_matched=len(hb))
    return c, drop


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--builds', '--tags', dest='tags', default=TAGS, help='comma list of training build tags (default: the as-run list)'); ap.add_argument('--units', default='units.jsonl'); ap.add_argument('--write')
    ap.add_argument('--pool', default='units.jsonl,units_full.jsonl')
    ap.add_argument('--exclusion', default=f'{P}/mdev/bench_exclusion.jsonl'); ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--out', default='results/JUN2/R2_bench_text_check.json')
    a = ap.parse_args()
    if a.write is not None and not re.fullmatch(r'[a-z0-9]{1,8}', a.write): raise SystemExit('--write takes a short lower-case suffix')
    exc = load(a.exclusion); B = {r['value'] for r in exc if r.get('kind') in ('text_sha256', 'text_sha256_seg')}
    if not B: raise SystemExit('the exclusion file holds no benchmark text hash')
    try: gaps = MO.exclusion_gaps(exc_path=a.exclusion)
    except (OSError, ValueError, KeyError): gaps = None
    res = {'exclusion': {'sha256': safeio.sha256_file(a.exclusion), 'text_hashes': len(B), 'sets': sorted({s for r in exc for s in r.get('sets', [])}),
                         'non_member_text_hashes': len({r['value'] for r in exc if r.get('scope') == 'non_member' and r.get('kind') in ('text_sha256', 'text_sha256_seg')}),
                         'gaps': gaps, 'registry_sha256': safeio.sha256_file(MO.registry_path()) if os.path.exists(MO.registry_path()) else None},
           'units': {}, 'builds': {}, 'missing': []}
    if gaps is None or any(v['texts'] or v['ids'] for v in gaps.values()):
        res['status'] = 'exclusion_incomplete'; safeio.write_agg(os.path.join(WORK, a.out), res)
        safeio.agg(step='A8', status='refused', check='exclusion_incomplete'); sys.exit(5)
    pool, pool_info, pool_missing = {}, {}, []
    for u in [x for x in a.pool.split(',') if x]:
        p = f'{P}/pool/{u}'
        if not os.path.exists(p): pool_missing.append(u); continue
        pool[u] = load(p); pool_info[u.replace('.jsonl', '')] = {'sha256': safeio.sha256_file(p), 'units': len(pool[u]),
                                                                  'studies': len({x.get('study') for x in pool[u] if x.get('study')})}
    BP, nstudy = boilerplate(pool, B)
    res['boilerplate'] = {'rule': f'a benchmark text equal (loose-normalized) to the unit text of >= {BOILER_MIN} distinct MIMIC-CXR train-split studies of the pool (A8 boilerplate rule)',
                          'min_studies': BOILER_MIN, 'pool': pool_info, 'pool_missing': pool_missing, 'texts': len(BP),
                          'benchmark_texts_in_pool': len(nstudy), 'text_sha256_chunks': [sorted(BP)[i:i + 200] for i in range(0, len(BP), 200)],
                          'text_sha256_listing': hashlib.sha256(''.join(h + '\n' for h in sorted(BP)).encode()).hexdigest(),
                          'note': 'sha256 of each loose-normalized boilerplate text (m_official_membership.text_sha256), sorted, in chunks of at most 200 '
                                  '(the leak gate caps list length); the texts are never written or printed'}
    for u in [x for x in a.units.split(',') if x]:
        p = f'{P}/pool/{u}'
        if not os.path.exists(p):
            if a.allow_missing: res['missing'].append(u); continue
            raise SystemExit(2)
        rows = pool[u] if u in pool else load(p); k = collections.Counter()
        for r in rows:
            h = unit_hash(r)
            if h in B: k['matched'] += 1; k['matched_' + str(r.get('kind'))] += 1; k['matched_boilerplate'] += h in BP
        res['units'][u.replace('.jsonl', '')] = {'sha256': safeio.sha256_file(p), 'units': len(rows), **k}
        safeio.agg(step='A8', task='pool', n=len(rows), matched=k['matched'], boilerplate=k['matched_boilerplate'])
    total = dropped = kept = unparsed = 0
    for tag in [x for x in a.tags.split(',') if x]:
        fs = {s: f'{P}/train/{tag}_{s}.jsonl' for s in ('train', 'val')}
        if not all(os.path.exists(p) for p in fs.values()):
            if a.allow_missing: res['missing'].append(tag); continue
            safeio.agg(step='A8', status='refused', check='missing_build'); raise SystemExit(2)
        out, hits, data = {'rows_matched': 0, 'rows_dropped': 0, 'rows_kept_boilerplate': 0}, {}, {}
        for s, p in fs.items():
            data[s] = load(p); c, hits[s] = check_rows(data[s], B, BP); c['sha256'] = safeio.sha256_file(p); out[s] = c
            for k in ('rows_matched', 'rows_dropped', 'rows_kept_boilerplate'): out[k] += c[k]
            unparsed += c.get('unparsed', 0)
        total += out['rows_matched']; dropped += out['rows_dropped']; kept += out['rows_kept_boilerplate']; out['filtered'] = None
        if out['rows_dropped'] and a.write is not None:
            nt, fo = tag + a.write, {}
            for s in fs:
                drop = set(hits[s]); keep = [r for i, r in enumerate(data[s]) if i not in drop]
                q = f'{P}/train/{nt}_{s}.jsonl'
                if os.path.exists(q):
                    if load(q) != keep: raise SystemExit('an existing filtered build differs (write-once)')
                else: safeio.write_private(q, keep)
                c2, _ = check_rows(load(q), B, BP)
                if c2['rows_dropped']: raise SystemExit('a filtered build still has rows to drop')
                fo[s] = {'rows': len(keep), 'dropped': len(drop), 'kept_boilerplate': c2['rows_kept_boilerplate'], 'sha256': safeio.sha256_file(q)}
            out['filtered'] = {'tag': nt, **fo}
        res['builds'][tag] = out
        safeio.agg(step='A8', task=tag, n=out['train']['rows'] + out['val']['rows'], matched=out['rows_matched'], dropped=out['rows_dropped'],
                  kept_boilerplate=out['rows_kept_boilerplate'], filtered=int(out['filtered'] is not None))
    res.update(total_rows_matched=total, total_rows_dropped=dropped, total_rows_kept_boilerplate=kept, unparsed_rows=unparsed,
               status='unparsed_rows' if unparsed else 'clean' if dropped == 0 else 'filtered' if a.write is not None else 'matched',
               normalization="m_official_membership.text_sha256 (g1b_pool_full.py loose form) of each text; benchmark side raw and segmented forms",
               code_sha256=safeio.sha256_file(os.path.abspath(__file__)))
    safeio.write_agg(os.path.join(WORK, a.out), res)
    safeio.agg(step='A8', task='total', matched=total, dropped=dropped, kept_boilerplate=kept, boilerplate_texts=len(BP), unparsed=unparsed, status=res['status'])
    sys.exit(4 if unparsed else 3 if dropped and a.write is None else 0)


if __name__ == '__main__':
    main()
