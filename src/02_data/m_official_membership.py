#!/usr/bin/env python3
"""JUN2 official membership, benchmark exclusion and the test-set registry (CPU, private; run once, before any label is
read). Reads the three benchmark manifests that b_manifests.py built dev924 from (--benchmarks-dir, default
$JUN_WORK/private/benchmarks), keeping only pair ids, texts and subject/study ids (every other field, labels included,
is dropped on read). Writes (under $JUN_WORK)
  private/JUN2/manifests/official_membership.jsonl  {pair_uid, set} for the 924 official pairs; pair_uid as in dev924,
                                                    set rexval200 | radevalx100 | expert624 (the manifest it comes from)
  private/JUN2/mdev/bench_exclusion.jsonl           {kind, value, sets[, roles]}: kind subject | study (digit ids, as in
                                                    g1_pool.py), text_sha256 (text_sha256() of every reference and
                                                    candidate: training-pool exclusion and the A8 benchmark-text filter)
                                                    or text_sha256_seg (seg_sha256(), the form of jun2lib's segmented
                                                    sentences, only where it differs)
  results/JUN2/TEST_REGISTRY.json                   the official test sets: the three above; sets added later by
                                                    r_ingest_benchmark.py follow them
  results/JUN2/R0_official_membership.json          counts, file hashes, the dev924 join and cross-checks with G1, G1b, B1
                                                    (each cross-check runs only if its record exists)
Write-once: an existing output must be identical (the exclusion file may carry rows appended after this script's own
rows, for other sets); --force overwrites differing outputs instead of refusing. Counts only.
Registry-driven exclusion: every set of the results registry that this script did not add (sets of
r_ingest_benchmark.py) joins the exclusion file from its label-free manifests:
  the members' rows of its texts manifest (reference, candidate or text; subject_id / study_id where a row carries them)
  every row of each manifest its entry lists in exclusion_texts (label-free texts that are not test members, e.g. the
  RaTE-Eval train split; rows tagged scope non_member)
Rows not yet present (same kind, value and sets) are appended, so running this script and r_ingest_benchmark.py is
idempotent. The membership step tops the file up this way at its end; after an ingest run
  m_official_membership.py exclusion      (before the training data are filtered; results/JUN2/BENCH_EXCLUSION.json,
                                           counts only)
exclusion_gaps() reports, per registered set (base sets included), the member and non-member texts and ids that the
exclusion file lacks; r_text_check.py refuses unless every gap is 0.
Library (importing runs nothing): loose(), text_sha256(), seg_sha256(); registry(), official_sets(), entry(), members(),
texts(), update_registry(); exclusion_rows(), registry_exclusion(), append_exclusion(), exclusion_gaps(). A registry entry:
id, n_pairs, n_clusters, membership (rows {pair_uid, set}), texts (rows {pair_uid, reference, candidate}), label_parser
(used only by the label readouts), targets {primary, secondary}, definitions, statistic, estimand, bootstrap,
per_reader_loo (H5), strata, seal (a recorded field of the as-run registry), source, added_by[, exclusion_texts:
[private/... manifests]].
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  m_official_membership.py [exclusion] [--benchmarks-dir DIR] [--force]"""
import os, sys, re, json, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J  # noqa: E402
WORK = _paths.WORK
SETS = (('rexval', 'rexval200', 200), ('radevalx', 'radevalx100', 100), ('radeval_expert', 'expert624', 624))
KEEP = ('pair_id', 'reference', 'candidate', 'mimic_subject_id', 'subject_id', 'mimic_study_id', 'study_id')
MEM, EXC = 'private/JUN2/manifests/official_membership.jsonl', 'private/JUN2/mdev/bench_exclusion.jsonl'
DEV, REG = 'private/manifests/dev924.jsonl', 'results/JUN2/TEST_REGISTRY.json'
TEXT_KEYS, ID_KEYS = ('reference', 'candidate', 'text'), {'subject': ('mimic_subject_id', 'subject_id'), 'study': ('mimic_study_id', 'study_id')}
SELF = 'm_official_membership.py'
digits = lambda x: re.sub(r'\D', '', str(x or ''))
loose = lambda t: ' '.join(re.findall(r'[a-z0-9]+', (t or '').lower()))     # g1b_pool_full.py
SET_ID = re.compile(r'[a-z][a-z0-9_]{1,39}')
_STAT = {'statistic': 'kendall_tau_b', 'estimand': 'pooled (within-reference secondary)', 'bootstrap': 'cluster (reference), B 10000, seed 20261003'}
BASE = [dict(id='rexval200', source='rexval', n_pairs=200, n_clusters=50, membership=MEM, texts=DEV, label_parser='m_official_items',
             targets={'primary': 'y_total', 'secondary': ['y_sig']}, per_reader_loo=True, strata=[], seal='R0', added_by='m_official_membership.py',
             definitions={'y_total': 'six-reader mean of total errors (Yu et al. 2023)', 'y_sig': 'six-reader mean of clinically significant errors'}, **_STAT),
        dict(id='radevalx100', source='radevalx', n_pairs=100, n_clusters=100, membership=MEM, texts=DEV, label_parser='m_official_items',
             targets={'primary': 'y_total', 'secondary': ['y_sig']}, per_reader_loo=False, strata=[], seal='R0', added_by='m_official_membership.py',
             definitions={'y_total': 'consensus total errors over 8 categories, blank 0 (Calamida et al.)',
                          'y_sig': 'consensus significant errors over 8 categories, blank 0'}, **_STAT),
        dict(id='expert624', source='radeval_expert', n_pairs=624, n_clusters=208, membership=MEM, texts=DEV, label_parser='m_official_items',
             targets={'primary': 'y_sig', 'secondary': ['y_total']}, per_reader_loo=False, strata=['section', 'annotator'], seal='R0',
             added_by='m_official_membership.py',
             definitions={'y_sig': 'clinically significant errors over all 7 categories, blanks 0 (RadEval pooled endpoint)',
                          'y_total': 'total errors over 7 categories, blanks 0'}, **_STAT)]


def text_sha256(t):
    return hashlib.sha256(loose(t).encode('utf-8')).hexdigest()


def seg_sha256(t):
    """text_sha256 of the text as jun2lib.segment presents it (sentences joined by one space): headers and list numbers go."""
    return text_sha256(' '.join(J.segment(t or '')))


# ------------------------------------------------------------------------------------------------ test-set registry
def _private(rel):
    return isinstance(rel, str) and rel.startswith('private/') and '..' not in rel.split('/') and not os.path.isabs(rel)


def validate(reg):
    """ValueError unless reg is a registry: {version 1, sets: [entry, ...]} with unique valid ids and complete entries."""
    if not isinstance(reg, dict) or reg.get('version') != 1 or not isinstance(reg.get('sets'), list) or not reg['sets']: raise ValueError('not a registry')
    seen = set()
    for s in reg['sets']:
        if not isinstance(s, dict) or not SET_ID.fullmatch(str(s.get('id', ''))) or s['id'] in seen: raise ValueError('bad or repeated set id')
        seen.add(s['id']); t, d = s.get('targets') or {}, s.get('definitions') or {}
        if not (isinstance(s.get('n_pairs'), int) and s['n_pairs'] > 0 and _private(s.get('membership')) and _private(s.get('texts'))
                and isinstance(s.get('label_parser'), str) and s['label_parser'] and isinstance(s.get('statistic'), str)
                and isinstance(s.get('per_reader_loo'), bool) and t.get('primary') in d and isinstance(t.get('secondary', []), list)
                and all(x in d for x in t.get('secondary', []))):
            raise ValueError(f"incomplete registry entry {s['id']}")
        xt = s.get('exclusion_texts', [])
        if not isinstance(xt, list) or not all(_private(x) for x in xt): raise ValueError(f"registry entry {s['id']}: exclusion_texts are private/ manifests")
    return reg


def registry_path():
    return os.path.join(WORK, REG)


def registry(path=None):
    """The validated official test sets, in declared order (list of entries)."""
    with open(path or registry_path()) as f: return validate(json.load(f))['sets']


def official_sets(path=None):
    return [s['id'] for s in registry(path)]


def entry(set_id, path=None):
    for s in registry(path):
        if s['id'] == set_id: return s
    raise KeyError(f'{set_id} is not a registered official test set')


def _rows(rel):
    with open(os.path.join(WORK, rel)) as f: return [json.loads(l) for l in f if l.strip()]


def members(set_id, path=None):
    """pair_uids of a registered set in the order of its membership file (rows with set == set_id)."""
    return [r['pair_uid'] for r in _rows(entry(set_id, path)['membership']) if r.get('set') == set_id]


def texts(set_id, path=None):
    """{pair_uid: (reference, candidate)} for the members of a registered set (KeyError if one has no text row)."""
    m = members(set_id, path); t = {}
    for r in _rows(entry(set_id, path)['texts']):
        t.setdefault(r['pair_uid'], (r.get('reference'), r.get('candidate')))
    return {k: t[k] for k in m}


def update_registry(entries, path=None):
    """Add entries after the existing ones; an id already registered must carry an identical entry.
    Returns 'written' or 'kept'. The registry is a public aggregate (safeio.write_agg)."""
    p = path or registry_path()
    reg = validate(json.load(open(p))) if os.path.exists(p) else {'version': 1, 'sets': []}
    have = {s['id']: s for s in reg['sets']}; new = []
    for e in entries:
        e = json.loads(json.dumps(e))
        if e['id'] in have:
            if have[e['id']] != e: raise SystemExit(f"registry entry {e['id']} differs from the registered one (write-once)")
            continue
        new.append(e); have[e['id']] = e
    if not new: return 'kept'
    out = validate({'version': 1, 'sets': reg['sets'] + new})
    safeio.write_agg(p, out)
    return 'written'


# ------------------------------------------------------------------------------------------------ registry-driven exclusion
def exclusion_rows(set_id, rows, scope=None):
    """Exclusion rows {kind, value, sets: [set_id][, roles][, scope]} of label-free rows: subject / study ids (digits)
    where a row carries them, text_sha256 of every text field and text_sha256_seg where it differs from every raw hash."""
    ids = {'subject': set(), 'study': set()}; txt, seg = {}, {}
    for r in rows:
        for kind, keys in ID_KEYS.items():
            for k in keys:
                if digits(r.get(k)): ids[kind].add(digits(r[k]))
        for k in TEXT_KEYS:
            t = r.get(k)
            if isinstance(t, str) and t.strip(): txt.setdefault(text_sha256(t), set()).add(k); seg.setdefault(seg_sha256(t), set()).add(k)
    x = {'scope': scope} if scope else {}
    out = [{'kind': kind, 'value': v, 'sets': [set_id], **x} for kind in ('subject', 'study') for v in sorted(ids[kind])]
    out += [{'kind': 'text_sha256', 'value': h, 'sets': [set_id], 'roles': sorted(txt[h]), **x} for h in sorted(txt)]
    out += [{'kind': 'text_sha256_seg', 'value': h, 'sets': [set_id], 'roles': sorted(seg[h]), **x} for h in sorted(seg) if h not in txt]
    return out


def _label_free(rel):
    """Rows of a label-free manifest with only their pair id, text and id fields (every other field is dropped on read)."""
    keep = ('pair_uid',) + TEXT_KEYS + ID_KEYS['subject'] + ID_KEYS['study']
    return [{k: r[k] for k in keep if k in r} for r in _rows(rel)]


def set_rows(e):
    """(member rows of the texts manifest, rows of every exclusion_texts manifest) of a registry entry."""
    mem = {r['pair_uid'] for r in _rows(e['membership']) if r.get('set') == e['id']}
    return [r for r in _label_free(e['texts']) if r.get('pair_uid') in mem], [r for x in e.get('exclusion_texts', []) for r in _label_free(x)]


def registry_exclusion(path=None):
    """(rows, per-set counts) of every registered set this script did not add (the membership step writes the base sets' rows)."""
    out, per = [], {}
    for e in registry(path):
        if e.get('added_by') == SELF: continue
        rows, extra = set_rows(e)
        a = exclusion_rows(e['id'], rows); b = exclusion_rows(e['id'], extra, 'non_member') if extra else []
        out += a + b
        per[e['id']] = {'member_rows': len(rows), 'non_member_rows': len(extra), 'exclusion_rows': len(a) + len(b),
                        'sources': [{'file': x, 'sha256': safeio.sha256_file(os.path.join(WORK, x))} for x in dict.fromkeys([e['texts']] + list(e.get('exclusion_texts', [])))]}
    return out, per


def append_exclusion(rows):
    """Append the rows not yet present (same kind, value and sets); returns (appended, sha256 before, sha256 after).
    Do not run it concurrently with r_ingest_benchmark.py, which appends to the same file."""
    p = os.path.join(WORK, EXC)
    if not os.path.exists(p): raise SystemExit('no exclusion file: run the membership step of m_official_membership.py first')
    before = safeio.sha256_file(p)
    seen = {(r['kind'], r['value'], tuple(r.get('sets', []))) for r in _rows(EXC)}; new = []
    for r in rows:
        k = (r['kind'], r['value'], tuple(r['sets']))
        if k not in seen: seen.add(k); new.append(r)
    if new:
        with open(p, 'a') as f: f.write(''.join(json.dumps(r) + '\n' for r in new)); f.flush(); os.fsync(f.fileno())
    return len(new), before, safeio.sha256_file(p)


def exclusion_gaps(path=None, exc_path=None):
    """{set id: {texts, ids}}: per registered set (base sets included), the member and non-member texts whose raw or
    segmented hash, and the subject / study ids, that the exclusion file lacks under any set tag (all 0 = complete)."""
    exc = _rows(exc_path or EXC)
    th = {r['value'] for r in exc if r.get('kind') in ('text_sha256', 'text_sha256_seg')}
    iv = {(r['kind'], r['value']) for r in exc if r.get('kind') in ('subject', 'study')}
    out = {}
    for e in registry(path):
        if e.get('added_by') == SELF: rows = [{'reference': a, 'candidate': b} for a, b in texts(e['id'], path).values()]
        else: rows = sum(set_rows(e), [])
        mt = mi = 0
        for r in rows:
            for k in TEXT_KEYS:
                t = r.get(k)
                if isinstance(t, str) and t.strip(): mt += text_sha256(t) not in th or seg_sha256(t) not in th
            mi += sum(bool(digits(r.get(k))) and (kind, digits(r[k])) not in iv for kind, keys in ID_KEYS.items() for k in keys)
        out[e['id']] = {'texts': mt, 'ids': mi}
    return out


def topup():
    """Append the registry-driven rows of every set this script did not add; a summary with counts and hashes."""
    rows, per = registry_exclusion()
    added, before, after = append_exclusion(rows) if rows else (0, None, None)
    return {'sets': per, 'rows': len(rows), 'appended': added, 'sha256_before': before, 'sha256_after': after}


def main_exclusion():
    """m_official_membership.py exclusion: the registry-driven top-up after an ingest (before the training data are filtered)."""
    safeio.require_private_runner()
    try: registry()
    except (OSError, ValueError): safeio.agg(step='exclusion', status='refused', check='no_valid_registry'); raise SystemExit('no valid registry: run the membership step first')
    t = topup(); gaps = exclusion_gaps(); exc = _rows(EXC)
    res = {'exclusion': {'file': EXC, 'sha256': safeio.sha256_file(os.path.join(WORK, EXC)), 'rows': len(exc),
                         'rows_by_kind': dict(collections.Counter(str(r.get('kind')) for r in exc)),
                         'rows_non_member': sum(r.get('scope') == 'non_member' for r in exc), 'sets': sorted({x for r in exc for x in r.get('sets', [])})},
           'registry_exclusion': t, 'gaps': gaps, 'complete': not any(v['texts'] or v['ids'] for v in gaps.values()),
           'registry': {'file': REG, 'sha256': safeio.sha256_file(registry_path()), 'sets': official_sets()}, 'label_fields_read': 0,
           'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    safeio.write_agg(os.path.join(WORK, 'results/JUN2/BENCH_EXCLUSION.json'), res)
    for sid, c in t['sets'].items(): safeio.agg(step='exclusion', dataset=sid, n=c['member_rows'], extra=c['non_member_rows'], rows=c['exclusion_rows'])
    for sid, g in gaps.items(): safeio.agg(step='exclusion', dataset=sid, check='gaps', texts=g['texts'], ids=g['ids'])
    safeio.agg(step='exclusion', task='total', appended=t['appended'], complete=int(res['complete']))
    sys.exit(0 if res['complete'] else 3)


# ------------------------------------------------------------------------------------------------ the membership step
def read_manifest(path):
    rows = []
    for l in open(path):
        if l.strip(): r = json.loads(l); rows.append({k: r[k] for k in KEEP if k in r})
    return rows


def write_once(rel, rows, extra_ok=None, force=False):
    """Write rows, or keep an identical existing file. extra_ok(row) admits rows after ours (appended by an ingest).
    A differing existing file is refused, or overwritten with force=True (--force)."""
    p = os.path.join(WORK, rel)
    if os.path.exists(p):
        have = [json.loads(l) for l in open(p) if l.strip()]
        if have[:len(rows)] != rows or not all(extra_ok and extra_ok(r) for r in have[len(rows):]):
            if not force: raise SystemExit('an existing output differs (write-once; --force overwrites it)')
            os.remove(p); safeio.write_private(p, rows); return 'overwritten'
        return 'kept'
    safeio.write_private(p, rows); return 'written'


def aggregate(rel):
    p = os.path.join(WORK, rel)
    return json.load(open(p)) if os.path.exists(p) else None


def main(bench_dir, force=False):
    safeio.require_private_runner()
    mem, texts_, ins = [], {}, {}
    ids = {'subject': collections.defaultdict(set), 'study': collections.defaultdict(set)}
    txt = collections.defaultdict(lambda: (set(), set())); seg = collections.defaultdict(lambda: (set(), set()))
    for name, s, n in SETS:
        path = os.path.join(bench_dir, f'private_{name}.jsonl'); ins[name] = safeio.sha256_file(path)   # pair ids, texts and ids only
        rows = read_manifest(path); uid = [r['pair_id'] for r in rows]
        if len(rows) != n or len(set(uid)) != n or set(uid) & set(texts_): raise SystemExit(f'{s}: not {n} unique new pair ids')
        for r in rows:
            mem.append({'pair_uid': r['pair_id'], 'set': s}); texts_[r['pair_id']] = (r.get('reference'), r.get('candidate'))
            for kind, keys in (('subject', ('mimic_subject_id', 'subject_id')), ('study', ('mimic_study_id', 'study_id'))):
                for k in keys:
                    if r.get(k): ids[kind][digits(r[k])].add(s)
            for k in ('reference', 'candidate'):
                if r.get(k):
                    h = txt[text_sha256(r[k])]; h[0].add(s); h[1].add(k)
                    g = seg[seg_sha256(r[k])]; g[0].add(s); g[1].add(k)
    dpath = os.path.join(WORK, DEV)
    dev = [json.loads(l) for l in open(dpath) if l.strip()]
    if len({r['pair_uid'] for r in dev}) != len(dev) or len(dev) != len(texts_) \
            or any(texts_.get(r['pair_uid']) != (r.get('reference'), r.get('candidate')) for r in dev):
        raise SystemExit('dev924 pairs or texts differ from the benchmark manifests')
    exc = [{'kind': kind, 'value': v, 'sets': sorted(ids[kind][v])} for kind in ('subject', 'study') for v in sorted(ids[kind])]
    exc += [{'kind': 'text_sha256', 'value': h, 'sets': sorted(txt[h][0]), 'roles': sorted(txt[h][1])} for h in sorted(txt)]
    exc += [{'kind': 'text_sha256_seg', 'value': h, 'sets': sorted(seg[h][0]), 'roles': sorted(seg[h][1])} for h in sorted(seg) if h not in txt]
    base = {s for _, s, _ in SETS}
    ingested = lambda r: r.get('kind') in ('subject', 'study', 'text_sha256', 'text_sha256_seg') and bool(r.get('sets')) and not set(r['sets']) & base
    st = {'membership': write_once(MEM, mem, force=force), 'exclusion': write_once(EXC, exc, ingested, force=force), 'registry': update_registry(BASE)}
    top = topup() if any(e.get('added_by') != SELF for e in registry()) else None   # sets ingested before this run
    dsha = safeio.sha256_file(dpath); g1, g1b, b1 = (aggregate(x) for x in ('results/JUN2/G1_pool.json', 'results/JUN2/G1b_pool_full.json', 'results/B1/manifests.json'))
    checks = {'g1_subjects_studies': None if g1 is None else [g1.get('benchmark_subjects'), g1.get('benchmark_studies')] == [len(ids['subject']), len(ids['study'])],
              'g1b_texts': None if g1b is None else g1b.get('benchmark_texts') == len(txt),
              'b1_dev924_sha256': None if b1 is None else (b1.get('dev924') or {}).get('sha256') == dsha}
    by_set = collections.Counter(m['set'] for m in mem)
    res = {'pairs': len(mem), 'by_set': dict(by_set), 'subjects': len(ids['subject']), 'studies': len(ids['study']), 'texts': len(txt),
           'texts_seg_extra': sum(h not in txt for h in seg),
           'dev924': {'same_pairs_and_texts': True, 'same_order': [r['pair_uid'] for r in dev] == [m['pair_uid'] for m in mem], 'sha256': dsha},
           'checks': checks, 'inputs_sha256': ins, 'label_fields_read': 0,
           'outputs': {k: {'file': f, 'rows': len(r), 'status': st[k], 'sha256': safeio.sha256_file(os.path.join(WORK, f))}
                       for k, f, r in (('membership', MEM, mem), ('exclusion', EXC, exc))},
           'registry': {'file': REG, 'status': st['registry'], 'sets': official_sets(), 'sha256': safeio.sha256_file(registry_path())},
           'registry_exclusion': top,
           'text_norm': "sha256 of the UTF-8 bytes of g1b_pool_full.py's loose form: lower case, [a-z0-9]+ runs joined by one space",
           'text_norm_seg': 'the same of jun2lib.segment sentences joined by one space (rows text_sha256_seg, where it differs)',
           'ids': 'digits of mimic_subject_id or subject_id, mimic_study_id or study_id, as in g1_pool.py',
           'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    safeio.write_agg(os.path.join(WORK, 'results/JUN2/R0_official_membership.json'), res)
    for s, n in sorted(by_set.items()): safeio.agg(step='R0m', dataset=s, n=n)
    safeio.agg(step='R0m', pairs=len(mem), subjects=len(ids['subject']), studies=len(ids['study']), texts=len(txt), texts_seg=res['texts_seg_extra'],
              same_order=int(res['dev924']['same_order']))
    for k, v in checks.items(): safeio.agg(step='R0m', check=k, ok=-1 if v is None else int(v))
    for k, v in st.items(): safeio.agg(step='R0m', task=k, status=v)
    if top is not None: safeio.agg(step='R0m', task='registry_exclusion', sets=len(top['sets']), appended=top['appended'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(usage='m_official_membership.py [exclusion] [--benchmarks-dir DIR] [--force]')
    ap.add_argument('mode', nargs='?', choices=['exclusion'])
    ap.add_argument('--benchmarks-dir', default=os.path.join(WORK, 'private', 'benchmarks'),
                    help='folder of private_{rexval,radevalx,radeval_expert}.jsonl (build_benchmark_manifests.py)')
    ap.add_argument('--force', action='store_true', help='overwrite differing outputs of the membership step instead of refusing')
    a = ap.parse_args()
    if a.mode == 'exclusion': main_exclusion()
    else: main(a.benchmarks_dir, a.force)
