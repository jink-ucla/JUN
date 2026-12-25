#!/usr/bin/env python3
"""JUN2 MDEV reserve and feasibility (CPU, private). The reserve R holds the MIMIC-CXR train-split patients outside the v1
training pool and every benchmark connection; references and candidates come from disjoint patient halves (R_ref,
R_corpus). Rules, at patient level unless stated:
  X1 a study outside the official train split
  X2 the exclusion union of an earlier source index (--exclusion-union: keys native924, old_quarantine, exposed_casebook,
     each {subjects, studies})
  X3 a benchmark subject or study (bench_exclusion.jsonl)  X4 section whose text equals a benchmark text (section level)
  X5 a v1-pool study (--pool), or a study in a source group of the v1 pool (--source-index; patients joined there by
     identical reports)
  X6 (i) a reason in {duplicate: connected_to_excluded_subject_or_duplicate_report, quarantine: old_quarantine,
     ReFiSco: current_refisco} on any study the source metadata indexes (--source-metadata); (ii)/(iii) the ReFiSco
     pairs and the MIMIC evaluation populations of earlier studies (--exclude-lists NAME=PATH ..., recorded with their
     hashes)
  X7 references only: a section whose text equals a v1-pool section (candidates are kept and counted)
  X8 a FINDINGS or IMPRESSION/CONCLUSION body (g1b_pool_full.sections), 3-260 words, <= 24 sentences, <= 4 blanks
The source index, source metadata and exclusion union were files of an earlier project of the authors (see docs/DATA.md).
When every list is supplied, the rules apply as run. A missing list is refused unless --allow-missing-exclusions; the
output JSON then records the rules that were skipped (skipped_rules).
Views: imp = random impressions; fnd = findings and impressions at RadEval Expert's published 148:60 mix, and lc =
findings, both in equal thirds of R's own word-count tertiles per section type; +50% references per cell as the extension
reserve. One reference per patient (a random study of it with the needed section). Gate: stop if |R| < 10000
patients; every cell needs R_ref capacity >= 1.5 x its main quota and the joint draw must fill every cell, else the R_ref
share rises by 0.05 up to 0.30, else the minimal design. X6 applies in full by default: a failing gate stops (exit 3, 4
or 5) and reports the exclusion counts; nothing is relaxed here (a narrower --x6-reasons is recorded as x6_literal
false). bench_exclusion.jsonl may grow as official sets are ingested: its rows are counted by kind, and late_exclusion()
lets r_mdev_build.py and r_mdev_k.py re-apply X3/X4 with the file as it is then. Counts only.
  r_mdev_reserve.py --mimic-cxr-dir DIR --source-index F --source-metadata F --exclusion-union F --exclude-lists N=P ...
                    --seed 20261102 --ref-share 0.15 --min-ref-patients 2880
  DIR holds mimic-cxr-reports.zip and mimic-cxr-2.0.0-split.csv (r_mdev_build.py and r_mdev_k.py take the same option).
Writes private/JUN2/mdev/reserve_sections.jsonl (every eligible R section with its half, tertile and X7 flag),
private/JUN2/mdev/mdev_refs.jsonl (the drawn references) and results/JUN2/R1_feasibility.json (under $JUN_WORK).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, re, csv, json, zipfile, sqlite3, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J  # noqa: E402
from m_official_membership import loose, text_sha256  # noqa: E402
WORK = _paths.WORK
H = lambda s: hashlib.sha256(('jun2|' + s).encode()).hexdigest()[:16]      # g1_pool / g1b_pool_full namespace
KINDS = ('impression', 'findings')
X6_V32 = {'connected_to_excluded_subject_or_duplicate_report': 'duplicate', 'old_quarantine': 'quarantine', 'current_refisco': 'refisco'}
V32_SHORT = {'connected_to_excluded_subject_or_duplicate_report': 'closure', 'historical_used_or_dev': 'historical', 'current_refisco': 'refisco',
             'old_quarantine': 'quarantine', 'native924': 'native924', 'exposed_casebook': 'casebook', 'not_official_train': 'not_train',
             'empty_source': 'empty', 'uncertain_master_section_ancestry': 'uncertain_ancestry'}
X2_KEYS = ('native924', 'old_quarantine', 'exposed_casebook')
DESIGNS = {'recommended': {'imp': {'impression': 300}, 'fnd': {'findings': 356, 'impression': 144}, 'lc': {'findings': 800}},
           'minimal': {'imp': {'impression': 150}, 'fnd': {'findings': 178, 'impression': 72}, 'lc': {'findings': 400}}}
STRATIFIED, EXT, CELL_MIN = ('fnd', 'lc'), 0.5, 1.5
HDR = re.compile(r'^\s*([A-Z][A-Z /()]{2,40}):', re.M)


def idn(x):
    s = str(x if x is not None else '').strip()
    return re.sub(r'\D', '', s[:-2] if s.endswith('.0') else s)


def Hk(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()


def sections(text):
    """g1b_pool_full.sections: FINDINGS / IMPRESSION / CONCLUSION(S) bodies, first of each kind."""
    out, marks = {}, [(m.start(), m.end(), m.group(1).strip()) for m in HDR.finditer(text)]
    for i, (s, e, name) in enumerate(marks):
        body = text[e:marks[i + 1][0] if i + 1 < len(marks) else len(text)].strip()
        key = 'findings' if name.startswith('FINDING') else 'impression' if name in ('IMPRESSION', 'CONCLUSION', 'CONCLUSIONS') else None
        if key and body and key not in out: out[key] = body
    return out


def x8(text):
    """None if the section passes X8, else the reason."""
    s, nw = J.segment(text), len(text.split())
    if not s: return 'no_sentence'
    if nw < 3 or nw > 260: return 'words'
    if len(s) > 24: return 'sentences'
    if text.count('___') > 4: return 'blanks'
    return None


def norm_key(sents):
    """X7 comparison key: loose form of the segmented sentences (list numbers and headers removed on both sides)."""
    return hashlib.sha256(loose(' '.join(sents)).encode()).hexdigest()


def cuts(words):
    """Tertile cut points of R's word counts: third = (w >= c1) + (w >= c2)."""
    w = sorted(words); n = len(w)
    return [w[n // 3], w[(2 * n) // 3]] if n else [0, 0]


def cells_of(design):
    out = []
    for view in ('imp', 'fnd', 'lc'):
        for kind, q in design[view].items():
            e = int(round(q * EXT))
            if view in STRATIFIED:
                for t in range(3):
                    out.append({'name': f'{view}.{kind}.t{t + 1}', 'view': view, 'kind': kind, 'third': t,
                                'main': q // 3 + (t < q % 3), 'ext': e // 3 + (t < e % 3)})
            else:
                out.append({'name': f'{view}.{kind}.any', 'view': view, 'kind': kind, 'third': -1, 'main': q, 'ext': e})
    return out


def elig(secs, c):
    return [s for s in secs.get(c['kind'], []) if not s['v1text'] and (c['third'] < 0 or s['third'] == c['third'])]


def augment(target, assign, el):
    """One augmenting path from cell `target` to a free patient (BFS over cells); moves patients along it."""
    prev, q = {target: None}, collections.deque([target])
    while q:
        c = q.popleft()
        for p in el[c]:
            cur = assign.get(p)
            if cur == c: continue
            if cur is None:
                assign[p] = c; x = c
                while prev[x] is not None:
                    parent, mover = prev[x]; assign[mover] = parent; x = parent
                return True
            if cur not in prev: prev[cur] = (c, p); q.append(cur)
    return False


def draw(refpats, bypat, cells, seed):
    """Joint draw: one reference per patient, every cell filled to main + ext. Greedy over cells in order of slack (patients
    in keyed-hash order), then augmenting paths for any shortfall. Within a cell the first `main` patients in hash order
    form the main set; each patient's section is the eligible one with the smallest keyed hash."""
    order = sorted(refpats, key=lambda p: Hk(seed, 'refpat', p))
    el = {c['name']: [p for p in order if elig(bypat[p], c)] for c in cells}
    need = {c['name']: c['main'] + c['ext'] for c in cells}
    corder = sorted(cells, key=lambda c: (len(el[c['name']]) - need[c['name']], c['name']))
    assign, filled, aug = {}, collections.Counter(), 0
    for c in corder:
        n = c['name']
        for p in el[n]:
            if filled[n] >= need[n]: break
            if p not in assign: assign[p] = n; filled[n] += 1
    for c in corder:
        n = c['name']
        while filled[n] < need[n] and augment(n, assign, el): filled[n] += 1; aug += 1
    rank = {p: i for i, p in enumerate(order)}; refs = []
    for c in cells:
        ps = sorted((p for p, n in assign.items() if n == c['name']), key=rank.get)
        for i, p in enumerate(ps):
            s = min(elig(bypat[p], c), key=lambda s: Hk(seed, 'refsec', s['uid']))
            refs.append({'ref_uid': s['uid'], 'pk': p, 'view': c['view'], 'kind': c['kind'], 'third': s['third'], 'cell': c['name'],
                         'part': 'main' if i < c['main'] else 'ext', 'order': Hk(seed, 'order', s['uid'])[:16], 'text': s['text']})
    complete = all(filled[c['name']] == need[c['name']] for c in cells)
    return sorted(refs, key=lambda r: (r['part'] != 'main', r['order'])), complete, aug, {c['name']: len(el[c['name']]) for c in cells}


def quant(v):
    v = sorted(v)
    return {f'p{p}': v[min(len(v) - 1, int((len(v) - 1) * p / 100))] for p in (10, 25, 50, 75, 90)} if v else {}


def late_exclusion(bench_path, split_csv):
    """X3/X4 sets of bench_exclusion.jsonl as it is now, in the hashed namespace of reserve_sections.jsonl: patient keys
    (H('subject|' + id), from subject rows and, through the split CSV, from study rows), study keys (H(id)) and text keys
    (text_sha256). An official set ingested after the reserve was drawn is then still excluded from the references
    (r_mdev_build.py and r_mdev_k.py stop), the candidate corpus and the K donors; with the file the reserve used, nothing
    matches.
    Study ids absent from the MIMIC-CXR split (non-MIMIC sets) are counted as unmapped, as in X3."""
    rows = [json.loads(l) for l in open(bench_path) if l.strip()]
    subj = {idn(r['value']) for r in rows if r.get('kind') == 'subject'}
    st = {idn(r['value']) for r in rows if r.get('kind') == 'study'}
    m = {}
    if st:
        if not split_csv or not os.path.exists(split_csv): raise SystemExit('late exclusion: the MIMIC-CXR split CSV is needed to map study rows (--mimic-cxr-dir or --split-csv)')
        with open(split_csv) as f:
            for r in csv.DictReader(f): m[idn(r['study_id'])] = idn(r['subject_id'])
    subj |= {m[s] for s in st if s in m}
    return {'pk': {H('subject|' + s) for s in subj if s}, 'study': {H(s) for s in st if s},
            'text': {r['value'] for r in rows if r.get('kind') == 'text_sha256'},
            'counts': {'rows_by_kind': dict(collections.Counter(str(r.get('kind')) for r in rows)), 'unmapped_studies': sum(s not in m for s in st if s)},
            'sha256': safeio.sha256_file(bench_path)}


def late_hit(s, late):
    """A reserve section (pk, study, key), or a reference row (pk, text), that the current exclusion file excludes (X3 or X4)."""
    return s.get('pk') in late['pk'] or s.get('study') in late['study'] or (s.get('key') or text_sha256(s['text'])) in late['text']


def mimic_args(ap):
    """--mimic-cxr-dir and --split-csv, shared by r_mdev_reserve.py, r_mdev_build.py and r_mdev_k.py."""
    ap.add_argument('--mimic-cxr-dir', help='folder with mimic-cxr-reports.zip and mimic-cxr-2.0.0-split.csv (PhysioNet MIMIC-CXR 2.0.0)')
    ap.add_argument('--split-csv', help='default: <mimic-cxr-dir>/mimic-cxr-2.0.0-split.csv')


def mimic_file(a, given, name):
    """An explicit path, else <mimic-cxr-dir>/<name>, else None."""
    return given or (os.path.join(a.mimic_cxr_dir, name) if a.mimic_cxr_dir else None)


def rows(path):
    """An evaluation population: JSONL rows with subject / study id fields, or a JSON list of subject ids or rows."""
    o = json.load(open(path)) if path.endswith('.json') else [json.loads(l) for l in open(path) if l.strip()]
    if not isinstance(o, list): raise SystemExit('an evaluation population file is not a list of rows or ids')
    o = [x if isinstance(x, dict) else {'subject_id': x} for x in o]
    if not all(any(x.get(k) is not None for k in ('subject_id', 'mimic_subject_id', 'study_id', 'mimic_study_id')) for x in o):
        raise SystemExit('an evaluation population row carries no subject or study id')
    return o


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261102); ap.add_argument('--ref-share', type=float, default=0.15)
    ap.add_argument('--ref-share-max', type=float, default=0.30); ap.add_argument('--min-ref-patients', type=int, default=2880)
    ap.add_argument('--min-reserve', type=int, default=10000); ap.add_argument('--design', default='', help='JSON override of DESIGNS')
    ap.add_argument('--x6-reasons', default='duplicate,quarantine,refisco', help='X6(i) reasons of the source metadata (default: all three)')
    mimic_args(ap); ap.add_argument('--reports-zip', help='default: <mimic-cxr-dir>/mimic-cxr-reports.zip')
    ap.add_argument('--source-index', help='X5: SQLite source index, table sources(study_id, source_group_id)')
    ap.add_argument('--source-metadata', help='X6(i): JSONL rows {subject_id, study_id, exclusion_reasons}')
    ap.add_argument('--exclusion-union', help='X2: JSON {native924|old_quarantine|exposed_casebook: {subjects, studies}}')
    ap.add_argument('--exclude-lists', nargs='+', default=[], metavar='NAME=PATH',
                    help='X6(ii)/(iii): earlier evaluation populations, JSONL rows with subject/study ids or a JSON list of subject ids')
    ap.add_argument('--allow-missing-exclusions', action='store_true', help='skip the rules of a list not supplied (recorded in skipped_rules)')
    ap.add_argument('--pool', '--v1-units', dest='v1_units', default=f'{WORK}/private/JUN2/pool/units.jsonl', help='the v1 pool units (g1_pool.py)')
    ap.add_argument('--bench', default=f'{WORK}/private/JUN2/mdev/bench_exclusion.jsonl')
    ap.add_argument('--battery-refs', default=f'{WORK}/private/B3/refs_mimic.jsonl')
    ap.add_argument('--battery-uid-key', '--battery-key', dest='battery_key', default=f'{WORK}/private/B3/uid_key.bin')
    ap.add_argument('--out-dir', default=f'{WORK}/private/JUN2/mdev'); ap.add_argument('--agg', default=f'{WORK}/results/JUN2/R1_feasibility.json')
    a = ap.parse_args()
    a.split_csv = mimic_file(a, a.split_csv, 'mimic-cxr-2.0.0-split.csv'); a.reports_zip = mimic_file(a, a.reports_zip, 'mimic-cxr-reports.zip')
    if not (a.split_csv and a.reports_zip): raise SystemExit('give --mimic-cxr-dir (or --split-csv and --reports-zip)')
    designs = json.loads(a.design) if a.design else DESIGNS
    x6 = {k: v for k, v in X6_V32.items() if v in a.x6_reasons.split(',')}
    if len(x6) != len(set(a.x6_reasons.split(','))): raise SystemExit('unknown --x6-reasons name')
    pops = [x.split('=', 1) if '=' in x else (os.path.splitext(os.path.basename(x))[0], x) for x in a.exclude_lists]
    if len({n for n, _ in pops}) != len(pops): raise SystemExit('--exclude-lists names must be unique')
    missing = [n for n, p in pops if not os.path.exists(p)]
    if missing: raise SystemExit('missing evaluation population files: ' + ','.join(missing))
    lists = {'x2_union': a.exclusion_union, 'x5_v1_group': a.source_index, 'x6_v32': a.source_metadata, 'x6_pop': pops}
    skipped = sorted(k for k, v in lists.items() if not v or (isinstance(v, str) and not os.path.exists(v)))
    if skipped and not a.allow_missing_exclusions:
        raise SystemExit('exclusion lists not supplied for rules ' + ','.join(skipped) + ' (or pass --allow-missing-exclusions)')
    ins = {'split_csv': a.split_csv, 'reports_zip': a.reports_zip, 'v32_index': a.source_index,
           'v32_meta': a.source_metadata, 'v32_union': a.exclusion_union,
           'v1_units': a.v1_units, 'bench': a.bench, **{'pop_' + n: p for n, p in pops}}
    ins = {k: p for k, p in ins.items() if p and os.path.exists(p) or k in ('split_csv', 'reports_zip', 'v1_units', 'bench')}
    battery = os.path.exists(a.battery_refs) and os.path.exists(a.battery_key)
    if battery: ins.update(battery_refs=a.battery_refs)

    # ---------------------------------------------------------------------------------------------- identifiers
    split = {}                                                    # study -> (split, subject)
    with open(a.split_csv) as f:
        for r in csv.DictReader(f): split[idn(r['study_id'])] = (r['split'], idn(r['subject_id']))
    subj_of = {st: s for st, (_, s) in split.items()}
    nontrain_subj = {s for sp, s in split.values() if sp != 'train'}
    hstudy = {H(st): st for st in split}
    excl = collections.defaultdict(set); unmatched = collections.Counter()

    def add(rule, subjects=(), studies=()):
        for s in subjects:
            if s: excl[rule].add(s)
        for st in studies:
            if st in subj_of: excl[rule].add(subj_of[st])
            elif st: unmatched[rule] += 1

    u = json.load(open(ins['v32_union'])) if 'v32_union' in ins else {}
    for k in X2_KEYS:
        add('x2_' + k, {idn(x) for x in (u.get(k) or {}).get('subjects', [])}, {idn(x) for x in (u.get(k) or {}).get('studies', [])})
    bench = [json.loads(l) for l in open(a.bench) if l.strip()]
    add('x3_bench', {idn(r['value']) for r in bench if r.get('kind') == 'subject'}, {idn(r['value']) for r in bench if r.get('kind') == 'study'})
    bench_text = {r['value'] for r in bench if r.get('kind') == 'text_sha256'}
    v1 = [json.loads(l) for l in open(a.v1_units) if l.strip()]
    v1_study, v1_group = {x['study'] for x in v1}, {x['group'] for x in v1}
    v1_keys = {norm_key(x['sents']) for x in v1}
    unmatched['x5_v1_study'] = sum(h not in hstudy for h in v1_study)
    add('x5_v1_subject', studies=[hstudy[h] for h in v1_study if h in hstudy])
    grp_st = []
    if 'v32_index' in ins:
        con = sqlite3.connect(f"file:{os.path.abspath(ins['v32_index'])}?mode=ro", uri=True)
        grp_st = [idn(st) for st, g in con.execute('SELECT study_id, source_group_id FROM sources') if H(g) in v1_group]
        con.close()
    add('x5_v1_group', studies=grp_st)
    v32_reasons = collections.defaultdict(set); v32_indexed = set()
    for l in (open(ins['v32_meta']) if 'v32_meta' in ins else []):
        if not l.strip(): continue
        r = json.loads(l); s = idn(r.get('subject_id')) or subj_of.get(idn(r.get('study_id')), '')
        if not s: unmatched['v32_meta'] += 1; continue
        v32_indexed.add(s); v32_reasons[s].update(r.get('exclusion_reasons') or [])
        for reason, name in x6.items():
            if reason in (r.get('exclusion_reasons') or []): excl['x6_v32_' + name].add(s)
    pop_n = {}
    for n, p in pops:
        rs = rows(p); before = len(excl['x6_pop_' + n])
        add('x6_pop_' + n, {idn(r.get(k)) for r in rs for k in ('subject_id', 'mimic_subject_id') if r.get(k) is not None},
            {idn(r.get(k)) for r in rs for k in ('study_id', 'mimic_study_id') if r.get(k) is not None})
        pop_n[n] = {'rows': len(rs), 'subjects': len(excl['x6_pop_' + n]) - before}

    # ---------------------------------------------------------------------------------------------- reports
    z = zipfile.ZipFile(a.reports_zip); members, cnt = {}, collections.Counter()
    for name in z.namelist():
        m = re.search(r'p(\d+)/s(\d+)\.txt$', name)
        if not m: continue
        subj, st = idn(m.group(1)), idn(m.group(2)); cnt['reports'] += 1
        sp = split.get(st)
        if not sp: cnt['no_split'] += 1; continue
        if sp[0] != 'train': cnt['x1_not_train_reports'] += 1; continue
        if sp[1] != subj: cnt['subject_mismatch'] += 1; continue
        members.setdefault(subj, []).append((st, name))
    train = set(members); x1 = train & nontrain_subj
    order = ['x1_mixed_split'] + ['x2_' + k for k in X2_KEYS] + ['x3_bench', 'x5_v1_subject', 'x5_v1_group'] + \
            ['x6_v32_' + n for n in x6.values()] + ['x6_pop_' + n for n, _ in pops]
    excl['x1_mixed_split'] = x1
    seq, marg, left = {}, {}, set(train)
    for rule in order:
        hit = left & excl[rule]; seq[rule] = len(hit); marg[rule] = len(train & excl[rule]); left -= hit
    R = left
    secs, drop = collections.defaultdict(list), collections.Counter()
    for subj in sorted(R):
        pk = H('subject|' + subj)
        for st, name in sorted(members[subj]):
            for kind, body in sorted(sections(z.read(name).decode('utf-8', 'replace')).items()):
                t = ' '.join(body.split()); why = x8(t)
                if why: drop['x8_' + why] += 1; continue
                if text_sha256(t) in bench_text: drop['x4_bench_text'] += 1; continue
                ss = J.segment(t)
                secs[pk].append({'uid': H(st + '|' + kind), 'pk': pk, 'study': H(st), 'kind': kind, 'text': t, 'words': len(t.split()),
                                 'nsent': len(ss), 'v1text': norm_key(ss) in v1_keys, 'key': text_sha256(t)})
    Rs = sorted(secs, key=lambda p: Hk(a.seed, 'half', p))           # R patients with >= 1 eligible section, in split order
    words = {k: [s['words'] for p in Rs for s in secs[p] if s['kind'] == k] for k in KINDS}
    cut = {k: cuts(words[k]) for k in KINDS}
    for p in Rs:
        for s in secs[p]: s['third'] = (s['words'] >= cut[s['kind']][0]) + (s['words'] >= cut[s['kind']][1])

    # ---------------------------------------------------------------------------------------------- overlap assertions
    rsub = set(R); rst = {st for s in R for st, _ in members[s]}; bst = {idn(r['value']) for r in bench if r['kind'] == 'study'}
    over = {'v1_pool_subjects': len(rsub & (excl['x5_v1_subject'] | excl['x5_v1_group'])), 'v1_studies_unmapped': unmatched['x5_v1_study'],
            'v1_pool_studies': sum(H(st) in v1_study for st in rst),
            'benchmark_subjects_or_studies': len(rsub & excl['x3_bench']) + len(rst & bst),
            'v32_union_subjects': len(rsub & set().union(*[excl['x2_' + k] for k in X2_KEYS])),
            'x6_subjects': len(rsub & set().union(*[excl[r] for r in order if r.startswith('x6_')])),
            'non_train_subjects': len(rsub & nontrain_subj),
            'benchmark_texts': sum(s['key'] in bench_text for p in Rs for s in secs[p])}
    if battery:
        key = open(a.battery_key, 'rb').read()
        import hmac
        bu = {json.loads(l).get('cluster_uid') for l in open(a.battery_refs) if l.strip()}
        over['mimic_battery_subjects'] = sum(hmac.new(key, ('subject:' + s).encode(), hashlib.sha256).hexdigest()[:16] in bu for s in R)

    # ---------------------------------------------------------------------------------------------- gate and draw
    gate = {'reserve_patients': len(R), 'reserve_patients_with_sections': len(Rs), 'min_reserve': a.min_reserve,
            'reserve_ok': len(R) >= a.min_reserve, 'tries': []}
    refs, res_design, share, n_ref = None, None, None, 0
    if gate['reserve_ok'] and not any(over.values()):
        for dname in ('recommended', 'minimal'):
            cells, sh = cells_of(designs[dname]), a.ref_share
            while sh <= a.ref_share_max + 1e-9:
                n_ref = min(len(Rs), max(int(round(sh * len(Rs))), a.min_ref_patients))
                bypat = {p: {k: [s for s in secs[p] if s['kind'] == k] for k in KINDS} for p in Rs[:n_ref]}
                out, complete, aug, cap = draw(Rs[:n_ref], bypat, cells, a.seed)
                cell_rep = {c['name']: {'main': c['main'], 'ext': c['ext'], 'capacity': cap[c['name']], 'ok': cap[c['name']] >= CELL_MIN * c['main']} for c in cells}
                cap_ok = all(v['ok'] for v in cell_rep.values())
                gate['tries'].append({'design': dname, 'ref_share': round(sh, 2), 'ref_patients': n_ref, 'capacity_ok': cap_ok,
                                      'draw_complete': complete, 'augmented': aug})
                safeio.agg(step='R1_feas', task='gate', variant=dname, share=round(sh, 2), ref_patients=n_ref, capacity_ok=int(cap_ok), complete=int(complete), augmented=aug)
                if cap_ok and complete:
                    refs, res_design, share, gate['cells'] = out, dname, round(sh, 2), cell_rep; break
                sh += 0.05
            if refs is not None: break
    ok = refs is not None
    ref_set = set(Rs[:n_ref]) if ok else set()
    for p in Rs:
        for s in secs[p]: s['half'] = 'ref' if p in ref_set else 'corpus'
    corpus = collections.Counter(s['kind'] for p in Rs if p not in ref_set for s in secs[p])
    v32 = collections.Counter()
    for s in R:
        if s not in v32_indexed: v32['not_indexed'] += 1; continue
        v32['indexed'] += 1
        for reason in v32_reasons[s] or {'eligible'}: v32['reason_' + V32_SHORT.get(reason, reason[:30])] += 1
    res = {'status': 'ok' if ok else 'stopped', 'design': res_design, 'ref_share': share, 'gate': gate, 'seed': a.seed,
           'counts': {'reports': cnt['reports'], 'no_split': cnt['no_split'], 'x1_not_train_reports': cnt['x1_not_train_reports'], 'subject_mismatch': cnt['subject_mismatch'],
                      'train_subjects': len(train), 'excluded_sequential': seq, 'excluded_marginal': marg, 'unmatched_ids': dict(unmatched),
                      'reserve_patients': len(R), 'reserve_studies': len(rst), 'section_drops': dict(drop),
                      'sections': dict(collections.Counter(s['kind'] for p in Rs for s in secs[p])),
                      'x7_ref_ineligible_sections': sum(s['v1text'] for p in Rs for s in secs[p]),
                      'ref_patients': len(ref_set), 'corpus_patients': len(Rs) - len(ref_set), 'corpus_sections': dict(corpus)},
           'flags': {'corpus_impressions_below_30000': corpus['impression'] < 30000, 'corpus_findings_below_25000': corpus['findings'] < 25000},
           'tertiles': {k: {'cuts': cut[k], 'shares': [round(sum((w >= cut[k][0]) + (w >= cut[k][1]) == t for w in words[k]) / max(1, len(words[k])), 4) for t in range(3)]} for k in KINDS},
           'words': {k: quant(words[k]) for k in KINDS},
           'sentences': {k: quant([s['nsent'] for p in Rs for s in secs[p] if s['kind'] == k]) for k in KINDS},
           'overlap': over, 'eval_pops': pop_n, 'v32_status_of_reserve_patients': dict(v32),
           'x6_v32_reasons': {v: k for k, v in x6.items()}, 'x6_literal': set(x6) == set(X6_V32), 'x2_keys': list(X2_KEYS), 'mimic_battery_checked': battery,
           'bench_exclusion_rows': dict(collections.Counter(str(r.get('kind')) for r in bench)),
           'stop_reason': None if ok else 'reserve_below_min' if not gate['reserve_ok'] else 'overlap' if any(over.values()) else 'infeasible',
           'v32_criteria': {'applied': ['not_official_train (X1)', 'native924, exposed_casebook, old_quarantine subjects and studies (X2)', 'empty sections (X8)']
                                       + [f'{k} (X6 i)' for k in x6],
                            'not_applied': ['historical_used_or_dev: training and development pools of earlier projects, a population difference',
                                            'uncertain_master_section_ancestry: a master-CSV flag; sections come from the report archive']},
           'references': dict(collections.Counter(f"{r['cell']}.{r['part']}" for r in refs)) if ok else None,
           'sample_sha256': hashlib.sha256(''.join(f"{r['ref_uid']}|{r['cell']}|{r['part']}\n" for r in refs).encode()).hexdigest() if ok else None,
           'inputs_sha256': {k: safeio.sha256_file(p) for k, p in sorted(ins.items())}, 'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    if skipped: res['skipped_rules'] = skipped                   # only when a list was not supplied
    if ok:
        safeio.write_private(os.path.join(a.out_dir, 'reserve_sections.jsonl'), [s for p in Rs for s in secs[p]])
        safeio.write_private(os.path.join(a.out_dir, 'mdev_refs.jsonl'), refs)
    safeio.write_agg(a.agg, res)
    for rule in order:                                            # every stop is reported with its exclusion counts
        safeio.agg(step='R1_feas', task='excluded', variant=rule, sequential=seq[rule], marginal=marg[rule])
    for k, v in sorted(over.items()): safeio.agg(step='R1_feas', task='overlap', check=k, n=v)
    safeio.agg(step='R1_feas', reserve=len(R), min_reserve=a.min_reserve, with_sections=len(Rs), ref=len(ref_set), corpus_imp=corpus['impression'],
              corpus_fnd=corpus['findings'], overlap=sum(over.values()), x6_literal=res['x6_literal'], status=res['status'] if ok else 'stopped_' + res['stop_reason'])
    for k in KINDS: safeio.agg(step='R1_feas', task='tertiles', variant=k, c1=cut[k][0], c2=cut[k][1], n=len(words[k]))
    if not gate['reserve_ok']: raise SystemExit(3)
    if any(over.values()): raise SystemExit(4)
    if not ok: raise SystemExit(5)


if __name__ == '__main__':
    main()
