#!/usr/bin/env python3
"""JUN2 official test-set registry (CPU). configs/test_registry.json declares how every official set is evaluated: id,
membership source (label-free, readable before any label), label sources with the parser that reads them at the readout,
target definitions, statistic, design facts, cluster rule, strata and the MDEV analogue of the cluster
structure. Importing reads the registry file only; nothing here prints a label.
  load(), sets(), get(id)          the registry (JUN2_REGISTRY overrides its path, e.g. for synthetic tests; the readouts
                                   record the sha256 of the file actually used)
  membership(id)                   label-free pair ids of a set (file order)
  cluster_of(id, uid, row)         the set's cluster rule (pair | rexval_study | radeval_expert_study | field:NAME)
  texts_files(), test_manifests()  label-free text manifests and JL2 test manifests of the sets
  open_label(path)                 the opener of label sources (keep them under $JUN_WORK/private)
  parse_labels(id)                 ({pair_uid: targets, strata, ...}, info) by the declared parser
  ingested()                       sets of results/JUN2/TEST_REGISTRY.json (r_ingest_benchmark.py / m_official_membership.py);
                                   consistent() lists disagreements with this registry (the readout refuses any)
  wpath(p)                         a registry path, relative to $JUN_WORK unless absolute
  r_registry.py check              (label-free) schema, membership and cluster counts per set, label sources
                                   present, agreement with the results registry -> results/JUN2/R0_registry.json
Parsers: tmlr_rexval, tmlr_radevalx, tmlr_radeval_expert (release manifests of build_benchmark_manifests.py); table (any
csv / tsv / jsonl / json label file, or labels.table inside a release directory: labels.fields maps pair_uid;
labels.target_fields maps each target to {field} | {sum: [...]} | {mean: [...]}, with an optional blank value;
labels.strata_fields maps strata to columns); adapter (r_ingest_benchmark.adapter_parser with the adapter labels.adapter);
ingest (the release adapter src/09_benchmarks/ingest/<labels.adapter>.py, loaded as module bench_adapter_<name>, whose
sha256 the readouts record). Roles: a set is 'primary' (the default; the tested comparisons, x_test views) or 'secondary' (an
official benchmark used whole, reported as estimates with 95% CIs outside the family; x_test secondary_views). A secondary
set declares statistic.kind: tau_b (pooled Kendall tau-b per target, statistic.orientation 'errors' | 'quality' per target),
pair_difference (RadPref: tau-b and Pearson r of metric vs rating differences between two candidates of a case) or
ranking_rules (RadJudge: cases passed); labels.may_be_undefined lists targets a member may lack (counted; the statistic
drops that member for that target, as its published protocol does). design.pending_ingest: true (secondary only) leaves
n_pairs / n_clusters null until the ingest has counted the release; consistent() reports such a set as design_pending, so
no readout runs before a code change fills them in.
  role(id), primary_sets(), secondary_sets()   the sets by role (sets() keeps every set, in file order)
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, re, csv, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = _paths.WORK
REG_PATH = os.environ.get('JUN2_REGISTRY') or os.path.join(_paths.CONFIGS, 'test_registry.json')
SETID = re.compile(r'[a-z][a-z0-9_]{1,30}')
TNAME = re.compile(r'y_[a-z0-9_]{1,30}')
RULES = {'pair': lambda u: u, 'rexval_study': lambda u: '-'.join(u.split('-')[:2]), 'radeval_expert_study': lambda u: u.rsplit('-p', 1)[0]}
SECTION = {'finding': 'findings', 'findings': 'findings', 'impression': 'impression'}
ROLES = ('primary', 'secondary')
SEC_KINDS = {'tau_b': (), 'pair_difference': ('pair_field', 'slot_field', 'slots'), 'ranking_rules': ('tolerance',)}
INGEST_DIR = os.path.join(_paths.SRC, '09_benchmarks', 'ingest')
_REG = []


def wpath(p):
    return p if os.path.isabs(p) else os.path.join(WORK, p)


def inside(p, base):
    q, b = os.path.realpath(p), os.path.realpath(base)
    return q == b or q.startswith(b + os.sep)


# ------------------------------------------------------------------------------------------------------------ registry
def load():
    if not _REG:
        r = json.load(open(REG_PATH)); validate(r); _REG.append(r)
    return _REG[0]


def validate(r):
    sets_ = r.get('sets') or []
    ids = [s.get('id') for s in sets_]
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(i, str) and SETID.fullmatch(i) for i in ids):
        raise ValueError('registry: set ids must be unique and match [a-z][a-z0-9_]{1,30}')
    for s in sets_:
        miss = [k for k in ('membership', 'texts', 'test_manifest', 'cluster', 'design', 'labels', 'targets', 'primary', 'statistic') if k not in s]
        if miss: raise ValueError(f"registry {s['id']}: missing {miss}")
        lab = s['labels']; files = lab.get('files') or {}
        if lab.get('parser') not in PARSERS: raise ValueError(f"registry {s['id']}: unknown parser")
        if not files or not all(isinstance(p, str) and '..' not in p.split('/') and (p.startswith('private/') or os.path.isabs(p)) for p in files.values()):
            raise ValueError(f"registry {s['id']}: label sources are private/ paths or absolute paths of guarded external copies")
        if not set(lab.get('optional', [])) <= set(files): raise ValueError(f"registry {s['id']}: optional names an unknown label source")
        for k in ('texts', 'test_manifest'):
            if not str(s[k]).startswith('private/'): raise ValueError(f"registry {s['id']}: {k} must lie under private/")
        if not str(s['membership'].get('file', '')).startswith('private/'): raise ValueError(f"registry {s['id']}: membership file must lie under private/")
        if not s['targets'] or not all(TNAME.fullmatch(t) for t in s['targets']): raise ValueError(f"registry {s['id']}: target names y_[a-z0-9_]")
        if s['primary'] not in s['targets'] or any(t not in s['targets'] for t in s.get('secondary', []) + s.get('categories', [])):
            raise ValueError(f"registry {s['id']}: primary, secondary and categories must be declared targets")
        c = s['cluster']
        if not (c in RULES or (c.startswith('field:') and len(c) > 6)): raise ValueError(f"registry {s['id']}: unknown cluster rule")
        d = s['design']
        if s.get('role', 'primary') not in ROLES: raise ValueError(f"registry {s['id']}: role must be primary or secondary")
        pend = s.get('role') == 'secondary' and d.get('pending_ingest') is True
        if not all((pend and d.get(k) is None) or (isinstance(d.get(k), int) and d[k] > 0) for k in ('n_pairs', 'n_clusters')):
            raise ValueError(f"registry {s['id']}: design n_pairs, n_clusters")
        if s.get('role') == 'secondary': validate_secondary(s)
        m = s.get('mdev_analogue')
        if m is not None and not (isinstance(m.get('view'), str) and all(isinstance(m.get(k), int) and m[k] > 0 for k in ('clusters', 'per_cluster'))):
            raise ValueError(f"registry {s['id']}: mdev_analogue needs view, clusters, per_cluster")
    return r


def validate_secondary(s):
    """Secondary-set entries: a known statistic kind with its fields, an orientation for every tau_b target, undefined-able
    targets among the declared ones."""
    st, sid = s['statistic'], s['id']
    if not isinstance(st, dict) or st.get('kind') not in SEC_KINDS or any(k not in st for k in SEC_KINDS[st.get('kind')]):
        raise ValueError(f"registry {sid}: secondary statistic.kind must be one of {sorted(SEC_KINDS)} with its fields")
    if st['kind'] == 'tau_b':
        o = st.get('orientation') or {}
        if any(o.get(t) not in ('errors', 'quality') for t in [s['primary']] + list(s.get('secondary', []))):
            raise ValueError(f"registry {sid}: statistic.orientation errors|quality for every target")
    if not set(s['labels'].get('may_be_undefined', [])) <= set(s['targets']): raise ValueError(f"registry {sid}: may_be_undefined names an unknown target")


def sets():
    return [s['id'] for s in load()['sets']]


def role(sid):
    return get(sid).get('role', 'primary')


def primary_sets():
    return [s for s in sets() if role(s) == 'primary']


def secondary_sets():
    return [s for s in sets() if role(s) == 'secondary']


def get(sid):
    for s in load()['sets']:
        if s['id'] == sid: return s
    raise KeyError(f'set {sid} is not in the registry')


def membership(sid):
    """Pair ids of a set from its label-free membership file (rows {pair_uid, set})."""
    m = get(sid)['membership']; want = m.get('set', sid)
    with open(wpath(m['file'])) as f: return [r['pair_uid'] for r in map(json.loads, (l for l in f if l.strip())) if r.get('set') == want]


def cluster_of(sid, uid, row=None):
    rule = get(sid)['cluster']
    return str(row[rule[6:]]) if rule.startswith('field:') else RULES[rule](uid)


def clusters(sid):
    """{pair_uid: cluster} of a set's members (a field rule reads the set's label-free texts manifest)."""
    ids, rule = membership(sid), get(sid)['cluster']
    if not rule.startswith('field:'): return {u: RULES[rule](u) for u in ids}
    with open(wpath(get(sid)['texts'])) as f: rows = {r['pair_uid']: r for r in map(json.loads, (l for l in f if l.strip()))}
    return {u: cluster_of(sid, u, rows[u]) for u in ids}


def texts_files(ids=None):
    return list(dict.fromkeys(wpath(get(s)['texts']) for s in (ids or sets())))


def test_manifests(ids=None):
    return list(dict.fromkeys(wpath(get(s)['test_manifest']) for s in (ids or sets())))


def ingested():
    """Entries of the results registry written by m_official_membership.py / r_ingest_benchmark.py ({} if absent)."""
    p = wpath(load().get('results_registry', 'results/JUN2/TEST_REGISTRY.json'))
    if not os.path.exists(p): return {}
    return {s['id']: s for s in json.load(open(p)).get('sets', [])}


def consistent(ids=None):
    """Disagreements between this registry and the results registry, for these sets (all when None): a set ingested but not
    declared here, or a declared set whose ingest record differs in pair or cluster count, membership, texts or targets."""
    ing, bad = ingested(), []
    if not ing: return bad
    for sid in (ids or sorted(set(ing) | set(sets()))):
        if sid not in sets(): bad.append(f'{sid}:not_declared'); continue
        if sid not in ing: bad.append(f'{sid}:not_ingested'); continue
        if get(sid)['design'].get('pending_ingest'): bad.append(f'{sid}:design_pending'); continue
        s, e = get(sid), ing[sid]
        for k, a, b in (('n_pairs', s['design']['n_pairs'], e.get('n_pairs')), ('n_clusters', s['design']['n_clusters'], e.get('n_clusters')),
                        ('membership', s['membership']['file'], e.get('membership')), ('texts', s['texts'], e.get('texts')),
                        ('primary', s['primary'], (e.get('targets') or {}).get('primary')),
                        ('secondary', list(s.get('secondary', [])), list((e.get('targets') or {}).get('secondary', [])))):
            if b is not None and a != b: bad.append(f'{sid}:{k}')
    return bad


# ------------------------------------------------------------------------------------------------------- label sources
def guarded(path):
    """A label source kept under $JUN_WORK/private (reported by the check command)."""
    return inside(path, os.path.join(WORK, 'private'))


def open_label(path, mode='r'):
    """Opens a label source (csv / tsv in text mode with newline='')."""
    return open(path, mode, newline='' if 'b' not in mode and path.endswith(('.csv', '.tsv')) else None)


def sha256_label(path):
    """sha256 of a label source read through open_label; a directory (a release) hashes its sorted listing of
    'relative path sha256' lines."""
    import hashlib
    if os.path.isdir(path):
        fs = sorted(os.path.join(a, f) for a, _, ff in os.walk(path) for f in ff)
        return hashlib.sha256(''.join(f'{os.path.relpath(f, path)} {sha256_label(f)}\n' for f in fs).encode()).hexdigest()
    h = hashlib.sha256()
    with open_label(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def num(x):
    """A label cell as a float, None when blank or not numeric."""
    if isinstance(x, bool) or x is None: return None
    if isinstance(x, (int, float)): return float(x) if math.isfinite(x) else None
    try: v = float(str(x).strip())
    except ValueError: return None
    return v if math.isfinite(v) else None


def read_table(f, fmt):
    if fmt in ('csv', 'tsv'): return list(csv.DictReader(f, delimiter=',' if fmt == 'csv' else '\t'))
    if fmt == 'jsonl': return [json.loads(l) for l in f if l.strip()]
    o = json.load(f); o = o.get('data', o) if isinstance(o, dict) else o
    if not isinstance(o, list): raise ValueError('a json label file must hold a list of rows')
    return o


def _jsonl(path):
    with open_label(path) as f: return [json.loads(l) for l in f if l.strip()]


def labels_tmlr_rexval(files, spec):
    """y_total, y_sig (six-reader means), y_cat1-6 (six-reader category means: from the per-rater table with zero cells, else
    from the manifest when its categories add up to y_total), reader_cats (6 x 6, per-rater table only)."""
    nr = spec['design'].get('n_raters', 6); out, info = {}, {}
    for r in _jsonl(files['manifest']):
        L = r['labels']
        assert L.get('num_raters') == nr, 'ReXVal pair without six raters'
        bc = L.get('expert_mean_by_category') or {}
        cm = [num(bc.get(str(c), bc.get(c))) for c in range(1, 7)]
        out[r['pair_id']] = {'y_total': float(L['expert_mean_total']), 'y_sig': float(L['expert_mean_significant']), '_cm': [0.0 if v is None else v for v in cm]}
    mats = None
    if files.get('per_rater'):
        with open_label(files['per_rater']) as f: raw = list(csv.DictReader(f))
        raters = sorted({int(x['rater_index']) for x in raw}); cats = sorted({int(x['error_category']) for x in raw})
        assert len(raters) == nr and cats == list(range(1, 7)), 'ReXVal per-rater table: 6 raters x categories 1-6'
        rm, mats = {x: i for i, x in enumerate(raters)}, {}
        for x in raw:
            pid = f"rexval-{int(x['study_number']):03d}-{x['candidate_type']}"
            mats.setdefault(pid, np.zeros((nr, 6)))[rm[int(x['rater_index'])], int(x['error_category']) - 1] += float(x['num_errors'])
        assert set(mats) == set(out), 'ReXVal per-rater table and manifest hold different pairs'
    dcat, bad = 0.0, 0
    for k, r in out.items():
        cm = r.pop('_cm')
        if mats is not None:
            m = mats[k]; cat = m.mean(axis=0).tolist(); r['reader_cats'] = m.tolist()
            dcat = max(dcat, abs(float(m.sum(axis=1).mean()) - r['y_total']))
        else:
            cat = cm if abs(sum(cm) - r['y_total']) < 1e-9 else None
            bad += cat is None
        for c in range(6): r[f'y_cat{c + 1}'] = None if cat is None else float(cat[c])
    if mats is not None: assert dcat < 1e-9, 'ReXVal per-rater categories do not reproduce the six-reader mean total'
    info['category_source'] = 'per_rater_table' if mats is not None else 'manifest' if not bad else 'manifest_inconsistent'
    info['category_inconsistent_pairs'] = bad
    if files.get('raters'):
        rt = {x['pair_id']: x for x in _jsonl(files['raters'])}; dmax = 0.0
        for k, r in out.items():
            dmax = max(dmax, abs(float(np.mean(rt[k]['total'])) - r['y_total']), abs(float(np.mean(rt[k]['sig'])) - r['y_sig']))
        assert dmax < 1e-9, 'ReXVal targets differ from the six-reader table (build_rexval_raters.py)'
        info.update(raters_checked=True, raters_max_abs_diff=dmax)
    return out, info


def labels_tmlr_radevalx(files, spec):
    out, nc = {}, spec['design'].get('n_categories', 8)
    for r in _jsonl(files['manifest']):
        L = r['labels']; s, i = L['significant_by_category'], L['insignificant_by_category']
        assert len(s) == len(i) == nc and sum(s) == L['consensus_significant'] and sum(i) == L['consensus_insignificant'], 'RadEvalX category sums'
        out[r['pair_id']] = {'y_total': float(sum(s) + sum(i)), 'y_sig': float(sum(s))}
    return out, {'categories': nc}


def labels_tmlr_radeval_expert(files, spec):
    ex = _jsonl(files['manifest']); nc = spec['design'].get('n_categories', 7)
    cats = sorted(set().union(*[set(r['labels']['significant']) | set(r['labels']['insignificant']) for r in ex]))
    assert len(cats) == nc, 'RadEval Expert annotations must name exactly 7 categories'
    ann = {x: f'a{i + 1}' for i, x in enumerate(sorted({r['annotator'] for r in ex}))}; blanks, out = 0, {}
    for r in ex:
        L = r['labels']; sg, ins = L['significant'], L['insignificant']
        blanks += sum(c not in sg for c in cats) + sum(c not in ins for c in cats)
        s, i = sum(float(sg.get(c, 0)) for c in cats), sum(float(ins.get(c, 0)) for c in cats)      # blank cell = 0
        assert s == L['significant_total'] and i == L['insignificant_total'], 'category sum differs from the release total'
        out[r['pair_id']] = {'y_sig': s, 'y_total': s + i, 'section': SECTION[r['annotation_type'].strip().lower()], 'annotator': ann[r['annotator']]}
    return out, {'categories': len(cats), 'blank_cells': blanks, 'annotators': len(ann)}


def labels_table(files, spec):
    """Generic label file of a later set: one row per pair; pair_uid = labels.uid_prefix (default '<set id>-') + the id column
    (r_ingest_benchmark.py keys a release the same way). A release directory names its file in labels.table."""
    lab = spec['labels']; fl = lab['fields']; name = next(iter(files)); path = files[name]; out, blank = {}, 0
    if os.path.isdir(path): path = os.path.join(path, lab['table'])
    fmt = lab.get('format') or {'.csv': 'csv', '.tsv': 'tsv', '.jsonl': 'jsonl', '.json': 'json'}.get(os.path.splitext(path)[1], 'jsonl')
    with open_label(path) as f: rows = read_table(f, fmt)
    pre = lab.get('uid_prefix', f"{spec['id']}-")
    for r in rows:
        o = {}
        for t, d in lab['target_fields'].items():
            cols = [d['field']] if 'field' in d else d.get('sum') or d.get('mean')
            vals = [num(r.get(c)) for c in cols]; blank += sum(v is None for v in vals)
            if 'blank' in d: vals = [float(d['blank']) if v is None else v for v in vals]
            o[t] = None if any(v is None for v in vals) else (sum(vals) / len(vals) if 'mean' in d else sum(vals))
        for k, c in (lab.get('strata_fields') or {}).items(): o[k] = str(r.get(c))
        out[f'{pre}{r[fl["pair_uid"]]}'] = o
    return out, {'blank_cells': blank}


def labels_adapter(files, spec):
    """A set ingested by r_ingest_benchmark.py whose release needs its own reader: that script's adapter_parser, which runs
    the adapter named by labels.adapter on files {release: dir} (rows may carry the adapter's cluster)."""
    import r_ingest_benchmark as IB
    rows, info = IB.adapter_parser(files, spec)
    for r in rows.values():                                # the manifest's cluster form (the ingest's cluster_id of the release's)
        if 'cluster' in r: r['cluster'] = IB.cluster_id(spec['id'], r['cluster'])
    return rows, info


def ingest_adapter(name):
    """The release adapter object of src/09_benchmarks/ingest/<name>.py, imported once as module bench_adapter_<name>."""
    import importlib.util
    if not re.fullmatch(r'[a-z][a-z0-9_]{1,39}', name or ''): raise ValueError('bad adapter name')
    mod = f'bench_adapter_{name}'
    if mod not in sys.modules:
        sp = importlib.util.spec_from_file_location(mod, os.path.join(INGEST_DIR, f'{name}.py')); m = importlib.util.module_from_spec(sp)
        sys.modules[mod] = m; sp.loader.exec_module(m)
    m = sys.modules[mod]; a = m.ADAPTER() if isinstance(m.ADAPTER, type) else m.ADAPTER
    if getattr(a, 'name', None) != name or not all(callable(getattr(a, f, None)) for f in ('pairs', 'entry', 'labels')): raise ValueError('adapter interface')
    return a


def labels_ingest(files, spec):
    """A set ingested by src/09_benchmarks/run_ingest.py: the adapter labels.adapter reads the
    restored release files {release: dir}; rows keyed '<id>-<native id>' (r_ingest_benchmark.uid) with the manifest's
    cluster form (r_ingest_benchmark.cluster_id of the adapter's cluster); info carries the adapter's counts."""
    import r_ingest_benchmark as IB
    a = ingest_adapter(spec['labels']['adapter']); out = {}
    for native, v in a.labels(files['release']).items():
        r = dict(v)
        if 'cluster' in r: r['cluster'] = IB.cluster_id(spec['id'], r['cluster'])
        out[IB.uid(spec['id'], native)] = r
    return out, dict(getattr(a, 'info', None) or {}, adapter=a.name, rows=len(out))


PARSERS = {'tmlr_rexval': labels_tmlr_rexval, 'tmlr_radevalx': labels_tmlr_radevalx, 'tmlr_radeval_expert': labels_tmlr_radeval_expert,
           'table': labels_table, 'adapter': labels_adapter, 'ingest': labels_ingest}


def label_files(sid):
    """{name: path or None (an optional source that is absent)}; absent required sources raise (place the label sources under $JUN_WORK/private first)."""
    lab = get(sid)['labels']; opt = set(lab.get('optional', [])); out = {}
    for k, p in lab['files'].items():
        q = wpath(p)
        if os.path.exists(q): out[k] = q
        elif k in opt: out[k] = None
        else: raise FileNotFoundError(f'{sid}: label source {k} is absent (see docs/DATA.md)')
    return out


def parse_labels(sid):
    """({pair_uid: {targets..., strata...}}, info) of a set by its declared parser."""
    spec = get(sid)
    return PARSERS[spec['labels']['parser']](label_files(sid), spec)


# ---------------------------------------------------------------------------------------------------------------- CLI
def main():
    import safeio
    safeio.require_private_runner()
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('check',)); ap.parse_args()
    res = {'registry_sha256': safeio.sha256_file(REG_PATH), 'sets': {}, 'disagreements_with_results_registry': consistent()}
    for sid in sets():
        s = get(sid); d = {'parser': s['labels']['parser'], 'n_pairs_declared': s['design']['n_pairs'], 'n_clusters_declared': s['design']['n_clusters']}
        if s.get('role') == 'secondary': d.update(role='secondary', design_pending=bool(s['design'].get('pending_ingest')))
        if os.path.exists(wpath(s['membership']['file'])):
            ids = membership(sid); d['n_membership'] = len(ids)
            d['n_clusters'] = len(set(clusters(sid).values())) if not s['cluster'].startswith('field:') or os.path.exists(wpath(s['texts'])) else None
            d['design_ok'] = len(ids) == s['design']['n_pairs'] and d['n_clusters'] in (None, s['design']['n_clusters'])
        else: d.update(n_membership=None, n_clusters=None, design_ok=None)
        d['texts_present'] = os.path.exists(wpath(s['texts'])); d['test_manifest_present'] = os.path.exists(wpath(s['test_manifest']))
        d['label_sources_guarded'] = all(guarded(wpath(p)) for p in s['labels']['files'].values())
        res['sets'][sid] = d
        safeio.agg(step='registry', dataset=sid, n=-9 if d['n_membership'] is None else d['n_membership'], design_ok=-1 if d['design_ok'] is None else int(d['design_ok']),
                  guarded=int(d['label_sources_guarded']), texts=int(d['texts_present']), test_manifest=int(d['test_manifest_present']))
    safeio.write_agg(os.path.join(WORK, 'results/JUN2/R0_registry.json'), res)
    safeio.agg(step='registry', sets=len(res['sets']), disagreements=len(res['disagreements_with_results_registry']))


if __name__ == '__main__':
    main()
