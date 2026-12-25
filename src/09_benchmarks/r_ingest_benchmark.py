#!/usr/bin/env python3
"""JUN2 benchmark ingest (CPU, private; before the candidate adapters are trained). Turns one downloaded benchmark release,
staged under $JUN_WORK/private/JUN2/downloads/<SET>/, into
  (i)   a label-free text manifest private/JUN2/manifests/bench_<SET>.jsonl  {pair_uid, set, reference, candidate[, cluster,
        section]}: the membership and texts source of the set's registry entry (write-once);
  (ii)  exclusion rows appended to private/JUN2/mdev/bench_exclusion.jsonl: subject and study ids where the release has
        them (digits, as g1_pool.py), text_sha256 and text_sha256_seg of every reference and candidate (sets [SET]);
then adds the set to results/JUN2/TEST_REGISTRY.json (m_official_membership.update_registry) and writes
results/JUN2/ingest_<SET>.json (counts and sha256 only). The release, labels included, stays in its staged folder
(private/JUN2/downloads/<SET>), which the registry entry and configs/test_registry.json point to. No label leaves the
release: the adapter's label-free reader may return only the fields in ALLOWED, the framework prints counts only, and the
label parser runs only in the label readouts (label_rows, adapter_parser).
pair_uid = '<SET>-<native id>' (native ids [A-Za-z0-9_.:-], as r_registry's table parser keys rows by default); the set
is then declared in configs/test_registry.json by a code change (r_registry.consistent() compares the two registries):
membership {file: bench_<SET>.jsonl, set: SET}, texts bench_<SET>.jsonl, test_manifest rtest_<SET>.jsonl
(m_test_manifests.py), cluster field:cluster, labels {parser: table | adapter | ingest, files {release: private/JUN2/downloads/SET}}.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  r_ingest_benchmark.py ingest --set SET --adapter NAME [--release private/JUN2/downloads/SET]
  r_ingest_benchmark.py check  --set SET --adapter NAME [--release ...]     label-free dry run: counts, writes nothing
  r_ingest_benchmark.py items  --set SET [--declared N]                     private/JUN2/official_items_<SET>.jsonl
Adapters: src/09_benchmarks/ingest/<NAME>.py defining ADAPTER (run_ingest.py stages their releases).
An adapter declares name; pairs(release) -> label-free rows {native_id, reference, candidate[, subject_id, study_id,
cluster, section]}; entry(set_id) -> the registry fields of the benchmark's published protocol (targets, definitions,
statistic, estimand, bootstrap, per_reader_loo, strata, source[, n_clusters]); labels(release) -> {native_id: {cluster,
<target>: number, ...}} (label readouts only). adapter_parser(files, spec) wraps labels() in r_registry's parser
signature ({pair_uid: {targets, cluster}}, info) for sets whose release needs its own parser."""
import os, sys, re, csv, json, hashlib, argparse, importlib.util
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, m_official_membership as MO  # noqa: E402
WORK = _paths.WORK
ALLOWED = {'native_id', 'reference', 'candidate', 'subject_id', 'study_id', 'cluster', 'section'}
DOWN, EXC = 'private/JUN2/downloads', 'private/JUN2/mdev/bench_exclusion.jsonl'
INGEST_DIR = os.path.join(_paths.SRC, '09_benchmarks', 'ingest')
digits = lambda x: re.sub(r'\D', '', str(x or ''))
NATIVE = re.compile(r'[A-Za-z0-9_.:\-]{1,80}')


class Adapter:
    """Interface of a release adapter. pairs() must never return a label field; labels() runs only in the label readouts."""
    name = 'base'

    def pairs(self, release): raise NotImplementedError

    def entry(self, set_id): raise NotImplementedError

    def labels(self, release): raise NotImplementedError


def refuse(why, code=2):
    safeio.agg(step='ingest', status='refused', check=why); print(f'r_ingest_benchmark refused: {why}', file=sys.stderr); sys.exit(code)


def load_adapter(name):
    """The adapter object of src/09_benchmarks/ingest/<name>.py (module bench_adapter_<name>)."""
    if not re.fullmatch(r'[a-z][a-z0-9_]{1,39}', name or ''): refuse('bad_adapter_name')
    p = os.path.join(INGEST_DIR, f'{name}.py')
    if not os.path.isfile(p): refuse('unknown_adapter')
    sys.modules.setdefault('r_ingest_benchmark', sys.modules[__name__])     # an adapter importing this module gets this one
    spec = importlib.util.spec_from_file_location(f'bench_adapter_{name}', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    a = m.ADAPTER() if isinstance(m.ADAPTER, type) else m.ADAPTER
    if getattr(a, 'name', None) != name or not all(callable(getattr(a, f, None)) for f in ('pairs', 'entry', 'labels')): refuse('adapter_interface')
    return a


def uid(set_id, native):
    return f'{set_id}-{native}'


def cluster_id(set_id, c):
    return hashlib.sha256(f'jun2r|{set_id}|cluster|{c}'.encode()).hexdigest()[:16]


def release_dir(set_id, given):
    p = os.path.realpath(os.path.join(WORK, given or f'{DOWN}/{set_id}'))
    if not p.startswith(os.path.realpath(os.path.join(WORK, DOWN)) + os.sep): refuse('release_outside_private_downloads')
    return p


def extract(adapter, set_id, release):
    """Label-free rows of the release, validated: only ALLOWED fields, unique ids, non-empty texts."""
    rows, seen = [], set()
    for r in adapter.pairs(release):
        if not isinstance(r, dict) or set(r) - ALLOWED: refuse('adapter_row_has_a_field_outside_the_label_free_set')
        n = str(r.get('native_id') or '')
        if not NATIVE.fullmatch(n) or n in seen: refuse('adapter_ids_missing_repeated_or_unsafe')
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ('reference', 'candidate')): refuse('adapter_row_without_texts')
        seen.add(n); rows.append(r)
    if not rows: refuse('release_without_pairs')
    return rows


def manifest_rows(set_id, rows):
    out = []
    for r in rows:
        m = {'pair_uid': uid(set_id, r['native_id']), 'set': set_id, 'reference': r['reference'], 'candidate': r['candidate']}
        if r.get('cluster') is not None: m['cluster'] = cluster_id(set_id, r['cluster'])
        if r.get('section'): m['section'] = str(r['section'])
        out.append(m)
    return out


def exclusion_rows(set_id, rows):
    ids = {'subject': {}, 'study': {}}; txt, seg = {}, {}
    for r in rows:
        for kind, k in (('subject', 'subject_id'), ('study', 'study_id')):
            if digits(r.get(k)): ids[kind][digits(r[k])] = True
        for k in ('reference', 'candidate'):
            txt.setdefault(MO.text_sha256(r[k]), set()).add(k); seg.setdefault(MO.seg_sha256(r[k]), set()).add(k)
    out = [{'kind': kind, 'value': v, 'sets': [set_id]} for kind in ('subject', 'study') for v in sorted(ids[kind])]
    out += [{'kind': 'text_sha256', 'value': h, 'sets': [set_id], 'roles': sorted(txt[h])} for h in sorted(txt)]
    out += [{'kind': 'text_sha256_seg', 'value': h, 'sets': [set_id], 'roles': sorted(seg[h])} for h in sorted(seg) if h not in txt]
    return out


def append_exclusion(rows):
    """Append the rows not yet present (same kind, value and sets); returns (appended, sha256 before, after). Do not run it
    concurrently with m_official_membership.py, which appends to the same file."""
    p = os.path.join(WORK, EXC)
    if not os.path.exists(p): refuse('no_exclusion_file_run_m_official_membership_first')
    before = safeio.sha256_file(p); have = {(r['kind'], r['value'], tuple(r.get('sets', []))) for r in map(json.loads, open(p)) if r}
    new = [r for r in rows if (r['kind'], r['value'], tuple(r['sets'])) not in have]
    if new:
        with open(p, 'a') as f: f.write(''.join(json.dumps(r) + '\n' for r in new)); f.flush(); os.fsync(f.fileno())
    return len(new), before, safeio.sha256_file(p)


def ingest(adapter, set_id, release, dry=False):
    if not MO.SET_ID.fullmatch(set_id): refuse('bad_set_id')
    try: reg = {s['id']: s for s in MO.registry()}
    except (OSError, ValueError): refuse('no_valid_registry_run_m_official_membership_first')
    if set_id in reg: refuse('set_already_registered')
    man_rel = f'private/JUN2/manifests/bench_{set_id}.jsonl'
    man = os.path.join(WORK, man_rel)
    if not os.path.isdir(release) or os.path.islink(release): refuse('no_release_directory')
    rows = extract(adapter, set_id, release); mrows = manifest_rows(set_id, rows)
    if len({m['pair_uid'] for m in mrows}) != len(mrows): refuse('pair_uid_collision')
    member_texts = {MO.text_sha256(t) for m in mrows for t in (m['reference'], m['candidate'])}
    if dry:
        safeio.agg(step='ingest', task='check', dataset=set_id, n=len(mrows), texts=len(member_texts),
                  clusters=len({m.get('cluster') for m in mrows}), subjects=sum(bool(digits(r.get('subject_id'))) for r in rows))
        return None
    if os.path.exists(man):
        if [json.loads(l) for l in open(man) if l.strip()] != mrows: refuse('existing_manifest_differs')
    else: safeio.write_private(man, mrows)
    added, before, after = append_exclusion(exclusion_rows(set_id, rows))
    n_files = sum(len(ff) for _, _, ff in os.walk(release))                 # the release stays staged, labels included
    e = {'id': set_id, 'n_pairs': len(mrows), 'n_clusters': len({m.get('cluster', m['pair_uid']) for m in mrows}), 'membership': man_rel,
         'texts': man_rel, 'label_parser': f'r_ingest_benchmark:{adapter.name}', 'release': os.path.relpath(release, WORK), 'seal': None,
         'added_by': 'r_ingest_benchmark.py', **adapter.entry(set_id)}
    MO.update_registry([e])
    res = {'set': set_id, 'adapter': adapter.name, 'pairs': len(mrows), 'clusters': e['n_clusters'], 'label_fields_read': 0,
           'manifest': {'file': man_rel, 'sha256': safeio.sha256_file(man)}, 'exclusion': {'appended': added, 'sha256_before': before, 'sha256_after': after},
           'seal': None, 'release': {'dir': e['release'], 'files': n_files},
           'registry': {'file': MO.REG, 'sha256': safeio.sha256_file(MO.registry_path()), 'sets': MO.official_sets()},
           'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    out = os.path.join(WORK, f'results/JUN2/ingest_{set_id}.json'); safeio.write_agg(out, res)
    safeio.agg(step='ingest', dataset=set_id, n=len(mrows), clusters=e['n_clusters'], appended=-1 if added is None else added,
              files=n_files, status='staged')
    return res


def label_rows(set_id):
    """The set's item rows {pair_uid, dataset, cluster, <targets>} from its staged release (load_items_from shape); for the
    label readouts only."""
    e = MO.entry(set_id)
    if not e['label_parser'].startswith('r_ingest_benchmark:'): raise ValueError(f'{set_id} is parsed by {e["label_parser"]}')
    a = load_adapter(e['label_parser'].split(':', 1)[1]); lab = a.labels(os.path.join(WORK, e['release']))
    mem = {r['pair_uid']: r for r in MO._rows(e['membership']) if r.get('set') == set_id}
    tg = [e['targets']['primary']] + list(e['targets'].get('secondary', [])); out = []
    for native, v in lab.items():
        k = uid(set_id, native)
        if k not in mem: raise ValueError('a labelled release row is not a member')
        if not all(isinstance(v.get(t), (int, float)) and not isinstance(v.get(t), bool) for t in tg): raise ValueError('a target is missing')
        out.append({'pair_uid': k, 'dataset': set_id, 'cluster': cluster_id(set_id, v.get('cluster', native)), **{t: float(v[t]) for t in tg}})
    if {r['pair_uid'] for r in out} != set(mem): raise ValueError('members without labels')
    return sorted(out, key=lambda r: r['pair_uid'])


def adapter_parser(files, spec):
    """r_registry parser signature (label readouts only): files {'release': dir}, spec the declaration entry (labels.adapter
    names the adapter) -> ({pair_uid: {targets..., cluster}}, info)."""
    a = load_adapter(spec['labels']['adapter']); lab = a.labels(files['release'])
    return {uid(spec['id'], k): dict(v) for k, v in lab.items()}, {'adapter': a.name, 'rows': len(lab)}


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('ingest', 'check', 'items')); ap.add_argument('--set', required=True)
    ap.add_argument('--adapter'); ap.add_argument('--release'); ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    a = ap.parse_args()
    if a.mode == 'items':
        n = a.declared
        rows = label_rows(a.set); p = os.path.join(WORK, f'private/JUN2/official_items_{a.set}.jsonl')
        safeio.write_private(p, rows)
        safeio.write_agg(os.path.join(WORK, f'results/JUN2/R7_items_{a.set}.json'), {'set': a.set, 'declared_line': n, 'n': len(rows),
                        'clusters': len({r['cluster'] for r in rows}), 'items_sha256': safeio.sha256_file(p)})
        safeio.agg(step='ingest', task='items', dataset=a.set, n=len(rows))
        return
    if not a.adapter: refuse('adapter_required')
    rel = release_dir(a.set, a.release)
    ingest(load_adapter(a.adapter), a.set, rel, dry=a.mode == 'check')


if __name__ == '__main__':
    main()
