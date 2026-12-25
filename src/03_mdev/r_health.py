#!/usr/bin/env python3
"""JUN2 health gate (CPU, private; after the MDEV targets and before the selection readout). Applies the declared
label-free gate to every candidate run and writes results/JUN2/R2b_health.json; prints counts only. A run fails if
  - its training loss is not finite (AGG step=train lines of its training logs; no log with phase=done fails as
    no_train_log),
  - trace head (trace, d1): synthetic-validation count tau-b against its own gold < 0.85 (P1, the first 1,000 validation
    pairs of its build, exactly as e_synval.py),
  - list head (list, d1): count tau-b against the 27B teacher's labels on rlistval (1,000 v1 validation pairs) < 0.70,
  - fewer than 99% of its MDEV trace lines or of its MDEV lists parse, or fewer than 99% of the MDEV pairs have an
    output (a missing output counts as unparsed; a missing output file fails as no_output).
The MDEV pairs are rmdev.jsonl, plus rmdevx.jsonl once the extension targets exist (results/JUN2/R1x_targets.json,
written by r_targets.py --parts main,ext).
Training logs: --runs FILE, a JSON list of {tag, family, seed, data_tag[, logs: [GLOB, ...]]} (format and an example:
docs/PIPELINE.md, stage S7; the runs: stage S5), and --logs GLOB, the log pattern of a run without its own logs entry, '{tag}' replaced by the run tag
(default $JUN_WORK/private/logs/*/*{tag}*.log: run t_train.py through run_private.py with a --step that names the tag).
Failed runs are replaced by seeds 1704, then 1705; per family the file lists the passing runs, which are the only
ones r_select.py uses. Also records adapter and merged-index sha256 (checkpoints under $JUN_CKPT/<tag>/) and val loss;
the GPU class and minutes fields are null (they came from the cluster records of the original runs).
  r_health.py [--families rt0,rt1,rt2,rl1,rda,rdb,rl2] [--seeds 1701,1702,1703,1704,1705] [--limit 1000] [--runs F] [--logs G]
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
The run registry and output readers below are shared with r_select.py."""
import os, re, sys, glob, json, math, hashlib, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, gen_parse as SP, jun2lib as J  # noqa: E402
WORK = _paths.WORK; PRIV, RES, CK = f'{WORK}/private', f'{WORK}/results/JUN2', _paths.CKPT
RAW, MAN = f'{PRIV}/JUN2/raw', f'{PRIV}/JUN2/manifests'
# family -> (kind, trace gold, synthetic-validation build, JL2 inference manifest)
FAMILIES = {'rt0': ('trace', 'T0', 'rv1n', 'rinf_t0'), 'rt1': ('trace', 'T1', 'v1', 'rinf_t1'), 'rt2': ('trace', 'T2x', 'v1a2x', 'rinf_t2'),
            'rl1': ('list', None, None, None), 'rl2': ('list', None, None, None),
            'rda': ('dual', 'T1', 'v1', 'rinf_t1'), 'rdb': ('dual', 'T2x', 'v1a2x', 'rinf_t2')}
GATE = {'loss_finite': True, 'synval_tau_b': 0.85, 'list_tau_b': 0.70, 'parse': 0.99, 'coverage': 0.99}
UID = re.compile(r'\{"pair_uid": "((?:[^"\\]|\\.)*)"')


def fam_of(tag): return tag.rsplit('_s', 1)[0]
def tag_of(fam, seed): return f'{fam}_s{seed}'
def has_trace(fam): return FAMILIES[fam][0] in ('trace', 'dual')
def has_list(fam): return FAMILIES[fam][0] in ('list', 'dual')
def trace_raw(tag): return f'{RAW}/{tag}.{FAMILIES[fam_of(tag)][3]}.n1.jsonl'
def list_raw(tag): return f'{RAW}/{tag}.rinf_enum.n1.jsonl'
def num(x): return -9 if x is None else x


def read_gens(path, keep=None):
    """{pair_uid: text of the first generation, or None if the row has none}; rows outside keep are skipped unparsed."""
    out = {}
    for l in open(path):
        m = UID.match(l)
        if keep is not None and m and json.loads(f'"{m.group(1)}"') not in keep: continue
        r = json.loads(l)
        if keep is not None and r['pair_uid'] not in keep: continue
        g = r.get('gens') or []
        out[r['pair_uid']] = (g[0].get('text') or '') if g else None
    return out


def nsent(paths):
    """{pair_uid: (n_ref_sent, n_cand_sent)} from JL2 manifests."""
    out = {}
    for p in paths:
        for l in open(p):
            r = json.loads(l); out[r['pair_uid']] = (r['n_ref_sent'], r['n_cand_sent'])
    return out


def parse_traces(gens, ns, ids):
    """{pair_uid: parsed JL2 items, or None (no output)} and parse counts over ids (as e_eval.py jl2: gen_parse.clean)."""
    its, st = {}, {'n': 0, 'missing': 0, 'lines': 0, 'bad_lines': 0}
    for k in ids:
        t = gens.get(k); st['n'] += 1
        if t is None: its[k] = None; st['missing'] += 1; continue
        its[k], s = J.parse_output(SP.clean(t), *ns.get(k, (None, None)))
        st['lines'] += s['lines']; st['bad_lines'] += s['bad_lines']
    return its, st


def list_counts(gens, ids):
    """{pair_uid: number of enumerated discrepancies, or None (no output or unparseable)} and parse counts over ids."""
    out, st = {}, {'n': 0, 'missing': 0, 'unparsed': 0}
    for k in ids:
        t = gens.get(k); st['n'] += 1
        e = SP.enumerate_items(t) if t is not None else None
        st['missing'] += t is None; st['unparsed'] += t is not None and e is None
        out[k] = float(e['n_items']) if e else None
    return out, st


def trace_parse(st): return 1.0 - st['bad_lines'] / st['lines'] if st['lines'] else 0.0
def coverage(st): return 1.0 - st['missing'] / st['n'] if st['n'] else 0.0
def list_parse(st): return 1.0 - (st['missing'] + st['unparsed']) / st['n'] if st['n'] else 0.0


def ktau(x, y):
    from scipy.stats import kendalltau
    t = kendalltau(x, y).statistic
    return float(t) if t == t else None


def dir_sha(p):
    fs = sorted(os.path.join(a, f) for a, _, ff in os.walk(p) for f in ff)
    return hashlib.sha256(''.join(f'{os.path.relpath(f, p)} {safeio.sha256_file(f)}\n' for f in fs).encode()).hexdigest()


def a8(build):
    """The A8 build of a synthetic-validation build (benchmark-text rows removed by r_text_check.py): the candidates
    train on it and rsynval_<build>.jsonl holds its first validation rows (e_synval.py on <A8 build>_val.jsonl); the
    build itself if A8 did not filter it."""
    b = (json.load(open(f'{RES}/R2_bench_text_check.json')).get('builds') or {}).get(build) or {}
    return (b.get('filtered') or {}).get('tag') or build


def synval_tau(tag, build, limit):
    """e_synval.py count_tau_b: P1 count of the generation (no clean) against the P1 count of the gold, first limit rows."""
    rows = [json.loads(l) for l in open(f'{PRIV}/JUN2/train/{a8(build)}_val.jsonl')][:limit]
    gens = read_gens(trace_raw(tag), {r['id'] for r in rows}); g, p = [], []
    for r in rows:
        u = r['messages'][1]['content']; nr, nc = len(re.findall(r'^\[R\d+\]', u, re.M)), len(re.findall(r'^\[C\d+\]', u, re.M))
        g.append(J.score(J.parse_output(r['target'], nr, nc)[0], 'P1')[0])
        t = gens.get(r['id']); p.append(J.score(J.parse_output(t, nr, nc)[0], 'P1')[0] if t else 0.0)
    return ktau(p, g), len(rows)


def teacher_counts():
    """The 27B teacher's discrepancy count per v1 validation pair (the ENUM targets of v1e)."""
    out = {}
    for l in open(f'{PRIV}/JUN2/train/v1e_val.jsonl'):
        r = json.loads(l)
        if r['id'].endswith(':enum'): out[r['id'][:-5]] = float(json.loads(r['target'])['total'])
    return out


RUNS, LOGS = {}, f'{PRIV}/logs/*/*{{tag}}*.log'                      # set by main(): --runs registry, --logs pattern


def train_logs(tag):
    """The training log files of a run: the globs of its --runs entry, else --logs with '{tag}' replaced by the tag."""
    pats = (RUNS.get(tag) or {}).get('logs') or [LOGS]
    return sorted({p for g in pats for p in glob.glob(g.replace('{tag}', tag))})


def loss_info(tag):
    """Training evidence from the training logs: (loss finite, or None without a finished training log; val loss; GPU
    class: null; minutes: null)."""
    fit, val, done = [], [], []
    for lg in train_logs(tag):
        for l in open(lg, errors='replace'):
            if not l.startswith('AGG ') or 'step=train' not in l.split(): continue
            kv = dict(x.partition('=')[::2] for x in l.split()[1:])
            if kv.get('phase') == 'fit' and 'loss' in kv: fit.append(float(kv['loss']))
            if kv.get('phase') == 'val' and 'val_loss' in kv: val.append(float(kv['val_loss']))
            if kv.get('phase') == 'done' and lg not in done: done.append(lg)
    if not done: return None, None, None, None
    return all(math.isfinite(x) for x in fit + val), (val[-1] if val and math.isfinite(val[-1]) else None), None, None


def health(fam, seed, mdev, ns, teacher, listval, limit):
    tag = tag_of(fam, seed); kind, gold, build, man = FAMILIES[fam]
    paths = ([trace_raw(tag)] if has_trace(fam) else []) + ([list_raw(tag)] if has_list(fam) else [])
    have = [p for p in paths if os.path.exists(p)]
    if not have and not os.path.isdir(f'{CK}/{tag}'): return None             # never trained
    r = {'family': fam, 'kind': kind, 'seed': seed, 'gold': gold, 'reasons': [] if len(have) == len(paths) else ['no_output']}
    ok, r['val_loss'], r['gpu'], r['minutes'] = loss_info(tag)
    r['loss_finite'] = ok
    if ok is None: r['reasons'].append('no_train_log')
    elif not ok: r['reasons'].append('loss_not_finite')
    if has_trace(fam) and trace_raw(tag) in have:
        _, st = parse_traces(read_gens(trace_raw(tag), set(mdev)), ns, mdev)
        r['trace_line_parse'], r['trace_coverage'], r['n_mdev'] = round(trace_parse(st), 5), round(coverage(st), 5), st['n']
        t, r['n_synval'] = synval_tau(tag, build, limit); r['synval_tau_b'] = None if t is None else round(t, 5)
        if r['trace_line_parse'] < GATE['parse']: r['reasons'].append('trace_parse')
        if r['trace_coverage'] < GATE['coverage']: r['reasons'].append('trace_coverage')
        if t is None or t < GATE['synval_tau_b']: r['reasons'].append('synval_tau')
    if has_list(fam) and list_raw(tag) in have:
        gens = read_gens(list_raw(tag), set(mdev) | set(listval))
        _, st = list_counts(gens, mdev); r['list_parse'], r['n_mdev'] = round(list_parse(st), 5), st['n']
        lc, _ = list_counts(gens, listval); ids = [k for k in listval if k in teacher]
        t = ktau([lc[k] or 0.0 for k in ids], [teacher[k] for k in ids]); r['list_tau_b'], r['n_listval'] = (None if t is None else round(t, 5)), len(ids)
        if r['list_parse'] < GATE['parse']: r['reasons'].append('list_parse')
        if t is None or t < GATE['list_tau_b']: r['reasons'].append('list_tau')
    a, m = f'{CK}/{tag}/adapter', f'{CK}/{tag}/merged/model.safetensors.index.json'
    r['adapter_sha256'] = dir_sha(a) if os.path.isdir(a) else None
    r['merged_index_sha256'] = safeio.sha256_file(m) if os.path.isfile(m) else None
    r['pass'] = not r['reasons']
    return tag, r


def main():
    global LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', default='rt0,rt1,rt2,rl1,rda,rdb,rl2'); ap.add_argument('--seeds', default='1701,1702,1703,1704,1705')
    ap.add_argument('--limit', type=int, default=1000)
    ap.add_argument('--runs', help='JSON list of {tag, family, seed, data_tag[, logs]} (format: docs/PIPELINE.md, stage S7)')
    ap.add_argument('--logs', default=LOGS, help="training log glob of a run without logs in --runs; '{tag}' is replaced by the run tag")
    a = ap.parse_args()
    safeio.require_private_runner()
    LOGS = a.logs
    if a.runs:
        for e in json.load(open(a.runs)):
            if not isinstance(e, dict) or not all(k in e for k in ('tag', 'family', 'seed', 'data_tag')) or e['tag'] != tag_of(e['family'], e['seed']):
                raise SystemExit('--runs: each entry is {tag, family, seed, data_tag[, logs]} with tag = <family>_s<seed>')
            RUNS[e['tag']] = e
    ext = os.path.exists(f'{RES}/R1x_targets.json')                     # the extension pairs are MDEV pairs too
    if ext and not os.path.exists(f'{MAN}/rmdevx.jsonl'):
        safeio.agg(step='r_health', check='inputs', status='refused_no_rmdevx'); sys.exit(65)
    ns = nsent([f'{MAN}/rmdev.jsonl'] + ([f'{MAN}/rmdevx.jsonl'] if ext else [])); mdev = sorted(ns)
    teacher = teacher_counts(); listval = [json.loads(l)['pair_uid'] for l in open(f'{MAN}/rlistval.jsonl')]
    runs, fams = {}, {}
    for fam in a.families.split(','):
        for s in a.seeds.split(','):
            got = health(fam, int(s), mdev, ns, teacher, listval, a.limit)
            if not got: continue
            tag, r = got; runs[tag] = r
            fams.setdefault(fam, {'passing': [], 'failed': []})['passing' if r['pass'] else 'failed'].append(tag)
            safeio.agg(step='R2b', task=tag, status='pass' if r['pass'] else 'fail', synval=num(r.get('synval_tau_b')),
                      list_tau=num(r.get('list_tau_b')), trace_parse=num(r.get('trace_line_parse')),
                      list_parse=num(r.get('list_parse')), reasons=len(r['reasons']))
    for d in fams.values(): d['n_passing'] = len(d['passing'])
    safeio.write_agg(f'{RES}/R2b_health.json', {'gate': GATE, 'runs': runs, 'families': fams, 'mdev_pairs': len(mdev),
                                               'mdev_extended': ext, 'rlistval_pairs': len(listval), 'limit': a.limit})
    safeio.agg(step='R2b', task='summary', runs=len(runs), passing=sum(r['pass'] for r in runs.values()),
              families=len(fams), short_families=sum(d['n_passing'] < 3 for d in fams.values()))


if __name__ == '__main__':
    main()
