#!/usr/bin/env python3
"""CC3 shared names and helpers: the item-level checks (CC3), run after the configuration is frozen. Importing reads
nothing and needs no private runner; the scoring helpers import e_eval and atoms when called.
  names    SETS: the MIMIC battery (validate/test-split patients), the IU battery without RadEvalX reports, the device
           battery and the MDEV repair set; BATTERIES (set -> battery source); the CC3 manifests and output names (cc3 every
           pair, cc3_c<k> the chunks of the slow units, cc3sub the CRIMSON subsample); DECLARED, the declared
           systems (_paths.CC3_SPEC, default configs/cc3_w05.json); SEED, B
  rule     count_scale(d) = x_test.scale(d): a declared system is count-producing when its readout is a count ('count'):
           the JUN family, every DIRECT and ENUM judge (native and significant-error readouts), the backbone and teacher
           counts, the count readouts of the runners (chest2err, CREPE, GREEN, MedVAL, RadMatch) and CRIMSON's count.
           The similarity metrics and the *_score / risk readouts are 'score'. ncand and nref count sentences, not errors
           (error_count False: no MAE or exact count)
  helpers  override() (the tag rule: CC3 is the declared readout, any other tag a sensitivity readout with a real override),
           declared(), views(), scope_ids(), manifests_view(), resolve_present(), scores_of(), rows_of(), score_systems(),
           placements() (the GPU placement of each unit of the original runs; not available here: {}, so mixed_hardware is
           null), write_once() (private rows) and write_agg_once() (public JSON; an identical rerun leaves the file
           untouched, a different one refuses)
  TYPE     the expected trace statuses and list categories of each typed operator"""
import os, re, sys, json, hashlib
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402

SEED, B = 20261105, 10000
MAN = 'private/JUN2/manifests'
BATTERIES = {'bat_mimic': 'private/manifests/battery_mimic.jsonl', 'bat_iu': f'{MAN}/battery_iuf.jsonl',
             'bat_device': 'private/manifests/battery_device.jsonl'}
REPAIR = 'repair_mdev'
REPAIR_PREFIX = f'{MAN}/repair_mdev'
SETS = tuple(BATTERIES) + (REPAIR,)
WHOLE, SUB, CHUNKS = 'cc3', 'cc3sub', 4
RTEST, RENUM, ATOMIZE = f'{MAN}/rtest_cc3.jsonl', f'{MAN}/renum_test_cc3.jsonl', f'{MAN}/atomize_cc3.jsonl'
ATOMS = 'private/JUN2/atoms/oracle_cc3_v1.jsonl'
DECLARED, VIEWS = _paths.CC3_SPEC, 'results/JUN2/CC3_views.json'   # VIEWS: relative to $JUN_WORK
FROZEN = ('rt2_s1702', 'rl1_s1703')
CONTROLS = ('rt2_s1701', 'rl1_s1702')              # the other seed of each frozen adapter: two_trace and two_list
DEVICE_NOTE = ('reported only: the truth uses aligner-v2 tip classes (circular for gold_pipeline and teacher_ens, which align '
               'with devpos); built from v1 validation groups')
GROUPS = ('jun', 'ablation', 'C_LLM', 'C_trained', 'C_text', 'backbone', 'teacher', 'trivial')
TYPE = {'D1_devpos': ({'LOCATION'}, {'C'}), 'E1_delete': ({'MISSING'}, {'B'}), 'E2_insert': ({'ADDED'}, {'A'}),
        'E3_neg_to_pos': ({'CONTRADICTED', 'ADDED'}, {'A'}), 'E4_pos_to_neg': ({'CONTRADICTED', 'MISSING'}, {'B'}),
        'E5_laterality': ({'LOCATION'}, {'C'}), 'E6_severity': ({'SEVERITY'}, {'D'}), 'E7_measurement': ({'SEVERITY'}, {'D'}),
        'E8_temporal': ({'TEMPORAL'}, {'E', 'F'})}
COUNT_KINDS = ('jl2', 'jl2mean', 'jl2soft', 'jl2multi', 'jl2med', 'jl2enuma1', 'jl2enumsiga1', 'enummean', 'enummeanb3',
               'jl2multib3', 'enum_n', 'enum_sig', 'direct_int', 'direct_ev', 'oracle', 'oracleenum', 'ncand', 'nref')     # x_test
RUNNER_OPT = re.compile(r'(?:(inv|neg):)?([A-Za-z_][A-Za-z0-9_]*)')                                                    # e_eval
TOL = 1e-9                                         # float tolerance of 'score = no_error' and of a repair's change


def chunk(k):
    return f'cc3_c{k}'


def bench(name):
    return f'{MAN}/bench_{name}.jsonl'


def count_scale(d):
    """x_test.scale of a declared system: the declared scale, else the kind's (crimson / runner by OPTION)."""
    if d.get('scale') in ('count', 'score'): return d['scale']
    if d['kind'] == 'crimson': return 'count' if d.get('option') == 'count' else 'score'
    if d['kind'] == 'runner': return 'count' if RUNNER_OPT.fullmatch(d.get('option') or 'count').group(1) is None else 'score'
    return 'count' if d['kind'] in COUNT_KINDS else 'score'


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def jl(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


def battery(s):
    """Rows of battery s, every pair_uid unique: the legacy device builder gave 6 pair_uids to two different pairs each
    (same operator, different texts), so in file order the k-th occurrence (k >= 2) of a
    pair_uid becomes '<uid>~d<k>' and all pairs are kept. Every CC3 reader of a battery uses this."""
    seen, out = {}, []
    for r in jl(os.path.join(work_root(), BATTERIES[s])):
        k = seen[r['pair_uid']] = seen.get(r['pair_uid'], 0) + 1
        out.append(r if k == 1 else dict(r, pair_uid=f"{r['pair_uid']}~d{k}"))
    return out


def work_root():
    return _paths.WORK


def override(E, a, sysd, refuse):
    """(policy, w) of JUN for a readout (args a: tag, policy, w): under tag CC3 the declared ones (an override refuses);
    another tag is a sensitivity readout whose --policy / --w must differ from the declared ones (else it would be a second
    readout of the declared configuration); the override also sets the trace's (jun_trace) policy."""
    if not re.fullmatch(r'[A-Za-z0-9_]{1,24}', a.tag): refuse('bad_tag')
    pol, w = E.a1_opt(sysd['jun']['option']) if 'jun' in sysd else (None, None)
    if a.tag == 'CC3':
        if a.policy or a.w is not None: refuse('override_needs_its_own_tag')
        return pol, w
    p2, w2 = a.policy or pol, a.w if a.w is not None else w
    if 'jun' not in sysd or (p2, w2) == (pol, w): refuse('sensitivity_tag_needs_an_override')
    E.a1_opt(f'{p2}:{w2}'); sysd['jun']['option'] = f'{p2}:{w2}'
    if 'jun_trace' in sysd: sysd['jun_trace']['option'] = p2
    return p2, w2


def declared():
    with open(os.path.join(work_root(), DECLARED)) as f: return json.load(f)


def views():
    with open(os.path.join(work_root(), VIEWS)) as f: return json.load(f)


def scope_ids():
    """{'full': [pair_uid in bench_cc3 order], 'sub': [...]} and {pair_uid: set} of the CC3 manifests."""
    full = jl(os.path.join(work_root(), bench(WHOLE))); sub = jl(os.path.join(work_root(), bench(SUB)))
    return {'full': [r['pair_uid'] for r in full], 'sub': [r['pair_uid'] for r in sub]}, {r['pair_uid']: r['set'] for r in full}


def resolve_present(kind, path):
    """(RAWPATH of the files that exist, absolute, '+' / ',' joined; the declared files that do not exist). RAWPATH is None
    when some '+' part has no file yet (a unit has not run). ncand / nref take '-'."""
    if kind in ('ncand', 'nref'): return path, []
    parts, missing = [], []
    for part in path.split('+'):
        fs = [q for q in part.split(',') if q]
        have = [os.path.join(work_root(), q) for q in fs if os.path.exists(os.path.join(work_root(), q))]
        missing += [q for q in fs if not os.path.exists(os.path.join(work_root(), q))]
        if not have: return None, missing
        parts.append(','.join(have))
    return '+'.join(parts), missing


def scores_of(E, d, path, ns):
    """Per-pair scores of a declared system on the files present (e_eval.system_scores; the align features of an oracle
    kind as x_test.score_all sets them; CRIMSON's reader takes one file, so several are read one by one)."""
    if d['kind'] in ('oracle', 'oracleenum'):
        import atoms as A
        keep = ','.join(sorted(A.FEATURES))
        try:
            A.set_features(d.get('align_features', keep)); return E.system_scores(d['kind'], path, d.get('option'), ns)[0]
        finally: A.set_features(keep)
    if d['kind'] == 'crimson':
        out = {}
        for q in path.split(','): out.update(E.system_scores('crimson', q, d.get('option'), ns)[0])
        return out
    return E.system_scores(d['kind'], path, d.get('option'), ns)[0]


def rows_of(E, d, path, texts):
    """Pairs with an output row in every '+' part (parse aside): the runs that exist. The atoms part of an oracle kind
    covers a pair when both its texts were atomized (keys sha256(text)[:16])."""
    if d['kind'] in ('ncand', 'nref'): return set(texts)
    H = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]
    have = None
    for i, part in enumerate(path.split('+')):
        keys = set(E.read_raw(part))
        if i == 0 and d['kind'] in ('oracle', 'oracleenum'): keys = {k for k, (r, c) in texts.items() if H(r) in keys and H(c) in keys}
        have = keys if have is None else have & keys
    return have or set()


def score_systems(E, sysd, ids, set_of, sets, ns, texts):
    """Scores of every declared system on the files present and its coverage of the pairs of its scope in the given sets:
    (scores {system: {pair_uid: score | None}}, resolved paths, info {system: status ok | incomplete | missing, rows, scored,
    placements, mixed_hardware, ...}, missing, incomplete). rows = share of the pairs with an output row in every '+' part;
    scored = share with a score; placements: where each of the system's units ran (placements()); mixed_hardware: its units
    ran on more than one GPU type or args variant (a chunked judge whose chunks ran on H100 and on L40S); null when no
    placement record is available (always, outside the original runs)."""
    S, P, info, missing, incomplete, where = {}, {}, {}, [], [], placements()
    for s, d in sysd.items():
        path, absent = resolve_present(d['kind'], d['path'])
        pairs = [k for k in ids[d['scope']] if set_of[k] in sets]
        pl, mixed, unplaced = placement_of(d.get('units', []), where)
        e = {'group': d['group'], 'kind': d['kind'], 'readout': d.get('readout', 'native'), 'scope': d['scope'], 'error_count': d['error_count'],
             'files_absent': len(absent), 'pairs': len(pairs), 'placements': pl, 'mixed_hardware': mixed, 'units_unplaced': len(unplaced)}
        if path is None or not pairs:
            missing.append(s); info[s] = dict(e, status='missing', rows=0.0, scored=0.0); continue
        sc = scores_of(E, d, path, ns); rows = rows_of(E, d, path, texts)
        r_cov = sum(k in rows for k in pairs) / len(pairs); s_cov = sum(sc.get(k) is not None for k in pairs) / len(pairs)
        st = 'missing' if r_cov == 0 else 'incomplete' if r_cov < 1 else 'ok'
        info[s] = dict(e, status=st, rows=round(r_cov, 4), scored=round(s_cov, 4))
        if st == 'missing': missing.append(s); continue
        if st == 'incomplete': incomplete.append(s)
        S[s], P[s] = sc, path
    return S, P, info, missing, incomplete


def manifests_view():
    """(ns {pair_uid: (n_ref_sent, n_cand_sent)}, texts {pair_uid: (reference, candidate)}, the JL2 manifest path)."""
    p = os.path.join(work_root(), RTEST); rt = jl(p)
    return {r['pair_uid']: (r['n_ref_sent'], r['n_cand_sent']) for r in rt}, {r['pair_uid']: (r['reference'], r['candidate']) for r in rt}, p


def placements():
    """{unit: 'gpu:variant'} of every unit of the original runs. That record is not released: {}."""
    return {}


def placement_of(units, where):
    """(placement per unit, mixed hardware: the units ran on more than one GPU type or args variant, or None without a
    placement record; unplaced units)."""
    pl = {u: where.get(u, 'unknown') for u in units}
    mixed = len({v for v in pl.values() if v != 'unknown'}) > 1 if where else None
    return pl, mixed, sorted(u for u, v in pl.items() if v == 'unknown')


def write_once(rel, rows, refuse):
    """Write private rows once: an existing file must hold exactly these rows (refuse('existing_output_differs') if not).
    Returns ({file, rows, sha256}, 'written' | 'kept'); the status is for the printed counts only."""
    import safeio
    p = os.path.join(work_root(), rel)
    if os.path.exists(p):
        if jl(p) != rows: refuse('existing_output_differs')
        st = 'kept'
    else: safeio.write_private(p, rows); st = 'written'
    return {'file': rel, 'rows': len(rows), 'sha256': sha256_file(p)}, st


def write_agg_once(rel, obj, refuse):
    """Write a public aggregate once (safeio.write_agg): an existing file must hold the same object (it is left untouched,
    so its sha256 stays the recorded one); a different one refuses ('existing_results_differ')."""
    import safeio
    p = os.path.join(work_root(), rel)
    if os.path.exists(p):
        with open(p) as f: have = json.load(f)
        if have != json.loads(json.dumps(obj)): refuse('existing_results_differ')
        return 'kept'
    safeio.write_agg(p, obj); return 'written'
