#!/usr/bin/env python3
"""JUN2 MDEV targets (CPU, private). Parses the judges' readings of the MDEV pairs and of the judge sample of K, admits
readings, builds the decisive and robustness targets, the teacher targets, reliability and the variance-only extension
check, and writes the MDEV item table (cluster = reference). Reads no candidate output and no benchmark file. Names,
reading files and minimum-parsed rules come from r_names.py (shared with r_select.py).
Readings (frozen system_enum_v1 + prompt_enum_v1 / prompt_direct_v1; greedy; membership fixed before any reading): the
panel g31e g31d q32e q32d (Gemma 4 31B-it and Qwen3-32B, ENUM / DIRECT) and the blind judge goe god (gpt-oss-120b,
reasoning effort low, files gptoss.*), which is not in y_panel: its DIRECT reading joins y_noenum, its readings form
y_blind. ENUM = number of parsed discrepancies (`total` ignored), DIRECT = first integer, both through gen_parse (reasoning
removed; a gpt-oss harmony output keeps only its final channel). A blind-judge output whose reasoning never reached the final
channel is missing. A missing or unparseable reading is missing, never 0.
Admission (before any candidate readout), equal for every judge: parse >= 0.95 on each view; on rmdevk_j null specificity
>= 0.80, detection >= 0.80 and tau-b against the planted count >= 0.50. A failed reading leaves every panel; fewer than 3
admitted panel readings stops the run (exit 2). Targets: see r_names.py (mean of the admitted member readings
that parsed, defined when at least min(minimum, members) parsed), plus y_panel_z, y_panel_sig, y_enum (27B ENUM runs) and
y_oracle_<v>_<P> (27B atomiser + atoms.align with aligner v and policy P).
Variance-only check: 95% half-width of the mean-of-views paired difference untuned-4B DIRECT expected count
minus its ENUM count, against y_panel and against y_noenum (cluster bootstrap over references); the extension is due if
either exceeds --variance-threshold.
Order of use: the targets are written after the selection rule is fixed and before any candidate readout. --parts main
(default) scores the main pairs and writes results/JUN2/R3b_targets.json. --parts main,ext is the extension rerun: only
if the main targets file (--frozen-agg) says the extension is due; the extension raw files (r_names.ext_file) of every
reading present in the main run; the admitted readings must equal the main run's; it writes results/JUN2/R1x_targets.json
(never the main targets file) and keeps the main items file as <out>.r3b.jsonl.
  r_targets.py --raw DIR --atoms ATOMS --k K_TRUTH --out ITEMS [--admission 0.95,0.80,0.80,0.50] [--variance-threshold 0.016]
  r_targets.py --parts main,ext ...      (extension rerun)
Writes ITEMS (default private/JUN2/mdev/rmdev_items.jsonl) and results/JUN2/R3b_targets.json (R1x_targets.json). Counts only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, re, json, math, shutil, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio, gen_parse as SP, jun2lib as J, atoms as A, r_names as N  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
WORK = _paths.WORK
P = f'{WORK}/private/JUN2'
READ = {n: (m, k, ','.join(fs)) for n, (m, k, fs) in N.READINGS.items()}     # name: (model, kind, 'file[,file]')
VIEWS, POLICIES = N.VIEWS, N.POLICIES
Ht = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]
DIG = {str(d): d for d in range(10)}
OPEN_FINAL = re.compile(r'<\|channel\|>\s*final\b')


def refuse(why, step='R3b'):
    safeio.agg(step=step, check='order', status='refused_' + why); sys.exit(65)


def harmony_open(t):
    """A gpt-oss output whose reasoning never reached the final channel (also when an 'analysis' channel is followed by a
    space, which gen_parse.clean leaves as it is); blind-judge readings only."""
    s = (t or '').lstrip()
    if '<|channel|>' in s: return not OPEN_FINAL.search(s)
    return s.startswith('analysis') and 'assistantfinal' not in s


def value(kind, gens, harmony=False):
    """(count, significant count) of one generation row; (None, None) when missing or unparseable."""
    if not gens: return None, None
    g = gens[0]; t = g.get('text') or ''
    if harmony and harmony_open(t): return None, None
    if kind == 'enum':
        e = SP.enumerate_items(t)
        return (e['n_items'], e['n_sig']) if e else (None, None)
    if kind == 'direct': return SP.direct_count(t), None
    ps = {}                                                     # direct_ev, as e_eval.py: first-token digits, renormalised
    for tok, lp in g.get('first_token_top') or []:
        x = (tok or '').strip()
        if x in DIG: ps[DIG[x]] = ps.get(DIG[x], 0.0) + math.exp(lp)
    z = sum(ps.values())
    return ((sum(d * p for d, p in ps.items()) / z) if z > 0 else SP.direct_count(t)), None


def read(paths):
    out = {}
    for p in paths:
        for l in open(p):
            if l.strip(): r = json.loads(l); out[r['pair_uid']] = r.get('gens') or []
    return out


def tau_b(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2: return None
    return float(kendalltau(x, y).statistic)


def mean_k(vals, k):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v and len(v) >= k else None


def vcheck(items, target, B, seed, views):
    """95% interval of the mean over views of tau_b(4B DIRECT ev) - tau_b(4B ENUM) against target; references resampled
    within each view (cluster_bootstrap cluster bootstrap, both systems on shared draws)."""
    from cluster_bootstrap import bootstrap_tau, weights_for
    draws, est, n = [], [], {}
    for i, v in enumerate(views):
        rs = sorted((it for it in items if it['dataset'] == v and it[target] is not None and it['r'].get('q4bd') is not None
                     and it['r'].get('q4be') is not None), key=lambda it: it['pair_uid'])
        n[v] = len(rs)
        if len(rs) < 3 or len({it['cluster'] for it in rs}) < 2: return {'pairs': n, 'halfwidth': None}
        y = np.array([it[target] for it in rs], float); g = [it['cluster'] for it in rs]; W = weights_for(g, B, seed + i)
        ra, da = bootstrap_tau(np.array([it['r']['q4bd'] for it in rs], float), y, g, W)
        rb, db = bootstrap_tau(np.array([it['r']['q4be'] for it in rs], float), y, g, W)
        if ra['estimate'] is None or rb['estimate'] is None: return {'pairs': n, 'halfwidth': None}
        draws.append(da - db); est.append(ra['estimate'] - rb['estimate'])
    d = np.mean(draws, axis=0); d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'pairs': n, 'estimate': round(float(np.mean(est)), 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)], 'halfwidth': round(float(hi - lo) / 2, 5)}


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=f'{P}/mdev/raw'); ap.add_argument('--pairs', default=f'{P}/mdev/mdev_pairs.jsonl')
    ap.add_argument('--k', default=f'{P}/mdev/k_truth.jsonl'); ap.add_argument('--atoms', default=f'{P}/atoms/oracle_rmdev_v1.jsonl')
    ap.add_argument('--out', default=f'{P}/mdev/rmdev_items.jsonl')
    ap.add_argument('--agg', help='default results/JUN2/R3b_targets.json; R1x_targets.json in the extension rerun')
    ap.add_argument('--frozen-agg', default=f'{WORK}/results/JUN2/R3b_targets.json', help='the main targets file (written by the main run)')
    ap.add_argument('--reading', action='append', default=[], help='NAME=MODEL:KIND:FILE[,FILE] (adds or replaces a reading)')
    ap.add_argument('--panel', default=','.join(N.PANEL)); ap.add_argument('--blind', default=','.join(N.BLIND))
    ap.add_argument('--noenum-extra', default='')
    ap.add_argument('--absent', default='', help='readings declared absent: never read, even if a file exists; they fail admission (disclosed). '
                                                 'The extension rerun keeps the absences the main run recorded')
    ap.add_argument('--oracle', default=','.join(f'{v}={s}' for v, s in N.ORACLE_FEATURES.items())); ap.add_argument('--parts', default='main')
    ap.add_argument('--admission', default='0.95,0.80,0.80,0.50'); ap.add_argument('--variance-threshold', type=float, default=0.016)
    ap.add_argument('--boot', type=int, default=10000); ap.add_argument('--seed', type=int, default=20261102)
    a = ap.parse_args()
    th_parse, th_null, th_det, th_tau = map(float, a.admission.split(','))

    # ---------------------------------------------------------------------------------------------- main run or extension rerun
    parts = set(a.parts.split(','))
    if parts not in ({'main'}, {'main', 'ext'}): raise SystemExit('--parts is main or main,ext')
    rerun = parts == {'main', 'ext'}                     # the extension rerun, after the main targets were written
    frozen = None
    if rerun:
        frozen = json.load(open(a.frozen_agg)) if os.path.exists(a.frozen_agg) else None
        if frozen is None: refuse('no_main_targets')
        if not (frozen.get('variance_check') or {}).get('extension_due'): refuse('extension_not_due')
    agg = a.agg or f"{WORK}/results/JUN2/{'R1x' if rerun else 'R3b'}_targets.json"
    if rerun and os.path.realpath(agg) == os.path.realpath(a.frozen_agg): refuse('would_overwrite_R3b_targets')

    # ---------------------------------------------------------------------------------------------- readings
    rd = {k: (m, kd, [os.path.join(a.raw, f) for f in fs.split(',')]) for k, (m, kd, fs) in READ.items()}
    for x in a.reading:
        n, spec = x.split('=', 1); m, kd, fs = spec.split(':', 2); rd[n] = (m, kd, [f if os.path.isabs(f) else os.path.join(a.raw, f) for f in fs.split(',')])
    files = {n: fs + ([os.path.join(os.path.dirname(f), N.ext_file(os.path.basename(f))) for f in fs] if 'ext' in parts else []) for n, (_, _, fs) in rd.items()}
    panel, blind, extra = [x for x in a.panel.split(',') if x], [x for x in a.blind.split(',') if x], [x for x in a.noenum_extra.split(',') if x]
    judges = panel + blind + extra
    if len(set(judges)) != len(judges) or set(judges) - set(rd): raise SystemExit('--panel, --blind and --noenum-extra must name distinct known readings')
    absent = {x for x in a.absent.split(',') if x}
    if rerun:
        was = set(frozen.get('absent_readings') or [])
        if absent - was: refuse('absent_changed')
        absent = was
    lost = [n for n in rd if not all(os.path.exists(f) for f in files[n])]
    if set(lost) - absent: raise SystemExit('reading files missing (declare with --absent): ' + ','.join(sorted(set(lost) - absent)))
    lost = sorted(set(lost) | (absent & set(rd)))
    pairs = [p for p in map(json.loads, open(a.pairs)) if p['part'] in parts]
    ktr = [k for k in map(json.loads, open(a.k)) if k['judge'] and not k['reported_only']]
    raw = {n: read(files[n]) if n not in lost else {} for n in rd}
    val = {n: {u: value(rd[n][1], g, rd[n][0] in N.HARMONY_MODELS) for u, g in raw[n].items()} for n in rd}
    cnt = lambda n, u: (val[n].get(u) or (None, None))[0]
    main_pairs = [p for p in pairs if p['part'] == 'main']
    kind = lambda n: rd[n][1]; model = lambda n: rd[n][0]

    # ---------------------------------------------------------------------------------------------- admission
    adm, rep = {}, {}
    for n in judges:
        pv = {v: round(sum(cnt(n, p['pair_uid']) is not None for p in main_pairs if p['view'] == v) / max(1, sum(p['view'] == v for p in main_pairs)), 4) for v in VIEWS}
        kv = [(cnt(n, k['pair_uid']), k) for k in ktr]; kp = [(c, k) for c, k in kv if c is not None]
        nul = [c == 0 for c, k in kp if k['n_errors'] == 0]; det = [c >= 1 for c, k in kp if k['n_errors'] == 1 and k['op'].startswith('E')]
        r = {'model': model(n), 'prompt': kind(n), 'role': 'panel' if n in panel else 'blind' if n in blind else 'noenum_extra',
             'files': [os.path.basename(f) for f in files[n]], 'absent': n in lost, 'parse_by_view': pv,
             'parse_k': round(len(kp) / max(1, len(kv)), 4), 'null_specificity': round(float(np.mean(nul)), 4) if nul else None,
             'detection': round(float(np.mean(det)), 4) if det else None, 'k_tau_b': tau_b([c for c, _ in kp], [k['n_errors'] for _, k in kp]),
             'n_null': len(nul), 'n_single': len(det)}
        r['admitted'] = bool(not r['absent'] and all(x >= th_parse for x in pv.values()) and r['null_specificity'] is not None and r['null_specificity'] >= th_null
                             and r['detection'] is not None and r['detection'] >= th_det and r['k_tau_b'] is not None and r['k_tau_b'] >= th_tau)
        rep[n], adm[n] = r, r['admitted']
        safeio.agg(step='R3b', task='admission', variant=n, admitted=int(r['admitted']), parse_min=min(pv.values()), null_spec=r['null_specificity'] if r['null_specificity'] is not None else -9,
                  detection=r['detection'] if r['detection'] is not None else -9, k_tau=round(r['k_tau_b'], 4) if r['k_tau_b'] is not None else -9)
    pin, bin_, xin = [n for n in panel if adm[n]], [n for n in blind if adm[n]], [n for n in extra if adm[n]]
    admitted = pin + bin_ + xin
    if rerun and admitted != list(frozen.get('admitted') or []): refuse('admission_changed')
    groups = {N.Y_PANEL: pin, N.Y_NOENUM: [n for n in pin + bin_ if kind(n) == 'direct'] + xin, N.Y_ENUM_ONLY: [n for n in pin if kind(n) == 'enum']}
    for m in dict.fromkeys(list(N.MODEL) + [model(n) for n in panel + blind]):          # every r_names column, even when empty
        groups['y_' + N.MODEL.get(m, m)] = [n for n in pin + bin_ if model(n) == m]
    for m in dict.fromkeys([c for c, nm in N.MODEL.items() if nm in N.LOMO] + [model(n) for n in panel]):
        groups['y_lomo_' + N.MODEL.get(m, m)] = [n for n in pin if model(n) != m]
    groups = {g: (mem, N.MIN_PARSED.get(g, 3 if g.startswith('y_lomo_') else 2)) for g, mem in groups.items()}
    panel_ok = len(pin) >= 3

    # ---------------------------------------------------------------------------------------------- targets
    zs = {}
    for n in pin:
        x = np.array([c for c in (cnt(n, p['pair_uid']) for p in pairs) if c is not None], float)
        zs[n] = (float(x.mean()), float(x.std())) if len(x) else (0.0, 0.0)
    feats = dict(x.split('=', 1) for x in a.oracle.split(',') if x)
    atoms = {}
    for f in [x for x in a.atoms.split(',') if x]:
        for l in open(f):
            r = json.loads(l)
            if r.get('gens'):
                t = r['gens'][0]['text']
                if '</think>' in t: o = SP._first_json(SP.clean(t)); t = json.dumps(o) if o is not None else ''
                atoms[r['pair_uid']] = t
    oracle, keep, usable = collections.defaultdict(dict), A.FEATURES, collections.Counter()
    try:
        for v, spec in feats.items():
            A.set_features(spec)
            for p in pairs:
                ra = A.parse_atoms(atoms.get(Ht(p['reference']), ''), len(J.segment(p['reference'])))
                ca = A.parse_atoms(atoms.get(Ht(p['candidate']), ''), len(J.segment(p['candidate'])))
                usable[v] += ra is not None and ca is not None
                if ra is None and ca is None: continue
                its = A.align(ra or [], ca or [])
                for pol in POLICIES: oracle[f'y_oracle_{v}_{pol}'][p['pair_uid']] = float(J.score(its, pol)[0])
    finally:
        A.set_features(','.join(sorted(keep)))
    en = [n for n in pin if kind(n) == 'enum']
    items = []
    for p in pairs:
        u = p['pair_uid']; it = {'pair_uid': u, 'dataset': p['view'], 'cluster': p['cluster'], 'part': p['part'], 'third': p.get('third'), 'metric': p.get('metric')}
        for g, (mem, k) in groups.items():
            it[g] = mean_k([cnt(n, u) for n in mem], min(k, len(mem))) if mem else None
        it['n_panel'] = sum(cnt(n, u) is not None for n in pin)
        it['y_panel_z'] = mean_k([(cnt(n, u) - zs[n][0]) / zs[n][1] if cnt(n, u) is not None and zs[n][1] > 0 else None for n in pin],
                                 min(N.MIN_PARSED['y_panel_z'], len(pin))) if pin else None
        it['y_panel_sig'] = mean_k([(val[n].get(u) or (None, None))[1] for n in en], min(N.MIN_PARSED['y_panel_sig'], len(en))) if en else None
        it['y_enum'] = mean_k([cnt(n, u) for n in N.TEACHER if n in rd], N.MIN_PARSED[N.Y_ENUM])
        for k, d in sorted(oracle.items()): it[k] = d.get(u)
        it['r'] = {n: cnt(n, u) for n in sorted(rd)}
        items.append(it)

    # ---------------------------------------------------------------------------------------------- reliability, variance
    rel = {}
    sb = lambda k, rbar: round(k * rbar / (1 + (k - 1) * rbar), 4) if rbar is not None and k > 0 and 1 + (k - 1) * rbar != 0 else None
    for v in VIEWS:
        vs = [it for it in items if it['dataset'] == v and it['part'] == 'main']; pw = {}
        for i, x in enumerate(admitted):
            for y in admitted[i + 1:]:
                xy = [(it['r'][x], it['r'][y]) for it in vs if it['r'][x] is not None and it['r'][y] is not None]
                t = tau_b([q[0] for q in xy], [q[1] for q in xy]); pw[f'{x}.{y}'] = round(t, 4) if t is not None else None
        def rbar(mem):
            m = [pw.get(f'{x}.{y}') for i, x in enumerate(admitted) for y in admitted[i + 1:] if x in mem and y in mem]
            m = [t for t in m if t is not None]
            return float(np.mean(m)) if m else None
        rp, rn = rbar(pin), rbar(groups[N.Y_NOENUM][0])
        rel[v] = {'pairwise_tau_b': pw, 'mean_pairwise_tau_b': round(rp, 4) if rp is not None else None, 'spearman_brown_panel': sb(len(pin), rp),
                  'mean_pairwise_tau_b_noenum': round(rn, 4) if rn is not None else None, 'spearman_brown_noenum': sb(len(groups[N.Y_NOENUM][0]), rn)}
    vc = {t: vcheck([it for it in items if it['part'] in parts], t, a.boot, a.seed, VIEWS) for t in (N.Y_PANEL, N.Y_NOENUM)}
    due = any((x.get('halfwidth') or 0) > a.variance_threshold for x in vc.values())
    vc.update(threshold=a.variance_threshold, extension_due=bool(due and parts == {'main'}), B=a.boot, seed=a.seed,
              computable=all(x.get('halfwidth') is not None for x in vc.values() if isinstance(x, dict)))

    # ---------------------------------------------------------------------------------------------- outputs
    tgt = {}
    for g, (mem, k) in list(groups.items()) + [('y_panel_z', (pin, N.MIN_PARSED['y_panel_z'])), ('y_panel_sig', (en, N.MIN_PARSED['y_panel_sig'])),
                                               (N.Y_ENUM, (list(N.TEACHER), N.MIN_PARSED[N.Y_ENUM]))]:
        tgt[g] = {'members': mem, 'min_parsed': min(k, len(mem)), 'defined_by_view': {v: sum(it[g] is not None for it in items if it['dataset'] == v) for v in VIEWS},
                  'mean_by_view': {v: (round(float(np.mean(x)), 4) if x else None) for v in VIEWS for x in [[it[g] for it in items if it['dataset'] == v and it[g] is not None]]}}
    names = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r_names.py')
    res = {'mode': 'R1x_rerun' if rerun else 'R3b', 'panel': panel, 'blind': blind, 'noenum_extra': extra, 'admitted': admitted, 'admitted_panel': pin,
           'dropped': [n for n in judges if not adm[n]], 'absent_readings': lost, 'panel_ok': panel_ok, 'base_panels': list(N.BASE_PANELS),
           'base_panels_defined': [g for g in N.BASE_PANELS if any(it.get(g) is not None for it in items)],
           'thresholds': {'parse': th_parse, 'null_specificity': th_null, 'detection': th_det, 'k_tau_b': th_tau}, 'readings': rep,
           'parse_other': {n: {v: round(sum(cnt(n, p['pair_uid']) is not None for p in main_pairs if p['view'] == v) / max(1, sum(p['view'] == v for p in main_pairs)), 4) for v in VIEWS}
                           for n in N.TEACHER + N.BASE if n in rd},
           'targets': tgt, 'pairs': {v: sum(it['dataset'] == v for it in items) for v in VIEWS}, 'parts': sorted(parts),
           'pairs_excluded': {v: sum(it['dataset'] == v and it[N.Y_PANEL] is None for it in items) for v in VIEWS},
           'oracle': {'variants': feats, 'policies': list(POLICIES), 'pairs_with_both_atoms': dict(usable)}, 'reliability': rel, 'variance_check': vc,
           'k_judge_pairs': len(ktr), 'inputs_sha256': {'pairs': safeio.sha256_file(a.pairs), 'k_truth': safeio.sha256_file(a.k),
           **{f'raw_{n}': hashlib.sha256(''.join(safeio.sha256_file(f) for f in files[n]).encode()).hexdigest() for n in sorted(rd) if n not in lost},
           **{f'atoms{i}': safeio.sha256_file(f) for i, f in enumerate(x for x in a.atoms.split(',') if x)}},
           'names_sha256': safeio.sha256_file(names), 'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    if rerun: res['r3b_targets_sha256'] = safeio.sha256_file(a.frozen_agg)
    if panel_ok:
        keep_copy = os.path.splitext(a.out)[0] + '.r3b.jsonl'
        if rerun and os.path.exists(a.out) and not os.path.exists(keep_copy) and safeio.sha256_file(a.out) == frozen.get('items_file_sha256'):
            safeio._under(keep_copy, 'private'); shutil.copyfile(a.out, keep_copy); os.chmod(keep_copy, 0o600)
        safeio.write_private(a.out, items); res['items_file_sha256'] = safeio.sha256_file(a.out)
    safeio.write_agg(agg, res)
    for v in VIEWS: safeio.agg(step='R3b', dataset=v, pairs=res['pairs'][v], excluded=res['pairs_excluded'][v], tau_mean=rel[v]['mean_pairwise_tau_b'] if rel[v]['mean_pairwise_tau_b'] is not None else -9)
    for t in (N.Y_PANEL, N.Y_NOENUM): safeio.agg(step='R3b', task='variance', target=t, halfwidth=vc[t].get('halfwidth') if vc[t].get('halfwidth') is not None else -9)
    safeio.agg(step='R3b', phase='R1x_rerun' if rerun else 'R3b', admitted=len(admitted), panel=len(pin), blind=len(bin_), extension_due=int(vc['extension_due']),
              status='ok' if panel_ok else 'stopped')
    if not panel_ok: raise SystemExit(2)


if __name__ == '__main__':
    main()
