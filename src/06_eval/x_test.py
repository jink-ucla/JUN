#!/usr/bin/env python3
"""JUN2 test readout (CPU, private; once per tag, after the test declaration). Scores every system declared in SPEC
(default configs/spec_w05.json) on the official sets of configs/test_registry.json (r_registry) against the official
targets of m_official_items.py:
  <tag>            primary target of each set: pooled tau-b of every native readout; paired differences headline - system
                   (shared draws per set; one-sided p_sup, p_ni at family.delta_ni, the one-sided 95% lower bound and the
                   smallest NI margin); common-pair sensitivity; sensitivity strata; the mean over the sets (independent
                   bootstrap across sets, pairing of k_holm2.pair_mean); aggregates (mean tau-b over declared member rows,
                   e.g. the seed combinations of a configuration)
  <tag>_secondary  the secondary targets of each set, pooled; by the registry's descriptive list (robustness, absolute
                   agreement and per-category analyses on official targets): Spearman rho and Stuart's tau-c with
                   bootstrap intervals and differences to the headline; absolute agreement of count readouts (bias, MAE,
                   Lin's CCC, Bland-Altman limits); for an Algorithm 1 headline the adapter agreement A and its relation
                   to the rank error, and Proposition 3.1 (the reconciled list sums to S on every pair whose list parses);
                   per-category tau-b against the six-reader category means, with leave-one-reader-out per category
  <tag>_within     the primary targets, within-reference tau-b (sets with several candidates per reference)
  <tag>_sig        readouts declared 'sig' (significant-error readouts) against y_sig on every set
  <tag>_bench2     the secondary official benchmarks of SPEC secondary_views (registry role 'secondary'; outside the
                   tested comparisons, never in the mean over sets or k_holm2), each whole and by its published
                   statistic, as estimates with 95% CIs (descriptive differences to the headline):
                   tau_b            pooled Kendall tau-b against each target, oriented so that agreement is positive
                                    (errors: tau(X, y); quality: tau(X, -y), i.e. tau(-X, y), JUN score = -S); a member
                                    whose target is undefined leaves that target's estimate (counted); cluster bootstrap
                   pair_difference  RadPref: Kendall tau-b and Pearson r between the metric difference (-X(C2)) - (-X(C1))
                                    and the radiologists' rating difference y(C2) - y(C1) over the cases with a rating
                                    (CRIMSON first author's correlation_radpref.py), case bootstrap; Spearman, directional
                                    agreement and per-rater rows descriptive
                   ranking_rules    RadJudge: cases passed under CRIMSON test_suite.py's rules on score -X ('A > B' strict,
                                    'A = B' within 0.01, a list must all hold), overall and per category, Clopper-Pearson 95%
Missing outputs: the fused JUN kinds follow the method's Algorithm 1 (e_eval jl2enuma1: S = T when the list does not
parse); every other system: a pair a system did not score takes its no-error value (no_error, default 0: no errors, or
1 - similarity at similarity 1), so every system is scored on all pairs; coverage is reported.
Bootstrap: clusters (references) resampled B = 10,000 times, seed 20261003; one weight matrix per set, shared by every
system; bootstrap.strata {set: field} resamples clusters within strata (expert624: section).
Order: SPEC validated, the two registries agree -> every system scored (no target read) -> targets read -> results. The
output JSON records the sha256 of SPEC (spec_sha256). A tag is read out once: complete results refuse a rerun, and a run
that stopped after writing part of its results reruns only with --retry.
Writes results/JUN2/E_<tag>{,_secondary,_within,_sig}.json and private/JUN2/test/<tag>_draws.npz (draws and estimates,
keys tau|est + |set|target|pooled or within|system, for k_holm2.py); with secondary_views also E_<tag>_bench2.json and
private/JUN2/test/<tag>_bench2_draws.npz (never read by k_holm2.py). Paths are relative to $JUN_WORK.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  x_test.py [--spec configs/spec_w05.json] [--retry] [--declared N]   (--declared: recorded as declared_line only)
  x_test.py --validate [--spec FILE]   label-free: the declaration check, the coverage of every system's outputs on each
                                       set, the parse floor, and the scoring helpers with their sha256
                                       -> results/JUN2/X_VALIDATE_<tag>.json
  x_test.py --draft OUT --select results/JUN2/R_SELECT_v1.json --base FILE
                                       OUT = BASE (comparators, family, bootstrap) + every JUN-family row derived from
                                       the MDEV selection (headline, sig, trace, list, controls, P1/P0, seed combinations,
                                       the options that JUN does not use, with an aggregate each); reads
                                       no private file
SPEC: tag; views (registry sets of role primary); secondary_views (registry sets of role secondary; optional),
  secondary_systems {set: [native systems]} (optional; default every native system); items (default private/JUN2/official_items.jsonl); targets {set: {primary, secondary:
  [...]}} (default: the registry's); headline [, headline_sig]; bootstrap {B, seed, pair_seed, strata {set: field},
  sensitivity_strata {set: [field|none]}}; systems {name: {kind, path ('+'/',' joined, relative to $JUN_WORK),
  option (fused kinds: policy:w), align_features (oracle kinds), group, readout native|sig, no_error, scale count|score}};
  aggregates {name: {members: [...]}}; family (k_holm2.py)."""
import os, sys, re, json, math, argparse, itertools
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio, leakcheck, tau_common as T, e_eval as E, k_holm2 as K, r_registry as R  # noqa: E402
from cluster_bootstrap import bootstrap_tau, weights_for, matrices  # noqa: E402
WORK = _paths.WORK
SCORING_HELPERS = ('e_eval', 'tau_common', 'jun2lib', 'atoms', 'reconcile', 'gen_parse', 'k_holm2', 'r_registry', 'cluster_bootstrap',
                   'r_ingest_benchmark')                           # + every release adapter module (bench_adapter_<name>)
COUNT_KINDS = ('jl2', 'jl2mean', 'jl2soft', 'jl2multi', 'jl2med', 'jl2enuma1', 'jl2enumsiga1', 'enummean', 'enummeanb3',
               'jl2multib3', 'enum_n', 'enum_sig', 'direct_int', 'direct_ev', 'oracle', 'oracleenum', 'ncand', 'nref')
HEADLINE_KINDS = ('jl2enuma1', 'jl2')               # Algorithm 1, or the trace alone


def need(ok, why):
    if not ok: safeio.agg(step='R7', status='refused', check=why); raise SystemExit(f'x_test refused: {why}')


def work_path(p):
    """An absolute path; configs/... in this repository; everything else relative to $JUN_WORK."""
    return p if os.path.isabs(p) else os.path.join(_paths.REPO if p.startswith('configs/') else WORK, p)


def resolve(kind, path):
    """RAWPATH of a declared system: every file joined by '+' or ',' is taken relative to $JUN_WORK."""
    if kind in ('ncand', 'nref'): return path
    return '+'.join(','.join(work_path(q) for q in part.split(',')) for part in path.split('+'))


def raw_files(d):
    return [] if d['kind'] in ('ncand', 'nref') else [q for part in d['path'].split('+') for q in part.split(',')]


def scale(d):
    if d.get('scale') in ('count', 'score'): return d['scale']
    if d['kind'] == 'crimson': return 'count' if d['option'] == 'count' else 'score'
    if d['kind'] == 'runner': return 'count' if E.RUNNER_OPT.fullmatch(d['option'] or 'count').group(1) is None else 'score'
    return 'count' if d['kind'] in COUNT_KINDS else 'score'


def load_spec(path):
    s = json.load(open(work_path(path)))
    for k in ('views', 'headline', 'systems'): need(k in s, f'spec_lacks_{k}')
    s.setdefault('tag', 'TEST'); s.setdefault('items', 'private/JUN2/official_items.jsonl'); s.setdefault('aggregates', {})
    s.setdefault('targets', {})
    for v in s['views']:
        if v in R.sets(): s['targets'].setdefault(v, {'primary': R.get(v)['primary'], 'secondary': list(R.get(v).get('secondary', []))})
    b = s.setdefault('bootstrap', {})
    for k, v in (('B', 10000), ('seed', 20261003), ('pair_seed', 20261003), ('strata', {}), ('sensitivity_strata', {})): b.setdefault(k, v)
    for d in s['systems'].values():
        d.setdefault('option', None); d.setdefault('readout', 'native'); d.setdefault('no_error', 0.0); d.setdefault('group', 'other')
        need(d['readout'] in ('native', 'sig') and isinstance(d['no_error'], (int, float)) and not isinstance(d['no_error'], bool), 'spec_readout_or_no_error')
    need(s['systems'].get(s['headline'], {}).get('readout') == 'native', 'headline_not_native')
    return s


def check_spec(s, files=True):
    """The declaration check: views are registry sets; targets are registry targets; kinds and options
    valid (no silent default); the headline is scored by Algorithm 1 or the trace alone;
    family members, aggregates and the graph well formed; raw files present (files=False skips that). Returns problems."""
    bad, sets_ = [], list(s['views'])
    if not sets_ or len(set(sets_)) != len(sets_) or any(v not in R.sets() for v in sets_): bad.append('views_must_be_registry_sets')
    if any(R.role(v) != 'primary' for v in sets_ if v in R.sets()): bad.append('views_must_be_primary_sets')
    secv = list(s.get('secondary_views', []))
    if len(set(secv)) != len(secv) or any(v not in R.sets() or R.role(v) != 'secondary' for v in secv): bad.append('secondary_views_must_be_secondary_sets')
    for v in secv:                                                 # the one registry string E_<tag>_bench2 carries must pass the leak gate
        try: safeio._check(R.get(v).get('scope') or ''); safeio._structural({'scope': R.get(v).get('scope') or ''})
        except (ValueError, KeyError): bad.append(f'secondary_scope_not_leak_safe:{v}')
    for v in sets_:
        t = s['targets'].get(v) or {}; known = R.get(v)['targets'] if v in R.sets() else {}
        if t.get('primary') not in known or any(x not in known for x in t.get('secondary', [])): bad.append(f'targets_not_in_registry:{v}')
    for c, d in s['systems'].items():
        try: E.check_option(d['kind'], d['option'])
        except ValueError: bad.append(f'kind_or_option:{c}')
        if files and any(not os.path.exists(work_path(q)) for q in raw_files(d)): bad.append(f'raw_file_missing:{c}')
    hd = s['systems'][s['headline']]
    if hd['kind'] not in HEADLINE_KINDS: bad.append('headline_must_use_algorithm1')
    hs = s.get('headline_sig')
    if hs is not None and s['systems'].get(hs, {}).get('readout') != 'sig': bad.append('headline_sig_not_a_sig_readout')
    native = {c for c, d in s['systems'].items() if d['readout'] == 'native'}
    for v, cs in (s.get('secondary_systems') or {}).items():
        if v not in secv or not cs or any(c not in native for c in cs): bad.append(f'secondary_systems:{v}')
    for a, g in s['aggregates'].items():
        if not g.get('members') or any(m not in native for m in g['members']): bad.append(f'aggregate_members:{a}')
    fam = s.get('family')
    if fam:
        if any(x not in sets_ for x in fam.get('sets', [])) or not fam.get('sets'): bad.append('family_sets')
        for h in fam.get('hypotheses', []):
            if h.get('type') == 'loo5':
                if not h.get('file') or h.get('system') not in s['systems']: bad.append(f"loo5:{h.get('id')}")
            elif h.get('type') not in ('sup', 'ni') or not h.get('members') or any(m not in native or m == s['headline'] for m in h['members']):
                bad.append(f"hypothesis:{h.get('id')}")
            elif h['type'] == 'ni' and not isinstance(fam.get('delta_ni'), (int, float)): bad.append('delta_ni_not_a_number')
        g = fam.get('graph') or K.DECISION5
        if g.get('builder') not in (None, 'holm_gatekeeper') or (g.get('builder') is None and not {'nodes', 'weights', 'transitions'} <= set(g)): bad.append('graph')
    return bad


def unsafe_names(s):
    """Names that would fail the aggregate leak gate (or break a draw key): systems, groups, sets, targets, hypotheses."""
    ns = set(s['systems']) | {d['group'] for d in s['systems'].values()} | set(s['views']) | {s['tag']} | set(s['aggregates'])
    ns |= {t for v in s['targets'].values() for t in [v['primary']] + list(v.get('secondary', []))}
    ns |= {h['id'] for h in s.get('family', {}).get('hypotheses', [])}
    for v in s.get('secondary_views', []):
        if v in R.sets(): ns |= {v} | {R.get(v)['primary']} | set(R.get(v).get('secondary', []))
    key = re.compile(r'[A-Za-z0-9_.:\-]{1,40}')                     # names are result-JSON keys too (leakcheck SAFEKEY)
    return sorted(n for n in ns if '|' in n or not key.fullmatch(n) or not leakcheck.agg_ok(f'system={n}', os.environ.get('JUN_TEXT_INDEX')))


def texts_for_oracle():
    legacy = [f'{E.MAN}/rexval200.jsonl', f'{WORK}/private/manifests/dev924.jsonl']
    return [f for f in dict.fromkeys(legacy + R.texts_files()) if os.path.exists(f)]


def score_all(spec, ns):
    """Per-pair scores and parse statistics of every declared system; reads no target."""
    S, st, feats = {}, {}, None
    for c, d in spec['systems'].items():
        if d['kind'] in ('oracle', 'oracleenum'):
            import atoms as A
            feats = ','.join(sorted(A.FEATURES)) if feats is None else feats; A.set_features(d.get('align_features', feats))
        S[c], st[c] = E.system_scores(d['kind'], resolve(d['kind'], d['path']), d['option'], ns)
    if feats is not None: A.set_features(feats)
    return S, st


def complete(sc, ids, no_error):
    """Every pair of the set; a pair without a score takes the no-error value. Returns (x, pairs scored)."""
    return np.array([sc[k] if sc.get(k) is not None else no_error for k in ids], float), sum(sc.get(k) is not None for k in ids)


def strat_weights(groups, strata, B, seed):
    """Cluster-bootstrap weights (columns in sorted cluster order, as cluster_bootstrap.matrices) that resample the
    clusters of each stratum within it; a single stratum gives weights_for exactly."""
    keys = sorted(set(groups)); lab = {}
    for g, h in zip(groups, strata): lab.setdefault(g, set()).add(h)
    assert all(len(v) == 1 for v in lab.values()), 'a stratum varies within a cluster'
    lab = [next(iter(lab[k])) for k in keys]; rng = np.random.default_rng(seed); W = np.zeros((B, len(keys)))
    for h in sorted(set(lab)):
        cols = [i for i, x in enumerate(lab) if x == h]
        W[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=B)
    return W


def weights(ids, items, field, B, seed):
    g = [items[k]['cluster'] for k in ids]
    return weights_for(g, B, seed) if not field or field == 'none' else strat_weights(g, [items[k][field] for k in ids], B, seed)


def wranks(v, Wp):
    """Midranks of v within every resample (Wp: copies of each pair per resample)."""
    u, g = np.unique(v, return_inverse=True); oh = np.zeros((len(v), len(u))); oh[np.arange(len(v)), g] = 1.0
    Gw = Wp @ oh
    return (np.cumsum(Gw, axis=1) - Gw + (Gw + 1.0) / 2.0)[:, g]


def expand(groups, W):
    """Copies of each pair per resample: row 0 the observed sample, rows 1.. the cluster-bootstrap resamples."""
    col = {k: i for i, k in enumerate(sorted(set(groups)))}
    return np.vstack([np.ones(len(groups)), W[:, [col[g] for g in groups]]])


def spearman(x, y, groups, W):
    """Spearman rho (midranks) of the observed pairs and of every cluster-bootstrap resample."""
    Wp = expand(groups, W)
    rx, ry = wranks(np.asarray(x, float), Wp), wranks(np.asarray(y, float), Wp); n = Wp.sum(axis=1, keepdims=True)
    dx, dy = rx - (Wp * rx).sum(1, keepdims=True) / n, ry - (Wp * ry).sum(1, keepdims=True) / n
    cv, vx, vy = (Wp * dx * dy).sum(1), (Wp * dx * dx).sum(1), (Wp * dy * dy).sum(1)
    r = np.full(len(cv), np.nan); ok = (vx > 0) & (vy > 0); r[ok] = cv[ok] / np.sqrt(vx[ok] * vy[ok])
    return r[0], r[1:]


def tau_c(x, y, groups, W):
    """Stuart's tau-c = 2 m (n_c - n_d) / (n^2 (m - 1)), m = min(distinct x, distinct y), of the observed pairs and of every
    cluster-bootstrap resample (n_c - n_d of a resample = w'Aw, as cluster_bootstrap.matrices)."""
    x, y = np.asarray(x, float), np.asarray(y, float); keys, A, _, _ = matrices(x, y, list(groups))
    Wc = np.vstack([np.ones(len(keys)), W]); Wp = expand(groups, W)
    s = np.sum((Wc @ A) * Wc, axis=1); n = Wp.sum(axis=1)
    m = np.minimum(*[((Wp @ (np.unique(v, return_inverse=True)[1][:, None] == np.arange(len(np.unique(v)))[None, :]).astype(float)) > 0).sum(1)
                     for v in (x, y)])
    r = np.full(len(s), np.nan); ok = m > 1; r[ok] = 2 * m[ok] * s[ok] / (n[ok] ** 2 * (m[ok] - 1))
    return r[0], r[1:]


def absolute(x, y):
    """Count agreement with the target: bias, MAE, Lin's concordance correlation, Bland-Altman 95% limits."""
    d = x - y; mx, my = x.mean(), y.mean(); den = x.var() + y.var() + (mx - my) ** 2
    return {'mean_pred': float(mx), 'mean_target': float(my), 'bias': float(d.mean()), 'mae': float(np.abs(d).mean()),
            'ccc': num(2 * np.cov(x, y, bias=True)[0, 1] / den) if den > 0 else None,
            'ba_low': float(d.mean() - 1.96 * d.std(ddof=1)), 'ba_high': float(d.mean() + 1.96 * d.std(ddof=1))}


def agreement(d, ns, man):
    """Algorithm 1 per pair for a jl2enuma1 headline: {pair: (S, A, list parsed, |reconciled sum - S|)}; A = the share of S
    both adapters report (1 when S = 0 or the list does not parse)."""
    import reconcile as RC
    jp, ep = resolve(d['kind'], d['path']).split('+'); pol, w = E.a1_opt(d['option']); tr, ls = E.read_raw(jp), E.read_raw(ep); out = {}
    for k in set(tr) | set(ls):
        its, _ = E.trace_items(tr.get(k), ns.get(k, (None, None))); its = its or []; T_ = E.trace_count(its, pol)
        t = E.first_text(ls.get(k)); o = E.SP._first_json(E.SP.clean(t)) if t is not None else None
        ds = [x for x in o['discrepancies'] if isinstance(x, dict)] if isinstance(o, dict) and isinstance(o.get('discrepancies'), list) else None
        u = man.get(k, ''); rs, cs = re.findall(r'^\[R\d+\] (.*)$', u, re.M), re.findall(r'^\[C\d+\] (.*)$', u, re.M)
        if ds is None:                                      # S = T, A = 1; reconcile explains S by the trace alone when it can
            sm = RC.reconcile(its, E.J.item_weights(its, pol), None, rs, cs, w)[1] if hasattr(RC, 'fused_score') else {'score': T_}
            out[k] = (T_, 1.0, False, abs(sm['score'] - T_)); continue
        S = w * T_ + (1.0 - w) * float(len(ds))
        _, sm = RC.reconcile(its, E.J.item_weights(its, pol), [dict(x, category=E.SP._cat(x.get('category'))) for x in ds], rs, cs, w)
        out[k] = (S, sm['agreed_share'], True, abs(sm['score'] - S))
    return out


def num(x):
    return None if x is None or not math.isfinite(float(x)) else float(x)


def diff(rh, dh, rc, dc, dni):
    """headline - system: estimate, percentile CI, one-sided p (superiority; NI at dni), 95% lower bound, smallest NI margin."""
    d = dh - dc; m5 = K.ni_margin(d, 0.05)
    out = {'estimate': num(rh['estimate'] - rc['estimate']) if rh['estimate'] is not None and rc['estimate'] is not None else None,
           'ci95': K.ci(d), 'p_sup': K.pval(d), 'lb95': None if m5 is None else -m5, 'delta_min': m5}
    if dni is not None: out['p_ni'] = K.pval(d, float(dni))
    return out


def tau_row(r, extra=None):
    out = {'tau': num(r['estimate']), 'ci95': [num(x) for x in r['ci95']], 'undefined_draws': int(r.get('bootstrap_undefined', 0))}
    out.update(extra or {}); return out


def stat_row(est, dr, hl_est=None, hl_dr=None):
    out = {'estimate': num(est), 'ci95': K.ci(dr)}
    if hl_dr is not None: out['diff_vs_headline'] = {'estimate': num(hl_est - est) if hl_est is not None and est is not None else None, 'ci95': K.ci(hl_dr - dr)}
    return out


def manifests_text(ns_files):
    man = {}
    for f in ns_files:
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l)
                if 'jun_input' in r: man.setdefault(r['pair_uid'], r['jun_input'])
    return man


# ------------------------------------------------------------------------------------------------- secondary benchmarks
def wpearson(x, y, groups, W):
    """Pearson r of the observed pairs and of every cluster-bootstrap resample (Wp: copies of each pair per resample)."""
    Wp = expand(groups, W); n = Wp.sum(axis=1, keepdims=True); x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - (Wp * x).sum(1, keepdims=True) / n, y - (Wp * y).sum(1, keepdims=True) / n
    cv, vx, vy = (Wp * dx * dy).sum(1), (Wp * dx * dx).sum(1), (Wp * dy * dy).sum(1)
    r = np.full(len(cv), np.nan); ok = (vx > 0) & (vy > 0); r[ok] = cv[ok] / np.sqrt(vx[ok] * vy[ok])
    if ok[0]:
        from scipy.stats import pearsonr
        assert abs(r[0] - pearsonr(x, y)[0]) < 1e-9, 'weighted Pearson disagrees with SciPy'
    return r[0], r[1:]


def check_single(expected, sc):
    """CRIMSON RadJudge/test_suite.py check_single_ranking (:181-226) for a higher-is-better score: 'A = B' passes when
    |sc[A] - sc[B]| < 0.01 (:196-202), 'A > B' when sc[A] > sc[B] (:209-216); anything else fails (:226)."""
    if not isinstance(expected, str): return False
    if ' = ' in expected:
        p = expected.split(' = '); return bool(abs(sc[p[0].strip()] - sc[p[1].strip()]) < 0.01)
    if ' > ' in expected:
        p = expected.split(' > '); return bool(sc[p[0].strip()] > sc[p[1].strip()])
    return False


def check_ranking(kind, expected, sc):
    """test_suite.py check_ranking (:143-178): a list must pass every element; a string once; any other type fails."""
    if kind == 'list': return all([check_single(e, sc) for e in expected])
    return check_single(expected, sc) if kind == 'str' else False


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    return [0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))]


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sec_tau_b(s, reg, ids, items, X, cs, hl, B, seed, D):
    """tau_b sets (RaTE-Eval, ReFiSco-v0): per target, members with a defined target; tau(X, sign * y)."""
    st, out = reg['statistic'], {}
    for t in [reg['primary']] + list(reg.get('secondary', [])):
        sg = 1.0 if st['orientation'][t] == 'errors' else -1.0
        keep = [i for i, k in enumerate(ids) if isnum(items[k].get(t))]; kk = [ids[i] for i in keep]
        if len(kk) < 3: out[t] = {'n': len(kk), 'n_undefined': len(ids) - len(kk), 'orientation': st['orientation'][t], 'undefined': 'fewer than 3 defined pairs'}; continue
        g = [items[k]['cluster'] for k in kk]; y = sg * np.array([items[k][t] for k in kk], float); W = weights_for(g, B, seed)
        Rr = {c: bootstrap_tau(X[c][0][keep], y, g, W) for c in cs}; rows = {}
        for c in cs:
            r, d = Rr[c]; rows[c] = tau_row(r, {'coverage': X[c][1] / len(ids)})
            if c != hl and hl in Rr:
                e0, e1 = Rr[hl][0]['estimate'], r['estimate']
                rows[c]['diff_vs_headline'] = {'estimate': num(e0 - e1) if None not in (e0, e1) else None, 'ci95': K.ci(Rr[hl][1] - d)}
            D[f'tau|{s}|{t}|pooled|{c}'] = d; D[f'est|{s}|{t}|pooled|{c}'] = np.array(np.nan if r['estimate'] is None else r['estimate'])
        v = {'n': len(kk), 'n_undefined': len(ids) - len(kk), 'clusters': len(set(g)), 'orientation': st['orientation'][t], 'systems': rows}
        if 'spearman' in st.get('descriptive', []):
            rr = {c: spearman(X[c][0][keep], y, g, W) for c in cs}; v['spearman'] = {c: stat_row(*rr[c]) for c in cs}
        if 'pearson' in st.get('descriptive', []):
            rr = {c: wpearson(X[c][0][keep], y, g, W) for c in cs}; v['pearson'] = {c: stat_row(*rr[c]) for c in cs}
        out[t] = v
    return {'targets': out}


def sec_pair_difference(s, reg, ids, items, X, cs, hl, B, seed, D):
    """pair_difference sets (RadPref): delta_R = y(C2) - y(C1) (correlation_radpref.py:148, per-rater means first), delta_M =
    (-X(C2)) - (-X(C1)) (:154); Kendall tau-b (:205) and Pearson r (:207) over the cases whose y is defined; bootstrap over
    cases; directional agreement = share of cases with sign(delta_R) = sign(delta_M) (:210-211)."""
    st = reg['statistic']; a, b = st['slots']; at = {k: i for i, k in enumerate(ids)}; cases = {}
    for k in ids: cases.setdefault(items[k][st['pair_field']], {})[items[k][st['slot_field']]] = k
    order = sorted(cases); t = reg['primary']
    ok = [q for q in order if isnum(items[cases[q][a]].get(t)) and isnum(items[cases[q][b]].get(t))]
    if len(ok) < 3: return {'target': t, 'difference': f'{b} - {a}', 'n_cases': len(order), 'n_cases_rated': len(ok), 'undefined': 'fewer than 3 rated cases'}
    dr = np.array([float(items[cases[q][b]][t]) - float(items[cases[q][a]][t]) for q in ok]); W = weights_for(ok, B, seed)
    dm = {c: np.array([(-X[c][0][at[cases[q][b]]]) - (-X[c][0][at[cases[q][a]]]) for q in ok]) for c in cs}
    Rt = {c: bootstrap_tau(dm[c], dr, ok, W) for c in cs}; Rp = {c: wpearson(dm[c], dr, ok, W) for c in cs}; Rs = {c: spearman(dm[c], dr, ok, W) for c in cs}
    rows = {}
    for c in cs:
        rows[c] = {'kendall_tau_b': tau_row(Rt[c][0]), 'pearson_r': stat_row(*Rp[c]), 'spearman': stat_row(*Rs[c]),
                   'directional_agreement': float(np.mean(np.sign(dr) == np.sign(dm[c]))) if ok else None, 'coverage': X[c][1] / len(ids)}
        if c != hl and hl in Rt:
            rows[c]['diff_vs_headline'] = {'kendall_tau_b': {'estimate': num(Rt[hl][0]['estimate'] - Rt[c][0]['estimate']) if None not in (Rt[hl][0]['estimate'], Rt[c][0]['estimate']) else None,
                                                             'ci95': K.ci(Rt[hl][1] - Rt[c][1])},
                                           'pearson_r': stat_row(Rp[c][0], Rp[c][1], Rp[hl][0], Rp[hl][1])['diff_vs_headline']}
        D[f'tau|{s}|{t}|pairdiff|{c}'] = Rt[c][1]; D[f'pearson|{s}|{t}|pairdiff|{c}'] = Rp[c][1]
    per, rf = {}, st.get('rater_field')
    nr = max((len(items[k].get(rf) or []) for k in ids), default=0) if rf else 0
    for j in range(nr):                                            # CRIMSON Fig. 3 per-rater rows (correlation_radpref.py:322-334)
        rj = lambda k: (items[k].get(rf) or [None] * nr)[j]
        okj = [q for q in order if isnum(rj(cases[q][a])) and isnum(rj(cases[q][b]))]
        if len(okj) < 3: per[f'rater{j + 1}'] = {'n_cases': len(okj)}; continue
        drj = np.array([float(rj(cases[q][b])) - float(rj(cases[q][a])) for q in okj]); Wj = weights_for(okj, B, seed); sj = {}
        for c in cs:
            dmj = np.array([(-X[c][0][at[cases[q][b]]]) - (-X[c][0][at[cases[q][a]]]) for q in okj])
            sj[c] = {'kendall_tau_b': tau_row(bootstrap_tau(dmj, drj, okj, Wj)[0]), 'pearson_r': stat_row(*wpearson(dmj, drj, okj, Wj))}
        per[f'rater{j + 1}'] = {'n_cases': len(okj), 'systems': sj}
    return {'target': t, 'difference': f'{b} - {a}', 'n_cases': len(order), 'n_cases_rated': len(ok), 'systems': rows, 'per_rater': per}


def sec_ranking_rules(s, reg, ids, items, X, cs, hl):
    """ranking_rules sets (RadJudge): per case the scores sc = {candidate: -X}, passed by check_ranking; totals overall and
    per category (in the release's category order), Clopper-Pearson 95% intervals."""
    at = {k: i for i, k in enumerate(ids)}; cases = {}
    for k in ids: cases.setdefault(items[k]['rj_test'], []).append(k)
    rows = {}
    for c in cs:
        res, cat = {}, {}
        for q, ks in cases.items():
            r0 = items[ks[0]]; sc = {items[k]['rj_cand']: -X[c][0][at[k]] for k in ks}
            res[q] = check_ranking(r0['rj_expected_kind'], r0['rj_expected'], sc)
            ci = f"c{int(r0['rj_category_index']):02d}"; cat.setdefault(ci, [0, 0]); cat[ci][0] += int(res[q]); cat[ci][1] += 1
        k_, n_ = sum(res.values()), len(res)
        rows[c] = {'passes': int(k_), 'n': n_, 'rate': k_ / n_, 'ci95': clopper_pearson(k_, n_), 'coverage': X[c][1] / len(ids),
                   'categories': {ci: {'passes': v[0], 'n': v[1]} for ci, v in sorted(cat.items())}}
    if hl in rows:
        for c in rows:
            if c != hl: rows[c]['passes_minus_headline'] = rows[hl]['passes'] - rows[c]['passes']
    return {'n_cases': len(cases), 'cases_with_context_candidates': len({items[k]['rj_test'] for k in ids if items[k].get('rj_has_context')}),
            'categories': len({items[k]['rj_category_index'] for k in ids}), 'systems': rows}


def bench2(spec, secv, items, S, B, seed):
    """E_<tag>_bench2 views and draws for the secondary sets."""
    sysd, hl, out, D = spec['systems'], spec['headline'], {}, {}
    native = [c for c in sysd if sysd[c]['readout'] == 'native']
    for s in secv:
        reg = R.get(s); st = reg['statistic']; ids = sorted(k for k, r in items.items() if r['dataset'] == s)
        need(set(ids) == set(E.view_ids(s)), 'items_differ_from_membership')
        cs = list((spec.get('secondary_systems') or {}).get(s, native)); X = {c: complete(S[c], ids, sysd[c]['no_error']) for c in cs}
        v = {'kind': st['kind'], 'n': len(ids), 'clusters': len({items[k]['cluster'] for k in ids}), 'scope': reg.get('scope'),
             'family': 'none: outside the tested comparisons'}
        if st['kind'] == 'tau_b': v.update(sec_tau_b(s, reg, ids, items, X, cs, hl, B, seed, D))
        elif st['kind'] == 'pair_difference': v.update(sec_pair_difference(s, reg, ids, items, X, cs, hl, B, seed, D))
        else: v.update(sec_ranking_rules(s, reg, ids, items, X, cs, hl))
        out[s] = v
    return out, D


# ------------------------------------------------------------------------------------------------------------- readout
def readout(a):
    n = a.declared                                                   # recorded as declared_line only
    spec_sha = safeio.sha256_file(work_path(a.spec))
    spec = load_spec(a.spec); tag, sets, hl, bs = spec['tag'], list(spec['views']), spec['headline'], spec['bootstrap']
    bad = check_spec(spec)
    for b in bad: safeio.agg(step='R7', status='refused', check='declaration', task=b.split(':')[0])
    need(not bad, 'declaration_check')
    need(not unsafe_names(spec), 'unsafe_names')
    secv = list(spec.get('secondary_views', [])); t2 = f'{tag}_bench2'                    # none: no bench2 tag
    need(not R.consistent(sets + secv), 'registries_disagree')
    sysd = spec['systems']; dni = spec.get('family', {}).get('delta_ni'); B, seed = int(bs['B']), int(bs['seed'])
    native = [c for c in sysd if sysd[c]['readout'] == 'native']; sig = [c for c in sysd if sysd[c]['readout'] == 'sig']
    tags = [tag, f'{tag}_secondary', f'{tag}_within'] + ([f'{tag}_sig'] if sig else []) + ([t2] if secv else [])
    dpath = f'{WORK}/private/JUN2/test/{tag}_draws.npz'; dpath2 = f'{WORK}/private/JUN2/test/{tag}_bench2_draws.npz'
    outs = [f'{WORK}/results/JUN2/E_{t}.json' for t in tags] + [dpath] + ([dpath2] if secv else [])
    need(not all(os.path.exists(f) for f in outs), 'single_readout_done')
    started = any(os.path.exists(f) for f in outs)
    need(not started or a.retry, 'partial_results_use_retry')
    need(os.path.exists(work_path(spec['items'])), 'no_official_items')
    E.TEXTS = texts_for_oracle(); tm = E.jl2_manifests('test'); ns = E.nsent(tm)
    S, stats = score_all(spec, ns); vids = {s: E.view_ids(s) for s in sets}
    need(all(any(S[c].get(k) is not None for k in vids[s]) for c in sysd for s in sets), 'system_without_outputs')
    need(all(any(S[c].get(k) is not None for k in E.view_ids(s)) for s in secv for c in (spec.get('secondary_systems') or {}).get(s, native)),
         'system_without_outputs_secondary')
    agr = agreement(sysd[hl], ns, manifests_text(tm)) if sysd[hl]['kind'] == 'jl2enuma1' else None
    cats = {c: E.category_scores(sysd[c]['kind'], resolve(sysd[c]['kind'], sysd[c]['path']), sysd[c]['option'], ns)
            for c in native if sysd[c]['kind'] in E.CATEGORY_KINDS} if any('per_category' in R.get(s)['statistic'].get('descriptive', []) for s in sets) else {}
    items = T.load_items_from(work_path(spec['items']))                         # benchmark labels
    D = {}
    rule = 'Algorithm 1 for the fused JUN kinds (S = T when the list does not parse); otherwise the no-error value; all pairs of every set'
    res = {t: {'tag': t, 'declared_line': n, 'spec_sha256': spec_sha, 'headline': hl, 'B': B, 'seed': seed, 'views': {},
               'missing_output_rule': rule} for t in tags}
    res[tag]['stats'] = stats; cache = {}

    def store(s, t, est, Rr):
        for c, (r, d) in Rr.items():
            D[f'tau|{s}|{t}|{est}|{c}'] = d; D[f'est|{s}|{t}|{est}|{c}'] = np.array(np.nan if r['estimate'] is None else r['estimate'])
    for s in sets:
        reg = R.get(s); desc = reg['statistic'].get('descriptive', [])
        ids = sorted(k for k, r in items.items() if r['dataset'] == s); need(set(ids) == set(vids[s]), 'items_differ_from_membership')
        g = [items[k]['cluster'] for k in ids]; X = {c: complete(S[c], ids, sysd[c]['no_error']) for c in sysd}
        W = weights(ids, items, bs['strata'].get(s), B, seed); tp = spec['targets'][s]['primary']

        def y_of(t, keep=ids):
            v = [items[k][t] for k in keep]; need(all(isinstance(x, (int, float)) for x in v), 'target_missing'); return np.array(v, float)

        def run(cs, t, within=False, Wx=W):
            return {c: bootstrap_tau(X[c][0], y_of(t), g, Wx, within=within) for c in cs}
        Rp = run(native, tp); store(s, tp, 'pooled', Rp); cache[s] = Rp; rows = {}
        for c in native:
            rows[c] = tau_row(Rp[c][0], {'group': sysd[c]['group'], 'coverage': X[c][1] / len(ids), 'n_missing': len(ids) - X[c][1]})
            if c == hl: continue
            rows[c]['diff_vs_headline'] = diff(Rp[hl][0], Rp[hl][1], Rp[c][0], Rp[c][1], dni)
            keep = [k for k in ids if S[hl].get(k) is not None and S[c].get(k) is not None]
            if len(keep) == len(ids): rows[c]['common'] = {'n': len(keep), 'same_as_primary': True}
            elif len(keep) >= 3:
                gk = [items[k]['cluster'] for k in keep]; Wk = weights(keep, items, bs['strata'].get(s), B, seed); yk = y_of(tp, keep)
                rh = bootstrap_tau(np.array([S[hl][k] for k in keep], float), yk, gk, Wk); rc = bootstrap_tau(np.array([S[c][k] for k in keep], float), yk, gk, Wk)
                rows[c]['common'] = {'n': len(keep), 'tau_headline': num(rh[0]['estimate']), 'tau': num(rc[0]['estimate']), 'diff': diff(rh[0], rh[1], rc[0], rc[1], dni)}
            else: rows[c]['common'] = {'n': len(keep)}
        sens = {}
        for f in bs['sensitivity_strata'].get(s, []):
            Rf = run(native, tp, Wx=weights(ids, items, f, B, seed))
            sens[f] = {c: {'ci95': [num(x) for x in Rf[c][0]['ci95']], 'diff_ci95': K.ci(Rf[hl][1] - Rf[c][1]), 'p_sup': K.pval(Rf[hl][1] - Rf[c][1])}
                       for c in native}
        aggs = {}
        for nm, gdef in spec['aggregates'].items():
            ms = gdef['members']; te = [Rp[m][0]['estimate'] for m in ms]; md = np.mean([Rp[m][1] for m in ms], axis=0)
            aggs[nm] = dict(stat_row(None if None in te else float(np.mean(te)), md, Rp[hl][0]['estimate'], Rp[hl][1]), members=len(ms),
                            spread={'min': num(min(te)) if None not in te else None, 'max': num(max(te)) if None not in te else None,
                                    'sd': num(np.std(te, ddof=1)) if None not in te and len(te) > 1 else None})
        res[tag]['views'][s] = {'target': tp, 'n': len(ids), 'clusters': len(set(g)), 'strata': bs['strata'].get(s), 'systems': rows, 'sensitivity': sens,
                                'aggregates': aggs}
        sec = {}
        for t in spec['targets'][s].get('secondary', []):
            R2 = run(native, t); store(s, t, 'pooled', R2)
            sec[t] = {c: tau_row(R2[c][0], {} if c == hl else {'diff_vs_headline': diff(R2[hl][0], R2[hl][1], R2[c][0], R2[c][1], None)}) for c in native}
        sv = {'n': len(ids), 'targets': sec}
        if 'spearman' in desc:
            sv['spearman'] = {}
            for t in [tp] + list(spec['targets'][s].get('secondary', [])):
                rr = {c: spearman(X[c][0], y_of(t), g, W) for c in native}
                sv['spearman'][t] = {c: dict(stat_row(rr[c][0], rr[c][1], *((rr[hl][0], rr[hl][1]) if c != hl else (None, None))), rho=num(rr[c][0])) for c in native}
        if 'tau_c' in desc:
            rr = {c: tau_c(X[c][0], y_of(tp), g, W) for c in native}
            sv['tau_c'] = {c: stat_row(rr[c][0], rr[c][1], *((rr[hl][0], rr[hl][1]) if c != hl else (None, None))) for c in native}
        if 'absolute' in desc:
            sv['absolute'] = {c: absolute(X[c][0], y_of(tp)) for c in native if scale(sysd[c]) == 'count'}
            if agr is not None:
                from scipy.stats import kendalltau, rankdata
                Sx = np.array([agr[k][0] if k in agr else 0.0 for k in ids]); A_ = np.array([agr[k][1] if k in agr else 1.0 for k in ids])
                err = np.abs(rankdata(Sx) - rankdata(y_of(tp))) / len(ids); lo = A_ < np.median(A_)
                sv['adapter_agreement'] = {'agree_mean': float(A_.mean()), 'agree_vs_rank_error_tau': num(kendalltau(A_, err).statistic),
                                           'rank_error_low_agree': float(err[lo].mean()) if lo.any() else None, 'rank_error_high_agree': float(err[~lo].mean()),
                                           'list_parsed': int(sum(agr[k][2] for k in ids if k in agr)),
                                           'proposition1_violations': int(sum(agr[k][3] > 1e-9 for k in ids if k in agr)),     # every pair
                                           'score_equals_headline': bool(all(abs(agr[k][0] - S[hl][k]) < 1e-12 for k in ids if k in agr))}
        if 'per_category' in desc and reg.get('categories') and cats:
            pc = {}
            for ci, t in enumerate(reg['categories']):
                yt = y_of(t); row = {'mean_target': float(yt.mean()), 'share_pairs_with_error': float(np.mean(yt > 0))}
                for c, cs in cats.items():
                    xc = np.array([cs[k][ci] if k in cs else 0.0 for k in ids], float)
                    if np.std(xc) == 0: row[c] = None; continue
                    r, _ = bootstrap_tau(xc, yt, g, W); row[c] = {'tau': num(r['estimate']), 'ci95': [num(v) for v in r['ci95']], 'mean_count': float(xc.mean())}
                if all(items[k].get('reader_cats') for k in ids):
                    from scipy.stats import kendalltau
                    rc_ = np.array([items[k]['reader_cats'] for k in ids], float); loo = {}
                    for c, cs in [('radiologist', None)] + list(cats.items()):
                        vals = []
                        for r_ in range(rc_.shape[1]):
                            tgt = (rc_[:, :, ci].sum(1) - rc_[:, r_, ci]) / (rc_.shape[1] - 1)
                            xv = rc_[:, r_, ci] if cs is None else np.array([cs[k][ci] if k in cs else 0.0 for k in ids])
                            vals.append(kendalltau(xv, tgt).statistic)
                        loo[c] = num(np.nanmean(vals)) if not all(np.isnan(vals)) else None
                    row['loo5'] = loo
                pc[t] = row
            sv['per_category'] = pc
        res[f'{tag}_secondary']['views'][s] = sv
        if len(set(g)) < len(g):
            R3 = run(native, tp, within=True); store(s, tp, 'within', R3)
            res[f'{tag}_within']['views'][s] = {'target': tp, 'n': len(ids), 'systems': {c: tau_row(R3[c][0], {} if c == hl else {
                'diff_vs_headline': diff(R3[hl][0], R3[hl][1], R3[c][0], R3[c][1], None)}) for c in native}}
        else: res[f'{tag}_within']['views'][s] = {'target': tp, 'n': len(ids), 'undefined': 'one candidate per reference'}
        if sig:
            hs = spec.get('headline_sig'); R4 = run(sig, 'y_sig'); store(s, 'y_sig', 'pooled', R4)
            res[f'{tag}_sig']['views'][s] = {'target': 'y_sig', 'n': len(ids), 'systems': {c: tau_row(R4[c][0], {'coverage': X[c][1] / len(ids)} if c == hs or hs not in R4 else
                {'coverage': X[c][1] / len(ids), 'diff_vs_headline_sig': diff(R4[hs][0], R4[hs][1], R4[c][0], R4[c][1], None)}) for c in sig}}
    mean = {}
    for c in native:
        ests = [cache[s][c][0]['estimate'] for s in sets]; idx = list(range(len(sets)))
        dm = K.pair_mean([cache[s][c][1] for s in sets], idx, int(bs['pair_seed']))
        mean[c] = {'tau': None if None in ests else num(np.mean(ests)), 'ci95': K.ci(dm)}
        if c != hl:
            dd = K.pair_mean([cache[s][hl][1] - cache[s][c][1] for s in sets], idx, int(bs['pair_seed'])); m5 = K.ni_margin(dd, 0.05)
            he = [cache[s][hl][0]['estimate'] for s in sets]
            mean[c]['diff_vs_headline'] = {'estimate': None if None in ests + he else num(np.mean(he) - np.mean(ests)), 'ci95': K.ci(dd),
                                           'p_sup': K.pval(dd), 'lb95': None if m5 is None else -m5, 'delta_min': m5}
    res[tag]['mean_over_sets'] = mean
    if secv:
        res[t2]['views'], D2 = bench2(spec, secv, items, S, B, seed); res[t2]['family'] = 'none: secondary benchmarks, outside the tested comparisons'
    os.umask(0o077); os.makedirs(os.path.dirname(dpath), exist_ok=True)
    assert os.path.realpath(dpath).startswith(os.path.realpath(f'{WORK}/private') + os.sep)
    np.savez_compressed(dpath, **D); os.chmod(dpath, 0o600)
    if secv: np.savez_compressed(dpath2, **D2); os.chmod(dpath2, 0o600)
    for t in tags: safeio.write_agg(f'{WORK}/results/JUN2/E_{t}.json', res[t])
    for s in sets:
        for c, r in res[tag]['views'][s]['systems'].items():
            if c == hl: continue
            dv = r['diff_vs_headline']
            safeio.agg(step='R7', task=tag, dataset=s, system=c, tau=round(r['tau'], 4) if r['tau'] is not None else -9, cov=round(r['coverage'], 4),
                      d=round(dv['estimate'], 4) if dv['estimate'] is not None else -9, p_sup=dv['p_sup'])
    for s in sets:
        r = res[tag]['views'][s]['systems'][hl]
        safeio.agg(step='R7', task=tag, dataset=s, system=hl, tau=round(r['tau'], 4) if r['tau'] is not None else -9,
                  lo=round(r['ci95'][0], 4) if r['ci95'][0] is not None else -9, hi=round(r['ci95'][1], 4) if r['ci95'][1] is not None else -9,
                  cov=round(r['coverage'], 4), n=res[tag]['views'][s]['n'])
        aa = res[f'{tag}_secondary']['views'][s].get('adapter_agreement')
        if aa: safeio.agg(step='R7', task=tag, dataset=s, system=hl, variant='prop1', violations=aa['proposition1_violations'], parsed=aa['list_parsed'])
    m = mean[hl]
    safeio.agg(step='R7', task=tag, dataset='mean_of_sets', system=hl, tau=round(m['tau'], 4) if m['tau'] is not None else -9,
              lo=round(m['ci95'][0], 4) if m['ci95'][0] is not None else -9, hi=round(m['ci95'][1], 4) if m['ci95'][1] is not None else -9)
    r9 = lambda x: round(x, 4) if x is not None else -9
    for s, v in (res[t2]['views'].items() if secv else []):
        h = (v['targets'][R.get(s)['primary']] if v['kind'] == 'tau_b' else v).get('systems', {}).get(hl)
        if h is None: continue
        if v['kind'] == 'tau_b': safeio.agg(step='R7', task=t2, dataset=s, system=hl, tau=r9(h['tau']), lo=r9(h['ci95'][0]), hi=r9(h['ci95'][1]), n=v['n'])
        elif v['kind'] == 'pair_difference':
            safeio.agg(step='R7', task=t2, dataset=s, system=hl, tau=r9(h['kendall_tau_b']['tau']), r=r9(h['pearson_r']['estimate']), n=v['n_cases_rated'])
        else: safeio.agg(step='R7', task=t2, dataset=s, system=hl, passes=h['passes'], n=h['n'])


# ------------------------------------------------------------------------------------------------------------ validate
def rel_of(f):
    """A file's key in the helper listing: relative to the repository (code and configs), else to $JUN_WORK."""
    q = os.path.realpath(f)
    for base in (os.path.dirname(os.path.realpath(_paths.SRC)), os.path.realpath(WORK)):
        if q.startswith(base + os.sep): return os.path.relpath(q, base)
    return q


def helper_listing():
    """[{path, sha256}] of the scoring helpers this process loaded and the registry (recorded with the validation)."""
    out = {rel_of(m.__file__): safeio.sha256_file(m.__file__) for nm, m in list(sys.modules.items())
           if (nm in SCORING_HELPERS or nm.startswith('bench_adapter_')) and getattr(m, '__file__', None)}
    out[rel_of(R.REG_PATH)] = safeio.sha256_file(R.REG_PATH)
    return [{'path': p, 'sha256': h} for p, h in sorted(out.items())]


def validate(a):
    """Label-free: the declaration check, coverage of every system on each set, the parse floor."""
    spec = load_spec(a.spec); tag, sets = spec['tag'], list(spec['views'])
    n = a.declared                                                  # recorded as declared_line only
    pending = []
    sub = dict(spec, systems={c: d for c, d in spec['systems'].items() if c not in pending})
    bad = check_spec(dict(sub, headline=spec['headline'], systems=spec['systems']), files=False)
    bad += [f'raw_file_missing:{c}' for c, d in sub['systems'].items() if any(not os.path.exists(work_path(q)) for q in raw_files(d))]
    secv = list(spec.get('secondary_views', []))
    bad += [f'unsafe_name:{x}' for x in unsafe_names(spec)] + [f'registry:{x}' for x in R.consistent(sets + secv)]
    E.TEXTS = texts_for_oracle(); ns = E.nsent(E.jl2_manifests('test'))
    ok = {c: d for c, d in sub['systems'].items() if not any(x.endswith(':' + c) for x in bad)}
    S, _ = score_all({'systems': ok}, ns); cov = {}
    for s in sets:
        ids = E.view_ids(s)
        cov[s] = {c: round(sum(S[c].get(k) is not None for k in ids) / len(ids), 4) if ids else None for c in ok}
    floor = {c: min(cov[s][c] for s in sets) for c in ok if all(cov[s][c] is not None for s in sets)}
    res = {'tag': tag, 'declared_line': n, 'problems': bad, 'pending_R6': pending, 'coverage': cov, 'parse_floor_0.99': sorted(c for c, v in floor.items() if v >= 0.99),
           'below_parse_floor': sorted(c for c, v in floor.items() if v < 0.99), 'helpers_for_R6_code': helper_listing(),
           'registry_sha256': safeio.sha256_file(R.REG_PATH), 'labels_read': False}
    if secv:                                                        # coverage only (the parse floor stays primary)
        native = [c for c, d in spec['systems'].items() if d['readout'] == 'native']
        res['coverage_secondary'] = {s: {c: round(sum(S[c].get(k) is not None for k in E.view_ids(s)) / max(1, len(E.view_ids(s))), 4)
                                         for c in (spec.get('secondary_systems') or {}).get(s, native) if c in ok} for s in secv}
    safeio.write_agg(f'{WORK}/results/JUN2/X_VALIDATE_{tag}.json', res)
    for b in bad: safeio.agg(step='X_validate', task=tag, status='problem', check=b.split(':')[0])
    safeio.agg(step='X_validate', task=tag, problems=len(bad), systems=len(ok), pending=len(pending), below_floor=len(res['below_parse_floor']))
    if bad: raise SystemExit(3)


# --------------------------------------------------------------------------------------------------------------- draft
GOLD_FAMILY, D1_FAMILY, LIST_FAMILY = {'T0': 'rt0', 'T1': 'rt1', 'T2x': 'rt2'}, {'T1': 'rda', 'T2x': 'rdb'}, {'e1': 'rl1', 'e2prime': 'rl2'}


def raws(tag, head):
    """Test raw files of a run, one per registry test manifest ('<tag>.<rtest stem>.n1.jsonl'; lists: renum_<...>)."""
    st = [os.path.basename(p)[:-len('.jsonl')] for p in R.test_manifests()]
    return ','.join(f'private/JUN2/raw/{tag}.{x if head == "trace" else "renum_" + x[1:]}.n1.jsonl' for x in st)


def draft(a):
    """Declaration draft: BASE + the JUN-family rows of the MDEV selection (reads results JSON only)."""
    sel = json.load(open(work_path(a.select))); base = json.load(open(work_path(a.base))); s = sel['selected']; der = sel.get('derived', {})
    seeds = sel['runs']['seeds']; P, w, arch = s['policy'], s['w'], s['system']; T_ = s['trace_gold']
    need(sel.get('config', {}).get('order', {}).get('D1') == ['T0', 'T1', 'T2x'], 'select_file_layout_unknown')
    sysd, aggs, fam = dict(base.get('systems', {})), dict(base.get('aggregates', {})), json.loads(json.dumps(base.get('family', {})))
    tag = lambda f, sd: f'{f}_s{sd}'

    def config(o, D):
        """A configuration (head, trace family, list family, policy, w) of decision D's option o, as r_select.py builds it."""
        tf = GOLD_FAMILY[T_]; df = D1_FAMILY.get(T_)
        if D == 'D1': return ('trace', GOLD_FAMILY[o], None, 'P1', None)
        if D == 'D2': return ('trace', tf, None, o, None)
        if D == 'D3': return {'trace_only': ('trace', tf, None, P, None), 'd1': ('fused', df, df, P, 0.5), 'two_adapters': ('fused', tf, 'rl1', P, 0.5)}[o]
        if D == 'D4': return ('fused', tf, LIST_FAMILY[o], P, 0.5)
        if D == 'D5': return ('fused', df if arch == 'd1' else tf, s['list_family'], P, float(o[1:]))

    def rows(cfg, pref, group, pol=None):
        head, tf, lf, p0, w0 = cfg; p0 = pol or p0; out = []
        fams = [tf] if head == 'trace' or tf == lf else [tf, lf]
        for combo in itertools.product(*[seeds.get(f, []) for f in fams]):
            tt = tag(tf, combo[0]); lt = tag(lf, combo[-1]) if head == 'fused' else None
            nm = f"{pref}_{'_'.join(str(x) for x in combo)}"
            sysd[nm] = ({'kind': 'jl2', 'path': raws(tt, 'trace'), 'option': p0, 'group': group} if head == 'trace' else
                        {'kind': 'jl2enuma1', 'path': f"{raws(tt, 'trace')}+{raws(lt, 'list')}", 'option': f'{p0}:{w0}', 'group': group})
            out.append(nm)
        return out
    final = ('fused', D1_FAMILY.get(T_) if arch == 'd1' else GOLD_FAMILY[T_], s['list_family'], P, w) if arch != 'trace_only' else ('trace', GOLD_FAMILY[T_], None, P, None)
    tt = [r for r in s['runs'] if r.startswith(final[1] + '_s')][0]; lt = [r for r in s['runs'] if final[0] == 'fused' and r.startswith(final[2] + '_s')]
    lt = lt[0] if lt else None
    if final[0] == 'fused':
        sysd['jun'] = {'kind': 'jl2enuma1', 'path': f"{raws(tt, 'trace')}+{raws(lt, 'list')}", 'option': f'{P}:{w}', 'group': 'jun'}
        sysd['jun_sig'] = {'kind': 'jl2enumsiga1', 'path': sysd['jun']['path'], 'option': f"{s['policy_sig']}:{w}", 'group': 'jun', 'readout': 'sig'}
        sysd['jun_trace'] = {'kind': 'jl2', 'path': raws(tt, 'trace'), 'option': P, 'group': 'ablation'}
        sysd['jun_list'] = {'kind': 'enum_n', 'path': raws(lt, 'list'), 'group': 'ablation'}
        for pol in ('P1', 'P0'):
            if pol != P: sysd[f'jun_{pol.lower()}'] = dict(sysd['jun'], option=f'{pol}:{w}', group='ablation')
    else:
        sysd['jun'] = {'kind': 'jl2', 'path': raws(tt, 'trace'), 'option': P, 'group': 'jun'}
        sysd['jun_sig'] = {'kind': 'jl2', 'path': raws(tt, 'trace'), 'option': s['policy_sig'], 'group': 'jun', 'readout': 'sig'}
        for pol in ('P1', 'P0'):
            if pol != P: sysd[f'jun_{pol.lower()}'] = dict(sysd['jun'], option=pol, group='ablation')
    for nm, kind in (('two_list_control', 'enummeanb3'), ('two_trace_control', 'jl2multib3')):
        c = der.get(nm)
        if c: sysd[nm.replace('_control', '')] = {'kind': kind, 'path': '+'.join(raws(r, 'list' if kind == 'enummeanb3' else 'trace') for r in c['runs']),
                                                  'option': None if kind == 'enummeanb3' else P, 'group': 'ablation'}
    aggs['jun_seed_combinations'] = {'members': rows(final, 'jun_combo', 'seed_combination')}
    for D, dec in sorted(sel['decisions'].items()):
        if D == 'D6' or 'selected' not in dec: continue
        for o in dec['options']:
            if o == dec['selected']: continue
            cfg = config(o, D)
            if cfg is None or any(not seeds.get(f) for f in (cfg[1], cfg[2]) if f): continue
            nm = f"rej_{D.lower()}_{re.sub(r'[^a-z0-9]', '', o.lower())}"
            aggs[nm] = {'members': rows(cfg, nm, f'rejected_{D.lower()}')}
    hyps = [h for h in fam.get('hypotheses', []) if h.get('id') not in ('H3', 'H4')]
    if final[0] == 'fused':
        hyps += [{'id': 'H3', 'type': 'sup', 'members': ['jun_trace']}] + ([{'id': 'H4', 'type': 'sup', 'members': ['two_list']}] if 'two_list' in sysd else [])
    if fam:
        fam['hypotheses'] = sorted(hyps, key=lambda h: (int(re.sub(r'\D', '', h['id']) or 0), h['id']))
        if fam.get('delta_ni') is None and der.get('delta_ni') is not None: fam['delta_ni'] = der['delta_ni']
        fam.setdefault('graph', dict(K.DECISION5))
    out = dict(base, systems=sysd, aggregates=aggs, headline='jun', headline_sig='jun_sig', family=fam)
    out.setdefault('views', R.primary_sets())
    if R.secondary_sets(): out.setdefault('secondary_views', R.secondary_sets())
    out['provenance'] = {'select_sha256': safeio.sha256_file(work_path(a.select)), 'base_sha256': safeio.sha256_file(work_path(a.base)), 'generator': 'x_test.py --draft'}
    p = work_path(a.draft); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f: json.dump(out, f, indent=1, sort_keys=True)
    safeio.agg(step='X_draft', systems=len(sysd), aggregates=len(aggs), hypotheses=len(fam.get('hypotheses', [])), fused=int(final[0] == 'fused'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    ap.add_argument('--spec', default=_paths.SPEC); ap.add_argument('--retry', action='store_true')
    ap.add_argument('--validate', action='store_true'); ap.add_argument('--draft'); ap.add_argument('--select'); ap.add_argument('--base')
    a = ap.parse_args()
    safeio.require_private_runner()
    if a.draft: need(a.select and a.base, 'draft_needs_select_and_base'); return draft(a)
    need(a.spec, 'spec_required')
    if a.validate: return validate(a)
    readout(a)


if __name__ == '__main__':
    main()
