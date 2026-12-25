#!/usr/bin/env python3
"""JUN2 error profiles over ReXVal's four candidate sources (CPU, private; numbers only).
The descriptive analysis 'error profiles', outside the tested comparisons. ReXVal's 200 candidates (registry set rexval200) were
retrieved by four systems (the release's candidate_type) and six radiologists counted each candidate's errors in six
categories, so every candidate system has a human 4 x 6 error profile. Does an evaluator's typed output reproduce it?
Pairs and human profile: the label-free membership of rexval200
(r_registry, as e_eval.view_ids reads it). Its pair_uid is the release id rexval-<study:03d>-<candidate_type>
(r_registry's tmlr_rexval parser keys the per-rater table so, and m_official_items.py requires the membership to equal
those keys), so the candidate system comes from the uid and the study from the registry's cluster rule (checked against
the registry's design: one pair of each candidate system per study). The human vector of a pair is y_cat1..y_cat6 (the
registry's categories: the six-reader mean of each category, built by m_official_items.py from the per-rater table) of
the official items (SPEC items; read through tau_common.load_items_from); the human profile is their
mean per candidate system, i.e. the mean over the six raters of the per-category error counts.
Systems: every system of SPEC (x_test.load_spec), read from its declared kind, path and OPTION with e_eval's readers, as
x_test.score_all reads it. Typed output by kind, one vector per pair (ReXVal categories 1-6 and 'other'):
  jl2enuma1  Algorithm 1: w*T_c + (1 - w)*L_c when the list parses, else T_c; policy and w from the declared OPTION
             (e_eval.a1_opt). T_c: the policy weight of every parsed trace item by jun2lib.rexval_category (jun2lib.score's
             breakdown; e_eval's category reader); L_c: list items A-F as 1-6 (gen_parse.enumerate_items via
             e_eval.list_enum). The headline also gets its trace alone and its list alone ('components').
  jl2, enum_n (its reasoning OPTION applied), jl2multib3 and enummeanb3 (mean over the runs, an absent run 0),
             oracle / oracleenum (the aligner's items by rexval_category; the mean with the ENUM list)
  runner     count readouts whose rows come from a runner of src/08_comparators that writes ReXVal-typed categories: crepe_run
             (result.category_counts, CREPE's six heads A-F) and run_green (result.categories cat_a-cat_f, GREEN's (a)-(f), written by
             mk_readout.py: significant and insignificant errors)
'other' holds typed errors without a ReXVal category (list items whose category is not A-F; a runner row with a count but
no readable categories; the no-error value of a pair without output if it is not 0), so on every pair the six categories
plus other equal the system's declared per-pair score (e_eval.system_scores, every pair checked; the run stops otherwise),
and for jl2, enum_n and jl2enuma1 the six categories equal e_eval.category_scores. Other is reported, never profiled.
Not applicable (listed with the reason): significant-error readouts (readout sig); score readouts; single counts
(direct_int, direct_ev, ncand, nref); runner counts of runners without ReXVal categories (MedVAL,
chest2err's five categories and RadMatch's MUC counts, no declared mapping) and CRIMSON (false / missing / attribute errors).
Members of SPEC aggregates (seed combinations, options that JUN does not use) are listed, not profiled. Missing: a declared
file absent, or no rexval200 pair scored.
Missing outputs: every pair of the set; a pair a system did not score takes its no-error value (0 errors in
every category); coverage is reported.
Per system: the 4 x 6 profile (mean per candidate system and category); Pearson r over the 24 cells with a 95% percentile
CI from a cluster bootstrap over studies (cluster_bootstrap.weights_for, B 10000, seed 20261105; one weight matrix shared
by the human profile and every system); Kendall tau-b of the four candidate systems' means per category and of the profile
totals (point estimates); n pairs and coverage; the headline's rank by r among the profiled systems.
Order: the output does not exist yet -> SPEC and the registry design -> every system read (no label) -> official items
-> results. Writes results/JUN2/<OUT>.json (safeio.write_agg) and AGG lines. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  k_profile2.py [--spec configs/spec_w05.json] [--B 10000] [--seed 20261105] [--out PROFILE_R] [--items FILE] [--declared N]"""
import os, sys, re, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import numpy as np  # noqa: E402
from scipy.stats import kendalltau, pearsonr  # noqa: E402
import safeio, e_eval as E, x_test as X, jun2lib as J, r_registry as R, tau_common as T  # noqa: E402
from cluster_bootstrap import weights_for  # noqa: E402
safeio.require_private_runner()
SET, STEP, NCAT = 'rexval200', 'profile_r', 6
TYPED = ('jl2enuma1', 'jl2', 'enum_n', 'jl2multib3', 'enummeanb3', 'oracle', 'oracleenum')
SINGLE = ('direct_int', 'direct_ev', 'ncand', 'nref')
RUNNER_CATS = ('crepe_run', 'run_green')      # runners writing ReXVal-typed categories (crepe_run.py, run_green.py + mk_readout.py)
GREEN_KEYS = tuple(f'cat_{c}' for c in 'abcdef')
UID = re.compile(r'rexval-(\d{3})-(.+)')
Z = np.zeros(NCAT + 1)


def need(ok, why, **kv):
    if not ok:
        safeio.agg(step=STEP, status='refused', check=why, **kv); raise SystemExit(f'k_profile2 refused: {why}')


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def num(v):
    return None if v is None or not math.isfinite(float(v)) else float(v)


def vec(cats, other=0.0):
    return np.array(list(cats) + [other], float)


# ------------------------------------------------------------------------------------- typed output per pair, by kind
def trace_vec(gens, n, pol):
    """Categories 1-6 of a trace (e_eval's reader: jun2lib.score's per-category policy weights); None without an output."""
    its, _ = E.trace_items(gens, n)
    return None if its is None else vec(E._tcats(its, pol))


def list_vec(gens, opt=None):
    """List items A-F as categories 1-6, other = items outside A-F (gen_parse 'BAD'); None when absent or unparseable."""
    e = E.list_enum(gens, opt)
    return None if e is None else vec(E._lcats(e), float(e['n_bad_category']))


def cats_jl2(path, opt, ns, want):
    pol, raw, out = E.policy_opt(opt or 'P1'), E.read_raw(path), {}
    for k in want:
        v = trace_vec(raw[k], ns.get(k, (None, None)), pol) if k in raw else None
        if v is not None: out[k] = v
    return out


def cats_enum(path, opt, ns, want):
    raw, out = E.read_raw(path), {}
    for k in want:
        v = list_vec(raw.get(k), opt)
        if v is not None: out[k] = v
    return out


def cats_a1(path, opt, ns, want, parts=None):
    """Algorithm 1 (e_eval.a1_scores): every pair of either file; parts[k] = (trace vector or None, list vector or None)."""
    jp, ep = path.split('+'); pol, w = E.a1_opt(opt); tr, ls = E.read_raw(jp), E.read_raw(ep); out = {}
    for k in want:
        if k not in tr and k not in ls: continue
        t, l = trace_vec(tr.get(k), ns.get(k, (None, None)), pol), list_vec(ls.get(k))
        t0 = Z if t is None else t
        out[k] = t0 if l is None else w * t0 + (1.0 - w) * l
        if parts is not None: parts[k] = (t, l)
    return out


def cats_enummean(path, opt, ns, want):
    runs, out = [E.read_raw(q) for q in path.split('+')], {}
    for k in want:
        if any(k in r for r in runs):
            out[k] = sum((Z if v is None else v) for v in (list_vec(r.get(k)) for r in runs)) / len(runs)
    return out


def cats_multitrace(path, opt, ns, want):
    pol, runs, out = E.policy_opt(opt), [E.read_raw(q) for q in path.split('+')], {}
    for k in want:
        if any(k in r for r in runs):
            out[k] = sum((Z if v is None else v) for v in (trace_vec(r.get(k), ns.get(k, (None, None)), pol) for r in runs)) / len(runs)
    return out


def cats_oracle(kind, path, opt, want):
    """e_eval's oracle reader with the aligner items' categories; oracleenum: the mean with the ENUM list when it parses."""
    import hashlib, atoms as A
    H = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]
    ap_, ep_ = (path.split('+') + [None])[:2]; at, texts = {}, {}
    for q in ap_.split(','):
        for l in open(q):
            r = json.loads(l)
            if r.get('gens'): at[r['pair_uid']] = r['gens'][0]['text']
    for f in (E.TEXTS or (f'{E.MAN}/rexval200.jsonl', f'{WORK}/private/manifests/dev924.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if 'reference' in r and 'candidate' in r: texts.setdefault(r['pair_uid'], (r['reference'], r['candidate']))
    es, out = E.read_raw(ep_) if kind == 'oracleenum' else {}, {}
    for k in want:
        if k not in texts: continue
        ref, cand = texts[k]
        ra = A.parse_atoms(at.get(H(ref), ''), len(J.segment(ref))); ca = A.parse_atoms(at.get(H(cand), ''), len(J.segment(cand)))
        if ra is None and ca is None: continue
        v = vec(E._tcats(A.align(ra or [], ca or []), opt or 'P8'))
        l = list_vec(es.get(k)) if kind == 'oracleenum' else None
        out[k] = v if l is None else (v + l) / 2.0
    return out


def runner_cats(res, runner):
    if runner == 'crepe_run':
        c = res.get('category_counts')
        return [float(x) for x in c] if isinstance(c, list) and len(c) == NCAT and all(isnum(x) for x in c) else None
    if runner == 'run_green':
        c = res.get('categories')
        return [float(c[x]) for x in GREEN_KEYS] if isinstance(c, dict) and all(isnum(c.get(x)) for x in GREEN_KEYS) else None
    return None


def cats_runner(path, want):
    """Runner count rows (e_eval.runner_scores, OPTION count; a later row of a pair replaces an earlier one): the categories
    of a category runner; a count without readable categories goes to other. Returns (vectors, runners seen)."""
    out, runners = {}, set()
    for p in path.split(','):
        for l in open(p):
            if not l.strip(): continue
            r = json.loads(l); k = r['pair_uid']
            if k not in want: continue
            res = r.get('result'); v = res.get('count') if isinstance(res, dict) else None
            if not isnum(v): out[k] = None; continue
            rn = (r.get('meta') or {}).get('runner'); runners.add(str(rn)); c = runner_cats(res, rn)
            out[k] = vec(c) if c is not None else vec([0.0] * NCAT, float(v))
    return {k: v for k, v in out.items() if v is not None}, runners


READ = {'jl2': cats_jl2, 'enum_n': cats_enum, 'jl2multib3': cats_multitrace, 'enummeanb3': cats_enummean}


def read_system(name, d, ns, ids, parts=None):
    """(status, reason, per-pair vectors n x 7 or None, info) of one declared system; reads no label."""
    kind, opt = d['kind'], d['option']
    if d['readout'] != 'native': return 'not_applicable', 'sig_readout', None, {}
    if kind in SINGLE: return 'not_applicable', 'single_count', None, {}
    if kind == 'crimson': return 'not_applicable', 'no_rexval_categories', None, {}
    if kind == 'runner':
        m = E.RUNNER_OPT.fullmatch(opt or 'count')
        if not m or m.group(1) or m.group(2) != 'count': return 'not_applicable', 'score_readout', None, {}
    elif kind not in TYPED: return 'not_applicable', 'kind_without_categories', None, {}
    try: E.check_option(kind, opt)
    except ValueError: need(False, 'kind_or_option', system=name)
    if any(not os.path.exists(X.work_path(q)) for q in X.raw_files(d)): return 'missing', 'raw_file_missing', None, {}
    path, want, feats, runners = X.resolve(kind, d['path']), set(ids), None, None
    if kind in ('oracle', 'oracleenum'):                            # x_test.score_all: the declared aligner features
        import atoms as A
        feats = ','.join(sorted(A.FEATURES)); A.set_features(d.get('align_features', feats))
    try:
        sc, _ = E.system_scores(kind, path, opt, ns)
        if kind == 'runner': cats, runners = cats_runner(path, want)
        elif kind == 'jl2enuma1': cats = cats_a1(path, opt, ns, want, parts)
        elif kind in ('oracle', 'oracleenum'): cats = cats_oracle(kind, path, opt, want)
        else: cats = READ[kind](path, opt, ns, want)
    finally:
        if feats is not None: A.set_features(feats)
    scored = [k for k in ids if sc.get(k) is not None]
    if not scored: return 'missing', 'no_output_on_set', None, {}
    if runners is not None and not runners & set(RUNNER_CATS): return 'not_applicable', 'no_rexval_categories', None, {}
    need(set(cats) == set(scored), 'coverage_differs_from_e_eval', system=name)
    x = np.array([sc[k] if sc.get(k) is not None else d['no_error'] for k in ids], float)
    V = np.array([cats[k] if k in cats else vec([0.0] * NCAT, float(d['no_error'])) for k in ids])
    dev = np.abs(V.sum(axis=1) - x)
    need(bool((dev <= 1e-9 * np.maximum(1.0, np.abs(x))).all()), 'categories_do_not_sum_to_the_score', system=name)
    ident = None
    if kind in E.CATEGORY_KINDS:                                    # e_eval's own category reader agrees on every pair
        ec = E.category_scores(kind, path, opt, ns)
        diff = max(float(np.max(np.abs(V[i, :NCAT] - np.asarray(ec.get(k, [0.0] * NCAT), float)))) for i, k in enumerate(ids))
        need(diff <= 1e-12, 'categories_differ_from_e_eval', system=name); ident = True
    info = {'n_scored': len(scored), 'sum_max_abs_diff': float(dev.max()), 'e_eval_category_identity': ident}
    if runners is not None: info['runners'] = sorted(runners)
    return 'profiled', None, V, info


# ----------------------------------------------------------------------------------------------------------- statistics
class Boot:
    """Cluster bootstrap over studies: one weight matrix (cluster_bootstrap.weights_for; columns in sorted cluster order,
    as cluster_bootstrap.matrices), shared by the human profile and every system; profiles are weighted means."""
    def __init__(self, ids, ct, cl, types, B, seed):
        g = [cl[k] for k in ids]; col = {c: i for i, c in enumerate(sorted(set(g)))}
        self.Wp = weights_for(g, B, seed)[:, [col[c] for c in g]]
        self.ix = [np.array([i for i, k in enumerate(ids) if ct[k] == t]) for t in types]
        self.den = np.stack([self.Wp[:, ix].sum(axis=1) for ix in self.ix], axis=1)

    def observed(self, V):
        return np.stack([V[ix].mean(axis=0) for ix in self.ix])

    def draws(self, V):
        return (np.stack([self.Wp[:, ix] @ V[ix] for ix in self.ix], axis=1) / self.den[:, :, None]).reshape(len(self.Wp), -1)


def constant(v):
    v = np.asarray(v, float); return np.ptp(v, axis=-1) <= 1e-12 * np.maximum(1.0, np.abs(v).max(axis=-1))


def rowcorr(A, Hb):
    """Pearson r of each row of A with the same row of Hb (NaN where either row is constant)."""
    a, b = A - A.mean(axis=1, keepdims=True), Hb - Hb.mean(axis=1, keepdims=True)
    cv, den = (a * b).sum(axis=1), np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    r = np.full(len(A), np.nan); ok = ~constant(A) & ~constant(Hb); r[ok] = cv[ok] / den[ok]
    return r


def ktau(x, y):
    """Kendall tau-b of the four candidate systems' values (rounded at 1e-10, so float noise makes no order); None if a side
    is constant."""
    x, y = np.round(np.asarray(x, float), 10), np.round(np.asarray(y, float), 10)
    if len(set(x.tolist())) < 2 or len(set(y.tolist())) < 2: return None
    return num(kendalltau(x, y).statistic)


def describe(V, n_scored, bt, H, Hb):
    P, O = bt.observed(V[:, :NCAT]), bt.observed(V[:, NCAT:])[:, 0]
    p, h = P.ravel(), H.ravel()
    r = None if constant(p) or constant(h) else float(pearsonr(p, h)[0])
    if r is not None: assert abs(rowcorr(p[None], h[None])[0] - r) < 1e-9, 'Pearson r disagrees with SciPy'
    d = rowcorr(bt.draws(V[:, :NCAT]), Hb); f = d[np.isfinite(d)]
    tc = [ktau(P[:, c], H[:, c]) for c in range(NCAT)]; dt = [t for t in tc if t is not None]
    return {'profile': P.tolist(), 'total': P.sum(axis=1).tolist(), 'other': O.tolist(), 'score_mean': (P.sum(axis=1) + O).tolist(),
            'r': r, 'ci95': [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))] if len(f) else [None, None],
            'undefined_draws': int(len(d) - len(f)), 'tau_cat': tc, 'tau_cat_mean': float(np.mean(dt)) if dt else None,
            'tau_total': ktau(P.sum(axis=1), H.sum(axis=1)), 'n': len(V), 'n_scored': int(n_scored), 'coverage': n_scored / len(V),
            'pairs_other': int(np.count_nonzero(V[:, NCAT]))}


# ----------------------------------------------------------------------------------------------------------------- main
def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default=_paths.SPEC); ap.add_argument('--B', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261105); ap.add_argument('--out', default='PROFILE_R')
    ap.add_argument('--items', help="official items (default: SPEC's items)")
    ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    a = ap.parse_args()
    need(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,59}', a.out) is not None and a.B > 0, 'bad_arguments')
    n_decl = a.declared
    outp = f'{WORK}/results/JUN2/{a.out}.json'
    need(not os.path.exists(outp), 'output_exists')
    spec = X.load_spec(a.spec); sysd, hl = spec['systems'], spec['headline']
    reg = R.get(SET); des = reg['design']; tcats = list(reg.get('categories') or [])
    need(len(tcats) == NCAT, 'registry_categories')
    ids, cl = E.view_ids(SET), R.clusters(SET); ct, per = {}, {}
    need(len(ids) == len(set(ids)) == des['n_pairs'], 'rexval_design')
    for k in ids:
        m = UID.fullmatch(k); need(m is not None and cl[k] == f'rexval-{m.group(1)}', 'pair_uid_format')
        ct[k] = m.group(2); per.setdefault(cl[k], []).append(ct[k])
    types = sorted(set(ct.values()))
    need(len(per) == des['n_clusters'] and len(types) == des.get('per_cluster', len(types)) and all(sorted(v) == types for v in per.values()),
         'rexval_design')
    E.TEXTS = X.texts_for_oracle(); ns = E.nsent(E.jl2_manifests('test'))           # as the readout (x_test.readout)
    aggm = {m: g for g, x in spec['aggregates'].items() for m in x['members']}
    V, info, na, miss, parts = {}, {}, {}, {}, {}
    for s in sorted(sysd):
        if s in aggm: continue
        st, why, v, inf = read_system(s, sysd[s], ns, ids, parts if s == hl else None)
        if st == 'profiled': V[s], info[s] = v, inf
        elif st == 'missing': miss[s] = why
        else: na[s] = why
    need(hl in V, 'headline_not_profiled')
    # --------------------------------------------------------------------------- labels: the official items
    items = T.load_items_from(X.work_path(a.items or spec['items'])); Hx, nrc = [], 0
    for k in ids:
        r = items.get(k) or {}
        need(r.get('dataset') == SET and r.get('cluster') == cl[k], 'items_differ_from_membership')
        v = [r.get(t) for t in tcats]; need(all(isnum(x) for x in v), 'category_target_missing')
        tot = r.get(reg['primary'])
        need(isnum(tot) and abs(sum(v) - tot) <= 1e-9 * max(1.0, abs(tot)), 'categories_do_not_sum_to_the_total')
        if r.get('reader_cats') is not None:
            need(np.allclose(np.mean(np.asarray(r['reader_cats'], float), axis=0), v, rtol=0, atol=1e-9), 'reader_cats_differ'); nrc += 1
        Hx.append([float(x) for x in v])
    Hx = np.array(Hx); bt = Boot(ids, ct, cl, types, a.B, a.seed); H = bt.observed(Hx); Hb = bt.draws(Hx)
    prof = {}
    for s in V:
        d = sysd[s]; prof[s] = dict(describe(V[s], info[s]['n_scored'], bt, H, Hb), kind=d['kind'], group=d['group'], option=d['option'],
                                     checks={k: info[s][k] for k in ('sum_max_abs_diff', 'e_eval_category_identity')})
        if 'runners' in info[s]: prof[s]['runners'] = info[s]['runners']
        if d['kind'] == 'jl2enuma1': prof[s].update(zip(('policy', 'w'), E.a1_opt(d['option'])))    # parsed, never hard-coded
    d = sysd[hl]; h = prof[hl]
    if d['kind'] == 'jl2enuma1':                                     # the headline's trace alone and list alone
        pol, w = E.a1_opt(d['option']); jp, ep = X.resolve(d['kind'], d['path']).split('+')
        comp = {}
        for j, nm in ((0, 'trace'), (1, 'list')):
            got = [parts[k][j] if k in parts else None for k in ids]
            same = sorted(c for c, x in sysd.items() if c not in aggm and c != hl and x['readout'] == 'native' and (
                (j == 0 and x['kind'] == 'jl2' and X.resolve('jl2', x['path']) == jp and (x['option'] or 'P1') == pol) or
                (j == 1 and x['kind'] == 'enum_n' and X.resolve('enum_n', x['path']) == ep and x['option'] is None)))
            comp[nm] = dict(describe(np.array([Z if g is None else g for g in got]), sum(g is not None for g in got), bt, H, Hb), same_as=same)
        h['components'] = comp
    rs = {s: v['r'] for s, v in prof.items() if v['r'] is not None}
    rank = {s: 1 + sum(1 for t in rs.values() if round(t, 12) > round(r, 12)) for s, r in rs.items()}
    res = {'analysis': 'error profiles over the four ReXVal candidate sources (declared descriptive analysis)', 'family': 'none: descriptive, outside the tested comparisons',
           'set': SET, 'declared_line': n_decl, 'spec_sha256': safeio.sha256_file(X.work_path(a.spec)), 'code_sha256': safeio.sha256_file(os.path.abspath(__file__)),
           'headline': hl, 'B': a.B, 'seed': a.seed, 'n_pairs': len(ids), 'n_clusters': len(per), 'candidate_systems': types, 'categories': tcats,
           'missing_output_rule': 'every pair of the set; a pair a system did not score takes its no-error value, 0 errors in every category',
           'other_column': 'typed errors without a ReXVal category: reported per candidate system, not in the profile',
           'human': {'profile': H.tolist(), 'total': H.sum(axis=1).tolist(), 'pairs_with_reader_cats': nrc},
           'systems': prof, 'rank_r': rank, 'headline_rank': rank.get(hl), 'n_ranked': len(rank),
           'not_applicable': na, 'missing': miss, 'aggregate_members': aggm,
           'counts': {'profiled': len(prof), 'not_applicable': len(na), 'missing': len(miss), 'aggregate_members': len(aggm), 'declared': len(sysd)}}
    safeio._check(res); safeio._structural(res)                        # the leak gate before any line is printed
    r4 = lambda v: -9 if v is None else round(v, 4)
    for s in sorted(prof, key=lambda s: (rank.get(s, 10 ** 6), s)):
        v = prof[s]
        safeio.agg(step=STEP, system=s, n=v['n'], cov=r4(v['coverage']), r=r4(v['r']), lo=r4(v['ci95'][0]), hi=r4(v['ci95'][1]),
                  tau_tot=r4(v['tau_total']), tau_cat=r4(v['tau_cat_mean']), rank=rank.get(s, -9))
    for nm, v in h.get('components', {}).items():
        safeio.agg(step=STEP, system=hl, variant=nm, cov=r4(v['coverage']), r=r4(v['r']), lo=r4(v['ci95'][0]), hi=r4(v['ci95'][1]),
                  tau_tot=r4(v['tau_total']), tau_cat=r4(v['tau_cat_mean']))
    for s, why in sorted(miss.items()): safeio.agg(step=STEP, system=s, status='missing', check=why)
    safeio.agg(step=STEP, task='human', n=len(ids), clusters=len(per), types=len(types), reader_cats=nrc, B=a.B)
    safeio.agg(step=STEP, task='summary', profiled=len(prof), not_applicable=len(na), missing=len(miss), aggregate_members=len(aggm),
              headline_rank=rank.get(hl, -9), n_ranked=len(rank), headline_r=r4(h['r']))
    safeio.write_agg(outp, res)


if __name__ == '__main__':
    main()
