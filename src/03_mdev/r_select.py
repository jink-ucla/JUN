#!/usr/bin/env python3
"""JUN2 selection on MDEV (CPU, private). The declared symmetric rule, applied per factor D1..D6 in its declared context,
each using the winners before it:
  1. eligibility floors, equal for every option: the health gate (r_health.py) and MDEV parse >= 0.99 / output coverage
     >= 0.99 per run (runs failing either are dropped from their family), then per option K null specificity >= 0.80 and
     K tau-b >= 0.50 (seed means; K pairs flagged reported_only, the device pairs D1/D0, excluded);
  2. robust set: drop option o if some eligible o' beats it under a panel p of P_k, i.e. the lower end of the two-level
     (1 - 0.05/|P_k|) percentile interval of tau_bar_p(o') - tau_bar_p(o) is above 0;
  3. choice: argmax of tau_bar under the decisive target (y_panel for D1, D2, D6; y_noenum for D3, D4, D5) in the robust set;
  4. tie zone: robust options less than 0.002 below the best go to the parsimony order (T0 < T1 < T2x; P1 < P6 < P8;
     trace only < d1 < two adapters; e1 < e2'; 0.5 < 0.25 = 0.75; seeds: equal rank), equal ranks by tau_bar, then the
     listed order (lowest seeds first); 'tie' is logged when the zone holds more than one option;
  5. empty robust set: minimax regret over P_k (regret_p(o) = max_o' tau_bar_p(o') - tau_bar_p(o)), exact ties by step 4.
Panels P_k, with the names of r_names.py (the module r_targets.py writes them by): y_panel, y_noenum, y_enum_only,
y_gemma, y_qwen32, y_blind, each defined on every view. Only y_blind (the blind judge, which may fail admission) may be
undefined; it is then dropped from P_k and reported, and any other missing panel refuses. D1/D2 add y_enum (trace alone)
and D4 adds y_oracle_<aligner of T*>_<P*> (v0 = aligner v1 with norestate, v1, v2; list alone); both are required where
declared. Only r_names.SELECTION_TARGETS are read from an items row (n_panel, third, y_lomo_* and the rest are ignored).
tau_bar(C) = mean over the views imp, fnd, lc of the mean over C's seed combinations of pooled Kendall tau-b. Two-level
bootstrap, B = 10,000, seed 20261102: per view the cluster (reference) weights of cluster_bootstrap.weights_for (seed
20261102 + view index), shared by every system and panel; per trained family one multinomial seed draw, shared by every
configuration that uses the family; tau-b of each draw as w'Sw / sqrt(w'Bw w'Cw) over cluster sums of the Kendall pair
statistics (cluster_bootstrap.matrices, vectorised).
Scoring (the method's Algorithm 1, the same rule at test): T = the policy count over the trace lines that parse (0 when
none parses or the trace is missing); a fused system scores S = T where its list does not parse or is missing, else
S = w*T + (1-w)*L (reconcile.fused_score; the reconciled list sums to S in both cases). Every other readout (trace alone,
list alone, the two-trace and two-list controls, the delta_NI inputs) scores a missing or unparseable output as 0 errors.
Also derives delta_NI = min(0.03, 0.5*M), M = tau_bar(27B ENUM run 1) - tau_bar(untuned 4B DIRECT expected count)
against y_noenum, and the two-list / two-trace control seeds (y_panel).
Refuses (exit 65) any non-MDEV view or a pair of an official set (the membership files of every set of the test registry,
configs/test_registry.json). The items are the main targets (results/JUN2/R3b_targets.json) or, once the extension
targets exist, the extension targets (R1x_targets.json; inputs.targets_line records which); the sha256 of the items, the
K truth and the health file are recorded in the output.
Writes results/JUN2/R_SELECT_v1.json. Never reads a benchmark label. Prints counts only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  r_select.py --items ITEMS --k K_TRUTH --raw-dir RAW [--health R2b_health.json] [--q27 RAW] [--q4b RAW] [--B 10000]
Items rows: pair_uid, view or dataset (imp|fnd|lc, or rmdev_*), cluster (reference), and the targets (top level or under
'targets'). K rows: pair_uid, op, family, n_errors, reported_only (null pairs: n_errors 0)."""
import os, sys, json, math, hashlib, itertools, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '8')   # fixed BLAS threads: fastest here, reproducible sums
import numpy as np  # noqa: E402
from cluster_bootstrap import weights_for  # noqa: E402
import safeio, gen_parse as SP, jun2lib as J, r_health as RHL, r_names as RN  # noqa: E402
WORK = _paths.WORK; PRIV, RES = f'{WORK}/private', f'{WORK}/results/JUN2'
SEED, ALPHA, TIE = 20261102, 0.05, 0.002
VIEWS = ('imp', 'fnd', 'lc')
# target names: r_names.py (the blind judge is not in y_panel, its DIRECT reading is in y_noenum and it forms y_blind)
BASE_PANELS, OPTIONAL_PANELS = RN.BASE_PANELS, RN.OPTIONAL_PANELS   # the base panels P_k; y_blind may fail admission (reported)
Y_ENUM, ALIGNER, POLICIES, DECISIVE = RN.Y_ENUM, RN.ALIGNER, RN.POLICIES, RN.DECISIVE
y_oracle = RN.oracle                                              # trace teacher y_oracle_<v>_<P>; D4 panel on the list alone
DECLARED = RN.SELECTION_TARGETS                                   # the only fields of an items row read as targets
ORDER = {'D1': ['T0', 'T1', 'T2x'], 'D2': list(POLICIES), 'D3': ['trace_only', 'd1', 'two_adapters'], 'D4': ['e1', 'e2prime'],
         'D5': ['w0.5', 'w0.25', 'w0.75']}
RANK = {k: {o: i for i, o in enumerate(v)} for k, v in ORDER.items()}; RANK['D5']['w0.75'] = RANK['D5']['w0.25']
FLOORS = {'parse': 0.99, 'coverage': 0.99, 'k_null_spec': 0.80, 'k_tau_b': 0.50}
GOLD_FAMILY, D1_FAMILY = {'T0': 'rt0', 'T1': 'rt1', 'T2x': 'rt2'}, {'T1': 'rda', 'T2x': 'rdb'}
LIST_FAMILY = {'e1': 'rl1', 'e2prime': 'rl2'}
FUSION = ('Algorithm 1: S = w*T + (1-w)*L; list unparsed or missing: S = T; T over the trace lines that parse (none: 0); '
          'other readouts and controls: missing or unparseable = 0 errors')
DIG = {str(d): d for d in range(10)}
r4 = lambda x: None if x is None or not math.isfinite(x) else round(float(x), 4)
fin = lambda x: x if math.isfinite(x) else -math.inf      # an undefined tau-b (constant scores) never wins


def refuse(why):
    safeio.agg(step='R4', check='guard', status='refused_' + why); sys.exit(65)


# ------------------------------------------------------------------------------------------------------- tau-b engine
def agg(m, g, K):
    """K x K cluster sums of a pair matrix whose rows/columns are sorted by cluster index g (membership @ m @ membership.T)."""
    out = np.zeros((K, K))
    if len(g):
        s = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        out[np.ix_(g[s], g[s])] = np.add.reduceat(np.add.reduceat(m, s, axis=0, dtype=np.float64), s, axis=1)
    return out


def quad(W, M): return np.sum((W @ M) * W, axis=1)


def ratio(a, b, c):
    d = np.sqrt(b * c)
    with np.errstate(invalid='ignore', divide='ignore'): return np.where(d > 0, a / np.where(d > 0, d, 1.0), np.nan)


class Engine:
    """Pooled and within-reference tau-b of per-pair scores against the MDEV targets, with the shared two-level draws."""
    def __init__(self, items, k_ids, B):
        self.B, self.idx, self.g, self.K, self.W, self.Y = B, {}, {}, {}, {}, {}
        order = []
        for i, v in enumerate(VIEWS):
            rows = sorted((r for r in items if r['view'] == v), key=lambda r: (r['cluster'], r['pair_uid']))
            keys = sorted({r['cluster'] for r in rows}); pos = {c: j for j, c in enumerate(keys)}
            self.idx[v] = np.arange(len(order), len(order) + len(rows)); order += [r['pair_uid'] for r in rows]
            self.g[v] = np.array([pos[r['cluster']] for r in rows], int); self.K[v] = len(keys)
            self.W[v] = weights_for([r['cluster'] for r in rows], B, SEED + i)
            for t in TARGETS:
                self.Y.setdefault(t, {})[v] = np.array([r['y'].get(t, np.nan) for r in rows], float)
        self.kslice = np.arange(len(order), len(order) + len(k_ids)); self.ids = order + list(k_ids)
        self._c, self._b, self._t = {}, {}, {}

    def available(self, t):
        return t in self.Y and all(np.sum(np.isfinite(self.Y[t][v])) >= 3 and len(np.unique(self.Y[t][v][np.isfinite(self.Y[t][v])])) >= 2 for v in VIEWS)

    def tau(self, key, x, v, t, draws=True):
        """(pooled tau-b, within-reference tau-b, B draws or None) of score vector x (global order) on view v against t."""
        ck = (key, v, t, draws)
        if ck in self._t: return self._t[ck]
        y = self.Y[t][v]; m = np.isfinite(y); xs, ys, g = x[self.idx[v]][m], y[m], self.g[v][m]
        dx = np.sign(xs[:, None] - xs[None, :]); dy = np.sign(ys[:, None] - ys[None, :])
        A, Bm, C = (0.5 * agg(z, g, self.K[v]) for z in (dx * dy, np.abs(dx), np.abs(dy)))
        obs = ratio(A.sum(), Bm.sum(), C.sum()).item(); wit = ratio(np.trace(A), np.trace(Bm), np.trace(C)).item()
        dr = None
        if draws:
            W, mk = self.W[v], (v, t)
            if mk not in self._c: self._c[mk] = quad(W, C)
            bk = (key, v, m.tobytes())
            if bk not in self._b: self._b[bk] = quad(W, Bm)
            dr = ratio(quad(W, A), self._b[bk], self._c[mk])
        self._t[ck] = (obs, wit, dr)
        return self._t[ck]


# ------------------------------------------------------------------------------------------------------- systems
def families(spec):
    if spec[0] in ('trace', 'list'): return (spec[1],)
    return (spec[1],) if spec[1] == spec[2] else (spec[1], spec[2])


def list_part(spec): return ('list', spec[2]) if spec[0] == 'fused' else spec


class Systems:
    """Per-pair scores (global order) of trace / list / fused readouts of the candidate runs. Fused: Algorithm 1 (S = T where
    the list does not parse, else w*T + (1-w)*L); single readouts: missing or unparseable = 0 errors."""
    def __init__(self, E, ns, raw_dir):
        self.E, self.ns, self.raw, self._tr, self._ls, self._ok, self._x, self.parse, self.paths = E, ns, raw_dir, {}, {}, {}, {}, {}, []
        self.item_ids = E.ids[:len(E.ids) - len(E.kslice)]; self.k_ids = E.ids[len(self.item_ids):]

    def _path(self, tag, head):
        f = os.path.basename(RHL.trace_raw(tag) if head == 'trace' else RHL.list_raw(tag))
        p = os.path.join(self.raw, f); self.paths.append(p); return p

    def trace_items(self, tag):
        if tag not in self._tr:
            gens = RHL.read_gens(self._path(tag, 'trace'), set(self.E.ids))
            its, st = RHL.parse_traces(gens, self.ns, self.item_ids); kit, _ = RHL.parse_traces(gens, self.ns, self.k_ids)
            its.update(kit); self._tr[tag] = its
            self.parse.setdefault(tag, {}).update(trace_line_parse=r4(RHL.trace_parse(st)), trace_coverage=r4(RHL.coverage(st)))
        return self._tr[tag]

    def list_vec(self, tag):
        """L per pair: the number of enumerated discrepancies, 0 where the list is missing or does not parse."""
        if tag not in self._ls:
            gens = RHL.read_gens(self._path(tag, 'list'), set(self.E.ids))
            c, st = RHL.list_counts(gens, self.item_ids); kc, _ = RHL.list_counts(gens, self.k_ids); c.update(kc)
            self._ls[tag] = np.array([c[k] or 0.0 for k in self.E.ids])
            self._ok[tag] = np.array([c[k] is not None for k in self.E.ids])
            self.parse.setdefault(tag, {}).update(list_parse=r4(RHL.list_parse(st)))
        return self._ls[tag]

    def list_ok(self, tag):
        """True where the list output exists and parses (gen_parse.enumerate_items)."""
        self.list_vec(tag); return self._ok[tag]

    def trace_vec(self, tag, policy):
        """T per pair: the policy count over the trace lines that parse, 0 where none parses or the trace is missing."""
        if (tag, policy) not in self._x:
            its = self.trace_items(tag)
            self._x[(tag, policy)] = np.array([J.score(its[k], policy)[0] if its[k] else 0.0 for k in self.E.ids])
        return self._x[(tag, policy)]

    def x(self, spec, combo):
        tags = [RHL.tag_of(f, s) for f, s in zip(families(spec), combo)]
        if spec[0] == 'trace': return self.trace_vec(tags[0], spec[2])
        if spec[0] == 'list': return self.list_vec(tags[0])
        _, tf, lf, pol, w = spec
        T, L, ok = self.trace_vec(tags[0], pol), self.list_vec(tags[-1]), self.list_ok(tags[-1])
        return np.where(ok, w * T + (1.0 - w) * L, T)               # Algorithm 1

    def run_ok(self, tag):
        f = RHL.fam_of(tag)
        heads = [h for h, ok in (('trace', RHL.has_trace(f)), ('list', RHL.has_list(f))) if ok]
        if not all(os.path.exists(os.path.join(self.raw, os.path.basename(RHL.trace_raw(tag) if h == 'trace' else RHL.list_raw(tag)))) for h in heads):
            return False
        if 'trace' in heads: self.trace_items(tag)
        if 'list' in heads: self.list_vec(tag)
        p = self.parse[tag]
        return all(p.get(k, 1.0) >= FLOORS['parse'] for k in ('trace_line_parse', 'list_parse')) and p.get('trace_coverage', 1.0) >= FLOORS['coverage']


# ------------------------------------------------------------------------------------------------------- selection
class Selector:
    def __init__(self, E, S, seeds, ktruth):
        self.E, self.S, self.seeds, self.kt = E, S, seeds, ktruth
        self.cnt = {f: np.random.default_rng(SEED + 1000 + i).multinomial(len(seeds[f]), np.full(len(seeds[f]), 1 / len(seeds[f])), size=E.B)
                    for i, f in enumerate(sorted(RHL.FAMILIES)) if seeds.get(f)}

    def combos(self, spec, pin=None):
        return [pin] if pin else list(itertools.product(*[self.seeds[f] for f in families(spec)]))

    def weights(self, spec, pin=None):
        if pin: return np.ones((self.E.B, 1))
        fs = families(spec); w = self.cnt[fs[0]] / len(self.seeds[fs[0]])
        for f in fs[1:]: w = (w[:, :, None] * (self.cnt[f] / len(self.seeds[f]))[:, None, :]).reshape(self.E.B, -1)
        return w

    def tbar(self, spec, panel, pin=None, draws=True):
        """(point tau_bar, B draws, {view: point}, {view: within}) of a configuration under panel (target, part)."""
        t, part = panel
        if part == 'list': spec = list_part(spec); pin = pin[-1:] if pin else None
        cs, wts = self.combos(spec, pin), self.weights(spec, pin) if draws else None
        pv, wv, dv = {}, {}, []
        for v in VIEWS:
            res = [self.E.tau((spec, c), self.S.x(spec, c), v, t, draws) for c in cs]
            pv[v] = float(np.mean([r[0] for r in res])); wv[v] = float(np.mean([r[1] for r in res]))
            if draws:
                D = np.stack([r[2] for r in res], 1); use = wts > 0
                d = np.sum(np.where(use, np.nan_to_num(D), 0.0) * wts, axis=1); d[np.any(use & ~np.isfinite(D), axis=1)] = np.nan
                dv.append(d)
        return float(np.mean(list(pv.values()))), (np.mean(dv, axis=0) if draws else None), pv, wv

    def kmetrics(self, spec, pin=None):
        """K floors (seed means): null specificity, tau-b against the planted count; reported: detection, exact share, E7
        detection, C2same exact share, device D1 detection and D0 specificity."""
        kt = self.kt; out = []
        for c in self.combos(spec, pin):
            x = self.S.x(spec, c)[self.E.kslice]; y = kt['n']
            m = {'k_null_spec': np.mean(x[kt['null']] <= 1e-9) if kt['null'].any() else np.nan,
                 'k_tau_b': RHL.ktau(x[kt['floor']], y[kt['floor']]) if kt['floor'].sum() > 2 else np.nan,
                 'detection': np.mean(x[kt['single']] > 1e-9) if kt['single'].any() else np.nan,
                 'exact': np.mean(np.abs(x[kt['floor']] - y[kt['floor']]) < 0.5) if kt['floor'].any() else np.nan}
            for name, mask, f in (('e7_detection', kt['e7'], lambda z, n: z > 1e-9), ('c2same_exact', kt['c2same'], lambda z, n: np.abs(z - n) < 0.5),
                                  ('d1_detection', kt['d1'], lambda z, n: z > 1e-9), ('d0_specificity', kt['d0'], lambda z, n: z <= 1e-9)):
                m[name] = np.mean(f(x[mask], y[mask])) if mask.any() else np.nan
            out.append({k: (np.nan if v is None else float(v)) for k, v in m.items()})
        return {k: r4(np.mean([o[k] for o in out])) for k in out[0]}

    def decide(self, k, opts, extra=()):
        """opts: [(name, spec, pin)] in listed order; extra: the declared added panels [(target, part)], each required.
        Returns the decision record (steps 1-5 of the docstring)."""
        names = [o[0] for o in opts]; spec = {o[0]: (o[1], o[2]) for o in opts}
        rank = RANK.get(k, {}); listed = {o: i for i, o in enumerate(names)}
        rec = {'options': names, 'decisive_target': DECISIVE[k], 'floors': {}, 'eligible': []}
        for o in names:
            f = self.kmetrics(*spec[o]); rec['floors'][o] = f
            if (f['k_null_spec'] or 0) >= FLOORS['k_null_spec'] and (f['k_tau_b'] or 0) >= FLOORS['k_tau_b']: rec['eligible'].append(o)
        el = rec['eligible']
        if not el: return rec
        if any(p[0] not in AVAIL for p in extra): refuse('panel_missing')
        panels = [(p, 'level') for p in BASE_PANELS if p in AVAIL] + list(extra)
        pname = lambda p: p[0] if p[1] == 'level' else f'{p[0]}:{p[1]}'
        q = 100 * ALPHA / len(panels) / 2
        rec.update(panels=[pname(p) for p in panels], level=round(1 - ALPHA / len(panels), 6), tau_bar={}, lower={}, beaten_by={o: [] for o in el})
        tb, boot = {}, len(el) > 1
        for p in panels:
            tb[p] = {o: self.tbar(spec[o][0], p, spec[o][1], boot) for o in el}
            rec['tau_bar'][pname(p)] = {o: r4(tb[p][o][0]) for o in el}
            rec['lower'][pname(p)] = lo_p = {o2: {} for o2 in el}     # lo_p[o2][o]: lower end for tau_bar(o2) - tau_bar(o)
            for o, o2 in itertools.permutations(el, 2):
                d = tb[p][o2][1] - tb[p][o][1]; d = d[np.isfinite(d)]
                lo = float(np.percentile(d, q)) if len(d) else float('nan')
                lo_p[o2][o] = r4(lo)
                if lo > 0: rec['beaten_by'][o].append(f'{o2}@{pname(p)}')
        dec = (DECISIVE[k], 'level'); tau = {o: fin(tb[dec][o][0]) for o in el}
        robust = [o for o in el if not rec['beaten_by'][o]]
        key = lambda o: (rank.get(o, 0), -tau[o], listed[o])
        rec.update(robust_set=robust, fallback=not robust)
        if robust:
            best = max(robust, key=lambda o: (tau[o], -listed[o])); zone = [o for o in robust if tau[best] - tau[o] < TIE]
            sel = min(zone, key=key); rec.update(argmax=best, tie_zone=zone, tie=len(zone) > 1)
        else:
            reg = {o: max(max(fin(tb[p][o2][0]) for o2 in el) - fin(tb[p][o][0]) for p in panels) for o in el}
            low = min(reg.values()); zone = [o for o in el if reg[o] - low < 1e-12]
            sel = min(zone, key=key); rec.update(max_regret={o: r4(v) for o, v in reg.items()}, tie_zone=zone, tie=len(zone) > 1)
        rec['selected'] = sel
        # reported diagnostics, never conditions: delta, its 95% two-level interval, view signs, panel signs, within-reference
        s_pt, s_dr, s_pv, s_wv = tb[dec][sel]; rec['vs_selected'] = {}
        for o in el:
            if o == sel: continue
            o_pt, o_dr, o_pv, _ = tb[dec][o]; d = (s_dr - o_dr)[np.isfinite(s_dr - o_dr)]
            rec['vs_selected'][o] = {'delta': r4(s_pt - o_pt), 'ci95': [r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))] if len(d) else None,
                                               'views_positive': int(sum(s_pv[v] > o_pv[v] for v in VIEWS)),
                                               'panels_positive': int(sum(tb[p][sel][0] > tb[p][o][0] for p in panels)), 'delta_ge_0.005': bool(s_pt - o_pt >= 0.005)}
        rec['tau_bar_by_view'] = {o: {v: r4(tb[dec][o][2][v]) for v in VIEWS} for o in el}
        rec['within_ref'] = {o: {v: r4(tb[dec][o][3][v]) for v in ('imp', 'fnd')} for o in el}
        return rec


# ------------------------------------------------------------------------------------------------------- inputs
TARGETS = []
AVAIL = set()


def load_items(path):
    """Rows {pair_uid, view, cluster, y: {DECLARED target: value}}; a null or non-numeric target is left out (missing)."""
    rows = []
    for l in open(path):
        r = json.loads(l); tg = r.get('targets') or r
        v = str(r.get('view') or r.get('dataset') or ''); v = v[6:] if v.startswith('rmdev_') else v
        if v not in VIEWS: refuse('view')
        rows.append({'pair_uid': r.get('pair_uid') or r['id'], 'view': v, 'cluster': str(r['cluster']),
                     'y': {t: float(tg[t]) for t in sorted(DECLARED) if isinstance(tg.get(t), (int, float)) and not isinstance(tg.get(t), bool)}})
    if len({r['pair_uid'] for r in rows}) != len(rows): refuse('duplicate_pair')
    return rows


def load_k(path):
    """K truth: the floors use every pair not flagged reported_only (the device pairs D1/D0); null pairs have n_errors 0."""
    rows = sorted((json.loads(l) for l in open(path)), key=lambda r: r['pair_uid'])
    op = [str(r.get('op') or '') for r in rows]; n = np.array([float(r['n_errors']) for r in rows])
    dev = np.array([bool(r.get('reported_only')) or o.startswith(('D1_', 'D0_')) for r, o in zip(rows, op)]); null = (n == 0) & ~dev
    return [r['pair_uid'] for r in rows], {'n': n, 'null': null, 'floor': ~dev, 'single': ~dev & ~null & (n == 1),
                                            'e7': np.array([o.startswith('E7') for o in op]), 'c2same': np.array([o.replace('_', '').lower().startswith('c2same') for o in op]),
                                            'd1': np.array([o.startswith('D1_') for o in op]), 'd0': np.array([o.startswith('D0_') for o in op])}


def counts_file(path, ids, ev=False):
    """27B ENUM run 1 (number of discrepancies) or the untuned 4B DIRECT expected count (first-token digit probabilities,
    as e_eval.py direct_ev); missing or unparseable -> 0."""
    out, keep = {}, set(ids)
    for l in open(path):
        r = json.loads(l); g = (r.get('gens') or [None])[0]
        if r['pair_uid'] not in keep or not g: continue
        if ev:
            ps = {}
            for tok, lp in g.get('first_token_top') or []:
                t = (tok or '').strip()
                if t in DIG: ps[DIG[t]] = ps.get(DIG[t], 0.0) + math.exp(lp)
            z = sum(ps.values()); out[r['pair_uid']] = sum(d * p for d, p in ps.items()) / z if z > 0 else SP.direct_count(g['text'])
        else:
            e = SP.enumerate_items(g['text']); out[r['pair_uid']] = e['n_items'] if e else None
    return np.array([float(out.get(k) or 0.0) for k in ids])


def input_hashes(items_path, k_path, health_path):
    """sha256 of the items, the K truth and the health file (recorded in the output), and which targets the items are:
    'R1x' once the extension targets exist (r_targets.py --parts main,ext), else 'R3b' (the main targets)."""
    sh = {'items': safeio.sha256_file(items_path), 'k_truth': safeio.sha256_file(k_path), 'health': safeio.sha256_file(health_path)}
    sh['targets_line'] = 'R1x' if os.path.exists(f'{RES}/R1x_targets.json') else 'R3b'
    return sh


def official_files():
    """The membership file of every set of the test registry (r_registry; 'private/...' read under the private root)."""
    import r_registry as RR
    rel = lambda p: os.path.join(PRIV, p[len('private/'):]) if p.startswith('private/') else RR.wpath(p)
    return sorted({rel(RR.get(s)['membership']['file']) for s in RR.sets()})


def official_pairs(paths):
    """pair_uids of every official set (each membership file must exist)."""
    out = set()
    for p in paths:
        if not os.path.exists(p): refuse('no_official_membership')
        out |= {json.loads(l)['pair_uid'] for l in open(p) if l.strip()}
    return out


def main():
    global TARGETS, AVAIL
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', default=f'{PRIV}/JUN2/mdev/rmdev_items.jsonl'); ap.add_argument('--k', default=f'{PRIV}/JUN2/mdev/k_truth.jsonl')
    ap.add_argument('--raw-dir', default=f'{PRIV}/JUN2/raw'); ap.add_argument('--health', default=f'{RES}/R2b_health.json')
    ap.add_argument('--manifests', default=','.join(f'{PRIV}/JUN2/manifests/{m}.jsonl' for m in ('rmdev', 'rmdevx', 'rmdevk')),
                    help='JL2 manifests (n_ref_sent, n_cand_sent); missing files are skipped, every scored pair must be in one')
    ap.add_argument('--official', help='membership files of the official sets, comma-separated (default: every set of the test registry); all must exist')
    ap.add_argument('--q27', default=f'{PRIV}/JUN2/mdev/raw/q27.enum.run1.jsonl'); ap.add_argument('--q4b', default=f'{PRIV}/JUN2/mdev/raw/q4b.direct.jsonl')
    ap.add_argument('--B', type=int, default=10000); a = ap.parse_args()
    safeio.require_private_runner()
    items = load_items(a.items); k_ids, kt = load_k(a.k)
    official = official_pairs([p for p in a.official.split(',') if p] if a.official else official_files())
    if official & ({r['pair_uid'] for r in items} | set(k_ids)): refuse('official_pair')
    sh = input_hashes(a.items, a.k, a.health)
    TARGETS = sorted({t for r in items for t in r['y']})
    E = Engine(items, k_ids, a.B); AVAIL = {t for t in TARGETS if E.available(t)}
    dropped_panels = [p for p in BASE_PANELS if p not in AVAIL]
    if any(p not in OPTIONAL_PANELS for p in dropped_panels) or Y_ENUM not in AVAIL: refuse('panel_missing')
    ns = RHL.nsent([p for p in a.manifests.split(',') if p and os.path.exists(p)])
    if any(k not in ns for k in E.ids): refuse('manifest_missing_pairs')
    S = Systems(E, ns, a.raw_dir)
    health = json.load(open(a.health)); seeds, dropped = {}, []
    for f, d in health['families'].items():
        for tag in d['passing']:
            if S.run_ok(tag): seeds.setdefault(f, []).append(int(tag.rsplit('_s', 1)[1]))
            else: dropped.append(tag)
    seeds = {f: sorted(s) for f, s in seeds.items()}
    X = Selector(E, S, seeds, kt); out = {'decisions': {}}; D = out['decisions']
    out['panels_dropped'] = dropped_panels; out['official_pairs_checked'] = len(official); out['code_declared_files'] = None
    # D1 trace gold (trace alone, P1)
    D['D1'] = X.decide('D1', [(g, ('trace', GOLD_FAMILY[g], 'P1'), None) for g in ORDER['D1'] if seeds.get(GOLD_FAMILY[g])], [(Y_ENUM, 'level')])
    if 'selected' not in D['D1']: return stop(out, 'D1')
    T = D['D1']['selected']; tf = GOLD_FAMILY[T]
    # D2 policy (the same trace generations re-scored)
    D['D2'] = X.decide('D2', [(p, ('trace', tf, p), None) for p in ORDER['D2']], [(Y_ENUM, 'level')])
    if 'selected' not in D['D2']: return stop(out, 'D2')
    P = D['D2']['selected']; df = D1_FAMILY.get(T)
    # D3 system (w = 0.5)
    opts = [('trace_only', ('trace', tf, P), None)]
    if df and seeds.get(df): opts.append(('d1', ('fused', df, df, P, 0.5), None))
    if seeds.get('rl1'): opts.append(('two_adapters', ('fused', tf, 'rl1', P, 0.5), None))
    D['D3'] = X.decide('D3', opts)
    if 'selected' not in D['D3']: return stop(out, 'D3')
    arch = D['D3']['selected']; lf = 'rl1' if arch == 'two_adapters' else df if arch == 'd1' else None; L = 'e1'
    # D4 list scale (two adapters only, and only if the e2prime list scale (twice as many teacher lists) was trained)
    if arch == 'two_adapters' and seeds.get('rl2'):
        D['D4'] = X.decide('D4', [(e, ('fused', tf, LIST_FAMILY[e], P, 0.5), None) for e in ORDER['D4'] if seeds.get(LIST_FAMILY[e])],
                           [(y_oracle(ALIGNER[T], P), 'list')])
        if 'selected' not in D['D4']: return stop(out, 'D4')
        L = D['D4']['selected']; lf = LIST_FAMILY[L]
    else:
        D['D4'] = {'skipped': 'e2prime list scale (twice as many teacher lists) not trained' if arch == 'two_adapters' else 'needs two adapters'}
    # D5 fusion weight (d1 or two adapters)
    w = None
    if lf:
        tfam = df if arch == 'd1' else tf
        D['D5'] = X.decide('D5', [(o, ('fused', tfam, lf, P, float(o[1:])), None) for o in ORDER['D5']])
        if 'selected' not in D['D5']: return stop(out, 'D5')
        w = float(D['D5']['selected'][1:]); final = ('fused', tfam, lf, P, w)
    else:
        D['D5'] = {'skipped': 'trace only'}; final = ('trace', tf, P)
    # D6 seed combination of the frozen configuration
    pins = X.combos(final); name = lambda c: ':'.join(RHL.tag_of(f, s) for f, s in zip(families(final), c))
    D['D6'] = X.decide('D6', [(name(c), final, c) for c in pins])
    if 'selected' not in D['D6']: return stop(out, 'D6')
    pin = pins[[name(c) for c in pins].index(D['D6']['selected'])]
    runs = sorted({RHL.tag_of(f, s) for f, s in zip(families(final), pin)})
    out['selected'] = {'trace_gold': T, 'policy': P, 'policy_sig': P + 'sig', 'system': arch, 'list_scale': L if lf else None,
                       'w': w, 'runs': runs, 'trace_family': families(final)[0], 'list_family': lf, 'fusion': FUSION if lf else None,
                       'checkpoint': 'end of the declared one-epoch cosine schedule (fixed a priori)'}
    out['derived'] = derive(X, E, S, final, pin, a)
    out.update(config={'B': a.B, 'seed': SEED, 'alpha': ALPHA, 'tie_zone': TIE, 'floors': FLOORS, 'views': list(VIEWS),
                       'panels_available': sorted(AVAIL), 'panels_base': list(BASE_PANELS), 'decisive': DECISIVE, 'order': ORDER,
                       'missing_output_rule': FUSION, 'interval': 'two-sided percentile, lower end at 100*alpha/|P_k|/2'},
               inputs={'items_sha256': sh['items'], 'k_truth_sha256': sh['k_truth'], 'health_sha256': sh['health'],
                       'targets_line': sh['targets_line'], 'pairs': {v: int(len(E.idx[v])) for v in VIEWS},
                       'references': {v: int(E.K[v]) for v in VIEWS}, 'k_pairs': len(k_ids)},
               runs={'seeds': seeds, 'dropped_by_parse_floor': dropped, 'parse': S.parse})
    finish(out, a)


def derive(X, E, S, final, pin, a):
    """delta_NI (y_noenum) and the two-list / two-trace controls (best seed pair by tau_bar, y_panel)."""
    d, ids = {}, S.item_ids
    if os.path.exists(a.q27) and os.path.exists(a.q4b):
        pad = lambda x: np.concatenate([x, np.zeros(len(E.kslice))])
        q27, q4b = pad(counts_file(a.q27, ids)), pad(counts_file(a.q4b, ids, ev=True))
        tb = {n: float(np.mean([E.tau((n, ''), x, v, 'y_noenum', False)[0] for v in VIEWS])) for n, x in (('q27', q27), ('q4b', q4b))}
        M = tb['q27'] - tb['q4b']; d.update(M=r4(M), delta_ni=r4(min(0.03, 0.5 * M)), cap_binds=bool(0.5 * M >= 0.03),
                                            m_nonpositive=bool(M <= 0), tau_bar_q27_enum_run1=r4(tb['q27']), tau_bar_q4b_direct_ev=r4(tb['q4b']))
    else:
        d['delta_ni'] = None; d['delta_ni_status'] = 'inputs missing'
    fs = families(final); tfam = fs[0]                      # the frozen trace family, or d1's trace head
    lfam = fs[-1] if final[0] == 'fused' else 'rl1' if X.seeds.get('rl1') else None
    P = final[2] if final[0] == 'trace' else final[3]
    for nm, fam, spec in (('two_trace_control', tfam, lambda f: ('trace', f, P)), ('two_list_control', lfam, lambda f: ('list', f))):
        if not fam or len(X.seeds.get(fam, [])) < 2: d[nm] = None; continue
        best = None
        for s1, s2 in itertools.combinations(X.seeds[fam], 2):
            x = (S.x(spec(fam), (s1,)) + S.x(spec(fam), (s2,))) / 2
            t = float(np.mean([E.tau((nm, s1, s2), x, v, 'y_panel', False)[0] for v in VIEWS]))
            if best is None or t > best[0] + 1e-12: best = (t, [RHL.tag_of(fam, s1), RHL.tag_of(fam, s2)])
        d[nm] = {'runs': best[1], 'tau_bar_y_panel': r4(best[0]), 'descriptive_only': final[0] == 'trace' and nm == 'two_list_control'}
    return d


def stop(out, k):
    """No option passed the floors at k: the readout is still written (with 'stopped')."""
    out['stopped'] = f'no option passed the eligibility floors at {k}'
    safeio.write_agg(f'{RES}/R_SELECT_v1.json', out)
    safeio.agg(step='R4', task=k, status='stopped_no_eligible_option'); sys.exit(66)


def finish(out, a):
    """Writes R_SELECT_v1.json and prints the decisions as AGG lines."""
    safeio.write_agg(f'{RES}/R_SELECT_v1.json', out)
    sel, D = out['selected'], out['decisions']
    for k, d in D.items():
        safeio.agg(step='R4', task=k, status='skipped' if 'skipped' in d else 'selected', variant=d.get('selected', 'none'),
                  eligible=len(d.get('eligible', [])), robust=len(d.get('robust_set', [])), tie=int(bool(d.get('tie'))),
                  fallback=int(bool(d.get('fallback'))), tau=d['tau_bar'][d['decisive_target']][d['selected']] if 'selected' in d else -9)
    safeio.agg(step='R4', task='summary', status='written', runs=len(sel['runs']), panels_dropped=len(out['panels_dropped']),
              delta_ni=RHL.num(out['derived'].get('delta_ni')))


if __name__ == '__main__':
    main()
