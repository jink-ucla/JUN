#!/usr/bin/env python3
"""JUN2 tested comparisons (CPU, private; after the x_test.py readout). Reads the declaration SPEC
(default configs/spec_w05.json: family, targets, headline) and the tau-b draws x_test.py stored for the primary
targets (private/JUN2/test/<tag>_draws.npz), and tests the declared family at familywise alpha (default 0.05).
  primary H_k      d = mean over the sets of the per-set paired differences tau(headline) - tau(member). Draws are shared
                   across systems within a set and independent across sets: each set's B draws are paired across sets
                   through an independent permutation seeded by (pair_seed, the set's position in family.sets).
                   H5 (type loo5) stays on ReXVal: p_sup of k_loo5.py's leave-one-reader-out file.
  per-set H_k_SET  the same difference on one set; gatekept (tested only after H_k is rejected)
  classes          intersection-union inside a hypothesis's declared members (Berger 1982): p = max over members; a member
                   may be left out on a set (exclude {set: [names]}, e.g. RadCliQ on ReXVal); its mean runs over its sets
  p-values         sup: share of draws d* <= 0; ni: share of draws d* <= -delta_ni (B = 10,000: p = 0 means < 0.0001)
  multiplicity     sequentially rejective graphical procedure (Bretz, Maurer, Brannath and Posch 2009, Algorithm 1).
                   graph {builder: holm_gatekeeper[, child_share c, child_recycle r, primary_weights]}: Holm among the
                   primaries; a rejected primary passes 1 - c of its weight to the other primaries and c to its per-set
                   children; a child passes 1 - r to its siblings and r to the other primaries; children start at weight
                   0, so H_k_SET is tested only after H_k (c = 0 gives exact Holm and no per-set test). Default, the
                   declared graph DECISION5 (also when the declaration has no graph): equal initial weights over the primaries, c = r =
                   0.5 (half of a rejected primary's weight to its per-set children, equally, half to the other primaries,
                   equally), the standard Bretz et al. update for the rest. Or an explicit graph {nodes, weights,
                   transitions}.
  NI               for every NI comparison: the one-sided 95% lower bound (the (floor(0.05 B) + 1)-th smallest draw) and
                   the smallest margin at which NI holds at one-sided 0.05 (NI holds for every margin above it), and at
                   the hypothesis's final local level in the graph.
Writes results/JUN2/HOLM_<tag>.json; prints one line per hypothesis (primaries last). The draws stay under
$JUN_WORK/private/JUN2/test. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  k_holm2.py [--spec configs/spec_w05.json] [--tag TAG] [--declared N]   (--declared: recorded as declared_line only)"""
import os, sys, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio  # noqa: E402
WORK = _paths.WORK
EPS = 1e-12


def graph_test(p, w, G, alpha=0.05):
    """Bretz et al. 2009, Algorithm 1: reject H_j if p_j <= w_j alpha (w_j > 0), pass w_j on along the edges, update the
    edges, repeat. The rejected set does not depend on the order of rejection. Returns (rejected, level, order): level
    is alpha x the weight at rejection (rejected) or at the end (not rejected)."""
    p = np.asarray(p, float); w = np.array(w, float); G = np.array(G, float); m = len(p)
    live, rej, order = np.ones(m, bool), np.zeros(m, bool), []
    while True:
        cand = [j for j in np.flatnonzero(live) if w[j] > EPS and p[j] <= w[j] * alpha * (1 + 1e-9)]
        if not cand: break
        j = min(cand, key=lambda i: (p[i] / (w[i] * alpha), i))
        rej[j] = True; live[j] = False; order.append(int(j))
        lv = np.flatnonzero(live); wj = w[j]; w2 = w.copy(); G2 = np.zeros_like(G)
        w2[lv] = w[lv] + wj * G[j, lv]
        for l in lv:
            den = 1.0 - G[l, j] * G[j, l]
            for k in lv:
                if k != l: G2[l, k] = (G[l, k] + G[l, j] * G[j, k]) / den if den > EPS else 0.0
        w2[j] = wj; w, G = w2, G2
    return rej, w * alpha, order


DECISION5 = {'builder': 'holm_gatekeeper', 'child_share': 0.5, 'child_recycle': 0.5}   # the declared graph of the sequentially
                                                                                         # rejective procedure (Bretz et al. 2009)


def holm_gatekeeper(primaries, children, c=0.5, r=0.5, weights=None):
    """(nodes, weights, transitions) of the gatekeeping graph described in the module docstring (defaults: DECISION5)."""
    nodes = list(primaries) + [x for h in primaries for x in children.get(h, [])]
    ix = {x: i for i, x in enumerate(nodes)}; m = len(primaries); N = len(nodes)
    w = np.zeros(N); w[:m] = np.asarray(weights, float) if weights is not None else 1.0 / m
    G = np.zeros((N, N))
    for h in primaries:
        ch, oth = children.get(h, []), [q for q in primaries if q != h]
        cs = (c if oth else 1.0) if ch else 0.0
        for q in oth: G[ix[h], ix[q]] = (1.0 - cs) / len(oth)
        for x in ch: G[ix[h], ix[x]] = cs / len(ch)
        for x in ch:
            sib = [y for y in ch if y != x]; rs = (r if sib else 1.0) if oth else 0.0
            for y in sib: G[ix[x], ix[y]] = (1.0 - rs) / len(sib)
            for q in oth: G[ix[x], ix[q]] = rs / len(oth)
    return nodes, w, G


def build_graph(g, primaries, children):
    """Graph from the declaration: a builder with its parameters, or explicit nodes/weights/transitions (validated)."""
    if g.get('builder') == 'holm_gatekeeper':
        nodes, w, G = holm_gatekeeper(primaries, children, float(g.get('child_share', 0.5)), float(g.get('child_recycle', 0.5)), g.get('primary_weights'))
    else:
        nodes, w, G = list(g['nodes']), np.asarray(g['weights'], float), np.asarray(g['transitions'], float)
    want = set(primaries) | {x for v in children.values() for x in v}
    assert set(nodes) == want and len(nodes) == len(want), 'graph nodes differ from the declared hypotheses'
    assert w.shape == (len(nodes),) and G.shape == (len(nodes), len(nodes)), 'graph shapes'
    assert (w >= 0).all() and w.sum() <= 1 + 1e-9, 'weights must be >= 0 and sum to at most 1'
    assert (G >= 0).all() and np.allclose(np.diag(G), 0) and (G.sum(axis=1) <= 1 + 1e-9).all(), 'transitions: >= 0, zero diagonal, rows <= 1'
    return nodes, w, G


_PERM = {}


def pair_perm(B, seed, i):
    if (B, seed, i) not in _PERM: _PERM[(B, seed, i)] = np.random.default_rng([seed, i]).permutation(B)
    return _PERM[(B, seed, i)]


def pair_mean(ds, idx, seed):
    """Mean over sets of per-set draws: draw b of set position i is draw pair_perm(i)[b] of that set, so the sets'
    bootstraps are independent (every set's weights come from the same bootstrap seed) and every system and hypothesis
    shares one pairing."""
    return sum(d[pair_perm(len(d), seed, i)] for d, i in zip(ds, idx)) / len(ds)


def finite(d):
    d = np.asarray(d, float); return d[np.isfinite(d)]


def pval(d, margin=0.0):
    f = finite(d); return float(np.mean(f <= -margin)) if len(f) else 1.0


def ni_margin(d, level):
    """Smallest margin delta such that NI holds at one-sided level `level` for every margin above it: NI at delta holds
    iff #{d* <= -delta} <= floor(level n), i.e. delta > -(the floor(level n) + 1-th smallest draw). None at level 0."""
    f = np.sort(finite(d)); k = int(math.floor(level * len(f) + 1e-9))
    return None if level <= 0 or k >= len(f) else float(-f[k])


def ci(d):
    f = finite(d); return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))] if len(f) else [None, None]


def evaluate(fam, est, draws, headline, h5=None):
    """est[set][system]: observed tau-b; draws[set][system]: B tau-b draws (primary target, shared within a set).
    headline: its key in est/draws, or {member: key, '*': default key} when members are scored against their own targets
    (the headline then enters each difference on the member's target).
    h5: {hypothesis id: (p, estimate, ci95)} for loo5 hypotheses. Returns the result dict of the whole family."""
    sets, alpha, ps = list(fam['sets']), float(fam.get('alpha', 0.05)), int(fam.get('pair_seed', 20261003))
    hk = (lambda c: headline) if isinstance(headline, str) else (lambda c: headline.get(c, headline['*']))
    dni = fam.get('delta_ni'); prim, kids, P, H = [], {}, {}, {}
    for h in fam['hypotheses']:
        hid, typ = h['id'], h['type']; prim.append(hid); kids[hid] = []
        if typ == 'loo5':
            pv, e, c = (h5 or {}).get(hid, (1.0, None, [None, None]))
            P[hid] = float(pv); H[hid] = {'type': 'loo5', 'set': h.get('set', 'rexval200'), 'p': float(pv), 'estimate': e, 'ci95': c}
            continue
        assert typ in ('sup', 'ni') and (typ == 'sup' or dni is not None), f'{hid}: type sup|ni; ni needs delta_ni'
        margin = float(dni) if typ == 'ni' else 0.0; excl = h.get('exclude', {})
        ms = {c: [i for i, s in enumerate(sets) if c not in excl.get(s, [])] for c in h['members']}
        d = {(i, c): draws[sets[i]][hk(c)] - draws[sets[i]][c] for c, ii in ms.items() for i in ii}
        e = {(i, c): est[sets[i]][hk(c)] - est[sets[i]][c] for c, ii in ms.items() for i in ii}

        def member(dd, ee):
            r = {'estimate': ee, 'ci95': ci(dd), 'p': pval(dd, margin)}
            if typ == 'ni':
                m5 = ni_margin(dd, 0.05); r.update(lb95=None if m5 is None else -m5, delta_min=m5)
            return r, dd
        mem = {c: member(pair_mean([d[(i, c)] for i in ii], ii, ps), float(np.mean([e[(i, c)] for i in ii]))) for c, ii in ms.items()}
        H[hid] = {'type': typ, 'members': {c: dict(v[0], sets=len(ms[c])) for c, v in mem.items()}, '_d': {c: v[1] for c, v in mem.items()}}
        for i, s in enumerate(sets):
            mm = [c for c, ii in ms.items() if i in ii]
            if not mm: continue
            kid = f'{hid}_{s}'; kids[hid].append(kid)
            sub = {c: member(d[(i, c)], e[(i, c)]) for c in mm}
            H[kid] = {'type': typ, 'parent': hid, 'set': s, 'members': {c: v[0] for c, v in sub.items()}, '_d': {c: v[1] for c, v in sub.items()}}
    for x, r in H.items():
        if 'members' not in r: continue
        b = max(r['members'], key=lambda c: (r['members'][c]['p'], c))
        r.update(p=r['members'][b]['p'], binding=b, estimate=r['members'][b]['estimate'])
        if r['type'] == 'ni':
            dm = [v['delta_min'] for v in r['members'].values()]
            r['delta_min'] = None if None in dm else max(dm)
        P[x] = r['p']
    nodes, w, G = build_graph(fam.get('graph') or DECISION5, prim, kids)
    rej, lev, order = graph_test([P[x] for x in nodes], w, G, alpha)
    for i, x in enumerate(nodes):
        r = H[x]; r.update(rejected=bool(rej[i]), level=float(lev[i]), order=order.index(i) + 1 if rej[i] else None,
                           p_text='<0.0001' if r['p'] == 0 else f"{r['p']:.4f}")
        dd = r.pop('_d', None)
        if r['type'] == 'ni':
            loc = [ni_margin(v, float(lev[i])) for v in dd.values()]
            r['delta_min_local'] = None if any(v is None for v in loc) else max(loc)
    return {'alpha': alpha, 'delta_ni': dni, 'sets': sets, 'headline': headline, 'pair_seed': ps,
            'graph': {'spec': fam.get('graph') or DECISION5, 'nodes': nodes, 'weights': [float(x) for x in w], 'transitions': [[float(x) for x in row] for row in G]},
            'hypotheses': H, 'rejected': [x for i, x in enumerate(nodes) if rej[i]], 'not_rejected': [x for i, x in enumerate(nodes) if not rej[i]]}


def h5_from(fam):
    """loo5 hypotheses: (p_sup, estimate, ci95) of the headline from k_loo5.py's aggregate file."""
    out = {}
    for h in fam['hypotheses']:
        if h['type'] != 'loo5': continue
        r = json.load(open(os.path.join(WORK, h['file'])))['systems'][h['system']][h.get('key', 'total_pooled')]
        out[h['id']] = (r['p_sup'], r['metric_minus_radiologist']['estimate'], r['metric_minus_radiologist']['ci95'])
    return out


def refuse(why):
    safeio.agg(step='holm2', status='refused', check=why); raise SystemExit(f'k_holm2 refused: {why}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--spec', default=_paths.SPEC)
    ap.add_argument('--declared', type=int, help='recorded as declared_line only'); ap.add_argument('--tag')
    a = ap.parse_args()
    safeio.require_private_runner()
    n = a.declared
    spec = json.load(open(a.spec if os.path.isabs(a.spec) else os.path.join(_paths.REPO if a.spec.startswith('configs/') else WORK, a.spec)))
    fam, tag, hl = spec['family'], a.tag or spec.get('tag', 'TEST'), spec['headline']
    z = np.load(f'{WORK}/private/JUN2/test/{tag}_draws.npz')
    need = {hl} | {c for h in fam['hypotheses'] for c in h.get('members', [])}
    est, draws = {}, {}
    for s in fam['sets']:
        t = spec['targets'][s]['primary']; est[s], draws[s] = {}, {}
        for c in need:
            if f'tau|{s}|{t}|pooled|{c}' not in z.files: refuse('member_without_primary_draws')     # members are native readouts
            est[s][c] = float(z[f'est|{s}|{t}|pooled|{c}']); draws[s][c] = z[f'tau|{s}|{t}|pooled|{c}']
    res = evaluate(fam, est, draws, hl, h5_from(fam)); res.update(tag=tag, declared_line=n)
    safeio.write_agg(f'{WORK}/results/JUN2/HOLM_{tag}.json', res)
    for x in res['graph']['nodes'][::-1]:
        r = res['hypotheses'][x]
        safeio.agg(step='holm2', task=tag, estimand=x, p=r['p'], level=round(r['level'], 6), rejected=int(r['rejected']),
                  est=round(r['estimate'], 4) if r.get('estimate') is not None else -9)
    safeio.agg(step='holm2', task=tag, rejected=len(res['rejected']), tested=len(res['graph']['nodes']))


if __name__ == '__main__':
    main()
