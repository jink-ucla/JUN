#!/usr/bin/env python3
"""Two checks on JUN's weight w = 0.5, on the three benchmarks of the article (CPU, private; numbers only):
  1. the comparison with the teacher (H2 of k_holm2.py: non-inferiority, margin delta_ni of the settings file, on the mean tau-b of the
     benchmarks) over further sets of cluster-bootstrap draws: SETS sets of B draws, each with its own seed. The level that the graphical Holm
     procedure gives this comparison lies close to its p-value, so the result depends on the draws; online Appendix E.1 reports the range.
  2. tau-b of the score S = w T + (1 - w) L for w = 0, 0.25, 0.5, 0.75 and 1 on every benchmark, and the share of draws in which each weight has
     the highest mean.
tau-b and the draws are computed here independently of x_test.py (which uses one set of 10,000 draws, seed 20261003); the scores come from
x_test.score_all, from the settings file. A pair without a score takes 0, as in the readout.
  k_weight_draws.py [--spec configs/spec_w05.json] [--teacher q27_enum] [--sets 20] [-B 10000] [--out results/JUN2/w05_choice.json]
About a minute with 8 threads. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio, e_eval as E  # noqa: E402
safeio.require_private_runner()
WEIGHTS = (0, 0.25, 0.5, 0.75, 1)


def tau_b(x, y, W):
    """tau-b of x and y in every resample; W: copies of each pair (rows: resamples)."""
    A, B = (np.sign(v[:, None] - v[None, :]).astype(np.float32) for v in (x, y)); q = lambda M: ((W @ M) * W).sum(1)
    return q(A * B) / np.sqrt(q(np.abs(A)) * q(np.abs(B)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--spec', default=_paths.SPEC); ap.add_argument('--teacher', default='q27_enum')
    ap.add_argument('--sets', type=int, default=20); ap.add_argument('-B', type=int, default=10000); ap.add_argument('--out', default='results/JUN2/w05_choice.json')
    a = ap.parse_args()
    import x_test as X
    spec = X.load_spec(a.spec); hl = spec['headline']; names = (hl, 'jun_trace', 'jun_list', a.teacher); fam = spec['family']; margin = fam['delta_ni']
    w0 = float(spec['systems'][hl]['option'].partition(':')[2]); assert w0 in WEIGHTS and w0 < 1
    E.TEXTS = None; sc, _ = X.score_all(dict(spec, systems={s: spec['systems'][s] for s in names}), E.nsent(E.jl2_manifests('test')))
    items = [json.loads(l) for l in open(f"{_paths.WORK}/{spec['items']}") if l.strip()]; D, obs, n = {}, {}, 0
    for s in fam['sets']:
        I = [r for r in items if r['dataset'] == s]; cl = {c: i for i, c in enumerate(sorted({r['cluster'] for r in I}))}; c = np.array([cl[r['cluster']] for r in I])
        y = np.array([float(r[spec['targets'][s]['primary']]) for r in I]); S, T, L, Q = (X.complete(sc[v], [r['pair_uid'] for r in I], 0.0)[0] for v in names)
        assert np.allclose(w0 * T + (1 - w0) * L, S), 'the score is not w T + (1 - w) L on every pair (an unparsed list?)'
        V = {w: np.round(w * T + (1 - w) * L, 9) for w in WEIGHTS}; V['teacher'] = Q; D[s] = {k: [] for k in V}; n += len(I)
        for r in range(a.sets):
            W = np.random.default_rng(1000 + r * 17 + len(I)).multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=a.B).astype(np.float32)[:, c]
            for k in V:
                if k in (w0, 'teacher') or r < 2: D[s][k].append(tau_b(V[k], y, W))
        obs[s] = {k: float(tau_b(V[k], y, np.ones((1, len(I)), np.float32))[0]) for k in V}
    mean = lambda k, r: np.mean([D[s][k][r] for s in D], axis=0)
    d = [mean(w0, r) - mean('teacher', r) for r in range(a.sets)]; p = sorted(float((x <= -margin).mean()) for x in d); z = np.concatenate(d)
    best = np.concatenate([np.argmax(np.stack([mean(w, r) for w in WEIGHTS]), axis=0) for r in range(min(2, a.sets))])
    share = dict(zip(map(str, WEIGHTS), (float(x) for x in np.bincount(best, minlength=len(WEIGHTS)) / len(best))))
    out = {'teacher_noninferiority': {'sets': a.sets, 'B': a.B, 'margin': margin, 'p_by_set': p, 'p_all_draws': float((z <= -margin).mean()), 'lb95': float(np.quantile(z, .05)),
                                      'ci95': [float(x) for x in np.quantile(z, [.025, .975])]},
           'tau_by_weight': {str(w): {s: obs[s][w] for s in obs} for w in WEIGHTS}, 'share_of_draws_with_highest_mean': share}
    q = a.out if os.path.isabs(a.out) else os.path.join(_paths.WORK, a.out); os.makedirs(os.path.dirname(q), exist_ok=True); safeio.write_agg(q, out)
    safeio.agg(step='weight_draws', task='teacher', n=n, sets=a.sets, B=a.B, p_min=round(p[0], 4), p_max=round(p[-1], 4), p_all=round(out['teacher_noninferiority']['p_all_draws'], 4))
    for w in WEIGHTS: safeio.agg(step='weight_draws', task='weight', w=w, mean=round(float(np.mean([obs[s][w] for s in obs])), 4), best=round(share[str(w)], 3))


if __name__ == '__main__':
    main()
