#!/usr/bin/env python3
"""ReEvalMed post hoc readout (CPU, private; numbers only). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Systems: results/JUN2/REEVALMED_declared.json (p_reevalmed_declare.py): kind, option and no_error as declared for the test
readout, so every score is oriented higher = more errors; a pair a system did not score takes its no_error value, and its
coverage is reported. Sets: private/JUN2/reevalmed/{manifest,labels,exposure}.jsonl (p_reevalmed_prep.py).
  --coverage   label-free progress check: pairs scored per system; reads no label
  --readout    the single readout (write-once: an existing result refuses); refuses unless every system scored at least one
               pair (--allow-missing reports the others as missing instead)
Measures (descriptive; no hypothesis test; outside the tested comparisons), on the 400 main pairs (aspect not
'Calibration'; significant = significance >= 10, ReEvalMed's binary split):
  auroc        P(score of a significant pair > score of an insignificant pair) + ties / 2: the probability that the system
               penalizes a clinically significant error more than a clinically insignificant variation; 95% CI from a
               cluster bootstrap over GT passages (B 10000, seed 20261105); also on the clean subset (pairs whose GT passage
               is not in JUN's pool or training data), and per aspect and per error type (point estimates)
  disc, rob    ReEvalMed's Discriminative and Robustness scores (Li et al. 2025): the mean native score on significant /
               insignificant pairs, for similarity metrics in [0, 1] (runner 'inv:' readouts: native = 1 - oriented), with
               CIs; mean_sig, mean_insig: the mean oriented score for every system (error counts for count systems)
  on the 20 calibration pairs: group = significance // 4 (ReEvalMed's severity groups 0-4); group means of the oriented
  score; Kendall tau_b of group with the score; steps = how many of the 4 consecutive group means increase.
Writes results/JUN2/REEVALMED_results.json (safeio.write_agg). Per-aspect and per-error-type AUROCs are keyed by index (a00.. over
the sorted aspect names, e00.. over the sorted error types), because the public leak check refuses free-text keys; the index-to-name
map goes to private/JUN2/reevalmed/readout_keys.jsonl. Paths are relative to $JUN_WORK."""
import os, sys, re, json, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import numpy as np  # noqa: E402
B_DEFAULT, SEED = 10000, 20261105


def auroc_matrix(x, y, groups):
    """(cluster keys, K, npos, nneg): K[a, b] = sum over significant pairs of cluster a and insignificant pairs of cluster
    b of 1[x_i > x_j] + 0.5 * 1[x_i = x_j]; the bootstrap AUROC of weights w is w K w / ((w npos)(w nneg))."""
    keys = sorted(set(groups)); ix = {k: i for i, k in enumerate(keys)}; c = np.array([ix[g] for g in groups])
    x = np.asarray(x, float); y = np.asarray(y, bool)
    P, N = np.where(y)[0], np.where(~y)[0]
    s = (x[P][:, None] > x[N][None, :]) + 0.5 * (x[P][:, None] == x[N][None, :])
    A = np.zeros((len(keys), len(P))); A[c[P], np.arange(len(P))] = 1
    Bm = np.zeros((len(N), len(keys))); Bm[np.arange(len(N)), c[N]] = 1
    K = A @ s @ Bm
    return keys, K, A.sum(axis=1), Bm.sum(axis=0)


def auroc_boot(x, y, groups, W):
    keys, K, npos, nneg = auroc_matrix(x, y, groups)
    obs = float(K.sum() / (npos.sum() * nneg.sum()))
    draws = np.einsum('bi,ij,bj->b', W, K, W) / ((W @ npos) * (W @ nneg))
    f = draws[np.isfinite(draws)]
    return {'auroc': round(obs, 4), 'ci95': [round(float(v), 4) for v in np.percentile(f, [2.5, 97.5])] if len(f) else [None, None]}


def mean_boot(v, groups, W):
    keys = sorted(set(groups)); ix = {k: i for i, k in enumerate(keys)}; v = np.asarray(v, float)
    M = np.zeros((len(v), len(keys))); M[np.arange(len(v)), [ix[g] for g in groups]] = 1
    d = (W @ (M.T @ v)) / (W @ M.sum(axis=0)); f = d[np.isfinite(d)]
    return {'mean': round(float(v.mean()), 4), 'ci95': [round(float(q), 4) for q in np.percentile(f, [2.5, 97.5])] if len(f) else [None, None]}


def main():
    import safeio, e_eval as E, x_test as X
    from cluster_bootstrap import weights_for
    from scipy.stats import kendalltau
    safeio.require_private_runner()
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--coverage', action='store_true'); g.add_argument('--readout', action='store_true')
    ap.add_argument('--allow-missing', action='store_true'); ap.add_argument('--B', type=int, default=B_DEFAULT)
    a = ap.parse_args()
    R = f'{WORK}/results/JUN2'; P = f'{WORK}/private/JUN2/reevalmed'; OUTF = f'{R}/REEVALMED_results.json'

    def need(ok, why):
        if not ok:
            safeio.agg(step='reevalmed_score', status='refused', check=why); raise SystemExit(f'p_reevalmed_score refused: {why}')
    dec = json.load(open(f'{R}/REEVALMED_declared.json')); sysd = dec['systems']
    man = [json.loads(l) for l in open(f'{P}/manifest.jsonl')]; ids = [r['pair_uid'] for r in man]
    tm = [f'{WORK}/private/JUN2/manifests/rtest_reevalmed.jsonl']; ns = E.nsent(tm); E.TEXTS = tm
    S = {}
    for s, d in sysd.items():
        try: sc, _ = E.system_scores(d['kind'], X.resolve(d['kind'], d['path']), d['option'], ns)
        except (OSError, ValueError, KeyError): sc = {}
        S[s] = sc
    cov = {s: sum(S[s].get(k) is not None for k in ids) for s in sysd}
    if a.coverage:
        done = sum(v > 0 for v in cov.values())
        safeio.agg(step='reevalmed_score', task='coverage', systems=len(sysd), with_outputs=done, full=sum(v == len(ids) for v in cov.values()),
                  jun=cov.get('jun', 0), pairs=len(ids))
        return
    # ------------------------------------------------------------------------------------------------- the readout
    need(not os.path.exists(OUTF), 'single_readout_done')
    missing = sorted(s for s, v in cov.items() if v == 0)
    need(not missing or a.allow_missing, 'systems_without_outputs')
    lab = {r['pair_uid']: r for r in map(json.loads, open(f'{P}/labels.jsonl'))}
    exp = {r['pair_uid']: r['exposed'] for r in map(json.loads, open(f'{P}/exposure.jsonl'))}
    clu = {r['pair_uid']: r['cluster'] for r in man}
    main_ids = [k for k in ids if lab[k]['aspect'] != 'Calibration']; cal = [k for k in ids if lab[k]['aspect'] == 'Calibration']
    clean = [k for k in main_ids if not exp[k]]
    y = np.array([lab[k]['significance'] >= 10 for k in main_ids]); yc = np.array([lab[k]['significance'] >= 10 for k in clean])
    gm = [clu[k] for k in main_ids]; gc = [clu[k] for k in clean]
    W, Wc = weights_for(gm, a.B, SEED), weights_for(gc, a.B, SEED)
    sim = {s for s, d in sysd.items() if d['kind'] == 'runner' and str(d['option'] or '').startswith('inv:')}
    res = {'set': 'reevalmed', 'n_main': len(main_ids), 'n_significant': int(y.sum()), 'n_calibration': len(cal), 'n_clean': len(clean),
           'B': a.B, 'seed': SEED, 'missing_systems': missing, 'systems': {}}
    asp = sorted({lab[k]['aspect'] for k in main_ids}); ets = sorted({lab[k]['error_type'] for k in main_ids})
    for s, d in sysd.items():
        if s in missing: continue
        x = np.array([S[s][k] if S[s].get(k) is not None else d['no_error'] for k in main_ids], float)
        xc = np.array([S[s][k] if S[s].get(k) is not None else d['no_error'] for k in clean], float)
        r = {'group': d['group'], 'coverage': round(cov[s] / len(ids), 4), 'similarity': s in sim}
        r['all'] = auroc_boot(x, y, gm, W); r['clean'] = auroc_boot(xc, yc, gc, Wc)
        nat = (1.0 - x) if s in sim else x
        r['mean_sig'] = round(float(x[y].mean()), 4); r['mean_insig'] = round(float(x[~y].mean()), 4)
        if s in sim:
            r['disc'] = mean_boot(nat[y], [g_ for g_, t in zip(gm, y) if t], weights_for([g_ for g_, t in zip(gm, y) if t], a.B, SEED))
            r['rob'] = mean_boot(nat[~y], [g_ for g_, t in zip(gm, y) if not t], weights_for([g_ for g_, t in zip(gm, y) if not t], a.B, SEED))
        for nm, keys_, field in (('aspect', asp, 'aspect'), ('error_type', ets, 'error_type')):
            r[nm] = {}
            for i_, v in enumerate(keys_):
                m = np.array([lab[k][field] == v for k in main_ids])
                if y[m].any() and (~y[m]).any(): r[nm][f"{'a' if nm == 'aspect' else 'e'}{i_:02d}"] = auroc_boot(x[m], y[m], [g_ for g_, t in zip(gm, m) if t], np.ones((1, len(set(g_ for g_, t in zip(gm, m) if t)))))['auroc']
        xg = np.array([S[s][k] if S[s].get(k) is not None else d['no_error'] for k in cal], float); grp = np.array([lab[k]['significance'] // 4 for k in cal])
        means = [round(float(xg[grp == h].mean()), 4) if (grp == h).any() else None for h in range(5)]
        t_ = kendalltau(grp, xg).statistic if len(set(xg)) > 1 else float('nan')
        r['calibration'] = {'group_means': means, 'tau_b': None if not np.isfinite(t_) else round(float(t_), 4),
                            'steps_up': sum(1 for i in range(4) if means[i] is not None and means[i + 1] is not None and means[i + 1] > means[i])}
        res['systems'][s] = r
    res['aspect_keys'] = f'a00-a{len(asp) - 1:02d}: sorted aspect names, map kept privately'
    res['error_type_keys'] = f'e00-e{len(ets) - 1:02d}: sorted error types, map kept privately'
    safeio.write_private(f'{P}/readout_keys.jsonl', [{'kind': 'aspect', 'key': f'a{i_:02d}', 'name': v} for i_, v in enumerate(asp)]
                        + [{'kind': 'error_type', 'key': f'e{i_:02d}', 'name': v} for i_, v in enumerate(ets)])
    rank = sorted(res['systems'], key=lambda s: -res['systems'][s]['all']['auroc'])
    res['rank_all'] = {s: i + 1 for i, s in enumerate(rank)}
    safeio.write_agg(OUTF, res)
    j = res['systems'].get('jun', {}); js = res['systems'].get('jun_sig', {}); nz = lambda v: -9 if v is None else v
    safeio.agg(step='reevalmed_score', task='readout', systems=len(res['systems']), missing=len(missing), jun=nz((j.get('all') or {}).get('auroc')),
              jun_lo=nz(((j.get('all') or {}).get('ci95') or [None])[0]), jun_sig=nz((js.get('all') or {}).get('auroc')), rank=nz(res['rank_all'].get('jun')))


if __name__ == '__main__':
    main()
