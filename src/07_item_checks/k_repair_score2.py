#!/usr/bin/env python3
"""JUN2 repair test, scoring step (CPU, private; numbers only; part of the item-level checks, CC3). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
For every repair and control of k_repair_build2.py on MDEV (repair_mdev_meta.jsonl), the change in score (repaired minus
original) of the frozen JUN and of every count-producing system of configs/cc3_w05.json (kind, option and no_error as
declared for the test readout; CC3 paths, relative to $JUN_WORK). A causal, actionable explanation predicts that fixing the flagged item lowers the score, and that the
control (candidate sentence order reversed) changes nothing. An original, its repairs and its control are always scored by
one job (p_cc3_views.py keeps a repair group in one chunk). Per system, on its scope (every pair, or the subsample of whole
original groups; every full-scope system also on the subsample), under the declared missing-output rule (b3: a pair without
a score takes no_error) and over the repairs whose two scores exist (scored):
  repair_clean  primary: the clean repairs (k_repair_build2.py meta clean: no other trace item with a nonzero weight under
                the build's policy on a sentence the repair edits); share_lower (repaired score strictly below the
                original's, beyond a 1e-9 tolerance) and mean_change, each with a 95% CI from a cluster bootstrap over the
                MDEV references (meta cluster; B 10000, seed 20261105; percentile); mean_abs_change; jun_trace also
                share_exact_item_removed (the change within 0.25 of minus the repaired item's weight), only when its policy
                is the build's (CC3_repair_build.json policy), else null
  repair_clean_strict  reported, not primary: the strictly clean repairs (meta clean_strict: no other trace item at all,
                MATCH and zero-weight items included), the same statistics
  repair        secondary: every repair (clean or not), the same statistics
  control       share_unchanged (|change| <= 1e-9) and mean_change with CIs; mean_abs_change
  by_status     the clean repairs and all repairs by the status of the repaired item: n, share_lower, mean_change (point)
Per system also its coverage; placements and mixed_hardware (where the units of the original runs ran) are null here.
  --coverage   progress: repair-set pairs with outputs per system; writes nothing
  --readout    once (write-once results/JUN2/CC3_repair.json, tag CC3); refuses unless the repair files are those of
               CC3_views.json and every system has outputs on all of its pairs (--allow-missing: reported instead). The
               output records the sha256 of the declaration and of CC3_views.json. Another
               --tag is a sensitivity readout (CC3_repair_<tag>.json) and needs a --policy / --w that differs from JUN's
               declared P1:0.5. The last AGG line (task=summary) is quotable.
  k_repair_score2.py --coverage | --readout [--allow-missing] [--B 10000] [--tag NAME --policy P --w W]"""
import os, sys, json, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import numpy as np  # noqa: E402
import safeio, cc3lib as C3  # noqa: E402


def boot(v, clusters, W, keys):
    """Point estimate (mean of v) and the 95% percentile interval of the cluster-weighted means: draw b weighs cluster
    keys[j] by W[b, j] (cluster_bootstrap.weights_for; columns in sorted key order)."""
    ix = {k: j for j, k in enumerate(keys)}; c = np.array([ix[x] for x in clusters])
    sv, sn = np.bincount(c, weights=v, minlength=len(keys)), np.bincount(c, minlength=len(keys)).astype(float)
    d = (W @ sv) / (W @ sn); d = d[np.isfinite(d)]
    return {'est': round(float(np.mean(v)), 4), 'ci95': [round(float(q), 4) for q in np.percentile(d, [2.5, 97.5])] if len(d) else [None, None]}


def refuse(why):
    safeio.agg(step='cc3_repair', status='refused', check=why); raise SystemExit(f'k_repair_score2 refused: {why}')


def main():
    safeio.require_private_runner()
    import e_eval as E
    from cluster_bootstrap import weights_for
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--coverage', action='store_true'); g.add_argument('--readout', action='store_true')
    ap.add_argument('--allow-missing', action='store_true'); ap.add_argument('--B', type=int, default=C3.B)
    ap.add_argument('--tag', default='CC3'); ap.add_argument('--policy'); ap.add_argument('--w', type=float)
    a = ap.parse_args()
    dec, vw = C3.declared(), C3.views(); sysd = {s: dict(d) for s, d in dec['systems'].items()}; src = vw['sources'][C3.REPAIR]
    pol, w = C3.override(E, a, sysd, refuse)
    if src['sha256'] != C3.sha256_file(os.path.join(WORK, src['file'])) or src['meta_sha256'] != C3.sha256_file(os.path.join(WORK, src['meta'])):
        refuse('repair_files_changed')
    meta = {m['pair_uid']: m for m in C3.jl(os.path.join(WORK, src['meta']))}
    ids, set_of = C3.scope_ids()
    ns, texts, rtp = C3.manifests_view(); E.TEXTS = [rtp]
    S, P, info, missing, incomplete = C3.score_systems(E, sysd, ids, set_of, (C3.REPAIR,), ns, texts)
    if a.coverage:
        safeio.agg(step='cc3_repair', task='coverage', systems=len(sysd), ok=sum(v['status'] == 'ok' for v in info.values()),
                  incomplete=len(incomplete), missing=len(missing), jun_rows=info.get('jun', {}).get('rows', 0))
        for s in sorted(incomplete + missing): safeio.agg(step='cc3_repair', task='coverage', system=s, rows=info[s]['rows'], scored=info[s]['scored'])
        return
    # ------------------------------------------------------------------------------------------------- the readout
    outf = os.path.join(WORK, 'results/JUN2/CC3_repair.json' if a.tag == 'CC3' else f'results/JUN2/CC3_repair_{a.tag}.json')
    if os.path.exists(outf): refuse('single_readout_done')
    if (missing or incomplete) and not a.allow_missing: refuse('systems_without_outputs')
    with open(os.path.join(WORK, 'results/JUN2/CC3_repair_build.json')) as f: build_policy = json.load(f)['policy']
    items = {sc: [k for k in ids[sc] if set_of[k] == C3.REPAIR and meta[k]['kind'] != 'orig'] for sc in ('full', 'sub')}
    orig = {k: f"{meta[k]['orig']}~orig" for sc in items for k in items[sc]}
    if any(o not in meta for o in orig.values()): refuse('original_missing_from_repair_set')
    res = {'tag': a.tag, 'policy': pol, 'w': w, 'build_policy': build_policy, 'B': a.B, 'seed': C3.SEED, 'tolerance': C3.TOL,
           'cluster': 'MDEV reference', 'declared_sha256': C3.sha256_file(os.path.join(WORK, C3.DECLARED)),
           'views_sha256': C3.sha256_file(os.path.join(WORK, C3.VIEWS)), 'systems': info, 'missing_systems': sorted(missing),
           'incomplete_systems': sorted(incomplete), 'mixed_hardware_systems': sorted(s for s, v in info.items() if v['mixed_hardware'] and v['status'] != 'missing'),
           'left_out': dec.get('left_out', {}), 'sets': {}, 'results': {}}
    for sc in ('full', 'sub'):
        rp = [k for k in items[sc] if meta[k]['kind'] == 'repair']
        res['sets'][sc] = {'repairs': len(rp), 'repairs_clean': sum(bool(meta[k]['clean']) for k in rp),
                           'repairs_clean_strict': sum(bool(meta[k]['clean_strict']) for k in rp), 'controls': len(items[sc]) - len(rp),
                           'originals': len({meta[k]['orig'] for k in ids[sc] if set_of[k] == C3.REPAIR}),
                           'references': len({meta[k]['cluster'] for k in ids[sc] if set_of[k] == C3.REPAIR}),
                           'by_status': dict(sorted(collections.Counter(meta[k]['status'] for k in rp).items()))}
    W_cache = collections.OrderedDict()

    def weights(keys):
        """weights_for over these cluster keys (the same draws for every system with the same keys); the 4 last kept."""
        if keys in W_cache: W_cache.move_to_end(keys)
        else:
            W_cache[keys] = weights_for(list(keys), a.B, C3.SEED)
            if len(W_cache) > 4: W_cache.popitem(last=False)
        return W_cache[keys]
    exact_ok = sysd.get('jun_trace', {}).get('option') == build_policy
    for s, x in S.items():
        d = sysd[s]; ne = float(d.get('no_error', 0.0)); out = {}
        for sc in (['sub'] if d['scope'] == 'sub' else ['full', 'sub']):
            out[sc] = {}
            for var in ('b3', 'scored'):
                ks = [k for k in items[sc] if var == 'b3' or (x.get(k) is not None and x.get(orig[k]) is not None)]
                val = lambda u: x[u] if x.get(u) is not None else ne
                dd = np.array([val(k) - val(orig[k]) for k in ks], float); kind = np.array([meta[k]['kind'] for k in ks])
                clean = np.array([bool(meta[k]['clean']) for k in ks]); strict = np.array([bool(meta[k]['clean_strict']) for k in ks])
                cl = np.array([meta[k]['cluster'] for k in ks])
                st = np.array([meta[k]['status'] or '-' for k in ks]); r = {}
                for grp, m in (('repair_clean', (kind == 'repair') & clean), ('repair_clean_strict', (kind == 'repair') & strict), ('repair', kind == 'repair'),
                               ('control', kind == 'control')):
                    if not m.any(): r[grp] = {'n': 0}; continue
                    v, keys = dd[m], tuple(sorted(set(cl[m]))); W = weights(keys)
                    e = {'n': int(m.sum()), 'clusters': len(keys), 'mean_change': boot(v, cl[m], W, keys), 'mean_abs_change': round(float(np.mean(np.abs(v))), 4)}
                    if grp == 'control': e['share_unchanged'] = boot((np.abs(v) <= C3.TOL).astype(float), cl[m], W, keys)
                    else: e['share_lower'] = boot((v < -C3.TOL).astype(float), cl[m], W, keys)
                    if grp in ('repair_clean', 'repair_clean_strict') and s == 'jun_trace':
                        wt = np.array([meta[k]['weight'] for k in np.array(ks)[m]], float)
                        e['share_exact_item_removed'] = round(float(np.mean(np.abs(v + wt) < 0.25)), 4) if exact_ok else None
                    r[grp] = e
                for name, base in (('by_status_clean', (kind == 'repair') & clean), ('by_status', kind == 'repair')):
                    r[name] = {t: {'n': int((base & (st == t)).sum()), 'share_lower': round(float(np.mean(dd[base & (st == t)] < -C3.TOL)), 4),
                                   'mean_change': round(float(np.mean(dd[base & (st == t)])), 4)} for t in sorted(set(st[base]))}
                out[sc][var] = r
        res['results'][s] = out
    safeio.write_agg(outf, res)
    nz = lambda e, k, i=None: -9 if not e or not e.get(k) else (e[k]['est'] if i is None else e[k]['ci95'][i])
    for s in ('jun', 'jun_trace', 'jun_list'):
        r = (res['results'].get(s) or {}).get('full', {}).get('b3')
        if not r: continue
        c, rc, rs = r['control'], r['repair_clean'], r['repair_clean_strict']
        safeio.agg(step='cc3_repair', task='readout', system=s, clean=rc.get('n', 0), lower=nz(rc, 'share_lower'), lower_lo=nz(rc, 'share_lower', 0),
                  lower_hi=nz(rc, 'share_lower', 1), change=nz(rc, 'mean_change'), strict=rs.get('n', 0), strict_lower=nz(rs, 'share_lower'))
        safeio.agg(step='cc3_repair', task='readout', system=s, all_lower=nz(r['repair'], 'share_lower'), controls=c.get('n', 0),
                  unchanged=nz(c, 'share_unchanged'), ctl_change=nz(c, 'mean_change'))
    j = ((res['results'].get('jun') or {}).get('full') or {}).get('b3') or {}
    safeio.agg(step='cc3_repair', task='sets', variant=a.tag, systems=len(S), missing=len(missing), incomplete=len(incomplete),
              mixed_hw=len(res['mixed_hardware_systems']), clean=res['sets']['full']['repairs_clean'], clean_strict=res['sets']['full']['repairs_clean_strict'],
              repairs=res['sets']['full']['repairs'])
    safeio.agg(step='cc3_repair', task='summary', variant=a.tag, systems=len(S),
              jun_lower=nz(j.get('repair_clean'), 'share_lower'), lo=nz(j.get('repair_clean'), 'share_lower', 0), hi=nz(j.get('repair_clean'), 'share_lower', 1),
              jun_all_lower=nz(j.get('repair'), 'share_lower'), ctl_same=nz(j.get('control'), 'share_unchanged'), w=w)


if __name__ == '__main__':
    main()
