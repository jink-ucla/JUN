#!/usr/bin/env python3
"""JUN2 like-for-like human comparison on ReXVal200 (CPU, private), the leave-one-radiologist-out protocol: for each of
the six radiologists k, the target is the mean of the other five; a metric's tau-b against that target is compared with
radiologist k's own tau-b against it. Estimates and bootstrap draws are averaged over k; the difference (metric minus
radiologist) gets a cluster-bootstrap CI. Total and clinically significant errors, pooled and within-reference. Numbers only.
Hypothesis H5 of the declared family (k_holm2.py reads systems.<headline>.total_pooled):
  k_loo5.py [--spec configs/spec_w05.json] [--system NAME ...] [--view rexval200] [--tag TAG] [--declared N]   (TAG: <tag of SPEC>_loo5)
Systems are taken from SPEC by name (default: its headline) with their declared kind, path, option (fused kinds:
policy:w) and no_error, and scored exactly as x_test.py scores them (x_test.score_all over e_eval's kinds, so the fused
missing-output rule is the one e_eval implements for the method). Every pair of the view is scored: a pair without a
score takes the system's no_error; coverage is reported. The view must be an official set of e_eval's view registry
(configs/test_registry.json), with per-reader labels in results/JUN2/TEST_REGISTRY.json (per_reader_loo) and the same
members in both registries. Order: every system scored (no label read) -> the official items of the view
(private/JUN2/official_items.jsonl, m_official_items.py: pair ids and clusters) and the per-reader table
(private/A8/raters.jsonl, build_rexval_raters.py) read -> results/JUN2/LOO5_<TAG>.json, which records the sha256 of SPEC
and of the helper modules. A tag is read out once (an existing result refuses). --declared is recorded as declared_line.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio, tau_common as T, e_eval as E  # noqa: E402
from cluster_bootstrap import bootstrap_tau, weights_for, interval  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK
HELPERS = ('e_eval', 'tau_common', 'jun2lib', 'gen_parse', 'x_test', 'm_official_membership', 'r_registry')   # recorded with sha256


def refuse(why):
    safeio.agg(step='loo5', status='refused', check=why); raise SystemExit(f'k_loo5 refused: {why}')


ap = argparse.ArgumentParser(); ap.add_argument('--tag', help='default: <tag of SPEC>_loo5'); ap.add_argument('--declared', type=int, help='recorded as declared_line only')
ap.add_argument('--spec', default=_paths.SPEC); ap.add_argument('--system', action='append'); ap.add_argument('--view', default='rexval200')
a = ap.parse_args()
n = a.declared
import x_test as X, m_official_membership as MO  # noqa: E402
spath = X.work_path(a.spec); spec_sha = safeio.sha256_file(spath)
try: ent = MO.entry(a.view); vk = E.view_kind(a.view)
except (KeyError, OSError, ValueError, PermissionError): refuse('view_not_registered')
if vk != 'test' or not ent.get('per_reader_loo'): refuse('view_without_reader_panel')
spec = X.load_spec(a.spec); names = a.system or [spec['headline']]; a.tag = a.tag or f"{spec['tag']}_loo5"
if any(c not in spec['systems'] for c in names) or len(set(names)) != len(names): refuse('system_not_declared')
out_p = f'{WORK}/results/JUN2/LOO5_{a.tag}.json'
if os.path.exists(out_p): refuse('single_readout_done')
ids = E.view_ids(a.view)
if len(ids) != ent['n_pairs'] or len(set(ids)) != len(ids) or ids != MO.members(a.view): refuse('membership_differs_between_registries')
E.TEXTS = None; S, stats = X.score_all(dict(spec, systems={c: spec['systems'][c] for c in names}), E.nsent(E.jl2_manifests('test')))
helpers = {X.rel_of(m.__file__): safeio.sha256_file(m.__file__) for nm, m in list(sys.modules.items()) if nm in HELPERS and getattr(m, '__file__', None)}
helpers[X.rel_of(os.path.abspath(__file__))] = safeio.sha256_file(os.path.abspath(__file__))
# ---- labels from here on
# The view's pair ids and clusters come from the official items (m_official_items.py): id = pair_id = pair_uid.
rows = [json.loads(l) for l in open(f'{WORK}/private/JUN2/official_items.jsonl') if l.strip()]
rows = [{'id': r['pair_uid'], 'pair_id': r['pair_uid'], 'cluster': r['cluster'], 'dataset': r['dataset']} for r in rows if r['dataset'] == a.view]
keep = set(ids); rows = [r for r in rows if r['id'] in keep]
if len(rows) != len(ids): refuse('items_differ_from_membership')
raters = {r['pair_id']: r for r in map(json.loads, open(f'{WORK}/private/A8/raters.jsonl'))}   # per-reader table (build_rexval_raters.py)
if any(len(raters.get(r['pair_id'], {}).get(t) or ()) != 6 for r in rows for t in ('total', 'sig')): refuse('pair_without_six_readers')
res = {'tag': a.tag, 'protocol': 'leave-one-radiologist-out (loo5), B=10000, seed 20261003', 'systems': {}, 'declared_line': n, 'spec_sha256': spec_sha,
       'missing_output_rule': 'every pair of the view; a pair without a score takes the system no_error',
       'helpers': [{'path': k, 'sha256': v} for k, v in sorted(helpers.items())]}
for name in names:
    sc, d = S[name], spec['systems'][name]
    data = rows
    groups = [r['cluster'] for r in data]; W = weights_for(groups, T.B, T.SEED)
    got = [sc.get(r['id']) for r in data]                                  # a pair without a score takes no_error
    x = np.array([float(d['no_error']) if v is None else v for v in got], float); scored = sum(v is not None for v in got)
    out = {'n': len(data), 'n_scored': scored, 'coverage': scored / len(data), 'no_error': float(d['no_error']), 'kind': d['kind'], 'option': d['option']}
    safeio.agg(step='loo5', task=a.tag, system=name, dataset=a.view, n=len(data), scored=scored)
    for which, tgt in ((0, 'total'), (1, 'sig')):
        burden = np.array([raters[r['pair_id']]['total' if which == 0 else 'sig'] for r in data], float)
        for within, est in ((False, 'pooled'), (True, 'within')):
            mpts, mdraws, hpts, hdraws = [], [], [], []
            for k in range(6):
                y = (burden.sum(axis=1) - burden[:, k]) / 5
                m, md = bootstrap_tau(x, y, groups, W, within=within); h, hd = bootstrap_tau(burden[:, k], y, groups, W, within=within)
                mpts.append(m['estimate']); mdraws.append(md); hpts.append(h['estimate']); hdraws.append(hd)
            md, hd = np.mean(mdraws, axis=0), np.mean(hdraws, axis=0)
            mi = interval(float(np.mean(mpts)), md); hi = interval(float(np.mean(hpts)), hd); di = interval(mi['estimate'] - hi['estimate'], md - hd)
            psup = float(np.mean((md - hd)[np.isfinite(md - hd)] <= 0))      # one-sided bootstrap p for metric > radiologist
            out[f'{tgt}_{est}'] = {'metric': mi, 'radiologist': hi, 'metric_minus_radiologist': di, 'p_sup': psup,
                                   'per_reader': [{'metric': mpts[k], 'radiologist': hpts[k]} for k in range(6)]}
            if tgt == 'total' and est == 'pooled':
                for k in range(6):
                    safeio.agg(step='loo5', task=a.tag, system=name, dataset=a.view, variant=f'reader{k}', tau=round(mpts[k], 4), human=round(hpts[k], 4))
            safeio.agg(step='loo5', task=a.tag, system=name, dataset=a.view, target=tgt, estimand=est, tau=round(mi['estimate'], 4), lo=round(mi['ci95'][0], 4),
                      hi=round(mi['ci95'][1], 4), human=round(hi['estimate'], 4), diff=round(di['estimate'], 4), dlo=round(di['ci95'][0], 4), dhi=round(di['ci95'][1], 4), p_sup=round(psup, 4))
    res['systems'][name] = out
res['view'] = a.view
safeio.write_agg(out_p, res)
