#!/usr/bin/env python3
"""The counts of Figure 4(a): on how many pairs is one evaluator alone within half an error of the radiologists? (CPU, private; post hoc,
descriptive.) Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Reachable-target rule: a pair counts only if a whole number lies strictly within 0.5 of its target. On ReXVal a six-reader
mean that ends in .5 is exactly 0.5 away from every whole-number count by construction, so 'alone within 0.5' there would
reflect a fractional score rather than a better reading; such pairs are left out.
On rexval200, radevalx100 and expert624 (primary targets), eligible pairs have a target of at least 1, both JUN
components parsed and are reachable: per system, the pairs where it alone is within 0.5 (unique hits), aggregates only.
Writes qual/JUN2_qual/unique_hits_v2.json (under $JUN_WORK), which mk_fig_qual.py and mk_paper_values.py read. The same counts on
all eligible pairs: k_qual4.py.
  k_qual6.py [--spec configs/spec_w05.json] [--declared N]   (--declared: recorded as declared_line only)"""
import os, sys, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio, e_eval as E, x_test as X, r_registry as R, tau_common as T  # noqa: E402
safeio.require_private_runner()
STEP, MINY = 'qual_r6', 1
SETS3 = ['rexval200', 'radevalx100', 'expert624']
SHORT = {'jun': 'jun', 'q36_enum': 'q36', 'g31_enum': 'g31', 'q122_enum': 'q122', 'radmatch_count': 'rm', 'gptossl_enum': 'gpt',
         'q27_enum': 'q27', 'hua27_enum': 'hua', 'crepe': 'crepe'}
reachable = lambda v: abs(v - round(v)) < 0.5 - 1e-9          # a whole number lies strictly within 0.5
SYSTEMS = ['jun', 'q36_enum', 'g31_enum', 'q122_enum', 'radmatch_count', 'gptossl_enum', 'q27_enum', 'hua27_enum', 'crepe']


def need(ok, why, **kv):
    if not ok:
        safeio.agg(step=STEP, status='refused', check=why, **kv); raise SystemExit(f'k_qual6 refused: {why}')


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--spec', default=_paths.SPEC)
    ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    a = ap.parse_args()
    spec = X.load_spec(a.spec); sysd, hl = spec['systems'], spec['headline']
    need(hl == 'jun' and all(s in sysd for s in SYSTEMS), 'systems_not_declared')
    ns = E.nsent(E.jl2_manifests('test'))
    d = sysd[hl]; jp, ep = X.resolve(d['kind'], d['path']).split('+')
    tr, ls = E.read_raw(jp), E.read_raw(ep)
    raw, rows = {}, {}
    for s in SYSTEMS:
        x = sysd[s]; E.check_option(x['kind'], x['option']); path = X.resolve(x['kind'], x['path'])
        need(all(os.path.exists(X.work_path(q)) for q in X.raw_files(x)), 'raw_file_missing', system=s)
        raw[s], _ = E.system_scores(x['kind'], path, x['option'], ns); rows[s] = (x, path)
    items = T.load_items_from(X.work_path(spec['items']))
    summary = {}
    for SETX in SETS3:
        regx = R.get(SETX); idx = E.view_ids(SETX); tg = regx['primary']
        need(len(idx) == len(set(idx)) == regx['design']['n_pairs'], 'design_differs', dataset=SETX)
        yx = {}
        for k in idx:
            r = items.get(k) or {}
            need(r.get('dataset') == SETX and isnum(r.get(tg)), 'items_differ_from_membership', dataset=SETX); yx[k] = float(r[tg])
        scx = {s: {k: (raw[s].get(k) if raw[s].get(k) is not None else (rows[s][0]['no_error'] if rows[s][0]['no_error'] is not None else 0.0)) for k in idx} for s in SYSTEMS}
        okx = {}
        for k in idx:
            its, _st = E.trace_items(tr.get(k), ns.get(k, (None, None))); okx[k] = its is not None and E.list_enum(ls.get(k)) is not None
        el = [k for k in idx if yx[k] >= MINY and okx[k]]; elr = [k for k in el if reachable(yx[k])]
        ddx = {k: {s: abs(float(scx[s][k]) - yx[k]) for s in SYSTEMS} for k in elr}
        uq = {s: sum(1 for k in elr if ddx[k][s] < 0.5 and all(ddx[k][o] >= 0.5 for o in SYSTEMS if o != s)) for s in SYSTEMS}
        wi = {s: sum(1 for k in elr if ddx[k][s] < 0.5) for s in SYSTEMS}
        summary[SETX] = {'target': tg, 'n_pairs': len(idx), 'n_eligible': len(el), 'n_reachable': len(elr), 'within_half': wi, 'unique_hits': uq}
        safeio.agg(step=STEP, dataset=SETX, eligible=len(el), reachable=len(elr))
        safeio.agg(step=STEP, dataset=SETX, **{f'u_{SHORT[s]}': uq[s] for s in SYSTEMS[:5]})
        safeio.agg(step=STEP, dataset=SETX, **{f'u_{SHORT[s]}': uq[s] for s in SYSTEMS[5:]})
    res = {'what': 'unique hits per system on reachable pairs (a whole number strictly within 0.5 of the target), post hoc, descriptive',
           'declared_line': a.declared, 'code_sha256': safeio.sha256_file(os.path.abspath(__file__)), 'spec_sha256': safeio.sha256_file(X.work_path(a.spec)),
           'rule': {'eligible': f'primary target >= {MINY}, both JUN components parsed', 'reachable': 'a whole number strictly within 0.5 of the target',
                    'unique_hit': 'the only system of the nine within 0.5 of the target'}, 'systems': SYSTEMS, 'sets': summary}
    outp = os.path.join(WORK, 'qual/JUN2_qual/unique_hits_v2.json'); tmp = outp + '.tmp'; os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(res, f, indent=1)
    os.replace(tmp, outp)


if __name__ == '__main__':
    main()
