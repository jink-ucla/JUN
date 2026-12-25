#!/usr/bin/env python3
"""Where JUN does best, across the three benchmarks (CPU, private; post hoc and descriptive; Figure 4(a) uses the counts of k_qual6.py). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Rule (fixed before any output was read for it): on each of the three main benchmarks, count for each of nine systems the
pairs on which it alone is within 0.5 of the radiologists' target (unique hits).
Reads the declared systems' per-pair scores on rexval200, radevalx100 and expert624 and each set's primary target (registry
'primary', from the official items). Per set, on pairs with a primary target of at least 1 where both JUN components
parsed: for each of the nine systems, the number of pairs where it alone is within 0.5 of the target (a unique hit); the
number where JUN is strictly closest of the nine; JUN's largest margin over the closest comparator. Nothing per pair is
written for ReXVal and RadEval Expert, whose report texts and identifiers are under data use agreements (MIMIC-CXR, CheXpert
Plus, ReXGradient-160K). RadEvalX (IU X-ray, CC BY-NC-SA 4.0) only: candidates are the pairs where JUN alone is within 0.5
(if none, those where JUN is strictly closest), both reports of at most 90 words, ranked by margin, then the comparators off
by >= 0.5, then the larger target, then the smaller pair_uid; the first is written with its text and every system's output
as in k_qual3.py. Writes qual/JUN2_qual/unique_hits.json (aggregates; RadEvalX candidates score-only) and, if a RadEvalX
pair qualifies, qual/JUN2_qual/radevalx_examples_v3.json (under $JUN_WORK; text-bearing outputs stay under qual/ or private/
and are never shipped).
  k_qual4.py [--spec configs/spec_w05.json] [--declared N]   (--declared: recorded as declared_line only)"""
import os, sys, re, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import numpy as np  # noqa: E402
import safeio, e_eval as E, x_test as X, jun2lib as J, r_registry as R, tau_common as T, gen_parse as SP, reconcile as RC, run_radmatch as RM  # noqa: E402
safeio.require_private_runner()
SET, STEP, MAXW, MINY = 'radevalx100', 'qual_r4', 90, 1
SETS3 = ['rexval200', 'radevalx100', 'expert624']
SYSTEMS = ['jun', 'q36_enum', 'g31_enum', 'q122_enum', 'radmatch_count', 'gptossl_enum', 'q27_enum', 'hua27_enum', 'crepe']
RX_CATS = ['false finding', 'omitted finding', 'incorrect location', 'incorrect severity', 'false comparison',
           'omitted comparison', 'false uncertainty', 'omitted uncertainty']
REXVAL = ['A false finding', 'B missed finding', 'C location', 'D severity', 'E false comparison', 'F missed comparison']
SENT = lambda tag, u: re.findall(rf'^\[{tag}\d+\] (.*)$', u, re.M)


def need(ok, why, **kv):
    if not ok:
        safeio.agg(step=STEP, status='refused', check=why, **kv); raise SystemExit(f'k_qual4 refused: {why}')


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def raw_json(gens, opt=None):
    """The first generation's JSON object (after the declared reasoning format), or None."""
    t = E.reasoned(E.first_text(gens), opt)
    return None if t is None else SP._first_json(SP.clean(t))


def list_items(gens, opt=None):
    """Verbatim list items (category as gen_parse reads it, both quotes, significance) in output order; the same items
    and count as e_eval.list_enum (checked); None when absent or unparseable."""
    e = E.list_enum(gens, opt)
    if e is None: return None
    o = raw_json(gens, opt); ds = [x for x in o['discrepancies'] if isinstance(x, dict)]
    out = [{'category': SP._cat(x.get('category')), 'candidate_quote': (x.get('candidate_quote') or '').strip() if isinstance(x.get('candidate_quote'), str) else '',
            'reference_quote': (x.get('reference_quote') or '').strip() if isinstance(x.get('reference_quote'), str) else '',
            'significant': bool(it['significant'])} for x, it in zip(ds, e['items'])]
    need(len(out) == e['n_items'] and [o_['category'] for o_ in out] == [it['category'] for it in e['items']], 'list_items_differ_from_e_eval')
    return out


def lcats(items):
    v = [0.0] * 7
    for it in items or []: v[E.LIST_CAT[it['category']] if it['category'] in E.LIST_CAT else 6] += 1.0
    return v




def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--spec', default=_paths.SPEC)
    ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    a = ap.parse_args()
    n_decl = a.declared
    spec = X.load_spec(a.spec); sysd, hl = spec['systems'], spec['headline']
    need(hl == 'jun' and all(s in sysd for s in SYSTEMS), 'systems_not_declared')
    COMP = SYSTEMS[1:]
    ns = E.nsent(E.jl2_manifests('test'))
    d = sysd[hl]; pol, w = E.a1_opt(d['option']); jp, ep = X.resolve(d['kind'], d['path']).split('+')
    tr, ls = E.read_raw(jp), E.read_raw(ep)
    raw, rows = {}, {}
    for s in SYSTEMS:
        x = sysd[s]; E.check_option(x['kind'], x['option']); path = X.resolve(x['kind'], x['path'])
        need(all(os.path.exists(X.work_path(q)) for q in X.raw_files(x)), 'raw_file_missing', system=s)
        raw[s], _ = E.system_scores(x['kind'], path, x['option'], ns); rows[s] = (x, path)
    items = T.load_items_from(X.work_path(spec['items']))
    summary, rx = {}, None
    for SETX in SETS3:
        reg = R.get(SETX); ids = E.view_ids(SETX); tgt = reg['primary']
        need(len(ids) == len(set(ids)) == reg['design']['n_pairs'], 'design_differs', set=SETX)
        y = {}
        for k in ids:
            r = items.get(k) or {}
            need(r.get('dataset') == SETX and isnum(r.get(tgt)), 'items_differ_from_membership', set=SETX); y[k] = float(r[tgt])
        sc = {s: {k: (raw[s].get(k) if raw[s].get(k) is not None else (rows[s][0]['no_error'] if rows[s][0]['no_error'] is not None else 0.0)) for k in ids} for s in SYSTEMS}
        parsed = {}
        for k in ids:
            its, _st = E.trace_items(tr.get(k), ns.get(k, (None, None))); parsed[k] = its is not None and E.list_enum(ls.get(k)) is not None
        elig = [k for k in ids if y[k] >= MINY and parsed[k]]
        dd = {k: {s: abs(float(sc[s][k]) - y[k]) for s in SYSTEMS} for k in elig}
        uniq = {s: sum(1 for k in elig if dd[k][s] < 0.5 and all(dd[k][o] >= 0.5 for o in SYSTEMS if o != s)) for s in SYSTEMS}
        within = {s: sum(1 for k in elig if dd[k][s] < 0.5) for s in SYSTEMS}
        margin = {k: min(dd[k][o] for o in COMP) - dd[k]['jun'] for k in elig}
        strict = sum(1 for k in elig if margin[k] > 1e-12)
        summary[SETX] = {'target': tgt, 'n_pairs': len(ids), 'n_eligible': len(elig), 'within_half': within, 'unique_hits': uniq,
                         'jun_strictly_closest': strict, 'jun_max_margin': round(max(margin.values()), 4) if elig else None}
        safeio.agg(step=STEP, dataset=SETX, n=len(ids), eligible=len(elig), jun_strict=strict, jun_max_margin=summary[SETX]['jun_max_margin'])
        short = {'jun': 'jun', 'q36_enum': 'q36', 'g31_enum': 'g31', 'q122_enum': 'q122', 'radmatch_count': 'rm', 'gptossl_enum': 'gpt',
                 'q27_enum': 'q27', 'hua27_enum': 'hua', 'crepe': 'crepe'}      # aggregate lines stay under 200 characters
        safeio.agg(step=STEP, dataset=SETX, **{f'u_{short[s]}': uniq[s] for s in SYSTEMS[:5]})
        safeio.agg(step=STEP, dataset=SETX, **{f'u_{short[s]}': uniq[s] for s in SYSTEMS[5:]})
        if SETX == SET: rx = (ids, y, sc, dd, margin, elig)
    # ---------------------------------------------------------------- RadEvalX: the printable candidates
    ids, y, sc, dd, margin, elig = rx; idset = set(ids)
    man = {}
    for f in E.jl2_manifests('test'):
        if not os.path.exists(f): continue
        for l in open(f):
            r = json.loads(l)
            if r.get('pair_uid') in idset and 'jun_input' in r: man.setdefault(r['pair_uid'], r)
    need(set(man) == idset, 'jl2_manifest_misses_pairs')
    txt = {k: (SENT('R', man[k]['jun_input']), SENT('C', man[k]['jun_input'])) for k in ids}
    words = {k: (sum(len(s.split()) for s in rs), sum(len(s.split()) for s in cs)) for k, (rs, cs) in txt.items()}
    nwrong = {k: sum(dd[k][o] >= 0.5 for o in COMP) for k in elig}
    alone = [k for k in elig if dd[k]['jun'] < 0.5 and nwrong[k] == len(COMP) and max(words[k]) <= MAXW]
    pool = alone or [k for k in elig if margin[k] > 1e-12 and max(words[k]) <= MAXW]
    order = sorted(pool, key=lambda k: (-round(margin[k], 12), -nwrong[k], -y[k], k))
    cand = [{'pair_uid': k, 'y_total': y[k], 'S_jun': float(sc['jun'][k]), 'margin': round(margin[k], 4), 'n_wrong_of_8': nwrong[k],
             'jun_alone_within_half': k in alone, 'scores': {s: float(sc[s][k]) for s in COMP}} for k in order[:10]]
    res = {'what': 'where JUN does best across the three benchmarks (post hoc, descriptive): unique hits per system; RadEvalX candidates where JUN alone is within 0.5 (or strictly closest)',
           'declared_line': n_decl, 'code_sha256': safeio.sha256_file(os.path.abspath(__file__)), 'spec_sha256': safeio.sha256_file(X.work_path(a.spec)),
           'rule': {'eligible': f'primary target >= {MINY}, both JUN components parsed', 'unique_hit': 'the only system of the nine within 0.5 of the target',
                    'radevalx_candidates': 'JUN alone within 0.5 (else JUN strictly closest), both reports <= 90 words; ranked by margin, comparators off by >= 0.5, larger target, smaller pair_uid'},
           'systems': SYSTEMS, 'sets': summary, 'radevalx_candidates': cand, 'radevalx_jun_alone_within_half': len(alone)}
    outp = os.path.join(WORK, 'qual/JUN2_qual/unique_hits.json'); tmp = outp + '.tmp'; os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(res, f, indent=1, default=str)
    os.replace(tmp, outp)
    safeio.agg(step=STEP, task='radevalx', jun_alone_within_half=len(alone), candidates=len(order), first_margin=cand[0]['margin'] if cand else None,
              first_y=cand[0]['y_total'] if cand else None, first_wrong=cand[0]['n_wrong_of_8'] if cand else None, declared_line=n_decl)
    if not order: return
    # ---------------------------------------------------------------- the first RadEvalX candidate, verbatim (as k_qual3.py)
    k0 = order[0]
    ysig = {k0: float((items.get(k0) or {}).get('y_sig'))}
    reg = R.get(SET); lab = R.wpath(reg['labels']['files']['manifest']) if hasattr(R, 'wpath') else reg['labels']['files']['manifest']
    cats = {}
    for l in open(lab):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('pair_id') != k0: continue
        L = r['labels']; sg, ins = [int(v) for v in L['significant_by_category']], [int(v) for v in L['insignificant_by_category']]
        need(len(sg) == len(ins) == 8 and sum(sg) + sum(ins) == y[k0] and sum(sg) == ysig[k0], 'category_sums_differ_from_items')
        cats[k0] = {'significant': sg, 'insignificant': ins}
    need(k0 in cats, 'labels_miss_pair')
    R_raw = {s: E.read_raw(rows[s][1]) for s in SYSTEMS if rows[s][0]['kind'] == 'enum_n'}
    R_run = {}
    for s in SYSTEMS:
        if rows[s][0]['kind'] != 'runner': continue
        got = {}
        for p in rows[s][1].split(','):
            for l in open(p):
                if l.strip():
                    r = json.loads(l)
                    if r.get('pair_uid') == k0: got[k0] = r.get('result')
        R_run[s] = got
    rs, cs = txt[k0]
    ex = {'pair_uid': k0, 'role': 'success', 'd': dd[k0]['jun'], 'reference': rs, 'candidate': cs, 'words': list(words[k0]),
          'radiologists': {'y_total': y[k0], 'y_sig': ysig[k0], 'categories': RX_CATS, **cats[k0],
                           'total_by_category': [a_ + b_ for a_, b_ in zip(cats[k0]['significant'], cats[k0]['insignificant'])]}, 'systems': {}}
    for s in SYSTEMS:
        x, path = rows[s]; kind, opt = x['kind'], x['option']; e = {'kind': kind, 'option': opt, 'group': x['group'], 'score': sc[s][k0]}
        if kind == 'jl2enuma1':
            its, _st = E.trace_items(tr.get(k0), ns.get(k0, (None, None))); its = its or []
            ws = J.item_weights(its, pol); T_ = E.trace_count(its, pol); li = list_items(ls.get(k0))
            dsc = None if li is None else [{'category': it['category'], 'candidate_quote': it['candidate_quote'],
                                            'reference_quote': it['reference_quote'], 'clinically_significant': it['significant']} for it in li]
            rws, sm = RC.reconcile(its, ws, dsc, rs, cs, w); tc = E._tcats(its, pol)
            e.update(policy=pol, w=w, trace_text=E.first_text(tr.get(k0)), list_text=E.first_text(ls.get(k0)),
                     trace_items=[dict(it, weight=wt) for it, wt in zip(its, ws)], T=T_, list_items=li,
                     L=None if li is None else len(li), reconciled_rows=rws, reconciled_summary=sm,
                     trace_by_category=tc, list_by_category=None if li is None else lcats(li)[:6],
                     by_category=tc if li is None else [w * a_ + (1.0 - w) * b_ for a_, b_ in zip(tc, lcats(li)[:6])])
            need(abs(sum(e['by_category']) - e['score']) <= 1e-9 * max(1.0, abs(e['score'])) or li is None, 'jun_categories_do_not_sum', system=s)
        elif kind == 'enum_n':
            li = list_items(R_raw[s].get(k0), opt)
            e.update(text=E.first_text(R_raw[s].get(k0)), items=li, by_category=None if li is None else lcats(li)[:6],
                     other=None if li is None else lcats(li)[6], parsed=li is not None)
        elif kind == 'runner':
            res_ = R_run[s].get(k0); e['result'] = res_
            if isinstance(res_, dict) and isinstance(res_.get('category_counts'), list): e['by_category'] = [float(v) for v in res_['category_counts']]
            if s == 'radmatch_count': e['errors'] = RM.errors('dev924', k0)
        ex['systems'][s] = e
    out3 = {'what': 'qualitative comparison on RadEvalX: the pair where JUN does best of the nine (post hoc, descriptive)', 'declared_line': n_decl,
            'code_sha256': res['code_sha256'], 'set': SET, 'license': 'RadEvalX (PhysioNet rad-eval-x 1.0.0, CC BY-NC-SA 4.0) on IU X-ray reports (Demner-Fushman et al. 2016)',
            'rule': res['rule']['radevalx_candidates'], 'policy': pol, 'w': w, 'systems': SYSTEMS, 'radevalx_categories': RX_CATS, 'examples': [ex]}
    outp = os.path.join(WORK, 'qual/JUN2_qual/radevalx_examples_v3.json'); tmp = outp + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(out3, f, indent=1, default=str)
    os.replace(tmp, outp)
    safeio.agg(step=STEP, task='example', y=y[k0], S=round(float(sc['jun'][k0]), 4), margin=round(margin[k0], 4), wrong=nwrong[k0], words_ref=words[k0][0], words_cand=words[k0][1])


if __name__ == '__main__':
    main()

