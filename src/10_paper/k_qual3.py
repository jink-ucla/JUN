#!/usr/bin/env python3
"""Qualitative comparison on RadEvalX (CPU, private; post hoc and descriptive, for one figure of the article; informs no
benchmark result). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Produces qual/JUN2_qual/radevalx_examples_v2.json, which mk_fig_qual.py reads: Figure 4(b) shows the WORST pair below, the
article does not show the success cases.
Set: RadEvalX (registry radevalx100): IU X-ray reports (Demner-Fushman et al. 2016) with one M2Tr candidate each, released
open access on PhysioNet under CC BY-NC-SA 4.0 (Calamida et al. 2024), so the chosen pairs may be printed with
attribution. The script refuses any pair outside radevalx100 and writes the text of the three chosen pairs only.
Selection (declared before any output was read for this purpose): eligible pairs have a radiologists' consensus total
(y_total, the primary target) of at least 2, both reports of at most 90 words, and both JUN components parsed (trace and
list). d = |S - y_total| with S the declared headline's per-pair score (Algorithm 1, its declared OPTION). BEST = the
eligible pair with the smallest d, WORST = the one with the largest d; ties go to the larger y_total, then the smaller
pair_uid.
Success rule (fixed before any output was read for it; a pair where JUN did best): among eligible pairs where JUN's distance d is at most every comparator's |score - y_total|, rank by the margin
(the smallest comparator distance minus d; larger first), then by d (smaller first), then by the number of the eight
comparators off by at least 0.5 (more first), then the larger y_total, then the smaller pair_uid; SUCCESS is the first
and SUCCESS2 the second (kept for the record). WORST is kept as above. The output also lists the ten highest-ranked
candidates without text (pair_uid, y_total, every system's score), so that the choice can be checked.
Systems (a fixed list): the headline JUN (with its trace and list), five evaluators with a high mean over the three sets
(Qwen3.6-27B, Gemma 4 31B-it, Qwen3.5-122B-A10B, RadMatch with Gemma 4 31B-it, gpt-oss-120b reasoning low), the
teacher Qwen3.8-27B (ENUM), the best domain LLM judge (HuatuoGPT-3-27B) and CREPE; each read with e_eval's readers from
its declared kind, path and OPTION.
Truth: RadEvalX's consensus counts per error category (1-8, significant and insignificant; the release's category order:
false finding, omitted finding, location, severity, false comparison, omitted comparison, false uncertainty, omitted
uncertainty), read through r_registry from the registry's label file; their sums are checked against the official
items (y_total, y_sig).
Writes qual/JUN2_qual/radevalx_examples_v2.json (under $JUN_WORK; the pairs: numbered sentences as JUN reads them, the radiologists'
counts, every system's declared per-pair score, its typed errors by ReXVal category, and its verbatim parsed output: list
items with both quotes, JUN's trace items with policy weights and Algorithm 1's reconciled rows, CREPE's category heads,
RadMatch's counts and its errors: run_radmatch.errors, which needs the work folder of its run on dev924) and AGG counts.
  k_qual3.py [--spec configs/spec_w05.json] [--out qual/JUN2_qual/radevalx_examples_v2.json] [--declared N]
  (--declared: recorded as declared_line only)"""
import os, sys, re, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import numpy as np  # noqa: E402
import safeio, e_eval as E, x_test as X, jun2lib as J, r_registry as R, tau_common as T, gen_parse as SP, reconcile as RC, run_radmatch as RM  # noqa: E402
safeio.require_private_runner()
SET, STEP, MAXW, MINY = 'radevalx100', 'qual_r3', 90, 2
SYSTEMS = ['jun', 'q36_enum', 'g31_enum', 'q122_enum', 'radmatch_count', 'gptossl_enum', 'q27_enum', 'hua27_enum', 'crepe']
RX_CATS = ['false finding', 'omitted finding', 'incorrect location', 'incorrect severity', 'false comparison',
           'omitted comparison', 'false uncertainty', 'omitted uncertainty']
REXVAL = ['A false finding', 'B missed finding', 'C location', 'D severity', 'E false comparison', 'F missed comparison']
SENT = lambda tag, u: re.findall(rf'^\[{tag}\d+\] (.*)$', u, re.M)


def need(ok, why, **kv):
    if not ok:
        safeio.agg(step=STEP, status='refused', check=why, **kv); raise SystemExit(f'k_qual3 refused: {why}')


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
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default=_paths.SPEC); ap.add_argument('--out', default='qual/JUN2_qual/radevalx_examples_v2.json')
    ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    a = ap.parse_args()
    n_decl = a.declared
    outp = os.path.join(WORK, a.out)
    need(os.path.realpath(os.path.dirname(outp)) == os.path.realpath(os.path.join(WORK, 'qual/JUN2_qual')), 'output_outside_qual')
    spec = X.load_spec(a.spec); sysd, hl = spec['systems'], spec['headline']
    need(hl == 'jun' and all(s in sysd for s in SYSTEMS), 'systems_not_declared')
    reg = R.get(SET); ids = E.view_ids(SET)
    need(len(ids) == len(set(ids)) == reg['design']['n_pairs'] and all(k.startswith('radevalx-') for k in ids), 'radevalx_design')
    idset = set(ids)
    # ------------------------------------------------------------------------- texts as JUN reads them (label-free)
    ns = E.nsent(E.jl2_manifests('test')); man = {}
    for f in E.jl2_manifests('test'):
        if not os.path.exists(f): continue
        for l in open(f):
            r = json.loads(l)
            if r.get('pair_uid') in idset and 'jun_input' in r: man.setdefault(r['pair_uid'], r)
    need(set(man) == idset, 'jl2_manifest_misses_pairs')
    txt = {k: (SENT('R', man[k]['jun_input']), SENT('C', man[k]['jun_input'])) for k in ids}
    words = {k: (sum(len(s.split()) for s in rs), sum(len(s.split()) for s in cs)) for k, (rs, cs) in txt.items()}
    # ------------------------------------------------------------------------------------ JUN on every pair (no label)
    d = sysd[hl]; pol, w = E.a1_opt(d['option']); jp, ep = X.resolve(d['kind'], d['path']).split('+')
    S, _ = E.system_scores(d['kind'], X.resolve(d['kind'], d['path']), d['option'], ns)
    tr, ls = E.read_raw(jp), E.read_raw(ep); parsed = {}
    for k in ids:
        its, _st = E.trace_items(tr.get(k), ns.get(k, (None, None)))
        parsed[k] = its is not None and E.list_enum(ls.get(k)) is not None
    # ---------------------------------------------------------------------------- every chosen system read (no label)
    scores, rows = {}, {}
    for s in SYSTEMS:
        x = sysd[s]; E.check_option(x['kind'], x['option']); path = X.resolve(x['kind'], x['path'])
        need(all(os.path.exists(X.work_path(q)) for q in X.raw_files(x)), 'raw_file_missing', system=s)
        sc, _ = E.system_scores(x['kind'], path, x['option'], ns)
        scores[s] = {k: (sc.get(k) if sc.get(k) is not None else (x['no_error'] if x['no_error'] is not None else 0.0)) for k in ids}
        rows[s] = (x, path)
    # ---------------------------------------------------------------------------- labels
    items = T.load_items_from(X.work_path(spec['items'])); y, ysig = {}, {}
    for k in ids:
        r = items.get(k) or {}
        need(r.get('dataset') == SET and isnum(r.get('y_total')) and isnum(r.get('y_sig')), 'items_differ_from_membership')
        y[k], ysig[k] = float(r['y_total']), float(r['y_sig'])
    lab = R.wpath(reg['labels']['files']['manifest']) if hasattr(R, 'wpath') else reg['labels']['files']['manifest']
    cats = {}
    for l in open(lab):
        if not l.strip(): continue
        r = json.loads(l); k = r.get('pair_id')
        if k not in idset: continue
        L = r['labels']; sg, ins = [int(v) for v in L['significant_by_category']], [int(v) for v in L['insignificant_by_category']]
        need(len(sg) == len(ins) == 8 and sum(sg) + sum(ins) == y[k] and sum(sg) == ysig[k], 'category_sums_differ_from_items')
        cats[k] = {'significant': sg, 'insignificant': ins}
    need(set(cats) == idset, 'labels_miss_pairs')
    # --------------------------------------------------------------------------------------------------- selection
    excl = {'y_total_below_2': 0, 'report_over_90_words': 0, 'jun_component_unparsed': 0}
    elig = []
    for k in ids:
        if y[k] < MINY: excl['y_total_below_2'] += 1
        elif max(words[k]) > MAXW: excl['report_over_90_words'] += 1
        elif not parsed[k]: excl['jun_component_unparsed'] += 1
        else: elig.append(k)
    need(len(elig) >= 2, 'too_few_eligible')
    dist = {k: abs(float(S.get(k) or 0.0) - y[k]) for k in elig}
    worst = min(elig, key=lambda k: (-round(dist[k], 12), -y[k], k))
    COMP = SYSTEMS[1:]
    od = {k: [abs(float(scores[s][k]) - y[k]) for s in COMP] for k in elig}
    nwrong = {k: sum(v >= 0.5 for v in od[k]) for k in elig}
    mae = {k: sum(od[k]) / len(COMP) for k in elig}
    margin = {k: min(od[k]) - dist[k] for k in elig}
    pool = sorted([k for k in elig if margin[k] >= -1e-12], key=lambda k: (-round(margin[k], 12), round(dist[k], 12), -nwrong[k], -y[k], k))
    exact = [k for k in pool if dist[k] < 1e-9]; near = [k for k in pool if dist[k] < 0.5]
    need(len(pool) >= 2, 'too_few_success_pairs')
    succ, succ2 = pool[0], pool[1]
    need(len({succ, succ2, worst}) == 3, 'success_equals_worst')
    cand = [{'pair_uid': k, 'y_total': y[k], 'S_jun': float(S.get(k) or 0.0), 'margin': round(margin[k], 4), 'n_wrong_of_8': nwrong[k],
             'mean_abs_diff_others': round(mae[k], 4), 'scores': {s: float(scores[s][k]) for s in COMP}} for k in pool[:10]]
    # ------------------------------------------------------------------------------------- the two pairs, verbatim
    def one(k, role):
        rs, cs = txt[k]; ex = {'pair_uid': k, 'role': role, 'd': dist[k], 'reference': rs, 'candidate': cs, 'words': list(words[k]),
                               'radiologists': {'y_total': y[k], 'y_sig': ysig[k], 'categories': RX_CATS, **cats[k],
                                                'total_by_category': [a_ + b_ for a_, b_ in zip(cats[k]['significant'], cats[k]['insignificant'])]},
                               'systems': {}}
        for s in SYSTEMS:
            x, path = rows[s]; kind, opt = x['kind'], x['option']; e = {'kind': kind, 'option': opt, 'group': x['group'], 'score': scores[s][k]}
            if kind == 'jl2enuma1':
                its, _st = E.trace_items(tr.get(k), ns.get(k, (None, None))); its = its or []
                ws = J.item_weights(its, pol); T_ = E.trace_count(its, pol); li = list_items(ls.get(k))
                dsc = None if li is None else [{'category': it['category'], 'candidate_quote': it['candidate_quote'],
                                                'reference_quote': it['reference_quote'], 'clinically_significant': it['significant']} for it in li]
                rws, sm = RC.reconcile(its, ws, dsc, rs, cs, w)
                tc = E._tcats(its, pol)
                e.update(policy=pol, w=w, trace_text=E.first_text(tr.get(k)), list_text=E.first_text(ls.get(k)),
                         trace_items=[dict(it, weight=wt) for it, wt in zip(its, ws)], T=T_, list_items=li,
                         L=None if li is None else len(li), reconciled_rows=rws, reconciled_summary=sm,
                         trace_by_category=tc, list_by_category=None if li is None else lcats(li)[:6],
                         by_category=tc if li is None else [w * a_ + (1.0 - w) * b_ for a_, b_ in zip(tc, lcats(li)[:6])])
                need(abs(sum(e['by_category']) - e['score']) <= 1e-9 * max(1.0, abs(e['score'])) or li is None, 'jun_categories_do_not_sum', system=s)
            elif kind == 'enum_n':
                li = list_items(R_raw[s].get(k), opt)
                e.update(text=E.first_text(R_raw[s].get(k)), items=li, by_category=None if li is None else lcats(li)[:6],
                         other=None if li is None else lcats(li)[6], parsed=li is not None)
            elif kind == 'runner':
                res = R_run[s].get(k); e['result'] = res
                if isinstance(res, dict) and isinstance(res.get('category_counts'), list): e['by_category'] = [float(v) for v in res['category_counts']]
                if s == 'radmatch_count': e['errors'] = RM.errors('dev924', k)
            ex['systems'][s] = e
        return ex
    R_raw = {s: E.read_raw(rows[s][1]) for s in SYSTEMS if rows[s][0]['kind'] == 'enum_n'}
    R_run = {}
    for s in SYSTEMS:
        if rows[s][0]['kind'] != 'runner': continue
        got = {}
        for p in rows[s][1].split(','):
            for l in open(p):
                if l.strip():
                    r = json.loads(l)
                    if r.get('pair_uid') in (succ, succ2, worst): got[r['pair_uid']] = r.get('result')
        R_run[s] = got
    ex = [one(succ, 'success'), one(succ2, 'success2'), one(worst, 'worst')]
    for e_ in ex: need(e_['pair_uid'].startswith('radevalx-') and e_['pair_uid'] in idset, 'pair_outside_radevalx')
    res = {'what': 'qualitative comparison on RadEvalX: pairs where the headline JUN equals the radiologists and most other evaluators differ, and the pair where JUN is farthest (post hoc, descriptive)',
           'declared_line': n_decl, 'spec_sha256': safeio.sha256_file(X.work_path(a.spec)), 'code_sha256': safeio.sha256_file(os.path.abspath(__file__)),
           'set': SET, 'license': 'RadEvalX (PhysioNet rad-eval-x 1.0.0, CC BY-NC-SA 4.0) on IU X-ray reports (Demner-Fushman et al. 2016)',
           'rule': {'eligible': f'y_total >= {MINY}, both reports <= {MAXW} words, both JUN components parsed', 'distance': '|S - y_total|, S the headline per-pair score',
                    'success': 'JUN closest of all nine systems; largest margin over the closest comparator, then smallest JUN distance, then most comparators off by >= 0.5, then larger y_total, then smaller pair_uid', 'worst': 'largest distance; ties: larger y_total, then smaller pair_uid'},
           'n_pairs': len(ids), 'n_eligible': len(elig), 'n_jun_best': len(pool), 'n_jun_best_exact': len(exact), 'n_jun_best_within_half': len(near), 'success_candidates': cand, 'excluded': excl, 'headline': hl, 'policy': pol, 'w': w,
           'rexval_categories': REXVAL, 'radevalx_categories': RX_CATS, 'systems': SYSTEMS, 'examples': ex}
    os.makedirs(os.path.dirname(outp), exist_ok=True); tmp = outp + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(res, f, indent=1, default=str)
    os.replace(tmp, outp)
    for e_ in ex:
        safeio.agg(step=STEP, variant=e_['role'], y=e_['radiologists']['y_total'], S=round(float(e_['systems']['jun']['score']), 4),
                  d=round(e_['d'], 4), words_ref=e_['words'][0], words_cand=e_['words'][1])
    safeio.agg(step=STEP, task='summary', n=len(ids), eligible=len(elig), **excl, declared_line=n_decl)


if __name__ == '__main__':
    main()
