#!/usr/bin/env python3
"""CC3 known-error batteries (CPU, private; numbers only; part of the item-level checks, CC3). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
Item-level validity of the frozen JUN and of every count-producing comparator on the MIMIC battery
(validate/test-split patients), the IU battery without RadEvalX reports and the device battery: pairs with
planted errors (E1 delete, E2 insert, E3 negative->positive, E4 positive->negative, E5 laterality, E6 severity,
E7 measurement, E8 temporal, C2/C3 compounds, D1 device tip class) and meaning-preserving edits (N1 identity, N2 reorder,
N3 format, N4 synonym, N5 benign addition, D0 device tip class kept).
Systems: configs/cc3_w05.json (or $JUN_CC3_SPEC): kind, option and no_error as declared for the test readout and the CC3 paths (relative
to $JUN_WORK), scored by e_eval.system_scores, so every score is oriented higher = more errors; JUN by Algorithm 1 (jl2enuma1,
the declared P1:0.5: S = w*T + (1-w)*L, S = T when the list does not parse). A system's pairs are its scope: every pair, or
the subsample (bench_cc3sub.jsonl: CRIMSON); every full-scope system is
also reported on the subsample (identical pairs). Per system: coverage; placements and mixed_hardware (where the units of
the original runs ran) are null here (cc3lib.placements).
The device battery is reported only: its truth uses aligner-v2 tip classes (circular for gold_pipeline and teacher_ens,
which align with devpos) and it is built from v1 validation groups.
Per battery, operator and system, under the declared missing-output rule (b3: a pair without a score takes no_error) and
over the pairs the system scored (scored):
  det   share of error pairs with score > no_error               spec   share of null pairs with score = no_error
  mae   mean |score - planted count|                             exact  share with |score - planted count| < 0.5
        (mae and exact only for error counts: not ncand / nref)  mean   mean score
  type  error-type accuracy on the typed operators (E1-E8, D1): an error item of the expected status (trace; policy weight
        > 0) or category (list) is reported
  loc   localisation: an error item sits on an edited sentence (trace: R_j, its link C_k, or C_k; list: >= 60% of one quote's
        words lie in the edited sentences); type and loc for the trace (jl2), the list (enum_n, enum_sig: every ENUM judge
        too, significant items for enum_sig) and the fused JUN (either reader: the items of Algorithm 1's reconciled list are
        the union of both readers' items, so the fused type and loc can never be lower than either reader's)
  n, n_scored per operator; pooled: errors (every error pair), nulls (every null pair), typed (E1-E8, D1), all (mae, exact)
  --coverage   progress: pairs with outputs per system (every '+' part) and battery; writes nothing
  --readout    once (write-once results/JUN2/CC3_battery.json, tag CC3); refuses unless the battery sources are those of
               CC3_views.json (written by p_cc3_views.py) and every system has outputs on all of its pairs (--allow-missing
               reports the others as missing or incomplete, scored under b3). The output records the sha256 of the
               declaration and of CC3_views.json. Another --tag is a sensitivity readout (CC3_battery_<tag>.json) and needs a
               --policy / --w that differs from JUN's declared P1:0.5. The last AGG line (task=summary) is quotable.
  e_battery2.py --coverage | --readout [--allow-missing] [--tag NAME --policy P --w W]"""
import os, sys, re, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import numpy as np  # noqa: E402
import safeio, cc3lib as C3  # noqa: E402
ITEM_KINDS = ('jl2', 'jl2enuma1', 'jl2enumsiga1', 'enum_n', 'enum_sig')


def norm(t):
    return re.sub(r'[^a-z0-9 ]', ' ', (t or '').lower()).split()


def sent_of_span(text, spans, sents):
    """Sentence indices (1-based) whose words cover the edited span text."""
    out = set()
    for s0, s1 in spans or []:
        w = set(norm(text[s0:s1]))
        if not w: continue
        best = max(range(len(sents)), key=lambda i: len(w & set(norm(sents[i])))) if sents else None
        if best is not None and w & set(norm(sents[best])): out.add(best + 1)
    return out


def truth(J):
    """{pair_uid: set, op, planted count, edited sentences (reference, candidate) and their words} of every battery pair."""
    T = {}
    for s, rel in C3.BATTERIES.items():
        for r in C3.battery(s):
            rs, cs = J.segment(r['reference']), J.segment(r['candidate'])
            ri, ci = sent_of_span(r['reference'], r.get('ref_spans'), rs), sent_of_span(r['candidate'], r.get('cand_spans'), cs)
            T[r['pair_uid']] = {'set': s, 'op': r['op'], 'n': float(r['n_errors']), 'rsent': ri, 'csent': ci,
                                'edited': set(norm(' '.join(rs[i - 1] for i in ri) + ' ' + ' '.join(cs[i - 1] for i in ci)))}
    return T


def trace_ok(its, ws, op, t):
    errs = [it for it, w in zip(its, ws) if w > 0]
    return (any(it['status'] in C3.TYPE[op][0] for it in errs),
            any((it['side'] == 'R' and it['sent'] in t['rsent']) or (it['side'] == 'C' and it['sent'] in t['csent'])
                or (it['side'] == 'R' and it.get('link') in t['csent']) for it in errs))


def list_ok(items, op, t):
    def on(q):
        w = set(norm(q))
        return bool(w) and len(w & t['edited']) / len(w) >= 0.6
    return any(x['category'] in C3.TYPE[op][1] for x in items), any(on(q) for x in items for q in x['quotes'])


def item_level(E, J, d, path, T, ns):
    """{pair_uid: (type_ok, loc_ok)} on the typed operators, or None for a kind without items (docstring)."""
    kind, opt = d['kind'], d.get('option')
    if kind not in ITEM_KINDS: return None
    parts = path.split('+'); trace = kind.startswith('jl2'); lst = kind != 'jl2'
    tr = E.read_raw(parts[0]) if trace else {}
    ls = E.read_raw(parts[-1]) if lst else {}
    pol = (opt or 'P1') if kind == 'jl2' else E.a1_opt(opt)[0] if trace else None
    sig = kind in ('jl2enumsiga1', 'enum_sig'); out = {}
    for k, t in T.items():
        if t['op'] not in C3.TYPE: continue
        a = b = False
        if trace:
            its = E.trace_items(tr.get(k), ns.get(k, (None, None)))[0] or []
            a, b = trace_ok(its, J.item_weights(its, pol), t['op'], t)
        if lst:
            e = E.list_enum(ls.get(k), opt if kind.startswith('enum') else None)
            if e is not None:
                x, y = list_ok([it for it in e['items'] if it['significant'] or not sig], t['op'], t); a, b = a or x, b or y
        out[k] = (a, b)
    return out


def block(x, have, n, ne, error_count, test, tl):
    """Metrics of one cell (docstring) over all its pairs (b3) and over the scored ones."""
    out = {'n': int(len(x)), 'n_scored': int(have.sum())}
    for name, m in (('b3', np.ones(len(x), bool)), ('scored', have)):
        if not m.any(): out[name] = None; continue
        xs, ts, r = x[m], n[m], {}
        if test == 'det': r['det'] = float(np.mean(xs > ne + C3.TOL))
        elif test == 'spec': r['spec'] = float(np.mean(np.abs(xs - ne) <= C3.TOL))
        if error_count: r['mae'] = float(np.mean(np.abs(xs - ts))); r['exact'] = float(np.mean(np.abs(xs - ts) < 0.5))
        r['mean'] = float(np.mean(xs))
        if tl is not None: r['type'] = float(np.mean(tl[0][m])); r['loc'] = float(np.mean(tl[1][m]))
        out[name] = {k: round(v, 4) for k, v in r.items()}
    return out


def cells(ids, T, sc, ne, error_count, il):
    """{'ops': {op: block}, 'pooled': {errors, nulls, typed, all}} of one system on the pairs ids of one battery."""
    x = np.array([sc[k] if sc.get(k) is not None else ne for k in ids], float); have = np.array([sc.get(k) is not None for k in ids])
    n = np.array([T[k]['n'] for k in ids]); op = np.array([T[k]['op'] for k in ids]); typed = np.isin(op, list(C3.TYPE))
    tl = None if il is None else (np.array([il.get(k, (False, False))[0] for k in ids]), np.array([il.get(k, (False, False))[1] for k in ids]))

    def sel(m, test):
        items = tl is not None and m.any() and bool(typed[m].all())
        return block(x[m], have[m], n[m], ne, error_count, test, (tl[0][m], tl[1][m]) if items else None)
    res = {'ops': {o: sel(op == o, 'spec' if n[op == o][0] == 0 else 'det') for o in sorted(set(op))}, 'pooled': {}}
    for name, m, test in (('errors', n > 0, 'det'), ('nulls', n == 0, 'spec'), ('typed', typed, 'det'), ('all', np.ones(len(ids), bool), None)):
        if m.any(): res['pooled'][name] = sel(m, test)
    return res


def refuse(why):
    safeio.agg(step='cc3_battery', status='refused', check=why); raise SystemExit(f'e_battery2 refused: {why}')


def main():
    safeio.require_private_runner()
    import e_eval as E, jun2lib as J
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--coverage', action='store_true'); g.add_argument('--readout', action='store_true')
    ap.add_argument('--allow-missing', action='store_true'); ap.add_argument('--tag', default='CC3')
    ap.add_argument('--policy'); ap.add_argument('--w', type=float)
    a = ap.parse_args()
    dec, vw = C3.declared(), C3.views(); sysd = {s: dict(d) for s, d in dec['systems'].items()}
    for s, rel in C3.BATTERIES.items():
        if vw['sources'][s]['sha256'] != C3.sha256_file(os.path.join(WORK, rel)): refuse('battery_source_changed')
    pol, w = C3.override(E, a, sysd, refuse)
    ids, set_of = C3.scope_ids()
    ns, texts, rtp = C3.manifests_view(); E.TEXTS = [rtp]
    T = truth(J)
    if any(set_of.get(k) != t['set'] for k, t in T.items()): refuse('battery_not_in_cc3_manifests')
    bats = {b: {sc: [k for k in ids[sc] if set_of[k] == b] for sc in ('full', 'sub')} for b in C3.BATTERIES}
    S, P, info, missing, incomplete = C3.score_systems(E, sysd, ids, set_of, tuple(C3.BATTERIES), ns, texts)
    if a.coverage:
        safeio.agg(step='cc3_battery', task='coverage', systems=len(sysd), ok=sum(v['status'] == 'ok' for v in info.values()),
                  incomplete=len(incomplete), missing=len(missing), jun_rows=info.get('jun', {}).get('rows', 0))
        for s in sorted(incomplete + missing): safeio.agg(step='cc3_battery', task='coverage', system=s, rows=info[s]['rows'], scored=info[s]['scored'])
        return
    # ------------------------------------------------------------------------------------------------- the readout
    outf = os.path.join(WORK, 'results/JUN2/CC3_battery.json' if a.tag == 'CC3' else f'results/JUN2/CC3_battery_{a.tag}.json')
    if os.path.exists(outf): refuse('single_readout_done')
    if (missing or incomplete) and not a.allow_missing: refuse('systems_without_outputs')
    IL = {s: item_level(E, J, sysd[s], P[s], T, ns) for s in S}
    res = {'tag': a.tag, 'policy': pol, 'w': w, 'declared_sha256': C3.sha256_file(os.path.join(WORK, C3.DECLARED)),
           'views_sha256': C3.sha256_file(os.path.join(WORK, C3.VIEWS)), 'systems': info, 'missing_systems': sorted(missing),
           'incomplete_systems': sorted(incomplete), 'mixed_hardware_systems': sorted(s for s, v in info.items() if v['mixed_hardware'] and v['status'] != 'missing'),
           'left_out': dec.get('left_out', {}), 'tolerance': C3.TOL, 'batteries': {}}
    nz = lambda c, k: -9 if not c or not c.get('b3') else c['b3'].get(k, -9)
    for b, sc_ids in bats.items():
        full = sc_ids['full']
        ops = collections.Counter(T[k]['op'] for k in full); sops = collections.Counter(T[k]['op'] for k in sc_ids['sub'])
        rb = {'pairs': len(full), 'pairs_sub': len(sc_ids['sub']), 'reported_only': b == 'bat_device', 'note': C3.DEVICE_NOTE if b == 'bat_device' else '',
              'ops': {o: {'n': ops[o], 'n_sub': sops[o], 'planted': T[next(k for k in full if T[k]['op'] == o)]['n']} for o in sorted(ops)}, 'systems': {}}
        for s, sc in S.items():
            d = sysd[s]; ne = float(d.get('no_error', 0.0))
            scopes = ['sub'] if d['scope'] == 'sub' else ['full'] + (['sub'] if set(sc_ids['sub']) != set(full) else [])
            rb['systems'][s] = {x: cells(sc_ids[x], T, sc, ne, d['error_count'], IL.get(s)) for x in scopes if sc_ids[x]}
        res['batteries'][b] = rb
        j = rb['systems'].get('jun', {}).get('full', {}).get('pooled', {})
        safeio.agg(step='cc3_battery', task='readout', dataset=b, system='jun', pairs=len(full), det=nz(j.get('errors'), 'det'),
                  spec=nz(j.get('nulls'), 'spec'), mae=nz(j.get('all'), 'mae'), exact=nz(j.get('all'), 'exact'), type=nz(j.get('typed'), 'type'),
                  loc=nz(j.get('typed'), 'loc'))
    safeio.write_agg(outf, res)
    q = lambda b, grp, k: nz(((res['batteries'][b]['systems'].get('jun') or {}).get('full') or {}).get('pooled', {}).get(grp), k)
    safeio.agg(step='cc3_battery', task='summary', variant=a.tag, systems=len(S), missing=len(missing), incomplete=len(incomplete),
              mixed_hw=len(res['mixed_hardware_systems']), mimic_det=q('bat_mimic', 'errors', 'det'), mimic_spec=q('bat_mimic', 'nulls', 'spec'),
              iu_det=q('bat_iu', 'errors', 'det'), iu_spec=q('bat_iu', 'nulls', 'spec'), w=w)


if __name__ == '__main__':
    main()
