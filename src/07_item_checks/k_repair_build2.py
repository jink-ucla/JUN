#!/usr/bin/env python3
"""JUN2 repair test, build step on MDEV (CPU, private; counts only; part of the item-level checks, CC3).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1). Are the frozen JUN's explanations causal and actionable? For every error item (policy weight > 0) that the frozen
trace adapter reports on an original MDEV pair, one repaired copy of the candidate that fixes that item through its anchors:
  ADDED at C_k                               -> delete C_k
  MISSING at R_j                             -> append R_j to the candidate
  CONTRADICTED / LOCATION / SEVERITY /
  CERTAINTY / TEMPORAL at R_j, linked to C_k -> replace C_k by R_j
and one control per original with two or more candidate sentences (candidate sentence order reversed: nothing is fixed).
An item without a usable anchor, a repair that would leave no candidate sentence and one that changes nothing are counted
and skipped.
Clean repairs. A repair touches every other trace item anchored on a sentence it edits: on the deleted or replaced C_k
(items C_k, and items R_* linked to C_k) or on the inserted R_j (items R_j). It is clean (meta clean true) when no item it
touches carries a nonzero weight under --policy (touched_weighted []): the primary repair estimate of k_repair_score2.py;
all repairs are the secondary one. clean_strict (touched []: no other item at all, MATCH and zero-weight items included)
is reported beside it, not used for the primary estimate. Repairs of one original with the same repaired text are merged:
the first item is kept, merged_items lists the others (error items fixed by the same edit, so a merged repair is never
clean).
Rendering. Originals, repairs and controls are written as their sentences joined by a blank line ('\\n\\n', a hard boundary
of jun2lib.segment), so re-segmenting a text returns exactly the sentences the frozen trace scored on MDEV (one space would
merge sentences without a final period, e.g. numbered impressions). A row whose re-segmentation differs is refused and
counted; a refused original takes its repairs and control with it.
Originals: the pairs of the MDEV views given (default rmdev, the main MDEV pairs; e_eval refuses any other view kind), or a
random sample of --n-orig of them stratified by MDEV view (proportional, largest remainder; seed --seed), in manifest order;
meta carries each original's MDEV reference (rmdev cluster), the cluster of the repair bootstrap. Trace: the frozen trace
adapter's MDEV output (rt2_s1702 on rinf_t2), read as e_eval reads a trace (gen_parse.clean, jun2lib.parse_output with the
manifest's sentence counts) and weighted by --policy (default P1, the frozen policy); its input rows (--trace-manifest) must
equal the originals' JL2 rows, so the anchors hold. Writes, write-once,
  <out-prefix>_jl2.jsonl    JL2 form {pair_uid, reference, candidate, jun_input, n_ref_sent, n_cand_sent}
  <out-prefix>_enum.jsonl   ENUM form {pair_uid, reference, candidate} (the sentences joined by one space, g5_enum.py view)
  <out-prefix>_meta.jsonl   {pair_uid, orig, cluster, view, kind orig|repair|control, status, weight, item, clean,
                            clean_strict, touched, touched_weighted, merged_items}
with pair ids <orig>~orig, <orig>~r<item index>, <orig>~ctl, and results/JUN2/CC3_repair_build.json (write-once: counts by
kind, status and view, file sha256). Prints counts only. Paths are relative to $JUN_WORK.
  k_repair_build2.py [--trace private/JUN2/raw/rt2_s1702.rinf_t2.n1.jsonl] [--trace-manifest private/JUN2/manifests/rinf_t2.jsonl]
                     [--views rmdev] [--policy P1] [--n-orig 1000] [--seed 20261105] [--out-prefix private/JUN2/manifests/repair_mdev]"""
import os, sys, re, random, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio  # noqa: E402
_R, _C = re.compile(r'^\[R\d+\] (.*)$', re.M), re.compile(r'^\[C\d+\] (.*)$', re.M)
JOIN = '\n\n'


def refuse(why):
    safeio.agg(step='cc3_repair_build', status='refused', check=why); raise SystemExit(f'k_repair_build2 refused: {why}')


def sample(rows, n, seed):
    """n originals stratified by MDEV view: proportional allocation, largest remainder (ties by view name); a seeded random
    choice within each view; the chosen rows in their manifest order."""
    if not n or n >= len(rows): return rows
    by = collections.defaultdict(list)
    for r in rows: by[r.get('view') or '-'].append(r['pair_uid'])
    q = {v: n * len(u) / len(rows) for v, u in by.items()}
    k = {v: int(x) for v, x in q.items()}
    for v in sorted(by, key=lambda v: (-(q[v] - k[v]), v))[:n - sum(k.values())]: k[v] += 1
    keep = set()
    for v in sorted(by): keep |= set(random.Random(f'{seed}|{v}').sample(sorted(by[v]), k[v]))
    return [r for r in rows if r['pair_uid'] in keep]


def repaired(it, rs, cs):
    """The candidate sentences with exactly this item fixed, or None when the item has no usable anchor."""
    new = list(cs)
    if it['status'] == 'ADDED' and it['side'] == 'C' and 1 <= it['sent'] <= len(cs): del new[it['sent'] - 1]
    elif it['status'] == 'MISSING' and it['side'] == 'R' and 1 <= it['sent'] <= len(rs): new.append(rs[it['sent'] - 1])
    elif it['side'] == 'R' and it.get('link') and 1 <= it['sent'] <= len(rs) and 1 <= it['link'] <= len(cs): new[it['link'] - 1] = rs[it['sent'] - 1]
    else: return None
    return new


def touched(its, m):
    """Indices of the other trace items anchored on a sentence that the repair of item m edits, any weight (docstring)."""
    it = its[m]
    cand = set() if it['status'] == 'MISSING' else {it['sent'] if it['status'] == 'ADDED' else it['link']}
    ref = set() if it['status'] == 'ADDED' else {it['sent']}
    return [i for i, x in enumerate(its) if i != m and ((x['side'] == 'C' and x['sent'] in cand) or (x['side'] == 'R' and (x.get('link') in cand or x['sent'] in ref)))]


def main():
    import e_eval as E, jun2lib as J, cc3lib as C3
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', default='private/JUN2/raw/rt2_s1702.rinf_t2.n1.jsonl'); ap.add_argument('--views', default='rmdev')
    ap.add_argument('--trace-manifest', default=f'{C3.MAN}/rinf_t2.jsonl')
    ap.add_argument('--policy', default='P1'); ap.add_argument('--n-orig', type=int, default=1000); ap.add_argument('--seed', type=int, default=C3.SEED)
    ap.add_argument('--out-prefix', default=C3.REPAIR_PREFIX)
    a = ap.parse_args()
    if a.policy not in J.POLICIES: refuse('unknown_policy')
    if not a.out_prefix.startswith('private/') or '..' in a.out_prefix.split('/'): refuse('out_prefix_not_private')
    views = a.views.split(',')
    for v in views:
        try: kind = E.view_kind(v)
        except PermissionError: refuse('view_not_registered')
        if kind != 'mdev': refuse('not_an_mdev_view')
    rows, seen = [], set()
    for v in views:
        for r in C3.jl(f'{E.MAN}/{v}.jsonl'):
            if r['pair_uid'] not in seen: seen.add(r['pair_uid']); rows.append(r)
    origs = sample(rows, a.n_orig, a.seed)
    ju = {r['pair_uid']: r['jun_input'] for r in C3.jl(os.path.join(WORK, a.trace_manifest))}
    if any(ju.get(r['pair_uid'], r['jun_input']) != r['jun_input'] for r in origs): refuse('trace_input_differs')
    trace = E.read_raw(os.path.join(WORK, a.trace))
    jl2, enum, meta, st, by_view = [], [], [], collections.Counter(), collections.defaultdict(collections.Counter)
    for r in origs:
        k, u = r['pair_uid'], r['jun_input']
        rs, cs = _R.findall(u), _C.findall(u)
        if (len(rs), len(cs)) != (r['n_ref_sent'], r['n_cand_sent']): refuse('jl2_sentence_count_mismatch')
        if not rs or not cs: st['orig_without_sentences'] += 1; continue
        if J.segment(JOIN.join(rs)) != rs or J.segment(JOIN.join(cs)) != cs: st['refused_orig_resegmented'] += 1; continue
        its, ps = E.trace_items(trace.get(k), (r['n_ref_sent'], r['n_cand_sent']))
        if ps is None: st['orig_without_trace'] += 1
        its = its or []; ws = J.item_weights(its, a.policy)
        out = [dict(uid=k + '~orig', kind='orig', sents=cs, status=None, weight=None, item=None, touched=[], touched_weighted=[], merged_items=[])]
        by_text = {}
        for m, (it, w) in enumerate(zip(its, ws)):
            if w <= 0: continue
            st['error_items'] += 1
            new = repaired(it, rs, cs)
            if new is None: st['no_anchor'] += 1; continue
            if not new: st['empty_after_repair'] += 1; continue          # deleting the only candidate sentence: not a usable repair
            if new == cs: st['no_change'] += 1; continue                 # the anchor already holds the reference sentence
            if J.segment(JOIN.join(new)) != new: st['refused_repair_resegmented'] += 1; continue
            if JOIN.join(new) in by_text: out[by_text[JOIN.join(new)]]['merged_items'].append(m); st['repair_merged'] += 1; continue
            by_text[JOIN.join(new)] = len(out)
            tc = touched(its, m)
            out.append(dict(uid=f'{k}~r{m}', kind='repair', sents=new, status=it['status'], weight=float(w), item=m, touched=tc,
                            touched_weighted=[i for i in tc if ws[i] > 0], merged_items=[]))
        if len(cs) >= 2:
            if J.segment(JOIN.join(cs[::-1])) == cs[::-1]:
                out.append(dict(uid=f'{k}~ctl', kind='control', sents=cs[::-1], status=None, weight=None, item=None, touched=[], touched_weighted=[],
                                merged_items=[]))
            else: st['refused_control_resegmented'] += 1
        for x in out:
            ref_t, cand_t = JOIN.join(rs), JOIN.join(x['sents'])
            text, nr, nc = J.format_input(ref_t, cand_t)
            if x['kind'] == 'orig' and text != u: refuse('rendering_changes_the_input')
            rp = x['kind'] == 'repair'
            clean = (not x['touched_weighted'] and not x['merged_items']) if rp else None
            strict = (not x['touched'] and not x['merged_items']) if rp else None
            jl2.append({'pair_uid': x['uid'], 'reference': ref_t, 'candidate': cand_t, 'jun_input': text, 'n_ref_sent': nr, 'n_cand_sent': nc})
            enum.append({'pair_uid': x['uid'], 'reference': ' '.join(rs), 'candidate': ' '.join(x['sents'])})
            meta.append({'pair_uid': x['uid'], 'orig': k, 'cluster': r.get('cluster') or k, 'view': r.get('view'), 'kind': x['kind'], 'status': x['status'],
                         'weight': x['weight'], 'item': x['item'], 'clean': clean, 'clean_strict': strict, 'touched': x['touched'],
                         'touched_weighted': x['touched_weighted'], 'merged_items': x['merged_items']})
            st[x['kind']] += 1; by_view[r.get('view') or '-'][x['kind']] += 1
            if rp:
                st[f"repair_{x['status']}"] += 1; st['repair_clean' if clean else 'repair_not_clean'] += 1; st['repair_clean_strict'] += strict
                by_view[r.get('view') or '-']['repair_clean'] += clean; by_view[r.get('view') or '-']['repair_clean_strict'] += strict
    pre, files = a.out_prefix, []
    for n, x in (('jl2', jl2), ('enum', enum), ('meta', meta)): files.append(C3.write_once(f'{pre}_{n}.jsonl', x, refuse))
    res = {'what': 'CC3 repair test on MDEV, build (k_repair_build2.py)', 'views': views, 'policy': a.policy, 'n_orig': a.n_orig, 'seed': a.seed,
           'rendering': 'sentences joined by a blank line', 'trace': a.trace, 'trace_sha256': C3.sha256_file(os.path.join(WORK, a.trace)),
           'trace_manifest_sha256': C3.sha256_file(os.path.join(WORK, a.trace_manifest)), 'originals_in_trace_manifest': sum(r['pair_uid'] in ju for r in origs),
           'originals_available': len(rows), 'originals': len(origs), 'references': len({r.get('cluster') for r in origs}),
           'counts': dict(sorted(st.items())), 'by_view': {v: dict(c) for v, c in sorted(by_view.items())}, 'files': [f for f, _ in files],
           'code_sha256': C3.sha256_file(os.path.abspath(__file__))}
    jst = C3.write_agg_once('results/JUN2/CC3_repair_build.json', res, refuse)
    safeio.agg(step='cc3_repair_build', n=len(meta), orig=st['orig'], repair=st['repair'], clean=st['repair_clean'], clean_strict=st['repair_clean_strict'],
              merged=st['repair_merged'], control=st['control'],
              refused=st['refused_orig_resegmented'] + st['refused_repair_resegmented'] + st['refused_control_resegmented'],
              no_anchor=st['no_anchor'], no_trace=st['orig_without_trace'], status=files[0][1], phase=jst)


if __name__ == '__main__':
    main()
