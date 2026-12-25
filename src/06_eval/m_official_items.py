#!/usr/bin/env python3
"""JUN2 official targets (CPU, private; after the test declaration). One row per official pair of every set of
configs/test_registry.json (r_registry): pair_uid, dataset (the set), cluster (the set's rule), the set's targets and
strata, parsed from its label sources by its declared parser (r_registry.parse_labels). Every label source opens through
r_registry.open_label (keep the label sources under $JUN_WORK/private). Rows load with tau_common.load_items_from. As run:
  rexval200    y_total, y_sig six-reader means (Yu et al. 2023); y_cat1-6 six-reader category means; reader_cats (6 x 6,
               when the per-rater table is readable)
  radevalx100  y_total, y_sig consensus counts over the 8 categories, blank = 0 (Calamida et al.)
  expert624    y_sig, y_total over all 7 categories, blank = 0 (RadEval's pooled endpoint); section (findings | impression)
               and annotator (a1 | a2), one per study: strata of the stratified bootstrap
Secondary sets (role 'secondary', parser 'ingest': the release adapters of src/09_benchmarks/ingest/):
  rateeval_t1  y_ratio (errors / potential errors), y_errors;  rateeval_t2  y_score (0-5);  refisco_v0  y_errlines
  radpref      y_rating (mean 1-5 rating) with rp_case, rp_slot (C1 | C2) and rp_rater_ratings per member
  radjudge     no per-pair target: rj_test, rj_cand, rj_category(_index), rj_expected(_kind), rj_has_context per member
  their checks replace the numeric-target check: a target listed in labels.may_be_undefined may be None (counted); a
  pair_difference set has exactly the declared slots per case; a ranking_rules case carries one expectation whose candidate
  names exist in the case; a set whose design is still pending_ingest refuses.
Checks (each stops the run): the two registries agree (r_registry.consistent); labelled pairs equal the set's membership
file; the declared n_pairs, n_clusters, per-cluster strata counts
(e.g. 148 findings / 60 impression studies) and annotator count; a stratum constant within a cluster; the parser's own
checks (six raters, category sums, 7 RadEval Expert categories, six-rater consistency); the primary and secondary targets on every
pair.
Writes private/JUN2/official_items.jsonl and results/JUN2/R7_official_items.json (counts, the sha256 of every label source
read, the parsers' design facts). Counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  m_official_items.py [--sets ID,ID] [--declared N]   (--declared: recorded as declared_line only)"""
import os, sys, json, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, r_registry as R  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK
OUT = f'{WORK}/private/JUN2/official_items.jsonl'


def refuse(why, **kv):
    safeio.agg(step='R7_items', status='refused', check=why, **kv); raise SystemExit(f'm_official_items refused: {why}')


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def secondary_checks(sid, spec, memb, rows):
    """Secondary sets: targets numeric, or None where labels.may_be_undefined allows it; the pair_difference slots; the
    ranking_rules cases. Returns {target: members without a value}."""
    st, undef, miss = spec['statistic'], set(spec['labels'].get('may_be_undefined', [])), {}
    if st['kind'] != 'ranking_rules':
        for t in [spec['primary']] + list(spec.get('secondary', [])):
            if any(not (number(rows[u].get(t)) or (t in undef and rows[u].get(t) is None)) for u in memb): refuse('target_missing', dataset=sid)
            miss[t] = sum(rows[u].get(t) is None for u in memb)
    if st['kind'] == 'pair_difference':
        per = collections.defaultdict(list)
        for u in memb: per[rows[u].get(st['pair_field'])].append(rows[u].get(st['slot_field']))
        if None in per or any(sorted(v) != sorted(st['slots']) for v in per.values()): refuse('pair_slots_differ', dataset=sid)
    if st['kind'] == 'ranking_rules':
        per = collections.defaultdict(list)
        for u in memb: per[rows[u].get('rj_test')].append(rows[u])
        for t, rs in per.items():
            names = {r.get('rj_cand') for r in rs}; exp = rs[0].get('rj_expected'); kind = rs[0].get('rj_expected_kind')
            if t is None or kind not in ('str', 'list', 'other') or any(json.dumps([r.get('rj_expected'), r.get('rj_expected_kind')]) != json.dumps([exp, kind]) for r in rs):
                refuse('ranking_case_malformed', dataset=sid)
            used = {x.strip() for e in ([exp] if kind == 'str' else exp if kind == 'list' else []) if isinstance(e, str)     # test_suite.py:196-211
                    for x in (e.split(' = ') if ' = ' in e else e.split(' > ') if ' > ' in e else [])[:2]}
            if not used <= names: refuse('ranking_names_a_missing_candidate', dataset=sid)
    return miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--declared', type=int, help='recorded as declared_line only')
    ap.add_argument('--sets', help='comma-separated registry sets (default: every set)')
    a = ap.parse_args(); n = a.declared
    ids = a.sets.split(',') if a.sets else R.sets()
    if not ids or any(s not in R.sets() for s in ids): refuse('unknown_set')
    if R.consistent(ids): refuse('registries_disagree')
    out, info, srcs = [], {}, {}
    for sid in ids:
        spec, d = R.get(sid), R.get(sid)['design']
        if d.get('pending_ingest'): refuse('design_pending', dataset=sid)       # a secondary set whose counts are not declared yet
        rows, pinfo = R.parse_labels(sid)
        memb = R.membership(sid); cl = R.clusters(sid)
        if len(set(memb)) != len(memb) or set(rows) != set(memb): refuse('labels_differ_from_membership', dataset=sid)
        if len(memb) != d['n_pairs'] or len(set(cl.values())) != d['n_clusters']: refuse('design_counts_differ', dataset=sid)
        need = [spec['primary']] + list(spec.get('secondary', []))
        sec = secondary_checks(sid, spec, memb, rows) if spec.get('role') == 'secondary' else None
        if sec is None and any(not isinstance(rows[u].get(t), (int, float)) for u in memb for t in need): refuse('target_missing', dataset=sid)
        for f, cnt in (spec.get('strata') or {}).items():
            per = collections.defaultdict(set)
            for u in memb: per[cl[u]].add(rows[u].get(f))
            if any(len(v) != 1 or None in v for v in per.values()): refuse('stratum_varies_within_a_cluster', dataset=sid)
            want = (d.get('strata_counts') or {}).get(f)
            if want is not None and dict(collections.Counter(next(iter(v)) for v in per.values())) != want: refuse('strata_counts_differ', dataset=sid)
        if d.get('n_annotators') is not None and len({rows[u].get('annotator') for u in memb}) != d['n_annotators']: refuse('annotators_differ', dataset=sid)
        if any(rows[u].get('cluster', cl[u]) != cl[u] for u in memb): refuse('parser_clusters_differ', dataset=sid)     # an adapter's cluster
        for u in memb: out.append(dict({k: v for k, v in rows[u].items() if k not in ('pair_uid', 'dataset', 'cluster')}, pair_uid=u, dataset=sid, cluster=cl[u]))
        for k, f in R.label_files(sid).items():
            if f: srcs[f'{sid}.{k}'] = R.sha256_label(f)
        tg = sorted(t for t in spec['targets'] if all(isinstance(rows[u].get(t), (int, float)) for u in memb))
        info[sid] = dict(pinfo, n=len(memb), clusters=len(set(cl.values())), targets=tg, parser=spec['labels']['parser'])
        if sec is not None: info[sid].update(role='secondary', undefined=sec)
    uids = [r['pair_uid'] for r in out]
    if len(set(uids)) != len(uids): refuse('a_pair_in_two_sets')
    safeio.write_private(OUT, sorted(out, key=lambda r: (r['dataset'], r['pair_uid'])))
    res = {'declared_line': n, 'sets': info, 'items_sha256': safeio.sha256_file(OUT), 'label_sources_sha256': srcs,
           'registry_sha256': safeio.sha256_file(R.REG_PATH),
           'source': 'test_registry.json parsers over the label sources (r_registry)'}
    safeio.write_agg(f'{WORK}/results/JUN2/R7_official_items.json', res)
    for sid in ids:
        safeio.agg(step='R7_items', dataset=sid, n=info[sid]['n'], clusters=info[sid]['clusters'], targets=len(info[sid]['targets']))
    safeio.agg(step='R7_items', pairs=len(out), sets=len(ids), sources=len(srcs))


if __name__ == '__main__':
    main()
