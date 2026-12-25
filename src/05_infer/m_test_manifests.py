#!/usr/bin/env python3
"""JUN2 test manifests (CPU, private). Label-free: it reads the test-set registry (results/JUN2/TEST_REGISTRY.json),
the membership and text files each entry names, never a label source and never tau_common.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
For each registered official set, in declared order:
  private/JUN2/manifests/rtest_<set>.jsonl       JL2 form {pair_uid, reference, candidate, jun_input, n_ref_sent,
                                                 n_cand_sent} (jun2lib.format_input), membership order
  private/JUN2/manifests/renum_test_<set>.jsonl  ENUM form {pair_uid, reference, candidate}: the segmented sentences
                                                 joined by one space (exactly g5_enum.py view)
and over all sets the combined rtest<N>.jsonl and renum_test<N>.jsonl, N the total pairs: rtest924 / renum_test924 for the
three base sets. When the registry grows (secondary sets), the base combined rtest924 / renum_test924 are
still written (identical bytes: scripts/infer_jun.sh and configs/test_registry.json read them) and the all-sets
successor carries the new N; results/JUN2/TEST_MANIFESTS.json records both ('base_combined', 'combined') with counts and
sha256. Asserts per set n_pairs rows, a text for every member, no pair in two sets; the base sets must give
200 + 100 + 624 = 924. Write-once: an existing output must be identical. Prints counts only.
  m_test_manifests.py [--sets ID[,ID...]]   (a subset writes no combined file)
jl2_rows() and enum_rows() are importable (p_cc3_views, p_reevalmed_views and make_pair_manifests use them)."""
import os, sys, re, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J, m_official_membership as MO  # noqa: E402
WORK = _paths.WORK; MAN = 'private/JUN2/manifests'
BASE_N = {'rexval200': 200, 'radevalx100': 100, 'expert624': 624}
_R, _C = re.compile(r'^\[R\d+\] (.*)$', re.M), re.compile(r'^\[C\d+\] (.*)$', re.M)      # g5_enum.py texts()


def refuse(why):
    safeio.agg(step='test_manifests', status='refused', check=why); raise SystemExit(f'm_test_manifests refused: {why}')


def jl2_rows(ids, tx):
    rows = []
    for k in ids:
        ref, cand = tx[k]
        if not (isinstance(ref, str) and ref.strip() and isinstance(cand, str) and cand.strip()): refuse('member_without_text')
        txt, nr, nc = J.format_input(ref, cand)
        rows.append({'pair_uid': k, 'reference': ref, 'candidate': cand, 'jun_input': txt, 'n_ref_sent': nr, 'n_cand_sent': nc})
    return rows


def enum_rows(rows):
    return [{'pair_uid': r['pair_uid'], 'reference': ' '.join(_R.findall(r['jun_input'])), 'candidate': ' '.join(_C.findall(r['jun_input']))} for r in rows]


def write_once(name, rows):
    p = os.path.join(WORK, MAN, name)
    if os.path.exists(p):
        with open(p) as f: have = [json.loads(l) for l in f if l.strip()]
        if have != rows: refuse('existing_output_differs')
        st = 'kept'
    else: safeio.write_private(p, rows); st = 'written'
    return {'file': name, 'rows': len(rows), 'status': st, 'sha256': safeio.sha256_file(p)}


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser(); ap.add_argument('--sets'); a = ap.parse_args()
    try: reg = MO.registry()
    except (OSError, ValueError): refuse('no_valid_registry')
    ids_all = [s['id'] for s in reg]; want = a.sets.split(',') if a.sets else ids_all
    if not want or any(s not in ids_all for s in want): refuse('unregistered_set')
    seen, out, comb_j, comb_e = {}, [], [], []
    for s in reg:
        if s['id'] not in want: continue
        ids = MO.members(s['id'])
        try: tx = MO.texts(s['id'])
        except KeyError: refuse('member_without_text')
        if len(ids) != s['n_pairs'] or len(set(ids)) != len(ids): refuse('member_count_differs_from_registry')
        if s['id'] in BASE_N and len(ids) != BASE_N[s['id']]: refuse('base_set_size')
        if any(k in seen for k in ids): refuse('pair_in_two_sets')
        seen.update({k: s['id'] for k in ids})
        j = jl2_rows(ids, tx); e = enum_rows(j); comb_j += j; comb_e += e
        out.append({'id': s['id'], 'n': len(j), 'rtest': write_once(f"rtest_{s['id']}.jsonl", j), 'renum': write_once(f"renum_test_{s['id']}.jsonl", e)})
        safeio.agg(step='test_manifests', dataset=s['id'], n=len(j), status=out[-1]['rtest']['status'])
    comb = base = None
    if not a.sets:
        n = len(comb_j)
        if set(ids_all) == set(BASE_N) and n != 924: refuse('base_sets_not_924')
        comb = {'n': n, 'rtest': write_once(f'rtest{n}.jsonl', comb_j), 'renum': write_once(f'renum_test{n}.jsonl', comb_e)}
        safeio.agg(step='test_manifests', dataset='combined', n=n, status=comb['rtest']['status'])
        base = comb if set(ids_all) == set(BASE_N) else None
        if base is None and set(BASE_N) <= set(ids_all):                # a grown registry keeps the base combined files
            keep = [i for i, r in enumerate(comb_j) if seen[r['pair_uid']] in BASE_N]
            if len(keep) != 924: refuse('base_sets_not_924')
            base = {'n': 924, 'rtest': write_once('rtest924.jsonl', [comb_j[i] for i in keep]), 'renum': write_once('renum_test924.jsonl', [comb_e[i] for i in keep])}
            safeio.agg(step='test_manifests', dataset='combined924', n=924, status=base['rtest']['status'])
    res = {'sets': out, 'combined': comb, 'base_combined': base, 'registry_sha256': safeio.sha256_file(MO.registry_path()), 'label_reads': 0,
           'forms': {'rtest': 'jun2lib.format_input JL2 rows', 'renum_test': 'segmented sentences joined by one space (g5_enum.py view)'},
           'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    safeio.write_agg(os.path.join(WORK, 'results/JUN2/TEST_MANIFESTS.json' if not a.sets else 'results/JUN2/TEST_MANIFESTS_subset.json'), res)


if __name__ == '__main__':
    main()
