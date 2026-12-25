#!/usr/bin/env python3
"""CC3 views (CPU, private; counts only): the manifests of the item-level checks (CC3, run after the configuration is
frozen) in the forms of the declared sets, from (cc3lib.SETS). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  bat_mimic    private/manifests/battery_mimic.jsonl (b3_build_mimic.py: MIMIC-CXR validate/test-split patients)
  bat_iu       private/JUN2/manifests/battery_iuf.jsonl (m_battery_iu_filter.py: the IU battery without RadEvalX reports)
  bat_device   private/manifests/battery_device.jsonl (m_battery_device.py)
  repair_mdev  private/JUN2/manifests/repair_mdev_{jl2,meta}.jsonl (k_repair_build2.py)
Writes under private/JUN2/manifests, write-once:
  bench_cc3.jsonl        {pair_uid, set, reference, candidate, cluster}, every pair (comparator units): battery texts as built,
                         repair texts as k_repair_build2.py renders them; cluster = subject (MIMIC), report (IU), study
                         (device), MDEV reference (repair)
  bench_cc3_c<k>.jsonl   the same rows in --chunks files (the slow comparator units): each repair group (an original, its
                         repairs and its control) whole in one chunk, so a repair and its original are always scored by the
                         same job; groups largest first, then battery pairs, each to the chunk with the fewest pairs.
                         The chunks exist only to size jobs: no output depends on the chunking
  bench_cc3sub.jsonl     the subsample for CRIMSON: per battery --sub-n pairs stratified by
                         operator with equal allocation (largest remainder in operator order; an operator with fewer pairs
                         than its share is taken whole and its rest shared by the others; a seeded random choice within an
                         operator); a battery of at most --sub-n pairs whole; repair_mdev: whole original groups (original,
                         repairs, control) in seeded random order while the total stays <= --sub-n; rows in bench order
  rtest_cc3.jsonl        JL2 form (m_test_manifests.jl2_rows): JUN's trace adapter, the untuned 4B
  renum_test_cc3.jsonl   ENUM form (m_test_manifests.enum_rows): JUN's list adapter
  atomize_cc3.jsonl      every distinct text {pair_uid: sha256(text)[:16], numbered, n} (m_oracle.py form): the 27B atomizer
                         of the teacher's gold pipeline
and results/JUN2/CC3_views.json (write-once: an identical rerun leaves it untouched): pairs per set and operator, subsample
and chunk sizes, the sha256 of every source and output; checks: no repair group split over chunks, the repair JL2 rows equal
k_repair_build2.py's, and the battery JL2 rows equal the legacy battery_{mimic,device}_jl2.jsonl rows of an earlier build
(compared only when those files exist). Paths are relative to $JUN_WORK.
  p_cc3_views.py [--chunks 4] [--sub-n 1000] [--seed 20261105]"""
import os, sys, random, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio, jun2lib as J, m_test_manifests as MT, cc3lib as C3  # noqa: E402
LEGACY_JL2 = {'bat_mimic': f'{C3.MAN}/battery_mimic_jl2.jsonl', 'bat_device': f'{C3.MAN}/battery_device_jl2.jsonl'}


def refuse(why):
    safeio.agg(step='cc3_views', status='refused', check=why); raise SystemExit(f'p_cc3_views refused: {why}')


def equal_alloc(counts, n):
    """{op: quota} of n pairs over the operators: equal shares, the remainder one each to the first operators in name order;
    an operator holding no more pairs than its share is taken whole and leaves the rest to the others (repeated)."""
    quota, left, open_ = {}, n, sorted(counts)
    while open_:
        base, rem = divmod(left, len(open_))
        share = {op: base + (i < rem) for i, op in enumerate(open_)}
        short = [op for op in open_ if counts[op] <= share[op]]
        if not short: quota.update(share); break
        for op in short: quota[op] = counts[op]; left -= counts[op]; open_.remove(op)
    return quota


def chunks_of(bench, groups, k):
    """{pair_uid: chunk}: every repair group (original, repairs, control) whole in one chunk, groups largest first (ties by
    original), then the battery pairs in bench order, each to the chunk holding the fewest pairs (ties to the lowest index)."""
    load, out = [0] * k, {}
    for o in sorted(groups, key=lambda o: (-len(groups[o]), o)):
        c = load.index(min(load)); load[c] += len(groups[o]); out.update({u: c for u in groups[o]})
    for r in bench:
        if r['pair_uid'] not in out: c = load.index(min(load)); load[c] += 1; out[r['pair_uid']] = c
    return out


def subsample(bench, ops, groups, n, seed):
    """pair_uids of the subsample for CRIMSON (docstring) and the quota per set and operator."""
    keep, quotas = set(), {}
    for s in C3.BATTERIES:
        by = collections.defaultdict(list)
        for r in bench:
            if r['set'] == s: by[ops[r['pair_uid']]].append(r['pair_uid'])
        q = equal_alloc({op: len(u) for op, u in by.items()}, n)
        for op in sorted(by): keep |= set(random.Random(f'{seed}|{s}|{op}').sample(sorted(by[op]), q[op]))
        quotas[s] = q
    order = sorted(groups); random.Random(f'{seed}|{C3.REPAIR}').shuffle(order); tot = 0
    for o in order:
        if tot + len(groups[o]) <= n: keep |= set(groups[o]); tot += len(groups[o])
    quotas[C3.REPAIR] = {'pairs': tot, 'originals': sum(1 for o in groups if groups[o][0] in keep)}
    return keep, quotas


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--chunks', type=int, default=C3.CHUNKS); ap.add_argument('--sub-n', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=C3.SEED)
    a = ap.parse_args()
    if a.chunks < 1 or a.sub_n < 1: refuse('bad_option')
    bench, ops, sources = [], {}, {}
    for s, rel in C3.BATTERIES.items():
        for r in C3.battery(s):
            bench.append({'pair_uid': r['pair_uid'], 'set': s, 'reference': r['reference'], 'candidate': r['candidate'],
                          'cluster': r.get('cluster_uid') or r['ref_uid']})
            ops[r['pair_uid']] = r['op']
        sources[s] = {'file': rel, 'sha256': C3.sha256_file(os.path.join(WORK, rel))}
    rj, rm = f'{C3.REPAIR_PREFIX}_jl2.jsonl', f'{C3.REPAIR_PREFIX}_meta.jsonl'
    repair_jl2, meta = C3.jl(os.path.join(WORK, rj)), {m['pair_uid']: m for m in C3.jl(os.path.join(WORK, rm))}
    if set(meta) != {r['pair_uid'] for r in repair_jl2}: refuse('repair_meta_and_jl2_differ')
    groups = collections.defaultdict(list)
    for r in repair_jl2:
        m = meta[r['pair_uid']]
        bench.append({'pair_uid': r['pair_uid'], 'set': C3.REPAIR, 'reference': r['reference'], 'candidate': r['candidate'], 'cluster': m['cluster']})
        ops[r['pair_uid']] = m['kind']; groups[m['orig']].append(r['pair_uid'])
    sources[C3.REPAIR] = {'file': rj, 'sha256': C3.sha256_file(os.path.join(WORK, rj)), 'meta': rm, 'meta_sha256': C3.sha256_file(os.path.join(WORK, rm))}
    ids = [r['pair_uid'] for r in bench]
    if len(set(ids)) != len(ids): refuse('pair_in_two_sets')
    jl2 = MT.jl2_rows(ids, {r['pair_uid']: (r['reference'], r['candidate']) for r in bench})
    enum = MT.enum_rows(jl2)
    rep = {r['pair_uid']: r for r in jl2 if ops[r['pair_uid']] in ('orig', 'repair', 'control')}
    checks = {'repair_jl2_equal': sum(rep[r['pair_uid']] == r for r in repair_jl2), 'repair_jl2_rows': len(repair_jl2), 'legacy_jl2': {}}
    mine = {r['pair_uid']: r['jun_input'] for r in jl2}
    for s, rel in LEGACY_JL2.items():
        if os.path.exists(os.path.join(WORK, rel)):
            old = [r for r in C3.jl(os.path.join(WORK, rel)) if r['pair_uid'] in mine]
            checks['legacy_jl2'][s] = {'compared': len(old), 'equal': sum(mine[r['pair_uid']] == r['jun_input'] for r in old)}
    keep, quotas = subsample(bench, ops, groups, a.sub_n, a.seed)
    atom = {}
    for r in bench:
        for t in (r['reference'], r['candidate']):
            u = hashlib.sha256(t.encode()).hexdigest()[:16]; s = J.segment(t)
            if u not in atom and s: atom[u] = {'pair_uid': u, 'numbered': '\n'.join(f'{i}. {x}' for i, x in enumerate(s, 1)), 'n': len(s)}
    ch = chunks_of(bench, groups, a.chunks)
    checks['repair_groups_split'] = sum(len({ch[u] for u in g}) > 1 for g in groups.values())
    if checks['repair_groups_split']: refuse('repair_group_split_over_chunks')
    out = [(C3.bench(C3.WHOLE), bench)] + [(C3.bench(C3.chunk(k)), [r for r in bench if ch[r['pair_uid']] == k]) for k in range(a.chunks)]
    out += [(C3.bench(C3.SUB), [r for r in bench if r['pair_uid'] in keep]), (C3.RTEST, jl2), (C3.RENUM, enum),
            (C3.ATOMIZE, [atom[u] for u in sorted(atom)])]
    files = [C3.write_once(rel, rows, refuse) for rel, rows in out]
    per = {}
    for s in C3.SETS:
        mem = [r for r in bench if r['set'] == s]
        per[s] = {'pairs': len(mem), 'clusters': len({r['cluster'] for r in mem}), 'sub': sum(r['pair_uid'] in keep for r in mem),
                  'ops': dict(sorted(collections.Counter(ops[r['pair_uid']] for r in mem).items())),
                  'sub_ops': dict(sorted(collections.Counter(ops[r['pair_uid']] for r in mem if r['pair_uid'] in keep).items()))}
    res = {'what': 'CC3 views (p_cc3_views.py)', 'sets': per, 'chunks': a.chunks, 'chunk_rows': [sum(c == k for c in ch.values()) for k in range(a.chunks)],
           'sub_n': a.sub_n, 'seed': a.seed, 'sub_quotas': quotas, 'pairs': len(bench), 'texts_atomized': len(atom), 'sources': sources,
           'files': [f for f, _ in files], 'checks': checks, 'forms': {'rtest': 'jun2lib.format_input JL2 rows', 'renum_test': 'segmented sentences joined by one space'},
           'code_sha256': C3.sha256_file(os.path.abspath(__file__))}
    jst = C3.write_agg_once(C3.VIEWS, res, refuse)
    safeio.agg(step='cc3_views', pairs=len(bench), mimic=per['bat_mimic']['pairs'], iu=per['bat_iu']['pairs'], device=per['bat_device']['pairs'],
              repair=per[C3.REPAIR]['pairs'], sub=len(keep), texts=len(atom), written=sum(st == 'written' for _, st in files), phase=jst)


if __name__ == '__main__':
    main()
