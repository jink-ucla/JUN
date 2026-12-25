#!/usr/bin/env python3
"""JUN2 known-error stratum K (CPU, private). Deterministic edits of the MDEV main
references that pass the battery filter (20-150 words, >= 2 sentences, <= 3 blanks; original case):
  battery_ops make_pairs (src/07_item_checks) (E1-E8 errors, N1-N5 nulls; E2 donors are positive-finding sentences of R_corpus
  patients) and make_compound (C2, C3), plus two operators declared here:
  C2same  E5 laterality and E6 severity on one sentence: truth 2 (ReXVal categories 3 and 4)
  D1/D0   a sentence naming one device (and no finding) replaced by an R_corpus sentence about the same device, with the
          same side and change words, whose tip lies in another position class (D1, truth 1, category 3) or in the same
          class (D0, truth 0). Classes are aligner v2's (atoms._POS, _OK_GROUP), read from the words after the device
          name, so D1/D0 are reported only.
Truth = planted edits (nulls 0); every pair carries the ReXVal categories its operator plants (K_CATS, from ReXVal's
published definitions). Pairs flagged by the battery QC of b3_common.py (N5 overlap, grammar, a/an agreement) are dropped
(declared). K enters selection only as symmetric floors. rmdevk_j: --judge-sample pairs without D1/D0, equal
allocation over operators (water-filling), seeded. X3/X4 are re-applied with bench_exclusion.jsonl as it is now
(r_mdev_reserve.late_exclusion; study rows are mapped through the MIMIC-CXR split CSV, --mimic-cxr-dir or --split-csv):
an excluded reference stops the run (exit 4), excluded corpus sections give no E2 donor and no device sentence.
Counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  r_mdev_k.py --mimic-cxr-dir DIR --seed 20261102 --judge-sample 1500
Writes manifests rmdevk.jsonl (JL2 form, with the reference and candidate texts e_eval's oracle kinds read) and
renum_mdevk.jsonl (ENUM form), private/JUN2/mdev/k_truth.jsonl,
judge_mdevk_j.jsonl and judge_mdev.jsonl (= judge_mdev_pairs.jsonl + judge_mdevk_j.jsonl), results/JUN2/R1b_mdev_k.json."""
import os, sys, re, json, random, difflib, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J, atoms as A, battery_ops as B, r_mdev_reserve as RV  # noqa: E402
WORK = _paths.WORK; P = f'{WORK}/private/JUN2'
H = lambda s: hashlib.sha256(('jun2|' + s).encode()).hexdigest()[:16]
K_CATS = {'E1_delete': ['2'], 'E2_insert': ['1'], 'E3_neg_to_pos': ['1'], 'E4_pos_to_neg': ['2'], 'E5_laterality': ['3'], 'E6_severity': ['4'],
          'E7_measurement': ['4'], 'E8_temporal': ['5/6'], 'C2same': ['3', '4'], 'D1_devpos': ['3']}
K_CONVENTIONS = {'C2same': '2 (ReXVal categories 3 and 4: one location and one severity error)', 'E7_measurement': '1 (category 4: size)',
                 'E8_temporal': '1 (category 5 or 6: comparison)', 'E3_neg_to_pos': '1 (category 1)', 'E4_pos_to_neg': '1 (category 2)',
                 'C2_C3': 'sum of the components', 'nulls': '0', 'D1_D0': 'reported only (aligner v2 tip classes)'}
REPORTED_ONLY = ('D1_devpos', 'D0_devpos_null')
DEV = [('tracheostomy tube', r'\btracheostomy(?: tube)?\b'), ('endotracheal tube', r'\b(?:endotracheal tube|et tube|ett)\b'),
       ('enteric tube', r'\b(?:(?:enteric|nasogastric|orogastric|feeding|gastric|ng|og|dobhoff|dubhoff) tube|dobhoff|dubhoff)\b'),
       ('pulmonary artery catheter', r'\b(?:swan[- ]ganz|pulmonary artery|pa) catheter\b'),
       ('picc', r'\b(?:picc(?: line)?|peripherally inserted central (?:venous )?catheter)\b'),
       ('central venous catheter', r'\b(?:central venous (?:catheter|line)|central line|cvc|(?:internal jugular|ij|subclavian)(?: central)?(?: venous)? (?:catheter|line))\b')]
DEV_CODE = {'tracheostomy tube': 'trach', 'endotracheal tube': 'ett', 'enteric tube': 'enteric', 'pulmonary artery catheter': 'pac',
            'picc': 'picc', 'central venous catheter': 'cvc'}
SIDE = re.compile(r'\b(left|right|bilateral)\b', re.I)
GRAM = re.compile(r'\b(?:is|are) (?:no )?[a-z ]+ (?:is|are) (?:seen|identified|present|noted)\b')


def device(s):
    """(device, tip-position class) of a positive sentence that names exactly one device and no finding, else None."""
    if not B.is_positive(s) or B.has_finding(s): return None
    t = s.lower(); hits = sorted((m.start(), -m.end(), f) for f, p in DEV for m in re.finditer(p, t))
    keep = []
    for st, ne, f in hits:
        if not keep or st >= keep[-1][1]: keep.append((st, -ne, f))
    if len({f for _, _, f in keep}) != 1: return None
    f = keep[0][2]; pos = A.dev_pos(f, t[keep[-1][1]:])
    return (f, pos) if pos else None


def sig(s):
    return (frozenset(x.lower() for x in SIDE.findall(s)), frozenset(x.lower() for x in B.TEMPRE.findall(s)))


def op_c2same(sents, rng, ctx):
    """E5 laterality and E6 severity applied to the same sentence (each operator's own applicability rules)."""
    ok = []
    for i, s in enumerate(sents):
        r1 = B.op_laterality_swap([s], random.Random(0), ctx)
        r2 = r1 and B.op_severity_change(r1[0], random.Random(0), ctx)
        if r2: ok.append((i, r2[0][0]))
    if not ok: return None
    i, new = rng.choice(ok)
    return sents[:i] + [new] + sents[i + 1:], i, i, 'location+severity'


def pair(op, sents, new, ri, ci, n, components):
    rs, cs = B.spans(sents), B.spans(new)
    return {'op': op, 'family': 'error' if n else 'null', 'category': '+'.join(components), 'n_errors': n, 'components': components,
            'reference': B.join(sents), 'candidate': B.join(new), 'ref_spans': [list(rs[ri])] if ri is not None else [],
            'cand_spans': [list(cs[ci])] if ci is not None else []}


def device_pairs(sents, rng, pool):
    """At most one D1 and one D0 pair: a device sentence chosen by rng, its donor drawn from the matching pool."""
    out, idx = [], [(i, d) for i, s in enumerate(sents) for d in [device(s)] if d]
    for op, n in (('D1_devpos', 1), ('D0_devpos_null', 0)):
        opts = []
        for i, (f, pos) in idx:
            ds = [t for t, p2, g in pool.get(f, []) if g == sig(sents[i]) and t != sents[i] and ((not A._pos_ok(f, pos, p2)) if n else p2 == pos)]
            if ds: opts.append((i, ds))
        if not opts: continue
        i, ds = rng.choice(opts); new = sents[:i] + [rng.choice(ds)] + sents[i + 1:]
        if len(B.split_sentences(B.join(new))) != len(sents): continue
        out.append(pair(op, sents, new, i, i, n, [op]))
    return out


def qc(p):
    """b3_common.py battery QC flags: N5 overlap with the reference, the grammar pattern, a/an agreement at an edit."""
    f = []
    if p['op'].startswith('N5'):
        added = B.split_sentences(p['candidate'])[-1]
        if any(s == added and keys & set(B.words(p['reference'])) for s, keys in B.PAD): f.append('n5')
    if GRAM.search(p['candidate']): f.append('grammar')
    ch = [(c, d) for tag, _, _, c, d in difflib.SequenceMatcher(None, p['reference'], p['candidate'], autojunk=False).get_opcodes() if tag in ('replace', 'insert')]
    for m in re.finditer(r'\b(?:a|an)\s+([A-Za-z]+)', p['candidate'], re.I):
        if any(m.start(1) < d and m.end(1) > c for c, d in ch) and B.article_breaks(p['candidate'][:m.start(1)], m.group(1)): f.append('article'); break
    return f


def allocate(sizes, total):
    """Equal allocation over operators; an operator with fewer pairs gives its remainder to the others."""
    alloc, left, rem = {}, dict(sizes), total
    while left:
        share = rem // len(left); small = {o: n for o, n in left.items() if n <= share}
        if not small:
            extra = rem - share * len(left)
            for i, o in enumerate(sorted(left)): alloc[o] = share + (i < extra)
            break
        for o, n in small.items(): alloc[o] = n; rem -= n; del left[o]
    return alloc


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261102); ap.add_argument('--judge-sample', type=int, default=1500)
    ap.add_argument('--dev-max', type=int, default=400); ap.add_argument('--donors', type=int, default=5000)
    ap.add_argument('--sections', default=f'{P}/mdev/reserve_sections.jsonl'); ap.add_argument('--refs', default=f'{P}/mdev/mdev_refs.jsonl')
    ap.add_argument('--manifest-dir', default=f'{P}/manifests'); ap.add_argument('--mdev-dir', default=f'{P}/mdev')
    ap.add_argument('--bench', default=f'{P}/mdev/bench_exclusion.jsonl'); RV.mimic_args(ap)
    ap.add_argument('--agg', default=f'{WORK}/results/JUN2/R1b_mdev_k.json')
    a = ap.parse_args()
    a.split_csv = RV.mimic_file(a, a.split_csv, 'mimic-cxr-2.0.0-split.csv')
    load = lambda p: [json.loads(l) for l in open(p) if l.strip()]
    secs, refs = load(a.sections), [r for r in load(a.refs) if r['part'] == 'main']
    if not os.path.exists(a.bench): raise SystemExit('bench_exclusion.jsonl missing (X3/X4 input)')
    late = RV.late_exclusion(a.bench, a.split_csv); sec = {s['uid']: s for s in secs}
    hit = sum(RV.late_hit(sec.get(r['ref_uid']) or {'pk': r['pk'], 'text': r['text']}, late) for r in refs)
    if hit: safeio.agg(step='R1_k', check='late_exclusion', status='stopped_reference_excluded', n=hit); raise SystemExit(4)
    corpus = [s for s in secs if s['half'] == 'corpus' and not RV.late_hit(s, late)]
    lrep = {'bench_sha256': late['sha256'], **late['counts'], 'references_excluded': 0,
            'corpus_sections_dropped': sum(s['half'] == 'corpus' for s in secs) - len(corpus)}
    donors = sorted({(s['pk'], t) for s in corpus for t in B.split_sentences(s['text']) if B.donor_ok(t)})
    random.Random(a.seed).shuffle(donors); donors = [{'subject': pk, 'text': t} for pk, t in donors[:a.donors]]
    pool = collections.defaultdict(list)
    for t in sorted({t for s in corpus for t in B.split_sentences(s['text'])}):
        d = device(t)
        if d and t.rstrip()[-1:] in '.!?' and re.match(r'[A-Z]', t): pool[d[0]].append((t, d[1], sig(t)))
    built, drop, kept, nref = collections.Counter(), collections.Counter(), [], 0
    for r in sorted(refs, key=lambda r: r['ref_uid']):
        t = r['text']; sents = B.split_sentences(t)
        if not (20 <= len(t.split()) <= 150 and len(sents) >= 2 and t.count('___') <= 3): continue
        nref += 1; seed = f"{a.seed}|k|{r['ref_uid']}"; ctx = {'donors': donors, 'subject': r['pk']}
        ps = B.make_pairs(t, seed, ctx)
        for k in (2, 3):
            c = B.make_compound(t, seed, ctx, k)
            if c: ps.append(c)
        c = op_c2same(sents, random.Random(f'{seed}|C2same'), ctx)
        if c: ps.append(pair('C2same', sents, c[0], c[1], c[2], 2, ['E5_laterality', 'E6_severity']))
        ps += device_pairs(sents, random.Random(f'{seed}|dev'), pool)
        for p in ps:
            built[p['op']] += 1; f = qc(p)
            for x in f: drop[f"{p['op']}.{x}"] += 1
            if f: continue
            comps = p.get('components') or [p['op']]
            kept.append({**p, 'pair_uid': 'mdevk:' + H(f"k|{r['ref_uid']}|{p['op']}"), 'ref_uid': r['ref_uid'], 'view': r['view'],
                         'cats': [c for x in comps for c in K_CATS.get(x, [])]})
    for op in REPORTED_ONLY:                                     # cap the reported-only device pairs
        xs = sorted((p for p in kept if p['op'] == op), key=lambda p: p['pair_uid']); random.Random(f'{a.seed}|{op}').shuffle(xs)
        drop[f'{op}.cap'] += max(0, len(xs) - a.dev_max); cut = {p['pair_uid'] for p in xs[a.dev_max:]}
        kept = [p for p in kept if p['pair_uid'] not in cut]
    byop = collections.defaultdict(list)
    for p in kept:
        if p['op'] not in REPORTED_ONLY: byop[p['op']].append(p['pair_uid'])
    alloc = allocate({o: len(v) for o, v in byop.items()}, a.judge_sample); judge = set()
    for o, v in sorted(byop.items()):
        v = sorted(v); random.Random(f'{a.seed}|kj|{o}').shuffle(v); judge.update(v[:alloc[o]])
    M, D, jl, en, tr, jk = a.manifest_dir, a.mdev_dir, [], [], [], []
    for p in sorted(kept, key=lambda p: p['pair_uid']):
        text, nr, nc = J.format_input(p['reference'], p['candidate'])
        jl.append({'pair_uid': p['pair_uid'], 'jun_input': text, 'n_ref_sent': nr, 'n_cand_sent': nc, 'op': p['op'], 'cluster': p['ref_uid'],
                   'reference': p['reference'], 'candidate': p['candidate']})
        en.append({'pair_uid': p['pair_uid'], 'reference': ' '.join(J.segment(p['reference'])), 'candidate': ' '.join(J.segment(p['candidate']))})
        tr.append({'pair_uid': p['pair_uid'], 'op': p['op'], 'family': p['family'], 'n_errors': p['n_errors'], 'cats': p['cats'],
                   'components': p.get('components') or [p['op']], 'ref_uid': p['ref_uid'], 'cluster': p['ref_uid'], 'view': p['view'],
                   'reported_only': p['op'] in REPORTED_ONLY, 'judge': p['pair_uid'] in judge})
        if p['pair_uid'] in judge: jk.append({'pair_uid': p['pair_uid'], 'reference': p['reference'], 'candidate': p['candidate']})
    jp = f'{D}/judge_mdev_pairs.jsonl'
    if not os.path.exists(jp): raise SystemExit('judge_mdev_pairs.jsonl missing: run r_mdev_build.py build first')
    for path, rs in ((f'{M}/rmdevk.jsonl', jl), (f'{M}/renum_mdevk.jsonl', en), (f'{D}/k_truth.jsonl', tr), (f'{D}/judge_mdevk_j.jsonl', jk),
                     (f'{D}/judge_mdev.jsonl', load(jp) + jk)):
        safeio.write_private(path, rs)
    ops = sorted({p['op'] for p in kept} | set(built))
    res = {'references': len(refs), 'references_battery_filter': nref, 'donors': len(donors), 'device_pool': {DEV_CODE[k]: len(v) for k, v in sorted(pool.items())},
           'built': dict(built), 'qc_dropped': dict(drop), 'kept': {o: sum(p['op'] == o for p in kept) for o in ops}, 'pairs': len(kept),
           'judge_sample': {o: alloc.get(o, 0) for o in ops if o not in REPORTED_ONLY}, 'judge_pairs': len(judge),
           'truth_counts': {str(k): v for k, v in sorted(collections.Counter(p['n_errors'] for p in kept).items())},
           'k_cats': K_CATS, 'k_truth_conventions': K_CONVENTIONS, 'reported_only': list(REPORTED_ONLY), 'seed': a.seed, 'late_exclusion': lrep,
           'files_sha256': {os.path.basename(p): safeio.sha256_file(p) for p in (f'{M}/rmdevk.jsonl', f'{M}/renum_mdevk.jsonl', f'{D}/k_truth.jsonl', f'{D}/judge_mdevk_j.jsonl', f'{D}/judge_mdev.jsonl')},
           'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    safeio.write_agg(a.agg, res)
    for o in ops: safeio.agg(step='R1_k', variant=o, built=built[o], kept=res['kept'][o], judge=alloc.get(o, 0))
    safeio.agg(step='R1_k', refs=nref, pairs=len(kept), judge=len(judge), donors=len(donors))


if __name__ == '__main__':
    main()
