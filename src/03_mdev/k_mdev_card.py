#!/usr/bin/env python3
"""JUN2 MDEV resemblance card (CPU, private; run after the configuration is frozen: it informs no choice). Label-free
numbers that put each MDEV view beside the official set it imitates: I (rmdev_imp) beside ReXVal (200 pairs), E
(rmdev_fnd) beside RadEval Expert (624), X (rmdev_lc) beside RadEvalX (100). The official side reads only
official_membership.jsonl, the dev924 texts and the judges' stored outputs on those pairs, never a label; its clusters are
the distinct reference texts. Blocks:
  A structure: references, pairs, candidates per reference, lower-case share, identical-to-reference share, maximum reuse
    of a candidate text, share of references with a repeated candidate
  B text shape: words and sentences (jun2lib.segment) of references and candidates, p10/p25/p50/p75/p90
  C pair similarity: word Jaccard (always); with --sims-mdev/--sims-bench files from one code on both sides (pair_uid
    plus metric fields), their quantiles too
  D automatic counts per judge (ENUM: number of discrepancies; DIRECT: first integer): parse share, mean, SD,
    p10/p50/p90, zero share, share >= 5; ENUM category shares A-F and significant share
  E judge-judge agreement: pooled and within-reference tau-b
  F two-sample summaries: Kolmogorov-Smirnov distance with a 95% cluster-bootstrap interval, and a 5-fold grouped
    cross-validated domain AUC (logistic regression on the label-free features)
Flags (reported and disclosed, MDEV never changed): median words differ > 20%, a count mean > 30%, a
zero share > 10 points, a judge-judge tau-b > 0.10, AUC > 0.75. Every cell covers >= 5 pairs. Writes
results/JUN2/MDEV_RESEMBLANCE.json; prints counts only. MDEV texts: judge_mdev.jsonl and, after the MDEV extension,
judge_mdevx_pairs.jsonl (the texts the judges saw).
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  k_mdev_card.py [--judge NAME=MDEV_GLOB:BENCH_GLOB ...] [--sims-mdev F --sims-bench F] [--B 1000]
NAME ends in e (ENUM) or d (DIRECT); globs are relative to $JUN_WORK. Defaults (JUDGES): MDEV outputs
private/JUN2/mdev/raw/<judge>.*, dev924 outputs private/B/{Q27,G31,Q32}/dev924.*; --judge adds or replaces one."""
import os, re, sys, glob, json, argparse, itertools
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import kendalltau, ks_2samp  # noqa: E402
import safeio, gen_parse as SP, jun2lib as J  # noqa: E402
WORK = _paths.WORK; PRIV, RES = f'{WORK}/private', f'{WORK}/results/JUN2'
PAIRS = {'imp': 'rexval200', 'fnd': 'expert624', 'lc': 'radevalx100'}
JUDGES = {'q27e': ('private/JUN2/mdev/raw/q27.enum.run1.jsonl', 'private/B/Q27/dev924.enum.raw.jsonl'),       # relative to $JUN_WORK
          'g31e': ('private/JUN2/mdev/raw/g31.enum.*.jsonl', 'private/B/G31/dev924.enum.*raw.jsonl'),
          'g31d': ('private/JUN2/mdev/raw/g31.direct.*.jsonl', 'private/B/G31/dev924.direct.*raw.jsonl'),
          'q32e': ('private/JUN2/mdev/raw/q32.enum*.jsonl', 'private/B/Q32/dev924.enum.raw.jsonl'),
          'q32d': ('private/JUN2/mdev/raw/q32.direct*.jsonl', 'private/B/Q32/dev924.direct.raw.jsonl')}
QS, MIN_N, SEED = (10, 25, 50, 75, 90), 5, 20261102
r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
norm = lambda t: ' '.join(re.findall(r'[a-z0-9]+', (t or '').lower()))


def quant(x):
    x = np.asarray([v for v in x if v is not None], float)
    return {f'p{q}': r4(np.percentile(x, q)) for q in QS} if len(x) >= MIN_N else None


def side(rows):
    """rows: [(pair_uid, cluster, reference, candidate)] -> block A and B numbers and per-pair features."""
    by = {}
    for u, c, r, k in rows: by.setdefault(c, []).append((u, r, k))
    reuse = {}
    for c, ps in by.items():
        for t in {norm(k) for _, _, k in ps}: reuse[t] = reuse.get(t, 0) + 1
    A = {'references': len(by), 'pairs': len(rows), 'cands_per_ref_mean': r4(len(rows) / max(len(by), 1)),
         'cands_per_ref_max': max((len(v) for v in by.values()), default=0),
         'lower_case_share': r4(np.mean([not re.search(r'[A-Z]', r + k) for _, _, r, k in rows])) if len(rows) >= MIN_N else None,
         'identical_share': r4(np.mean([norm(r) == norm(k) for _, _, r, k in rows])) if len(rows) >= MIN_N else None,
         'max_reuse': max(reuse.values(), default=0),
         'repeated_candidate_ref_share': r4(np.mean([len({norm(k) for _, _, k in v}) < len(v) for v in by.values()])) if len(by) >= MIN_N else None}
    refs = {c: v[0][1] for c, v in by.items()}
    B = {'ref_words': quant([len(t.split()) for t in refs.values()]), 'ref_sents': quant([len(J.segment(t)) for t in refs.values()]),
         'cand_words': quant([len(k.split()) for *_, k in rows]), 'cand_sents': quant([len(J.segment(k)) for *_, k in rows])}
    jac = lambda a, b: len(set(norm(a).split()) & set(norm(b).split())) / max(len(set(norm(a).split()) | set(norm(b).split())), 1)
    F = {u: {'ref_words': len(r.split()), 'cand_words': len(k.split()), 'ref_sents': len(J.segment(r)), 'cand_sents': len(J.segment(k)),
             'lower': float(not re.search(r'[A-Z]', r + k)), 'jaccard': jac(r, k), 'cluster': c} for u, c, r, k in rows}
    return A, B, F


def judge_counts(pat, ids, enum):
    """{pair_uid: count or None (unparseable)} over the files of one judge (the first parsed output of a pair wins), and
    for ENUM judges the category and significant counts of the parsed lists."""
    out, cats = {}, {}
    for p in sorted(glob.glob(os.path.join(WORK, pat))):
        for l in open(p):
            r = json.loads(l); u = r.get('pair_uid')
            if u not in ids or out.get(u) is not None or not r.get('gens'): continue
            t = r['gens'][0].get('text') or ''
            if enum:
                e = SP.enumerate_items(t); out[u] = float(e['n_items']) if e else None
                for it in (e or {}).get('items', []):
                    cats[it['category']] = cats.get(it['category'], 0) + 1; cats['sig'] = cats.get('sig', 0) + it['significant']
            else:
                d = SP.direct_count(t); out[u] = None if d is None else float(d)
    return out, cats


def wtau(x, y, g):
    """Within-reference tau-b: Kendall pair statistics over pairs of candidates of one reference, pooled over references."""
    a = b = c = 0.0
    for k in set(g):
        i = [j for j, h in enumerate(g) if h == k]
        for p, q in itertools.combinations(i, 2):
            dx, dy = np.sign(x[p] - x[q]), np.sign(y[p] - y[q]); a += dx * dy; b += abs(dx); c += abs(dy)
    return a / np.sqrt(b * c) if b * c > 0 else None


def ks_ci(xm, gm, xb, gb, B, rng):
    """KS distance and a 95% interval from independent cluster resamples of both sides."""
    def draw(x, g):
        cl = sorted(set(g)); idx = {c: [i for i, h in enumerate(g) if h == c] for c in cl}
        pick = rng.choice(len(cl), len(cl)); return x[[i for j in pick for i in idx[cl[j]]]]
    xm, xb = np.asarray(xm, float), np.asarray(xb, float)
    if len(xm) < MIN_N or len(xb) < MIN_N: return None
    d = [ks_2samp(draw(xm, gm), draw(xb, gb)).statistic for _ in range(B)]
    return {'ks': r4(ks_2samp(xm, xb).statistic), 'ci95': [r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))]}


def domain_auc(Fm, Fb, feats):
    """5-fold grouped (by reference) cross-validated AUC of MDEV vs official from the label-free features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    rows = [(f, 1) for f in Fm.values()] + [(f, 0) for f in Fb.values()]
    rows = [(f, y) for f, y in rows if all(f.get(k) is not None for k in feats)]
    if sum(y for _, y in rows) < 5 * MIN_N or sum(1 - y for _, y in rows) < 5 * MIN_N: return None
    X = np.array([[f[k] for k in feats] for f, _ in rows]); y = np.array([y for _, y in rows])
    g = np.array([('m' if y_ else 'b') + str(f['cluster']) for f, y_ in rows]); p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return r4(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', default=f'{PRIV}/JUN2/mdev/rmdev_items.jsonl')
    ap.add_argument('--mdev-texts', default=f'{PRIV}/JUN2/mdev/judge_mdev.jsonl,{PRIV}/JUN2/mdev/judge_mdevx_pairs.jsonl',
                    help='comma-separated; missing files are skipped')
    ap.add_argument('--official', default=f'{PRIV}/JUN2/manifests/official_membership.jsonl'); ap.add_argument('--bench-texts', default=f'{PRIV}/manifests/dev924.jsonl')
    ap.add_argument('--judge', action='append', default=[]); ap.add_argument('--sims-mdev'); ap.add_argument('--sims-bench')
    ap.add_argument('--B', type=int, default=1000); a = ap.parse_args()
    safeio.require_private_runner()                                  # run after the freeze: the card informs no choice
    judges = dict(JUDGES); judges.update({x.split('=', 1)[0]: tuple(x.split('=', 1)[1].split(':', 1)) for x in a.judge})
    gone = [p for ps in judges.values() for p in ps if not glob.glob(os.path.join(WORK, p))]
    if gone: safeio.agg(step='mdev_card', judge_files_missing=len(gone), of=2 * len(judges))      # their readings are null in the card
    view = {}
    for l in open(a.items):
        r = json.loads(l); v = str(r.get('view') or r.get('dataset')); view[r.get('pair_uid') or r['id']] = (v[6:] if v.startswith('rmdev_') else v, str(r['cluster']))
    mtext = {r['pair_uid']: (r['reference'], r['candidate']) for f in a.mdev_texts.split(',') if f and os.path.exists(f)
             for r in map(json.loads, open(f)) if r['pair_uid'] in view}
    sets = {r['pair_uid']: r['set'] for r in map(json.loads, open(a.official))}
    btext = {r['pair_uid']: (r['reference'], r['candidate']) for r in map(json.loads, open(a.bench_texts)) if r['pair_uid'] in sets}
    sims = {}
    for s, f in (('mdev', a.sims_mdev), ('official', a.sims_bench)):
        if f: sims[s] = {r['pair_uid']: {k: v for k, v in r.items() if k != 'pair_uid' and isinstance(v, (int, float))} for r in map(json.loads, open(f))}
    rng = np.random.default_rng(SEED); card = {'pairs': PAIRS, 'blocks': {b: {} for b in 'ABCDEF'}, 'flags': []}
    cnt = {s: {j: judge_counts(p[i], set(mtext) if s == 'mdev' else set(btext), j.endswith('e')) for j, p in judges.items()}
           for i, s in enumerate(('mdev', 'official'))}
    for v, bset in PAIRS.items():
        rows = {'mdev': [(u, c, *mtext[u]) for u, (vv, c) in sorted(view.items()) if vv == v and u in mtext],
                'official': [(u, norm(btext[u][0]), *btext[u]) for u in sorted(btext) if sets[u] == bset]}
        res = {s: side(rs) for s, rs in rows.items()}
        for b, i in (('A', 0), ('B', 1)): card['blocks'][b][v] = {s: res[s][i] for s in res}
        F = {s: res[s][2] for s in res}
        C = {s: {'jaccard': quant([f['jaccard'] for f in F[s].values()])} for s in F}
        for s in sims:
            ms = sorted({k for u in F[s] for k in sims[s].get(u, {})})
            C[s].update({m: quant([sims[s][u].get(m) for u in F[s] if u in sims[s]]) for m in ms})
        card['blocks']['C'][v] = C
        Dv, Ev = {}, {}
        for s in F:
            Dv[s] = {}
            for j, (cn, cats) in cnt[s].items():
                x = [cn[u] for u in F[s] if u in cn]; ok = [z for z in x if z is not None]
                if len(ok) < MIN_N: Dv[s][j] = None; continue
                for u in F[s]: F[s][u][j] = cn.get(u)
                d = {'n': len(ok), 'parse_share': r4(len(ok) / max(len(x), 1)), 'mean': r4(np.mean(ok)), 'sd': r4(np.std(ok)),
                     'p10': r4(np.percentile(ok, 10)), 'p50': r4(np.percentile(ok, 50)), 'p90': r4(np.percentile(ok, 90)),
                     'zero_share': r4(np.mean(np.array(ok) == 0)), 'ge5_share': r4(np.mean(np.array(ok) >= 5))}
                tot = sum(n for c_, n in cats.items() if c_ != 'sig')
                if j.endswith('e') and tot: d['categories'] = {c_: r4(n / tot) for c_, n in sorted(cats.items()) if c_ != 'sig'}; d['significant_share'] = r4(cats.get('sig', 0) / tot)
                Dv[s][j] = d
            Ev[s] = {}
            for j1, j2 in itertools.combinations(sorted(cnt[s]), 2):
                us = [u for u in F[s] if F[s][u].get(j1) is not None and F[s][u].get(j2) is not None]
                if len(us) < MIN_N: continue
                x, y = np.array([F[s][u][j1] for u in us]), np.array([F[s][u][j2] for u in us]); g = [F[s][u]['cluster'] for u in us]
                t = kendalltau(x, y).statistic
                Ev[s][f'{j1}-{j2}'] = {'pooled': r4(t), 'within': r4(wtau(x, y, g)) if len(set(g)) < len(g) else None}
        card['blocks']['D'][v], card['blocks']['E'][v] = Dv, Ev
        feats = ['ref_words', 'cand_words', 'ref_sents', 'cand_sents', 'lower', 'jaccard']
        Fv = {}
        for k in feats + sorted(cnt['mdev']):
            xm = [f.get(k) for f in F['mdev'].values()]; xb = [f.get(k) for f in F['official'].values()]
            gm = [f['cluster'] for f, z in zip(F['mdev'].values(), xm) if z is not None]; gb = [f['cluster'] for f, z in zip(F['official'].values(), xb) if z is not None]
            Fv[k] = ks_ci([z for z in xm if z is not None], gm, [z for z in xb if z is not None], gb, a.B, rng)
        both = [j for j in sorted(cnt['mdev']) if Dv['mdev'].get(j) and Dv['official'].get(j)]
        Fv['domain_auc'] = domain_auc(F['mdev'], F['official'], feats + both)
        card['blocks']['F'][v] = Fv
        # flags (reported only)
        m, o = card['blocks']['B'][v]['mdev'], card['blocks']['B'][v]['official']
        for k in ('ref_words', 'cand_words'):
            if m[k] and o[k] and o[k]['p50'] and abs(m[k]['p50'] - o[k]['p50']) > 0.2 * o[k]['p50']: card['flags'].append(f'{v}:{k}_median')
        for j in both:
            dm, do = Dv['mdev'][j], Dv['official'][j]
            if do['mean'] and abs(dm['mean'] - do['mean']) > 0.3 * do['mean']: card['flags'].append(f'{v}:{j}_mean')
            if abs(dm['zero_share'] - do['zero_share']) > 0.10: card['flags'].append(f'{v}:{j}_zero_share')
        for jj in sorted(set(Ev['mdev']) & set(Ev['official'])):
            if Ev['mdev'][jj]['pooled'] is not None and Ev['official'][jj]['pooled'] is not None and abs(Ev['mdev'][jj]['pooled'] - Ev['official'][jj]['pooled']) > 0.10:
                card['flags'].append(f'{v}:{jj}_tau')
        if Fv['domain_auc'] is not None and Fv['domain_auc'] > 0.75: card['flags'].append(f'{v}:domain_auc')
        safeio.agg(step='N2', dataset=v, mdev_pairs=len(rows['mdev']), official_pairs=len(rows['official']),
                  auc=Fv['domain_auc'] if Fv['domain_auc'] is not None else -9, flags=sum(f.startswith(v + ':') for f in card['flags']))
    card['n_flags'] = len(card['flags']); card['informs_no_choice'] = True
    safeio.write_agg(f'{RES}/MDEV_RESEMBLANCE.json', card)
    safeio.agg(step='N2', task='card', flags=card['n_flags'], judges=len(judges))


if __name__ == '__main__':
    main()
