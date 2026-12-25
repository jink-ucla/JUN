"""Item-table loader and Evaluator with the shared cluster bootstrap (B = 10000, seed 20261003). CPU only; never prints
text. load_items_from() reads an item table (MDEV items or the official items of m_official_items.py). Evaluator computes
pooled / within-reference Kendall tau-b with the cluster bootstrap of cluster_bootstrap.py, one weight matrix per (dataset,
row set), shared by every system on the same rows (paired differences)."""
import os, re, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
from cluster_bootstrap import bootstrap_tau, weights_for  # noqa: E402
B, SEED = 10000, 20261003


def load_items_from(path):
    """{pair id: row} of an item table: one JSON row per pair with 'id' (or 'pair_uid'), 'dataset', 'cluster' and any
    targets ('y', 'y_sig', 'y_panel', ...; 'y' and 'y_sig' default to None): MDEV items (under private/JUN2/mdev, every
    dataset 'rmdev*') or the official items (benchmark labels)."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    items = {}
    for r in rows:
        items[r['id'] if 'id' in r else r['pair_uid']] = {'y': None, 'y_sig': None, **{k: v for k, v in r.items() if k not in ('id', 'pair_uid')}}
    return items


def members(items, ds):
    return [k for k, v in items.items() if v['dataset'] == ds]


def load_field(path, field, need_available=True):
    out = {}
    if not os.path.exists(path): return out
    for l in open(path):
        r = json.loads(l)
        v = r.get(field) if (r.get('available') or not need_available) else None
        out[r['pair_uid']] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    return out


class Evaluator:
    """One W per (dataset, row set); every system on the same rows shares it (paired differences)."""
    def __init__(self, items):
        self.items = items; self._w = {}

    def rows(self, ds, systems, target='y'):
        ids = [k for k in members(self.items, ds) if self.items[k][target] is not None
               and all(s.get(k) is not None for s in systems)]
        return sorted(ids)

    def W(self, ds, ids):
        key = (ds, tuple(ids))
        if key not in self._w:
            groups = [self.items[k]['cluster'] for k in ids]
            self._w[key] = weights_for(groups, B, SEED)
        return self._w[key]

    def tau(self, ds, sysd, ids=None, target='y', within=False):
        ids = ids if ids is not None else self.rows(ds, [sysd], target)
        if len(ids) < 3: return {'estimate': None, 'ci95': [None, None], 'n': len(ids)}, None
        x = np.array([sysd[k] for k in ids], float); y = np.array([self.items[k][target] for k in ids], float)
        g = [self.items[k]['cluster'] for k in ids]
        if within and len(set(g)) == len(g):
            return {'estimate': None, 'ci95': [None, None], 'n': len(ids)}, None
        res, draws = bootstrap_tau(x, y, g, self.W(ds, ids), within=within)
        return {'estimate': res['estimate'], 'ci95': res['ci95'], 'n': len(ids)}, draws

    def diff(self, ds, a, b, target='y', within=False):
        ids = self.rows(ds, [a, b], target)
        ra, da = self.tau(ds, a, ids, target, within); rb, db = self.tau(ds, b, ids, target, within)
        if da is None or db is None: return None
        d = da - db; d = d[np.isfinite(d)]
        return {'estimate': ra['estimate'] - rb['estimate'], 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                'p_le0': float(np.mean(d <= 0)), 'n': len(ids), 'a': ra['estimate'], 'b': rb['estimate']}


def mean_of(dicts, min_k=1):
    keys = set().union(*[d.keys() for d in dicts]); out = {}
    for k in keys:
        v = [d[k] for d in dicts if d.get(k) is not None]
        out[k] = float(np.mean(v)) if len(v) >= min_k else None
    return out


def fmt(r):
    if r is None or r.get('estimate') is None: return 'est=none'
    lo, hi = r['ci95']
    return f"est={r['estimate']:.4f} lo={lo:.4f} hi={hi:.4f} n={r['n']}"


def _norm(s):
    return re.sub(r'\s+', ' ', (s or '').lower()).strip()


def item_counts(scores_path, manifest_path):
    """Per-row alternative counts from an enum scores file (private item lists): items whose every quote occurs
    verbatim in one of the two reports ('verified'), and distinct (category, quotes) listings ('dedup')."""
    texts = {}
    for l in open(manifest_path):
        r = json.loads(l); texts[r['pair_uid']] = (_norm(r['reference']), _norm(r['candidate']))
    ver, ded = {}, {}
    for l in open(scores_path):
        r = json.loads(l); k = r['pair_uid']
        if not r.get('available') or k not in texts:
            ver[k] = ded[k] = None; continue
        ref, cand = texts[k]; its = r.get('items') or []
        ver[k] = float(sum(1 for it in its if it['quotes'] and all(_norm(q) in ref or _norm(q) in cand for q in it['quotes'])))
        ded[k] = float(len({(it['category'], tuple(sorted(_norm(q) for q in it['quotes']))) for it in its}))
    return ver, ded


_LOCW = set('left right bilateral bibasilar basilar basal base bases upper lower middle mid apical apex apices lingula lingular retrocardiac '
            'perihilar hilar lobe lobes zone zones lateral medial anterior posterior side sided unilateral both'.split())
_SEVW = set('small large tiny minimal mild moderate severe marked extensive trace slight slightly increased decreased new worsening '
            'worsened improving improved enlarged prominent subtle little minimally moderately mildly'.split())
_STOPW = set('the a an of in at and or with without is are was were be there no not seen noted to from on this that which has have'.split())


def _core(qs):
    toks = set()
    for q in qs: toks |= set(re.findall(r'[a-z]+', q.lower()))
    return {t for t in toks if t not in _LOCW and t not in _SEVW and t not in _STOPW and len(t) > 2}


def ceu_counts(scores_path, thr=0.5):
    """Canonical error units: an A item and a B item of one pair whose quotes share their finding words (Jaccard >= thr
    after removing location, severity and stop words) are one location/severity error, not two. Returns {pair: count}."""
    out = {}
    for l in open(scores_path):
        r = json.loads(l); k = r['pair_uid']
        if not r.get('available'): out[k] = None; continue
        its = r.get('items') or []
        A = [_core(it['quotes']) for it in its if it['category'] == 'A']
        Bs = [_core(it['quotes']) for it in its if it['category'] == 'B']
        used, merged = set(), 0
        for a in A:
            best, bj = None, thr
            for j, b in enumerate(Bs):
                if j in used or not a or not b: continue
                jac = len(a & b) / len(a | b)
                if jac >= bj: best, bj = j, jac
            if best is not None: used.add(best); merged += 1
        out[k] = float(len(its) - merged)
    return out
