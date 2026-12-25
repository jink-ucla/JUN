#!/usr/bin/env python3
"""JUN2 MDEV build (private). Pairs each reference of mdev_refs.jsonl
(r_mdev_reserve.py) with the exact top-1 R_corpus section of the same kind under each of ReXVal's four retrieval
metrics (Yu et al. 2023), computed as in the local RadEval 2.2.1 code, and writes the MDEV manifests.
  features (GPU, radeval environment: radeval 2.2.1 with its vendored bert_score, f1chexbert and radgraph): CheXbert CLS embeddings (f1chexbert get_embeddings) and RadGraph entity / relation sets
      (radgraph_radcliq: original radgraph model) of every reference and distinct corpus text, and the exact BERTScore F1
      (vendored bert_score: distilroberta-base, layer 5, no idf, unscaled; greedy_cos_idf) of every reference against
      the whole corpus of its kind, kept as top-K lists. Each part runs as its own resumable unit: the
      work is cut into fixed blocks (CheXbert 4,096 texts, RadGraph 1,000 texts, both in sha256 order; BERTScore 64
      references of one kind, in mdev_refs order), --shard i/n takes every n-th block, a finished block (its file holds
      exactly the expected texts / references, corpus and top-K) is skipped, and a RadGraph block also resumes line by
      line. Block contents do not depend on n, so any sharding gives the same numbers.
      r_mdev_build.py features --parts chexbert|bertscore|radgraph[,...] [--shard i/n] [--topk 128] [--device cuda] [--blocks ...]
  build (CPU): exact BLEU-2 (RadEval Bleu(n=2) per pair: whitespace tokens, closest-length brevity), CheXbert cosine and
      RadGraph F1 ((entity F1 + relation F1) / 2) over the whole corpus; BERTScore from the top-K lists. Per reference the
      metrics, in ReXVal's order (BLEU-2, BERTScore, CheXbert, RadGraph), each take their best text that this reference
      has not taken yet (dedup, normalised text) and that serves fewer than 3 references (reuse cap; main references
      first, in keyed-hash order); ties go to the smallest keyed hash; a RadGraph maximum of 0 takes the most frequent
      corpus text of that kind. An lc reference gets one metric by a seeded balanced permutation; lc texts are shown
      lower-cased. Main and extension (+50%) references are both retrieved; only the main ones form rmdev. It stops
      unless every expected feature block is there and current.
      r_mdev_build.py build --seed 20261102 [--cands imp:4,fnd:4,lc:1]
Both modes re-apply X3/X4 with bench_exclusion.jsonl as it is then (r_mdev_reserve.late_exclusion: official sets may be
ingested after the reserve was drawn): a corpus section of an excluded patient or study, or equal to a benchmark text,
leaves the corpus (counted); an excluded reference stops the run (exit 4). With the file the reserve used nothing
changes. Study rows of the exclusion file are mapped to patients through the MIMIC-CXR split CSV (--mimic-cxr-dir or
--split-csv, as for r_mdev_reserve.py).
Writes manifests rmdev{,_imp,_fnd,_lc}.jsonl (JL2 form, jun2lib.format_input, plus the presented reference and candidate
texts that e_eval's oracle kinds read), renum_mdev.jsonl (ENUM form), the rmdevx* extension files,
private/JUN2/mdev/{mdev_pairs,judge_mdev_pairs,judge_mdevx_pairs,atomize_mdev}.jsonl and results/JUN2/R1b_mdev_build.json;
features write private/JUN2/mdev/feat/<part>.*.{npz,jsonl} (restricted derived data: they stay under $JUN_WORK/private)
and results/JUN2/R1b_mdev_features_<part>[_s<i>of<n>].json. Counts only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, json, time, random, hashlib, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio, jun2lib as J, r_mdev_reserve as RV  # noqa: E402
from m_official_membership import text_sha256  # noqa: E402
WORK = _paths.WORK; P = f'{WORK}/private/JUN2'
METRICS = ('bleu2', 'bertscore', 'chexbert', 'radgraph')          # ReXVal's order
VIEW = {'imp': 'rmdev_imp', 'fnd': 'rmdev_fnd', 'lc': 'rmdev_lc'}
CAP, TINY, SMALL = 3, 1e-15, 1e-9                                   # reuse cap; BleuScorer constants
BLOCK = {'chexbert': 4096, 'radgraph': 1000, 'bertscore': 64}       # texts, texts, references per block (multiples of the batch)
KINDS = ('impression', 'findings')
H = lambda s: hashlib.sha256(('jun2|' + s).encode()).hexdigest()[:16]
Ht = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]           # atomiser key (m_oracle.py)
sha = lambda t: hashlib.sha256(t.encode()).hexdigest()


def Hk(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def corpus_table(secs, late=None):
    """Distinct corpus texts per kind, sorted by sha256: text, sha, freq (sections), key (normalised text), v1text; corpus
    sections the current exclusion file excludes (late) are left out and counted."""
    d, drop = {k: {} for k in KINDS}, collections.Counter()
    for s in secs:
        if s['half'] != 'corpus': continue
        if late is not None and RV.late_hit(s, late): drop[s['kind']] += 1; continue
        c = d[s['kind']].setdefault(s['text'], {'text': s['text'], 'sha': sha(s['text']), 'freq': 0, 'key': s['key'], 'v1text': False, 'pks': set()})
        c['freq'] += 1; c['v1text'] |= s['v1text']; c['pks'].add(s['pk'])
    return {k: sorted(v.values(), key=lambda c: c['sha']) for k, v in d.items()}, dict(drop)


def late_check(a, secs, refs, step):
    """X3/X4 with the current exclusion file: stop (exit 4) if a reference is excluded; else the sets for corpus_table."""
    if not os.path.exists(a.bench): raise SystemExit('bench_exclusion.jsonl missing (X3/X4 input)')
    late = RV.late_exclusion(a.bench, a.split_csv); sec = {s['uid']: s for s in secs}
    hit = sum(RV.late_hit(sec.get(r['ref_uid']) or {'pk': r['pk'], 'text': r['text']}, late) for r in refs)
    rep = {'bench_sha256': late['sha256'], **late['counts'], 'references_excluded': hit}
    if hit:
        safeio.agg(step=step, check='late_exclusion', status='stopped_reference_excluded', n=hit)
        if step == 'R1_build': safeio.write_agg(a.agg, {'status': 'stopped', 'late_exclusion': rep})
        raise SystemExit(4)
    return late, rep


def save_npz(path, **arrs):
    safeio._under(path, 'private'); os.umask(0o077); os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.part.npz'; np.savez(tmp, **arrs); os.chmod(tmp, 0o600); os.replace(tmp, path)


def block_sizes(spec):
    """--blocks part:size,... over BLOCK. The defaults are multiples of the embedding batch (64), so every batch is the one a
    single unsharded pass would form; other sizes are for synthetic tests. features and build must use the same sizes."""
    b = dict(BLOCK, **{k: int(v) for k, v in (x.split(':') for x in spec.split(',') if x)})
    if set(b) != set(BLOCK) or min(b.values()) < 1: raise SystemExit('--blocks names chexbert, radgraph and bertscore with sizes >= 1')
    return b


def text_blocks(T, refs, B):
    """The CheXbert / RadGraph work: every reference and distinct corpus text in sha256 order, cut into fixed blocks."""
    texts = sorted({c['text'] for k in T for c in T[k]} | {r['text'] for r in refs}, key=sha)
    return {part: [texts[i:i + B[part]] for i in range(0, len(texts), B[part])] for part in ('chexbert', 'radgraph')}


def ref_blocks(T, refs, B):
    """The BERTScore work: [(kind, block index, references, corpus digest)] over the kinds with a corpus and references."""
    out = []
    for kind in KINDS:
        rk = [r for r in refs if r['kind'] == kind]
        if not T[kind] or not rk: continue
        dig = hashlib.sha256('\n'.join(c['sha'] for c in T[kind]).encode()).hexdigest()
        out += [(kind, k, rk[i:i + B['bertscore']], dig) for k, i in enumerate(range(0, len(rk), B['bertscore']))]
    return out


def fpath(fd, part, k, kind=None):
    return f"{fd}/{part}.{kind + '.' if kind else ''}b{k:04d}.{'jsonl' if part == 'radgraph' else 'npz'}"


def chexbert_ok(p, blk):
    if not os.path.exists(p): return False
    z = np.load(p, allow_pickle=False)
    return z['sha'].tolist() == [sha(t) for t in blk]


def bertscore_ok(p, rs, dig, topk=None):
    if not os.path.exists(p): return False
    z = np.load(p, allow_pickle=False)
    return z['ref'].tolist() == [r['ref_uid'] for r in rs] and str(z['corpus']) == dig and (topk is None or int(z['topk']) == topk)


def radgraph_rows(p, blk):
    """Rows of a RadGraph block file that belong to the block (a partial last line or rows of other texts are dropped)."""
    want, keep = {sha(t) for t in blk}, {}
    if os.path.exists(p):
        for l in open(p):
            try: r = json.loads(l)
            except Exception: break
            if r.get('sha') in want: keep.setdefault(r['sha'], r)
    return keep


# ------------------------------------------------------------------------------------------------ model backends (GPU)
def chexbert_backend(device):
    from radeval.metrics.f1chexbert.f1chexbert import F1CheXbert
    m = F1CheXbert(device=device, batch_size=64)
    return lambda texts: np.vstack(m.get_embeddings(list(texts))).astype(np.float32)


def radgraph_backend(device):
    from radeval.metrics.radgraph import RadGraph
    m = RadGraph(model_type='radgraph', cuda=int(device.split(':')[1]) if ':' in device else 0 if device.startswith('cuda') else -1)
    def ann(texts):
        out = m(list(texts))
        return [out.get(str(i), {}) for i in range(len(texts))]
    return ann


def bert_backend(device):
    """Per text: (L x D token embeddings, L-norm 1; L weights, 0 for <s> and </s>), as BERTScorer.score with idf off."""
    from radeval.metrics.bertscore._vendor.utils import get_tokenizer, get_model, get_bert_embedding
    tok = get_tokenizer('distilroberta-base', use_fast=True); model = get_model('distilroberta-base', 5).to(device).eval()
    idf = collections.defaultdict(lambda: 1.0); idf[tok.sep_token_id] = 0; idf[tok.cls_token_id] = 0
    def embed(texts):
        emb, mask, w = get_bert_embedding(list(texts), model, tok, idf, device=device)
        out = []
        for i in range(len(texts)):
            n = int(mask[i].sum()); e = emb[i, :n].float()
            out.append((e / e.norm(dim=-1, keepdim=True), w[i, :n].to(e.device).float()))
        return out
    return embed


BACKENDS = {'chexbert': chexbert_backend, 'radgraph': radgraph_backend, 'bert': bert_backend}


def rg_sets(out):
    """radgraph_radcliq._extract_entities / _extract_relations of one annotation (tokens are strings, so the tuple of
    characters there and the string here are equal exactly when the strings are)."""
    ents = out.get('entities', {}) or {}
    E = sorted({(e['tokens'], e['label']) for e in ents.values()})
    R = set()
    for e in ents.values():
        for rel, tgt in e.get('relations', []):
            t = ents.get(tgt)
            if t: R.add((e['tokens'], e['label'], t['tokens'], t['label'], rel))
    return [list(x) for x in E], [list(x) for x in sorted(R)]


def bert_pack(embs, chunk):
    """Corpus token embeddings padded per chunk of texts sorted by length: [(index array, E n x L x D, W n x L, mask)]."""
    import torch
    order = sorted(range(len(embs)), key=lambda i: embs[i][0].shape[0]); out = []
    for c0 in range(0, len(order), chunk):
        ix = order[c0:c0 + chunk]; L = max(embs[i][0].shape[0] for i in ix); D = embs[ix[0]][0].shape[1]; dev = embs[ix[0]][0].device
        Ec = torch.zeros(len(ix), L, D, device=dev); Wc = torch.zeros(len(ix), L, device=dev); Mc = torch.zeros(len(ix), L, dtype=torch.bool, device=dev)
        for r, i in enumerate(ix):
            n = embs[i][0].shape[0]; Ec[r, :n] = embs[i][0]; Wc[r, :n] = embs[i][1]; Mc[r, :n] = True
        out.append((torch.tensor(ix, device=dev), Ec, Wc, Mc))
    return out


def bert_f1(ref, packs, n):
    """Exact BERTScore F1 of one reference (hyp = corpus text) against every corpus text: greedy_cos_idf with idf off.
    Precision: mean over candidate tokens (weights 0 for <s>, </s>) of the max cosine over all reference tokens; recall:
    mean over reference tokens of the max over all candidate tokens; F = 2PR / (P + R), NaN -> 0."""
    import torch
    Er, wr = ref; F = torch.zeros(n, device=Er.device)
    for ix, Ec, Wc, Mc in packs:
        S = Ec @ Er.T                                              # n x Lc x Lr
        Pc = (S.max(2).values * Wc).sum(1) / Wc.sum(1)
        Rc = (S.masked_fill(~Mc[:, :, None], float('-inf')).max(1).values * wr).sum(1) / wr.sum()
        F[ix] = torch.nan_to_num(2 * Pc * Rc / (Pc + Rc), nan=0.0)
    return F


def features(a, secs, refs):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    late, lrep = late_check(a, secs, refs, 'R1_feat')
    T, dropped = corpus_table(secs, late); fd = a.feat_dir; os.makedirs(fd, exist_ok=True)
    si, sn = map(int, a.shard.split('/'))
    if not 0 <= si < sn: raise SystemExit('--shard i/n needs 0 <= i < n')
    B = block_sizes(a.blocks); tb, rb = text_blocks(T, refs, B), ref_blocks(T, refs, B)
    for part in a.parts.split(','):
        t0, res = time.time(), {'shard': a.shard, 'block_size': B[part], 'late_exclusion': {**lrep, 'corpus_sections_dropped': dropped}}
        if part == 'chexbert':
            mine = [k for k in range(len(tb[part])) if k % sn == si]
            todo = [k for k in mine if not chexbert_ok(fpath(fd, part, k), tb[part][k])]
            emb = BACKENDS['chexbert'](a.device) if todo else None; dim = None
            for k in todo:
                blk = tb[part][k]; X = np.vstack([emb(blk[i:i + 64]) for i in range(0, len(blk), 64)]); dim = int(X.shape[1])
                save_npz(fpath(fd, part, k), sha=np.array([sha(t) for t in blk]), emb=X)
            res.update(texts=sum(len(b) for b in tb[part]), dim=dim)
        elif part == 'bertscore':
            mine = [g for g in range(len(rb)) if g % sn == si]
            todo = [g for g in mine if not bertscore_ok(fpath(fd, part, rb[g][1], rb[g][0]), rb[g][2], rb[g][3], a.topk)]
            embed = BACKENDS['bert'](a.device) if todo else None
            for kind in KINDS:
                mk = [g for g in todo if rb[g][0] == kind]
                if not mk: continue
                corp = [c['text'] for c in T[kind]]
                bylen = sorted(range(len(corp)), key=lambda i: -len(corp[i].split(' '))); ce = [None] * len(corp)
                for b in range(0, len(bylen), 64):
                    for i, x in zip(bylen[b:b + 64], embed([corp[i] for i in bylen[b:b + 64]])): ce[i] = x
                packs = bert_pack(ce, a.chunk); del ce; k = min(a.topk, len(corp))
                for g in mk:
                    _, kb, rs, dig = rb[g]
                    idx, f1 = np.zeros((len(rs), k), np.int32), np.zeros((len(rs), k), np.float32)
                    for j, x in enumerate(embed([r['text'] for r in rs])):
                        v, i = torch.topk(bert_f1(x, packs, len(corp)), k)
                        idx[j], f1[j] = i.cpu().numpy(), v.cpu().numpy()
                    save_npz(fpath(fd, part, kb, kind), ref=np.array([r['ref_uid'] for r in rs]), idx=idx, f1=f1, corpus=np.array(dig), topk=np.array(a.topk))
                safeio.agg(step='R1_feat', task='bertscore', variant=kind, corpus=len(corp), blocks=len(mk), k=k)
            res.update(topk=a.topk, scoring='exact over the whole corpus of the kind')
        elif part == 'radgraph':
            mine = [k for k in range(len(tb[part])) if k % sn == si]
            have = {k: radgraph_rows(fpath(fd, part, k), tb[part][k]) for k in mine}
            todo = [k for k in mine if len(have[k]) < len(tb[part][k])]
            ann = BACKENDS['radgraph'](a.device) if todo else None; n = 0
            for k in todo:
                p = fpath(fd, part, k)
                safeio.write_private(p, [have[k][s] for s in sorted(have[k])])           # drops a partial line and stale rows
                rest = [t for t in tb[part][k] if sha(t) not in have[k]]
                for b in range(0, len(rest), 100):
                    batch = rest[b:b + 100]; rows = []
                    for t, o in zip(batch, ann(batch)):
                        e, r = rg_sets(o); rows.append({'sha': sha(t), 'e': e, 'r': r})
                    with open(p, 'a') as f:
                        for r in rows: f.write(json.dumps(r) + '\n')
                    os.chmod(p, 0o600); n += len(batch)
                safeio.agg(step='R1_feat', task='radgraph', shard=si, block=k, done=n, per_s=round(n / max(1e-9, time.time() - t0), 2))
            res.update(texts=sum(len(b) for b in tb[part]), annotated=n, per_s=round(n / max(1e-9, time.time() - t0), 2))
        else: raise SystemExit(f'unknown feature part {part}')
        nb = len(rb) if part == 'bertscore' else len(tb[part])
        res.update(blocks=nb, blocks_this_shard=len(mine), done_before=len(mine) - len(todo), computed=len(todo), seconds=round(time.time() - t0, 1))
        safeio.write_agg(f"{WORK}/results/JUN2/R1b_mdev_features_{part}{'_s%dof%d' % (si, sn) if sn > 1 else ''}.json", res)
        safeio.agg(step='R1_feat', task=part, shard=si, blocks=nb, mine=len(mine), skipped=len(mine) - len(todo), computed=len(todo))


def load_features(a, T, refs):
    """The feature blocks build needs, each checked against what it must hold; (chex, rg, bs per kind, digests per part)."""
    fd = a.feat_dir; B = block_sizes(a.blocks); tb, rb = text_blocks(T, refs, B), ref_blocks(T, refs, B); bad = collections.Counter()
    chex, rg, bs, dig = {}, {}, {k: {} for k in KINDS}, {}
    for k, blk in enumerate(tb['chexbert']):
        if not chexbert_ok(fpath(fd, 'chexbert', k), blk): bad['chexbert'] += 1; continue
        z = np.load(fpath(fd, 'chexbert', k), allow_pickle=False); chex.update(zip(z['sha'].tolist(), z['emb']))
    for k, blk in enumerate(tb['radgraph']):
        rows = radgraph_rows(fpath(fd, 'radgraph', k), blk)
        if len(rows) < len(blk): bad['radgraph'] += 1
        rg.update({s: (r['e'], r['r']) for s, r in rows.items()})
    for kind, kb, rs, d in rb:
        p = fpath(fd, 'bertscore', kb, kind)
        if not bertscore_ok(p, rs, d): bad['bertscore'] += 1; continue
        z = np.load(p, allow_pickle=False); bs[kind].update({u: (i, f) for u, i, f in zip(z['ref'].tolist(), z['idx'], z['f1'])})
    if bad: raise SystemExit('features missing or stale (rerun features for these parts): ' + ','.join(f'{k}={v}' for k, v in sorted(bad.items())))
    for part, fs in (('chexbert', [fpath(fd, 'chexbert', k) for k in range(len(tb['chexbert']))]), ('radgraph', [fpath(fd, 'radgraph', k) for k in range(len(tb['radgraph']))]),
                     ('bertscore', [fpath(fd, 'bertscore', kb, kind) for kind, kb, _, _ in rb])):
        dig[part] = hashlib.sha256(''.join(f'{os.path.basename(f)} {safeio.sha256_file(f)}\n' for f in fs).encode()).hexdigest(); dig[part + '_files'] = len(fs)
    dig['block_sizes'] = B
    return chex, rg, bs, dig


# ------------------------------------------------------------------------------------------------ exact metrics (CPU)
class Bleu2:
    """BLEU-2 of RadEval's Bleu(n=2) for one reference against every corpus text (hypothesis = corpus text)."""
    def __init__(self, texts):
        from scipy import sparse
        self.v1, self.v2, n = {}, {}, len(texts)
        r1, c1, d1, r2, c2, d2, ln = [], [], [], [], [], [], []
        for i, t in enumerate(texts):
            w = t.split(); ln.append(len(w))
            for g, k in collections.Counter(w).items(): r1.append(i); c1.append(self.v1.setdefault(g, len(self.v1))); d1.append(k)
            for g, k in collections.Counter(zip(w, w[1:])).items(): r2.append(i); c2.append(self.v2.setdefault(g, len(self.v2))); d2.append(k)
        self.M1 = sparse.csc_matrix((np.array(d1, float), (r1, c1)), shape=(n, max(1, len(self.v1))))
        self.M2 = sparse.csc_matrix((np.array(d2, float), (r2, c2)), shape=(n, max(1, len(self.v2))))
        self.tl = np.array(ln, float)

    @staticmethod
    def _clip(M, vocab, cnt):
        cols = [vocab[g] for g in cnt if g in vocab]
        if not cols: return np.zeros(M.shape[0])
        X = M[:, cols]; X.data = np.minimum(X.data, np.repeat(np.array([cnt[g] for g in cnt if g in vocab], float), np.diff(X.indptr)))
        return np.asarray(X.sum(axis=1)).ravel()

    def __call__(self, ref):
        w = ref.split(); rl = len(w)
        c1 = self._clip(self.M1, self.v1, collections.Counter(w)); c2 = self._clip(self.M2, self.v2, collections.Counter(zip(w, w[1:])))
        b = 1.0 * ((c1 + TINY) / (np.maximum(0, self.tl) + SMALL))
        b = (b * ((c2 + TINY) / (np.maximum(0, self.tl - 1) + SMALL))) ** 0.5
        ratio = (self.tl + TINY) / (rl + SMALL)
        with np.errstate(divide='ignore', over='ignore'):
            return np.where(ratio < 1, b * np.exp(1 - 1 / ratio), b)


def f1v(tp, n_test, n_ret):
    """radgraph_radcliq._compute_f1, vectorised in the same order of operations."""
    fp, fn = n_ret - tp, n_test - tp
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0); r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        return np.where(p + r > 0, 2 * p * r / (p + r), 0.0)


class Kind:
    """Exact metric vectors of one reference against the corpus of one section kind."""
    def __init__(self, corp, chex, rg, bs, seed):
        self.c = corp; self.N = len(corp)
        self.hrank = np.argsort(np.argsort([Hk(seed, 'tie', c['sha']) for c in corp])).astype(float)
        self.bleu = Bleu2([c['text'] for c in corp])
        X = np.array([chex[c['sha']] for c in corp], float); nx = np.linalg.norm(X, axis=1)
        self.X = np.divide(X, nx[:, None], out=np.zeros_like(X), where=nx[:, None] > 0)
        self.ne, self.nr, self.ie, self.ir = np.zeros(self.N), np.zeros(self.N), collections.defaultdict(list), collections.defaultdict(list)
        for j, c in enumerate(corp):
            e, r = rg[c['sha']]; self.ne[j], self.nr[j] = len(e), len(r)
            for x in e: self.ie[tuple(x)].append(j)
            for x in r: self.ir[tuple(x)].append(j)
        self.ie, self.ir = ({k: np.array(v) for k, v in d.items()} for d in (self.ie, self.ir))
        fk = collections.Counter()
        for c in corp: fk[c['key']] += c['freq']
        rep = {}
        for j, c in enumerate(corp):
            if c['key'] not in rep or (c['freq'], -self.hrank[j]) > (corp[rep[c['key']]]['freq'], -self.hrank[rep[c['key']]]): rep[c['key']] = j
        self.freq_order = sorted(rep.values(), key=lambda j: (-fk[corp[j]['key']], self.hrank[j]))
        self.bs = bs                                             # ref_uid -> (corpus indices, F1)

    def chexbert(self, e):
        e = np.asarray(e, float); n = np.linalg.norm(e)
        return self.X @ (e / n) if n > 0 else np.zeros(self.N)

    def radgraph(self, ents, rels):
        te, tr = np.zeros(self.N), np.zeros(self.N)
        for x in ents:
            if tuple(x) in self.ie: te[self.ie[tuple(x)]] += 1
        for x in rels:
            if tuple(x) in self.ir: tr[self.ir[tuple(x)]] += 1
        return (f1v(te, len(ents), self.ne) + f1v(tr, len(rels), self.nr)) / 2

    def ranked(self, score):
        """Corpus indices by score (descending), ties by keyed hash, generated lazily."""
        done, top = 0, 256
        while True:
            if self.N > top:
                th = np.partition(score, self.N - top)[self.N - top]; cand = np.flatnonzero(score >= th)
            else: cand = np.arange(self.N)
            o = cand[np.lexsort((self.hrank[cand], -score[cand]))]
            yield from o[done:]
            if len(cand) == self.N: return
            done, top = len(o), top * 8


def pick(gen, keys, taken, reuse):
    first, skipped = None, 0
    for j in gen:
        if first is None: first = j
        k = keys[j]
        if k in taken or reuse[k] >= CAP: skipped += reuse[k] >= CAP and k not in taken; continue
        return j, first, skipped
    return None, first, skipped


def quant(v):
    v = sorted(v)
    return {f'p{p}': round(float(v[min(len(v) - 1, int((len(v) - 1) * p / 100))]), 4) for p in (10, 50, 90)} if v else {}




def build(a, secs, refs):
    late, lrep = late_check(a, secs, refs, 'R1_build')
    T, dropped = corpus_table(secs, late); cands = {k: int(v) for k, v in (x.split(':') for x in a.cands.split(','))}
    chex, rg, bsk, dig = load_features(a, T, refs); kinds, miss = {}, collections.Counter()
    for kind in KINDS:
        rk = [r for r in refs if r['kind'] == kind]
        if not rk: continue
        if not T[kind]: raise SystemExit(f'no corpus text of a reference kind ({kind})')
        need = [c['sha'] for c in T[kind]] + [sha(r['text']) for r in rk]
        miss['chexbert'] += sum(s not in chex for s in need); miss['radgraph'] += sum(s not in rg for s in need)
        miss['bertscore'] += sum(r['ref_uid'] not in bsk[kind] for r in rk)
        if not any(miss.values()): kinds[kind] = Kind(T[kind], chex, rg, bsk[kind], a.seed)
    if any(miss.values()): raise SystemExit('features missing: ' + ','.join(f'{k}={v}' for k, v in miss.items() if v))
    xm = {}
    for part in ('main', 'ext'):
        xs = sorted((r for r in refs if r['view'] == 'lc' and r['part'] == part), key=lambda r: r['order'])
        ms = [METRICS[i % 4] for i in range(len(xs))]; random.Random(f'{a.seed}|xmetric|{part}').shuffle(ms)
        xm.update({r['ref_uid']: m for r, m in zip(xs, ms)})
    reuse, pairs, st = collections.Counter(), [], collections.defaultdict(collections.Counter)
    scores, kept, dup, nslot = collections.defaultdict(list), collections.Counter(), 0, 0
    for r in sorted(refs, key=lambda r: (r['part'] != 'main', r['order'])):
        K = kinds[r['kind']]; keys = [c['key'] for c in K.c]; taken, raw = set(), []
        mets = METRICS[:cands[r['view']]] if r['view'] != 'lc' else (xm[r['ref_uid']],)
        for m in mets:
            if m == 'bleu2': sc = K.bleu(r['text']); gen = K.ranked(sc)
            elif m == 'chexbert': sc = K.chexbert(chex[sha(r['text'])]); gen = K.ranked(sc)
            elif m == 'radgraph':
                sc = K.radgraph(*rg[sha(r['text'])])
                if sc.max() <= 0: gen = iter(K.freq_order); st[r['part']]['radgraph_fallback'] += 1
                else: gen = K.ranked(sc)
            else:
                ix, f = K.bs[r['ref_uid']]; sc = np.full(K.N, -np.inf); sc[ix] = f
                gen = iter(ix[np.lexsort((K.hrank[ix], -f))])
            j, first, skipped = pick(gen, keys, taken, reuse)
            if j is None: raise SystemExit(f'no candidate left for a reference ({m}); raise --topk')
            st[r['part']]['cap_skips'] += skipped
            if r['view'] != 'lc' and r['part'] == 'main':
                nslot += len(raw) > 0; dup += len(raw) > 0 and keys[first] in raw; raw.append(keys[first])
            taken.add(keys[j]); reuse[keys[j]] += 1
            ref_p, cand_p = (r['text'].lower(), K.c[j]['text'].lower()) if r['view'] == 'lc' else (r['text'], K.c[j]['text'])
            pairs.append({'pair_uid': 'mdev:' + H(f"pair|{r['ref_uid']}|{m}"), 'view': VIEW[r['view']], 'part': r['part'], 'cluster': r['ref_uid'],
                          'ref_uid': r['ref_uid'], 'kind': r['kind'], 'third': r['third'], 'metric': m, 'score': float(sc[j]),
                          'raw_top1': bool(j == first), 'identical': K.c[j]['key'] == text_sha256(r['text']), 'cand_v1text': K.c[j]['v1text'],
                          'cand_freq': K.c[j]['freq'], 'reference': ref_p, 'candidate': cand_p})
            if r['part'] == 'main': scores[m].append(float(sc[j])); kept[m] += j == first
    # ---------------------------------------------------------------------------------------------- outputs
    M, D = a.manifest_dir, a.mdev_dir; out, atom = collections.defaultdict(list), {}
    for p in pairs:
        x = 'x' if p['part'] == 'ext' else ''
        text, nr, nc = J.format_input(p['reference'], p['candidate'])
        jl = {'pair_uid': p['pair_uid'], 'jun_input': text, 'n_ref_sent': nr, 'n_cand_sent': nc, 'view': p['view'], 'cluster': p['cluster'],
              'reference': p['reference'], 'candidate': p['candidate']}          # presented texts: e_eval oracle kinds
        out[f'{M}/rmdev{x}.jsonl'].append(jl); out[f"{M}/{p['view'].replace('rmdev', 'rmdev' + x)}.jsonl"].append(jl)
        out[f'{M}/renum_mdev{x}.jsonl'].append({'pair_uid': p['pair_uid'], 'reference': ' '.join(J.segment(p['reference'])), 'candidate': ' '.join(J.segment(p['candidate']))})
        out[f'{D}/judge_mdev{x}_pairs.jsonl'].append({'pair_uid': p['pair_uid'], 'reference': p['reference'], 'candidate': p['candidate']})
        for t in (p['reference'], p['candidate']):
            s = J.segment(t)
            if Ht(t) not in atom: atom[Ht(t)] = {'pair_uid': Ht(t), 'numbered': '\n'.join(f'{i}. {y}' for i, y in enumerate(s, 1)), 'n': len(s)}
    out[f'{D}/mdev_pairs.jsonl'] = pairs; out[f'{D}/atomize_mdev.jsonl'] = sorted(atom.values(), key=lambda r: r['pair_uid'])
    for path, rs in sorted(out.items()): safeio.write_private(path, rs)
    bench = late['text']
    feas = json.load(open(a.feasibility)) if os.path.exists(a.feasibility) else {}
    refpk = {r['pk'] for r in refs}; corpk = set().union(*[c['pks'] for k in T for c in T[k]]) if any(T.values()) else set()
    main = [p for p in pairs if p['part'] == 'main']; part_of = {r['ref_uid']: r['part'] for r in refs}
    res = {'status': 'ok', 'late_exclusion': {**lrep, 'corpus_sections_dropped': dropped},
           'references': dict(collections.Counter(f"{r['view']}.{r['part']}" for r in refs)),
           'pairs': dict(collections.Counter(f"{p['view']}.{p['part']}" for p in pairs)), 'corpus_texts': {k: len(v) for k, v in T.items()},
           'overlap_checks': {'ref_corpus_patients': len(refpk & corpk),
                              'benchmark_texts': sum(text_sha256(t) in bench for p in pairs for t in (p['reference'], p['candidate'])),
                              'v1_pool_subjects': (feas.get('overlap') or {}).get('v1_pool_subjects'),
                              'benchmark_subjects_or_studies': (feas.get('overlap') or {}).get('benchmark_subjects_or_studies')},
           'retrieval': {'duplicate_rate_before_dedup': round(dup / max(1, nslot), 4), 'identical_text_share': round(sum(p['identical'] for p in main) / max(1, len(main)), 4),
                         'max_reuse': max(reuse.values()) if reuse else 0, 'reuse_histogram': {str(k): v for k, v in sorted(collections.Counter(reuse.values()).items())},
                         'cap_skips': {k: v['cap_skips'] for k, v in st.items()}, 'radgraph_fallbacks': {k: v['radgraph_fallback'] for k, v in st.items()},
                         'cand_equal_v1_section': sum(p['cand_v1text'] for p in main), 'lc_metric_counts': dict(collections.Counter(f"{m}.{part_of[u]}" for u, m in xm.items())),
                         'score_quantiles_main': {m: quant(v) for m, v in scores.items()}, 'raw_top1_kept_main': {m: round(kept[m] / max(1, len(scores[m])), 4) for m in scores},
                         'bertscore': 'exact over the whole corpus (top-K cache); no shortlist, so the 5% audit is moot'},
           'files_sha256': {os.path.basename(p): safeio.sha256_file(p) for p in sorted(out)},
           'inputs_sha256': {'reserve_sections': safeio.sha256_file(a.sections), 'mdev_refs': safeio.sha256_file(a.refs), 'bench_exclusion': lrep['bench_sha256'],
                             **{f'feat_{k}': v for k, v in dig.items() if k in ('chexbert', 'radgraph', 'bertscore')}},
           'feature_files': {k[:-6]: v for k, v in dig.items() if k.endswith('_files')}, 'feature_block_sizes': dig['block_sizes'],
           'seed': a.seed, 'code_sha256': safeio.sha256_file(os.path.abspath(__file__))}
    safeio.write_agg(a.agg, res)
    for k, v in sorted(VIEW.items()):
        safeio.agg(step='R1_build', dataset=v, refs=sum(r['view'] == k and r['part'] == 'main' for r in refs),
                  pairs=sum(p['view'] == v for p in main), ext_pairs=sum(p['view'] == v and p['part'] == 'ext' for p in pairs))
    safeio.agg(step='R1_build', dup_rate=res['retrieval']['duplicate_rate_before_dedup'], identical=res['retrieval']['identical_text_share'], max_reuse=res['retrieval']['max_reuse'],
              overlap=sum(v or 0 for v in res['overlap_checks'].values()))
    if res['overlap_checks']['ref_corpus_patients'] or res['overlap_checks']['benchmark_texts']: raise SystemExit(4)


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('features', 'build')); ap.add_argument('--seed', type=int, default=20261102)
    ap.add_argument('--parts', default='chexbert,bertscore,radgraph', help='features: chexbert, bertscore, radgraph (one resumable unit each)')
    ap.add_argument('--shard', default='0/1', help='features: i/n takes every n-th block of each part')
    ap.add_argument('--blocks', default='', help='part:size,... (default chexbert:4096,radgraph:1000,bertscore:64; build must use the same)')
    ap.add_argument('--topk', type=int, default=128); ap.add_argument('--chunk', type=int, default=2048); ap.add_argument('--device', default='cuda')
    ap.add_argument('--cands', default='imp:4,fnd:4,lc:1')
    ap.add_argument('--sections', default=f'{P}/mdev/reserve_sections.jsonl'); ap.add_argument('--refs', default=f'{P}/mdev/mdev_refs.jsonl')
    ap.add_argument('--feat-dir', default=f'{P}/mdev/feat'); ap.add_argument('--manifest-dir', default=f'{P}/manifests'); ap.add_argument('--mdev-dir', default=f'{P}/mdev')
    ap.add_argument('--bench', default=f'{P}/mdev/bench_exclusion.jsonl'); ap.add_argument('--feasibility', default=f'{WORK}/results/JUN2/R1_feasibility.json')
    RV.mimic_args(ap)                                             # the split CSV maps study rows of the exclusion file to patients
    ap.add_argument('--agg', default=f'{WORK}/results/JUN2/R1b_mdev_build.json')
    a = ap.parse_args()
    a.split_csv = RV.mimic_file(a, a.split_csv, 'mimic-cxr-2.0.0-split.csv')
    secs, refs = load(a.sections), load(a.refs)
    (features if a.mode == 'features' else build)(a, secs, refs)


if __name__ == '__main__':
    main()
