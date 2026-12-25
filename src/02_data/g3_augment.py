#!/usr/bin/env python3
"""JUN2 G3 (CPU, private): MIMIC-only augmentation -> JL2 training pairs with exact gold.
Reference = one real MIMIC section (impression, findings, or findings+impression of one study). Candidate = the reference
transformed by composed operators on real sentences, or another real report (pairing). Gold = atoms.align() over the
atomised reference and the provenance-tracked candidate atoms. Writes private JSONL; prints counts only.

Operator families (A1-A10, CASE; A5device / A5measure only with G3_OPS2=1):
  A1 style: real paraphrase from another report with the identical finding signature; lexical paraphrase rules
  A2 order: sentence shuffle; merge two sentences
  A3 polarity: real sentence with the same finding and opposite polarity
  A4 omission: delete a sentence;  A4b injection: insert a real sentence with a new finding
  A5 detail: side / severity / zone word swap with the atom updated; real sentence with the same finding, other side/degree
  A5 v2 (G3_OPS2=1): real sentence placing the same device elsewhere (A5device); same finding, other measured size (A5measure)
  A6 temporal: change-word swap; insert or delete a real comparison statement
  A7 pairing: another real report (similar by findings, similar by words, or random);  A8 partial pairing
  A9 duplication: restate a reference finding;  A10 identity;  CASE: lower-case presentation

Configuration (environment variables; value of the frozen JUN training build in brackets):
  G3_TAG        output tag: private/JUN2/train/<TAG>_{train,val}.jsonl            (default v1; frozen build rv1a2xg2)
  G3_SEED       sampling seed (train uses SEED, val SEED + 1)                     (default 20261029; frozen 20261129)
  G3_ATOMS      comma list of atomizer output prefixes under private/JUN2/atoms   (default v1 = atoms_v1; frozen atoms_v1)
  G3_NTRAIN     training pairs                                                     (default 40000; frozen 40000)
  G3_NVAL       synthetic validation pairs                                         (default 1500; frozen 1500)
  G3_OPS2       1 = add the v2 operators A5device / A5measure                      (default 0; frozen 1)
  G3_UNITS      comma list of pool files under private/JUN2/pool                   (default units.jsonl; frozen: default)
  G3_PA7, G3_PA8  pairing / partial-pairing shares                                 (defaults 0.30 / 0.10; frozen: defaults)
  G3_RETRIEVAL  'sample' (top-5 of 4,000 random) or 'full' (top-1..3 over the pool) (default sample; frozen: default)
  JUN2_ALIGN_FEATS  aligner switches of atoms.py, read when atoms is imported      (frozen devpos,meas,multi,family2)
The frozen build was followed by r_text_check.py --write a8 (A8 benchmark-text filter), which writes <TAG>a8.
The units and atoms are loaded when this module is imported (m_battery_device.py imports it for its sentence pool), so
the environment must be set before the import.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
"""
import os, sys, json, re, random, collections, statistics, hashlib
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, jun2lib as J, atoms as A  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK; P = f'{WORK}/private/JUN2'
TAG = os.environ.get('G3_TAG', 'v1'); N_TRAIN = int(os.environ.get('G3_NTRAIN', '40000')); N_VAL = int(os.environ.get('G3_NVAL', '1500'))
SEED = int(os.environ.get('G3_SEED', '20261029'))
PA7, PA8 = float(os.environ.get('G3_PA7', '0.30')), float(os.environ.get('G3_PA8', '0.10'))   # pairing / partial-pairing shares
RETRIEVAL = os.environ.get('G3_RETRIEVAL', 'sample')   # 'sample': top-5 of 4,000 random; 'full': top-1..3 over the whole pool (ReXVal-like)
OPS2 = os.environ.get('G3_OPS2', '0') == '1'           # v2 operators: device tip position, measured size
SYSTEM = open(os.path.join(_paths.PROMPTS, 'jl2_system_v1.txt')).read().strip()

# ---------------------------------------------------------------------------------------------------------- load units
units = {}
for uf in os.environ.get('G3_UNITS', 'units.jsonl').split(','):          # several pools may be combined
    for l in open(f'{P}/pool/{uf}'):
        u = json.loads(l); units[u['uid']] = u
bad = collections.Counter()
prefixes = tuple(p if p.startswith('atoms') else f'atoms_{p}' for p in os.environ.get('G3_ATOMS', 'v1').split(','))
for sh in sorted(os.listdir(f'{P}/atoms')):
    if not any(sh.startswith(f'{p}.shard') for p in prefixes): continue
    for l in open(f'{P}/atoms/{sh}'):
        r = json.loads(l); u = units.get(r['pair_uid'])
        if u is None or not r.get('gens'): bad['no_gen'] += 1; continue
        g = r['gens'][0]
        if g.get('finish_reason') == 'length': bad['truncated'] += 1; continue
        at = A.parse_atoms(g['text'], len(u['sents']))
        if at is None: bad['unparsed'] += 1; continue
        u['atoms'] = at
units = {k: u for k, u in units.items() if 'atoms' in u}
bystudy = collections.defaultdict(dict)
for u in units.values(): bystudy[u['study']][u['kind']] = u


def sents_of(u):
    """Sentence objects of one unit: text plus the atoms of that sentence (sentence-local index 1..)."""
    out = []
    for i, s in enumerate(u['sents'], 1):
        out.append({'text': s, 'atoms': [dict(a) for a in u['atoms'] if a['s'] == i]})
    return out


def references(split):
    refs = []
    for st, d in bystudy.items():
        any_u = next(iter(d.values()))
        if any_u['split'] != split: continue
        if 'impression' in d: refs.append(('impression', sents_of(d['impression']), st))
        if 'findings' in d: refs.append(('findings', sents_of(d['findings']), st))
        if 'findings' in d and 'impression' in d: refs.append(('both', sents_of(d['findings']) + sents_of(d['impression']), st))
    return refs


# ---------------------------------------------------------------------------------------------------------- donor indices
def build_index(split):
    sig, by_fp, single_present, comparison, reports = collections.defaultdict(list), collections.defaultdict(list), [], [], collections.defaultdict(list)
    for kind, ss, st in references(split):
        reports[kind].append((st, ss))
        if kind == 'both': continue
        for s in ss:
            if not s['atoms'] or len(s['text']) > 220: continue
            sig[A.signature(s['atoms'])].append((st, s))
            if len(s['atoms']) == 1:
                a = s['atoms'][0]; by_fp[(a['f'], a['p'])].append((st, s))
                if a['p'] == 'present': single_present.append((st, s))
            if all(a['f'] == 'interval change' or a['chg'] for a in s['atoms']): comparison.append((st, s))
    return sig, by_fp, single_present, comparison, reports


# ---------------------------------------------------------------------------------------------------------- operators
LEX_PARA = [(r'^There is no (.+)\.$', r'No \1.'), (r'^No (.+) is (?:seen|identified|present|noted)\.$', r'No \1.'),
            (r'^No evidence of (.+)\.$', r'No \1.'), (r'^No (.+)\.$', r'There is no \1.'), (r'\bis unremarkable\b', 'is normal'),
            (r'\bare unremarkable\b', 'are normal'), (r'\bwithin normal limits\b', 'normal'), (r'\bis normal\b', 'is within normal limits'),
            (r'\bare normal\b', 'are within normal limits'), (r'\bdemonstrates\b', 'shows'),
            (r'\bis seen\b', 'is noted'), (r'\bare seen\b', 'are noted')]
LAT_SWAP = {'left': 'right', 'right': 'left'}
SEV_WORDS = {1: ['mild', 'small', 'minimal', 'trace'], 2: ['moderate'], 3: ['large', 'severe', 'extensive']}
SEV_FOR = {'pleural effusion': ('small', 'moderate', 'large'), 'pneumothorax': ('small', 'moderate', 'large')}
ZONE_SWAP = {'upper': 'lower', 'lower': 'upper', 'apex': 'base', 'base': 'apex', 'apical': 'basilar', 'basilar': 'apical'}
CHG_SWAP = {'increased': 'decreased', 'decreased': 'increased', 'improved': 'worsened', 'worsened': 'improved',
            'new': 'unchanged', 'unchanged': 'new', 'increasing': 'decreasing', 'decreasing': 'increasing',
            'improving': 'worsening', 'worsening': 'improving'}
CHG_OF = {'decreased': 'decreased', 'increased': 'increased', 'improved': 'improved', 'worsened': 'worsened', 'new': 'new', 'unchanged': 'unchanged',
          'increasing': 'increased', 'decreasing': 'decreased', 'improving': 'improved', 'worsening': 'worsened'}


def once(word, text):
    return len(re.findall(r'\b' + re.escape(word) + r'\b', text, re.I)) == 1


def sub_word(word, new, text):
    def rep(m):
        w = m.group(0)
        return new.capitalize() if w[0].isupper() else new
    return re.sub(r'\b' + re.escape(word) + r'\b', rep, text, count=1, flags=re.I)


class Builder:
    def __init__(self, split, rng):
        self.rng = rng; self.sig, self.by_fp, self.single_present, self.comparison, self.reports = build_index(split)
        self.findex = {kind: [(st, ss, {(a['f'], a['p']) for s in ss for a in s['atoms']},
                               set(re.findall(r'[a-z]+', ' '.join(s['text'] for s in ss).lower()))) for st, ss in lst]
                       for kind, lst in self.reports.items()}
        self.mat = {}
        if RETRIEVAL == 'full':
            import numpy as np, scipy.sparse as sp
            for kind, lst in self.findex.items():
                for which, col in (('find', 2), ('word', 3)):
                    vocab = {}
                    rows, cols = [], []
                    for i, x in enumerate(lst):
                        for t in x[col]:
                            rows.append(i); cols.append(vocab.setdefault(t, len(vocab)))
                    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(lst), max(1, len(vocab))))
                    self.mat[(kind, which)] = (M, vocab, np.asarray(M.sum(1)).ravel())

    # each op returns True if applied; cand is a list of sentence objects (mutated); log collects op names
    def a1_corpus(self, ref_st, cand, log):
        idx = [i for i, s in enumerate(cand) if s['atoms']]
        self.rng.shuffle(idx)
        for i in idx[:4]:
            pool = [d for st, d in self.sig.get(A.signature(cand[i]['atoms']), []) if st != ref_st and d['text'] != cand[i]['text']]
            if pool:
                d = self.rng.choice(pool[:400]); cand[i] = {'text': d['text'], 'atoms': [dict(a) for a in d['atoms']]}; log.append('A1'); return True
        return False

    def a1_lex(self, ref_st, cand, log):
        idx = list(range(len(cand))); self.rng.shuffle(idx)
        for i in idx:
            for pat, rep in self.rng.sample(LEX_PARA, len(LEX_PARA)):
                t = re.sub(pat, rep, cand[i]['text'], count=1)
                if t != cand[i]['text'] and t.endswith('.'):
                    cand[i] = {'text': t[0].upper() + t[1:], 'atoms': cand[i]['atoms']}; log.append('A1lex'); return True
        return False

    def a2_order(self, ref_st, cand, log):
        if len(cand) < 2: return False
        before = [s['text'] for s in cand]
        for _ in range(3):
            self.rng.shuffle(cand)
            if [s['text'] for s in cand] != before: log.append('A2'); return True
        return False

    def a2_merge(self, ref_st, cand, log):
        if len(cand) < 2: return False
        i = self.rng.randrange(len(cand) - 1)
        a, b = cand[i], cand[i + 1]
        t = a['text'].rstrip('.').rstrip() + '; ' + b['text'][0].lower() + b['text'][1:]
        cand[i:i + 2] = [{'text': t, 'atoms': a['atoms'] + b['atoms']}]; log.append('A2merge'); return True

    def a3_polarity(self, ref_st, cand, log):
        idx = [i for i, s in enumerate(cand) if len(s['atoms']) == 1 and s['atoms'][0]['p'] in ('present', 'absent')]
        self.rng.shuffle(idx)
        for i in idx:
            a = cand[i]['atoms'][0]; flip = 'absent' if a['p'] == 'present' else 'present'
            pool = [d for st, d in self.by_fp.get((a['f'], flip), []) if st != ref_st]
            if pool:
                d = self.rng.choice(pool[:400]); cand[i] = {'text': d['text'], 'atoms': [dict(x) for x in d['atoms']]}; log.append('A3'); return True
        return False

    def a4_omit(self, ref_st, cand, log):
        if len(cand) < 2: return False
        idx = [i for i, s in enumerate(cand) if s['atoms']]
        if not idx: return False
        w = [3 if any(a['p'] != 'absent' for a in cand[i]['atoms']) else 1 for i in idx]
        i = self.rng.choices(idx, w)[0]; del cand[i]; log.append('A4omit'); return True

    def a4_inject(self, ref_st, cand, log, ref_fs):
        for _ in range(20):
            st, d = self.rng.choice(self.single_present)
            a = d['atoms'][0]
            if st == ref_st or a['f'] in ref_fs or A.FAMILY.get(a['f']) in {A.FAMILY.get(f) for f in ref_fs if A.FAMILY.get(f)}: continue
            cand.insert(self.rng.randrange(len(cand) + 1), {'text': d['text'], 'atoms': [dict(a)]}); log.append('A4inject'); return True
        return False

    def a5_detail(self, ref_st, cand, log):
        opts = []
        for i, s in enumerate(cand):
            for k, a in enumerate(s['atoms']):
                if a['p'] == 'absent': continue
                if a['lat'] in LAT_SWAP and once(a['lat'], s['text']): opts.append(('lat', i, k))
                if a['lat'] == 'bilateral' and once('bilateral', s['text']): opts.append(('bilat', i, k))
                if a['sevb'] and a['sev'] and once(a['sev'], s['text']): opts.append(('sev', i, k))
                for z in ZONE_SWAP:
                    if z in a['loc'].split() and once(z, s['text']): opts.append(('zone:' + z, i, k)); break
        if not opts: return False
        kind, i, k = self.rng.choice(opts); s = cand[i]; a = dict(s['atoms'][k]); t = s['text']
        if kind == 'lat':
            new = LAT_SWAP[a['lat']]; t = sub_word(a['lat'], new, t); a['lat'] = new
        elif kind == 'bilat':
            new = self.rng.choice(['left', 'right']); t = sub_word('bilateral', new, t); a['lat'] = new
        elif kind == 'sev':
            choices = [b for b in (1, 2, 3) if b != a['sevb']]; b = self.rng.choice(choices)
            words = SEV_FOR.get(a['f'], ('mild', 'moderate', 'severe'))
            new = words[b - 1]; t = sub_word(a['sev'], new, t); a['sev'] = new; a['sevb'] = b
        else:
            z = kind.split(':')[1]; new = ZONE_SWAP[z]; t = sub_word(z, new, t)
            a['loc'] = re.sub(r'\b' + z + r'\b', new, a['loc']); a['zones'] = sorted({A.ZONES[w] for w in re.findall(r'[a-z]+', a['loc']) if w in A.ZONES})
        atoms = [dict(x) for x in s['atoms']]; atoms[k] = a
        cand[i] = {'text': t, 'atoms': atoms}; log.append('A5' + kind.split(':')[0]); return True

    def a5_corpus(self, ref_st, cand, log):
        idx = [i for i, s in enumerate(cand) if len(s['atoms']) == 1 and s['atoms'][0]['p'] == 'present']
        self.rng.shuffle(idx)
        for i in idx:
            a = cand[i]['atoms'][0]
            pool = [d for st, d in self.by_fp.get((a['f'], 'present'), []) if st != ref_st and
                    ((d['atoms'][0]['lat'] and a['lat'] and d['atoms'][0]['lat'] != a['lat']) or
                     (d['atoms'][0]['sevb'] and a['sevb'] and d['atoms'][0]['sevb'] != a['sevb']))]
            if pool:
                d = self.rng.choice(pool[:400]); cand[i] = {'text': d['text'], 'atoms': [dict(x) for x in d['atoms']]}; log.append('A5corpus'); return True
        return False

    # v2 operators (G3_OPS2=1): real MIMIC sentences that place the same device elsewhere, or state the same
    # finding with another measured size. Donor text and its atoms come from the corpus, so the gold stays exact.
    def a5_device(self, ref_st, cand, log):
        idx = [i for i, s in enumerate(cand) if len(s['atoms']) == 1 and s['atoms'][0]['p'] == 'present' and s['atoms'][0].get('pos')]
        self.rng.shuffle(idx)
        for i in idx:
            a = cand[i]['atoms'][0]
            pool = [d for st, d in self.by_fp.get((a['f'], 'present'), []) if st != ref_st and d['atoms'][0].get('pos')
                    and not A._pos_ok(a['f'], a['pos'], d['atoms'][0]['pos'])]
            if pool:
                d = self.rng.choice(pool[:400]); cand[i] = {'text': d['text'], 'atoms': [dict(x) for x in d['atoms']]}; log.append('A5device'); return True
        return False

    def a5_measure(self, ref_st, cand, log):
        idx = [i for i, s in enumerate(cand) if len(s['atoms']) == 1 and s['atoms'][0]['p'] == 'present' and s['atoms'][0].get('cm')]
        self.rng.shuffle(idx)
        for i in idx:
            a = cand[i]['atoms'][0]
            def far(b): lo, hi = sorted((a['cm'], b)); return hi - lo >= 0.3 and hi / lo >= 1.25
            pool = [d for st, d in self.by_fp.get((a['f'], 'present'), []) if st != ref_st and d['atoms'][0].get('cm') and far(d['atoms'][0]['cm'])]
            if pool:
                d = self.rng.choice(pool[:400]); cand[i] = {'text': d['text'], 'atoms': [dict(x) for x in d['atoms']]}; log.append('A5measure'); return True
        return False

    def a6_change(self, ref_st, cand, log):
        opts = [(i, w) for i, s in enumerate(cand) for w in CHG_SWAP if once(w, s['text']) and
                any(a['chg'] == CHG_OF[w] for a in s['atoms'])]
        if not opts: return False
        i, w = self.rng.choice(opts); s = cand[i]; new = CHG_SWAP[w]
        atoms = [dict(a, chg=CHG_OF[new], chgb=A.CHG_BUCKET[CHG_OF[new]]) if a['chg'] == CHG_OF[w] else dict(a) for a in s['atoms']]
        cand[i] = {'text': sub_word(w, new, s['text']), 'atoms': atoms}; log.append('A6swap'); return True

    def a6_comparison(self, ref_st, cand, log):
        comp = [i for i, s in enumerate(cand) if s['atoms'] and all(a['f'] == 'interval change' or a['chg'] for a in s['atoms'])]
        if comp and len(cand) > 1 and self.rng.random() < 0.5:
            del cand[self.rng.choice(comp)]; log.append('A6del'); return True
        if not self.comparison: return False
        st, d = self.rng.choice(self.comparison)
        if st == ref_st: return False
        cand.insert(self.rng.choice([0, len(cand)]), {'text': d['text'], 'atoms': [dict(a) for a in d['atoms']]}); log.append('A6ins'); return True

    def a9_duplicate(self, ref_st, cand, log):
        idx = [i for i, s in enumerate(cand) if s['atoms'] and any(a['p'] == 'present' for a in s['atoms'])]
        if not idx: return False
        i = self.rng.choice(idx)
        pool = [d for st, d in self.sig.get(A.signature(cand[i]['atoms']), []) if d['text'] != cand[i]['text']]
        d = self.rng.choice(pool[:200]) if pool else cand[i]
        cand.append({'text': d['text'], 'atoms': [dict(a) for a in d['atoms']]}); log.append('A9'); return True

    def pairing(self, kind, ref_st, ref_ss, log, partial=False):
        lst = self.findex.get(kind) or []
        if len(lst) < 10: return None
        rf = {(a['f'], a['p']) for s in ref_ss for a in s['atoms']}
        mode = self.rng.random()
        if RETRIEVAL == 'full' and mode < 0.85:
            import numpy as np
            which = 'find' if mode < 0.55 else 'word'
            M, vocab, sizes = self.mat[(kind, which)]
            feats = rf if which == 'find' else set(re.findall(r'[a-z]+', ' '.join(s['text'] for s in ref_ss).lower()))
            idx = [vocab[t] for t in feats if t in vocab]
            if idx:
                inter = np.asarray(M[:, idx].sum(1)).ravel()
                jac = inter / np.maximum(1.0, sizes + len(feats) - inter)
                order = np.argsort(-jac)[:12]
                cands = [lst[i] for i in order if lst[i][0] != ref_st][:3]
                if cands:
                    pick = self.rng.choice(cands); log.append('A7' + which + 'top')
                    other = [{'text': s['text'], 'atoms': [dict(a) for a in s['atoms']]} for s in pick[1]]
                    if not partial: return other
                    keep = [dict(s, atoms=[dict(a) for a in s['atoms']]) for s in ref_ss if self.rng.random() < 0.5] or [dict(ref_ss[0])]
                    take = [s for s in other if self.rng.random() < 0.5] or other[:1]
                    mix = keep + take; self.rng.shuffle(mix); log[-1] = 'A8' + log[-1][2:]
                    return mix
        # ReXVal candidates are the most similar training-set reports by one metric; search a large sample like it
        sample = self.rng.sample(lst, min(4000, len(lst)))
        sample = [x for x in sample if x[0] != ref_st]
        if mode < 0.55:
            def jac(fs): return len(rf & fs) / max(1, len(rf | fs))
            sample.sort(key=lambda x: -jac(x[2])); pick = self.rng.choice(sample[:5]); log.append('A7find')
        elif mode < 0.85:
            rw = set(re.findall(r'[a-z]+', ' '.join(s['text'] for s in ref_ss).lower()))
            sample.sort(key=lambda x: -len(rw & x[3]) / max(1, len(rw | x[3]))); pick = self.rng.choice(sample[:5]); log.append('A7word')
        else:
            pick = self.rng.choice(sample); log.append('A7rand')
        other = [{'text': s['text'], 'atoms': [dict(a) for a in s['atoms']]} for s in pick[1]]
        if not partial:
            return other
        keep = [dict(s, atoms=[dict(a) for a in s['atoms']]) for s in ref_ss if self.rng.random() < 0.5] or [dict(ref_ss[0])]
        take = [s for s in other if self.rng.random() < 0.5] or other[:1]
        mix = keep + take; self.rng.shuffle(mix); log[-1] = 'A8' + log[-1][2:]
        return mix


def render(ss):
    out = []
    for s in ss:
        t = s['text'].strip()
        if not re.search(r'[.!?]$', t): t += '.'
        out.append(t)
    return ' '.join(out)


def renumber(ss):
    atoms = []
    for i, s in enumerate(ss, 1):
        for a in s['atoms']: atoms.append(dict(a, s=i))
    return atoms


def make_pair(B, kind, ref_ss, ref_st, rng):
    log = []
    ref_fs = {a['f'] for s in ref_ss for a in s['atoms']}
    r = rng.random()
    if r < PA7:
        cand = B.pairing(kind, ref_st, ref_ss, log)
    elif r < PA7 + PA8:
        cand = B.pairing(kind, ref_st, ref_ss, log, partial=True)
    else:
        cand = [{'text': s['text'], 'atoms': [dict(a) for a in s['atoms']]} for s in ref_ss]
        k = rng.choices([0, 1, 2, 3, 4, 5, 6], [12, 26, 22, 16, 11, 7, 6])[0]
        errs = [B.a3_polarity, B.a4_omit, lambda *x: B.a4_inject(*x, ref_fs), B.a5_detail, B.a5_corpus, B.a6_change, B.a6_comparison]
        ew = [3, 4, 4, 4, 2, 2, 2]
        if OPS2:
            errs += [B.a5_device, B.a5_measure]; ew += [3, 2]
        done = 0
        for _ in range(k * 3):
            if done >= k: break
            op = rng.choices(errs, ew)[0]
            done += bool(op(ref_st, cand, log))
        for op, p in ((B.a1_corpus, 0.45), (B.a1_corpus, 0.25), (B.a1_lex, 0.3), (B.a9_duplicate, 0.08), (B.a2_merge, 0.1), (B.a2_order, 0.35)):
            if rng.random() < p: op(ref_st, cand, log)
        if not log: log.append('A10')
    if not cand: return None
    ref_txt, cand_txt = render(ref_ss), render(cand)
    lower = rng.random()
    if lower < 0.12: ref_txt, cand_txt = ref_txt.lower(), cand_txt.lower(); log.append('CASEboth')
    elif lower < 0.16: cand_txt = cand_txt.lower(); log.append('CASEcand')
    rs, cs = J.segment(ref_txt), J.segment(cand_txt)
    if len(rs) != len(ref_ss) or len(cs) != len(cand):
        return 'seg_mismatch'
    items = A.align(renumber(ref_ss), renumber(cand))
    user, nr, nc = J.format_input(ref_txt, cand_txt)
    return {'user': user, 'target': J.render_target(items), 'ops': log, 'kind': kind, 'items': items}


def main():
    stats = {'atom_load': dict(bad), 'units_with_atoms': len(units)}
    for split, n in (('train', N_TRAIN), ('val', N_VAL)):
        rng = random.Random(SEED + (0 if split == 'train' else 1)); B = Builder(split, rng)
        refs = references(split)
        weights = [{'impression': 5, 'findings': 2, 'both': 3}[k] for k, _, _ in refs]
        out, ops, fails, P1, P0, nlines, kinds = [], collections.Counter(), collections.Counter(), [], [], [], collections.Counter()
        while len(out) < n:
            kind, ss, st = rng.choices(refs, weights)[0]
            if not any(s['atoms'] for s in ss): fails['no_atoms'] += 1; continue
            p = make_pair(B, kind, ss, st, rng)
            if p is None or isinstance(p, str): fails[p or 'none'] += 1; continue
            if len(p['target'].splitlines()) > 60: fails['too_many_lines'] += 1; continue
            msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': p['user']}]
            uid = hashlib.sha256(f'{split}|{len(out)}|{p["user"]}'.encode()).hexdigest()[:16]
            s1 = J.score(p['items'], 'P1')[0]; s0 = J.score(p['items'], 'P0')[0]
            out.append({'id': uid, 'messages': msgs, 'target': p['target'], 'ops': p['ops'], 'kind': kind, 'gold_P1': s1, 'gold_P0': s0})
            for o in p['ops']: ops[o] += 1
            P1.append(s1); P0.append(s0); nlines.append(len(p['target'].splitlines())); kinds[kind] += 1
        safeio.write_private(f'{P}/train/{TAG}_{split}.jsonl', out)
        stats[split] = {'pairs': len(out), 'ops': dict(ops), 'fails': dict(fails), 'kinds': dict(kinds),
                        'gold_P1_mean': statistics.mean(P1), 'gold_P1_hist': {str(k): v for k, v in sorted(collections.Counter(min(8, int(x)) for x in P1).items())},
                        'gold_P0_mean': statistics.mean(P0), 'target_lines_median': statistics.median(nlines), 'target_lines_p95': sorted(nlines)[int(.95 * len(nlines))],
                        'zero_error_frac_P1': sum(1 for x in P1 if x == 0) / len(P1)}
        safeio.agg(step='G3', task=split, n=len(out), p1_mean=round(statistics.mean(P1), 3))
    safeio.write_agg(f'{WORK}/results/JUN2/G3_augment_{TAG}.json', stats)


if __name__ == '__main__':
    main()
