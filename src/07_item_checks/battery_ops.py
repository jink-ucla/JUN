"""Deterministic known-error / known-null edits for chest X-ray report FINDINGS text.

Every operator works on a list of sentences and edits exactly one sentence
(or inserts/deletes one). It returns None when it does not apply. No model is
used, so the ground truth of every pair is known by construction.

Uses: the item-level batteries built from MIMIC-CXR and IU X-ray findings (b3_common.py, b3_build_mimic.py,
b3_build_iu.py and the CC3 checks of e_battery2.py) and the known-error stratum K of MDEV (r_mdev_k.py). Word lists and
operators only; no I/O.
"""
import re
import random

FINDING_WORDS = (
    'effusion effusions pneumothorax consolidation consolidations opacity opacities opacification '
    'atelectasis atelectatic edema congestion cardiomegaly enlarged enlargement nodule nodules mass '
    'masses fracture fractures pneumonia infiltrate infiltrates thickening emphysema hyperinflation '
    'scarring fibrosis calcification calcifications calcified hernia pneumoperitoneum collapse '
    'widening widened granuloma granulomas lesion lesions').split()
DEVICE_WORDS = ('tube tubes catheter catheters line lines pacemaker pacer leads wires clips stent '
                'port drain picc sternotomy').split()
NEG = re.compile(r"\b(no|not|without|negative|free of|clear|resolved|resolution|absent|unremarkable|"
                 r"normal|removed|no longer|none|unlikely|excluded|ruled out|absence|lack of|cleared|removal|"
                 r"resolving|nor|neither)\b", re.I)
HEDGE = re.compile(r"\b(may|might|possible|possibly|could|likely|probable|probably|cannot be excluded|"
                   r"versus|vs|questionable|suspected|concern|suggest|suggests|suggesting|"
                   r"differential|either|or|suspicious|suggestive|concerning|indeterminate|equivocal)\b", re.I)
ANAPHORA = re.compile(r"\b(this|these|it|its|they|their|which|again|also|otherwise|additionally|however|but|then|"
                      r"unchanged|stable|before|previously|prior|compared|comparison|interval|"
                      r"previous|now|since|similar|same|remains|remain|persistent|persists)\b", re.I)
WORD = re.compile(r"[a-z]+", re.I)
VERBISH = re.compile(r"\b(is|are|was|were|has|have|seen|identified|noted|present|demonstrated|visualized|"
                     r"change|changes|changed|interval)\b", re.I)
ARTICLE_BEFORE = re.compile(r"\b([Aa]n?)\s+$")
def article_breaks(prefix, new_word):
    """True if replacing the word after `prefix` with new_word breaks a/an agreement."""
    m = ARTICLE_BEFORE.search(prefix)
    if not m: return False
    vowel = new_word[:1].lower() in 'aeiou'
    return (m.group(1).lower() == 'a' and vowel) or (m.group(1).lower() == 'an' and not vowel)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z_])")

def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()

def split_sentences(text):
    t = normalize(text)
    return [s for s in SENT_SPLIT.split(t) if s] if t else []

def join(sents):
    return " ".join(sents)

def words(s):
    return [w.lower() for w in WORD.findall(s)]

def has_finding(s):
    return any(w in FINDING_WORDS for w in words(s))

def has_device(s):
    return any(w in DEVICE_WORDS for w in words(s))

def stem(w):
    if w.endswith('ies'): return w[:-3] + 'y'
    if w.endswith('sses'): return w[:-2]
    return w[:-1] if w.endswith('s') and not w.endswith(('sis', 'xis', 'us', 'ss')) else w

def finding_keys(s):
    return {stem(w) for w in words(s) if w in FINDING_WORDS}

def is_positive(s):
    return not NEG.search(s) and not HEDGE.search(s)

def spans(sents):
    out, pos = [], 0
    for s in sents:
        out.append((pos, pos + len(s)))
        pos += len(s) + 1
    return out

def is_plural(np_):
    w = np_.split()[-1].lower()
    return w.endswith('s') and not w.endswith(('sis', 'xis', 'us', 'ss'))

def match_case(src, new):
    if src.isupper():
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new

# ---- error operators: return (new_sents, ref_idx, cand_idx, category) or None ----

def op_delete_positive(sents, rng, ctx):
    if len(sents) < 2:
        return None
    def restated(i):
        keys = finding_keys(sents[i]) | {w for w in words(sents[i]) if w in DEVICE_WORDS}
        others = set()
        for j, t in enumerate(sents):
            if j != i:
                others |= finding_keys(t) | {w for w in words(t) if w in DEVICE_WORDS}
        return bool(keys & others)
    idx = [i for i, s in enumerate(sents) if (has_finding(s) or has_device(s)) and is_positive(s) and not restated(i)]
    if not idx:
        return None
    i = rng.choice(idx)
    return sents[:i] + sents[i + 1:], i, None, 'omission'

def donor_ok(t):
    """Eligible donor sentence for E2: positive finding, 4-20 words, no comparison, anaphora or placeholder."""
    w = len(t.split())
    return (4 <= w <= 20 and is_positive(t) and has_finding(t) and not TEMPRE.search(t) and not COMPARE.search(t)
            and not ANAPHORA.search(t) and '___' not in t and 'XXXX' not in t and t.rstrip()[-1:] in '.!?'
            and re.match(r'[A-Z]', t) is not None)

def op_insert_foreign(sents, rng, ctx):
    donors = ctx.get('donors') or []
    keys_here = {stem(w) for w in words(join(sents))}
    ok = [d for d in donors if d['subject'] != ctx.get('subject') and not (finding_keys(d['text']) & keys_here)]
    if not ok or not sents:
        return None
    d = rng.choice(ok)
    # only where a re-split keeps the donor a sentence of its own (after final punctuation, before a capital)
    allowed = [j for j in range(len(sents) + 1) if (j == 0 or sents[j - 1][-1:] in '.!?')
               and (j == len(sents) or re.match(r'[A-Z_]', sents[j][:1]))]
    if not allowed:
        return None
    j = allowed[rng.randrange(len(allowed))]
    return sents[:j] + [d['text']] + sents[j:], None, j, 'false_finding'

NO_NP = re.compile(r"^(?:there is no|there are no|no)\s+([a-z][a-z \-]{1,60}?)"
                   r"(?:\s+(is|are)\s+(seen|identified|noted|present|demonstrated|appreciated|visualized|evident))?\s*\.$", re.I)
def op_negation_to_positive(sents, rng, ctx):
    idx = []
    for i, s in enumerate(sents):
        m = NO_NP.match(s)
        if m and len(finding_keys(m.group(1))) == 1 and not re.search(r"\b(or|and)\b|,", m.group(1)) \
                and len(m.group(1).split()) <= 5 and not HEDGE.search(s) and not VERBISH.search(m.group(1)):
            idx.append(i)
    if not idx:
        return None
    i = rng.choice(idx)
    m = NO_NP.match(sents[i]); np_ = m.group(1).lower()
    if m.group(2):
        new = f"{np_[:1].upper()}{np_[1:]} {m.group(2).lower()} {m.group(3).lower()}."
    else:
        new = f"There {'are' if is_plural(np_) else 'is'} {np_}."
    return sents[:i] + [new] + sents[i + 1:], i, i, 'false_finding'

POS_NP = re.compile(r"^there (is|are) (?:an? )?((?:(?:small|moderate|large|mild|trace|minimal|tiny|new|"
                    r"left|right|bilateral|basilar|focal|patchy|stable|persistent)\s+)*)([a-z][a-z \-]{1,50}?)\s*\.$", re.I)
SEVERITY_MODS = {'small', 'moderate', 'large', 'mild', 'trace', 'minimal', 'tiny', 'new', 'stable', 'persistent'}
def op_positive_to_negation(sents, rng, ctx):
    idx = []
    for i, s in enumerate(sents):
        m = POS_NP.match(s)
        if m and len(finding_keys(m.group(3))) == 1 and not re.search(r"\b(or|and)\b|,", s) and not HEDGE.search(s) \
                and not NEG.search(s) and not re.search(r"\b(again|seen|noted|identified|present)\b", m.group(3), re.I):
            idx.append(i)
    if not idx:
        return None
    i = rng.choice(idx)
    m = POS_NP.match(sents[i])
    mods = [w for w in m.group(2).split() if w.lower() not in SEVERITY_MODS]
    np_ = " ".join(mods + [m.group(3)]).lower()
    new = f"There is no {np_}." if m.group(1).lower() == 'is' else f"There are no {np_}."
    return sents[:i] + [new] + sents[i + 1:], i, i, 'omission'

LAT = re.compile(r"\b(left|right)\b", re.I)
def op_laterality_swap(sents, rng, ctx):
    LEFTVERB = re.compile(r"\b(?:was|were|been|is|are)\s+left\b|\bleft\s+(?:in place|behind)\b", re.I)
    idx = [i for i, s in enumerate(sents) if len(LAT.findall(s)) == 1 and not re.search(r"\bbilateral", s, re.I)
           and (has_finding(s) or has_device(s)) and is_positive(s) and not LEFTVERB.search(s)]
    if not idx:
        return None
    i = rng.choice(idx)
    s = sents[i]
    new = LAT.sub(lambda m: match_case(m.group(1), 'right' if m.group(1).lower() == 'left' else 'left'), s)
    return sents[:i] + [new] + sents[i + 1:], i, i, 'location'

SEV = {'mild': 'severe', 'severe': 'mild', 'small': 'large', 'large': 'small', 'minimal': 'extensive',
       'extensive': 'minimal', 'trace': 'large', 'tiny': 'large', 'slight': 'marked', 'marked': 'slight'}
SEVRE = re.compile(r"\b(" + "|".join(SEV) + r")\b", re.I)
def op_severity_change(sents, rng, ctx):
    def ok(s):
        m = SEVRE.search(s)
        if not m or len(SEVRE.findall(s)) != 1 or not has_finding(s) or not is_positive(s): return False
        if article_breaks(s[:m.start()], SEV[m.group(1).lower()]): return False
        after = [w.lower() for w in WORD.findall(s[m.end():])][:3]
        return any(w in FINDING_WORDS for w in after)
    idx = [i for i, s in enumerate(sents) if ok(s)]
    if not idx:
        return None
    i = rng.choice(idx)
    new = SEVRE.sub(lambda m: match_case(m.group(1), SEV[m.group(1).lower()]), sents[i])
    return sents[:i] + [new] + sents[i + 1:], i, i, 'severity'

MEAS = re.compile(r"\b(\d+(?:\.\d+)?)(\s?)(cm|mm)\b", re.I)
def op_measurement_change(sents, rng, ctx):
    def tripled(v):
        d = len(v.split('.')[1]) if '.' in v else 0
        return f"{float(v) * 3:.{d}f}"
    def ok(s):
        if len(MEAS.findall(s)) != 1 or not is_positive(s): return False
        m = MEAS.search(s)
        nv = tripled(m.group(1))
        an = nv.startswith('8') or re.match(r"1[18](?:\.|$)", nv) is not None
        return not article_breaks(s[:m.start()], 'a' if an else 'b')   # 'a'/'b' stand for vowel/consonant sound
    idx = [i for i, s in enumerate(sents) if ok(s)]
    if not idx:
        return None
    i = rng.choice(idx)
    def rep(m):
        v = m.group(1)
        d = len(v.split('.')[1]) if '.' in v else 0
        return f"{float(v) * 3:.{d}f}{m.group(2)}{m.group(3)}"
    new = MEAS.sub(rep, sents[i])
    return sents[:i] + [new] + sents[i + 1:], i, i, 'measurement'

TEMP = {'unchanged': 'worsened', 'stable': 'worsened', 'improved': 'worsened', 'improving': 'worsening',
        'worsened': 'improved', 'worsening': 'improving', 'increased': 'decreased', 'decreased': 'increased',
        'new': 'unchanged'}
TEMPRE = re.compile(r"\b(" + "|".join(TEMP) + r")\b", re.I)
COMPARE = re.compile(r"\b(since|compared|prior|previous|interval)\b", re.I)
def op_temporal_change(sents, rng, ctx):
    def ok(s):
        m = TEMPRE.search(s)
        if not m or len(TEMPRE.findall(s)) != 1 or not has_finding(s) or NEG.search(s) or HEDGE.search(s): return False
        if article_breaks(s[:m.start()], TEMP[m.group(1).lower()]): return False
        if m.group(1).lower() in ('increased', 'decreased') and not COMPARE.search(s): return False
        return True
    idx = [i for i, s in enumerate(sents) if ok(s)]
    if not idx:
        return None
    i = rng.choice(idx)
    new = TEMPRE.sub(lambda m: match_case(m.group(1), TEMP[m.group(1).lower()]), sents[i])
    return sents[:i] + [new] + sents[i + 1:], i, i, 'comparison'

# ---- null operators ----

def op_identity(sents, rng, ctx):
    return list(sents), None, None, 'null_identity'

def op_reorder(sents, rng, ctx):
    idx = [i for i in range(len(sents) - 1) if not ANAPHORA.search(sents[i]) and not ANAPHORA.search(sents[i + 1])]
    if not idx:
        return None
    i = rng.choice(idx)
    new = list(sents); new[i], new[i + 1] = new[i + 1], new[i]
    return new, (i, i + 1), (i, i + 1), 'null_reorder'

SYN = [
    (re.compile(r"^There (?:is|are) no (.+)$", re.I), lambda m: f"No {m.group(1)}"),
    (re.compile(r"^No (?!evidence of )(?!.*\b(?:is|are|was|were|seen|identified|noted|present)\b)(.+?)\.$"), lambda m: f"There {'are' if is_plural(m.group(1)) else 'is'} no {m.group(1)}."),
    (re.compile(r"\bwithin normal limits\b", re.I), lambda m: "normal"),
    (re.compile(r"^No evidence of (.+)$", re.I), lambda m: f"No {m.group(1)}"),
    (re.compile(r"\b(is|are) seen\b", re.I), lambda m: f"{m.group(1)} identified"),
    (re.compile(r"^The lungs\b"), lambda m: "Lungs"),
]
def op_synonym(sents, rng, ctx):
    cands = []
    for i, s in enumerate(sents):
        for k, (pat, fn) in enumerate(SYN):
            if pat.search(s) and not (k == 1 and ' or ' in s):
                cands.append((i, k))
    if not cands:
        return None
    i, k = rng.choice(cands)
    pat, fn = SYN[k]
    new = pat.sub(fn, sents[i], count=1)
    if new == sents[i]:
        return None
    return sents[:i] + [new] + sents[i + 1:], i, i, 'null_synonym'

PAD = [("No pneumothorax.", {'pneumothorax', 'pneumothoraces', 'hydropneumothorax'}),
       ("No pleural effusion.", {'effusion', 'effusions', 'hydropneumothorax', 'hydrothorax', 'fluid', 'blunting',
                                 'blunted', 'costophrenic'}),
       ("No focal consolidation.", {'consolidation', 'consolidations', 'pneumonia', 'infiltrate', 'infiltrates', 'opacity',
                                    'opacities', 'opacification', 'airspace', 'aspiration'}),
       ("No pulmonary edema.", {'edema', 'congestion', 'congested', 'overload', 'chf', 'failure', 'kerley'}),
       ("No acute osseous abnormality.", {'osseous', 'bony', 'bone', 'bones', 'fracture', 'fractures', 'rib', 'ribs',
                                          'vertebral', 'lytic', 'sclerotic', 'dislocation'})]
def op_benign_addition(sents, rng, ctx):
    if sents and sents[-1][-1:] not in '.!?':      # appended text would merge with an unpunctuated last sentence
        return None
    here = set(words(join(sents)))
    for s, keys in PAD:
        if not (keys & here):
            return list(sents) + [s], None, len(sents), 'null_benign_addition'
    return None

def op_format(sents, rng, ctx):
    return list(sents), None, None, 'null_format'   # rendered with newlines by render()

ERROR_OPS = {'E1_delete': op_delete_positive, 'E2_insert': op_insert_foreign,
             'E3_neg_to_pos': op_negation_to_positive, 'E4_pos_to_neg': op_positive_to_negation,
             'E5_laterality': op_laterality_swap, 'E6_severity': op_severity_change,
             'E7_measurement': op_measurement_change, 'E8_temporal': op_temporal_change}
NULL_OPS = {'N1_identity': op_identity, 'N2_reorder': op_reorder, 'N3_format': op_format,
            'N4_synonym': op_synonym, 'N5_benign_add': op_benign_addition}

def render(sents, op):
    return "\n".join(sents) if op == 'N3_format' else join(sents)

def make_pairs(ref_text, rng_seed, ctx):
    """All single-edit pairs for one reference. Spans are [start, end) char offsets of the
    edited sentence in the reference (ref_spans) and in the candidate (cand_spans)."""
    sents = split_sentences(ref_text)
    ref = join(sents)
    rs = spans(sents)
    out = []
    for name, fn in list(ERROR_OPS.items()) + list(NULL_OPS.items()):
        rng = random.Random(f"{rng_seed}|{name}")
        r = fn(sents, rng, ctx)
        if r is None:
            continue
        new, ri, ci, cat = r
        cand = render(new, name)
        if name != 'N1_identity' and cand == ref:
            continue
        cs = spans(new) if name != 'N3_format' else None
        ix = lambda x: () if x is None else (x if isinstance(x, tuple) else (x,))
        out.append({'op': name, 'family': 'error' if name in ERROR_OPS else 'null', 'category': cat,
                    'n_errors': 1 if name in ERROR_OPS else 0, 'reference': ref, 'candidate': cand,
                    'ref_spans': [list(rs[j]) for j in ix(ri)],
                    'cand_spans': [list(cs[j]) for j in ix(ci)] if cs is not None else []})
    return out

def make_compound(ref_text, rng_seed, ctx, k):
    """k distinct error edits on distinct sentences (k = 2 or 3). Returns dict or None."""
    sents = split_sentences(ref_text)
    rng = random.Random(f"{rng_seed}|compound{k}")
    names = list(ERROR_OPS); rng.shuffle(names)
    cur = list(sents); touched = set(); applied = []
    for name in names:
        if len(applied) == k:
            break
        r = ERROR_OPS[name](cur, random.Random(f"{rng_seed}|{name}|c{k}"), ctx)
        if r is None:
            continue
        new, ri, ci, cat = r
        # only accept edits whose sentence index was not touched before (no stacking on one sentence)
        tgt = ri if ri is not None else ci
        tgt = tgt[0] if isinstance(tgt, tuple) else tgt
        if tgt in touched or len(new) != len(cur) and name not in ('E1_delete', 'E2_insert'):
            continue
        if name in ('E1_delete', 'E2_insert') and applied:
            continue  # length-changing ops only as the first edit, keeps indices aligned
        cur = new; touched.add(tgt if tgt is not None else -1); applied.append((name, cat))
    if len(applied) < k:
        return None
    return {'op': f'C{k}_compound', 'family': 'error', 'category': '+'.join(c for _, c in applied),
            'n_errors': k, 'components': [n for n, _ in applied], 'reference': join(sents), 'candidate': join(cur),
            'ref_spans': [], 'cand_spans': []}
