"""JUN2 shared library. Pure functions, no I/O, never prints text.

segment()        deterministic sentence segmenter (used identically for training, inference and evaluation)
format_input()   numbered [R#]/[C#] presentation of a reference/candidate pair
render_target()  gold JL2 lines from an aligned item list (training targets)
parse_output()   tolerant JL2 parser (a line that does not parse is dropped: the model's own error, never an abstention)
score()          deterministic S2 scorer: typed error items -> weighted error count, plus a per-category breakdown
explain()        one plain-English sentence per error item (the interpretable trace)

Clinical scoring policies (POLICIES). Reported in the paper: P0 (the plain count, every non-MATCH line is one error),
P1 (JUN's policy), P1sig (the clinically-significant-error readout) and P6/P8 (lenient variants). The other entries
(P2-P5, P7, P6m/P6d/P6s/P6c, P6sig, P8sig) and soft_score() are development probes; they are kept because the MDEV
selection and e_eval's score kinds reference them.
"""
import re

# ----------------------------------------------------------------------------------------------------------------- segmenter
_ABBR = {'dr', 'mr', 'mrs', 'ms', 'vs', 'approx', 'e.g', 'i.e', 'st', 'fig', 'no', 'nos', 'resp', 'incl'}
_HEADER = re.compile(r'\b(?:FINDINGS|IMPRESSION|CONCLUSIONS?|RECOMMENDATIONS?(?:\(S\))?|NOTIFICATION|COMPARISON|'
                     r'INDICATION|HISTORY|TECHNIQUE|EXAMINATION|EXAM|WET READ|FINAL REPORT)\s*:', re.I)
_LISTNUM = re.compile(r'(?:(?<=\s)|^)(\d{1,2})[.)]\s+(?=[A-Za-z_(])')
_END = re.compile(r'([.!?])(\s+)(?=[A-Za-z0-9_(\["\'])')   # lower-case text (e.g. RadEvalX) splits too


def _split_on_periods(chunk):
    out, start = [], 0
    for m in _END.finditer(chunk):
        end = m.end(1)
        word = re.search(r'([A-Za-z.]+)\.$', chunk[start:end])
        if m.group(1) == '.' and word and word.group(1).lower().rstrip('.') in _ABBR:
            continue                                   # abbreviation, not a boundary
        if m.group(1) == '.' and re.search(r'\d\.$', chunk[start:end]) and re.match(r'\s+\d', chunk[end:]):
            continue                                   # "1. 2." style numbering handled elsewhere
        out.append(chunk[start:end]); start = m.end()
    out.append(chunk[start:])
    return out


def segment(text):
    """Split a report into sentences. Section headers and list numbers are boundaries and are removed.
    Deterministic and idempotent on its own output joined by spaces."""
    if not text:
        return []
    t = text.replace('\r', '\n')
    t = _HEADER.sub('\n\n', t)
    t = re.sub(r'\n\s*\n+', ' ', t)                 # paragraph break = hard boundary
    t = t.replace('\n', ' ')
    t = _LISTNUM.sub(' ', t)                       # numbered list items start new sentences
    out = []
    for chunk in t.split(' '):
        chunk = re.sub(r'\s+', ' ', chunk).strip()
        if not chunk:
            continue
        for s in _split_on_periods(chunk):
            s = s.strip().strip(';').strip()
            if re.search(r'[A-Za-z]', s):
                out.append(s)
    return out


def format_input(reference, candidate):
    r, c = segment(reference), segment(candidate)
    lines = ['REFERENCE REPORT:'] + [f'[R{i}] {s}' for i, s in enumerate(r, 1)]
    lines += ['', 'CANDIDATE REPORT:'] + [f'[C{i}] {s}' for i, s in enumerate(c, 1)]
    return '\n'.join(lines), len(r), len(c)


# ----------------------------------------------------------------------------------------------------------------- contract
STATUSES = ('MATCH', 'MISSING', 'CONTRADICTED', 'LOCATION', 'SEVERITY', 'CERTAINTY', 'TEMPORAL', 'ADDED')
LINKED = {'MATCH', 'CONTRADICTED', 'LOCATION', 'SEVERITY', 'CERTAINTY', 'TEMPORAL'}
POLARITIES = ('present', 'absent', 'uncertain')
_LINE = re.compile(r'^\s*([RC])(\d{1,3})\s*:\s*(.+?)\s*\|\s*(present|absent|uncertain)\s*\|\s*(.*?)\s*\|\s*'
                   r'(MATCH|MISSING|CONTRADICTED|LOCATION|SEVERITY|CERTAINTY|TEMPORAL|ADDED)(?:\s+C(\d{1,3}))?\s*$')


def render_line(item):
    """item: side ('R'/'C'), sent (int), finding, polarity, attrs (str), status, link (int or None)."""
    link = f" C{item['link']}" if item.get('link') else ''
    return f"{item['side']}{item['sent']}: {item['finding']} | {item['polarity']} | {item['attrs'] or '-'} | {item['status']}{link}"


def render_target(items):
    return '\n'.join(render_line(it) for it in items)


def parse_output(text, n_ref=None, n_cand=None):
    """Returns (items, stats). Lines that do not parse, or that point outside the numbered sentences, are dropped and
    counted; nothing is abstained."""
    items, bad, total = [], 0, 0
    for raw in (text or '').splitlines():
        if not raw.strip():
            continue
        total += 1
        m = _LINE.match(raw)
        if not m:
            bad += 1; continue
        side, sent, finding, pol, attrs, status, link = m.groups()
        sent = int(sent); link = int(link) if link else None
        if (side == 'R' and status == 'ADDED') or (side == 'C' and status != 'ADDED'):
            bad += 1; continue
        if (n_ref is not None and side == 'R' and not 1 <= sent <= max(n_ref, 1)) or \
           (n_cand is not None and side == 'C' and not 1 <= sent <= max(n_cand, 1)):
            bad += 1; continue
        if status in LINKED and link is None:
            link = 0                                   # unlinked judgement kept; link is cosmetic for scoring
        items.append({'side': side, 'sent': sent, 'finding': finding.strip().lower(), 'polarity': pol,
                      'attrs': '' if attrs.strip() in ('', '-') else attrs.strip().lower(), 'status': status, 'link': link})
    return items, {'lines': total, 'bad_lines': bad, 'items': len(items)}


# ----------------------------------------------------------------------------------------------------------------- scorer S2
_BASE = {'MISSING': {'present': 1.0, 'uncertain': 0.5, 'absent': 0.0}, 'ADDED': {'present': 1.0, 'uncertain': 0.5, 'absent': 0.0},
         'CONTRADICTED': 1.0, 'LOCATION': 1.0, 'SEVERITY': 1.0, 'CERTAINTY': 0.5, 'TEMPORAL': 1.0,
         'dedupe': True, 'family_merge': False, 'comparison_any': False, 'minor_zero': False, 'temporal_ref_only': False,
         'temporal_change_only': False, 'minor_w': 1.0, 'device_w': 1.0, 'temporal_once': False}
POLICIES = {
    # P1: declared primary. Absent-polarity omissions/additions are not errors; uncertain ones are half errors; a finding
    # stated twice on one side counts once.
    'P1': dict(_BASE),
    # P0: every non-MATCH line is one error (no clinical policy) - the plain count, for the ablation.
    'P0': dict(_BASE, MISSING={'present': 1.0, 'uncertain': 1.0, 'absent': 1.0}, ADDED={'present': 1.0, 'uncertain': 1.0, 'absent': 1.0},
               CERTAINTY=1.0, dedupe=False),
    # P2: P1 with absent-polarity omissions/additions at a quarter (normal statements carry a little information).
    'P2': dict(_BASE, MISSING={'present': 1.0, 'uncertain': 0.5, 'absent': 0.25}, ADDED={'present': 1.0, 'uncertain': 0.5, 'absent': 0.25}),
    # P3: P1 + a MISSING reference finding and an ADDED candidate finding of the same family on a compatible side are one
    # error (a different interpretation of one abnormality, e.g. atelectasis read as pneumonia), not two.
    'P3': dict(_BASE, family_merge=True),
    # P4: P1 + any omitted or added statement about change from a prior study is a comparison error, whatever its polarity
    # (ReXVal categories 5 and 6).
    'P4': dict(_BASE, comparison_any=True),
    'P5': dict(_BASE, family_merge=True, comparison_any=True),
    # P1sig: P1 restricted to clinically significant findings (minor chronic findings weigh 0); for significant-error targets.
    'P1sig': dict(_BASE, minor_zero=True, CERTAINTY=0.0),
    # P6: P3 + a change from the prior study is an error only when the reference states it and the candidate omits or
    # contradicts it (ReXVal category 6 / conflicts); candidate-only comparison wording is not counted; hedging weighs 0.25.
    'P6': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.25),
    # P7: P6 where only a reference-stated *change* (new/increased/decreased/resolved/improved/worsened) counts when omitted or
    # contradicted; 'unchanged/stable' describes no change (ReXVal category 6: "omission of comparison describing a change").
    'P7': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.25, temporal_change_only=True),
    # development-view probes of single clinical refinements of P6 (adopted only if better on all three views)
    'P6m': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.25, minor_w=0.5),
    'P6d': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.25, device_w=0.5),
    'P6s': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.25, SEVERITY=0.5),
    'P6c': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.0),
    # P8: P6 + an omitted or contradicted change from the prior study is one error per report, however many findings
    # the reference's comparison statement covers (ReXVal category 6, "omission of comparison describing a change").
    'P8': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.25, temporal_once=True),
    # P8sig: P8 restricted to clinically significant findings (minor chronic findings and hedging weigh 0), for the
    # clinically-significant-error targets
    'P8sig': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.0, temporal_once=True, minor_zero=True),
    # P6sig: P6 restricted to clinically significant findings (minor chronic findings and hedging weigh 0); derived from P6,
    # never selected
    'P6sig': dict(_BASE, family_merge=True, temporal_ref_only=True, CERTAINTY=0.0, minor_zero=True),
}
DEVICES = {'endotracheal tube', 'enteric tube', 'central venous catheter', 'picc', 'pacemaker', 'chest tube', 'tracheostomy tube',
           'pulmonary artery catheter', 'sternotomy', 'surgical clips', 'prosthetic valve', 'stent'}
CHANGE_WORDS = re.compile(r'\b(new|increased|decreased|unchanged|resolved|improved|worsened)\b')
REAL_CHANGE = re.compile(r'\b(new|increased|decreased|resolved|improved|worsened)\b')
MINOR = {'degenerative changes', 'scoliosis', 'granuloma', 'scarring', 'tortuous aorta', 'aortic calcification', 'surgical clips',
         'sternotomy', 'osteopenia', 'calcification', 'hyperinflation', 'emphysema', 'pleural thickening', 'interval change'}
CATEGORY = {'ADDED': 'false_finding', 'MISSING': 'missed_finding', 'CONTRADICTED': 'contradiction', 'LOCATION': 'location',
            'SEVERITY': 'severity', 'CERTAINTY': 'certainty', 'TEMPORAL': 'comparison'}


def _key(it):
    return (it['side'], re.sub(r'[^a-z0-9 ]', '', it['finding']).strip(), it['polarity'], it['status'])


def _canon(f):
    import atoms   # required: a failed import raises (a silent fallback would change P3, P5-P8 and P1sig scores)
    try:
        return atoms.norm_f(f), atoms.FAMILY.get(atoms.norm_f(f))
    except Exception:
        return f, None


def _side(attrs):
    m = re.search(r'\b(left|right|bilateral)\b', attrs or '')
    return m.group(1) if m else ''


def rexval_category(it, comparison=False):
    """ReXVal error category of a non-MATCH item: 1 false finding, 2 omission, 3 location, 4 severity (and certainty),
    5 comparison not in the reference, 6 omitted or contradicted change from a prior study."""
    st = it['status']
    if comparison:
        return '5' if st == 'ADDED' else '6'
    if st == 'ADDED': return '1'
    if st == 'MISSING': return '2'
    if st == 'CONTRADICTED': return '2' if it['polarity'] == 'present' else '1'
    if st == 'LOCATION': return '3'
    if st in ('SEVERITY', 'CERTAINTY'): return '4'
    return '6' if CHANGE_WORDS.search(it['attrs']) else '5'


def item_weights(items, policy='P1', status_of=None):
    """Per-item error weight under a policy (0 for MATCH, duplicates and merged items). status_of(i) may override the
    status of item i (used by the soft scorer); dedupe and family-merge decisions follow the hard statuses."""
    P = POLICIES[policy]
    seen, merged, out = set(), set(), []
    if P['family_merge']:
        miss = [i for i, it in enumerate(items) if it['status'] == 'MISSING' and it['polarity'] != 'absent']
        add = [j for j, it in enumerate(items) if it['status'] == 'ADDED' and it['polarity'] != 'absent']
        used = set()
        for i in miss:
            fi, ga = _canon(items[i]['finding'])
            if not ga: continue
            for j in add:
                if j in used: continue
                fj, gb = _canon(items[j]['finding'])
                si, sj = _side(items[i]['attrs']), _side(items[j]['attrs'])
                if gb == ga and (not si or not sj or si == sj or 'bilateral' in (si, sj)):
                    used.add(j); merged.add(j); break
    for idx, it in enumerate(items):
        st = status_of(idx) if status_of else it['status']
        if it['status'] == 'MATCH' and not status_of:
            out.append(0.0); continue
        if idx in merged:
            out.append(0.0); continue
        if P['dedupe']:
            k = _key(it)
            if k in seen:
                out.append(0.0); continue
            seen.add(k)
        if st == 'MATCH':
            out.append(0.0); continue
        f = it['finding']
        comparison = f in ('interval change', 'change', 'comparison')
        if P['comparison_any'] and comparison and st in ('MISSING', 'ADDED'):
            w = 1.0
        elif P['temporal_ref_only'] and ((st == 'TEMPORAL' and not CHANGE_WORDS.search(it['attrs'])) or (comparison and st == 'ADDED')):
            w = 0.0
        elif P['temporal_change_only'] and st == 'TEMPORAL' and not REAL_CHANGE.search(it['attrs']):
            w = 0.0
        else:
            w = P[st][it['polarity']] if isinstance(P[st], dict) else P[st]
        if P['minor_zero'] and _canon(f)[0] in MINOR:
            w = 0.0
        if P['minor_w'] != 1.0 and _canon(f)[0] in MINOR:
            w *= P['minor_w']
        if P['device_w'] != 1.0 and _canon(f)[0] in DEVICES and st in ('MISSING', 'ADDED'):
            w *= P['device_w']
        out.append(max(0.0, w))
    if P['temporal_once']:
        tmp = [i for i, it in enumerate(items) if out[i] > 0 and (status_of(i) if status_of else it['status']) == 'TEMPORAL']
        if len(tmp) > 1:
            keep = max(tmp, key=lambda i: out[i])
            for i in tmp:
                if i != keep: out[i] = 0.0
    return out


def score(items, policy='P1'):
    """Weighted error count. Returns (total, weighted counts by ReXVal category '1'..'6')."""
    ws = item_weights(items, policy)
    total, cats = 0.0, {}
    for it, w in zip(items, ws):
        if w <= 0: continue
        c = rexval_category(it, it['finding'] in ('interval change', 'change', 'comparison'))
        total += w; cats[c] = cats.get(c, 0.0) + w
    return total, cats


_STATUS_WORDS = ('MATCH', 'MISSING', 'CONTRADICTED', 'LOCATION', 'SEVERITY', 'CERTAINTY', 'TEMPORAL')


def _compatible(tok):
    t = (tok or '').strip().upper()
    if not t or not t[0].isalpha(): return []
    return [w for w in _STATUS_WORDS if w.startswith(t) or t.startswith(w)]


_SPECIAL = re.compile(r'^<\|[a-z_]+\|>$')


def token_text(gen_tokens):
    """(text, start offset of each token) of a stored generation. Special tokens (the end-of-turn marker, which vLLM
    keeps in the per-token stream but not in the text) are dropped; appended to the last line, the marker would keep
    that line from parsing in the token-level scorers."""
    text, offs = '', []
    for tok, _ in gen_tokens:
        offs.append(len(text))
        if not _SPECIAL.match(tok or ''): text += tok or ''
    return text, offs


def soft_score(gen_tokens, n_ref=None, n_cand=None, policy='P6'):
    """Probabilistic version of score(): each reference line contributes its policy weight in expectation over the
    model's status distribution at the status token (top-K alternatives, renormalised; an alternative compatible with
    several statuses is resolved with the next position's alternatives when it is the chosen branch, else split evenly).
    Candidate (ADDED) lines, de-duplication and family merges follow the generated (hard) statuses.
    gen_tokens: list of [chosen_token_text, [[alt_text, logprob], ...]]."""
    import math
    text, offs = token_text(gen_tokens)
    items, _ = parse_output(text, n_ref, n_cand)
    # locate the status token of each parsed line, in order
    dists, k = [], 0
    pos = 0
    for raw in text.split('\n'):
        line_start = pos; pos += len(raw) + 1
        m = _LINE.match(raw)
        if not m: continue
        side, sent = m.group(1), int(m.group(2))
        st = m.group(6)
        if (side == 'R' and st == 'ADDED') or (side == 'C' and st != 'ADDED'): continue
        if (n_ref is not None and side == 'R' and not 1 <= sent <= max(n_ref, 1)) or (n_cand is not None and side == 'C' and not 1 <= sent <= max(n_cand, 1)):
            continue
        if side == 'C':
            dists.append(None); continue
        ch = line_start + m.start(6)
        ti = max(i for i, o in enumerate(offs) if o <= ch) if offs else None
        dist = {}
        if ti is not None:
            alts = gen_tokens[ti][1] or []
            chosen = gen_tokens[ti][0]
            for at, lp in alts:
                comp = _compatible(at)
                if not comp: continue
                p = math.exp(lp)
                if len(comp) > 1 and at == chosen and ti + 1 < len(gen_tokens):
                    sub = {}
                    for bt, blp in gen_tokens[ti + 1][1] or []:
                        full = ((at or '').strip() + (bt or '').strip()).upper()
                        c2 = [w for w in comp if w.startswith(full) or full.startswith(w)]
                        if len(c2) == 1: sub[c2[0]] = sub.get(c2[0], 0.0) + math.exp(blp)
                    z = sum(sub.values())
                    if z > 0:
                        for w, q in sub.items(): dist[w] = dist.get(w, 0.0) + p * q / z
                        continue
                for w in comp: dist[w] = dist.get(w, 0.0) + p / len(comp)
        z = sum(dist.values())
        dists.append({w: q / z for w, q in dist.items()} if z > 0 else None)
    if len(dists) != len(items):
        return score(items, policy)[0], items
    hard = item_weights(items, policy)
    total = 0.0
    for i, (it, d) in enumerate(zip(items, dists)):
        if it['side'] == 'C' or not d:
            total += hard[i]; continue
        if hard[i] == 0.0 and it['status'] != 'MATCH':
            continue                                    # de-duplicated or merged in hard mode
        exp = 0.0
        for w, q in d.items():
            exp += q * item_weights([dict(it, status=w)], policy)[0]
        total += exp
    return total, items


_WHY = {'MISSING': 'the candidate does not report it', 'ADDED': 'the reference does not report it',
        'CONTRADICTED': 'the candidate states the opposite', 'LOCATION': 'the candidate gives a different location or side',
        'SEVERITY': 'the candidate gives a different severity or size', 'CERTAINTY': 'the candidate states it with different certainty',
        'TEMPORAL': 'the candidate describes a different change over time'}


def explain(it):
    if it['status'] == 'MATCH':
        return None
    where = f"reference sentence R{it['sent']}" if it['side'] == 'R' else f"candidate sentence C{it['sent']}"
    if it.get('link'):
        where += f" vs candidate sentence C{it['link']}"
    attrs = f" ({it['attrs']})" if it['attrs'] else ''
    return f"{it['status'].lower()}: {it['finding']}{attrs}, {it['polarity']}, at {where}; {_WHY[it['status']]}."
