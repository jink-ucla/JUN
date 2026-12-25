"""JUN's single explanation: the reconciled trace + list. Pure functions; never prints text.

The JUN score fuses the trace count T (sum of policy weights w_i) and the list count L (number of items) with a fusion
weight w (0.5 in the paper, the default here):
    S = w * sum_i w_i + (1 - w) * L.
Pair each list item with at most one trace error item (same sentence, compatible error type). Then
    S = sum_matched (w * w_i + 1 - w) + sum_trace_only w * w_i + sum_list_only (1 - w),
which is the same number for ANY pairing (Proposition 3.1: the item contributions sum exactly to S): the reconciled list
is a faithful, item-level explanation of the score by construction. An error both readers report counts w * w_i + 1 - w
(1 for an unhedged error); an error only one reader reports counts w (trace) or 1 - w (list). The pairing only decides
how the items are presented, and the share of agreed weight is a per-pair agreement signal.
Missing outputs (Algorithm 1; the same rule at selection and test): T is counted over the trace lines that parse (0 when
none does or the trace is missing); when the list does not parse or is missing, S = T, and
reconcile(..., enum_items=None) explains it with every trace error at its full weight w_i (fused_score gives S); the
agreement is then 1."""
import re

# list category -> compatible trace statuses (ReXVal: A false finding, B missed finding, C location, D severity, E/F comparison)
COMPAT = {'A': {'ADDED', 'CONTRADICTED'}, 'B': {'MISSING', 'CONTRADICTED'}, 'C': {'LOCATION'}, 'D': {'SEVERITY', 'CERTAINTY'},
          'E': {'TEMPORAL', 'ADDED'}, 'F': {'TEMPORAL', 'MISSING'}}


def _norm(t):
    return re.sub(r'[^a-z0-9 ]', ' ', (t or '').lower()).split()


def _sent_of(quote, sents):
    """1-based index of the sentence that best contains the quote (token overlap), or 0."""
    q = set(_norm(quote))
    if not q: return 0
    best, bi = 0.0, 0
    for i, s in enumerate(sents, 1):
        w = set(_norm(s))
        if not w: continue
        ov = len(q & w) / len(q)
        if ov > best: best, bi = ov, i
    return bi if best >= 0.6 else 0


def fused_score(t, n_list, w=0.5):
    """S of Algorithm 1: w*T + (1-w)*L, or T when the list does not parse or is missing (n_list None)."""
    return t if n_list is None else w * t + (1.0 - w) * n_list


def reconcile(items, weights, enum_items, ref_sents, cand_sents, w=0.5):
    """items/weights: parsed JL2 items and their policy weights (jun2lib.item_weights); enum_items: dicts with category,
    candidate_quote, reference_quote, clinically_significant, or None when the list does not parse or is missing; w:
    fusion weight of the trace. Returns (rows, summary). Each row: kind ('both', 'trace', 'list'), contribution to the
    score, the trace item index or None, the list item index or None. The contributions sum to fused_score(T, L, w)."""
    if enum_items is None:                    # Algorithm 1: S = T, A = 1; every trace error at its full weight (no pairing)
        rows = [{'kind': 'trace', 'contrib': float(x), 'trace': i, 'list': None} for i, x in enumerate(weights) if x > 0]
        total = sum(r['contrib'] for r in rows)
        return rows, {'score': total, 'agreed_share': 1.0, 'agreed_share_strict': 1.0, 'n_both_strict': 0, 'n_both': 0,
                      'n_trace_only': len(rows), 'n_list_only': 0, 'list_parsed': False}
    errs = [i for i, w in enumerate(weights) if w > 0]
    anchors = [(_sent_of(e.get('reference_quote'), ref_sents), _sent_of(e.get('candidate_quote'), cand_sents)) for e in enum_items]

    def here(it, rs, cs):
        return (it['side'] == 'R' and rs and it['sent'] == rs) or (it['side'] == 'C' and cs and it['sent'] == cs) or \
               (it['side'] == 'R' and cs and it.get('link') == cs)
    used, match, strict_match = set(), {}, set()
    # pass 1: same sentence and compatible error type; pass 2: same sentence, any error type (the list often files a side
    # or size error as a missed plus a false finding). Only pass-1 pairs count as agreement in agreed_share_strict.
    for strict in (True, False):
        for j, e in enumerate(enum_items):
            if j in match: continue
            rs, cs = anchors[j]; ok = COMPAT.get(e.get('category'), set())
            for i in errs:
                if i in used or (strict and items[i]['status'] not in ok) or not here(items[i], rs, cs): continue
                used.add(i); match[j] = i
                if strict: strict_match.add(j)
                break
    rows = []
    for j in range(len(enum_items)):
        if j in match:
            rows.append({'kind': 'both', 'contrib': w * weights[match[j]] + (1.0 - w), 'trace': match[j], 'list': j, 'strict': j in strict_match})
        else:
            rows.append({'kind': 'list', 'contrib': 1.0 - w, 'trace': None, 'list': j})
    for i in errs:
        if i not in used:
            rows.append({'kind': 'trace', 'contrib': w * weights[i], 'trace': i, 'list': None})
    total = sum(r['contrib'] for r in rows)
    agreed = sum(r['contrib'] for r in rows if r['kind'] == 'both')
    agreed_strict = sum(r['contrib'] for r in rows if r['kind'] == 'both' and r.get('strict'))
    return rows, {'score': total, 'agreed_share': (agreed / total) if total > 0 else 1.0,
                  'agreed_share_strict': (agreed_strict / total) if total > 0 else 1.0, 'n_both_strict': len(strict_match),
                  'n_both': sum(r['kind'] == 'both' for r in rows), 'n_trace_only': sum(r['kind'] == 'trace' for r in rows),
                  'n_list_only': sum(r['kind'] == 'list' for r in rows)}
