#!/usr/bin/env python3
"""Deterministic readout parsers (CPU). Never prints text; returns numbers, flags and private item lists.
  direct_count(text)    -> int >= 0 or None   (first integer after removing <think> blocks; None after an unclosed one)
  leading_int(text)     -> int or None        (integer at the very start; used for truncated outputs)
  enumerate_items(text) -> dict(n_items, n_sig, total_field, n_bad_category, items=[{category, significant, quotes}]) or None
  holistic(text)        -> int in 1..5 or None
  edit_output(text)     -> dict(applicable, edited) or None        (editor output: applicable, edited_findings)
  oracle_verdict(text)  -> dict(meaning_changed, category, significant) or None   (oracle output: meaning_changed, category)
clean() runs first in every parser: it removes <think>...</think> blocks and keeps only the final channel of gpt-oss
(harmony format) outputs.
"""
import re, json
THINK = re.compile(r'<think>.*?</think>', re.S | re.I)
OPEN = re.compile(r'<think>', re.I)
INT = re.compile(r'(?<![\d.])(\d{1,3})(?!\d|\.\d)')
LEAD = re.compile(r'^\W*(\d{1,3})\b')
HFINAL = re.compile(r'<\|channel\|>\s*final\b[^<]*(?:<\|constrain\|>[^<]*)?<\|message\|>')
HSTOP = re.compile(r'<\|(?:return|end|call|start)\|>')
def clean(t):
    t = THINK.sub('', t or '').split('</think>')[-1]
    # A <think> the generation opened and never closed: it stopped inside its reasoning (token limit), so there is no
    # answer to read: ''. A template that opens <think> in the prompt leaves no tag in such an
    # output; e_eval's OPTION think_open covers that case.
    if OPEN.search(t): return ''
    # gpt-oss harmony output: the answer is the text after the last '<|channel|>final ... <|message|>' header, up to the
    # next stop token ('<|return|>', '<|end|>', '<|call|>', '<|start|>'); '' if the reasoning never reached the final
    # channel. With special tokens skipped, the channels appear as 'analysis...assistantfinal...'. Other models' outputs
    # never contain '<|channel|>' nor start with 'analysis' glued to the reasoning or followed by 'assistantfinal', so
    # their cleaning is unchanged.
    if '<|channel|>' in t:                            # special tokens kept
        f = list(HFINAL.finditer(t))
        t = HSTOP.split(t[f[-1].end():], 1)[0] if f else ''
    elif t.lstrip().startswith('analysis'):           # special tokens skipped (vLLM default): analysis...assistantfinal...
        if 'assistantfinal' in t: t = t.rsplit('assistantfinal', 1)[1]
        elif t.lstrip()[8:9].isalnum(): t = ''
    return t.strip()
def direct_count(text):
    m = INT.search(clean(text))
    return int(m.group(1)) if m else None
def leading_int(text):
    m = LEAD.match(clean(text))
    return int(m.group(1)) if m else None
def _first_json(t):
    s = t.find('{')
    while s != -1:
        depth = 0; inq = False; esc = False
        for i in range(s, len(t)):
            c = t[i]
            if inq:
                if esc: esc = False
                elif c == '\\': esc = True
                elif c == '"': inq = False
            elif c == '"': inq = True
            elif c == '{': depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    try: return json.loads(t[s:i + 1])
                    except Exception: break
        s = t.find('{', s + 1)
    return None
CATRE = re.compile(r'^\(?\s*([A-F])(?=$|[\s).:=\-])')
def _cat(x):
    m = CATRE.match(str(x if x is not None else '').strip().upper())
    return m.group(1) if m else 'BAD'
def _sig(x):
    return x is True or (isinstance(x, str) and x.strip().lower() == 'true')
def enumerate_items(text):
    o = _first_json(clean(text))
    if not isinstance(o, dict) or not isinstance(o.get('discrepancies'), list): return None
    items = []
    for x in o['discrepancies']:
        if not isinstance(x, dict): continue
        quotes = [x.get(k).strip() for k in ('candidate_quote', 'reference_quote') if isinstance(x.get(k), str) and x.get(k).strip()]
        items.append({'category': _cat(x.get('category')), 'significant': _sig(x.get('clinically_significant')), 'quotes': quotes})
    tf = o.get('total')
    try: tf = int(tf)
    except Exception: tf = None
    return {'n_items': len(items), 'n_sig': sum(1 for it in items if it['significant']), 'total_field': tf,
            'n_bad_category': sum(1 for it in items if it['category'] == 'BAD'), 'items': items}
def holistic(text):
    m = re.search(r'(?<!\d)([1-5])(?!\d)', clean(text))
    return int(m.group(1)) if m else None
def _yn(x, unsure=False):
    if x is True: return 'yes'
    if x is False: return 'no'
    v = str(x if x is not None else '').strip().lower()
    if v in ('yes', 'true'): return 'yes'
    if v in ('no', 'false'): return 'no'
    if unsure and v in ('unsure', 'uncertain'): return 'unsure'
    return None
def edit_output(text):
    o = _first_json(clean(text))
    if not isinstance(o, dict): return None
    ap = _yn(o.get('applicable'))
    if ap is None: return None
    if ap == 'no': return {'applicable': False, 'edited': ''}
    ed = o.get('edited_findings')
    if not isinstance(ed, str) or not ed.strip(): return None
    return {'applicable': True, 'edited': ed}
def oracle_verdict(text):
    o = _first_json(clean(text))
    if not isinstance(o, dict): return None
    mc = _yn(o.get('meaning_changed'), unsure=True)
    if mc is None: return None
    c = str(o.get('category') if o.get('category') is not None else '').strip()
    cat = 'none' if c.lower() in ('', 'none') else _cat(c)
    return {'meaning_changed': mc, 'category': cat, 'significant': _yn(o.get('clinically_significant'))}
