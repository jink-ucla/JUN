#!/usr/bin/env python3
"""JUN2 dual-teacher data (CPU, private). The aligner gold (JL2 trace) and the 27B enumeration (frozen ENUM prompt:
a list of discrepancies with category, quotes and clinical significance) make complementary errors on the development
views, so JUN learns both (the trace and the list adapter task): one Qwen3.5-4B, two instructions, two interpretable
outputs, and a symbolic fusion of the two counts. The ENUM inputs are the same segmented sentences JUN sees, joined by
spaces, so the teacher, the training rows and the development rows share one text form. Prints counts only.
The ENUM prompts are read from prompts/system_enum_v1.txt and prompts/prompt_enum_v1.txt.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  g5_enum.py manifest SRC_TAG OUT_MANIFEST            enumeration manifest for the 27B teacher (train + val pairs)
  g5_enum.py view SRC_MANIFEST OUT_MANIFEST           the same text form for a JL2 manifest (development views)
  g5_enum.py build SRC_TAG RAW OUT_TAG [--mix]        ENUM training rows from the teacher's output (+ the JL2 rows)
  g5_enum.py merge OUT_TAG TAG1 TAG2 ...              concatenated, reshuffled train and val sets (data-scale tests)"""
import os, sys, json, re, random, collections, statistics
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, gen_parse as SP  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK; P = f'{WORK}/private/JUN2'
SYSTEM = open(os.path.join(_paths.PROMPTS, 'system_enum_v1.txt')).read()            # as jun2_infer sends it (not stripped)
TASK = open(os.path.join(_paths.PROMPTS, 'prompt_enum_v1.txt')).read()
_R, _C = re.compile(r'^\[R\d+\] (.*)$', re.M), re.compile(r'^\[C\d+\] (.*)$', re.M)


def texts(jun_input):
    """(reference, candidate) as JUN's segmented sentences joined by spaces."""
    return ' '.join(_R.findall(jun_input)), ' '.join(_C.findall(jun_input))


def target(text):
    """Canonical ENUM target from a teacher generation, or None: the discrepancy list re-serialised with total = len."""
    o = SP._first_json(SP.clean(text))
    if not isinstance(o, dict) or not isinstance(o.get('discrepancies'), list): return None
    ds = []
    for x in o['discrepancies']:
        if not isinstance(x, dict) or SP._cat(x.get('category')) == 'BAD': return None
        ds.append({'category': SP._cat(x.get('category')), 'candidate_quote': str(x.get('candidate_quote') or ''),
                   'reference_quote': str(x.get('reference_quote') or ''), 'clinically_significant': SP._sig(x.get('clinically_significant'))})
    return json.dumps({'discrepancies': ds, 'total': len(ds)}, ensure_ascii=False)


mode = sys.argv[1] if len(sys.argv) > 1 else ''
if mode == 'manifest':
    tag, out = sys.argv[2], sys.argv[3]; rows = []
    for split in ('train', 'val'):
        for r in map(json.loads, open(f'{P}/train/{tag}_{split}.jsonl')):
            ref, cand = texts(r['messages'][1]['content'])
            rows.append({'pair_uid': r['id'], 'reference': ref, 'candidate': cand})
    safeio.write_private(out, rows)
    safeio.agg(step='G5', task='manifest', n=len(rows))
elif mode == 'view':
    src, out = sys.argv[2], sys.argv[3]; rows = []
    for r in map(json.loads, open(src)):
        ref, cand = texts(r['jun_input'])
        rows.append({'pair_uid': r['pair_uid'], 'reference': ref, 'candidate': cand})
    safeio.write_private(out, rows)
    safeio.agg(step='G5', task='view', n=len(rows))
elif mode == 'build':
    tag, raw, out_tag = sys.argv[2], sys.argv[3], sys.argv[4]; mix = '--mix' in sys.argv
    gens = {}
    for l in open(raw):
        r = json.loads(l)
        g = r['gens'][0] if r.get('gens') else None
        gens[r['pair_uid']] = target(g['text']) if g and g.get('finish_reason') == 'stop' else None
    rng = random.Random(20261030)
    for split in ('train', 'val'):
        rows, bad, n_items = [], 0, []
        for r in map(json.loads, open(f'{P}/train/{tag}_{split}.jsonl')):
            t = gens.get(r['id'])
            if mix: rows.append(r)
            if t is None: bad += 1; continue
            ref, cand = texts(r['messages'][1]['content'])
            user = TASK.replace('{reference}', ref).replace('{candidate}', cand)
            rows.append({'id': r['id'] + ':enum', 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
                         'target': t, 'ops': r['ops'], 'kind': 'enum'})
            n_items.append(json.loads(t)['total'])
        rng.shuffle(rows)
        safeio.write_private(f'{P}/train/{out_tag}_{split}.jsonl', rows)
        safeio.agg(step='G5', task='build', target=split, n=len(rows), n_enum=len(n_items), dropped=bad,
                  mean_items=round(statistics.mean(n_items), 3), zero_share=round(sum(x == 0 for x in n_items) / max(len(n_items), 1), 3))
elif mode == 'merge':
    out_tag, srcs = sys.argv[2], sys.argv[3:]
    rng = random.Random(20261030)
    for split in ('train', 'val'):
        rows = [r for s in srcs for r in map(json.loads, open(f'{P}/train/{s}_{split}.jsonl'))]
        ids = collections.Counter(r['id'] for r in rows)
        rng.shuffle(rows)
        safeio.write_private(f'{P}/train/{out_tag}_{split}.jsonl', rows)
        safeio.agg(step='G5', task='merge', target=split, n=len(rows), n_enum=sum(r.get('kind') == 'enum' for r in rows),
                  dup_ids=sum(c > 1 for c in ids.values()))
else: raise SystemExit(__doc__)
