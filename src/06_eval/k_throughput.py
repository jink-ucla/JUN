#!/usr/bin/env python3
"""Throughput of the frozen JUN and its 27B teacher (declared, reported descriptively), from the timing run's record only:
--record FILE is the run_private.py receipt (its printed JSON: exit code and the AGG lines) of scripts/infer_jun.sh --timing;
reads no private file. Writes results/JUN2/THROUGHPUT_frozen.json:
  per component (trace adapter, list adapter, teacher): pairs, generation seconds (engine load excluded; jun2_infer.py rounds
  them to whole seconds), pairs per second, prompt and output tokens per pair, and wall seconds including engine load;
  JUN (one trace and one list pass per pair): seconds, pairs per second, wall seconds; the teacher's; and the ratios.
Refuses unless the run exited 0 and every component wrote all pairs with none truncated. Tags and the engine settings
default to the as-run values.
  k_throughput.py --record RECEIPT.json [--gpu 'NVIDIA H100 NVL'] [--out PATH] [--trace-tag rt2_s1702] [--list-tag rl1_s1703]
                  [--teacher-tag q27fp8] [--engine SETTINGS]"""
import os, re, sys, glob, json, hashlib, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
ENGINE = 'vLLM 0.17.1, greedy, thinking off, max-model-len 6144, max-num-seqs 128, gpu-mem 0.85, tp 1, chunk 512'
ap = argparse.ArgumentParser()
ap.add_argument('--record', required=True, help='run_private.py receipt JSON of scripts/infer_jun.sh --timing')
ap.add_argument('--gpu', default=None); ap.add_argument('--out', default=f'{WORK}/results/JUN2/THROUGHPUT_frozen.json')
ap.add_argument('--trace-tag', default='rt2_s1702'); ap.add_argument('--list-tag', default='rl1_s1703'); ap.add_argument('--teacher-tag', default='q27fp8')
ap.add_argument('--engine', default=ENGINE, help='engine settings recorded in the output')
a = ap.parse_args()
rec = a.record; raw = open(rec, 'rb').read(); d = json.loads(raw)
if d.get('exit') != 0: sys.exit('k_throughput refused: the timing run did not exit 0')
TASK = {f'{a.trace_tag}.rtest924.jsonl': 'trace', f'{a.list_tag}.renum_test924.jsonl': 'list', f'{a.teacher_tag}.renum_test924.jsonl': 'teacher'}
C, rows = {}, {}
for line in d.get('agg') or []:
    kv = dict(re.findall(r'(\w+)=(\S+)', str(line)))
    if kv.get('task') in TASK and 'manifest_rows' in kv: rows[TASK[kv['task']]] = int(kv['manifest_rows'])
    if kv.get('task') in TASK and kv.get('phase') == 'done':
        C.setdefault(TASK[kv['task']], {}).update(written=int(kv['written']), truncated=int(kv['truncated']), seconds=int(kv['seconds']),
                                                   prompt_tokens=int(kv['prompt_tokens']), completion_tokens=int(kv['completion_tokens']))
    if kv.get('step') == 'timing' and kv.get('task') in ('trace', 'list', 'teacher'): C.setdefault(kv['task'], {})['wall_s'] = int(kv['wall_s'])
for c in ('trace', 'list', 'teacher'):
    x = C.get(c) or {}
    if not {'written', 'wall_s'} <= set(x): sys.exit(f'k_throughput refused: component {c} incomplete in the record')
    if x['written'] != rows.get(c) or x['truncated'] != 0 or x['seconds'] <= 0: sys.exit(f'k_throughput refused: component {c} did not write all pairs untruncated')
n = C['trace']['written']
if not C['list']['written'] == C['teacher']['written'] == n: sys.exit('k_throughput refused: components scored different numbers of pairs')
comp = {c: {'pairs': x['written'], 'seconds': x['seconds'], 'pairs_per_s': x['written'] / x['seconds'], 'wall_s': x['wall_s'],
            'prompt_tokens_per_pair': x['prompt_tokens'] / x['written'], 'completion_tokens_per_pair': x['completion_tokens'] / x['written'],
            'prompt_tokens': x['prompt_tokens'], 'completion_tokens': x['completion_tokens']} for c, x in C.items()}
js = comp['trace']['seconds'] + comp['list']['seconds']; jw = comp['trace']['wall_s'] + comp['list']['wall_s']
out = {'what': f'Throughput of the frozen JUN (trace adapter {a.trace_tag}, list adapter {a.list_tag}) and Qwen3.8-27B-FP8 with the frozen ENUM '
               'prompt, one after another in one job on one GPU, test-mode engine settings (declared); descriptive',
       'record': os.path.relpath(os.path.abspath(rec), WORK), 'record_sha256': hashlib.sha256(raw).hexdigest(), 'job_seconds': d.get('seconds'), 'gpu': a.gpu,
       'engine': a.engine,
       'seconds_note': 'generation seconds exclude engine load and are rounded to whole seconds by jun2_infer.py; wall seconds include engine load',
       'pairs': n, 'components': comp,
       'jun': {'seconds': js, 'pairs_per_s': n / js, 'wall_s': jw,
               'completion_tokens_per_pair': (comp['trace']['completion_tokens'] + comp['list']['completion_tokens']) / n},
       'teacher': {'seconds': comp['teacher']['seconds'], 'pairs_per_s': comp['teacher']['pairs_per_s'], 'wall_s': comp['teacher']['wall_s']},
       'ratio_teacher_over_jun_seconds': comp['teacher']['seconds'] / js, 'ratio_teacher_over_jun_wall': comp['teacher']['wall_s'] / jw}
tmp = a.out + '.tmp'; json.dump(out, open(tmp, 'w'), indent=1, sort_keys=True); os.replace(tmp, a.out)
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in
                  {'pairs': n, **{f'{c}_s': x['seconds'] for c, x in comp.items()}, **{f'{c}_pps': x['pairs_per_s'] for c, x in comp.items()},
                   'jun_s': js, 'jun_pps': n / js, 'jun_wall': jw, 'teacher_wall': comp['teacher']['wall_s'],
                   'ratio': out['ratio_teacher_over_jun_seconds'], 'ratio_wall': out['ratio_teacher_over_jun_wall']}.items()}))
