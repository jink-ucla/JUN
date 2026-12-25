"""CPU test of src/05_infer/llm_infer.py with a stand-in vLLM module (no GPU, no model; synthetic inputs only).
Run: python3 tests/test_llm_infer_fake.py
The runner-refusal and zone-refusal cases run with JUN_STRICT=1; every other case runs in the default open mode."""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import json, subprocess, tempfile, textwrap  # noqa: E402
LLM_INFER = os.path.join(_paths.SRC, '05_infer', 'llm_infer.py')
d = tempfile.mkdtemp(prefix='llminfer_')
os.makedirs(os.path.join(d, 'vllm'))
open(os.path.join(d, 'vllm', '__init__.py'), 'w').write(textwrap.dedent('''
    class _Tok:
        bos_token_id = 1
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return '<bos>' + ' '.join(m['content'] for m in msgs)
        def __call__(self, text, add_special_tokens=False):
            return {'input_ids': list(range(len(text.split())))}
    class _C:
        def __init__(self, t): self.text = t; self.finish_reason = 'stop'; self.token_ids = [0, 1]; self.cumulative_logprob = -0.5; self.logprobs = None
    class _O:
        def __init__(self, p): self.prompt_token_ids = p['prompt_token_ids']; self.outputs = [_C('2')]
    class SamplingParams:
        def __init__(self, **kw): self.kw = kw
    class LLM:
        def __init__(self, **kw): pass
        def get_tokenizer(self): return _Tok()
        def generate(self, prompts, sp, use_tqdm=False):
            assert all(isinstance(p, dict) and 'prompt_token_ids' in p for p in prompts)
            return [_O(p) for p in prompts]
'''))
root = os.path.join(d, 'work'); priv = os.path.join(root, 'private', 'B'); os.makedirs(priv); os.makedirs(os.path.join(root, 'qual'))
man = os.path.join(priv, 'm.jsonl'); out = os.path.join(priv, 'raw.jsonl')
open(man, 'w').write(''.join(json.dumps({'pair_uid': f'p{i}', 'reference': 'ref text', 'candidate': 'cand text'}) + '\n' for i in range(5)))
prompt = os.path.join(d, 'p.txt'); open(prompt, 'w').write('R: {reference} C: {candidate}')
out2 = os.path.join(priv, 'raw2.jsonl')
cmd = [sys.executable, LLM_INFER, '--model', 'x', '--manifest', man, '--task', f'{prompt}|{out}|8', '--task', f'{prompt}|{out2}|16', '--chunk', '2']
env = dict(os.environ, PYTHONPATH=d, JUN_WORK=root, JUN_RUN_PRIVATE='1'); env.pop('JUN_STRICT', None)
r = subprocess.run(cmd, capture_output=True, text=True, env=dict(env, JUN_RUN_PRIVATE='0', JUN_STRICT='1'))
assert r.returncode != 0 and 'run_private' in r.stderr, 'direct run not refused'
bad = [sys.executable, LLM_INFER, '--model', 'x', '--manifest', man, '--task', f'{prompt}|{os.path.join(root, "qual", "o.jsonl")}|8']
r = subprocess.run(bad, capture_output=True, text=True, env=dict(env, JUN_STRICT='1'))
assert r.returncode != 0 and 'less restricted' in r.stderr, 'private-to-qual write not refused'
r = subprocess.run(cmd, capture_output=True, text=True, env=env); assert r.returncode == 0, r.stderr
assert sum(1 for _ in open(out)) == 5 and sum(1 for _ in open(out2)) == 5
data = open(out).read(); open(out, 'w').write(data[: data.rfind('\n', 0, len(data) - 1) + 1] + data[data.rfind('\n', 0, len(data) - 1) + 1:][:10])  # simulate a kill mid-line
r = subprocess.run(cmd, capture_output=True, text=True, env=env); assert r.returncode == 0, r.stderr
rows = [json.loads(l) for l in open(out)]
assert sorted(x['pair_uid'] for x in rows) == [f'p{i}' for i in range(5)], 'resume lost or duplicated a row'
r = subprocess.run([sys.executable, LLM_INFER, '--model', 'x', '--manifest', man, '--task', f'{prompt}|{out}|32'], capture_output=True, text=True, env=env)
assert r.returncode != 0 and 'different settings' in r.stderr, 'settings mismatch not refused'
import llm_infer  # noqa: E402
assert llm_infer.fill('A {reference} B {instruction} {"x": 1} {candidate}', {'reference': 'r {candidate} \\1', 'instruction': 'i', 'candidate': 'c'}) == 'A r {candidate} \\1 B i {"x": 1} c'
ptmpl = os.path.join(d, 'pe.txt'); open(ptmpl, 'w').write('Do {instruction} to {reference}')
r = subprocess.run([sys.executable, LLM_INFER, '--model', 'x', '--manifest', man, '--task', f'{ptmpl}|{os.path.join(priv, "e.jsonl")}|8'], capture_output=True, text=True, env=env)
assert r.returncode != 0 and 'lack template fields: instruction' in r.stderr, 'missing template field not refused'
man2 = os.path.join(priv, 'm2.jsonl'); open(man2, 'w').write(''.join(json.dumps({'pair_uid': f'e{i}', 'reference': 'ref', 'instruction': 'edit'}) + '\n' for i in range(3)))
r = subprocess.run([sys.executable, LLM_INFER, '--model', 'x', '--manifest', man2, '--task', f'{ptmpl}|{os.path.join(priv, "e.jsonl")}|8', '--top-k', '20'], capture_output=True, text=True, env=env)
assert r.returncode == 0 and sum(1 for _ in open(os.path.join(priv, 'e.jsonl'))) == 3, r.stderr
assert json.loads(open(os.path.join(priv, 'e.jsonl')).readline())['meta']['top_k'] == 20
print('llm_infer fake-engine tests passed')
