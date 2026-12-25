#!/usr/bin/env python3
"""The calls that GEMA-Score's authors document for their distilled X-ray model (library of run_gema_vllm.py and run_gema.py):
  script   Distilled_Model.py of their repository (commit be3f9f2); the prompt text is taken from that file
  readme   the local example of the README
  card     the prompt of the model card
  chat     the script's request, sent through the tokenizer's chat template
  mfscript, mfcard   the script's or the card's request in the TEMPLATE of the Modelfile that the authors ship with the model
  Calls(root)            root: a checkout of the authors' repository; .prompt(variant, reference, candidate) -> text; .read(text) -> the object that the
                         script's own extract_json_between_keys finds, and its weighted_final_score
  token_ids(tok, ...)    the prompt's tokens: chat template for 'chat', no added special tokens for the Modelfile's template, else the tokenizer's default
  LAST                   the last "weighted_final_score" number of a reply ('loose' in the outputs)
  FIRST                  the first one, which is the score that the article reads (gema_first.py)
"""
import ast, json, os, re
VARIANTS = ('script', 'readme', 'card', 'chat', 'mfscript', 'mfcard')
KEYS = ('entity_name', 'location', 'severity', 'uncertainty')
CARD = '{' + ', '.join(f'\\"{k} {e}\\": <int>, \\"{k} {e}_explanation\\": <string>' for k in KEYS for e in ('false_prediction', 'omission')) + ', ' + \
       ', '.join(f'\\"{k}_score\\": <float>, \\"{k}_reason\\": <string>' for k in ('completeness', 'readability', 'clinical_utility')) + ', \\"weighted_final_score\\": <float>}'
LAST = re.compile(r'weighted_final_score\\?"?\s*:\s*\\?"?(-?\d+(?:\.\d+)?)')
FIRST = re.compile(r'weighted_final_score["\'\\\s:=*]*(-?\d+(?:\.\d+)?)')           # the field name, then any punctuation ("...": 0.8, \"...\": 0.8, **...**: 0.8)


def template(x):
    """TEMPLATE of the Modelfile in the authors' model folder."""
    return '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n' + x.strip() + '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'


def number(v): return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class Calls:
    def __init__(self, root):
        src = os.path.join(root, 'Distilled_Model.py'); tree = ast.parse(open(src, encoding='utf-8').read()); self.ns = {'json': json, 're': re}
        for n in tree.body:
            if isinstance(n, ast.FunctionDef): exec(compile(ast.Module([n], []), src, 'exec'), self.ns)
        loop = next(n for n in tree.body if isinstance(n, ast.For))
        pre = [n for n in loop.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) in ('json_schema', 'prompt')]
        assert [n.targets[0].id for n in pre] == ['json_schema', 'prompt'], 'another version of Distilled_Model.py'
        self.code = compile(ast.Module(pre, []), src, 'exec')

    def prompt(self, v, ref, cand):
        if v in ('mfscript', 'mfcard'): return template(self.prompt(v[2:], ref, cand))
        if v in ('script', 'chat'):
            d = {'gt': str(ref).strip(), 'pred': str(cand).strip()}; exec(self.code, d); return d['prompt']
        if v == 'readme': return f"\nEvaluate the following reports in JSON format.\nCandidate: '{cand}'\nReference: '{ref}'\n"
        return (f'Evaluate the accuracy of a candidate radiology report: {cand} in comparison to a reference radiology report: {ref} composed by expert radiologists. '
                'You should determine the following aspects and return the result as a **stringified JSON object** in exactly this format (with escaped double quotes):\n\n' + CARD)

    def read(self, text):
        try: r = self.ns['extract_json_between_keys'](text, start_key='"entity_name false_prediction"', end_key='"true_positive_matches"'); return r, number(r.get('weighted_final_score'))
        except Exception: return None, None


def token_ids(tok, v, p):
    if v == 'chat': return list(tok.apply_chat_template([{'role': 'user', 'content': p.strip()}], add_generation_prompt=True, tokenize=True, return_dict=False))
    return list(tok(p, add_special_tokens=not v.startswith('mf'))['input_ids'])
