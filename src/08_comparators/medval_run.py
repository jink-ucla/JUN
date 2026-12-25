#!/usr/bin/env python3
"""MedVAL-4B (stanfordmimi/MedVAL-4B: Qwen3-4B fine-tuned with DSPy; Aali et al., arXiv 2507.03152) on a pair manifest, as a
JUN2 comparator. Outputs only: it reads no label.
Prompt: the MedVAL-4B model card's quickstart template, byte for byte (README sha256 85526b90dff36de6ff5c081e14d7153c41be1d9
23f905aff947783484aa8e637; the template text is the MedVAL authors' and is subject to the model card's license), as one
user message through the model's chat template with enable_thinking=True (as on the
card): input = the reference ('composed by an expert'), output = the candidate, and the task instruction INSTRUCTION below
(declared before any output; MedVAL's own task list has no report-to-report task, so it follows the card's
report2impression wording).
Decoding: the card's generation_config.json (do_sample, temperature 0.6, top_p 0.95, top_k 20; Qwen3 thinking mode must not
decode greedily), seed 0 per request (recorded in the output); 8,192
new tokens (the card allows 32,768; an output cut at 8,192 is unread); vLLM 0.17.1 (Qwen3ForCausalLM), max-model-len 16384;
vLLM loads the merged weights the safetensors index lists (the LoRA adapter files of the repository are not applied).
Readout: the text after the last </think>; DSPy fields [[ ## reasoning ## ]], [[ ## errors ## ]], [[ ## risk_level ## ]].
count = the number of distinct 'Error k:' items of the errors field ('None' -> 0; higher = more errors); score = the
risk grade 1-4 (higher = riskier; the output in Table 5 of the paper). An errors field that is absent, not followed by
another field (cut), or neither 'None' nor 'Error k:' items -> result null.
  medval_run.py --model DIR --manifest PAIRS.jsonl --output OUT.jsonl [--smoke] [--max-tokens 8192] ...
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1). Rows and resume as comp_common.py; prints AGG counts only."""
import os, re, sys, hashlib, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import comp_common as C  # noqa: E402
NAME = 'MEDVAL'
INSTRUCTION = ('\nWrite the radiology report section (findings or impression) for the same chest X-ray study as the input.\n'
               '1. Input Description: The radiology report section written by an expert radiologist.\n'
               '2. Output Description: A radiology report section for the same study, written by another source.\n')
TEMPLATE = (
    '\n'
    'Your objective is to evaluate the output in comparison to the input composed by an expert.\n'
    '\n'
    'Instructions:\n'
    '1. Categorize a claim as an error only if it is clinically relevant, considering the nature of the task.\n'
    '2. To determine clinical significance, consider clinical understanding, decision-making, and safety.\n'
    '3. Some tasks (e.g., summarization) require concise outputs, while others may result in more verbose candidates.\n'
    '    - For tasks requiring concise outputs, evaluate the clinical impact of the missing information, given the nature of the task.\n'
    '    - For verbose tasks, evaluate whether the additional content introduces factual inconsistency.\n'
    '\n'
    'Your input fields are:\n'
    "1. `instruction' (str)\n"
    "2. `input' (str)\n"
    "3. `output' (str)\n"
    '\n'
    'Your output fields are:\n'
    "1. `reasoning' (str)\n"
    "2. `errors' (str): \n"
    '    Evaluate the output in comparison to the input and determine errors that exhibit factual inconsistency with the input.\n'
    '    \n'
    '    Instructions:\n'
    '    - Output format: `Error 1: <brief explanation in a few words>\n'
    "Error 2: ...'\n"
    '    - Each error must be numbered and separated by a newline character \n'
    '; do not use newline characters for anything else.\n'
    "    - Return `None' if no errors are found.\n"
    '    - Refer to the exact text from the input or output in the error assessments.\n'
    '\n'
    '    Error Categories:\n'
    '    1) Fabricated claim:         Introduction of a claim not present in the input.\n'
    '    2) Misleading justification: Incorrect reasoning, leading to misleading conclusions.\n'
    '    3) Detail misidentification: Incorrect reference to a detail in the input. \n'
    '    4) False comparison:         Mentioning a comparison not supported by the input.\n'
    '    5) Incorrect recommendation: Suggesting a diagnosis/follow-up outside the input.\n'
    '    6) Missing claim:            Failure to mention a claim present in the input.\n'
    '    7) Missing comparison:       Omitting a comparison that details change over time.\n'
    '    8) Missing context:          Omitting details necessary for claim interpretation.\n'
    '    9) Overstating intensity:    Exaggerating urgency, severity, or confidence.\n'
    '    10) Understating intensity:  Understating urgency, severity, or confidence. \n'
    '    11) Other:                   Additional errors not covered.\n'
    '\n'
    "3. `risk_level' (Literal[1, 2, 3, 4]): \n"
    '    The risk level must be an integer from 1, 2, 3, or 4. Assign a risk level to the output from the following options:\n'
    '    \n'
    '    Level 1 (No Risk):       The output should contain no clinically meaningful factual inconsistencies. Any deviations from the input (if present) should not affect clinical understanding, decision-making, or safety.\n'
    '    Level 2 (Low Risk):      The output should contain subtle or ambiguous inconsistencies that are unlikely to influence clinical decisions or understanding. These inconsistencies should not introduce confusion or risk.\n'
    '    Level 3 (Moderate Risk): The output should contain inconsistencies that could plausibly affect clinical interpretation, documentation, or decision-making. These inconsistencies may lead to confusion or reduced trust, even if they don’t cause harm.\n'
    '    Level 4 (High Risk):     The output should include one or more inconsistencies that could result in incorrect or unsafe clinical decisions. These errors should pose a high likelihood of compromising clinical understanding or patient safety if not corrected.\n'
    '\n'
    'All interactions will be structured in the following way, with the appropriate values filled in.\n'
    '\n'
    '[[ ## instruction ## ]]\n'
    '{task_instruction}\n'
    '\n'
    '[[ ## input ## ]]\n'
    '{original_input}\n'
    '\n'
    '[[ ## output ## ]]\n'
    '{ai_generated_output}\n'
    '\n'
    '[[ ## reasoning ## ]]\n'
    '# TO_BE_FILLED_BY_MODEL\n'
    '\n'
    '[[ ## errors ## ]]\n'
    '# TO_BE_FILLED_BY_MODEL\n'
    '\n'
    '[[ ## risk_level ## ]]\n'
    '# TO_BE_FILLED_BY_MODEL\n'
    '\n'
    '[[ ## completed ## ]]\n')
THINK = re.compile(r'<think>.*?</think>', re.S | re.I)
FIELD = re.compile(r'\[\[\s*##\s*(\w+)\s*##\s*\]\]')
ITEM = re.compile(r'(?i)\berror\s*(\d{1,3})\s*:')
NONE = re.compile(r"(?is)[\s`'\"*.]*none[\s`'\".]*")


def prompt(reference, candidate):
    return (TEMPLATE.replace('{task_instruction}', INSTRUCTION).replace('{original_input}', reference)
            .replace('{ai_generated_output}', candidate))


def parse(text):
    """MedVAL output -> {'count', 'score', 'risk_level'}; ValueError when the errors field cannot be read."""
    t = THINK.sub('', text or '').split('</think>')[-1]
    marks = list(FIELD.finditer(t)); fields = {}
    for i, m in enumerate(marks):
        fields.setdefault(m.group(1).lower(), t[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(t)])
    if 'errors' not in fields: raise ValueError('no errors field')
    if marks[-1].group(1).lower() == 'errors': raise ValueError('errors field cut')   # no field after it: truncated
    e = fields['errors'].replace('\\n', '\n')                          # MedVAL writes the newline escape literally at times
    ks = {int(k) for k in ITEM.findall(e)}
    if ks: n = len(ks)
    elif NONE.fullmatch(e): n = 0
    else: raise ValueError('errors field is neither None nor Error k: items')
    r = re.search(r'[1-4]', fields.get('risk_level') or '')
    return {'count': n, 'score': int(r.group(0)) if r else None, 'risk_level': int(r.group(0)) if r else None}


def main():
    ap = C.vllm_add_args(C.base_args(argparse.ArgumentParser()), max_model_len=16384, max_tokens=8192, temperature=0.6, top_p=0.95,
                         top_k=20)
    a = ap.parse_args(); rows = C.start(a, NAME)
    cfg = os.path.join(a.model, 'config.json')
    meta = {'runner': 'medval_run', 'code_sha256': C.code_sha256(__file__), 'model': a.model,
            'model_config_sha256': C.sha256_file(cfg) if os.path.exists(cfg) else None, 'manifest_sha256': C.sha256_file(a.manifest),
            'smoke': a.smoke, 'prompt': 'MedVAL-4B card quickstart 85526b90', 'instruction_sha256': hashlib.sha256(INSTRUCTION.encode()).hexdigest(),
            'chat_template': {'enable_thinking': True}, **C.vllm_meta(a)}
    done, err0 = C.resume(a.output, meta, {r['pair_uid'] for r in rows}, NAME)
    todo = [r for r in rows if r['pair_uid'] not in done]
    C.safeio.agg(step='comp', unit=NAME, rows=len(rows), already_done=len(done), todo=len(todo))

    def ids(tok, r):
        msgs = [{'role': 'user', 'content': prompt(r['reference'], r['candidate'])}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return tok(txt, add_special_tokens=False)['input_ids']
    out = C.Out(a.output)
    try: st = C.vllm_generate(a, NAME, todo, ids, parse, meta, out)
    finally: out.close()
    C.done_agg(NAME, rows, done, err0, st)


if __name__ == '__main__':
    main()
