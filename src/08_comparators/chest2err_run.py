#!/usr/bin/env python3
"""chest2err (chest2vec/chest2err, CC-BY-NC-4.0, model card only: a chest2vec_0.6b encoder with a merged LoRA and a 4-layer
decoder that emits sentence-grounded error tuples) on a pair manifest, as a JUN2 comparator. Outputs only: it reads no
label.
The model directory's own loader is used unchanged: chest2err.py (class Chest2Err, greedy decoding of at most 24 tuples,
inputs truncated at 1,280 tokens, candidate sentences first) with chest2err_modeling.py and chest2err_collate.py, imported
from --model (custom code bundled with the weights, as trust_remote_code: it runs with the trust you give the weights;
its .py files' sha256 enter the meta). The model is released under CC-BY-NC-4.0.
Readout per pair: Chest2Err.detail(reference, candidate). count = K_total, the number of emitted error tuples (higher = more
errors); score = the card's chest2err-score exp(-K_total / tau), tau = 3.0 from chest2err_config.json (higher = better;
rank-equivalent to -count, so tau-b is the same up to sign); category_counts over the card's 5 categories. A pair whose
detail() raises ValueError, KeyError, TypeError, AttributeError or IndexError -> result null; any other exception (CUDA
OOM, interrupt) stops the run, and the resume scores only the pairs left.
  chest2err_run.py --model DIR --manifest PAIRS.jsonl --output OUT.jsonl [--smoke] [--device cuda]
Runs in the hf environment (requirements/hf.txt: torch, transformers 5, safetensors); rows and resume as comp_common.py;
prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, glob, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import comp_common as C  # noqa: E402
NAME = 'C2E'


def main():
    ap = C.base_args(argparse.ArgumentParser()); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); rows = C.start(a, NAME)
    code = {os.path.basename(p): C.sha256_file(p) for p in sorted(glob.glob(os.path.join(a.model, '*.py')))}
    cfg = os.path.join(a.model, 'chest2err_config.json')
    meta = {'runner': 'chest2err_run', 'code_sha256': C.code_sha256(__file__), 'model': a.model, 'model_code_sha256': code,
            'model_config_sha256': C.sha256_file(cfg) if os.path.exists(cfg) else None, 'manifest_sha256': C.sha256_file(a.manifest),
            'smoke': a.smoke, 'device': a.device}
    if 'chest2err.py' not in code: C.refuse(NAME, 'model_dir_lacks_loader')
    done, err0 = C.resume(a.output, meta, {r['pair_uid'] for r in rows}, NAME)
    todo = [r for r in rows if r['pair_uid'] not in done]
    C.safeio.agg(step='comp', unit=NAME, rows=len(rows), already_done=len(done), todo=len(todo))
    st = collections.Counter(new=0, parsed=0, failed=0, truncated=0, too_long=0)
    if todo:
        sys.path.insert(0, a.model)                                  # the bundled loader and its two sibling modules
        import chest2err as M
        model = M.Chest2Err(device=a.device)
        out = C.Out(a.output)
        try:
            for r in todo:
                try:
                    d = model.detail(r['reference'], r['candidate'])
                    res, err = {'count': C.nonneg_int(d['K_total']), 'score': C.float_or_none(d['score']),
                                'category_counts': [C.nonneg_int(x) for x in d.get('category_counts', [])],
                                'tau': C.float_or_none(getattr(model, 'score_temperature', None))}, None
                except C.NATIVE as e: res, err = None, type(e).__name__
                out.write(C.row(r['pair_uid'], meta, res, err)); st['new'] += 1; st['parsed' if res is not None else 'failed'] += 1
                if st['new'] % 128 == 0: C.safeio.agg(step='comp', unit=NAME, written=st['new'], todo=len(todo), failed=st['failed'])
        finally: out.close()
    C.done_agg(NAME, rows, done, err0, st)


if __name__ == '__main__':
    main()
