#!/usr/bin/env python3
"""F1-CheXbert per report (accuracy over the five main conditions and over all fourteen) with RadEval's own class F1CheXbert, on the CPU.
  run_chexbert.py --sets dev924 rateeval_t1 rateeval_t2 radpref radjudge refisco_v0 [--tag d412dc2]
The installed (or PYTHONPATH) RadEval is used; the article uses commit d412dc2 (requirements/radeval-d412dc2.txt). TAG names the output file.
Output: $JUN_WORK/private/B_official/CHEXBERT/<set>.<tag>.jsonl. Prints AGG counts only. Recommended: run through
src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='d412dc2'); ap.add_argument('--sets', nargs='+', required=True); a = ap.parse_args()
    safeio.require_private_runner(); os.umask(0o077)
    import torch, sklearn, transformers
    from radeval.metrics.f1chexbert.f1chexbert import F1CheXbert
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8'))); sc = F1CheXbert(device='cpu')
    meta = {'radeval_source': a.tag, 'sklearn': sklearn.__version__, 'transformers': transformers.__version__, 'torch': torch.__version__, 'device': 'cpu'}
    for s in a.sets:
        out = f'{Q.OUT}/CHEXBERT/{s}.{a.tag}.jsonl'
        if os.path.exists(out): safeio.agg(step='run_chexbert', dataset=s, status='kept'); continue
        ps = Q.load(s); r = sc.forward([p[2] for p in ps], [p[1] for p in ps]); full, five = list(r[-2]), list(r[-1])
        assert len(full) == len(five) == len(ps)
        Q.write_rows(out, [{'pair_uid': p[0], 'result': {'f1chexbert_sample_acc_5': float(x5), 'f1chexbert_sample_acc_all': float(xa)}, 'meta': meta} for p, x5, xa in zip(ps, five, full)])
        safeio.agg(step='run_chexbert', dataset=s, n=len(ps), mean_acc5=round(sum(map(float, five)) / len(ps), 3), mean_acc14=round(sum(map(float, full)) / len(ps), 3))


if __name__ == '__main__': main()
