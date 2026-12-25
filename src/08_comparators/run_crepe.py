#!/usr/bin/env python3
"""CREPE (released checkpoint gihuncho/crepe-biomedbert, local copy) on a pair file, under transformers 5. The released
model class builds its BERT encoder with AutoModel.from_pretrained inside __init__, which transformers 5 refuses under
the meta-device context of the outer from_pretrained; here the encoder is built from its config instead and every weight
is then loaded from the checkpoint. Inference is unchanged (pair encoding, max length 512, sum of the six category
heads, clamped at 0); the run stops if any model weight is missing from the checkpoint. Input rows {pair_id, reference,
candidate} (crepe_run.py writes them from a manifest's pair_uid rows). Writes {pair_id, crepe_error_count,
crepe_category_counts}; prints counts only.
  run_crepe.py --input IN.jsonl --output OUT.jsonl --crepe-root DIR [--device cpu] [--batch-size 16]
--crepe-root (required): the CREPE checkout holding the crepe package and crepe-biomedbert/."""
import os, sys, json, argparse
os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
import torch
from transformers import AutoModel
ap = argparse.ArgumentParser()
ap.add_argument('--input', required=True); ap.add_argument('--output', required=True)
ap.add_argument('--crepe-root', required=True); ap.add_argument('--device', default='cpu')
ap.add_argument('--batch-size', type=int, default=16)
a = ap.parse_args()
sys.path.insert(0, a.crepe_root)
import crepe.models as CM


class _FromConfig:
    @staticmethod
    def from_pretrained(name, config=None, **kw):
        return AutoModel.from_config(config)


CM.AutoModel = _FromConfig                                   # the encoder's weights come from the CREPE checkpoint itself
from transformers import AutoTokenizer, AutoConfig
from safetensors.torch import load_file
path = os.path.join(a.crepe_root, 'crepe-biomedbert')
tok = AutoTokenizer.from_pretrained(path)
model = CM.BertForCategoryErrorRegression(AutoConfig.from_pretrained(path))      # built on CPU, then every weight loaded
missing, unexpected = model.load_state_dict(load_file(os.path.join(path, 'model.safetensors')), strict=False)
missing = [k for k in missing if not k.endswith('position_ids')]
print(f'AGG step=crepe phase=load missing={len(missing)} unexpected={len(unexpected)}')
if missing: sys.exit('CREPE checkpoint does not cover the model: ' + ','.join(missing[:5]))
model.to(torch.device(a.device)).eval()
rows = [json.loads(l) for l in open(a.input)]
n = 0
with open(a.output, 'w') as out:
    for s in range(0, len(rows), a.batch_size):
        b = rows[s:s + a.batch_size]
        enc = tok([r['reference'] for r in b], [r['candidate'] for r in b], return_tensors='pt', padding='max_length', truncation=True, max_length=512)
        enc = {k: v.to(a.device) for k, v in enc.items()}
        with torch.inference_mode():
            res = model(**enc, return_dict=True)
        counts = torch.stack([lg.squeeze(-1) for lg in res.all_logits], dim=1).clamp_min(0.0)
        for r, c in zip(b, counts.cpu().tolist()):
            out.write(json.dumps({'pair_id': r['pair_id'], 'crepe_error_count': float(sum(c)), 'crepe_category_counts': c}) + '\n'); n += 1
print(f'AGG step=crepe n={n}')
