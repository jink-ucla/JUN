#!/usr/bin/env python3
"""JUN2: merge a saved LoRA adapter into Qwen3.5-4B and write a vLLM-loadable checkpoint (CPU), as t_train.py does at the
end of training. For users of the adapters (PhysioNet, see NOTICE.md): merge <tag>/adapter into <tag>/merged, the folder the
inference scripts load.
  m_merge.py ADAPTER_DIR OUT_DIR [--base MODEL]   (--base: local folder or hub id; default $JUN_BASE_MODEL, else
                                                  Qwen/Qwen3.5-4B)"""
import os, sys, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import torch  # noqa: E402
import t_train as TT  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from peft import PeftModel  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('adapter'); ap.add_argument('out'); ap.add_argument('--base', default=TT.BASE)
a = ap.parse_args()
base = TT.base_dir(a.base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map='cpu')
model = PeftModel.from_pretrained(model, a.adapter)
n = TT.save_merged(model, a.out, base)
TT.safeio.agg(step='merge', n=n)
