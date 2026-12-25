#!/usr/bin/env python3
"""JUN2 trainer (GPU, private): LoRA fine-tune of Qwen3.5-4B on JL2 pairs; completion-only loss (the prompt tokens are
masked; the loss covers the target and the closing <|im_end|>); then merges the adapter and writes a vLLM-loadable
checkpoint with the original tensor names (model.language_model.*), vision/MTP tensors copied (DIR/adapter, DIR/merged;
mode 600). LoRA target modules: q_proj k_proj v_proj o_proj in_proj_qkv in_proj_z in_proj_b in_proj_a out_proj gate_proj
up_proj down_proj (TARGETS). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1); prints
AGG numbers only.

  t_train.py --train TRAIN.jsonl --val VAL.jsonl --out DIR [--base MODEL] [--init-adapter DIR] [--lr 2e-4] [--epochs 1]
             [--rank 64] [--alpha 128] [--batch 32] [--max-tokens 20000] [--max-len 3072] [--seed 1701] [--save-every 0]
             [--full]
The paper's recipe: --epochs 1 --batch 32 --lr 2e-4 --rank 64 --alpha 128 --max-tokens 16000 --seed S.
--base: the base checkpoint, a local folder or a hub id (default $JUN_BASE_MODEL, else Qwen/Qwen3.5-4B); a hub id is
        resolved to its local Hugging Face cache snapshot.
--full: full fine-tuning of every decoder layer and the final norm (fp32 master weights, bf16 autocast; embeddings and
        the vision tower stay frozen) instead of LoRA; writes the same vLLM-loadable checkpoint.
"""
import os, sys, json, math, time, random, argparse, shutil, glob
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio  # noqa: E402
import torch  # noqa: E402
BASE = os.environ.get('JUN_BASE_MODEL') or 'Qwen/Qwen3.5-4B'      # default of --base
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj',
           'gate_proj', 'up_proj', 'down_proj']


def encode(tok, rows, max_len):
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    out, too_long = [], 0
    for r in rows:
        p = tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pi = tok(p, add_special_tokens=False)['input_ids']
        ci = tok(r['target'], add_special_tokens=False)['input_ids'] + [im_end]
        if len(pi) + len(ci) > max_len:
            too_long += 1; continue
        out.append((pi, ci))
    return out, too_long


def batches(data, batch, max_tokens, rng):
    """Length-bucketed micro-batches; a step is `batch` sequences split into micro-batches under max_tokens (padded)."""
    idx = sorted(range(len(data)), key=lambda i: len(data[i][0]) + len(data[i][1]))
    steps = [idx[i:i + batch] for i in range(0, len(idx), batch)]
    rng.shuffle(steps)
    for st in steps:
        st = sorted(st, key=lambda i: len(data[i][0]) + len(data[i][1]))
        micro, cur = [], []
        for i in st:
            L = len(data[i][0]) + len(data[i][1])
            if cur and (len(cur) + 1) * max(L, max(len(data[j][0]) + len(data[j][1]) for j in cur)) > max_tokens:
                micro.append(cur); cur = []
            cur.append(i)
        if cur: micro.append(cur)
        yield st, micro


def collate(data, ids, pad_id, dev):
    L = max(len(data[i][0]) + len(data[i][1]) for i in ids)
    L = -(-L // 64) * 64                      # stable kernel shapes (Triton specialises on length divisibility)
    inp = torch.full((len(ids), L), pad_id, dtype=torch.long); lab = torch.full((len(ids), L), -100, dtype=torch.long)
    att = torch.zeros((len(ids), L), dtype=torch.long)
    for k, i in enumerate(ids):
        p, c = data[i]; s = p + c
        inp[k, :len(s)] = torch.tensor(s); att[k, :len(s)] = 1; lab[k, len(p):len(s)] = torch.tensor(c)
    return inp.to(dev), att.to(dev), lab.to(dev)


def loss_on(model, data, ids, pad_id, dev):
    """Logits only at completion positions (the 248k-token vocabulary makes full logits the memory peak)."""
    inp, att, lab = collate(data, ids, pad_id, dev)
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    h = base.model(input_ids=inp, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]; m = tgt != -100
    logits = base.lm_head(h[m]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[m], reduction='sum'), int(m.sum())


def base_dir(base):
    """A local folder of the base checkpoint: base itself, or the Hugging Face cache snapshot of a hub id."""
    if os.path.isdir(base): return base
    from huggingface_hub import snapshot_download
    return snapshot_download(base)


def save_merged(model, out_dir, base=BASE):
    """Merge LoRA into the dense weights and write shards with the original checkpoint names of base."""
    from safetensors.torch import load_file, save_file
    BASE = base_dir(base)
    merged = model.merge_and_unload()
    sd = {k: v.detach().to('cpu') for k, v in merged.state_dict().items()}
    ren = {('model.language_model.' + k[len('model.'):]) if k.startswith('model.') else k: v for k, v in sd.items()}
    os.makedirs(out_dir, exist_ok=True)
    idx = json.load(open(f'{BASE}/model.safetensors.index.json'))
    replaced = 0
    for shard in sorted(set(idx['weight_map'].values())):
        t = load_file(f'{BASE}/{shard}')
        for k in list(t):
            if k in ren and k.endswith('.weight') and k.rsplit('.', 2)[-2] in TARGETS:   # only LoRA-merged matrices change
                assert ren[k].shape == t[k].shape, k
                t[k] = ren[k].to(t[k].dtype).contiguous(); replaced += 1
        save_file(t, f'{out_dir}/{shard}', metadata={'format': 'pt'})
    for f in os.listdir(BASE):
        if not f.endswith('.safetensors') and os.path.isfile(f'{BASE}/{f}'):
            shutil.copy(f'{BASE}/{f}', f'{out_dir}/{f}')
    for p in glob.glob(f'{out_dir}/*'): os.chmod(p, 0o600)
    return replaced


def save_full(model, out_dir, base=BASE):
    """Write a fully fine-tuned model with the original checkpoint names of base (every trained tensor replaced)."""
    from safetensors.torch import load_file, save_file
    BASE = base_dir(base)
    sd = {k: v.detach().to('cpu') for k, v in model.state_dict().items()}
    ren = {('model.language_model.' + k[len('model.'):]) if k.startswith('model.') else k: v for k, v in sd.items()}
    os.makedirs(out_dir, exist_ok=True)
    idx = json.load(open(f'{BASE}/model.safetensors.index.json'))
    replaced = 0
    for shard in sorted(set(idx['weight_map'].values())):
        t = load_file(f'{BASE}/{shard}')
        for k in list(t):
            if k in ren and ('.layers.' in k or k.startswith('model.language_model.norm')):
                assert ren[k].shape == t[k].shape, k
                t[k] = ren[k].to(t[k].dtype).contiguous(); replaced += 1
        save_file(t, f'{out_dir}/{shard}', metadata={'format': 'pt'})
    for f in os.listdir(BASE):
        if not f.endswith('.safetensors') and os.path.isfile(f'{BASE}/{f}'):
            shutil.copy(f'{BASE}/{f}', f'{out_dir}/{f}')
    for p in glob.glob(f'{out_dir}/*'): os.chmod(p, 0o600)
    return replaced


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True); ap.add_argument('--val'); ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=BASE, help='base checkpoint: local folder or hub id (default $JUN_BASE_MODEL, else Qwen/Qwen3.5-4B)')
    ap.add_argument('--init-adapter'); ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--rank', type=int, default=64); ap.add_argument('--alpha', type=int, default=128); ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--max-tokens', type=int, default=20000)
    ap.add_argument('--max-len', type=int, default=3072); ap.add_argument('--seed', type=int, default=1701)
    ap.add_argument('--warmup', type=int, default=40); ap.add_argument('--save-every', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--full', action='store_true')
    a = ap.parse_args(); os.umask(0o077)
    random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel
    base = base_dir(a.base)
    tok = AutoTokenizer.from_pretrained(base)
    rows = [json.loads(l) for l in open(a.train)]
    if a.limit: rows = rows[:a.limit]
    data, tl = encode(tok, rows, a.max_len)
    val = []
    if a.val:
        vrows = [json.loads(l) for l in open(a.val)][:400]; val, _ = encode(tok, vrows, a.max_len)
    ntok = sum(len(p) + len(c) for p, c in data)
    safeio.agg(step='train', phase='data', n=len(data), too_long=tl, tokens_k=round(ntok / 1000), val=len(val))
    dev = torch.device('cuda')
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32 if a.full else torch.bfloat16, device_map={'': 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
    if a.full:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith('model.layers.') or n.startswith('model.norm')
    elif a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS,
                                                 bias='none', task_type='CAUSAL_LM'))
    trainable = [p for p in model.parameters() if p.requires_grad]
    safeio.agg(step='train', phase='model', trainable=sum(p.numel() for p in trainable))
    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / a.batch); total = max(1, int(steps_per_epoch * a.epochs))
    sched = lambda s: (s + 1) / a.warmup if s < a.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total - a.warmup)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|endoftext|>')
    step, t0, seen_tok, ep = 0, time.time(), 0, 0
    model.train()
    while step < total:
        for st, micro in batches(data, a.batch, a.max_tokens, rng):
            if step >= total: break
            for g in opt.param_groups: g['lr'] = a.lr * sched(step)
            n_lab = sum(len(data[i][1]) for i in st); tot = 0.0
            for m in micro:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    l, n = loss_on(model, data, m, pad, dev)
                (l / n_lab).backward(); tot += float(l)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            step += 1; seen_tok += sum(len(data[i][0]) + len(data[i][1]) for i in st)
            if step % 20 == 0 or step == 1:
                safeio.agg(step='train', phase='fit', updates=step, total=total, loss=round(tot / n_lab, 4), lr=round(a.lr * sched(step), 7),
                          tok_per_s=round(seen_tok / (time.time() - t0)), elapsed_s=round(time.time() - t0))
            if a.save_every and step % a.save_every == 0 and step < total and not a.full:
                model.save_pretrained(f'{a.out}/adapter_step{step}')
        ep += 1
    if val:
        model.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val), 8):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    l, n = loss_on(model, val, list(range(i, min(i + 8, len(val)))), pad, dev)
                vl += float(l); vn += n
        safeio.agg(step='train', phase='val', val_loss=round(vl / vn, 4), val_tokens=vn)
    if a.full:
        rep = save_full(model, f'{a.out}/merged', base)
    else:
        model.save_pretrained(f'{a.out}/adapter')
        rep = save_merged(model, f'{a.out}/merged', base)
    safeio.agg(step='train', phase='done', updates=step, replaced=rep, seconds=round(time.time() - t0))


if __name__ == '__main__':
    main()
