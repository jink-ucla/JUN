#!/usr/bin/env python3
"""Run a command with ALL of its stdout/stderr going to a private log (mode 600) under $JUN_WORK/private/logs/<WP>/.
Prints only: exit code, duration, log path, line count, and on failure a sanitized
summary (traceback frames + exception CLASS names; never exception messages).
Lines the command prints that start with 'AGG ' are echoed only if they pass leakcheck.agg_ok
(length, identifier patterns, label/number tokens and, when an index is set, the keyed hashed-shingle index).
The child process gets JUN_RUN_PRIVATE=1, an environment without *_API_KEY/*_TOKEN/*_SECRET/*_PASSWORD
variables, offline Hugging Face flags and a private TMPDIR.
  --no-network   also point the HTTP(S) proxies of the child at a dead local port, so that any network access fails
  --index IDX    keyed shingle index (default $JUN_TEXT_INDEX); required in strict mode (JUN_STRICT=1)
Usage: python3 -I run_private.py --wp WP --step NAME [--index IDX] [--no-network] -- cmd args...
"""
import os, sys, re, json, time, subprocess, datetime
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
FRAME = re.compile(r'^\s{2}File "(/[\w./\-]+\.py|<frozen [\w.]+>|<string>)", line (\d+), in ([A-Za-z_<][\w<>.]{0,60})$')
EXC = re.compile(r'^([A-Za-z_][\w.]{0,80}(?:Error|Exception|Exit|Interrupt|Warning|Fault))(?::|$)')
SCRUB_SUFFIX = ('_API_KEY', '_TOKEN', '_SECRET', '_PASSWORD')
DEAD = 'http://127.0.0.1:9'
def child_env(root, no_network=False):
    env = {k: v for k, v in os.environ.items() if not k.upper().endswith(SCRUB_SUFFIX) and k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
    tmp = os.path.join(root, 'private', 'tmp'); os.makedirs(tmp, exist_ok=True)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', JUN_RUN_PRIVATE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', WANDB_MODE='disabled',
               TMPDIR=tmp, HF_DATASETS_CACHE=os.path.join(root, 'private', 'hf_datasets'))
    if no_network:   # opt-in: every proxied HTTP(S) request of the child fails; local services stay reachable
        env.update(HTTP_PROXY=DEAD, HTTPS_PROXY=DEAD, ALL_PROXY=DEAD, http_proxy=DEAD, https_proxy=DEAD, all_proxy=DEAD,
                   NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    return env
SIGNALS = {'killed': re.compile(r'\bKilled\b'), 'cuda_oom': re.compile(r'CUDA out of memory|OutOfMemoryError'),
           'nccl': re.compile(r'NCCL (error|WARN)'), 'no_such_file': re.compile(r'No such file or directory')}
def main():
    a = sys.argv[1:]
    if '--' not in a: sys.exit('usage: run_private.py --wp WP --step NAME [--index IDX] [--no-network] -- cmd ...')
    k = a.index('--'); opts, cmd = a[:k], a[k + 1:]
    no_network = '--no-network' in opts
    opts = [x for x in opts if x != '--no-network']
    o = dict(zip(opts[::2], opts[1::2]))
    wp, step = o['--wp'], o['--step']
    root = _paths.WORK
    idx = o.get('--index') or os.environ.get('JUN_TEXT_INDEX')
    if _paths.STRICT and not (idx and os.path.exists(idx)):
        sys.exit('JUN_STRICT=1: set JUN_TEXT_INDEX or --index to a keyed shingle index (see textindex.py)')
    os.umask(0o077)
    d = os.path.join(root, 'private', 'logs', wp); os.makedirs(d, exist_ok=True); os.chmod(d, 0o700)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log = os.path.join(d, f'{step}.{ts}.{os.getpid()}.log')
    t0 = time.time()
    env = child_env(root, no_network)
    with open(log, 'w') as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    os.chmod(log, 0o600)
    lines = open(log, encoding='utf-8', errors='replace').read().splitlines()
    out = {'wp': wp, 'step': step, 'exit': rc, 'seconds': round(time.time() - t0, 1), 'log': log, 'log_lines': len(lines)}
    out['signals'] = {k: sum(1 for l in lines if p.search(l)) for k, p in SIGNALS.items()}
    if rc != 0:
        frames, in_tb = [], False
        for l in lines:
            if l.startswith('Traceback (most recent call last):'): in_tb = True; continue
            if in_tb and FRAME.match(l): frames.append(FRAME.match(l).groups()); continue
            if in_tb and not l.startswith('    '): in_tb = False
        out['traceback_frames'] = [f'{os.path.basename(f) if "site-packages" in f else f}:{n} in {fn}' for f, n, fn in frames[-8:]]
        out['exception_classes'] = sorted({EXC.match(l.strip()).group(1) for l in lines if EXC.match(l.strip())})[:5]
    agg = [l[4:] for l in lines if l.startswith('AGG ')]
    if agg:
        import leakcheck
        safe = [s for s in agg if leakcheck.agg_ok(s, idx)]
        out['agg_lines_total'] = len(agg); out['agg_lines_shown'] = len(safe)
        out['agg'] = safe[-40:]
    print(json.dumps(out, indent=1))
    sys.exit(0 if rc == 0 else 1)
if __name__ == '__main__': main()
