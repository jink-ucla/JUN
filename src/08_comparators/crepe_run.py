#!/usr/bin/env python3
"""CREPE (the released checkpoint gihuncho/crepe-biomedbert, in a local CREPE checkout) on the label-free pair manifest of
a test set, as a JUN2 comparator. Outputs only: it reads no label.
This wrapper calls the sibling run_crepe.py unchanged (pair encoding, max length 512, the sum of the six category heads
clamped at 0, batch 16, on CPU by default) on its own input file {pair_id, reference, candidate},
and turns its output into runner rows (e_eval kind runner):
  {pair_uid, result: {count: crepe_error_count (CREPE's predicted error count, a non-negative real; higher = more errors;
   the authors' primary readout), score: null, category_counts: [6 reals]} | null, [error], meta}
A row the script did not write, or with a count that is not a finite non-negative number -> result null. The script is
not resumable (it rewrites its output): its output is kept only when it covers every pair; otherwise the script runs again.
The output is written once, after a successful run; an existing output with the same settings that covers the manifest
is kept as it is.
  crepe_run.py --model CREPE_ROOT --manifest PAIRS.jsonl --output OUT.jsonl [--smoke]
               [--work DIR] [--script run_crepe.py] [--device cpu] [--batch-size 16]
--model (required) is the CREPE checkout / checkpoint root (run_crepe.py --crepe-root: the crepe package and
crepe-biomedbert/). Runs in the radeval environment (transformers 5); prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, math, argparse, subprocess
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import comp_common as C  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = 'CREPE'


def convert(rows, raw, meta):
    by = {r.get('pair_id'): r for r in raw if isinstance(r, dict)}
    if not all(r['pair_uid'] in by for r in rows): return None
    out = []
    for r in rows:
        g = by[r['pair_uid']]
        try:
            n, cc = g['crepe_error_count'], g['crepe_category_counts']
            if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or n < 0: raise ValueError('count')
            if not isinstance(cc, list) or len(cc) != 6 or C.float_or_none(cc[0]) is None: raise ValueError('categories')
            res, err = {'count': float(n), 'score': None, 'category_counts': [C.float_or_none(x) for x in cc]}, None
        except C.NATIVE as e: res, err = None, type(e).__name__
        out.append(C.row(r['pair_uid'], meta, res, err))
    return out


def main():
    ap = C.base_args(argparse.ArgumentParser()); ap.add_argument('--work')
    ap.add_argument('--script', default=os.path.join(HERE, 'run_crepe.py'))
    ap.add_argument('--device', default='cpu'); ap.add_argument('--batch-size', type=int, default=16)
    a = ap.parse_args(); rows = C.start(a, NAME)
    ckpt = os.path.join(a.model, 'crepe-biomedbert')
    if not os.path.isdir(os.path.join(a.model, 'crepe')) or not os.path.isdir(ckpt): C.refuse(NAME, 'model_is_not_the_crepe_root')
    if not os.path.isfile(a.script): C.refuse(NAME, 'no_crepe_script')
    work = a.work or os.path.splitext(os.path.abspath(a.output))[0] + '.work'
    C.safeio.require_zones([a.manifest], [a.output, work])
    cfg = os.path.join(ckpt, 'config.json')
    meta = {'runner': 'crepe_run', 'code_sha256': C.code_sha256(__file__), 'model': a.model, 'script': os.path.basename(a.script),
            'script_sha256': C.sha256_file(a.script), 'config_sha256': C.sha256_file(cfg) if os.path.exists(cfg) else None,
            'device': a.device, 'batch_size': a.batch_size, 'max_length': 512, 'manifest_sha256': C.sha256_file(a.manifest), 'smoke': a.smoke}
    uids = {r['pair_uid'] for r in rows}
    done, err0 = C.resume(a.output, meta, uids, NAME)
    if done == uids:
        C.safeio.agg(step='comp', unit=NAME, phase='done', rows=len(rows), written=len(done), new=0, failed=err0)
        return
    os.makedirs(work, mode=0o700, exist_ok=True)
    inp, raw_p = os.path.join(work, 'crepe_input.jsonl'), os.path.join(work, 'crepe_raw.jsonl')
    want = [{'pair_id': r['pair_uid'], 'reference': r['reference'], 'candidate': r['candidate']} for r in rows]
    if C.jsonl_rows(inp) != want:
        if os.path.exists(raw_p): os.remove(raw_p)                       # the output of another input is never reused
        C.write_once(inp, want)
    out = convert(rows, C.jsonl_rows(raw_p) or [], meta)
    C.safeio.agg(step='comp', unit=NAME, rows=len(rows), already_done=len(done), script_output_reused=int(out is not None))
    if out is None:
        cwd = os.path.join(work, 'cwd'); os.makedirs(cwd, mode=0o700, exist_ok=True)      # empty: nothing importable from cwd
        rc = subprocess.call([sys.executable, a.script, '--input', inp, '--output', raw_p, '--crepe-root', a.model,
                              '--device', a.device, '--batch-size', str(a.batch_size)], cwd=cwd)
        if rc != 0:
            C.safeio.agg(step='comp', unit=NAME, status='failed', check='script_exit', code=rc); raise SystemExit(1)
        if os.path.exists(raw_p): os.chmod(raw_p, 0o600)
        out = convert(rows, C.jsonl_rows(raw_p) or [], meta)
        if out is None:
            C.safeio.agg(step='comp', unit=NAME, status='failed', check='script_incomplete'); raise SystemExit(1)
    C.write_once(a.output, out)
    ok = sum(r['result'] is not None for r in out)
    C.safeio.agg(step='comp', unit=NAME, phase='done', rows=len(rows), written=len(out), new=len(out) - len(done), parsed=ok, failed=len(out) - ok)


if __name__ == '__main__':
    main()
