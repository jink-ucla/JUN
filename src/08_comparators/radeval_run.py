#!/usr/bin/env python3
"""The RadEval text metrics (radeval 2.2.1: BLEU, ROUGE, BERTScore, RadEval BERTScore, F1-CheXbert, RadGraph, RaTEScore,
SRR-BERT, temporal F1) on the label-free pair manifest of a test set, as a JUN2 comparator. Outputs only: it reads no label.
The base sets' RadEval scores came from the sibling b2_radeval.py in the radeval environment with the nine metrics below
(no RadCliQ). This wrapper calls that script unchanged, with the same interpreter and metric list, on its
own copy of the manifest rows (pair_uid, reference, candidate; b2_radeval.py resumes each metric file by itself), and
merges its per-metric files {pair_uid, scores: {field: value}} into one runner row per pair (e_eval kind runner):
  {pair_uid, result: {<field>: value, ...} | null, [error], meta}
The fields are the metrics' native per-sample fields, as b2_radeval.py flattens them (the base-set columns were named
<field>_radeval), with every character outside [A-Za-z0-9_] replaced by '_' (a leading digit gets
'm_'); RadEval merges its metrics into one namespace, so two metrics never share a field (refused if they do). Every
field is a similarity (higher = better): declare it as runner inv:<field> (1 - value) or neg:<field>. There is no count.
A pair with no finite value in any field -> result null. The output is written once, after a successful run; an
existing output with the same settings that covers the manifest is kept as it is.
  radeval_run.py --manifest PAIRS.jsonl --output OUT.jsonl [--smoke] [--work DIR] [--script b2_radeval.py]
                 [--metrics bleu,rouge,bertscore,radeval_bertscore,f1chexbert,radgraph,ratescore,srrbert,temporal]
Runs in the radeval environment; prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, re, sys, argparse, subprocess
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import comp_common as C  # noqa: E402
NAME = 'RADEVAL'
HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ('bleu', 'rouge', 'bertscore', 'radeval_bertscore', 'f1chexbert', 'radgraph', 'ratescore', 'srrbert', 'temporal')   # as for dev924


def field(k):
    f = re.sub(r'[^A-Za-z0-9_]', '_', str(k))
    return 'm_' + f if f[:1].isdigit() else f


def convert(rows, per_metric, meta):
    """Runner rows in manifest order from the per-metric files; None if one does not cover every pair."""
    merged, owner = {r['pair_uid']: {} for r in rows}, {}
    for m, data in per_metric.items():
        by = {r.get('pair_uid'): r.get('scores') for r in data if isinstance(r, dict)}
        if not all(isinstance(by.get(u), dict) for u in merged): return None
        for u in merged:
            for k, v in by[u].items():
                f = field(k)
                if owner.setdefault(f, m) != m: C.refuse(NAME, 'metric_field_collision')
                merged[u][f] = C.float_or_none(v)
    out = []
    for r in rows:
        res = merged[r['pair_uid']]
        ok = any(v is not None for v in res.values())
        out.append(C.row(r['pair_uid'], meta, res if ok else None, None if ok else 'NoFiniteValue'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True, help='private JSONL with pair_uid, reference, candidate')
    ap.add_argument('--output', required=True, help='private JSONL output (kept if it covers the manifest)')
    ap.add_argument('--smoke', action='store_true', help='first 5 rows of a non-benchmark manifest (synthetic-validation smoke)')
    ap.add_argument('--work'); ap.add_argument('--script', default=os.path.join(HERE, 'b2_radeval.py'))
    ap.add_argument('--metrics', default=','.join(METRICS))
    a = ap.parse_args(); rows = C.start(a, NAME)
    metrics = a.metrics.split(',')
    if not metrics or len(set(metrics)) != len(metrics) or not set(metrics) <= set(METRICS): C.refuse(NAME, 'metrics')
    if not os.path.isfile(a.script): C.refuse(NAME, 'no_radeval_script')
    work = a.work or os.path.splitext(os.path.abspath(a.output))[0] + '.work'
    C.safeio.require_zones([a.manifest], [a.output, work])
    meta = {'runner': 'radeval_run', 'code_sha256': C.code_sha256(__file__), 'script': os.path.basename(a.script),
            'script_sha256': C.sha256_file(a.script), 'metrics': metrics, 'manifest_sha256': C.sha256_file(a.manifest), 'smoke': a.smoke}
    uids = {r['pair_uid'] for r in rows}
    done, err0 = C.resume(a.output, meta, uids, NAME)
    if done == uids:
        C.safeio.agg(step='comp', unit=NAME, phase='done', rows=len(rows), written=len(done), new=0, failed=err0)
        return
    os.makedirs(work, mode=0o700, exist_ok=True)
    inp, b2 = os.path.join(work, 'radeval_input.jsonl'), os.path.join(work, 'b2')
    want = [{'pair_uid': r['pair_uid'], 'reference': r['reference'], 'candidate': r['candidate']} for r in rows]
    if C.jsonl_rows(inp) != want:
        for m in METRICS:                                                # per-metric files of another input are never resumed
            p = os.path.join(b2, m + '.jsonl')
            if os.path.exists(p): os.remove(p)
        C.write_once(inp, want)
    cwd = os.path.join(work, 'cwd'); os.makedirs(cwd, mode=0o700, exist_ok=True)          # empty: nothing importable from cwd
    rc = subprocess.call([sys.executable, a.script, '--manifest', inp, '--out-dir', b2, '--dataset', 'jun2r', '--metrics', ','.join(metrics)], cwd=cwd)
    if rc != 0:
        C.safeio.agg(step='comp', unit=NAME, status='failed', check='script_exit', code=rc); raise SystemExit(1)
    out = convert(rows, {m: C.jsonl_rows(os.path.join(b2, m + '.jsonl')) or [] for m in metrics}, meta)
    if out is None:
        C.safeio.agg(step='comp', unit=NAME, status='failed', check='script_incomplete'); raise SystemExit(1)
    C.write_once(a.output, out)
    ok = sum(r['result'] is not None for r in out)
    nf = len({f for r in out if r['result'] for f in r['result']})
    C.safeio.agg(step='comp', unit=NAME, phase='done', rows=len(rows), written=len(out), new=len(out) - len(done), parsed=ok, failed=len(out) - ok, fields=nf)


if __name__ == '__main__':
    main()
