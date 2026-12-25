#!/usr/bin/env python3
"""RadMatch 0.3.9 with its authors' set-up: Gemma 4 31B-it in fp8 behind vLLM (the server command of their README), `radmatch run_all` with 64
workers (as run: 192 for the edited pairs, units cc3_*), chest X-ray examples and 3 retry passes. For RadPref the age, sex and indication of each case are passed as the study indication
(appendix C.3 of the RadMatch paper): unit radpref_context.
  run_radmatch.py --model DIR --server-python PY --radmatch-python PY [--crimson-root DIR] [--gpu-mem F] [--workers 64] [--limit N] UNIT ...
UNIT: a set of pairs.py (dev924, rateeval_t1, rateeval_t2, radpref, radjudge, refisco_v0, cc3_c0 ... cc3_c3), radpref_context or radjudge_context.
DIR: google/gemma-4-31B-it. PY of the server: an environment with vLLM 0.19.1 (requirements/vllm-gemma4.txt); PY of RadMatch: requirements/radmatch-0.3.9.txt. The
script itself needs numpy: run it in the radeval environment.
--crimson-root: a checkout of github.com/rajpurkarlab/CRIMSON, whose public benchmark files hold the case contexts (only for the *_context units).
Output: $JUN_WORK/private/B_official/RADM/<unit>.official.jsonl {pair_uid, result {aER, sER, all, significant, fallback} | null, meta}: aER = every error,
sER = the errors on significant findings. RadMatch keeps each stage under B_official/work/radm_<unit>/, so that a rerun computes only what is missing
(before the units cc3_c2 and cc3_c3: seed_findings.py). The server listens on 127.0.0.1 with a random key; API keys are removed from the
environment. Prints AGG counts only. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, ast, json, time, argparse, subprocess, secrets, socket, signal, urllib.request
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, pairs as Q  # noqa: E402
NAME, CTX = 'google/gemma-4-31B-it', '_context'
SERVER = ['--quantization', 'fp8', '--kv-cache-dtype', 'fp8', '--max-model-len', '65536', '--limit-mm-per-prompt', '{"image":0,"audio":0,"video":0}',
          '--structured-outputs-config', '{"backend":"xgrammar","disable_any_whitespace":true}']


def context(unit, root):
    """[(study indication, reference, candidate)] in pair order for the two *_context units, from CRIMSON's public benchmark files; [] otherwise."""
    if unit == 'radpref_context':
        out = []
        for s in json.load(open(f'{root}/RadPref/preference_data.json')):
            t = ', '.join(f'{lab}: {s[k]}' for lab, k in (('Age', 'PatientAge'), ('Sex', 'PatientSex'), ('Indication', 'Indication')) if str(s.get(k) or '').strip())
            out += [(t, s['ground_truth_report'], s[f'{slot}_report']) for slot in ('C1', 'C2')]
        return out
    if unit == 'radjudge_context':
        v = next(ast.literal_eval(n.value) for n in ast.parse(open(f'{root}/RadJudge/test_cases.py').read()).body
                 if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'RANKING_TESTS' for t in n.targets)); out = []
        for cat in v:
            for t in cat['tests']:
                for inf in t['candidates'].values():
                    x = inf.get('context'); x = ', '.join(f'{k}: {w}' for k, w in x.items()) if isinstance(x, dict) else (x or '')
                    out.append((x, t['ground_truth'], inf['text']))
        return out
    return []


def put(path, text):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as f: f.write(text)


def prepare(unit, a):
    ps = Q.load(unit[:-len(CTX)] if unit.endswith(CTX) else unit); ps = ps[:a.limit] if a.limit else ps
    w = f'{Q.OUT}/work/radm_{unit}' + ('_smoke' if a.limit else ''); names, used = {}, 0
    for d in ('gt', 'pred') + (('ind',) if unit.endswith(CTX) else ()): os.makedirs(f'{w}/{d}', mode=0o700, exist_ok=True)
    cx = context(unit, a.crimson_root)                                          # same order as the pairs; checked text by text below
    assert not cx or a.limit or len(cx) == len(ps), 'context list and pairs differ in length'
    for i, (u, ref, cand) in enumerate(ps):
        n = f'p{i:05d}'; names[n] = u; put(f'{w}/gt/{n}.txt', ref); put(f'{w}/pred/{n}.txt', cand)
        if cx:
            x, r0, c0 = cx[i]; assert (r0.strip(), c0.strip()) == (ref.strip(), cand.strip()), 'context order differs from the pairs'
            used += bool(x); put(f'{w}/ind/{n}.txt', x)
    put(f'{w}/names.json', json.dumps(names))
    return w, names, used


def collect(unit, w, names, a):
    out = []; R = f'{w}/out/radmatch_results'; F = ('errors_total', 'fn_total', 'fp_total', 'fn_mis_total', 'fn_inc_total', 'fp_spu_total', 'fp_inc_total', 'gt_total', 'pred_total')
    for n, u in names.items():
        p = f'{R}/per_report_metrics/{n}.json'; res = None
        if os.path.exists(p):
            t = json.load(open(p))['tiers']; m = json.load(open(f'{R}/matching/{n}.json')); f = lambda q: {k: t[q].get(k) for k in F}
            res = {'aER': t['all']['errors_total'], 'sER': t['significant']['errors_total'], 'all': f('all'), 'significant': f('significant'), 'fallback': bool(m.get('validation_fallback'))}
        out.append({'pair_uid': u, 'result': res})
    md = json.load(open(f'{R}/metrics_summary.json'))['metadata']
    meta = {'radmatch': md.get('radmatch_version'), 'judge': md.get('llm_judge'), 'fewshot': md.get('fewshot'), 'workers': a.workers}
    for r in out: r['meta'] = meta
    Q.write_rows(f'{Q.OUT}/RADM/{unit}' + ('.smoke' if a.limit else '.official') + '.jsonl', out); ok = [r['result'] for r in out if r['result']]
    safeio.agg(step='run_radmatch', dataset=unit, n=len(out), missing=len(out) - len(ok), fallback=sum(r['fallback'] for r in ok), mean_all=round(sum(r['aER'] for r in ok) / max(1, len(ok)), 3),
               mean_significant=round(sum(r['sER'] for r in ok) / max(1, len(ok)), 3))


KIND = {'location': 'location', 'laterality': 'location', 'extent': 'severity', 'grade': 'severity', 'certainty': 'severity', 'measurement': 'severity', 'comparison': 'comparison'}


def errors(unit, uid):
    """The errors that RadMatch counts on one pair (aER), as [kind, reference finding, candidate finding], from the work folder of the run; None if the
    folder is gone. The rule is RadMatch's own (radmatch/scoring/metrics.py). A match is wrong if one report affirms the finding and the other denies it, if
    another attribute differs in a major way, or if the certainty of a critical finding differs. RadMatch counts every reference finding whose matches are all
    wrong; every candidate finding whose matches are all wrong although other candidate findings match its reference findings; every reference finding without
    a match, unless it is normal and routine; and every abnormal candidate finding without a match. Kinds as in ReXVal: 'omitted', 'false', or the kind that
    KIND gives for the attribute (None: the attribute has no such kind)."""
    w = f'{Q.OUT}/work/radm_{unit}'; R = f'{w}/out/radmatch_results'
    if not os.path.exists(f'{w}/names.json'): return None
    n = {u: x for x, u in json.load(open(f'{w}/names.json')).items()}[uid]; J = lambda d: json.load(open(f'{R}/{d}/{n}.json'))
    gt, pr = ({x['finding_id']: x for x in J(f'findings_{s}')} for s in ('gt', 'pred')); m = J('matching'); rec = J('attribute_errors')['muc_records']; out = []

    def heavy(r):
        """what makes the match wrong; empty: the match is credited"""
        d = r['structured_errors'] + r['text_errors']; status = [e for e in d if e['dimension'] == 'clinical_status' and e.get('triggers_inc')]
        return status or [e for e in d if e.get('severity') == 'major' or (e['dimension'] == 'certainty' and r['gt_significance'] == 'critical')]

    def add(rs):
        e = heavy(rs[0])[0]; kind = ('omitted' if e['gt_value'] == 'abnormal' else 'false') if e['dimension'] == 'clinical_status' and e.get('triggers_inc') else KIND.get(e['dimension'])
        out.append([kind, ' / '.join(dict.fromkeys(gt[r['gt_id']]['text'] for r in rs)), ' / '.join(dict.fromkeys(pr[r['pred_id']]['text'] for r in rs))])
    by_ref, by_cand = {}, {}
    for r in rec: by_ref.setdefault(r['gt_id'], []).append(r); by_cand.setdefault(r['pred_id'], []).append(r)
    lost = {g for g, rs in by_ref.items() if all(heavy(r) for r in rs)}
    for g in by_ref:
        if g in lost: add(by_ref[g])
    for rs in by_cand.values():
        if all(heavy(r) for r in rs) and not any(r['gt_id'] in lost for r in rs): add(rs)
    out += [['omitted', gt[i]['text'], ''] for i in m['unmatched_gt'] if gt[i]['clinical_status'] != 'normal' or gt[i]['clinical_significance'] != 'routine']
    out += [['false', '', pr[i]['text']] for i in m['unmatched_pred'] if pr[i]['clinical_status'] != 'normal']
    assert len(out) == J('per_report_metrics')['tiers']['all']['errors_total'], 'the errors of the pair do not add up to its count'
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--server-python', required=True); ap.add_argument('--radmatch-python', required=True)
    ap.add_argument('--crimson-root'); ap.add_argument('--gpu-mem'); ap.add_argument('--workers', type=int, default=64); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--server-timeout', type=int, default=3000); ap.add_argument('units', nargs='+'); a = ap.parse_args()
    a.server_python, a.radmatch_python = os.path.abspath(a.server_python), os.path.abspath(a.radmatch_python)      # RadMatch starts in another folder
    safeio.require_private_runner(); os.umask(0o077)
    units = [u for u in a.units if a.limit or not os.path.exists(f'{Q.OUT}/RADM/{u}.official.jsonl')]
    if not units: safeio.agg(step='run_radmatch', status='nothing_to_do'); return
    if any(u.endswith(CTX) for u in units) and not a.crimson_root: raise SystemExit('the *_context units need --crimson-root')
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    key = secrets.token_hex(16); log = f'{Q.OUT}/logs'; os.makedirs(log, mode=0o700, exist_ok=True); tag = os.getpid(); t0 = time.time(); rc = 1
    off = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    cmd = [a.server_python, os.path.join(os.path.dirname(a.server_python), 'vllm'), 'serve', a.model, '--served-model-name', NAME, '--host', '127.0.0.1', '--port', str(port)] + SERVER
    if a.gpu_mem: cmd += ['--gpu-memory-utilization', a.gpu_mem]
    with open(f'{log}/radm_server_{tag}.log', 'w') as slog: srv = subprocess.Popen(cmd, env=dict(os.environ, VLLM_API_KEY=key, **off), stdout=slog, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while True:
            if srv.poll() is not None: raise SystemExit('the vLLM server ended; see its log')
            try:
                q = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models', headers={'Authorization': f'Bearer {key}'})
                if urllib.request.urlopen(q, timeout=5).status == 200: break
            except OSError: pass
            if time.time() - t0 > a.server_timeout: raise SystemExit('the vLLM server did not start in time')
            time.sleep(5)
        safeio.agg(step='run_radmatch', status='server_ready', seconds=round(time.time() - t0))
        env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT', 'ANTHROPIC_API_KEY', 'MISTRAL_API_KEY')}
        env.update(RADMATCH_LOCAL_BASE_URL=f'http://127.0.0.1:{port}/v1', RADMATCH_LOCAL_API_KEY=key, HF_HUB_OFFLINE='1'); bad = 0
        for u in units:
            w, names, used = prepare(u, a); t = time.time()
            c = [os.path.join(os.path.dirname(a.radmatch_python), 'radmatch'), 'run_all', '--reports-gt', f'{w}/gt', '--reports-pred', f'{w}/pred', '--output-dir', f'{w}/out', '--llm-extractor', 'local:' + NAME,
                 '--llm-judge', 'local:' + NAME, '--workers', str(a.workers), '--fewshot', 'chest-xr', '--retry-passes', '3'] + (['--indications', f'{w}/ind'] if u.endswith(CTX) else [])
            with open(f'{log}/radm_{u}_{tag}.log', 'w') as lf: r = subprocess.call(c, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=w)
            safeio.agg(step='run_radmatch', dataset=u, exit=r, n=len(names), with_context=used, seconds=round(time.time() - t)); bad += r != 0
            if r == 0: collect(u, w, names, a)
        rc = int(bad > 0)
    finally:
        try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
        except Exception:
            try: os.killpg(srv.pid, signal.SIGKILL)
            except Exception: pass
    sys.exit(rc)


if __name__ == '__main__': main()
