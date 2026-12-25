#!/usr/bin/env python3
"""ReEvalMed post hoc views (CPU, private; prints counts only). From the label-free private/JUN2/reevalmed/manifest.jsonl of
p_reevalmed_prep.py, writes in the formats of the declared sets (write-once):
  private/JUN2/manifests/bench_reevalmed.jsonl       {pair_uid, set, reference, candidate, cluster} (comparator units)
  private/JUN2/manifests/rtest_reevalmed.jsonl       JL2 form (m_test_manifests.jl2_rows): JUN's trace adapter, the untuned 4B
  private/JUN2/manifests/renum_test_reevalmed.jsonl  ENUM form (m_test_manifests.enum_rows): JUN's list adapter
and results/JUN2/REEVALMED_views.json (rows and sha256). Paths are relative to $JUN_WORK. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1)."""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio, m_test_manifests as MT  # noqa: E402
safeio.require_private_runner()
rows = [json.loads(l) for l in open(f'{WORK}/private/JUN2/reevalmed/manifest.jsonl')]
bench = [{'pair_uid': r['pair_uid'], 'set': 'reevalmed', 'reference': r['reference'], 'candidate': r['candidate'], 'cluster': r['cluster']} for r in rows]
jl2 = MT.jl2_rows([r['pair_uid'] for r in rows], {r['pair_uid']: (r['reference'], r['candidate']) for r in rows})
out = {'what': 'ReEvalMed post hoc views (p_reevalmed_views.py)', 'files': [MT.write_once('bench_reevalmed.jsonl', bench),
       MT.write_once('rtest_reevalmed.jsonl', jl2), MT.write_once('renum_test_reevalmed.jsonl', MT.enum_rows(jl2))]}
safeio.write_agg(f'{WORK}/results/JUN2/REEVALMED_views.json', out)
safeio.agg(step='reevalmed', task='views', rows=len(rows), files=len(out['files']), written=sum(f['status'] == 'written' for f in out['files']),
          ref_sent=sum(r['n_ref_sent'] for r in jl2), cand_sent=sum(r['n_cand_sent'] for r in jl2))
