#!/usr/bin/env python3
"""Manuscript values (reads aggregate results JSON only: $JUN_WORK/results/JUN2/* and $JUN_WORK/qual/*, files this
repository never ships; no private file). Every number the paper may print, rounded once from the stored floats (3 decimals
for tau, 4 for p): PAPER_VALUES_JUN2R.json (flat \\val keys and structured tables) and PAPER_VALUES_JUN2R.md (the writers'
digest), both written to --out (default $JUN_WORK/results/JUN2).
The settings file SPEC (default configs/spec_w05.json) names the results by its tag: E_<tag>*.json, HOLM_<tag>.json and
LOO5_<tag>_loo5.json; the item-level checks come from CC3_SPEC (default configs/cc3_w05.json), see src/_paths.py.
Further blocks, each written only when its file exists (a line names every file that was not found and the keys left out):
  HOLM_W025.json            the tested comparisons with w = 0.25 (configs/spec_w025.json)                  r6.holm_w025.*
  gema_calls.json           GEMA-Score's 8B model in every documented call (gema_calls.py)                 gema.*
  w05_choice.json           the comparison with the teacher over further sets of draws (k_weight_draws.py) r6.h2_draws.*
  R1b_mdev_build.json, R3b_targets.json, R2b_health.json, G2_atoms_qa_v1.json
                            values printed in online appendices B and F.3                                  mdev.*, train.*, data.*
  mk_paper_values.py [--out DIR]"""
import os, sys, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK; R = f'{WORK}/results/JUN2'
_ap = argparse.ArgumentParser(); _ap.add_argument('--out', default=R, help='output folder (default $JUN_WORK/results/JUN2)')
OUT_DIR = _ap.parse_args().out
SPEC = json.load(open(_paths.SPEC)); CC3 = json.load(open(_paths.CC3_SPEC)); TAG = SPEC['tag']; ME = 'src/10_paper/mk_paper_values.py'
DIRS = [R]; QUAL = [f'{WORK}/qual/JUN2_qual', f'{WORK}/qual/JUN2_demo']            # folders of the results and of the example files
def _find(n, dirs=None):
    """<n>.json in the first folder that holds it, else None."""
    return next((p for p in (f'{d}/{n}.json' for d in dirs or DIRS) if os.path.exists(p)), None)


def _load(n, dirs):
    p = _find(n, dirs)
    if not p: sys.exit(f'{n}.json not found in ' + ' or '.join(dirs))
    return json.load(open(p))


def _opt(n, keys):
    """The path of a file whose values are optional; None if it is missing, with a line that names the keys left out."""
    p = _find(n)
    if not p: print(f'not found: {n}.json (keys {keys} left out)')
    return p


J = lambda n: _load(n, DIRS); Q = lambda n: _load(n, QUAL)
E, H, L5, B2 = J(f'E_{TAG}'), J(f'HOLM_{TAG}'), J(f'LOO5_{TAG}_loo5'), J(f'E_{TAG}_bench2')
W, SG, SE = J(f'E_{TAG}_within'), J(f'E_{TAG}_sig'), J(f'E_{TAG}_secondary')
SEL, CARD = J('R_SELECT_v1'), J('MDEV_RESEMBLANCE')
SETS = ['rexval200', 'radevalx100', 'expert624']; SET_NAME = {'rexval200': 'ReXVal', 'radevalx100': 'RadEvalX', 'expert624': 'RadEval Expert'}
f3 = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.3f}'
sg3 = lambda x: None if x is None else f'{x:+.3f}'
ci3 = lambda c: None if not c or c[0] is None else f'[{c[0]:.3f}, {c[1]:.3f}]'
p4 = lambda p: None if p is None else ('<0.0001' if p < 0.0001 else f'{p:.4f}')
NAME = {
 'jun': 'JUN', 'jun_sig': 'JUN (significant-error readout)', 'jun_trace': 'JUN trace adapter only', 'jun_list': 'JUN list adapter only',
 'two_list': 'two list adapters (control)', 'two_trace': 'two trace adapters (control)',
 'q4b_ev': 'untuned Qwen3.5-4B, DIRECT expected count', 'q4b_direct': 'untuned Qwen3.5-4B, DIRECT', 'q4b_enum': 'untuned Qwen3.5-4B, ENUM',
 'q27_enum': 'Qwen3.8-27B-FP8 teacher, ENUM (stored run)', 'q27_enum_mean3': 'Qwen3.8-27B-FP8 teacher, ENUM (mean of 3 runs)',
 'gold_pipeline': 'teacher gold pipeline (27B atomizer + aligner)', 'teacher_ens': 'teacher ensemble', 'q27_direct': 'Qwen3.8-27B-FP8, DIRECT',
 'g31_enum': 'Gemma 4 31B-it', 'q122_enum': 'Qwen3.5-122B-A10B', 'l70_enum': 'Llama-3.3-70B-Instruct', 'ls32_enum': 'Lingshu-32B',
 'q32_enum': 'Qwen3-32B', 'q14b_enum': 'Qwen3-14B', 'q8b_enum': 'Qwen3-8B', 'q36_enum': 'Qwen3.6-27B', 'g26_enum': 'Gemma 4 26B-A4B',
 'hua27_enum': 'HuatuoGPT-3-27B', 'mg27_enum': 'MedGemma-27B-text', 'mg15_enum': 'MedGemma-1.5-4B', 'r1d32_enum': 'DeepSeek-R1-Distill-Qwen-32B',
 'nem120_enum': 'Nemotron-3-Super-120B-A12B', 'gptossh_enum': 'gpt-oss-120b (reasoning high)', 'gptossl_enum': 'gpt-oss-120b (reasoning low)',
 'crepe': 'CREPE', 'green_count': 'GREEN (error count)', 'green_score': 'GREEN (score)', 'crimson_score': 'CRIMSON (score)', 'crimson_count': 'CRIMSON (error count)',
 'gema_score': 'GEMA-Score (score)', 'medval_count': 'MedVAL-4B (error count)', 'medval_risk': 'MedVAL-4B (risk grade)',
 'c2e_score': 'chest2err (score)', 'c2e_count': 'chest2err (error count)', 'radmatch_count': 'RadMatch (Gemma 4 31B-it)',
 'bleu': 'BLEU', 'rougel': 'ROUGE-L', 'bertscore': 'BERTScore', 'radeval_bertscore': 'RadEval BERTScore', 'radgraph': 'RadGraph F1 (partial)',
 'ratescore': 'RaTEScore', 'srrbert': 'SRR-BERT', 'temporal': 'Temporal F1', 'chexbert': 'CheXbert (5-condition)', 'ncand': 'candidate sentence count', 'nref': 'reference sentence count'}
PARAMS = {'q122_enum': '122B (10B active)', 'nem120_enum': '120B (12B active)', 'gptossh_enum': '117B (5.1B active)', 'gptossl_enum': '117B (5.1B active)',
          'l70_enum': '70.6B', 'ls32_enum': '33.5B', 'q32_enum': '32.8B', 'r1d32_enum': '32.8B', 'g31_enum': '31B', 'q36_enum': '27B', 'hua27_enum': '27B',
          'mg27_enum': '27B', 'q27_enum': '27B', 'g26_enum': '26B (4B active)', 'q14b_enum': '14B', 'q8b_enum': '8B', 'q4b_ev': '4B', 'mg15_enum': '4B', 'jun': '4B + 2 LoRA'}
sysd = SPEC['systems']
if 'B_official' in (sysd.get('green_count') or {}).get('path', ''):          # the outputs read (docs/COMPARATORS.md, section 3.1)
    NAME.update(radmatch_count='RadMatch (all errors)', radmatch_ser='RadMatch (significant errors)', green_count='GREEN (all errors)', green_sig_all='GREEN (significant errors)',
                crimson_wcount='CRIMSON (severity-weighted count)')
def row(view, c):
    r = view['systems'].get(c)
    if not r: return None
    d = r.get('diff_vs_headline') or {}
    return {'tau': f3(r.get('tau')), 'ci': ci3(r.get('ci95')), 'cov': f3(r.get('coverage')), 'n_missing': r.get('n_missing'),
            'd': sg3(d.get('estimate')), 'dci': ci3(d.get('ci95')), 'p_sup': p4(d.get('p_sup')), 'p_ni': p4(d.get('p_ni')), 'lb95': sg3(d.get('lb95'))}
out = {'meta': {'tag': TAG, 'B': E['B'], 'seed': E['seed'], 'spec_sha256': E['spec_sha256']},
       'sets': {s: {'name': SET_NAME[s], 'n': E['views'][s]['n'], 'clusters': E['views'][s].get('clusters'), 'target': E['views'][s].get('target')} for s in SETS},
       'names': NAME, 'params': PARAMS}
main = {}
for c, d in sysd.items():
    if d.get('readout', 'native') != 'native': continue
    rs = {s: row(E['views'][s], c) for s in SETS}
    m = E['mean_over_sets'].get(c) or {}
    md = m.get('diff_vs_headline') or {}
    main[c] = {'name': NAME.get(c, c), 'group': d.get('group'), 'kind': d.get('kind'), 'option': d.get('option'), 'params': PARAMS.get(c),
               'sets': rs, 'mean': {'tau': f3(m.get('tau')), 'ci': ci3(m.get('ci95')), 'd': sg3(md.get('estimate')), 'dci': ci3(md.get('ci95')),
                                    'p_sup': p4(md.get('p_sup')), 'lb95': sg3(md.get('lb95'))}}
out['main'] = main
out['aggregates'] = {a: {s: {'tau': f3(E['views'][s]['aggregates'][a].get('estimate')), 'ci': ci3(E['views'][s]['aggregates'][a].get('ci95')),
                              'd': sg3((E['views'][s]['aggregates'][a].get('diff_vs_headline') or {}).get('estimate')),
                              'dci': ci3((E['views'][s]['aggregates'][a].get('diff_vs_headline') or {}).get('ci95')),
                              'members': E['views'][s]['aggregates'][a].get('members'),
                              'spread': {k: f3(v) for k, v in (E['views'][s]['aggregates'][a].get('spread') or {}).items()}} for s in SETS}
                     for a in E['views']['rexval200']['aggregates']}
def holm(h):
    hy = h['hypotheses']
    return {n: {'est': sg3(hy[n]['estimate']), 'p': hy[n].get('p_text', p4(hy[n]['p'])), 'level': f'{hy[n]["level"]:.4f}', 'rejected': hy[n]['rejected'],
                'binding': hy[n].get('binding'), 'parent': hy[n].get('parent'), 'set': hy[n].get('set')} for n in h['graph']['nodes']}


hy = H['hypotheses']; out['holm'] = holm(H)
out['ni'] = {f'{k}:{m}': {'est': sg3(v['estimate']), 'lb95': sg3(v['lb95']), 'smallest_margin': f3(max(v['delta_min'], 0.0)), 'ci': ci3(v.get('ci95')), 'p': p4(v['p'])}
             for k in ('H2', 'H6') for m, v in hy[k]['members'].items()}
out['sup_members'] = {f'{k}:{m}': {'est': sg3(v['estimate']), 'ci': ci3(v.get('ci95')), 'p': p4(v['p'])} for k in ('H1', 'H3', 'H4', 'H7', 'H8')
                      for m, v in (hy[k].get('members') or {}).items()}
lj = L5['systems']['jun']
out['loo5'] = {k: {'jun': f3(lj[k]['metric']['estimate']), 'jun_ci': ci3(lj[k]['metric']['ci95']), 'radiologist': f3(lj[k]['radiologist']['estimate']),
                   'radiologist_ci': ci3(lj[k]['radiologist'].get('ci95')), 'diff': sg3(lj[k]['metric_minus_radiologist']['estimate']),
                   'diff_ci': ci3(lj[k]['metric_minus_radiologist']['ci95']), 'p_sup': p4(lj[k].get('p_sup')),
                   'per_reader': [{'jun': f3(x['metric']), 'radiologist': f3(x['radiologist'])} for x in lj[k].get('per_reader', [])]}
               for k in ('total_pooled', 'total_within', 'sig_pooled', 'sig_within')}
b2 = {}
for s, v in B2['views'].items():
    if v['kind'] == 'tau_b':
        b2[s] = {tg: {c: {'tau': f3(r.get('tau')), 'ci': ci3(r.get('ci95'))} for c, r in d['systems'].items()} for tg, d in v['targets'].items()}
    elif v['kind'] == 'pair_difference':
        b2[s] = {'cases': v.get('n_cases_rated'), 'systems': {c: {'tau': f3((r.get('kendall_tau_b') or {}).get('tau')), 'tau_ci': ci3((r.get('kendall_tau_b') or {}).get('ci95')),
                 'r': f3((r.get('pearson_r') or {}).get('estimate')), 'r_ci': ci3((r.get('pearson_r') or {}).get('ci95'))} for c, r in v['systems'].items()}}
    else:
        b2[s] = {'systems': {c: {'passes': r.get('passes'), 'n': r.get('n'), 'ci': ci3(r.get('ci95'))} for c, r in v['systems'].items()}}
out['bench2'] = b2
out['within'] = {s: {c: {'tau': f3(r.get('tau')), 'ci': ci3(r.get('ci95'))} for c, r in W['views'].get(s, {}).get('systems', {}).items()} for s in SETS}
out['sig'] = {s: {c: {'tau': f3(r.get('tau')), 'ci': ci3(r.get('ci95'))} for c, r in SG['views'].get(s, {}).get('systems', {}).items()} for s in SETS}
out['secondary_targets'] = {s: {tg: {c: {'tau': f3(r.get('tau')), 'ci': ci3(r.get('ci95')), 'd': sg3((r.get('diff_vs_headline') or {}).get('estimate')), 'dci': ci3((r.get('diff_vs_headline') or {}).get('ci95')), 'p_sup': p4((r.get('diff_vs_headline') or {}).get('p_sup'))} for c, r in ((d.get('systems') or d) if isinstance(d, dict) else {}).items() if isinstance(r, dict)}
                                for tg, d in SE['views'].get(s, {}).get('targets', {}).items()} for s in SETS}
out['secondary_extra'] = {s: {k: SE['views'].get(s, {}).get(k) for k in ('adapter_agreement', 'absolute', 'per_category', 'tau_c', 'spearman')} for s in SETS}
out['selection'] = {'selected': SEL['selected'], 'decisions': SEL['decisions'], 'derived': SEL.get('derived'), 'inputs': SEL['inputs'], 'config': SEL['config'],
                    'runs_parse': SEL['runs'].get('parse')}
out['mdev_card'] = {'n_flags': CARD.get('n_flags'), 'pairs': CARD.get('pairs')}
flat = {}
for c, r in main.items():
    for s in SETS:
        x = r['sets'][s]
        if x:
            for k in ('tau', 'ci', 'd', 'dci', 'p_sup', 'cov'): flat[f'r6.{s}.{c}.{k}'] = x[k]
    for k in ('tau', 'ci', 'd', 'dci', 'p_sup'): flat[f'r6.mean.{c}.{k}'] = r['mean'][k]
for n, x in out['holm'].items():
    for k in ('est', 'p', 'level'): flat[f'r6.holm.{n}.{k}'] = x[k]
for n, x in out['ni'].items():
    for k in ('est', 'lb95', 'smallest_margin'): flat[f'r6.ni.{n}.{k}'] = x[k]
for n, x in out['loo5'].items():
    for k in ('jun', 'jun_ci', 'radiologist', 'diff', 'diff_ci', 'p_sup'): flat[f'r6.loo5.{n}.{k}'] = x[k]
for a, v in out['aggregates'].items():
    for s in SETS:
        for k in ('tau', 'ci', 'd', 'dci', 'members'): flat[f'r6.agg.{a}.{s}.{k}'] = v[s][k] if k != 'members' else str(v[s][k])
        for k, x in (v[s]['spread'] or {}).items(): flat[f'r6.agg.{a}.{s}.spread_{k}'] = x
for s, d in out['bench2'].items():
    if 'systems' not in d:
        for tg, sy in d.items():
            for c, x in sy.items(): flat[f'r6.b2.{s}.{tg}.{c}.tau'] = x['tau']; flat[f'r6.b2.{s}.{tg}.{c}.ci'] = x['ci']
    else:
        for c, x in d['systems'].items():
            for k, y in x.items(): flat[f'r6.b2.{s}.{c}.{k}'] = str(y) if y is not None else None
for grp in ('within', 'sig'):
    for s, sy in out[grp].items():
        for c, x in sy.items(): flat[f'r6.{grp}.{s}.{c}.tau'] = x['tau']; flat[f'r6.{grp}.{s}.{c}.ci'] = x['ci']
for s, tgs in out['secondary_targets'].items():
    for tg, sy in tgs.items():
        for c, x in sy.items():
            for k_ in ('tau', 'ci', 'd', 'dci', 'p_sup'): flat[f'r6.sec.{s}.{tg}.{c}.{k_}'] = x[k_]
for s, ex in out['secondary_extra'].items():
    aa = ex.get('adapter_agreement') or {}
    for k in ('agree_mean', 'agree_vs_rank_error_tau', 'rank_error_high_agree', 'rank_error_low_agree'):
        if aa.get(k) is not None: flat[f'r6.adapt.{s}.{k}'] = f3(aa[k])
    for k in ('list_parsed', 'proposition1_violations'):
        if aa.get(k) is not None: flat[f'r6.adapt.{s}.{k}'] = str(aa[k])
    for cat, sy in (ex.get('per_category') or {}).items():
        if not isinstance(sy, dict): continue
        for c, x in sy.items():
            if not isinstance(x, dict): continue
            flat[f'r6.cat.{s}.{cat}.{c}.tau'] = f3(x.get('tau')); flat[f'r6.cat.{s}.{cat}.{c}.ci'] = ci3(x.get('ci95'))
            if x.get('mean_count') is not None: flat[f'r6.cat.{s}.{cat}.{c}.mean_count'] = f3(x['mean_count'])
    for c, x in (ex.get('tau_c') or {}).items():
        if not isinstance(x, dict): continue
        flat[f'r6.tauc.{s}.{c}.est'] = f3(x.get('estimate')); flat[f'r6.tauc.{s}.{c}.ci'] = ci3(x.get('ci95'))
        dd = x.get('diff_vs_headline') or {}; flat[f'r6.tauc.{s}.{c}.d'] = sg3(dd.get('estimate')); flat[f'r6.tauc.{s}.{c}.dci'] = ci3(dd.get('ci95'))
    for tg, sy in (ex.get('spearman') or {}).items():
        if not isinstance(sy, dict): continue
        for c, x in sy.items():
            if not isinstance(x, dict): continue
            flat[f'r6.spear.{s}.{tg}.{c}.rho'] = f3(x.get('rho', x.get('estimate'))); flat[f'r6.spear.{s}.{tg}.{c}.ci'] = ci3(x.get('ci95'))
    # absolute agreement (declared secondary estimand 'bias, MAE, CCC, Bland-Altman'), stored by the readout for every system; flat keys
    # so that the short online appendix can print JUN's values (an export of stored values, no new analysis)
    for c, x in (ex.get('absolute') or {}).items():
        if not isinstance(x, dict): continue
        for k_ in ('bias', 'mae', 'ccc', 'ba_low', 'ba_high'):
            if x.get(k_) is not None: flat[f'r6.abs.{s}.{c}.{k_}'] = f3(x[k_])
# common-pair sensitivity (declared estimands; x_test 'common': the pairs every compared system parsed, per system and set)
for c, d in sysd.items():
    if d.get('readout', 'native') != 'native': continue
    for s in SETS:
        cm = (E['views'][s]['systems'].get(c) or {}).get('common')
        if not cm: continue
        flat[f'r6.common.{s}.{c}.n'] = str(cm.get('n'))
        if cm.get('same_as_primary'): flat[f'r6.common.{s}.{c}.same'] = 'same as primary'; continue
        dd = cm.get('diff') or {}
        flat[f'r6.common.{s}.{c}.tau'] = f3(cm.get('tau')); flat[f'r6.common.{s}.{c}.jun_tau'] = f3(cm.get('tau_headline'))
        flat[f'r6.common.{s}.{c}.d'] = sg3(dd.get('estimate')); flat[f'r6.common.{s}.{c}.dci'] = ci3(dd.get('ci95')); flat[f'r6.common.{s}.{c}.p_sup'] = p4(dd.get('p_sup'))
# aggregate means over the three sets (the mean of the members' means = the mean of the per-set aggregate estimates)
for a_, v in out['aggregates'].items():
    xs = [E['views'][s]['aggregates'][a_].get('estimate') for s in SETS]
    if all(x is not None for x in xs): flat[f'r6.agg.{a_}.mean'] = f3(sum(xs) / 3)
# RadEval Expert sensitivity strata (declared bootstrap.sensitivity_strata; the point estimates equal the primary ones)
for st, sy in (E['views']['expert624'].get('sensitivity') or {}).items():
    if not isinstance(sy, dict): continue
    for c, x in sy.items():
        if not isinstance(x, dict): continue
        flat[f'r6.sens.expert624.{st}.{c}.ci'] = ci3(x.get('ci95')); flat[f'r6.sens.expert624.{st}.{c}.dci'] = ci3(x.get('diff_ci95')); flat[f'r6.sens.expert624.{st}.{c}.p_sup'] = p4(x.get('p_sup'))
# published values (descriptive context only; the source of each value is cited per key)
PUB = {'lit.rexval.best.tau': ('0.83', 'RadMatch arXiv 2609.01470 Table 2, single-call count (Claude Opus 4.8) and enumerate (Gemma 4 31B)'),
       'lit.rexval.radmatch-count-opus.ci': ('[0.78, 0.87]', 'RadMatch Table 2'), 'lit.rexval.radmatch-enum-gemma.ci': ('[0.77, 0.87]', 'RadMatch Table 2'),
       'lit.rexval.green-count.tau': ('0.79', 'GREEN Table 6'), 'lit.rexval.chexprompt.tau': ('0.76', 'GREEN Table 6, CheXprompt (G-Rad)'),
       'lit.rexval.chexprompt.ci': ('[0.70, 0.80]', 'GREEN Table 6 (printed (0.70, 0.80))'), 'lit.rexval.crepe.tau': ('0.786', 'CREPE, EMNLP 2025'),
       'lit.rexval.finerad.tau': ('0.738', 'FineRadScore arXiv 2405.20613'), 'lit.rexval.interexpert.tau': ('0.81', 'GREEN Table 6, inter-expert'),
       'lit.rexval.speccxr-sonnet.tau': ('0.777', 'SPEC-CXR, MICCAI 2025'),
       'lit.radevalx.jev-full.tau': ('0.582', 'Jev arXiv 2609.27607 Table 1'), 'lit.radevalx.jev-full.ci': ('[0.480, 0.675]', 'Jev Table 1'),
       'lit.radevalx.crepe.tau': ('0.580', 'CREPE'), 'lit.radevalx.crepe.ci': ('[0.477, 0.669]', 'CREPE'),
       'lit.radevalx.radmatch-27b.tau': ('0.580', 'Jev arXiv 2609.27607 Table 1 Panel A: RadMatch re-run by the Jev authors, local Qwen3.8-27B-FP8, temperature 1'),
       'lit.radevalx.radmatch-27b.ci': ('[0.473, 0.679]', 'Jev Table 1 Panel A'),
       'lit.radevalx.green-count.tau': ('0.448', 'CREPE (GREEN error count)'), 'lit.radevalx.green-count.ci': ('[0.341, 0.546]', 'CREPE'),
       'lit.expert.radmatch-opus.tau': ('0.58', 'RadMatch Table 1, full pipeline, Claude Opus 4.8'), 'lit.expert.radmatch-opus.ci': ('[0.53, 0.64]', 'RadMatch Table 1'),
       'lit.expert.radmatch-enum-opus.tau': ('0.56', 'RadMatch Table 2'), 'lit.expert.radmatch-enum-opus.ci': ('[0.50, 0.62]', 'RadMatch Table 2'),
       'lit.expert.radmatch-gpt41.tau': ('0.55', 'RadMatch Table 1, GPT-4.1'), 'lit.expert.radmatch-gpt41.ci': ('[0.49, 0.61]', 'RadMatch Table 1'),
       'lit.expert.radmatch-gemma.tau': ('0.53', 'RadMatch Tables 1-2, Gemma 4 31B (count and enumerate)'),
       'lit.expert.radmatch-gemma.ci': ('[0.46, 0.58]', 'RadMatch Tables 1-2 ([0.46-0.47, 0.58-0.59] over the two variants; lower ends)')}
out['published'] = {k: {'value': v, 'source': s} for k, (v, s) in PUB.items()}
for k, (v, s) in PUB.items(): flat[k] = v
rejected = lambda h: str(sum(1 for x in h.values() if x['rejected'])); flat['r6.holm.n_rejected'] = rejected(out['holm']); flat['r6.holm.n_tested'] = str(len(out['holm']))
if 'radmatch_ser' in sysd:                                                       # RadMatch as its authors read it: significant errors on RadEval Expert, all errors elsewhere
    flat['r6.mean.radmatch_authors.tau'] = f3(sum(E['views'][s]['systems']['radmatch_ser' if s == 'expert624' else 'radmatch_count']['tau'] for s in SETS) / 3)
if TAG == 'W05' and _opt('HOLM_W025', 'r6.holm_w025.*'):                                          # the tested comparisons with w = 0.25
    _h = holm(J('HOLM_W025')); flat.update({f'r6.holm_w025.{n}.{k}': x[k] for n, x in _h.items() for k in ('est', 'p', 'level')}); flat['r6.holm_w025.n_rejected'] = rejected(_h); flat['r6.holm_w025.n_tested'] = str(len(_h))
if TAG == 'W05' and _opt('w05_choice', 'r6.h2_draws.*'):                                         # the comparison with the teacher (H2) over further sets of draws
    _c = J('w05_choice')['teacher_noninferiority']; _ps = _c['p_by_set']
    flat.update({'r6.h2_draws.n_sets': str(len(_ps)), 'r6.h2_draws.p_min': f'{min(_ps):.4f}', 'r6.h2_draws.p_max': f'{max(_ps):.4f}', 'r6.h2_draws.p_all': f"{_c['p_all_draws']:.4f}",
                 'r6.h2_draws.n_above_level': str(sum(p > hy['H2']['level'] for p in _ps))})
if TAG == 'W05' and _opt('gema_calls', 'gema.*'):                                         # GEMA-Score's 8B model in every documented call; no reply of the README's call holds a score
    flat.update({f'gema.{x}.{c}.{t}.{q}': f3(v) for x, d in J('gema_calls').items() for c, e in d.items() if c != 'readme' for t in ('y_total', 'y_sig') for q, v in e.get(t, {}).items()})
_DM = Q('frozen_demo')                                                   # frozen JUN on the fictional pair (show_frozen_demo.py)
_d1 = _DM['pairs']['demo1']; flat['demo.frozen.w'] = f"{_DM['w']:g}"; flat['demo.frozen.trace'] = f"{_d1['T']:g}"
flat['demo.frozen.list'] = str(_d1['L']); flat['demo.frozen.S'] = f"{_d1['S']:g}"; flat['demo.frozen.agree'] = f"{_d1['summary']['agreed_share']:.2f}"
flat['demo.frozen.trace_only'] = f"{sorted({r['contrib'] for r in _d1['rows'] if r['kind'] == 'trace'})[0]:g}"
_TP = J('THROUGHPUT_frozen')     # frozen JUN and the 27B teacher timed (k_throughput.py)
flat['time.pairs'] = str(_TP['pairs']); flat['time.gpu'] = _TP['gpu']
for _c, _x in _TP['components'].items():
    flat[f'time.{_c}.seconds'] = str(_x['seconds']); flat[f'time.{_c}.pps'] = f"{_x['pairs_per_s']:.1f}"; flat[f'time.{_c}.wall'] = str(_x['wall_s'])
    flat[f'time.{_c}.in_tok'] = f"{_x['prompt_tokens_per_pair']:.0f}"; flat[f'time.{_c}.out_tok'] = f"{_x['completion_tokens_per_pair']:.0f}"
flat['time.jun.seconds'] = str(_TP['jun']['seconds']); flat['time.jun.pps'] = f"{_TP['jun']['pairs_per_s']:.1f}"; flat['time.jun.wall'] = str(_TP['jun']['wall_s'])
flat['time.jun.out_tok'] = f"{_TP['jun']['completion_tokens_per_pair']:.0f}"
flat['time.ratio'] = f"{_TP['ratio_teacher_over_jun_seconds']:.1f}"; flat['time.ratio_wall'] = f"{_TP['ratio_teacher_over_jun_wall']:.1f}"
# --- values that only online appendices B, C, E and F print
for _n in out['loo5']:                                                           # each radiologist held out in turn (Table E.3)
    flat[f'r6.loo5.{_n}.radiologist_ci'] = out['loo5'][_n]['radiologist_ci']
    for _i, _x in enumerate(lj[_n]['per_reader'], 1): flat[f'r6.loo5.{_n}.reader{_i}.jun'] = f3(_x['metric']); flat[f'r6.loo5.{_n}.reader{_i}.radiologist'] = f3(_x['radiologist'])
for _x in ('q27_enum', 'g31_enum'):                                              # lower bounds of the non-inferiority tests on one benchmark (Table E.1)
    for _s in SETS: flat[f'r6.{_s}.{_x}.lb95'] = row(E['views'][_s], _x)['lb95']
for _k, _d in SEL['decisions'].items():                                          # the choice of the configuration (Table C.1), on the target that decides
    _t = _d.get('decisive_target')
    if not _t: continue
    for _n, _x in _d['tau_bar'][_t].items(): flat[f'mdev.{_k}.tau_bar.{_t}.{_n}'] = f'{_x:g}'
    for _n, _x in _d['vs_selected'].items():
        flat[f'mdev.{_k}.vs_selected.{_n}.delta'] = f"{_x['delta']:g}"
        flat[f'mdev.{_k}.vs_selected.{_n}.ci95_lo'], flat[f'mdev.{_k}.vs_selected.{_n}.ci95_hi'] = (f'{_y:g}' for _y in _x['ci95'])
for _k in ('M', 'delta_ni', 'tau_bar_q27_enum_run1', 'tau_bar_q4b_direct_ev'): flat[f'mdev.derived.{_k}'] = f"{SEL['derived'][_k]:g}"
flat['mdev.derived.two_list_control.tau_bar_y_panel'] = f"{SEL['derived']['two_list_control']['tau_bar_y_panel']:g}"; flat['mdev.config.tie_zone'] = f"{SEL['config']['tie_zone']:g}"
_cb = CARD['blocks']; flat['mdev.card.n_flags'] = str(CARD['n_flags'])           # the views of MDEV beside the benchmarks (Appendix B)
for _v in ('imp', 'fnd', 'lc'):
    flat[f'mdev.card.{_v}.domain_auc'] = f"{_cb['F'][_v]['domain_auc']:.4f}"
    for _s in ('mdev', 'official'):
        for _k in ('ref_words', 'cand_words'): flat[f'mdev.card.{_v}.{_k}_{_s}'] = f"{_cb['B'][_v][_s][_k]['p50']:g}"      # medians
        _x = [_cb['D'][_v][_s][_k]['mean'] for _k in ('g31e', 'g31d', 'q32e', 'q32d', 'q27e')]                            # mean counts of five readings
        flat[f'mdev.card.reading.{_v}_mean_{_s}_lo'], flat[f'mdev.card.reading.{_v}_mean_{_s}_hi'] = f'{min(_x):.2f}', f'{max(_x):.2f}'
if _opt('R1b_mdev_build', 'mdev.build.*'): flat['mdev.build.retrieval.identical_text_share'] = f"{J('R1b_mdev_build')['retrieval']['identical_text_share']:.4f}"
if _opt('R3b_targets', 'mdev.judges.*'):
    _x = J('R3b_targets'); flat['mdev.judges.admission.q32e.null_specificity_text'] = f"{_x['readings']['q32e']['null_specificity']:.4f}"
    for _v in ('imp', 'fnd', 'lc'):
        for _k, _n in (('', 'panel'), ('noenum.', 'noenum')): flat[f'mdev.judges.reliability.{_k}spearman_brown.{_v}'] = f"{_x['reliability'][f'rmdev_{_v}'][f'spearman_brown_{_n}']:.4f}"
if _opt('G2_atoms_qa_v1', 'data.atoms.*'):                                                      # the 27B atomization of the training pool (Appendix F.3)
    _x = J('G2_atoms_qa_v1'); flat['data.atoms.valid-sections'] = f"{_x['rows']['ok']:,}"; flat['data.atoms.per-sentence'] = f"{_x['atoms_per_sentence_mean']:.2f}"
    flat['data.atoms.canonical'] = f"{100 * _x['canonical_frac']:.1f}"; flat['data.atoms.grounded'] = f"{100 * _x['lexically_grounded_frac']:.1f}"
if _opt('R2b_health', 'train.r2b.*'):                                                          # agreement checks of the candidate runs (Appendix F.3)
    for _k in ('synval', 'list'):
        _x = [r[f'{_k}_tau_b'] for r in J('R2b_health')['runs'].values() if r.get(f'{_k}_tau_b') is not None]; flat[f'train.r2b.{_k}-tau.range'] = f'{min(_x):.3f}--{max(_x):.3f}'
_PR = J('PROFILE_R')     # error profiles over ReXVal's candidate sources (k_profile2.py)
flat['profile.n_ranked'] = str(_PR['n_ranked']); flat['profile.n_declared'] = str(_PR['counts']['declared'])
flat['profile.B'] = f"{_PR['B']:,}"; flat['profile.clusters'] = str(_PR['n_clusters']); flat['profile.jun.rank'] = str(_PR['headline_rank'])
for _k, _x in _PR['systems'].items():
    flat[f'profile.{_k}.r'] = f"{_x['r']:.3f}"; flat[f'profile.{_k}.ci'] = ci3(_x['ci95']); flat[f'profile.{_k}.rank'] = str(_PR['rank_r'][_k])
_m = lambda prof, c: math.fsum(r[c] for r in prof) / len(prof)   # exact sum: the same result on every Python (3.12 changed float sum())
for _c in range(6):
    flat[f'profile.human.cat{_c + 1}'] = f"{_m(_PR['human']['profile'], _c):.2f}"; flat[f'profile.jun.cat{_c + 1}'] = f"{_m(_PR['systems']['jun']['profile'], _c):.2f}"
_QL = Q('radevalx_examples_v2')   # the RadEvalX pair of Figure 4(b): the eligible pair on which JUN is farthest from the radiologists (k_qual3.py, role worst)
flat['qual.n_eligible'] = str(_QL['n_eligible']); flat['qual.n_pairs'] = str(_QL['n_pairs'])
flat['qual.n_jun_best'] = str(_QL['n_jun_best']); flat['qual.n_jun_best_exact'] = str(_QL['n_jun_best_exact'])
_g = lambda v: f"{v:.2f}".rstrip('0').rstrip('.') if abs(v - round(v)) > 1e-9 else str(int(round(v)))
for _ex in _QL['examples']:
    if _ex['role'] != 'worst': continue
    _r, _s = _ex['role'], _ex['systems']
    flat[f'qual.{_r}.y'] = _g(_ex['radiologists']['y_total']); flat[f'qual.{_r}.d'] = _g(_ex['d'])
    flat[f'qual.{_r}.words_ref'] = str(_ex['words'][0]); flat[f'qual.{_r}.words_cand'] = str(_ex['words'][1])
    for _c, _nm in enumerate(_ex['radiologists']['categories']):
        flat[f'qual.{_r}.rad.cat{_c + 1}'] = str(_ex['radiologists']['total_by_category'][_c])
    flat[f'qual.{_r}.jun.T'] = _g(_s['jun']['T']); flat[f'qual.{_r}.jun.L'] = _g(_s['jun']['L'])
    for _k, _x in _s.items(): flat[f'qual.{_r}.{_k}.score'] = _g(float(_x['score']))
_UH = Q('unique_hits_v2')              # unique hits on pairs a whole number can match (k_qual6.py)
_UA = Q('unique_hits')                 # unique hits on all eligible pairs (k_qual4.py)
for _set, _v in _UH['sets'].items():
    flat[f'qual.uniq.{_set}.n_eligible'] = str(_v['n_eligible']); flat[f'qual.uniq.{_set}.n_reachable'] = str(_v['n_reachable'])
    for _s, _n in _v['unique_hits'].items(): flat[f'qual.uniq.{_set}.{_s}'] = str(_n)
for _set, _v in _UA['sets'].items():
    for _s, _n in _v['unique_hits'].items(): flat[f'qual.uniq_all.{_set}.{_s}'] = str(_n)
_RE = J('REEVALMED_results')     # ReEvalMed, post hoc and descriptive (p_reevalmed_score.py --readout)
_RP = J('REEVALMED_prep')        # its label-free preparation and exposure check (p_reevalmed_prep.py)
_RS, _rk = _RE['systems'], _RE['rank_all']; flat['reevalmed.n_systems'] = str(len(_RS)); flat['reevalmed.B'] = f"{_RE['B']:,}"
flat['reevalmed.n_pairs'] = str(_RP['manifest']['pairs']); flat['reevalmed.n_main'] = str(_RE['n_main']); flat['reevalmed.n_cal'] = str(_RE['n_calibration'])
flat['reevalmed.n_sig'] = str(_RE['n_significant']); flat['reevalmed.n_insig'] = str(_RE['n_main'] - _RE['n_significant']); flat['reevalmed.n_clean'] = str(_RE['n_clean'])
flat['reevalmed.n_passages'] = str(_RP['manifest']['gt_passages']); flat['reevalmed.n_passages_exposed'] = str(_RP['exposure']['gt_exposed'])
flat['reevalmed.n_pairs_exposed'] = str(_RP['manifest']['pairs'] - _RP['exposure']['pairs_on_clean_gt'])
flat['reevalmed.n_aspects'] = str(len(_RS['jun']['aspect'])); flat['reevalmed.n_etypes'] = str(len(_RS['jun']['error_type']))   # error-type labels (incl. the mixed-error label)
for _k, _x in _RS.items():
    _c = _x['calibration']
    flat[f'reevalmed.{_k}.auroc'] = f3(_x['all']['auroc']); flat[f'reevalmed.{_k}.ci'] = ci3(_x['all']['ci95']); flat[f'reevalmed.{_k}.rank'] = str(_rk[_k])
    flat[f'reevalmed.{_k}.clean'] = f3(_x['clean']['auroc']); flat[f'reevalmed.{_k}.clean_ci'] = ci3(_x['clean']['ci95']); flat[f'reevalmed.{_k}.cov'] = f3(_x['coverage'])
    flat[f'reevalmed.{_k}.mean_sig'] = f3(_x['mean_sig']); flat[f'reevalmed.{_k}.mean_insig'] = f3(_x['mean_insig'])
    flat[f'reevalmed.{_k}.cal_tau'] = f3(_c['tau_b']); flat[f'reevalmed.{_k}.cal_steps'] = str(_c['steps_up'])
    for _gi, _v in enumerate(_c['group_means']): flat[f'reevalmed.{_k}.cal_g{_gi}'] = f3(_v)
    for _ms in ('disc', 'rob'):
        if _ms in _x: flat[f'reevalmed.{_k}.{_ms}'] = f3(_x[_ms]['mean']); flat[f'reevalmed.{_k}.{_ms}_ci'] = ci3(_x[_ms]['ci95'])
    for _ms, _d in (('aspect', _x['aspect']), ('etype', _x['error_type'])):
        _v = sorted(v for v in _d.values() if v is not None)
        if _v:
            flat[f'reevalmed.{_k}.{_ms}_min'] = f3(_v[0]); flat[f'reevalmed.{_k}.{_ms}_max'] = f3(_v[-1])
            flat[f'reevalmed.{_k}.{_ms}_median'] = f3((_v[(len(_v) - 1) // 2] + _v[len(_v) // 2]) / 2)
_up = [s for s in _RS if _rk[s] < _rk['jun']]; _rc = sorted(_RS, key=lambda s: -_RS[s]['clean']['auroc']); _txt = [s for s in _RS if _RS[s]['group'] == 'C_text']
flat['reevalmed.above_jun.n_llm'] = str(sum(_RS[s]['group'] == 'C_LLM' for s in _up)); flat['reevalmed.above_jun.n_llm_models'] = str(len({s.split('_')[0] for s in _up if _RS[s]['group'] == 'C_LLM'}))
flat['reevalmed.jun.clean_rank'] = str(_rc.index('jun') + 1); flat['reevalmed.clean_max_shift'] = f3(max(abs(x['clean']['auroc'] - x['all']['auroc']) for x in _RS.values()))
flat['reevalmed.cov_min'] = f3(min(x['coverage'] for x in _RS.values())); flat['reevalmed.sim.n'] = str(sum(bool(x['similarity']) for x in _RS.values()))
flat['reevalmed.text.n'] = str(len(_txt)); flat['reevalmed.text.n_below_half'] = str(sum(_RS[s]['all']['auroc'] < 0.5 for s in _txt))
flat['reevalmed.text.n_neg_tau'] = str(sum((_RS[s]['calibration']['tau_b'] or 0) < 0 for s in _txt))
flat['reevalmed.cal.n_steps3'] = str(sum(x['calibration']['steps_up'] == 3 for x in _RS.values())); flat['reevalmed.cal.n_steps4'] = str(sum(x['calibration']['steps_up'] == 4 for x in _RS.values()))
flat['reevalmed.cal.n_top_drop'] = str(sum(x['calibration']['group_means'][4] < x['calibration']['group_means'][3] for x in _RS.values() if None not in x['calibration']['group_means'][3:5]))
flat['reevalmed.jun.cal_n_higher'] = str(sum((x['calibration']['tau_b'] or -2) > _RS['jun']['calibration']['tau_b'] for x in _RS.values()))
flat['reevalmed.sim.n_rob_gt_disc'] = str(sum(x['rob']['mean'] > x['disc']['mean'] for x in _RS.values() if 'rob' in x))
flat['reevalmed.text.n_disc_gt_rob'] = str(sum(_RS[s]['disc']['mean'] > _RS[s]['rob']['mean'] for s in _txt if 'disc' in _RS[s]))
flat['reevalmed.sent.n'] = str(_RP['sentences']['sentences']); flat['reevalmed.sent.absent'] = str(_RP['sentences']['absent'])
flat['reevalmed.sent.rare'] = str(_RP['sentences']['rare_1to4']); flat['reevalmed.sent.boiler'] = str(_RP['sentences']['boilerplate_5plus'])
flat['reevalmed.me_unique'] = str(_RP['manifest']['me_unique']); flat['reevalmed.me_in_pool'] = str(_RP['jun_data']['me_in_pool_units']); flat['reevalmed.me_in_rows'] = str(_RP['jun_data']['me_in_training_rows'])   # distinct rewrites equal to a pool unit text / a training-row text
# ---- CC3: item-level checks of the frozen JUN and its comparators (post freeze, descriptive). Fixed counts from the CC3 inputs (they exist before the readout); readout values from e_battery2.py --readout
# (CC3_battery.json) and k_repair_score2.py --readout (CC3_repair.json), b3 rows only (missing output = no_error). Battery keys
# cc3.<b>.<system>.<m> pool the operators (det: errors, spec: nulls, exact: errors, mae: all pairs, type/loc: typed operators);
# cc3.<b>.<op>.<system>.<m> per operator; '.sub.' marks the subsample scope (CRIMSON has only that scope).
_c3D = CC3
_c3V, _c3RB, _c3IF = J('CC3_views'), J('CC3_repair_build'), J('CC3_iu_filter')
flat['cc3.n_systems'] = str(_c3D['n_systems']); flat['cc3.n_left_out'] = str(len(_c3D['left_out']))
flat['cc3.pairs'] = f"{_c3V['pairs']:,}"; flat['cc3.pairs_sub'] = f"{sum(x['sub'] for x in _c3V['sets'].values()):,}"
flat['cc3.sub.n'] = f"{_c3V['sub_n']:,}"; flat['cc3.seed'] = str(_c3V['seed'])
flat['cc3.sub.repair_originals'] = f"{_c3V['sub_quotas']['repair_mdev']['originals']:,}"
_c3B = {'mimic': 'bat_mimic', 'iu': 'bat_iu', 'device': 'bat_device'}
_c3OP = {'E1_delete': 'e1', 'E2_insert': 'e2', 'E3_neg_to_pos': 'e3', 'E4_pos_to_neg': 'e4', 'E5_laterality': 'e5', 'E6_severity': 'e6',
         'E7_measurement': 'e7', 'E8_temporal': 'e8', 'C2_compound': 'c2', 'C3_compound': 'c3', 'N1_identity': 'n1', 'N2_reorder': 'n2',
         'N3_format': 'n3', 'N4_synonym': 'n4', 'N5_benign_add': 'n5', 'D1_devpos': 'd1', 'D0_devpos_null': 'd0'}
_c3null = lambda o: o.startswith('N') or o == 'D0_devpos_null'
for _c3b, _c3s in _c3B.items():
    _c3v = _c3V['sets'][_c3s]
    flat[f'cc3.{_c3b}.pairs'] = f"{_c3v['pairs']:,}"; flat[f'cc3.{_c3b}.clusters'] = f"{_c3v['clusters']:,}"   # patients / reports / studies
    flat[f'cc3.{_c3b}.error_pairs'] = f"{sum(n for o, n in _c3v['ops'].items() if not _c3null(o)):,}"
    flat[f'cc3.{_c3b}.null_pairs'] = f"{sum(n for o, n in _c3v['ops'].items() if _c3null(o)):,}"
    for _c3o, _c3n in _c3v['ops'].items(): flat[f'cc3.{_c3b}.{_c3OP[_c3o]}.n'] = f"{_c3n:,}"
flat['cc3.mimic.refs'] = f"{_c3V['sets']['bat_mimic']['ops']['N1_identity']:,}"     # one identity pair (N1) per reference
flat['cc3.iu.pairs_in'] = f"{_c3IF['pairs_in']:,}"; flat['cc3.iu.pairs_removed'] = f"{_c3IF['pairs_removed']:,}"
flat['cc3.iu.refs_in'] = f"{_c3IF['references_in']:,}"; flat['cc3.iu.refs_removed'] = f"{_c3IF['references_removed']:,}"
flat['cc3.iu.refs'] = f"{_c3IF['references_kept']:,}"
flat['cc3.iu.id_n'] = str(_c3IF['id_check']['report_ids']); flat['cc3.iu.id_agree'] = str(_c3IF['id_check']['findings_agree'])
flat['cc3.iu.id_jaccard'] = f"{_c3IF['id_check']['thresholds']['jaccard']:g}"
flat['cc3.sub.repair_pairs'] = f"{_c3V['sub_quotas']['repair_mdev']['pairs']:,}"
_c3k = _c3RB['counts']
flat['cc3.repair.originals'] = f"{_c3RB['originals']:,}"; flat['cc3.repair.originals_available'] = f"{_c3RB['originals_available']:,}"
flat['cc3.repair.refs'] = f"{_c3RB['references']:,}"; flat['cc3.repair.repairs'] = f"{_c3k['repair']:,}"
flat['cc3.repair.clean'] = f"{_c3k['repair_clean']:,}"; flat['cc3.repair.strict'] = f"{_c3k['repair_clean_strict']:,}"
flat['cc3.repair.merged'] = f"{_c3k['repair_merged']:,}"; flat['cc3.repair.controls'] = f"{_c3k['control']:,}"
flat['cc3.repair.error_items'] = f"{_c3k['error_items']:,}"; flat['cc3.repair.empty'] = f"{_c3k['empty_after_repair']:,}"
if _opt('CC3_battery', 'cc3.* of the edited reports'):
    _c3CB = J('CC3_battery')
    _c3g = lambda c, m: None if not c or not c.get('b3') else c['b3'].get(m)
    for _c3b, _c3s in _c3B.items():
        for _c3y, _c3x in _c3CB['batteries'][_c3s]['systems'].items():
            for _c3sc, _c3x2 in _c3x.items():
                _c3pre = f'cc3.{_c3b}.' + ('sub.' if _c3sc == 'sub' else '')
                for _c3m, _c3grp in (('det', 'errors'), ('spec', 'nulls'), ('exact', 'errors'), ('mae', 'all'), ('type', 'typed'), ('loc', 'typed')):
                    flat[f'{_c3pre}{_c3y}.{_c3m}'] = f3(_c3g(_c3x2['pooled'].get(_c3grp), _c3m))
                for _c3o, _c3cell in _c3x2['ops'].items():
                    for _c3m in ('det', 'spec', 'exact', 'type', 'loc'): flat[f'{_c3pre}{_c3OP[_c3o]}.{_c3y}.{_c3m}'] = f3(_c3g(_c3cell, _c3m))
    for _c3y, _c3x in _c3CB['systems'].items(): flat[f'cc3.bat.{_c3y}.cov'] = f3(_c3x['scored'])
    flat['cc3.bat.cov_min'] = f3(min(x['scored'] for x in _c3CB['systems'].values()))
    flat['cc3.bat.n_missing'] = str(len(_c3CB['missing_systems'])); flat['cc3.bat.n_incomplete'] = str(len(_c3CB['incomplete_systems']))
    flat['cc3.bat.n_mixed'] = str(len(_c3CB['mixed_hardware_systems']))
if _opt('CC3_repair', 'cc3.repair.* of the evaluators'):
    _c3CR = J('CC3_repair')
    _c3e = lambda g, m: None if not g or not g.get(m) else g[m]['est']
    _c3i = lambda g, m: None if not g or not g.get(m) else ci3(g[m]['ci95'])
    flat['cc3.repair.B'] = f"{_c3CR['B']:,}"
    for _c3y, _c3x in _c3CR['results'].items():
        for _c3sc, _c3x2 in _c3x.items():
            _c3r = _c3x2.get('b3')
            if not _c3r: continue
            _c3pre = 'cc3.repair.' + ('sub.' if _c3sc == 'sub' else '') + _c3y
            for _c3m, _c3grp, _c3stat in (('lower', 'repair_clean', 'share_lower'), ('change', 'repair_clean', 'mean_change'),
                                          ('all_lower', 'repair', 'share_lower'), ('strict_lower', 'repair_clean_strict', 'share_lower'),
                                          ('same', 'control', 'share_unchanged'), ('ctl_change', 'control', 'mean_change')):
                flat[f'{_c3pre}.{_c3m}'] = f3(_c3e(_c3r[_c3grp], _c3stat)); flat[f'{_c3pre}.{_c3m}_ci'] = _c3i(_c3r[_c3grp], _c3stat)
            for _c3t, _c3z in _c3r['by_status_clean'].items():
                flat[f'{_c3pre}.st.{_c3t.lower()}.n'] = f"{_c3z['n']:,}"; flat[f'{_c3pre}.st.{_c3t.lower()}.lower'] = f3(_c3z['share_lower'])
    flat['cc3.repair.jun_trace.exact_item'] = f3(((((_c3CR['results'].get('jun_trace') or {}).get('full') or {}).get('b3') or {}).get('repair_clean') or {}).get('share_exact_item_removed'))
    flat['cc3.repair.seed'] = str(_c3CR['seed'])   # the bootstrap seed of the repair readout
    for _c3y, _c3x in _c3CR['systems'].items(): flat[f'cc3.repair.{_c3y}.cov'] = f3(_c3x['scored'])
    flat['cc3.repair.cov_min'] = f3(min(x['scored'] for x in _c3CR['systems'].values()))
    for _c3sc in ('full', 'sub'):
        for _c3m in ('repairs', 'repairs_clean', 'repairs_clean_strict', 'controls', 'originals', 'references'):
            flat[f'cc3.repair.sets.{_c3sc}.{_c3m}'] = f"{_c3CR['sets'][_c3sc][_c3m]:,}"
out['flat'] = {k: v for k, v in flat.items() if v is not None}
os.makedirs(OUT_DIR, exist_ok=True)
json.dump(out, open(f'{OUT_DIR}/PAPER_VALUES_JUN2R.json', 'w'), indent=1, sort_keys=True)
# ---- digest for writers
L = ['# JUN2 manuscript values (generated by ' + ME + ' from aggregate results; round once)', '',
     f"Readout {TAG} (x_test.py). Bootstrap B {E['B']}, seed {E['seed']}, "
     'clusters = references; paired differences on shared draws; one-sided p_sup; NI margin 0.03.', '',
     '## Main comparison: pooled Kendall tau-b [95% CI] vs primary targets (ReXVal: six-reader mean total errors; RadEvalX: consensus total errors; '
     'RadEval Expert: clinically significant errors), and the mean over the three sets; d = JUN minus system on the mean [95% CI], p_sup', '',
     '| system | group | params | ReXVal | RadEvalX | RadEval Expert | mean | d (JUN - system), mean | p_sup |', '|---|---|---|---|---|---|---|---|---|']
order = sorted(main, key=lambda c: -(float(main[c]['mean']['tau']) if main[c]['mean']['tau'] else -9))
for c in order:
    r = main[c]; g = r['group']
    if g in ('ablation',) or c.startswith(('rej_', 'w025_', 'jun_combo')): continue
    cell = lambda s: f"{r['sets'][s]['tau']} {r['sets'][s]['ci']}" if r['sets'][s] else '-'
    L.append(f"| {r['name']} (`{c}`) | {g} | {r['params'] or ''} | {cell('rexval200')} | {cell('radevalx100')} | {cell('expert624')} | {r['mean']['tau']} {r['mean']['ci']} | {r['mean']['d'] or ''} {r['mean']['dci'] or ''} | {r['mean']['p_sup'] or ''} |")
L += ['', '## Aggregates (seed combinations and the options that JUN does not use; estimate [CI], d = JUN minus aggregate, spread over members)', '']
for a, v in out['aggregates'].items():
    L.append(f"- `{a}`: " + '; '.join(f"{SET_NAME[s]} {v[s]['tau']} {v[s]['ci']} d {v[s]['d']} {v[s]['dci']} members {v[s]['members']} spread {v[s]['spread']}" for s in SETS))
L += ['', '## Graphical Holm (familywise alpha 0.05; primaries on the mean over the three sets, H5 on ReXVal; children per set)', '', '| hypothesis | estimate | p | local level | rejected | binding member |', '|---|---|---|---|---|---|']
for n, x in out['holm'].items(): L.append(f"| {n} | {x['est']} | {x['p']} | {x['level']} | {'yes' if x['rejected'] else 'no'} | {x['binding'] or ''} |")
L += ['', '## Non-inferiority (margin 0.03): estimate, one-sided 95% lower bound, smallest margin at which NI holds', '']
for n, x in out['ni'].items(): L.append(f"- {n}: est {x['est']}, lb95 {x['lb95']}, smallest margin {x['smallest_margin']}, CI {x['ci']}, p {x['p']}")
L += ['', '## Superiority members (mean over sets)', ''] + [f"- {n}: est {x['est']} CI {x['ci']} p {x['p']}" for n, x in out['sup_members'].items()]
L += ['', '## Leave one reader out (ReXVal, H5): JUN vs the held-out radiologist, both against the mean of the other five', '']
for n, x in out['loo5'].items(): L.append(f"- {n}: JUN {x['jun']} {x['jun_ci']}, radiologist {x['radiologist']} {x['radiologist_ci']}, diff {x['diff']} {x['diff_ci']}, p_sup {x['p_sup']}")
L += ['', '## Secondary benchmarks (descriptive; estimates with 95% CIs; no test; outside the family)', '']
for s, v in b2.items():
    if s in ('rateeval_t1', 'rateeval_t2', 'refisco_v0'):
        for tg, d in v.items():
            top = sorted(((float(x['tau']), c) for c, x in d.items() if x['tau'] and not c.startswith(('rej_', 'w025_', 'jun_combo'))), reverse=True)
            L.append(f"- {s} / {tg}: JUN {d['jun']['tau']} {d['jun']['ci']}; top 6: " + ', '.join(f"{NAME.get(c, c)} {t:.3f}" for t, c in top[:6]))
    elif s == 'radpref':
        top = sorted(((float(x['tau']), c) for c, x in v['systems'].items() if x['tau'] and not c.startswith(('rej_', 'w025_', 'jun_combo'))), reverse=True)
        j = v['systems']['jun']; L.append(f"- radpref ({v['cases']} cases): JUN tau {j['tau']} {j['tau_ci']}, r {j['r']} {j['r_ci']}; top 6 by tau: " + ', '.join(f"{NAME.get(c, c)} {t:.3f}" for t, c in top[:6]))
    else:
        top = sorted(((x['passes'], c) for c, x in v['systems'].items() if x['passes'] is not None and not c.startswith(('rej_', 'w025_', 'jun_combo'))), reverse=True)
        j = v['systems']['jun']; L.append(f"- radjudge: JUN {j['passes']}/{j['n']} {j['ci']}; top 6: " + ', '.join(f"{NAME.get(c, c)} {p}" for p, c in top[:6]))
L += ['', '## Within-reference tau (JUN; full lists in the JSON)', ''] + [f"- {SET_NAME[s]}: {out['within'][s]['jun']['tau']} {out['within'][s]['jun']['ci']}" for s in SETS if 'jun' in out['within'][s]] + [f'- {SET_NAME[s]}: not defined (one candidate per reference)' for s in SETS if 'jun' not in out['within'][s]]
L += ['', '## Significant-error readouts vs y_sig (secondary; JUN sig readout)', ''] + [f"- {SET_NAME[s]}: jun_sig {out['sig'][s].get('jun_sig', {}).get('tau')} {out['sig'][s].get('jun_sig', {}).get('ci')}" for s in SETS]
L += ['', '## Explanations (adapter agreement, Proposition 3.1; per-category tau in the JSON flat keys r6.cat.*)', ''] + [f"- {SET_NAME[s]}: " + ', '.join(f'{k}={flat.get(chr(114)+"6.adapt."+s+"."+k)}' for k in ('list_parsed', 'proposition1_violations', 'agree_mean', 'agree_vs_rank_error_tau')) for s in SETS]
L += ['', '## MDEV selection', '', '```', json.dumps({'selected': SEL['selected'], 'inputs': SEL['inputs']}, indent=1)[:3000], '```']
open(f'{OUT_DIR}/PAPER_VALUES_JUN2R.md', 'w').write('\n'.join(L) + '\n')
print('main rows', len(main), 'aggregates', len(out['aggregates']), 'holm', len(out['holm']), 'flat keys', len(out['flat']))

