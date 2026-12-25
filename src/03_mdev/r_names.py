#!/usr/bin/env python3
"""JUN2 canonical names (stdlib only, no I/O). The MDEV judge readings and their raw files, the targets
r_targets.py writes into rmdev_items.jsonl, and the panels r_select.py reads from it. r_targets.py and r_select.py import
this module (k_mdev_card.py may).
Readings: frozen system_enum_v1 + prompt_enum_v1 (ENUM: number of parsed discrepancies) or prompt_direct_v1 (DIRECT: first
integer), greedy, membership fixed before any reading. The panel is Gemma 4 31B-it and Qwen3-32B, each with both prompts; the blind judge gpt-oss-120b (reasoning effort low, raw-file stem "gptoss") is NOT in y_panel: its
DIRECT reading joins y_noenum and its two readings form the blind-only panel y_blind.
  reading  model   prompt   raw files in private/JUN2/mdev/raw (main pairs + K judge sample)   extension pairs      
  g31e     g31     ENUM     g31.enum.s0.jsonl, g31.enum.s1.jsonl                              g31.enum.x.s0.jsonl, ...
  g31d     g31     DIRECT   g31.direct.s0.jsonl, g31.direct.s1.jsonl                          g31.direct.x.s0.jsonl, ...
  q32e     q32     ENUM     q32.enum.jsonl                                                    q32.enum.x.jsonl
  q32d     q32     DIRECT   q32.direct.jsonl                                                  q32.direct.x.jsonl
  goe      gptoss  ENUM     gptoss.enum.jsonl                                                 gptoss.enum.x.jsonl
  god      gptoss  DIRECT   gptoss.direct.jsonl                                               gptoss.direct.x.jsonl
  q27e1    q27     ENUM     q27.enum.run1.jsonl (list teacher, run 1)                          q27.enum.run1.x.jsonl
  q27e2    q27     ENUM     q27.enum.run2.jsonl (run 2, reversed order)                        q27.enum.run2.x.jsonl
  q4bd     q4b     DIRECT   q4b.direct.jsonl (untuned 4B, expected count from first-token logprobs)  q4b.direct.x.jsonl
  q4be     q4b     ENUM     q4b.enum.jsonl                                                    q4b.enum.x.jsonl
Targets (per pair: the mean of the admitted member readings that parsed; defined when at least min(MIN_PARSED, members)
parsed):
  y_panel        g31e g31d q32e q32d          3   decisive for D1, D2, D6
  y_noenum       g31d q32d god (+ extra)      2   decisive for D3, D4, D5 (extra: r_targets --noenum-extra, e.g. J6)
  y_enum_only    g31e q32e                    2   ENUM-only panel
  y_gemma        g31e g31d                    2   Gemma-only panel
  y_qwen32       q32e q32d                    2   Qwen3-32B-only panel
  y_blind        goe god                      2   blind-only panel; the only base panel that may be undefined (a blind
                                                  judge that fails admission is dropped and the drop disclosed)
  y_enum         q27e1 q27e2                  1   list teacher; a panel on the trace alone for D1 and D2
  y_oracle_<v>_<P>  27B atomiser + atoms.align with aligner v and policy P; trace teacher; a panel on the list alone for D4
                 v0 = aligner v1 + norestate (T0), v1 = aligner v1 (T1), v2 = devpos+meas+multi+family2 (T2x); P1, P6, P8
  y_lomo_gemma, y_lomo_qwen32  the panel without that model's readings, 3 (per-member targets; the blind
                 judge is outside y_panel, so own_free('blind') is y_panel itself)
  y_panel_z      mean of per-reading z-scores of the panel readings, 3 (sensitivity, reported only)
  y_panel_sig    significant items of g31e and q32e, 2 (descriptive)
Item rows also carry pair_uid, dataset (rmdev_imp | rmdev_fnd | rmdev_lc), cluster (the reference), part (main | ext),
third, metric, n_panel and r (every reading's value). Only SELECTION_TARGETS are targets for r_select.py; third, n_panel
and the rest are not."""
import re

VIEWS = ('rmdev_imp', 'rmdev_fnd', 'rmdev_lc')
# ------------------------------------------------------------------------------------------------ readings
MODEL = {'g31': 'gemma', 'q32': 'qwen32', 'gptoss': 'blind'}      # judge model code -> name used in the target names
HARMONY_MODELS = ('gptoss',)                                       # judges whose raw text is gpt-oss harmony output
READINGS = {                                                       # name: (model code, kind, raw files of the main pairs)
    'g31e': ('g31', 'enum', ('g31.enum.s0.jsonl', 'g31.enum.s1.jsonl')),
    'g31d': ('g31', 'direct', ('g31.direct.s0.jsonl', 'g31.direct.s1.jsonl')),
    'q32e': ('q32', 'enum', ('q32.enum.jsonl',)),
    'q32d': ('q32', 'direct', ('q32.direct.jsonl',)),
    'goe': ('gptoss', 'enum', ('gptoss.enum.jsonl',)),
    'god': ('gptoss', 'direct', ('gptoss.direct.jsonl',)),
    'q27e1': ('q27', 'enum', ('q27.enum.run1.jsonl',)),
    'q27e2': ('q27', 'enum', ('q27.enum.run2.jsonl',)),
    'q4bd': ('q4b', 'direct_ev', ('q4b.direct.jsonl',)),
    'q4be': ('q4b', 'enum', ('q4b.enum.jsonl',)),
}
PANEL = ('g31e', 'g31d', 'q32e', 'q32d')                          # y_panel (without the blind judge)
BLIND = ('goe', 'god')                                             # the blind judge: y_blind; its DIRECT reading in y_noenum
TEACHER = ('q27e1', 'q27e2')                                       # y_enum
BASE = ('q4bd', 'q4be')                                            # untuned 4B: variance-only check, M of delta_NI


def ext_file(f):
    """Raw file of the extension pairs (judge_mdevx_pairs.jsonl): '.x' before the shard suffix or '.jsonl'."""
    m = re.fullmatch(r'(.+?)((?:\.s\d+)?\.jsonl)', f)
    if not m: raise ValueError(f'not a raw-file name: {f}')
    return f'{m.group(1)}.x{m.group(2)}'


def raw_files(reading, ext=False):
    fs = READINGS[reading][2]
    return tuple(ext_file(f) for f in fs) if ext else fs


# ------------------------------------------------------------------------------------------------ targets
Y_PANEL, Y_NOENUM, Y_ENUM_ONLY, Y_ENUM = 'y_panel', 'y_noenum', 'y_enum_only', 'y_enum'
Y_MODEL = {m: f'y_{n}' for m, n in MODEL.items()}                  # g31 -> y_gemma, q32 -> y_qwen32, gptoss -> y_blind
BASE_PANELS = (Y_PANEL, Y_NOENUM, Y_ENUM_ONLY, 'y_gemma', 'y_qwen32', 'y_blind')     # the selection rule's base panels P_k, in its order
A3_LABEL = {'y_panel': 'Y_panel', 'y_noenum': 'Y_noENUM', 'y_enum_only': 'ENUM-only', 'y_gemma': 'Gemma-only',
            'y_qwen32': 'Qwen3-32B-only', 'y_blind': 'blind-only'}
OPTIONAL_PANELS = ('y_blind',)                                     # the only base panel allowed to be undefined
DECISIVE = {'D1': Y_PANEL, 'D2': Y_PANEL, 'D3': Y_NOENUM, 'D4': Y_NOENUM, 'D5': Y_NOENUM, 'D6': Y_PANEL}
ALIGNER = {'T0': 'v0', 'T1': 'v1', 'T2x': 'v2'}                   # trace gold -> aligner of its teacher target
ORACLE_FEATURES = {'v0': 'norestate', 'v1': '', 'v2': 'devpos+meas+multi+family2'}   # atoms.set_features spec per aligner
POLICIES = ('P1', 'P6', 'P8')


def oracle(v, policy):
    """y_oracle_<v>_<P>; v may be an aligner (v0, v1, v2) or a trace gold (T0, T1, T2x)."""
    v = ALIGNER.get(v, v)
    if v not in ORACLE_FEATURES or policy not in POLICIES: raise ValueError(f'no oracle target for {v}, {policy}')
    return f'y_oracle_{v}_{policy}'


ORACLE = tuple(oracle(v, p) for v in ORACLE_FEATURES for p in POLICIES)
LOMO = {'gemma': 'y_lomo_gemma', 'qwen32': 'y_lomo_qwen32'}       # leave one panel model out


def own_free(model):
    """The target without a judge model's own readings: y_lomo_<model> for a panel model, y_panel for the blind judge."""
    model = MODEL.get(model, model)
    if model in LOMO: return LOMO[model]
    if model == 'blind': return Y_PANEL
    raise ValueError(f'not a judge model: {model}')


DESCRIPTIVE = ('y_panel_z', 'y_panel_sig')
MIN_PARSED = {Y_PANEL: 3, Y_NOENUM: 2, Y_ENUM_ONLY: 2, 'y_gemma': 2, 'y_qwen32': 2, 'y_blind': 2, 'y_lomo_gemma': 3,
              'y_lomo_qwen32': 3, 'y_panel_z': 3, 'y_panel_sig': 2, Y_ENUM: 1}
SELECTION_TARGETS = frozenset(BASE_PANELS + (Y_ENUM,) + ORACLE)    # what r_select may read from an items row
ALL_TARGETS = frozenset(SELECTION_TARGETS | set(LOMO.values()) | set(DESCRIPTIVE))
ITEM_FIELDS = ('pair_uid', 'dataset', 'cluster', 'part', 'third', 'metric', 'n_panel', 'r')   # non-target fields
