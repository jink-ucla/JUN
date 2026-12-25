#!/usr/bin/env python3
"""The frozen JUN's full output on the fictional demo pairs of $JUN_WORK/qual/JUN2_demo (or on your own pairs), for
Figure 1 and Tables 2 and 3 of the article: per pair the numbered sentences, the trace adapter's lines, the trace items
with their policy weights, the list adapter's discrepancies, T, L, S = w T + (1 - w) L, the adapter agreement and the
reconciled list (Algorithm 1), computed exactly as the readout computes them, with the libraries e_eval wraps (jun2lib,
gen_parse, reconcile). Policy and w: --policy / --w (default P1 and 0.5, the values of the article), or those of the headline
system of --spec. This script PRINTS REPORT TEXT: use it on fictional pairs or on pairs whose text you
may display; never on restricted (e.g. MIMIC-CXR) text where a console or log may be seen by others. In strict mode
(JUN_STRICT=1) it refuses any input outside qual/JUN2_demo.
  show_frozen_demo.py [--jl2-manifest qual/JUN2_demo/demo_jl2.jsonl] [--enum-manifest qual/JUN2_demo/demo_enum.jsonl]
                      [--trace-raw qual/JUN2_demo/rt2_s1702.demo_jl2.jsonl] [--list-raw qual/JUN2_demo/rl1_s1703.demo_enum.jsonl]
                      [--policy P1 --w 0.5 | --spec configs/spec_w05.json] [--json OUT.json]
  (defaults under $JUN_WORK; --enum-manifest, when it exists, must hold the same pairs as --jl2-manifest; --json is
  written with mode 600, since it holds the sentences and the raw outputs)"""
import os, sys, re, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import jun2lib as J, gen_parse as SP, reconcile as RC  # noqa: E402


def read_raw(p): return {r['pair_uid']: r.get('gens') or [] for r in map(json.loads, open(p))}
def first_text(g): return (g[0].get('text') or '') if g else None
D = f'{WORK}/qual/JUN2_demo'
ap = argparse.ArgumentParser()
ap.add_argument('--jl2-manifest', default=f'{D}/demo_jl2.jsonl'); ap.add_argument('--enum-manifest', default=f'{D}/demo_enum.jsonl')
ap.add_argument('--trace-raw', '--trace', dest='trace', default=f'{D}/rt2_s1702.demo_jl2.jsonl')
ap.add_argument('--list-raw', '--list', dest='list', default=f'{D}/rl1_s1703.demo_enum.jsonl')
ap.add_argument('--policy', default='P1'); ap.add_argument('--w', type=float, default=0.5)
ap.add_argument('--spec', help='take policy and w from the headline system of this settings file (e.g. configs/spec_w05.json)')
ap.add_argument('--json', default=None)
a = ap.parse_args()
if _paths.STRICT:
    for p in (a.jl2_manifest, a.trace, a.list):
        if not os.path.realpath(p).startswith(os.path.realpath(D) + os.sep): sys.exit('show_frozen_demo: JUN_STRICT=1: inputs must be in qual/JUN2_demo (fictional pairs only)')
if a.spec:
    spec = json.load(open(a.spec)); hd = spec['systems'][spec['headline']]
    pol, _, w = hd['option'].partition(':'); w = float(w)
else: pol, w = a.policy, float(a.w)
assert pol in J.POLICIES and 0 <= w <= 1
man = {r['pair_uid']: r for r in map(json.loads, open(a.jl2_manifest))}
if os.path.exists(a.enum_manifest) and {json.loads(l)['pair_uid'] for l in open(a.enum_manifest) if l.strip()} != set(man):
    sys.exit('show_frozen_demo: the ENUM manifest holds other pairs than the JL2 manifest')
tr, ls = read_raw(a.trace), read_raw(a.list)
out = {'policy': pol, 'w': w, 'pairs': {}}
for k, m in man.items():
    u = m['jun_input']; rs, cs = re.findall(r'^\[R\d+\] (.*)$', u, re.M), re.findall(r'^\[C\d+\] (.*)$', u, re.M)
    ns = (m.get('n_ref_sent') or len(rs), m.get('n_cand_sent') or len(cs))
    t0 = first_text(tr.get(k)); its = J.parse_output(SP.clean(t0), *ns)[0] if t0 is not None else []; its = its or []
    T = float(J.score(its, pol)[0]) if its else 0.0; ws = J.item_weights(its, pol)
    tt = first_text(ls.get(k)); o = SP._first_json(SP.clean(tt)) if tt is not None else None
    ds = [x for x in o['discrepancies'] if isinstance(x, dict)] if isinstance(o, dict) and isinstance(o.get('discrepancies'), list) else None
    if ds is None: dsc, S = None, T
    else: dsc, S = [dict(x, category=SP._cat(x.get('category'))) for x in ds], w * T + (1.0 - w) * float(len(ds))
    rows, sm = RC.reconcile(its, ws, dsc, rs, cs, w)
    print('=' * 110); print(f'PAIR {k}   policy {pol}, w = {w}'); print(u)
    print('\n--- trace adapter (raw greedy output)'); print(t0 or '(none)')
    print('\n--- trace items: side, sentence, finding, polarity, attributes, status, link -> weight')
    for it, wt in zip(its, ws):
        print(f"  {it['side']}{it['sent']} | {it['finding']} | {it['polarity']} | {it.get('attrs') or '-'} | {it['status']}"
              f"{(' C' + str(it['link'])) if it.get('link') else ''}  -> {wt}")
    print(f'  T = {T}')
    print('\n--- list adapter (raw greedy output)'); print(tt or '(none)')
    print(f"\n  L = {len(ds) if ds is not None else 'unparsed'}   S = {S}   agreement A = {sm.get('agreed_share')}   reconciled sum = {sm.get('score')}")
    print('\n--- reconciled list (Algorithm 1)')
    for r in rows: print('  ', json.dumps({kk: r[kk] for kk in r if kk in ('kind', 'contrib', 'trace', 'list', 'status', 'category', 'text', 'what', 'where')}))
    out['pairs'][k] = {'rs': rs, 'cs': cs, 'items': [dict(it, weight=wt) for it, wt in zip(its, ws)], 'T': T, 'list': ds, 'L': len(ds) if ds is not None else None,
                       'S': S, 'summary': sm, 'rows': rows, 'trace_text': t0, 'list_text': tt}
if a.json:                                  # holds the report sentences and the raw adapter outputs: owner-only (mode 600)
    os.umask(0o077)
    with open(a.json, 'w') as h: json.dump(out, h, indent=1, default=str)
    os.chmod(a.json, 0o600)
