"""The reconciliation identity of Proposition 3.1 on a hand-written, made-up example (synthetic; reads no data).
A trace (JL2 lines, as the trace adapter writes them) and a list (discrepancies, as the list adapter writes them) for two
numbered reference and two numbered candidate sentences: the item contributions of reconcile() sum to
S = w*T + (1-w)*L for w = 0.5 (the paper's value and the default) and for other weights, for any order of the list items;
when the list is missing or does not parse, S = T (Algorithm 1).
Run: python3 tests/test_reconcile.py   (standard library only)"""
import os, sys, json, itertools
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import jun2lib as J, reconcile as RC, gen_parse as SP  # noqa: E402

REF = 'Small left pleural effusion. No pneumothorax.'                 # made-up sentences, written for this test
CAND = 'Large left pleural effusion. Right lower lobe opacity.'
TRACE = '\n'.join(['R1: pleural effusion | present | left, small | SEVERITY C1',
                   'R2: pneumothorax | absent | - | MISSING',
                   'C2: opacity | present | right lower lobe | ADDED'])
LIST = json.dumps({'discrepancies': [
    {'category': 'D', 'candidate_quote': 'Large left pleural effusion', 'reference_quote': 'Small left pleural effusion', 'clinically_significant': True},
    {'category': 'A', 'candidate_quote': 'Right lower lobe opacity', 'reference_quote': '', 'clinically_significant': True},
    {'category': 'B', 'candidate_quote': '', 'reference_quote': 'No pneumothorax', 'clinically_significant': False}], 'total': 3})

text, n_ref, n_cand = J.format_input(REF, CAND)
assert (n_ref, n_cand) == (2, 2), (n_ref, n_cand)
rs, cs = J.segment(REF), J.segment(CAND)
items, stats = J.parse_output(TRACE, n_ref, n_cand)
assert stats == {'lines': 3, 'bad_lines': 0, 'items': 3}, stats
ws = J.item_weights(items, 'P1')
assert ws == [1.0, 0.0, 1.0], ws                                     # P1: an absent-polarity omission is not an error
T = J.score(items, 'P1')[0]
assert T == 2.0, T
o = SP._first_json(SP.clean(LIST))
enum = [dict(x, category=SP._cat(x.get('category'))) for x in o['discrepancies']]
assert SP.enumerate_items(LIST)['n_items'] == 3
L = len(enum)

# the paper's default fusion weight
assert RC.fused_score.__defaults__ == (0.5,) and RC.reconcile.__defaults__ == (0.5,)
for w in (0.5, 0.25, 0.6):
    S = RC.fused_score(T, L, w)
    assert abs(S - (w * T + (1 - w) * L)) < 1e-12
    for perm in itertools.permutations(range(L)):                     # any pairing order gives the same total
        rows, sm = RC.reconcile(items, ws, [enum[i] for i in perm], rs, cs, w)
        assert abs(sum(r['contrib'] for r in rows) - S) < 1e-9, (w, perm, rows)
        assert abs(sm['score'] - S) < 1e-9
    rows, sm = RC.reconcile(items, ws, enum, rs, cs, w)
    kinds = sorted(r['kind'] for r in rows)
    assert kinds == ['both', 'both', 'list'], kinds                   # severity and added finding agree; the list-only omission
    assert sm['n_both'] == 2 and sm['n_list_only'] == 1 and sm['n_trace_only'] == 0
    assert 0.0 <= sm['agreed_share'] <= 1.0

# a list that is missing or does not parse: S = T, every trace error at its full weight
rows, sm = RC.reconcile(items, ws, None, rs, cs)
assert RC.fused_score(T, None) == T and abs(sm['score'] - T) < 1e-12 and sm['agreed_share'] == 1.0
assert sorted(r['contrib'] for r in rows) == [1.0, 1.0]
assert SP.enumerate_items('not a list') is None

# an empty trace and an empty list: S = 0
rows, sm = RC.reconcile([], [], [], rs, cs)
assert rows == [] and sm['score'] == 0 and RC.fused_score(0.0, 0) == 0.0
print('reconcile tests passed')
