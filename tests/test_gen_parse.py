import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from gen_parse import direct_count, enumerate_items, holistic, leading_int, edit_output, oracle_verdict
assert direct_count('<think>count 3 then 4</think>\n2') == 2
assert direct_count('Total errors: 0') == 0
assert direct_count('no number here') is None
assert direct_count('1.5 cm nodule... 3') == 3
assert direct_count('2.') == 2 and direct_count('Answer: 2.') == 2 and direct_count('0.') == 0
assert leading_int('1 because the candidate') == 1 and leading_int('The answer') is None
e = enumerate_items('Here: {"discrepancies": [{"category": "C", "candidate_quote": "right effusion", "reference_quote": "left effusion", "clinically_significant": true}, {"category": "False finding", "candidate_quote": "", "reference_quote": "", "clinically_significant": "true"}], "total": 2} done')
assert e['n_items'] == 2 and e['n_sig'] == 2 and e['total_field'] == 2 and e['n_bad_category'] == 1
assert e['items'][0] == {'category': 'C', 'significant': True, 'quotes': ['right effusion', 'left effusion']}
assert e['items'][1]['category'] == 'BAD' and e['items'][1]['quotes'] == []
assert enumerate_items('{"discrepancies": [{"category": "(b)", "candidate_quote": "x y"}], "total": 1}')['items'][0]['category'] == 'B'
assert enumerate_items('{"discrepancies": [], "total": 0}')['n_items'] == 0
assert enumerate_items('not json') is None
assert enumerate_items('{"discrepancies": "none"}') is None
assert enumerate_items('{"a": "brace } in string", "discrepancies": [], "total": "0"}')['total_field'] == 0
assert holistic('Answer: 4') == 4 and holistic('10') is None and holistic('') is None
assert enumerate_items('{"discrepancies": [{"category": "A - false finding"}, {"category": "c."}, {"category": "False comparison"}], "total": 3}')['items'][0]['category'] == 'A'
e2 = enumerate_items('{"discrepancies": [{"category": "A - false finding"}, {"category": "c."}, {"category": "False comparison"}], "total": 3}')
assert [it['category'] for it in e2['items']] == ['A', 'C', 'BAD']
assert direct_count('12.5') is None and direct_count('Answer: 3.') == 3
assert edit_output('{"applicable": true, "edited_findings": "Lungs are clear in this sample."}') == {'applicable': True, 'edited': 'Lungs are clear in this sample.'}
assert edit_output('<think>plan {"applicable": false}</think>{"applicable": false, "edited_findings": ""}') == {'applicable': False, 'edited': ''}
assert edit_output('{"applicable": "true", "edited_findings": ""}') is None and edit_output('{"edited_findings": "x"}') is None
assert edit_output('no json') is None and edit_output('{"applicable": "maybe", "edited_findings": "x"}') is None
v = oracle_verdict('<think>check {"meaning_changed": "no"}</think>\n{"meaning_changed": "yes", "category": "C", "clinically_significant": "yes"}')
assert v == {'meaning_changed': 'yes', 'category': 'C', 'significant': 'yes'}, v
assert oracle_verdict('{"meaning_changed": "no", "category": "none", "clinically_significant": "no"}') == {'meaning_changed': 'no', 'category': 'none', 'significant': 'no'}
assert oracle_verdict('{"meaning_changed": "Unsure", "category": "(d)"}') == {'meaning_changed': 'unsure', 'category': 'D', 'significant': None}
assert oracle_verdict('{"meaning_changed": true, "category": "wrong side"}')['category'] == 'BAD'
assert oracle_verdict('{"meaning_changed": "perhaps"}') is None and oracle_verdict('') is None
print('gen_parse tests passed')
