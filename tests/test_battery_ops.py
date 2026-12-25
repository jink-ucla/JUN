import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import json, collections
from battery_ops import make_pairs, make_compound, split_sentences, ERROR_OPS, NULL_OPS
from synthetic_reports import REPORTS, DONORS
cnt = collections.Counter(); seen = []
for sid, subj, text in REPORTS:
    ctx = {'donors': DONORS, 'subject': subj}
    pairs = make_pairs(text, f"seed|{sid}", ctx)
    for p in pairs:
        cnt[p['op']] += 1
        # invariants
        assert p['reference'] == ' '.join(split_sentences(text))
        if p['op'] == 'N1_identity': assert p['candidate'] == p['reference']
        else: assert p['candidate'] != p['reference'], p['op']
        for a, b in p['ref_spans']: assert 0 <= a < b <= len(p['reference'])
        for a, b in p['cand_spans']: assert 0 <= a < b <= len(p['candidate'])
        if p['family'] == 'error':
            assert p['n_errors'] == 1
        seen.append((sid, p['op'], p['candidate']))
    for k in (2, 3):
        c = make_compound(text, f"seed|{sid}", ctx, k)
        if c: cnt[c['op']] += 1; assert c['n_errors'] == k and c['candidate'] != c['reference']
# determinism
a = make_pairs(REPORTS[0][2], "seed|S01", {'donors': DONORS, 'subject': 'P01'})
b = make_pairs(REPORTS[0][2], "seed|S01", {'donors': DONORS, 'subject': 'P01'})
assert a == b
print(dict(sorted(cnt.items())))
for sid, op, cand in seen:
    if sid in ('S01', 'S03', 'S07', 'S09', 'S12'): print(sid, op, '|', cand)

# ---- regression tests (author-written sentences) ----
import random as _r
from battery_ops import (op_benign_addition, op_negation_to_positive, op_synonym, op_laterality_swap,
                         op_severity_change, op_temporal_change, op_delete_positive, op_positive_to_negation,
                         donor_ok, split_sentences as _ss, words as _w, PAD)
def _run(fn, text, seed=0, ctx=None):
    return fn(_ss(text), _r.Random(seed), ctx or {})
def _pad_ok(text):
    r = _run(op_benign_addition, text)
    if r is None: return True
    added = r[0][-1]; keys = [k for s_, k in PAD if s_ == added][0]
    return not (keys & set(_w(text)))
for t in ["Small bilateral pleural effusions. No pneumothorax.",
          "Right lower lobe pneumonia. No pneumothorax. No pleural effusion.",
          "Small right hydropneumothorax is again seen. The heart is of normal size here.",
          "Pulmonary vascular congestion is present. No pneumothorax."]:
    assert _pad_ok(t), t
assert _run(op_negation_to_positive, "No change in cardiomegaly. Lungs are clear.") is None
r = _run(op_negation_to_positive, "No pleural effusions are identified. Heart is normal.")
assert r and r[0][0] == 'Pleural effusions are identified.', r
for k in range(20):
    r = _run(op_synonym, "No pneumothorax is seen. The heart is normal in size.", seed=k)
    if r: assert 'There is no pneumothorax is seen' not in ' '.join(r[0])
assert _run(op_laterality_swap, "A surgical drain was left in place. The lungs are otherwise clear.") is None
assert _run(op_severity_change, "Small lung volumes. Heart size is normal.") is None
sev_case_alpha = "There is a small left pleural effusion. The heart is of normal size here."
r = _run(op_severity_change, sev_case_alpha)
assert r and 'a large left pleural effusion' in r[0][0]
assert _run(op_severity_change, "There is a minimal left pleural effusion. Heart size is normal.") is None  # 'a extensive'
assert _run(op_temporal_change, "Increased interstitial opacity at the bases. Heart size is normal.") is None
assert _run(op_temporal_change, "There is a new right lower lobe opacity. Heart size is normal.") is None    # 'a unchanged'
r = _run(op_temporal_change, "Cardiomegaly is unchanged. Lungs are clear.")
assert r and 'worsened' in r[0][0]
assert _run(op_delete_positive, "There is a small left pleural effusion. The left pleural effusion looks stable compared with the earlier film.") is None
assert _run(op_positive_to_negation, "There is again seen a left pleural effusion. The heart is of normal size here.") is None
assert not donor_ok("The right pleural effusion has increased since the earlier film.")
assert donor_ok("There is a moderate right pleural effusion.")
print('regression tests passed')

# ---- further regression tests (author-written sentences) ----
from battery_ops import make_pairs as _mp, split_sentences as _sp, op_measurement_change, stem, finding_keys
r = _run(op_negation_to_positive, "No pneumothorax is seen. The heart is normal in size.")
assert r and r[0][0] == 'Pneumothorax is seen.', r
assert _run(op_measurement_change, "There is an 8 mm nodule in the right upper lobe. Heart size is normal.") is None   # 'an 24 mm'
r = _run(op_measurement_change, "There is a 1.5 cm nodule at the left mid zone of this sample film. The heart is of normal size here.")
assert r and '4.5 cm' in r[0][0]
assert stem('opacities') == 'opacity' and stem('masses') == 'mass' and 'opacity' in finding_keys('Bibasilar opacities.')
r = _run(op_delete_positive, "Pneumonia is unlikely. Heart size is normal. Mild cardiomegaly is present.")
assert r and 'Pneumonia is unlikely.' in r[0] and 'Mild cardiomegaly is present.' not in r[0]   # the hedged/negated sentence is never deleted
for p in _mp("Heart size is normal. No pneumothorax is seen. Mild bibasilar atelectasis.", 's', {'donors': [], 'subject': 'x'}):
    for a, b in p['ref_spans']: assert p['reference'][a:b] in _sp(p['reference']), p['op']
    if p['op'] == 'N2_reorder': assert len(p['ref_spans']) == 2 and len(p['cand_spans']) == 2
    assert 'There is no pneumothorax is seen' not in p['candidate'] and 'There is pneumothorax is seen' not in p['candidate']
assert 'No pleural effusion.' not in _mp('Small bilateral pleural effusions are present. No pneumothorax.', 's', {'donors': [], 'subject': 'x'})[-1]['candidate']
# a donor or insertion point without final punctuation would merge sentences on re-split
import battery_ops as _B, random as _r
assert not _B.donor_ok('There is a moderate right pleural effusion') and _B.donor_ok('There is a moderate right pleural effusion.')
_s = ['Lungs are clear in this sample.', 'Heart size is normal for the example']
_c = {'donors': [{'subject': 'PD1', 'text': 'There is a moderate right pleural effusion.'}], 'subject': 'P01'}
assert all(_B.op_insert_foreign(_s, _r.Random(k), _c)[2] in (0, 1) for k in range(20))
# a donor must start with a capital, and N5 needs a final full stop before it appends
assert not _B.donor_ok('2 cm mass is present in the left hilum.') and not _B.donor_ok('small right pleural effusion is present here.')
assert _B.op_benign_addition(_B.split_sentences('Lungs are clear in this sample. Heart size is normal for the example'), None, {}) is None
print('further regression tests passed')
