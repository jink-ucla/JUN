#!/usr/bin/env python3
"""RadPref release adapter (secondary set, outside the tested comparisons, whole: 100 cases x 2
candidates). Release: GitHub rajpurkarlab/CRIMSON at commit 07e33315 (MIT; files unchanged since the 'init' commit 4f1d953b):
RadPref/preference_data.json and RadPref/radiologist_annotations/user_{1,2,3}.json (git blob sha1 from the GitHub tree
API), staged into $JUN_WORK/private/JUN2/downloads/radpref/ with the same relative paths.
Members (pairs(), label-free): for case i of preference_data.json (list order; CRIMSON RadPref/evaluate_radpref.py:226-231
and run_radeval:137-147 index cases by list position), two pairs (reference = ground_truth_report, candidate = C1_report |
C2_report, the full-report mode of evaluate_radpref.py:106-108), native ids c<iii>.C1 / c<iii>.C2, cluster c<iii>.
The annotation files are only checked to be JSON objects here (no rating is read at ingest).
Labels (labels(), label readouts only), exactly as the CRIMSON first author's correlation code
(MohammedSB/RadGame-MedGemma@68b324ed, CRIMSON/eval/correlation_radpref.py):
  raters      every *.json file of radiologist_annotations, sorted by path (load_annotations_per_rater:82-83, rater = stem)
  ratings     annotations = raw.get('annotations', raw) (:93); a case annotation with needs_review is skipped for that rater
              (:97-98), and so is one whose C1 or C2 rating is missing (:99-102); case ids are str(sample['id']) (:143)
  y_rating    per candidate: np.mean of the ratings of the raters who kept the case, raters in file order
              (average_annotations:114-129); None when no rater kept it (the case then leaves the statistic, :144-145)
  per rater   rp_rater_ratings = this candidate's rating of each rater file in order (None where skipped), for the per-rater
              rows of CRIMSON Fig. 3
The statistic (x_test.py, kind pair_difference): delta_R = y_rating(C2) - y_rating(C1) (:148), delta_M = metric(C2) -
metric(C1) (:154; metric = -S for JUN and -X for every error-oriented system), Kendall tau-b (variant b, :205) and Pearson r
(:207) across the cases."""
import os, sys, glob, json, importlib.util
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))


def _benchio():
    n = 'bench_adapter_benchio'
    if n not in sys.modules:
        s = importlib.util.spec_from_file_location(n, os.path.join(_HERE, 'benchio.py')); m = importlib.util.module_from_spec(s)
        sys.modules[n] = m; s.loader.exec_module(m)
    return sys.modules[n]


B = _benchio()
REPO, REVISION = 'rajpurkarlab/CRIMSON', '07e333152f2cb9c3429ec4d4eba12a1a7fce979e'
URL = 'https://raw.githubusercontent.com/{repo}/{rev}/{path}'
FILES = {   # release path: (bytes, git blob sha1), GitHub tree API at REVISION
    'RadPref/preference_data.json': (179481, 'dff0984789caf054cd66245f8751dda7e6f4d6b5'),
    'RadPref/radiologist_annotations/user_1.json': (104807, '30cf201563a258720f41cd412316a4749a0a30ec'),
    'RadPref/radiologist_annotations/user_2.json': (104356, '65b31e20c2a27bd1f62c9937c257b56fee21771d'),
    'RadPref/radiologist_annotations/user_3.json': (105279, '1275c12ce87ac05093f1ca828bef33dc92ae1894')}
SETS = {'radpref': 'RadPref'}
SLOTS = ('C1', 'C2')
DATA, ANN = 'RadPref/preference_data.json', 'RadPref/radiologist_annotations'


def files_for(set_id):
    return sorted(FILES)


def url(path):
    return URL.format(repo=REPO, rev=REVISION, path=path)


class RadPref:
    name = 'radpref'

    def __init__(self):
        self.info, self.schema_report = {}, None

    def _cases(self, release):
        with open(os.path.join(release, DATA), encoding='utf-8') as f: data = json.load(f)
        if not isinstance(data, list) or not data or not all(isinstance(s, dict) for s in data): raise B.AdapterRefused('radpref_data_not_a_list_of_cases')
        ids = [str(s.get('id')) for s in data]
        if any(s.get('id') is None for s in data) or len(set(ids)) != len(ids): raise B.AdapterRefused('radpref_case_ids_missing_or_repeated')
        return data, ids

    def _raters(self, release):
        fs = sorted(glob.glob(os.path.join(release, ANN, '*.json')))
        if not fs: raise B.AdapterRefused('radpref_no_annotation_files')
        return fs

    def pairs(self, release):
        data, _ = self._cases(release)
        for p in self._raters(release):                          # structure only: a JSON object (no rating is read here)
            with open(p, encoding='utf-8') as f: raw = json.load(f)
            if not isinstance(raw, dict) or not isinstance(raw.get('annotations', raw), dict): raise B.AdapterRefused('radpref_annotation_file_not_an_object')
        self.schema_report = {'cases': len(data), 'annotation_files': len(self._raters(release))}
        for i, s in enumerate(data):
            for slot in SLOTS:
                yield {'native_id': f'c{i:03d}.{slot}', 'reference': s.get('ground_truth_report'), 'candidate': s.get(f'{slot}_report'), 'cluster': f'c{i:03d}'}

    def entry(self, set_id):
        return {'targets': {'primary': 'y_rating', 'secondary': []},
                'definitions': {'y_rating': 'mean 1-5 overall rating over the raters who kept the case (needs_review skipped); the statistic '
                                            'correlates C2 - C1 rating differences with metric score differences'},
                'statistic': 'pair_difference', 'estimand': 'Kendall tau-b and Pearson r of score vs rating differences across cases',
                'bootstrap': 'cluster (case), B 10000, seed 20261003', 'per_reader_loo': False, 'strata': [], 'role': 'secondary',
                'source': f'GitHub {REPO} at {REVISION[:8]}, RadPref'}

    def labels(self, release):
        """Label readouts only: {native id: {cluster, y_rating, rp_case, rp_slot, rp_rater_ratings}}."""
        data, ids = self._cases(release); files = self._raters(release); per, skipped = {}, 0
        for p in files:                                          # correlation_radpref.py load_annotations_per_rater
            with open(p, encoding='utf-8') as f: raw = json.load(f)
            ann = raw.get('annotations', raw); rr = {}
            for cid, a in ann.items():
                if not isinstance(a, dict) or a.get('needs_review'): skipped += 1; continue
                c1, c2 = (a.get(s) if isinstance(a.get(s), dict) else {} for s in SLOTS)
                if c1.get('rating') is None or c2.get('rating') is None: skipped += 1; continue
                rr[str(cid)] = {'C1': c1['rating'], 'C2': c2['rating']}
            per[os.path.splitext(os.path.basename(p))[0]] = rr
        kept = [r for r in per if per[r]]                        # raters with at least one kept case, in file order
        out, none = {}, 0
        for i, cid in enumerate(ids):
            case = f'c{i:03d}'
            for slot in SLOTS:
                vals = [per[r][cid][slot] for r in kept if cid in per[r]]
                y = float(np.mean(np.asarray(vals, dtype=float))) if vals else None
                none += y is None
                out[f'{case}.{slot}'] = {'cluster': case, 'y_rating': y, 'rp_case': case, 'rp_slot': slot,
                                         'rp_rater_ratings': [None if cid not in per[r] else float(per[r][cid][slot]) for r in per]}
        self.info = {'cases': len(ids), 'raters': len(per), 'raters_with_ratings': len(kept), 'rater_annotations_skipped': skipped,
                     'cases_without_rating': none // 2, 'annotated_case_ids_not_in_data': sum(len(set(v) - set(ids)) for v in per.values())}
        return out


ADAPTER = RadPref
