#!/usr/bin/env python3
"""RadJudge release adapter (secondary set, outside the tested comparisons, whole: 30 cases in 10
categories). Release: GitHub rajpurkarlab/CRIMSON at commit 07e33315 (MIT; unchanged since 'init' 4f1d953b):
RadJudge/test_cases.py (git blob sha1 from the GitHub tree API), staged into $JUN_WORK/private/JUN2/downloads/radjudge/.
test_cases.py is never imported: the value of RANKING_TESTS is computed from its syntax tree (benchio.literal_assign), and only
if that is impossible by executing the file in an isolated child process with no network and no file writes
(benchio.isolated_assign). Its structure is the one CRIMSON RadJudge/test_suite.py reads (flatten_tests, test_suite.py:33-49):
a list of categories {category, description?, tests: [{id, ground_truth, candidates: {cand_id: {text, context?}},
expected_ranking}]}.
Members (pairs(), label-free): one pair per candidate, in category, test and candidate order (reference = ground_truth,
candidate = candidates[cand_id]['text'], as test_suite.py:69-84 scores them); native id <test id>.<cand id>, cluster = the
test id (a case). Patient context (candidates[...]['context']) is not part of the pair; JUN cannot use it (counted).
Labels (labels(), label readouts only): per member rj_test, rj_cand, rj_category, rj_category_index (1-based category order),
rj_expected (the case's expected_ranking: a string, or a list of strings that must all hold), rj_expected_kind
(str | list | other: check_ranking, test_suite.py:157-178, treats any other type as a failed case) and rj_has_context.
The statistic (x_test.py, kind ranking_rules) applies check_single_ranking (test_suite.py:181-226) with higher = better
(METRIC_DIRECTIONS default True, :19-31; JUN score = -S): 'A = B' passes when |score A - score B| < 0.01, 'A > B' when
score A > score B strictly; any other string fails."""
import os, re, sys, importlib.util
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
FILES = {'RadJudge/test_cases.py': (19442, '89a2de159b268fdf14c99368198f514030603ffb')}
SETS = {'radjudge': 'RadJudge'}
CASES, NAME_VAR = 'RadJudge/test_cases.py', 'RANKING_TESTS'
SAFE = re.compile(r'[A-Za-z0-9_:\-]{1,30}')                       # ids inside a native id (the '.' separates test and candidate)


def files_for(set_id):
    return sorted(FILES)


def url(path):
    return URL.format(repo=REPO, rev=REVISION, path=path)


class RadJudge:
    name = 'radjudge'

    def __init__(self):
        self.info, self.schema_report, self.parsed_by = {}, None, None

    def _tests(self, release):
        """test_suite.py flatten_tests: [(category index, category, test)], with the structural checks the pairs need."""
        v, self.parsed_by = B.assigned_value(os.path.join(release, CASES), NAME_VAR)
        if not isinstance(v, list) or not v: raise B.AdapterRefused('radjudge_ranking_tests_not_a_list')
        out, seen = [], set()
        for ci, cat in enumerate(v, 1):
            if not isinstance(cat, dict) or not isinstance(cat.get('tests'), list): raise B.AdapterRefused('radjudge_category_shape')
            for t in cat['tests']:
                if not isinstance(t, dict) or not isinstance(t.get('candidates'), dict) or not t['candidates']: raise B.AdapterRefused('radjudge_test_shape')
                tid = str(t.get('id'))
                if not SAFE.fullmatch(tid) or tid in seen: raise B.AdapterRefused('radjudge_test_id_unsafe_or_repeated')
                if not all(isinstance(c, str) and SAFE.fullmatch(c) and isinstance(i, dict) for c, i in t['candidates'].items()):
                    raise B.AdapterRefused('radjudge_candidate_id_unsafe')
                seen.add(tid); out.append((ci, cat.get('category'), t))
        return out

    def pairs(self, release):
        tests = self._tests(release); ctx = 0
        for ci, _, t in tests:
            for cid, inf in t['candidates'].items():
                ctx += bool(inf.get('context'))
                yield {'native_id': f"{t['id']}.{cid}", 'reference': t.get('ground_truth'), 'candidate': inf.get('text'), 'cluster': str(t['id'])}
        self.schema_report = {'cases': len(tests), 'categories': len({ci for ci, _, _ in tests}), 'candidates_with_context': ctx, 'parsed_by': self.parsed_by}

    def entry(self, set_id):
        return {'targets': {'primary': 'y_pass', 'secondary': []},
                'definitions': {'y_pass': 'a case passes when the scores satisfy its expected ranking (CRIMSON RadJudge/test_suite.py rules; '
                                          'computed per system at the readout, no per-pair label)'},
                'statistic': 'ranking_rules', 'estimand': 'cases passed out of all cases, overall and per category',
                'bootstrap': 'none (exact binomial 95% interval for the pass proportion)', 'per_reader_loo': False, 'strata': [],
                'role': 'secondary', 'source': f'GitHub {REPO} at {REVISION[:8]}, RadJudge'}

    def labels(self, release):
        """Label readouts only: {native id: {cluster, rj_*}} with the case's expected ranking on every member of the case."""
        tests = self._tests(release); out = {}
        for ci, cat, t in tests:
            exp = t.get('expected_ranking')
            kind = 'str' if isinstance(exp, str) else 'list' if isinstance(exp, list) else 'other'
            items = exp if kind == 'str' else [e if isinstance(e, str) else None for e in exp] if kind == 'list' else None
            for cid, inf in t['candidates'].items():
                out[f"{t['id']}.{cid}"] = {'cluster': str(t['id']), 'rj_test': str(t['id']), 'rj_cand': cid, 'rj_category': str(cat),
                                           'rj_category_index': ci, 'rj_expected': items, 'rj_expected_kind': kind, 'rj_has_context': bool(inf.get('context'))}
        self.info = {'cases': len(tests), 'categories': len({ci for ci, _, _ in tests}), 'members': len(out), 'parsed_by': self.parsed_by,
                     'expected_kinds': sorted({v['rj_expected_kind'] for v in out.values()})}
        return out


ADAPTER = RadJudge
