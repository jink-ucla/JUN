#!/usr/bin/env python3
"""RaTE-Eval release adapter (Tasks 1 and 2, official test splits, whole; secondary sets, outside the
tested comparisons; "out of domain: multi-modality"). Release: Hugging Face dataset Angelakeke/RaTE-Eval at revision
939f1aa1 (files and git blob sha1 from the Hub tree API; dataset card: 8:2 train/test split "for fair
comparison"; Zhao et al., EMNLP 2024, Sec. 3). Two registry sets, one release directory each (run_ingest.py splits them):
  rateeval_t1  private/JUN2/downloads/rateeval_t1/Task1_sentence_rate/{rate,gt_report,similar_report}_{train,test}.*
  rateeval_t2  private/JUN2/downloads/rateeval_t2/Task2_paragraph_rate/(the same six files)
Members: the rows of the test split, in file order (native id = the 0-based row index, 4 digits); reference = the i-th text
of gt_report_test.json, candidate = the i-th text of similar_report_test.json; rate_test.csv must have as many rows and,
where it carries the gt_report / similar_report text columns (as Task 2 does: MohammedSB/RadGame-MedGemma@68b324ed,
CRIMSON/eval/correlation.py:7-13,77-78), the same texts. Cluster = the reference text (several retrieved candidates share a
reference; the bootstrap resamples references). The train split is not a test set: its texts form the label-free
non-member manifest bench_<set>_nonmember.jsonl (exclusion only).
Targets (labels(), label readouts only):
  Task 1  y_ratio  = total errors / potential errors (the published human rating: card "Task 1"; RaTEScore paper Sec. 3)
          y_errors = total errors (CREPE's raw-count variant "RaTE-Eval dagger", CREPE A.3.4)
          columns resolved from the CSV header alone (label-free, at ingest): one 'potential' column (else one column named 'num',
          the potential-error count of the release header the earlier JUN evaluation code reads: gt_report, similar_report, sum,
          num, normalized) and either one total-error column ('sum' included) or the six ReXVal category
          columns; anything else refuses the ingest ('rateeval_t1_columns_unresolved') and
          run_ingest.py writes the header names to private/JUN2/ingest/rateeval_t1_schema.json for the authors (a code change
          then names the columns)
          potential = 0: y_ratio = 0 when errors = 0, undefined (None, counted) otherwise
          a release 'normalized' column is never a target; labels() records max |normalized - y_ratio| and
          max |normalized - (1 - y_ratio)| in info (the readout's orientation check, as for a Task 1 'Score' column)
  Task 2  y_score  = the 'Score' column, 0-5 RadPEER-style (card "Task 2"; CRIMSON/eval/correlation.py:85 reads rate["Score"])
A blank or non-numeric label cell gives None (counted in info; x_test drops that pair for that target and reports n)."""
import os, re, sys, csv, importlib.util
_HERE = os.path.dirname(os.path.abspath(__file__))


def _benchio():
    n = 'bench_adapter_benchio'
    if n not in sys.modules:
        s = importlib.util.spec_from_file_location(n, os.path.join(_HERE, 'benchio.py')); m = importlib.util.module_from_spec(s)
        sys.modules[n] = m; s.loader.exec_module(m)
    return sys.modules[n]


B = _benchio()
REPO, REVISION = 'Angelakeke/RaTE-Eval', '939f1aa1257371372e68169d4d30ed99a60494b6'
URL = 'https://huggingface.co/datasets/{repo}/raw/{rev}/{path}'
FILES = {   # release path: (bytes, git blob sha1), Hub tree API at REVISION (non-LFS files)
    'Task1_sentence_rate/gt_report_test.json': (39094, '487984905f5301898f1f7d0d35b352304d804920'),
    'Task1_sentence_rate/gt_report_train.json': (161331, 'e47b3efab1aff73b220fd244848f3bb219f11b31'),
    'Task1_sentence_rate/rate_test.csv': (93776, 'd7135bb951df0618b2effb4be9b646a5b5b33eaf'),
    'Task1_sentence_rate/rate_train.csv': (390345, '5e4ddc835c7896e64a9ad3def8a985dd95616fd9'),
    'Task1_sentence_rate/similar_report_test.json': (35702, '7ba64ee66afc68db5b8bae1fd5a85bbb3b856dd4'),
    'Task1_sentence_rate/similar_report_train.json': (150617, '5fbc75099295888eb9dfd75435abbc5191d32d30'),
    'Task2_paragraph_rate/gt_report_test.json': (300869, 'a3aa4f156990eda5e23be7f00d7646baa942db3d'),
    'Task2_paragraph_rate/gt_report_train.json': (1210863, 'ccf050d3f5be1a7acc0cffb4a5bb143afc5f03d3'),
    'Task2_paragraph_rate/rate_test.csv': (580054, 'c72f51545a045a76d5d0802e2139d3704f527678'),
    'Task2_paragraph_rate/rate_train.csv': (2316243, '845362d6d072f663a18fc6e762c4942eb2159882'),
    'Task2_paragraph_rate/similar_report_test.json': (274463, '293bd33ece7d0627db24c29806a2f444d02e0630'),
    'Task2_paragraph_rate/similar_report_train.json': (1086726, '564ec7285fc0c6b23b1287d16e7555f73f4a8897')}
SETS = {'rateeval_t1': 'Task1_sentence_rate', 'rateeval_t2': 'Task2_paragraph_rate'}
TEXT_COLS = ('gt_report', 'similar_report')
T1_TOTAL = {'total_error', 'total_errors', 'error_count', 'error_counts', 'errors', 'error', 'num_errors', 'n_errors', 'num_error',
            'error_num', 'error_number', 'total', 'total_error_count', 'sum_error', 'sum_errors', 'error_sum', 'total_count', 'sum'}
T1_POTENTIAL = {'num'}        # fallback when no header name contains 'potential'
T1_CATS = {1: r'false.*(predict|finding)|false_finding', 2: r'(omission|omit|missing).*finding', 3: r'locat|position', 4: r'sever',
           5: r'(mention|add|absent).*comparison|comparison.*(absent|not_in)', 6: r'(omission|omit|missing).*comparison'}
T1_NUMBERED = re.compile(r'(?:c|cat|category|e|err|error|errors|type)_?([1-6])')


def files_for(set_id):
    """Release paths staged into the set's release directory (train and test files of its task)."""
    return sorted(p for p in FILES if p.startswith(SETS[set_id] + '/'))


def url(path):
    return URL.format(repo=REPO, rev=REVISION, path=path)


def num(x):
    """A label cell as a float; None when blank or not numeric."""
    try: v = float(str(x).strip())
    except (TypeError, ValueError): return None
    return v if v == v and abs(v) != float('inf') else None


class RaTEEval:
    name = 'rateeval'

    def __init__(self):
        self.info, self.schema_report = {}, None

    def task_of(self, release):
        subs = [s for s in SETS.values() if os.path.isdir(os.path.join(release, s))]
        if len(subs) != 1: raise B.AdapterRefused('rateeval_release_needs_exactly_one_task_directory')
        return subs[0], 1 if subs[0].startswith('Task1') else 2

    def _texts(self, release, split):
        sub, _ = self.task_of(release); d = os.path.join(release, sub)
        refs, cands = B.text_rows(os.path.join(d, f'gt_report_{split}.json')), B.text_rows(os.path.join(d, f'similar_report_{split}.json'))
        if not refs or len(refs) != len(cands): raise B.AdapterRefused('rateeval_texts_unaligned')
        return refs, cands

    def columns(self, task, header):
        """Label columns resolved from the CSV header alone (no cell is read): Task 1 {potential, total | cats}, Task 2 {score}."""
        nh = {B.norm_header(h): h for h in header}
        if len(nh) != len(header): raise B.AdapterRefused('rateeval_duplicate_header_names')
        rest = {n: h for n, h in nh.items() if n not in TEXT_COLS}
        if task == 2:
            sc = [h for n, h in rest.items() if n == 'score']
            if len(sc) != 1: raise B.AdapterRefused('rateeval_t2_score_column_unresolved')
            return {'score': sc[0]}
        pot = [h for n, h in rest.items() if 'potential' in n] or [h for n, h in rest.items() if n in T1_POTENTIAL]
        tot = [h for n, h in rest.items() if n in T1_TOTAL]
        cats = {}
        for n, h in rest.items():
            if 'potential' in n or n in T1_TOTAL or n in T1_POTENTIAL: continue
            m = T1_NUMBERED.fullmatch(n); hit = [int(m.group(1))] if m else [k for k, p in T1_CATS.items() if re.search(p, n)]
            if len(hit) > 1: raise B.AdapterRefused('rateeval_t1_columns_unresolved')
            if hit: cats.setdefault(hit[0], []).append(h)
        if len(pot) != 1: raise B.AdapterRefused('rateeval_t1_columns_unresolved')
        if len(tot) == 1: return {'potential': pot[0], 'total': tot[0], 'categories': None}
        if not tot and sorted(cats) == [1, 2, 3, 4, 5, 6] and all(len(v) == 1 for v in cats.values()):
            return {'potential': pot[0], 'total': None, 'categories': [cats[k][0] for k in range(1, 7)]}
        raise B.AdapterRefused('rateeval_t1_columns_unresolved')

    def _csv(self, release, keep):
        sub, task = self.task_of(release)
        hdr, rows, n = B.csv_columns(os.path.join(release, sub, 'rate_test.csv'), keep)
        self.schema_report = {'task': task, 'header': hdr}
        return task, hdr, rows, n

    def pairs(self, release):
        """Label-free rows of the test split (texts, the reference as cluster); the CSV is read for its row count, its text
        columns and its header only."""
        refs, cands = self._texts(release, 'test')
        task, hdr, rows, n = self._csv(release, TEXT_COLS)
        if n != len(refs): raise B.AdapterRefused('rateeval_csv_rows_differ_from_texts')
        if all(c in hdr for c in TEXT_COLS):
            for r, a, b in zip(rows, refs, cands):
                if B.ws(r['gt_report']) != B.ws(a) or B.ws(r['similar_report']) != B.ws(b): raise B.AdapterRefused('rateeval_csv_texts_differ_from_json')
        self.columns(task, hdr)
        for i, (a, b) in enumerate(zip(refs, cands)):
            yield {'native_id': f'{i:04d}', 'reference': a, 'candidate': b, 'cluster': a}

    def nonmember_rows(self, release):
        """Label-free texts of the train split (not test members): the set's exclusion-only manifest."""
        refs, cands = self._texts(release, 'train')
        return [{'reference': a, 'candidate': b, 'split': 'train'} for a, b in zip(refs, cands)]

    def entry(self, set_id):
        t1 = set_id == 'rateeval_t1'
        tg = {'primary': 'y_ratio', 'secondary': ['y_errors']} if t1 else {'primary': 'y_score', 'secondary': []}
        de = ({'y_ratio': 'total errors / potential errors per sentence pair (RaTE-Eval Task 1 human rating)',
               'y_errors': 'total errors per sentence pair (raw count; CREPE RaTE-Eval dagger)'} if t1 else
              {'y_score': '0-5 RadPEER-style paragraph score (RaTE-Eval Task 2; higher is better)'})
        return {'targets': tg, 'definitions': de, 'statistic': 'kendall_tau_b', 'estimand': 'pooled Kendall tau-b, secondary benchmark',
                'bootstrap': 'cluster (reference), B 10000, seed 20261003', 'per_reader_loo': False, 'strata': [], 'role': 'secondary',
                'scope': 'out of domain: multi-modality', 'source': f'Hugging Face {REPO} at {REVISION[:8]}, {SETS[set_id]} test split',
                'exclusion_texts': [f'private/JUN2/manifests/bench_{set_id}_nonmember.jsonl']}

    def labels(self, release):
        """Label readouts only (r_registry's 'ingest' parser): {native id: {cluster, targets}}."""
        refs, _ = self._texts(release, 'test')
        sub, task = self.task_of(release)
        with open(os.path.join(release, sub, 'rate_test.csv'), newline='', encoding='utf-8-sig') as f:
            rd = csv.DictReader(f); hdr = list(rd.fieldnames or []); rows = list(rd)
        if len(rows) != len(refs): raise B.AdapterRefused('rateeval_csv_rows_differ_from_texts')
        col = self.columns(task, hdr); out, bad, undef = {}, 0, 0; dz, dzi = [], []
        sc = [h for h in hdr if B.norm_header(h) == 'score']             # Task 1 diagnostic: how a release 'Score' relates to y_ratio
        nz = [h for h in hdr if B.norm_header(h) == 'normalized']; dn, dni = [], []      # the same for a release 'normalized'
        for i, (r, ref) in enumerate(zip(rows, refs)):
            if task == 2:
                s = num(r[col['score']]); bad += s is None
                out[f'{i:04d}'] = {'cluster': ref, 'y_score': s}; continue
            vals = [num(r[col['total']])] if col['total'] else [num(r[c]) for c in col['categories']]
            e = None if any(v is None for v in vals) else float(sum(vals)); p = num(r[col['potential']])
            bad += e is None or p is None
            ratio = None if e is None or p is None or p < 0 else (e / p if p > 0 else (0.0 if e == 0 else None))
            undef += ratio is None
            out[f'{i:04d}'] = {'cluster': ref, 'y_ratio': ratio, 'y_errors': e}
            if len(sc) == 1 and ratio is not None and num(r[sc[0]]) is not None:
                dz.append(abs(num(r[sc[0]]) - ratio)); dzi.append(abs(num(r[sc[0]]) - (1.0 - ratio)))
            if len(nz) == 1 and ratio is not None and num(r[nz[0]]) is not None:
                dn.append(abs(num(r[nz[0]]) - ratio)); dni.append(abs(num(r[nz[0]]) - (1.0 - ratio)))
        self.info = {'task': task, 'rows': len(rows), 'blank_or_non_numeric': bad, 'ratio_undefined': undef,
                     'columns': 'total' if task == 1 and col['total'] else 'categories' if task == 1 else 'score'}
        if dz: self.info.update(score_vs_ratio_max_abs=max(dz), score_vs_one_minus_ratio_max_abs=max(dzi))
        if dn: self.info.update(normalized_vs_ratio_max_abs=max(dn), normalized_vs_one_minus_ratio_max_abs=max(dni))
        return out


ADAPTER = RaTEEval
