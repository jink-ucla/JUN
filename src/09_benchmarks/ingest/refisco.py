#!/usr/bin/env python3
"""ReFiSco-v0 release adapter (secondary set, outside the tested comparisons, whole: 60 studies x 4 radiologists = 240
report annotations). Release: a local copy of PhysioNet refisco-v0.csv (credentialed access; never downloaded here):
$JUN_REFISCO_CSV, default $JUN_WORK/private/external/refisco/0.0/refisco-v0.csv, pinned by its release sha256 (SOURCE_SHA256),
opened only by run_ingest.py, which stages a verified copy into private/JUN2/downloads/refisco_v0/refisco-v0.csv. The CSV
has one row per impression line: id (p<subject>s<study>), annotator, source, impression_original, impression_edited, score
(X-REM, MIDL 2023).
Members (pairs(), label-free; the score column is dropped as the file is read): one report annotation per contiguous block
of rows with the same (id, annotator, source), the block assembly FineRadScore uses for this release (699 rows, 240
blocks); native id
<id>.<first 8 hex of sha256('id|annotator|source')>, cluster = id (the study: 60 clusters), subject_id / study_id parsed
from id (exclusion rows, X3).
  candidate = the non-blank impression_original lines joined by one space
  reference = the radiologist-corrected impression, FineRadScore's convention (rajpurkarlab/FineRadScore,
              preprocess_datasets.py:84-103, consolidate_pred_gt_v0), applied to each stripped cell:
              blank original -> nothing from it, unless the edit is a text (an inserted line); edit containing '[delete]' ->
              line removed; edit == '[no edit]' -> the original line; any other edit -> the edited text. A blank edit next to
              a non-blank original (FineRadScore v0 would fail on it) keeps the original line, as FineRadScore's v1 rule
              (preprocess_datasets.py:167-168); counted.
Labels (labels(), label readouts only): y_errlines = the number of the block's lines whose score is one of the four error grades
('Not actionable', 'Actionable nonurgent error', 'Urgent error', 'Emergent error'): CREPE's protocol (EMNLP 2025, A.3.2:
"map 'No error' to zero and all other categories to one, then aggregate the binary error labels across lines"); a blank
score cell is no category and counts 0 (counted in info); any other non-blank value counts 1 (counted)."""
import os, re, sys, csv, hashlib, importlib.util
_HERE = os.path.dirname(os.path.abspath(__file__))


def _benchio():
    n = 'bench_adapter_benchio'
    if n not in sys.modules:
        s = importlib.util.spec_from_file_location(n, os.path.join(_HERE, 'benchio.py')); m = importlib.util.module_from_spec(s)
        sys.modules[n] = m; s.loader.exec_module(m)
    return sys.modules[n]


B = _benchio()


def _work():
    """$JUN_WORK as the importing script's _paths resolves it (else the environment, else <repo>/work)."""
    p = sys.modules.get('_paths')
    if p is not None: return p.WORK
    return os.environ.get('JUN_WORK') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))), 'work')


SOURCE = os.environ.get('JUN_REFISCO_CSV') or os.path.join(_work(), 'private', 'external', 'refisco', '0.0', 'refisco-v0.csv')
SOURCE_SHA256 = '45c331a43431cab221eb14d7f46ad3107432843153f608700eb3f65c95efce8c'           # sha256 of the PhysioNet release file
FILES = {'refisco-v0.csv': (None, None)}                                                     # (bytes, git blob): local copy, sha256 pin
SHA256 = {'refisco-v0.csv': SOURCE_SHA256}
LOCAL = {'refisco-v0.csv': SOURCE}
SETS = {'refisco_v0': None}
TEXT_COLS = ('id', 'annotator', 'source', 'impression_original', 'impression_edited')
ERROR_GRADES = ('Not actionable', 'Actionable nonurgent error', 'Urgent error', 'Emergent error')   # the release's error grades
NO_ERROR = 'No error'
STUDY = re.compile(r'p(\d+)s(\d+)')


def files_for(set_id):
    return sorted(FILES)


def url(path):
    return None                                                    # credentialed release: never downloaded


def blocks(rows):
    """Contiguous (id, annotator, source) blocks in file order; a key that reappears after another key refuses."""
    out, seen, cur = [], set(), None
    for r in rows:
        k = (str(r.get('id') or ''), str(r.get('annotator') or ''), str(r.get('source') or ''))
        if k != cur:
            if k in seen: raise B.AdapterRefused('refisco_noncontiguous_annotation_block')
            seen.add(k); cur = k; out.append((k, []))
        out[-1][1].append(r)
    return out


def assemble(rows):
    """(candidate, reference, counts) of one annotation block (see the module docstring)."""
    cand, ref, c = [], [], {'blank_edit_kept_original': 0, 'edit_whitespace_variant': 0}
    for r in rows:
        o_raw, e_raw = r.get('impression_original') or '', r.get('impression_edited') or ''
        o, e = o_raw.strip(), e_raw.strip()
        if e != e_raw and e in ('[no edit]',): c['edit_whitespace_variant'] += 1
        if o: cand.append(o)
        if not o:
            line = '' if (not e or '[delete]' in e) else ('' if e == '[no edit]' else e)
        elif not e: line = o; c['blank_edit_kept_original'] += 1
        elif '[delete]' in e: line = ''
        elif e == '[no edit]': line = o
        else: line = e
        if line: ref.append(line)
    return ' '.join(cand), ' '.join(ref), c


def native_id(k):
    return f"{k[0]}.{hashlib.sha256('|'.join(k).encode()).hexdigest()[:8]}"


class ReFiSco:
    name = 'refisco'

    def __init__(self):
        self.info, self.schema_report = {}, None

    def _path(self, release):
        return os.path.join(release, 'refisco-v0.csv')

    def pairs(self, release):
        hdr, rows, n = B.csv_columns(self._path(release), TEXT_COLS)
        if not set(TEXT_COLS) <= set(hdr) or 'score' not in hdr: raise B.AdapterRefused('refisco_columns_missing')
        bl = blocks(rows); tot = {'blank_edit_kept_original': 0, 'edit_whitespace_variant': 0}; noid = 0
        for k, rs in bl:
            cand, ref, c = assemble(rs)
            for x in tot: tot[x] += c[x]
            m = STUDY.fullmatch(k[0]); noid += m is None
            yield {'native_id': native_id(k), 'reference': ref, 'candidate': cand, 'cluster': k[0],
                   'subject_id': m.group(1) if m else None, 'study_id': m.group(2) if m else None}
        self.schema_report = {'rows': n, 'annotations': len(bl), 'studies': len({k[0] for k, _ in bl}), 'ids_not_pNsN': noid, **tot}

    def entry(self, set_id):
        return {'targets': {'primary': 'y_errlines', 'secondary': []},
                'definitions': {'y_errlines': "impression lines of the annotation rated other than 'No error' (CREPE A.3.2); blank score = 0"},
                'statistic': 'kendall_tau_b', 'estimand': 'pooled Kendall tau-b, secondary benchmark',
                'bootstrap': 'cluster (study), B 10000, seed 20261003', 'per_reader_loo': False, 'strata': [], 'role': 'secondary',
                'reference_convention': 'radiologist-corrected impression (impression_edited, FineRadScore v0 assembly)',
                'source': 'PhysioNet refisco v0 (project copy, sha256 pinned)'}

    def labels(self, release):
        """Label readouts only: {native id: {cluster, y_errlines}}."""
        with open(self._path(release), newline='', encoding='utf-8-sig') as f: rows = list(csv.DictReader(f))
        out, blank, other = {}, 0, 0
        for k, rs in blocks(rows):
            n = 0
            for r in rs:
                s = (r.get('score') or '').strip()
                if not s: blank += 1
                elif s == NO_ERROR: pass
                elif s in ERROR_GRADES: n += 1
                else: other += 1; n += 1
            out[native_id(k)] = {'cluster': k[0], 'y_errlines': float(n)}
        self.info = {'rows': len(rows), 'annotations': len(out), 'blank_score_cells': blank, 'other_score_values': other}
        return out


ADAPTER = ReFiSco
