#!/usr/bin/env python3
"""Leak gate for anything the person running the pipeline will open or hand off.
FAILS a file if it holds: a string longer than --max-str (default 200) characters; an identifier pattern
(MIMIC study/subject in any case, dicom); an ID-like or non-label JSON key; clinical words in a string of
2+ words, or a report-like phrase; hex runs (except 40/64-character hashes), base64 runs, pair IDs;
row-level content (JSON lists > 200 items or > 50 numbers, dicts > 300 keys, CSV > 500 rows, any .jsonl
other than the listed row files); a bad file name, a symlink, NUL bytes or non-UTF-8; or any rare 8-token shingle
of the restricted corpora index. Prints reasons as locations only, with masked paths.
Usage: python3 -I leakcheck.py [--max-str N] [--index IDX] <file-or-dir> ...   (IDX defaults to $JUN_TEXT_INDEX)
Exit 0 = all PASS, 1 = any FAIL.
agg_ok() checks one AGG line (see safeio.agg). Without an index it fails closed in strict mode (JUN_STRICT=1); in open mode
it skips only the keyed shingle-index step and keeps every token check.
"""
import os, sys, re, json, csv
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import textindex as TI  # noqa: E402
csv.field_size_limit(10**9)
IDPAT = re.compile(TI.IDPAT.pattern, re.I)   # also S5xxxxxxx / P1xxxxxxx and upper-case dicom hex
IDKEY = re.compile(r'\d{6,}')
# Report-like phrase detector: >=6 word tokens with >=2 clinical-vocabulary tokens.
CLIN = set('''effusion effusions pneumothorax consolidation opacity opacities opacification atelectasis
atelectatic edema congestion cardiomegaly enlarged enlargement nodule nodules mass masses fracture fractures
pneumonia infiltrate infiltrates thickening emphysema hyperinflation scarring fibrosis calcification calcified
hernia pneumoperitoneum collapse widening widened granuloma lesion lesions tube tubes catheter catheters line
lines pacemaker pacer leads wires clips stent port drain picc sternotomy lung lungs lobe lobes pleural cardiac
heart mediastinal mediastinum hilar hila hilum chest rib ribs spine diaphragm hemidiaphragm costophrenic apex apical
basilar base bases airspace vascular vasculature pulmonary aorta aortic silhouette cardiomediastinal thoracic
osseous bony trachea carina svc atrium jugular subclavian abdomen bowel interstitial perihilar retrocardiac
radiograph radiographs frontal lateral portable upright supine'''.split())
WTOK = re.compile(r"[A-Za-z]+")
def clinical_phrase(s):
    w = [x.lower() for x in WTOK.findall(s)]
    return len(w) >= 6 and sum(1 for x in w if x in CLIN) >= 2
ALLOWED = ('.json', '.jsonl', '.csv', '.tsv', '.md', '.txt', '.tex')
CLIN_STRICT = CLIN - {'line', 'lines', 'base', 'bases', 'frontal', 'lateral', 'portable', 'upright', 'supine', 'port', 'leads'}
HEXRUN = re.compile(r'(?<![0-9A-Fa-f])(?=[0-9A-Fa-f]*[A-Fa-f])(?=[0-9A-Fa-f]*[0-9])(?:[0-9A-Fa-f]{10,39}|[0-9A-Fa-f]{41,63}|[0-9A-Fa-f]{65,})(?![0-9A-Fa-f])')
B64RUN = re.compile(r'(?=[A-Za-z0-9+/]*[0-9])(?=[A-Za-z0-9+/]*[A-Z])(?=[A-Za-z0-9+/]*[a-z])[A-Za-z0-9+/]{48,}={0,2}')
PATHTOK = re.compile(r'(?:/[\w.\-]+)+/?')
PAIRID = re.compile(r'(?i)(?<![A-Za-z0-9])(?:rexval|radevalx|radeval[-_]expert|refisco|b3q|b3|qe|q)-[A-Za-z0-9_\-]{2,}')
QUOTED = re.compile(r'["\'`\u201c\u201d\u2018\u2019]([^"\'`\u201c\u201d\u2018\u2019]{3,160})["\'`\u201c\u201d\u2018\u2019]')
NAME_OK = re.compile(r'[A-Za-z0-9_.\-]{1,80}')
ROWFILES = {'RESULTS.jsonl', 'MANIFEST.sha256'}   # row files: one aggregate record per line, exempt from the row limits
NAMEDIG = re.compile(r'\d{8,}')   # file names: runs of up to 7 digits are allowed; 8-digit runs (MIMIC-shaped) are not
MAX_LIST, MAX_NUM_LIST, MAX_KEYS, MAX_ROWS = 200, 50, 300, 500
def clin_words(s):
    w = [x.lower() for x in WTOK.findall(s)]
    return len(w) >= 2 and any(x in CLIN_STRICT for x in w)
def token_flags(s, where, out):
    if HEXRUN.search(s): out.append(f'hex_run at {where}')
    if B64RUN.search(PATHTOK.sub(' ', s)): out.append(f'base64_run at {where}')
    if PAIRID.search(PATHTOK.sub(' ', s)): out.append(f'pair_id at {where}')
LABELKEYS = {'system', 'dataset', 'mask', 'estimand', 'op', 'family', 'status', 'step', 'wp', 'route', 'model', 'prompt',
             'metric', 'host', 'unit', 'phase', 'target', 'clusters', 'variant', 'check', 'task'}
NUMVAL = re.compile(r'(?i)-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?%?|nan|-?inf|true|false|none|null|\d+/\d+|\[[\d.,eE+\- ]*\]')
LABELVAL = re.compile(r'[A-Za-z0-9_.:+\-]{1,60}')
def agg_ok(s, idxpath):
    """One AGG payload: k=v tokens; v numeric, or a plain label under a label key. Without the index: fails closed in
    strict mode (JUN_STRICT=1); in open mode only the final shingle-index step is skipped."""
    toks = s.split()
    have_idx = bool(idxpath) and os.path.exists(idxpath)
    if not toks or (not have_idx and _paths.STRICT): return False
    for t in toks:
        k, eq, v = t.partition('=')
        if not eq or not re.fullmatch(r'[A-Za-z_][\w.\-]{0,40}', k): return False
        if NUMVAL.fullmatch(v): continue
        if k not in LABELKEYS or not LABELVAL.fullmatch(v) or IDPAT.search(v) or PAIRID.search(v) or HEXRUN.search(v): return False
        if any(w.lower() in CLIN for w in WTOK.findall(v)): return False
    if not have_idx: return len(s) <= 200 and not IDPAT.search(s) and not clinical_phrase(s)   # open mode: no index step
    return line_ok(s, idxpath)
def mask_path(p):
    return re.sub(r'\d{5,}', '<n>', re.sub(r'[0-9a-fA-F]{10,}', '<h>', p))
def name_ok(rel):
    return all(NAME_OK.fullmatch(x) and not NAMEDIG.search(x) and not IDPAT.search(x) for x in rel.split(os.sep))
_IDX = {}
def index(path):
    if path not in _IDX:
        z = np.load(path); _IDX[path] = [(str(n), z[str(n) + '_H'], z[str(n) + '_R']) for n in z['names']]
    return _IDX[path]
def shingle_hits(text, idxpath):
    """Counts of this text's shingles found in each corpus (index arrays are sorted). Fails closed without an index."""
    if not idxpath: return ['no_index']
    TI.use_key(idxpath)
    fh = np.unique(TI.shingles(text))
    hits = []
    if not len(fh): return hits
    for n, H, R in index(idxpath):
        if not len(H): continue
        j = np.minimum(np.searchsorted(H, fh), len(H) - 1)
        k = int((H[j] == fh).sum())
        if k: hits.append(f'{n}:{k}')
    return hits
def line_ok(s, idxpath=None, max_str=200):
    return len(s) <= max_str and not IDPAT.search(s) and not clinical_phrase(s) and not shingle_hits(s, idxpath)
SAFEKEY = re.compile(r'[A-Za-z0-9_.:\-]{1,40}')
def _kp(k, n):
    ks = str(k)
    return ks if SAFEKEY.fullmatch(ks) and not IDKEY.search(ks) and not clinical_phrase(ks) else f'<key{n}>'
def walk_json(o, path, out, max_str):
    if isinstance(o, bool) or o is None:
        return
    if isinstance(o, int) or (isinstance(o, float) and o == o and abs(o) < 1e18 and o.is_integer()):
        if IDPAT.search(str(int(o))): out.append(f'id_pattern at {path}')
        return
    if isinstance(o, str):
        if len(o) > max_str: out.append(f'strlen>{max_str} at {path}')
        if IDPAT.search(o): out.append(f'id_pattern at {path}')
        if clinical_phrase(o): out.append(f'clinical_phrase at {path}')
        if clin_words(o): out.append(f'clinical_words at {path}')
        token_flags(o, path, out)
    elif isinstance(o, dict):
        if len(o) > MAX_KEYS: out.append(f'row_level_dict at {path}')
        for n, (k, v) in enumerate(o.items()):
            ks = str(k)
            if IDKEY.search(ks) or IDPAT.search(ks): out.append(f'id_like_key at {path}')
            if len(ks) > 64 or clinical_phrase(ks): out.append(f'text_key at {path}')
            if not SAFEKEY.fullmatch(ks) or clin_words(ks.replace('_', ' ')) or PAIRID.search(ks) or HEXRUN.search(ks): out.append(f'non_label_key at {path}')
            walk_json(v, f'{path}.{_kp(k, n)}', out, max_str)
    elif isinstance(o, list):
        if len(o) > MAX_LIST or sum(1 for v in o if isinstance(v, (int, float)) and not isinstance(v, bool)) > MAX_NUM_LIST:
            out.append(f'row_level_list at {path}')
        for i, v in enumerate(o): walk_json(v, f'{path}[{i}]', out, max_str)
def check_file(p, idxpath, max_str):
    r = []
    if not p.endswith(ALLOWED): return [f'type_not_allowed {os.path.splitext(p)[1] or "none"}']
    if os.path.islink(p): return ['symlink']
    base = os.path.basename(p)
    if not name_ok(base): r.append('bad_filename')
    raw = open(p, 'rb').read()
    if b'\x00' in raw: return r + ['binary_or_utf16']
    try: data = raw.decode('utf-8')
    except UnicodeDecodeError: return r + ['not_utf8']
    if p.endswith('.jsonl') and base not in ROWFILES: r.append('jsonl_not_allowed_here')
    if p.endswith('.json'):
        try: walk_json(json.loads(data), '$', r, max_str)
        except Exception: r.append('unparsable_json')
    elif p.endswith('.jsonl'):
        for i, l in enumerate(data.splitlines()):
            try: walk_json(json.loads(l), f'line{i + 1}', r, max_str)
            except Exception: r.append(f'unparsable_jsonl line{i + 1}')
    elif p.endswith(('.csv', '.tsv')):
        rd = list(csv.reader(data.splitlines(), delimiter='\t' if p.endswith('.tsv') else ','))
        if len(rd) > MAX_ROWS and base not in ROWFILES: r.append('row_level_csv')
        for i, row in enumerate(rd):
            for j, c in enumerate(row):
                if len(c) > max_str: r.append(f'strlen>{max_str} at row{i + 1}col{j + 1}')
                if IDPAT.search(c): r.append(f'id_pattern at row{i + 1}col{j + 1}')
                if clinical_phrase(c): r.append(f'clinical_phrase at row{i + 1}col{j + 1}')
                if clin_words(c): r.append(f'clinical_words at row{i + 1}col{j + 1}')
                if base not in ROWFILES: token_flags(c, f'row{i + 1}col{j + 1}', r)
    else:
        for i, l in enumerate(data.splitlines()):
            if len(l) > 2 * max_str: r.append(f'linelen>{2 * max_str} at line{i + 1}')
            if IDPAT.search(l): r.append(f'id_pattern at line{i + 1}')
            if clinical_phrase(l): r.append(f'clinical_phrase at line{i + 1}')
            if any(clin_words(q) for q in QUOTED.findall(l)): r.append(f'quoted_clinical at line{i + 1}')
            if base != 'MANIFEST.sha256': token_flags(l, f'line{i + 1}', r)
    h = shingle_hits('\n'.join(TI.file_strings(p)), idxpath)   # raw text plus decoded JSON string values
    if h: r.append('shingle ' + ' '.join(h))
    return r
def filter_rows(src, dst, idxpath, max_str=200):
    """Copy a row file (.jsonl) keeping only lines that pass every per-row check; returns (kept, dropped)."""
    kept = dropped = 0
    with open(src, encoding='utf-8', errors='strict') as f, open(dst, 'w') as g:
        for l in f:
            if not l.strip(): continue
            r = []
            try: o = json.loads(l); walk_json(o, '$', r, max_str)
            except Exception: r.append('unparsable')
            if not r:
                v = []; TI._strings(o, v)
                r = shingle_hits(l + '\n' + '\n'.join(v), idxpath)
            if r: dropped += 1
            else: g.write(l if l.endswith('\n') else l + '\n'); kept += 1
    os.chmod(dst, 0o600)
    return kept, dropped
def main():
    a = sys.argv[1:]; max_str = 200; idxpath = os.environ.get('JUN_TEXT_INDEX')
    if '--max-str' in a: i = a.index('--max-str'); max_str = int(a[i + 1]); del a[i:i + 2]
    if '--index' in a: i = a.index('--index'); idxpath = a[i + 1]; del a[i:i + 2]
    if not idxpath or not os.path.exists(idxpath): print('FAIL no_index (set JUN_TEXT_INDEX or --index)'); sys.exit(1)
    files = []
    for x in a:
        if os.path.isdir(x):
            for dp, dn, fn in os.walk(x): files += [os.path.join(dp, f) for f in sorted(fn)]
        else: files.append(x)
    bad = 0
    for p in files:
        r = check_file(p, idxpath, max_str)
        if r: bad += 1; print('FAIL', mask_path(p), '|', '; '.join(sorted(set(r))[:12]) + (' ...' if len(set(r)) > 12 else ''))
        else: print('PASS', mask_path(p))
    print(f'SUMMARY files={len(files)} fail={bad}')
    sys.exit(1 if bad else 0)
if __name__ == '__main__': main()
