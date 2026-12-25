#!/usr/bin/env python3
"""Export of the manuscript's checked values to the supplement (data files S7 and S7b). Reads the values JSON
(--values, default $JUN_WORK/results/JUN2/PAPER_VALUES_JUN2R.json) and the paper's .tex files only; writes two CSV files.
Writes   S7_checked_values.csv   key,value,status,printed_in   one row per flat key (status flat), plus one row per further
                                 (key, printed value) that a \\val macro uses (status json = the value occurs in a non-flat
                                 block of the JSON; unverified = it does not).  printed_in: article;appendix (main.tex and
                                 the files it inputs; appendix.tex and the files it inputs; no other .tex file is read).
         S7b_values_nonflat.csv  path,value   the non-flat blocks selection, loo5, mdev_card, secondary_extra.
Usage:   export_values_csv.py OUT_DIR PAPER_DIR [--values FILE]          write both files and print counts and SHA-256
         export_values_csv.py --check OUT_DIR PAPER_DIR [--values FILE]  verify existing files; exit 1 on any difference"""
import csv, hashlib, io, json, os, re, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
VALUES = f'{WORK}/results/JUN2/PAPER_VALUES_JUN2R.json'
EXCLUDE = ()                               # internal key prefixes never exported (a values file of mk_paper_values.py has none)
BLOCKS = ('selection', 'loo5', 'mdev_card', 'secondary_extra')
VAL = re.compile(r'\\val\{([^{}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}')
norm = lambda s: re.sub(r'\\textminus|−|--', '-', re.sub(r'[\s$]|\\[,;!]|\\\s|[{}]', '', s)).replace('\\%', '%')
def strings(o, out):
    if isinstance(o, dict): [strings(v, out) for v in o.values()]
    elif isinstance(o, list): [strings(v, out) for v in o]
    elif o is not None: out.add(str(o))
    return out
def leaves(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from leaves(v, f'{p}.{k}' if p else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from leaves(v, f'{p}[{i}]')
    else: yield p, o
def sources(P):
    """The article (main.tex) and the online appendix (appendix.tex) with every file that they input: {path: 'article' or 'appendix'}."""
    out = {}
    def visit(f, w):
        if f in out or not os.path.exists(f): return
        out[f] = w
        for g in re.findall(r'\\(?:input|include)\{([^{}]+)\}', re.sub(r'(?m)(?<!\\)%.*$', '', open(f).read())): visit(os.path.join(P, g if g.endswith('.tex') else g + '.tex'), w)
    for f, w in (('main.tex', 'article'), ('appendix.tex', 'appendix')): visit(os.path.join(P, f), w)
    return out
def build(P):
    V = json.load(open(VALUES)); flat = V['flat']
    alln = {norm(x) for x in strings({k: v for k, v in V.items() if k != 'flat'}, set()) | set(flat.values())}   # as check_paper.py
    used, extra = {}, {}
    for f, w in sources(P).items():
        body = re.sub(r'(?m)^\s*%.*$', '', open(f).read())
        for m in VAL.finditer(body):
            k, v = m.group(1), m.group(2)
            if k.startswith(EXCLUDE): raise SystemExit(f'excluded key printed: {k} in {f}')
            if k in flat: used.setdefault(k, set()).add(w)
            else: extra.setdefault((k, v), set()).add(w)
    order = ('article', 'appendix')
    rows = [(k, flat[k], 'flat', ';'.join(x for x in order if x in used.get(k, ()))) for k in sorted(flat) if not k.startswith(EXCLUDE)]
    rows += [(k, v, 'json' if norm(v) in alln else 'unverified', ';'.join(x for x in order if x in ws)) for (k, v), ws in sorted(extra.items())]
    s7 = io.StringIO(); w = csv.writer(s7, lineterminator='\n'); w.writerow(('key', 'value', 'status', 'printed_in')); w.writerows(rows)
    s7b = io.StringIO(); w = csv.writer(s7b, lineterminator='\n'); w.writerow(('path', 'value'))
    for b in BLOCKS:
        w.writerows(leaves(V[b], b))
    n_flat = sum(1 for r in rows if r[2] == 'flat'); n_excl = sum(1 for k in flat if k.startswith(EXCLUDE))
    assert n_flat == len(flat) - n_excl and all(flat[r[0]] == r[1] for r in rows if r[2] == 'flat')
    assert not any(r[0].startswith(EXCLUDE) for r in rows) and not re.search(r'(?m)^(time|throughput)', s7b.getvalue())
    info = dict(flat_keys=len(flat), excluded=n_excl, rows_flat=n_flat, rows_json=sum(r[2] == 'json' for r in rows), rows_unverified=sum(r[2] == 'unverified' for r in rows), rows_nonflat=s7b.getvalue().count('\n') - 1)
    return s7.getvalue(), s7b.getvalue(), info
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--check']
    if '--values' in a: i = a.index('--values'); VALUES = a[i + 1]; del a[i:i + 2]
    if len(a) != 2: sys.exit(__doc__)
    out = a[0]; P = a[1].rstrip('/')
    s7, s7b, info = build(P); bad = 0
    for name, text in (('S7_checked_values.csv', s7), ('S7b_values_nonflat.csv', s7b)):
        path = os.path.join(out, name)
        if '--check' in sys.argv:
            ok = os.path.exists(path) and open(path).read() == text; bad += not ok; print(name, 'identical' if ok else 'DIFFERS')
        else:
            os.makedirs(out, exist_ok=True); open(path, 'w').write(text)
        print(name, 'sha256', hashlib.sha256(text.encode()).hexdigest())
    print(info); sys.exit(1 if bad else 0)
