#!/usr/bin/env python3
"""Check of the values printed in the manuscript sources against the values file (reads the .tex files and the values JSON
only; prints keys and printed values, never report text).
Every \\val{key}{value} of PAPER_DIR/main.tex, PAPER_DIR/appendix.tex and the files they input (comment lines
   ignored; a file that neither of them inputs is not read): if key is a flat key of the values JSON, the printed value must equal it (after
   removing $, braces, thin spaces and LaTeX minus forms); otherwise the printed value must occur somewhere in the JSON
   (reported as 'unverified' when it does not).
Prints a report whose first line counts the macros, hard mismatches, unverified macros and macros without a flat key; exit 1 if there is a hard mismatch.
  check_paper.py PAPER_DIR [--values FILE]   (default --values $JUN_WORK/results/JUN2/PAPER_VALUES_JUN2R.json)"""
import os, sys, re, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
ap = argparse.ArgumentParser(description='check the \\val macros of the manuscript sources against the values file')
ap.add_argument('paper_dir', help='manuscript folder (main.tex, appendix.tex and the files they input)')
ap.add_argument('--values', default=os.path.join(_paths.WORK, 'results', 'JUN2', 'PAPER_VALUES_JUN2R.json'))
a = ap.parse_args()
P = a.paper_dir
V = json.load(open(a.values))
flat = V['flat']
def strings(o, out):
    if isinstance(o, dict): [strings(v, out) for v in o.values()]
    elif isinstance(o, list): [strings(v, out) for v in o]
    elif o is not None: out.add(str(o))
    return out
ALL = strings({k: v for k, v in V.items() if k != 'flat'}, set()) | set(flat.values())
norm = lambda s: re.sub(r'\\textminus|−|--', '-', re.sub(r'[\s$]|\\[,;!]|\\\s|[{}]', '', s)).replace('\\%', '%')
ALLN = {norm(x) for x in ALL}
def sources(P):
    """The article (main.tex) and the online appendix (appendix.tex) with every file that they input: {path: 'article' or 'appendix'}."""
    out = {}
    def visit(f, w):
        if f in out or not os.path.exists(f): return
        out[f] = w
        for g in re.findall(r'\\(?:input|include)\{([^{}]+)\}', re.sub(r'(?m)(?<!\\)%.*$', '', open(f).read())): visit(os.path.join(P, g if g.endswith('.tex') else g + '.tex'), w)
    for f, w in (('main.tex', 'article'), ('appendix.tex', 'appendix')): visit(os.path.join(P, f), w)
    return out
files = sources(P)
if not files: sys.exit(f'check_paper: no main.tex or appendix.tex in {P}')
VAL = re.compile(r'\\val\{([^{}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}')
hard, unverified, n, nokey = [], [], 0, 0
for f in files:
    t = open(f).read(); body = re.sub(r'(?m)^\s*%.*$', '', t)
    for m in VAL.finditer(body):
        n += 1; k, v = m.group(1), m.group(2)
        if k in flat:
            if norm(v) != norm(flat[k]): hard.append((os.path.basename(f), k, v, flat[k]))
        else:
            nokey += 1
            if norm(v) not in ALLN: unverified.append((os.path.basename(f), k, v))
print(f'\\val macros: {n}; hard mismatches {len(hard)}; unverified {len(unverified)}; without a flat key {nokey}')
for x in hard: print('MISMATCH', x)
for x in unverified[:80]: print('UNVERIFIED', x)
sys.exit(1 if hard else 0)
