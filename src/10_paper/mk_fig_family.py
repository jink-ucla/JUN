#!/usr/bin/env python3
"""Figure fig:family of the article (Figure 3: the eight tested comparisons as a forest plot), from the values file (flat keys r6.holm.*,
r6.mean.<s>.{d,dci}, r6.<set>.<s>.d, r6.loo5.*). A group row shows the member closest to JUN on the mean, with this member's difference on every
benchmark; a marker is filled where the comparison was shown (p <= level).
  mk_fig_family.py [--values PAPER_VALUES_JUN2R.json] [--out fig_family.tex]   (defaults: $JUN_WORK/results/JUN2 and $JUN_WORK/results/paper/figures)"""
import os, sys, json, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
VALUES, OUT = os.path.join(_paths.RES, 'JUN2', 'PAPER_VALUES_JUN2R.json'), os.path.join(_paths.RES, 'paper', 'figures', 'fig_family.tex')
ap = argparse.ArgumentParser(); ap.add_argument('--values', default=VALUES); ap.add_argument('--out', default=OUT); a = ap.parse_args()
V = json.load(open(a.values))['flat']
SETS = ('rexval200', 'radevalx100', 'expert624')

def num(s):
    s = str(s).strip().replace('−', '-')
    if s.startswith('<'): return float(s[1:]) / 2
    return float(s)

def ci(s):
    lo, hi = [num(x) for x in s.strip('[]').split(',')]; return lo, hi

def mathminus(s):
    return str(s).replace('-', '$-$')

def tick(t, fmt):
    return '0' if t == 0 else mathminus(format(t, fmt))

# (hypothesis, label, the system whose interval the numeric table prints for the mean, per-set systems)
ROWS_A = [('H6', 'non-inferior to four LLM judges', 'g31_enum', True),
          ('H2', 'non-inferior to its teacher', 'q27_enum', True),
          ('H5', 'above a held-out radiologist', None, False),
          ('H3', 'above its trace adapter alone', 'jun_trace', False),
          ('H4', 'above two averaged list adapters', 'two_list', False)]
ROWS_B = [('H1', 'above its untuned backbone', 'q4b_ev', False),
          ('H7', 'above four trained evaluators', 'crepe', False),
          ('H8', 'above nine text metrics', 'temporal', False)]
# group rows: the member closest to JUN on the mean, named in the label (checked in row())
MEMBER = {'H6': ('g31_enum', 'Gemma 4 31B-it', ('g31_enum', 'q122_enum', 'l70_enum', 'ls32_enum')), 'H7': ('crepe', 'CREPE', ('crepe', 'green_count', 'gema_score', 'crimson_score')),
          'H8': ('temporal', 'Temporal F1', ('temporal', 'chexbert', 'srrbert', 'bleu', 'rougel', 'bertscore', 'radeval_bertscore', 'radgraph', 'ratescore'))}

def row(h, sysk):
    p, lev = V[f'r6.holm.{h}.p'], V[f'r6.holm.{h}.level']; est = V['r6.loo5.total_pooled.diff'] if h == 'H5' else V[f'r6.mean.{sysk}.d']
    c = V['r6.loo5.total_pooled.diff_ci'] if h == 'H5' else V[f'r6.mean.{sysk}.dci']; conf = num(p) <= num(lev)
    if h in MEMBER: assert min(MEMBER[h][2], key=lambda s: num(V[f'r6.mean.{s}.d'])) == sysk, h        # the closest member of the group
    else: assert est == V[f'r6.holm.{h}.est'], h
    sets = []
    if h != 'H5':
        for s in SETS:
            e = V[f'r6.{s}.{sysk}.d']; ps = V[f'r6.holm.{h}_{s}.p']; ls = V.get(f'r6.holm.{h}_{s}.level')
            sets.append((s, num(e), bool(conf and ls not in (None, '--') and num(ls) > 0 and num(ps) <= num(ls))))
    return dict(h=h, est=num(est), est_s=est, ci=ci(c), ci_s=c, conf=conf, sets=sets)

LABW, PLOTW, TXTW, ROWH = 5.6, 5.3, 2.6, 0.70     # cm: label column, plot, text column, row height
UP = 0.17; LANE = {'rexval200': -0.05, 'radevalx100': -0.17, 'expert624': -0.285}     # cm from the middle of the row: the mean and its interval; each benchmark has its own lane, so that close values stay visible
MARK = {'rexval200': 'circle', 'radevalx100': 'triangle', 'expert624': 'square'}

LABELS = {x[0]: x[1] for x in ROWS_A + ROWS_B}


def member_label(h):
    return f'\\ {{\\fontsize{{6.4}}{{7.4}}\\selectfont\\textcolor{{black!55}}{{\\mbox{{({MEMBER[h][1]})}}}}}}'


LEGEND = ('\\tikz[baseline=-0.6ex]\\node[diamond, draw=sJUNf, fill=sJUNf, inner sep=0pt, minimum size=2.4mm]{};\\,mean\\quad '
          '\\tikz[baseline=-0.6ex]\\node[circle, draw=black!70, inner sep=0pt, minimum size=1.7mm]{};\\,ReXVal\\quad '
          '\\tikz[baseline=-0.6ex]\\node[triangle, draw=black!70, inner sep=0pt, minimum size=2mm]{};\\,RadEvalX\\quad '
          '\\tikz[baseline=-0.6ex]\\node[square, draw=black!70, inner sep=0pt, minimum size=1.7mm]{};\\,RadEval Expert\\quad '
          'filled or \\tikz[baseline=-0.4ex]\\draw[sJUNf, line width=0.9pt] (0,0.04) -- (0.06,-0.04) -- (0.18,0.12);: shown')


def panel(rows, xmin, xmax, ticks, fmt, title, y0, margin=None, legend=False):
    X = lambda v: LABW + (v - xmin) / (xmax - xmin) * PLOTW
    n = len(rows); top = y0; bottom = y0 - (n + 0.2) * ROWH
    out = [f'\\node[anchor=west, font=\\sffamily\\bfseries\\fontsize{{7.4}}{{8.6}}\\selectfont] at (0,{top + 0.42:.3f}) {{{title}}};']
    if legend:      # one framed line at the top right, as in Figure 2
        out.append(f'\\node[anchor=east, draw=black!35, rounded corners=1pt, inner sep=2pt, font=\\sffamily\\fontsize{{6.6}}{{7.6}}\\selectfont] '
                   f'at ({LABW + PLOTW + TXTW:.3f},{top + 0.42:.3f}) {{{LEGEND}}};')
    for i in range(n):      # row bands first, so the zero and margin lines and the margin label stay visible
        if i % 2 == 0:
            yb = top - (i + 0.5) * ROWH
            out.append(f'\\fill[black!4] (0,{yb - ROWH / 2:.3f}) rectangle ({LABW + PLOTW + TXTW:.3f},{yb + ROWH / 2:.3f});')
    out += [
           f'\\draw[black!45, line width=0.4pt] ({X(xmin):.3f},{bottom:.3f}) -- ({X(xmax):.3f},{bottom:.3f});']
    for t in ticks:
        out.append(f'\\draw[black!45, line width=0.4pt] ({X(t):.3f},{bottom:.3f}) -- ({X(t):.3f},{bottom - 0.07:.3f}) node[below, font=\\sffamily\\fontsize{{6.6}}{{7.6}}\\selectfont, inner sep=1.5pt] {{{tick(t, fmt)}}};')
    out.append(f'\\draw[black!60, line width=0.5pt] ({X(0):.3f},{top + 0.12:.3f}) -- ({X(0):.3f},{bottom:.3f});')
    if margin is not None:
        out.append(f'\\draw[sMargin, dashed, line width=0.6pt] ({X(margin):.3f},{top + 0.12:.3f}) -- ({X(margin):.3f},{bottom:.3f});')
        # label left of the dashed line inside the first row (the plot is empty there; the legend sits on the title line)
        out.append(f'\\node[anchor=east, font=\\sffamily\\fontsize{{6.4}}{{7.4}}\\selectfont, text=sMargin, inner sep=1pt] at ({X(margin) - 0.06:.3f},{top - 0.5 * ROWH:.3f}) {{margin $-0.03$}};')
    for i, r in enumerate(rows):
        y = top - (i + 0.5) * ROWH
        lab = LABELS[r['h']]
        if r['h'] in MEMBER: lab += member_label(r['h'])
        out.append(f'\\node[anchor=west, font=\\sffamily\\fontsize{{7.2}}{{8.4}}\\selectfont, text width={LABW - 0.15:.2f}cm, align=left] at (0,{y:.3f}) {{{lab}}};')
        lo, hi = r['ci']
        out.append(f'\\draw[sJUNf, line width=1.3pt] ({X(max(lo, xmin)):.3f},{y + UP:.3f}) -- ({X(min(hi, xmax)):.3f},{y + UP:.3f});')
        for s, e, c in r['sets']:
            out.append(f'\\node[{MARK[s]}, draw=black!70, fill={"black!70" if c else "white"}, inner sep=0pt, minimum size={1.4 if MARK[s] != "triangle" else 1.75}mm, line width=0.4pt] at ({X(e):.3f},{y + LANE[s]:.3f}) {{}};')
        out.append(f'\\node[diamond, draw=sJUNf, fill={"sJUNf" if r["conf"] else "white"}, inner sep=0pt, minimum size=2.7mm, line width=0.8pt] at ({X(r["est"]):.3f},{y + UP:.3f}) {{}};')
        cis = mathminus(r['ci_s'])
        est = mathminus(r['est_s'])
        out.append(f'\\node[anchor=west, font=\\sffamily\\fontsize{{6.8}}{{8}}\\selectfont] at ({LABW + PLOTW + 0.03:.3f},{y:.3f}) {{{est} {cis}}};')
        if r['conf']: e = LABW + PLOTW + TXTW; out.append(f'\\draw[sJUNf, line width=0.9pt] ({e - 0.23:.3f},{y:.3f}) -- ({e - 0.17:.3f},{y - 0.08:.3f}) -- ({e - 0.05:.3f},{y + 0.08:.3f});')
    return out, bottom

A_rows = [row(h, s) for h, _, s, _ in ROWS_A]; B_rows = [row(h, s) for h, _, s, _ in ROWS_B]
lo_a = min(min(r['ci'][0] for r in A_rows), min(e for r in A_rows for _, e, _ in r['sets']))
hi_a = max(max(r['ci'][1] for r in A_rows), max(e for r in A_rows for _, e, _ in r['sets']))
assert -0.10 <= lo_a and hi_a <= 0.10, (lo_a, hi_a)
hi_b = max(max(r['ci'][1] for r in B_rows), max(e for r in B_rows for _, e, _ in r['sets']))
assert hi_b <= 0.55, hi_b
L = ['% Figure fig:family: generated by mk_fig_family.py from results/JUN2/PAPER_VALUES_JUN2R.json. Do not edit by hand.',
     '\\definecolor{sJUNf}{HTML}{1F5FA8}\\definecolor{sMargin}{HTML}{B4540E}%',
     '\\begin{tikzpicture}[x=1cm, y=1cm]']
pa, ba = panel(A_rows, -0.10, 0.10, [-0.10, -0.05, 0, 0.05, 0.10], '.2f', '(a) Differences near zero', 0.0, margin=-0.03, legend=True)
L += pa
pb, bb = panel(B_rows, 0.0, 0.55, [0, 0.1, 0.2, 0.3, 0.4, 0.5], '.1f', '(b) Comparisons with weaker systems', ba - 1.05)
L += pb
yl = bb - 0.78
L.append(f'\\node[anchor=west, font=\\sffamily\\fontsize{{6.8}}{{8}}\\selectfont] at ({LABW:.3f},{yl:.3f}) {{Difference in mean $\\tau_b$, JUN minus the other system}};')
L.append('\\end{tikzpicture}')
txt = '\n'.join(L) + '\n'
txt = txt.replace('[triangle,', '[regular polygon, regular polygon sides=3,').replace('[square,', '[rectangle,')
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); open(a.out, 'w').write(txt)
print('wrote', a.out, '| shown:', {r['h']: r['conf'] for r in A_rows + B_rows})
