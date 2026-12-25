#!/usr/bin/env python3
"""Figure fig:qual of the article (Figure 4). Panel (a): per benchmark, the pairs on which one evaluator alone is closer than 0.5 to the
radiologists' count, among the pairs that a whole-number count can match (k_qual6.py; counts only). Panel (b): the RadEvalX pair on which JUN is
farthest from the radiologists (k_qual3.py), with the errors of every evaluator. The only report text printed is that RadEvalX pair (IU X-ray reports,
CC BY-NC-SA 4.0); no MIMIC-CXR text is read or printed.
Highlights in the reports show JUN's trace judgments by error kind (the radiologists' categories: false finding, omitted finding, wrong location,
wrong severity or certainty, wrong comparison) or as correct; the phrase of each item is listed in the
spans sidecar (--spans) (checked: it must occur in its sentence,
without overlap; a fourth key element numbers a finding that occurs more than once in a sentence). Every other mark is computed: a list item's
anchors are the sentences its quotes come from (normalized containment, else a word overlap of at least 0.6), RadMatch's are those of its two
findings (run_radmatch.errors); counts per category come from the JSON (bold = within 0.5 of the radiologists' count).
The sidecar holds report phrases, so it is kept with the qualitative inputs and is not part of this repository. Its format:
  {"worst": [[["R", 1, "<finding>"], ["<phrase in the reference sentence>", "<phrase in the linked candidate sentence>" | null]],
             [["R", 2, "<finding>", 2], [...]], ...]}
one entry per trace item of positive weight and per MATCH item of JUN on the pair (key: side, sentence, finding[, k]).
  mk_fig_qual.py [--unique qual/JUN2_qual/unique_hits_v2.json] [--in qual/JUN2_qual/radevalx_examples_v2.json]
                 [--spans qual/JUN2_qual/fig_qual_spans.json] [--fig qual/JUN2_qual/paper/fig_qual.tex]
  (defaults under $JUN_WORK). The output holds report sentences, so it stays in the qual/ zone; the script refuses a file under
  $JUN_WORK/results."""
import os, re, sys, json, argparse, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
IN, UNIQUE, SPANSF, FIG = (f'{WORK}/qual/JUN2_qual/{x}' for x in ('radevalx_examples_v2.json', 'unique_hits_v2.json', 'fig_qual_spans.json', 'paper/fig_qual.tex'))
ORDER = ['jun', 'q36_enum', 'g31_enum', 'q122_enum', 'radmatch_count', 'gptossl_enum', 'q27_enum', 'hua27_enum', 'crepe']
NAME = {'jun': '\\textbf{JUN (ours)}', 'q36_enum': 'Qwen3.6-27B', 'g31_enum': 'Gemma 4 31B-it', 'q122_enum': 'Qwen3.5-122B-A10B',
        'radmatch_count': 'RadMatch', 'gptossl_enum': 'gpt-oss-120b (low)', 'q27_enum': 'Qwen3.8-27B (teacher)',
        'hua27_enum': 'HuatuoGPT-3-27B', 'crepe': 'CREPE'}
# JUN's trace items of positive weight and its MATCH items -> (phrase in the reference sentence, phrase in the linked candidate
# sentence or None), per example role
SPANS = {}                                   # filled from the sidecar (--spans)


def load_spans(path):
    """{role: {(side, sentence, finding[, k]): (reference phrase, candidate phrase or None)}} from the spans sidecar."""
    with open(path) as f: d = json.load(f)
    return {role: {tuple(k): (v[0], v[1]) for k, v in rows} for role, rows in d.items()}


# Error kinds: the radiologists' own categories, as GREEN, ReXVal, CREPE and FineRadScore name them in their examples (ReXVal's
# six, with the two comparison categories joined and RadEvalX's uncertainty counted with severity, as JUN's ontology does), plus
# 'correct' for a statement both reports make (a MATCH, present or absent). Colors: those article Figure 1 gives the matching
# trace statuses (Okabe-Ito): ADDED purple, MISSING vermilion, LOCATION blue, SEVERITY orange, TEMPORAL yellow, MATCH green.
KINDS = ['false', 'omitted', 'location', 'severity', 'comparison']
KLABEL = {'false': 'false finding', 'omitted': 'omitted finding', 'location': 'wrong location', 'severity': 'wrong severity or certainty',
          'comparison': 'wrong comparison', 'correct': 'correct'}
KCOL = {'false': 'kFA', 'omitted': 'kMI', 'location': 'kLO', 'severity': 'kSE', 'comparison': 'kCO', 'correct': 'kOK'}
CATIDX = {'false': [0], 'omitted': [1], 'location': [2], 'severity': [3], 'comparison': [4, 5]}     # ReXVal categories A-F
LISTKIND = {'A': 'false', 'B': 'omitted', 'C': 'location', 'D': 'severity', 'E': 'comparison', 'F': 'comparison'}
COLORS = (r'\definecolor{oPU}{HTML}{CC79A7}\definecolor{oVE}{HTML}{D55E00}\definecolor{oBL}{HTML}{0072B2}\definecolor{oOR}{HTML}{E69F00}%' '\n'
          r'\definecolor{oYE}{HTML}{F0E442}\definecolor{oBG}{HTML}{009E73}%' '\n'
          r'\colorlet{kFA}{oPU!75}\colorlet{kMI}{oVE!55}\colorlet{kLO}{oBL!35}\colorlet{kSE}{oOR!50}\colorlet{kCO}{oYE!80}\colorlet{kOK}{oBG!40}%' '\n'
          r'\providecommand{\qHL}[2]{{\setlength{\fboxsep}{0.5pt}\colorbox{#1}{\vphantom{Ay}#2}}}%' '\n'
          r'\providecommand{\qT}[2]{{\setlength{\fboxsep}{0.8pt}\colorbox{#1}{\fontsize{6.2}{7}\selectfont\bfseries\vphantom{Ay}#2}}}%' '\n'
          r'\providecommand{\qK}[1]{{\setlength{\fboxsep}{0.7pt}\fcolorbox{black!45}{white}{\fontsize{6.2}{7}\selectfont\bfseries\vphantom{Ay}#1}}}%' '\n')
ESC = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\^{}'}


def tex(s):
    return ''.join(ESC.get(c, c) for c in str(s))


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split())


def anchors(q, sents, tag):
    """Tags of the sentences a quote comes from, in order: each piece of the quote between ellipses ('...' or a single
    ellipsis character) and sentence ends, by normalized containment either way, else by a word overlap of at least 0.6
    of the piece."""
    out = []
    for piece in [p for p in re.split(r'\.\.\.|…|(?<=[.!?])\s+', q) if norm(p)]:
        nq = norm(piece)
        hit = [f'{tag}{i}' for i, s in enumerate(sents, 1) if nq in norm(s) or (norm(s) and norm(s) in nq)]
        if not hit:
            qw = set(nq.split()); hit = [f'{tag}{i}' for i, s in enumerate(sents, 1) if len(qw & set(norm(s).split())) >= 0.6 * len(qw)]
        out += [h for h in hit if h not in out]
    return sorted(out, key=lambda h: int(h[len(tag):]))


def num(v, nd=2):
    if v is None: return '--'
    v = float(v)
    if abs(v - round(v)) < 1e-9: return str(int(round(v)))
    return f'{v:.{nd}f}'.rstrip('0').rstrip('.')


def cell(v, truth, nd=2):
    s = num(v, nd)
    return f'\\textbf{{{s}}}' if v is not None and truth is not None and abs(float(v) - float(truth)) < 0.5 else s


def highlight(sent, spans):
    """sent with each (phrase, color) highlighted; phrases must occur and must not overlap."""
    marks, used = [], []
    for ph, col in spans:
        i = sent.find(ph)
        while i >= 0 and any(a < i + len(ph) and i < b for a, b in used): i = sent.find(ph, i + 1)
        assert i >= 0, f'span {ph!r} not in {sent!r}'
        used.append((i, i + len(ph))); marks.append((i, i + len(ph), col))
    out, pos = '', 0
    for a, b, col in sorted(marks):
        out += tex(sent[pos:a]) + f'\\qHL{{{col}}}{{{tex(sent[a:b])}}}'; pos = b
    return out + tex(sent[pos:])


def report_rows(ex):
    j = ex['systems']['jun']; sp = SPANS[ex['role']]; R, C = ex['reference'], ex['candidate']
    hr, hc = {i: [] for i in range(1, len(R) + 1)}, {i: [] for i in range(1, len(C) + 1)}
    seen, occ = set(), {}
    for it in j['trace_items']:
        base = (it['side'], it['sent'], it['finding']); occ[base] = occ.get(base, 0) + 1
        if it['weight'] > 0 or it['status'] == 'MATCH': col = KCOL[trace_kind(it)]
        else: continue                                   # e.g. an absent finding the candidate adds: weight 0, not shaded
        key = base + (occ[base],) if base + (occ[base],) in sp else base
        assert key in sp and key not in seen, f'no span, or one span twice, for {key}'; seen.add(key); rp, cp = sp[key]
        (hr if it['side'] == 'R' else hc)[it['sent']].append((rp, col))
        if cp is not None:
            assert it.get('link'), f'{key} has a candidate phrase but no link'; hc[it['link']].append((cp, col))
    assert seen == set(sp), f'SPANS lists items that are neither positive-weight nor MATCH trace items: {set(sp) - seen}'
    def column(sents, h, tag, title):
        paras = ''.join(f'\\par\\noindent\\hangindent=1em\\hangafter=1\\textbf{{{tag}{i}}}\\ {highlight(s, h[i])}' for i, s in enumerate(sents, 1))
        return f'\\begin{{minipage}}[t]{{0.49\\linewidth}}\\raggedright\\textit{{{title}}}{paras}\\end{{minipage}}'
    return ['\\noindent' + column(R, hr, 'R', 'Reference') + '\\hfill' + column(C, hc, 'C', 'Candidate') + '\\par\\smallskip']


W_FUSION = 0.5                               # JUN's fusion weight w (article Section 3.3)
TKIND = {'MATCH': 'correct', 'MISSING': 'omitted', 'ADDED': 'false', 'LOCATION': 'location', 'SEVERITY': 'severity',
         'CERTAINTY': 'severity', 'TEMPORAL': 'comparison'}


def trace_kind(it):
    """JUN's trace status as an error kind, by the article's ontology (Table tab:ontology): MISSING an omitted finding, ADDED a
    false finding, CONTRADICTED an omitted finding when the reference finding is present, else a false finding; LOCATION wrong
    location; SEVERITY and CERTAINTY wrong severity or certainty; TEMPORAL wrong comparison; MATCH correct."""
    if it['status'] == 'CONTRADICTED': return 'omitted' if it['polarity'] == 'present' else 'false'
    return TKIND[it['status']]


def trace_word(it):
    """The word on a trace chip: the kind, or 'certainty' for a certainty error (counted with severity)."""
    return 'certainty' if it['status'] == 'CERTAINTY' else trace_kind(it)


def check_kinds(ex):
    """The chips must reproduce JUN's own per-category counts: w * trace + (1 - w) * list, for each kind."""
    j = ex['systems']['jun']; bc = j['by_category']
    for k in KINDS:
        tr = sum(it['weight'] for it in j['trace_items'] if it['weight'] > 0 and trace_kind(it) == k)
        li = sum(1 for it in j['list_items'] if LISTKIND.get(it['category']) == k)
        assert abs(W_FUSION * tr + (1 - W_FUSION) * li - sum(bc[i] for i in CATIDX[k])) < 1e-9, (ex['role'], k, tr, li, bc)


HEAD = {'false': 'false', 'omitted': 'omitted', 'location': 'loc.', 'severity': 'sev.', 'comparison': 'comp.'}   # count-column headers
HEADW = {'false': 0.64, 'omitted': 0.8, 'location': 0.64, 'severity': 0.64, 'comparison': 0.66}                 # their widths (cm)
WORDS = ['false', 'omitted', 'location', 'severity', 'certainty', 'comparison']     # chip order in a row: the column order
WKIND = {'false': 'false', 'omitted': 'omitted', 'location': 'location', 'severity': 'severity', 'certainty': 'severity', 'comparison': 'comparison'}


def first_num(an):
    m = re.search(r'\d+', an); return int(m.group()) if m else 99


def chips(entries):
    """One chip per kind word, holding that kind's cited sentences in sentence order; a sentence cited twice shows as '×2'."""
    g = {}
    for w, an in entries: g.setdefault(w, []).append(an)
    out = []
    for w in sorted(g, key=WORDS.index):
        n = collections.Counter(g[w])
        out.append(f'\\qT{{{KCOL[WKIND[w]]}}}{{{w}}}\\,' + ', '.join(a + (f'\\,$\\times${n[a]}' if n[a] > 1 else '') for a in sorted(n, key=first_num)))
    return '\\enspace\\allowbreak '.join(out) if out else 'none'


def list_chips(items, R, C, role):
    return chips([(LISTKIND[it['category']], '/'.join(anchors(it['reference_quote'], R, 'R') + anchors(it['candidate_quote'], C, 'C')) or '--')
                  for it in items or []])


def jun_chips(j, role):
    return chips([(trace_word(it), f"{it['side']}{it['sent']}" + (f"/C{it['link']}" if it.get('link') else '')
                   + ('' if it['weight'] == 1 else f'\\,({num(it["weight"])})')) for it in j['trace_items'] if it['weight'] > 0])


def counts(e, s):
    if s == 'radmatch_count': return [sum(x[0] == k for x in e['errors']) for k in KINDS]
    v = e.get('by_category')
    return [None] * len(KINDS) if v is None else [sum(v[i] for i in CATIDX[k]) for k in KINDS]


def truth_of(ex):
    """The radiologists' counts per kind and the row's description: ReXVal's six-reader means over its six categories, or
    RadEvalX's consensus counts over its eight (its added and omitted uncertainty counted with severity)."""
    rad = ex['radiologists']
    if 'mean_by_category' in rad:
        t = rad['mean_by_category']; rt = rad['reader_totals']; assert rt and len(rt) == 6 and len(t) == 6
        return [sum(t[i] for i in CATIDX[k]) for k in KINDS], f'mean of six readers (range {num(min(rt))}--{num(max(rt))})'
    t = rad['total_by_category']; assert len(t) == 8; unc = t[6] + t[7]
    return [t[0], t[1], t[2], t[3] + unc, t[4] + t[5]], 'consensus counts'


def rows_for(ex):
    rad = ex['radiologists']; R, C = ex['reference'], ex['candidate']
    truth, desc = truth_of(ex)
    L = [f'Radiologists & {desc} & ' + ' & '.join(num(v) for v in truth) + f' & {num(rad["y_total"])}\\\\', '\\midrule']
    for s in ORDER:
        e = ex['systems'][s]; c = counts(e, s); d = float(e['score']) - float(rad['y_total']); nd = 3 if s == 'jun' else 2   # JUN: quarters
        tot = f'{cell(e["score"], rad["y_total"], nd)} (${"+" if d > 0 else "-" if d < 0 else ""}{num(abs(d), 2) if abs(d) > 1e-9 else "0"}$)'
        if s == 'jun':
            what = (f'trace: {jun_chips(e, ex["role"])}\\newline list: {list_chips(e["list_items"], R, C, ex["role"])}')
        elif s == 'radmatch_count':
            assert all(x[0] in KINDS for x in e['errors']) and len(e['errors']) == e['score'], 'an error of RadMatch without a kind'
            what = chips([(k, '/'.join(anchors(g, R, 'R') + anchors(c_, C, 'C')) or '--') for k, g, c_ in e['errors']])
        elif s == 'crepe':
            what = 'counts per error type only, no explanation'
        else:
            what = list_chips(e['items'], R, C, ex['role']) if e.get('parsed') else 'unparseable output'
        L.append(f'{NAME[s]} & {what} & ' + ' & '.join(cell(v, t, nd) for v, t in zip(c, truth)) + f' & {tot}\\\\')
    return L


def panel(ex, letter, title):
    j = ex['systems']['jun']; check_kinds(ex)
    head = [f'\\noindent\\textbf{{({letter}) {title}}} Trace count {num(j["T"])}, list count {num(j["L"])}, score {num(j["score"], 3)}.\\par\\smallskip',
            '\\noindent\\hfill' + legend_box([ex]) + '\\par\\smallskip']
    rep = report_rows(ex)
    head_k = ' & '.join(f'\\qT{{{KCOL[k]}}}{{{HEAD[k]}}}' for k in KINDS)     # the count columns, keyed like the chips and the key
    tab = ['\\noindent\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}p{2.45cm}>{\\raggedright\\arraybackslash}X'
           + ''.join(f'>{{\\centering\\arraybackslash}}p{{{HEADW[k]}cm}}' for k in KINDS) + '>{\\centering\\arraybackslash}p{1.5cm}@{}}',
           '\\toprule', f'System & Errors by kind (cited sentences) & {head_k} & Total ($\\Delta$)\\\\', '\\midrule']
    tab += rows_for(ex) + ['\\bottomrule', '\\end{tabularx}']
    return head + rep + tab


def legend_box(exs):
    """Legend above the reports: one colored box per kind, as on the chips, the count columns and the report words."""
    used = {trace_kind(it) for e in exs for it in e['systems']['jun']['trace_items'] if it['weight'] > 0 or it['status'] == 'MATCH'}
    assert 'correct' in used
    body = '\\enspace '.join(f'\\qT{{{KCOL[k]}}}{{{KLABEL[k]}}}' for k in KINDS + ['correct'])
    return f'{{\\setlength{{\\fboxsep}}{{2pt}}\\fcolorbox{{black!35}}{{white}}{{\\fontsize{{6.8}}{{8}}\\selectfont {body}}}}}'


SETS = [('rexval200', 'ReXVal'), ('radevalx100', 'RadEvalX'), ('expert624', 'RadEval Expert')]


def unique_panel(path, letter):
    """Panel (a): per benchmark, the pairs on which one evaluator alone is within 0.5 of the radiologists' count, among the
    pairs with at least one error whose target a whole number can match (k_qual6.py; aggregates only, no report text)."""
    d = json.load(open(path)); assert d['systems'] == ORDER
    S = {k: d['sets'][k] for k, _ in SETS}
    top = {k: max(S[k]['unique_hits'].values()) for k, _ in SETS}
    def c(k, s):
        v = S[k]['unique_hits'][s]; return f'\\textbf{{{v}}}' if v == top[k] and v > 0 else str(v)
    L = [f'\\noindent\\textbf{{({letter}) Pairs on which one evaluator alone is closer than half an error to the radiologists.}}\\par\\smallskip',
         '\\noindent\\begin{tabular}{@{}l' + 'r' * len(SETS) + '@{}}', '\\toprule',
         'Evaluator & ' + ' & '.join(n for _, n in SETS) + '\\\\', '\\midrule']
    L += [f'{NAME[s]} & ' + ' & '.join(c(k, s) for k, _ in SETS) + '\\\\' for s in ORDER]
    L += ['\\midrule', 'Pairs counted & ' + ' & '.join(str(S[k]['n_reachable']) for k, _ in SETS) + '\\\\', '\\bottomrule', '\\end{tabular}\\par\\medskip']
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', default=IN); ap.add_argument('--unique', default=UNIQUE)
    ap.add_argument('--spans', default=SPANSF, help='spans sidecar (report phrases)'); ap.add_argument('--fig', default=FIG)
    a = ap.parse_args(); res, out = os.path.realpath(os.path.join(WORK, 'results')), os.path.realpath(a.fig)
    if out.startswith(res + os.sep): sys.exit('mk_fig_qual: the figure holds report text; write it outside the results folder')
    d = json.load(open(a.inp)); ex = {e['role']: e for e in d['examples']}; assert 'worst' in ex and d['systems'] == ORDER
    if ex['worst']['systems']['radmatch_count'].get('errors') is None:
        sys.exit("mk_fig_qual: the errors of RadMatch are missing; run k_qual3.py while the work folder of RadMatch's run on dev924 (private/B_official/work/) exists")
    if a.spans: SPANS.update(load_spans(a.spans))
    F = ['% Figure fig:qual: generated by mk_fig_qual.py from the counts of k_qual6.py (aggregates only) and the RadEvalX pair of k_qual3.py (IU X-ray, CC BY-NC-SA 4.0). '
         'No MIMIC-CXR report text. Do not edit by hand.',
         '\\begin{figure}[tbp]', COLORS + '%', '\\begingroup\\sffamily\\raggedright\\fontsize{7.2}{8.4}\\selectfont\\setlength{\\tabcolsep}{2pt}%']
    F += unique_panel(a.unique, 'a') + panel(ex['worst'], 'b', "JUN's largest miss.")
    F += ['\\endgroup',
          '\\Description{Two panels. Panel (a) is a table: for ReXVal, RadEvalX and RadEval Expert, the number of report pairs on which '
          'each of nine evaluators, JUN included, is the only one closer than half an error to the radiologists. Panel (b) shows a reference '
          'and a candidate chest X-ray report with phrases shaded by JUN\'s judgment: ' + ', '.join(KLABEL[k] for k in KINDS) + ' or '
          'correct; below, a table lists for the radiologists, JUN and eight other evaluators the errors each reported, grouped by kind '
          'with the sentences cited, their counts by kind and the total.}',
          '\\caption{(a)~Among the pairs with a radiologists\' count of at least 1, the number on which one of the nine evaluators alone came closer than 0.5 to '
          'this count (bold: most per benchmark); on ReXVal, pairs whose six-radiologist mean ends in .5 are left out. '
          '(b)~The RadEvalX pair~\\citep{calamida2024radevalx} (IU X-ray reference~\\citep{demnerfushman2016iuxray}, generated '
          'candidate; CC BY-NC-SA 4.0) where JUN is farthest from the radiologists, chosen post hoc (Section~\\ref{sec:results-qual}). Shaded: '
          'JUN\'s trace, except normal findings that are omitted or added (weight~0). (0.5): half weight (uncertain finding). Bold: less than 0.5 from the '
          'radiologists\' count; $\\Delta$: difference from their total. JUN: mean of its trace count and its list count.}', '\\label{fig:qual}', '\\end{figure}']
    os.makedirs(os.path.dirname(out), exist_ok=True); open(a.fig, 'w').write('\n'.join(F) + '\n'); print('wrote', a.fig)


if __name__ == '__main__':
    main()
