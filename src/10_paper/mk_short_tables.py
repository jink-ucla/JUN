#!/usr/bin/env python3
"""mk_short_tables.py -- writes the four generated tables of the online appendix (appendix.pdf).

  sections/appendix_short_tab_coverage.tex   Table D.3  evaluators with unparsed outputs, compared with JUN on the pairs both parsed
  sections/appendix_short_tab_systems.tex    Table E.2  every evaluator with every reading, and the parts of JUN (two floats)
  sections/appendix_short_tab_seeds.tex      Table E.4  the nine seed pairs and the options that JUN does not use
  sections/appendix_short_tab_category.tex   Table E.5  agreement per error category on ReXVal

  mk_short_tables.py [PAPER_DIR] [--out-dir DIR] [--values FILE] [--check]
  PAPER_DIR  the folder of the article's LaTeX source, which is not part of this repository; the files go to PAPER_DIR/sections
  --out-dir  another folder for the four files (default without PAPER_DIR: $JUN_WORK/results/paper/sections)
  --values   the values file (default: $JUN_WORK/results/JUN2/PAPER_VALUES_JUN2R.json)
  --check    write nothing; exit 1 if a file on disk differs from what the script would write

Every number is written as \\val{key}{value} with the value string of the block "flat" of the values file; a leading minus
sign is written $-$. No value is typed in this script. A missing key is an error, except the four cells that have no value by
construction (JUN's two difference cells and the within-reference cells of the reference sentence count), which print "--".
The script stops if a statement that these tables or the text of Section D.3 rest on does not hold (function checks()).
All other tables of the article and the appendix are written in the section files, with \\val macros that check_paper.py
compares with the values file."""
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402

DEFAULT_OUT = os.path.join(_paths.RES, 'paper', 'sections')
DEFAULT_VALUES = os.path.join(_paths.RES, 'JUN2', 'PAPER_VALUES_JUN2R.json')

SETS = ['rexval200', 'radevalx100', 'expert624']
SET_NAME = {'rexval200': 'ReXVal', 'radevalx100': 'RadEvalX', 'expert624': 'RadEval Expert'}
FLOOR = 0.99          # readings below this parsed share on a benchmark carry a double dagger and are rows of Table D.3

# ---------------------------------------------------------------------------------------------------------------------
# Rows of Table E.2: group, system key, printed name and marks of every row.
# Marks: * = part of a tested comparison (Table E.1); dd = below FLOOR on a benchmark (printed as a double dagger).
# ---------------------------------------------------------------------------------------------------------------------
E2_GROUPS = [
    ('enum', 1, 'JUN and the LLM judges with the enumeration prompt'),
    ('direct', 1, 'LLM judges with the direct-count prompt'),
    ('trained', 2, 'RadMatch and trained evaluators'),
    ('text', 2, 'Text metrics and sentence counts'),
    ('parts', 2, 'Parts of JUN, teacher and untuned backbone'),
]
E2_SORTED = ('direct', 'trained', 'text')      # groups in descending order of the mean (in 'enum', JUN comes first)
E2_ROWS = [  # (group, system key, printed name, marks)
    ('enum', 'jun', 'JUN', ''),
    ('enum', 'q36_enum', 'Qwen3.6-27B', ''),
    ('enum', 'g31_enum', 'Gemma 4 31B-it', '*'),
    ('enum', 'q122_enum', 'Qwen3.5-122B-A10B', '*'),
    ('enum', 'gptossl_enum', 'gpt-oss-120b (low effort)', ''),
    ('enum', 'l70_enum', 'Llama-3.3-70B-Instruct', '*'),
    ('enum', 'hua27_enum', 'HuatuoGPT-3-27B', ''),
    ('enum', 'ls32_enum', 'Lingshu-32B', '*'),
    ('enum', 'q32_enum', 'Qwen3-32B', ''),
    ('enum', 'q14b_enum', 'Qwen3-14B', ''),
    ('enum', 'g26_enum', 'Gemma 4 26B-A4B', ''),
    ('enum', 'mg27_enum', 'MedGemma-27B-text', 'dd'),
    ('enum', 'r1d32_enum', 'DeepSeek-R1-Distill-Qwen-32B', 'dd'),
    ('enum', 'q8b_enum', 'Qwen3-8B', ''),
    ('enum', 'nem120_enum', 'Nemotron-3-Super-120B-A12B', 'dd'),
    ('enum', 'mg15_enum', 'MedGemma-1.5-4B', 'dd'),
    ('enum', 'gptossh_enum', 'gpt-oss-120b (high effort)', 'dd'),
    ('direct', 'q36_direct', 'Qwen3.6-27B', ''),
    ('direct', 'g31_direct', 'Gemma 4 31B-it', ''),
    ('direct', 'q122_direct', 'Qwen3.5-122B-A10B', ''),
    ('direct', 'q27_direct', 'Qwen3.8-27B (teacher)', ''),
    ('direct', 'ls32_direct', 'Lingshu-32B', ''),
    ('direct', 'gptossl_direct', 'gpt-oss-120b (low effort)', ''),
    ('direct', 'l70_direct', 'Llama-3.3-70B-Instruct', ''),
    ('direct', 'q32_direct', 'Qwen3-32B', ''),
    ('direct', 'q14b_direct', 'Qwen3-14B', ''),
    ('direct', 'g26_direct', 'Gemma 4 26B-A4B', ''),
    ('direct', 'r1d32_direct', 'DeepSeek-R1-Distill-Qwen-32B', 'dd'),
    ('direct', 'q8b_direct', 'Qwen3-8B', ''),
    ('direct', 'mg27_direct', 'MedGemma-27B-text', ''),
    ('direct', 'nem120_direct', 'Nemotron-3-Super-120B-A12B', 'dd'),
    ('direct', 'mg15_direct', 'MedGemma-1.5-4B', ''),
    ('direct', 'hua27_direct', 'HuatuoGPT-3-27B', ''),
    ('direct', 'gptossh_direct', 'gpt-oss-120b (high effort)', 'dd'),
    ('trained', 'radmatch_count', 'RadMatch (all errors)', ''),
    ('trained', 'crimson_count', 'CRIMSON (error count)', 'dd'),
    ('trained', 'crepe', 'CREPE', '*'),
    ('trained', 'crimson_wcount', 'CRIMSON (severity-weighted count)', 'dd'),
    ('trained', 'green_sig_all', 'GREEN (significant errors)', ''),
    ('trained', 'green_count', 'GREEN (all errors)', '*'),
    ('trained', 'radmatch_ser', 'RadMatch (significant errors)', ''),
    ('trained', 'medval_risk', 'MedVAL-4B (risk level)', ''),
    ('trained', 'medval_count', 'MedVAL-4B (error count)', ''),
    ('trained', 'green_score', 'GREEN (score)', ''),
    ('trained', 'crimson_score', 'CRIMSON (score)', '*,dd'),
    ('trained', 'c2e_score', 'chest2err (score)', ''),
    ('trained', 'gema_score', 'GEMA-Score (score)', '*'),
    ('text', 'nref', 'reference sentence count', ''),
    ('text', 'temporal', 'Temporal F1', '*'),
    ('text', 'chexbert', 'CheXbert', '*'),
    ('text', 'srrbert', 'SRR-BERT', '*'),
    ('text', 'ncand', 'candidate sentence count', ''),
    ('text', 'ratescore', 'RaTEScore', '*'),
    ('text', 'rougel', 'ROUGE-L', '*'),
    ('text', 'radgraph', 'RadGraph F1 (partial)', '*'),
    ('text', 'radeval_bertscore', 'RadEval-BERTScore', '*'),
    ('text', 'bertscore', 'BERTScore', '*'),
    ('text', 'bleu', 'BLEU', '*'),
    ('parts', 'jun_trace', 'trace adapter alone', '*'),
    ('parts', 'jun_list', 'list adapter alone', ''),
    ('parts', 'jun_p0', 'JUN, trace errors counted as 1', ''),
    ('parts', 'two_list', 'two list adapters', '*'),
    ('parts', 'two_trace', 'two trace adapters', ''),
    ('parts', 'q4b_ev', 'untuned backbone, exp.\\ count', '*'),
    ('parts', 'q4b_enum', 'untuned backbone, enumeration', 'dd'),
    ('parts', 'q4b_direct', 'untuned backbone, direct count', ''),
    ('parts', 'q27_enum', 'teacher, enumeration', '*'),
    ('parts', 'q27_enum_mean3', 'teacher, enumeration (3-run mean)', ''),
    ('parts', 'gold_pipeline', 'trace-target pipeline (27B)', ''),
    ('parts', 'teacher_ens', "mean of that and the teacher's list", ''),
]
E2_TABCOLSEP = '1.4pt'                         # column padding of Table E.2 (1.2pt if a later value makes a part too wide)
E2_NO_WITHIN = ('nref',)                       # constant within a reference: no within-reference value
E2_NAME = {s: n for _, s, n, _ in E2_ROWS}
TESTED = {s for _, s, _, m in E2_ROWS if '*' in m.split(',')}

# Table D.3: (group line, [(system key, printed name)])
D4_GROUPS = [
    ('LLM judges', [(s, E2_NAME[s]) for s in ('gptossh_enum', 'nem120_enum', 'r1d32_enum', 'mg27_enum', 'mg15_enum')] + [('q4b_enum', 'untuned backbone')]),
    ('Trained evaluators', [(s, E2_NAME[s]) for s in ('crimson_count', 'crimson_score')]),
]
D4_ROWS = [s for _, rows in D4_GROUPS for s, _ in rows]
D4_ALSO_BELOW = ['crimson_wcount', 'gptossh_direct', 'nem120_direct', 'r1d32_direct']        # below FLOOR, named in the note
D4_NEAR = ['hua27_direct', 'mg15_direct', 'g26_enum', 'gptossl_enum', 'q14b_enum', 'medval_count']   # FLOOR <= share < 1, named in the note
D4_NEAR_OTHER = ['medval_risk']                # the same outputs as MedVAL's error count, read another way
# Section D.3 states: the interval of the difference on the common pairs includes zero in these six of the 36 comparisons
# (the first three in Table D.3, the others in the text), and JUN has the lower value in two of them
D4_ZERO = {('radevalx100', 'crimson_count'), ('rexval200', 'gptossh_enum'), ('rexval200', 'nem120_enum'),
           ('rexval200', 'gptossh_direct'), ('rexval200', 'nem120_direct'), ('expert624', 'gptossl_enum')}
D4_N, D4_JUN_LOWER = 36, 2
# Section D.3 also states that no stratified interval of these eight evaluators changes between including and excluding zero
STRATIFIED = ('g31_enum', 'q122_enum', 'l70_enum', 'ls32_enum', 'crepe', 'green_count', 'crimson_score', 'gema_score')

# Table E.4
SEEDS = ['1701', '1702', '1703']
JUN_SEEDS = ('1702', '1703')                   # trace seed, list seed of JUN
E4_OPTIONS = [('rej_d1_t0', 'D1: trace targets T0'), ('rej_d1_t1', 'D1: trace targets T1'), ('rej_d2_p6', 'D2: weights P6'),
              ('rej_d2_p8', 'D2: weights P8'), ('rej_d3_traceonly', 'D3: trace adapter alone'),
              ('rej_d3_d1', 'D3: one shared adapter'), ('w025', 'D5: $w=0.25$'), ('rej_d5_w075', 'D5: $w=0.75$')]

# Table E.5
E5_ROWS = [('jun', 'JUN'), ('jun_trace', 'trace adapter alone'), ('jun_list', 'list adapter alone'),
           ('q27_enum', 'Qwen3.8-27B (teacher)'), ('g31_enum', 'Gemma 4 31B-it'), ('hua27_enum', 'HuatuoGPT-3-27B')]
E5_HEAD = [('A: false', 'finding'), ('B: omitted', 'finding'), ('', 'C: location'), ('', 'D: severity'),
           ('E: added', 'comparison'), ('F: omitted', 'comparison')]           # column names, on two lines

VAL = re.compile(r'\\val\{([^{}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}')


class Tables:
    def __init__(self, values):
        self.V = json.load(open(values))
        self.flat = self.V['flat']

    # ------------------------------------------------------------------ values
    def has(self, key):
        return key in self.flat

    def raw(self, key):
        if key not in self.flat:
            sys.exit('mk_short_tables: key missing in flat: ' + key)
        return self.flat[key]

    def num(self, key):
        return float(self.raw(key))

    def ci(self, key):
        m = re.fullmatch(r'\[(-?\d+\.\d+), (-?\d+\.\d+)\]', self.raw(key))
        if not m:
            sys.exit('mk_short_tables: not an interval: %s = %s' % (key, self.raw(key)))
        return float(m.group(1)), float(m.group(2))

    @staticmethod
    def tex(value):
        """The printed form of a value string: a minus sign before a digit becomes a math minus."""
        return re.sub(r'-(?=[\d.])', '$-$', value)

    def val(self, key):
        return '\\val{%s}{%s}' % (key, self.tex(self.raw(key)))

    # ------------------------------------------------------------------ keys of a row of Table E.2
    def e2_keys(self, s):
        return (['r6.%s.%s.tau' % (st, s) for st in SETS]
                + ['r6.mean.%s.%s' % (s, f) for f in ('tau', 'ci', 'd', 'dci')]
                + ['r6.within.%s.%s.tau' % (st, s) for st in ('rexval200', 'expert624')]
                + ['r6.tauc.%s.%s.est' % (st, s) for st in SETS])

    def e2_allowed_missing(self, s):
        if s == 'jun':
            return {'r6.mean.jun.d', 'r6.mean.jun.dci'}
        if s in E2_NO_WITHIN:
            return {'r6.within.%s.%s.tau' % (st, s) for st in ('rexval200', 'expert624')}
        return set()

    # ------------------------------------------------------------------ checks: stop if a stated fact does not hold
    def checks(self):
        f, bad = self.flat, []

        def need(cond, msg):
            if not cond:
                bad.append(msg)

        low = lambda s: min(self.num('r6.%s.%s.cov' % (st, s)) for st in SETS)
        # Table E.2: distinct rows; missing keys only in the cells of e2_allowed_missing(); marks; order within the groups
        need(len({s for _, s, _, _ in E2_ROWS}) == len(E2_ROWS), 'a system has two rows in Table E.2')
        for _, s, _, marks in E2_ROWS:
            missing = {k for k in self.e2_keys(s) if k not in f}
            need(missing == self.e2_allowed_missing(s), 'Table E.2, row %s: missing keys %s' % (s, sorted(missing)))
            need((low(s) < FLOOR) == ('dd' in marks.split(',')), 'Table E.2, row %s: double dagger against the lowest parsed share %s' % (s, low(s)))
        for g in E2_SORTED:
            m = [self.num('r6.mean.%s.tau' % s) for gg, s, _, _ in E2_ROWS if gg == g]
            need(m == sorted(m, reverse=True), 'Table E.2: the group %s is not in descending order of the mean' % g)
        members = {k.split(':')[1] for b in ('ni', 'sup_members') for k in self.V[b]}
        need(TESTED == members, 'Table E.2: the asterisks are not the members of the tested comparisons: %s' % sorted(TESTED ^ members))
        # Table D.3 and its note
        rows = {s for _, s, _, _ in E2_ROWS}
        need({s for s in rows if low(s) < FLOOR} == set(D4_ROWS) | set(D4_ALSO_BELOW), 'readings below the parse floor')
        need({s for s in rows if FLOOR <= low(s) < 1} == set(D4_NEAR + D4_NEAR_OTHER), 'readings with a parsed share from the floor to below 1: %s' % sorted(s for s in rows if FLOOR <= low(s) < 1))
        for s in D4_ROWS:
            for st in SETS:
                same, d = self.has('r6.common.%s.%s.same' % (st, s)), self.has('r6.common.%s.%s.d' % (st, s))
                need(same != d and (same or self.has('r6.common.%s.%s.dci' % (st, s))), 'common-pair keys of %s on %s' % (s, st))
                need(same == (self.num('r6.%s.%s.cov' % (st, s)) == 1), 'common-pair mark of %s on %s against its parsed share' % (s, st))
        d36 = [m.groups() for k in f for m in [re.fullmatch(r'r6\.common\.(%s)\.(\w+)\.d' % '|'.join(SETS), k)] if m and m.group(2) in rows]
        zero = {(st, s) for st, s in d36 for lo, hi in [self.ci('r6.common.%s.%s.dci' % (st, s))] if lo < 0 <= hi}
        need(len(d36) == D4_N, 'the comparisons with unparsed pairs are %d, not %d' % (len(d36), D4_N))
        need(zero == D4_ZERO, 'common pairs: intervals that include zero: %s' % sorted(zero))
        need(sum(self.num('r6.common.%s.%s.d' % x) < 0 for x in d36) == D4_JUN_LOWER, 'common pairs: how often JUN has the lower value')
        # Section D.3, stratified bootstraps on RadEval Expert
        sign = lambda key: (lambda lo, hi: 1 if lo > 0 else (-1 if hi < 0 else 0))(*self.ci(key))
        for s in STRATIFIED:
            for strata in ('section', 'annotator'):
                need(sign('r6.sens.expert624.%s.%s.dci' % (strata, s)) == sign('r6.expert624.%s.dci' % s),
                     'stratified interval of %s (%s strata) against the unstratified one' % (s, strata))
        # Table E.4: the row marked JUN has JUN's values; means and ranges are those of the nine rows
        combos = [(t, l) for t in SEEDS for l in SEEDS]
        fz = 'jun_combo_%s_%s' % JUN_SEEDS
        need(all(f.get('r6.%s.%s.tau' % (st, fz)) == f.get('r6.%s.jun.tau' % st) for st in SETS)
             and f.get('r6.mean.%s.tau' % fz) == f.get('r6.mean.jun.tau'), 'the seed pair marked JUN does not have the values of JUN')
        for c, _ in E4_OPTIONS:
            need(len({self.raw('r6.agg.%s.%s.members' % (c, st)) for st in SETS}) == 1, 'run counts of %s differ between benchmarks' % c)
        for agg_key, fmt in (('r6.agg.jun_seed_combinations.mean', 'r6.mean.jun_combo_%s_%s.tau'), ('r6.agg.w025.mean', 'r6.mean.w025_%s_%s.tau')):
            need(abs(sum(self.num(fmt % c) for c in combos) / 9 - self.num(agg_key)) < 0.0011, '%s is not the mean of the nine printed values' % agg_key)
        need(self.raw('r6.agg.w025.rexval200.members') == '9' and self.raw('r6.agg.jun_seed_combinations.rexval200.members') == '9', 'not nine seed pairs')
        for st in SETS:
            vals = [self.num('r6.%s.jun_combo_%s_%s.tau' % ((st,) + c)) for c in combos]
            need(min(vals) == self.num('r6.agg.jun_seed_combinations.%s.spread_min' % st) and max(vals) == self.num('r6.agg.jun_seed_combinations.%s.spread_max' % st),
                 'range of the nine on %s' % st)
        if bad:
            sys.exit('mk_short_tables: stopped, a stated fact does not hold:\n  ' + '\n  '.join(bad))

    # ------------------------------------------------------------------ pieces of LaTeX
    @staticmethod
    def marks(m):
        if not m:
            return ''
        part = {'*': '\\ast', 'dd': '\\ddagger'}
        return '\\smash{$^{%s}$}' % ','.join(part[x] for x in m.split(','))

    @staticmethod
    def group_line(ncol, text):
        return '\\multicolumn{%d}{@{}l}{\\textit{%s}} \\\\' % (ncol, text)

    @staticmethod
    def colspec(groups, col='r'):
        """A name column and groups of value columns for tabular*: the columns of a group keep the plain column distance,
        and the width that is left over goes to the boundaries between the groups."""
        return '@{}l' + ''.join('!{\\extracolsep{\\fill}}' + col + ('!{\\extracolsep{0pt}}' + col * (n - 1) if n > 1 else '') for n in groups) + '@{}'

    @staticmethod
    def cmid(groups, sep):
        """\\cmidrule over each group of value columns, trimmed by the column padding."""
        out, a = [], 2
        for n in groups:
            out.append('\\cmidrule(l{%s}r{%s}){%d-%d}' % (sep, sep, a, a + n - 1))
            a += n
        return ''.join(out)

    @staticmethod
    def c(text, n=1):
        return '\\multicolumn{%d}{c}{%s}' % (n, text)

    # ------------------------------------------------------------------ Table D.3
    def coverage(self):
        cap = ('Evaluators with fewer than 99\\% parsed outputs on a benchmark, compared with JUN on the pairs that both parsed '
               "(LLM judges: enumeration prompt). Parsed: share of the benchmark's pairs. $d$: JUN minus the evaluator in pooled "
               "$\\tau_b$ on those pairs, with its 95\\% interval; ``$=$'': every pair parsed. Descriptive.")
        groups = [3, 3, 3]
        L = ['% Table D.3 of the online appendix: evaluators with unparsed outputs. Values: \\val macros copied by script from the values file.',
             '\\begin{table}[tb]', '\\caption{%s}' % cap, '\\label{app:redev-tab-coverage}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabular*}{\\linewidth}{%s}' % self.colspec(groups), '\\toprule',
             ' & ' + ' & '.join(self.c(SET_NAME[st], 3) for st in SETS) + ' \\\\',
             self.cmid(groups, '3pt'),
             'Evaluator & ' + ' & '.join([self.c('Parsed'), self.c('$d$'), self.c('95\\% CI')] * 3) + ' \\\\']
        for title, rows in D4_GROUPS:
            L += ['\\midrule', self.group_line(10, title)]
            for s, name in rows:
                cells = []
                for st in SETS:
                    cells.append(self.val('r6.%s.%s.cov' % (st, s)))
                    if self.has('r6.common.%s.%s.same' % (st, s)):
                        cells.append(self.c('$=$', 2))
                    else:
                        cells += [self.val('r6.common.%s.%s.d' % (st, s)), self.val('r6.common.%s.%s.dci' % (st, s))]
                L.append(name + ' & ' + ' & '.join(cells) + ' \\\\')
        # the note: the other readings below the floor, and those between the floor and 1 with their lowest parsed share
        n = lambda s: E2_NAME[s].replace(' (error count)', '')
        lowest = min(('r6.%s.%s.cov' % (st, s) for st in SETS for s in sorted(D4_NEAR)), key=self.num)
        direct, near = [n(s) for s in D4_ALSO_BELOW[1:]], [n(s) for s in D4_NEAR]
        note = ("Also below 99\\%%: CRIMSON's severity-weighted count, like its other outputs, and the direct counts of %s and %s. "
                'The direct counts of %s, and the main outputs of %s and %s parsed on at least %s of each main benchmark, but not on all pairs.'
                % (', '.join(direct[:-1]), direct[-1], ' and '.join(near[:2]), ', '.join(near[2:-1]), near[-1], self.val(lowest)))
        L += ['\\bottomrule', '\\end{tabular*}', '\\par\\smallskip{\\scriptsize\\raggedright ' + note + '\\par}', '\\end{table}']
        return L

    # ------------------------------------------------------------------ Table E.2
    def e2_row(self, s, name, marks):
        cells = []
        for k in self.e2_keys(s):
            if self.has(k):
                cells.append(self.val(k))
            elif k in self.e2_allowed_missing(s):
                cells.append('--')
            else:
                sys.exit('mk_short_tables: key missing in flat: ' + k)
        return name + self.marks(marks) + ' & ' + ' & '.join(cells) + ' \\\\'

    def e2_part(self, part, caption, label, notes):
        groups = [3, 2, 2, 2, 3]
        L = ['\\begin{table}[tb]']
        if part == 2:
            L.append('\\ContinuedFloat')
        L.append('\\caption{%s}' % caption)
        if label:
            L.append('\\label{%s}' % label)
        L += ['\\scriptsize', '\\renewcommand{\\arraystretch}{0.9}', '\\setlength{\\tabcolsep}{%s}' % E2_TABCOLSEP,
              '\\begin{tabular*}{\\linewidth}{%s}' % self.colspec(groups), '\\toprule',
              ' & ' + ' & '.join([self.c('Pooled $\\tau_b$', 3), self.c('Mean of R, X, E', 2), self.c('Difference', 2),
                                  self.c('\\makebox[0pt]{Within ref.}', 2), self.c("Stuart's $\\tau_c$", 3)]) + ' \\\\',
              self.cmid(groups, E2_TABCOLSEP),
              'System & ' + ' & '.join(self.c(x) for x in ['R', 'X', 'E', '$\\tau_b$', '95\\% CI', '$d$', '95\\% CI', 'R', 'E', 'R', 'X', 'E']) + ' \\\\']
        for g, p, title in E2_GROUPS:
            if p != part:
                continue
            L += ['\\midrule', self.group_line(13, title)]
            L += [self.e2_row(s, name, marks) for gg, s, name, marks in E2_ROWS if gg == g]
        L += ['\\bottomrule', '\\end{tabular*}']
        if notes:
            L.append('\\par\\smallskip{\\scriptsize\\raggedright ' + notes + '\\par}')
        L.append('\\end{table}')
        return L

    def systems(self):
        cap1 = ('The 32 evaluators, two sentence counts and the parts of JUN on the three benchmarks: pooled $\\tau_b$ against the '
                "primary targets on ReXVal~(R), RadEvalX~(X) and RadEval Expert~(E), their mean, JUN's mean minus the system's, "
                "within-reference $\\tau_b$ (not defined on X) and Stuart's $\\tau_c$. $^{\\ast}$Part of a tested comparison "
                '(Table~\\ref{app:tab-family}); $^{\\ddagger}$fewer than 99\\% of the outputs parsed on at least one benchmark. '
                'exp.\\ count: expected count.')
        cap2 = 'Continued. Columns, abbreviations and superscripts as in the first part.'
        notes = ("--: not defined. Trace-target pipeline (27B): the teacher's atoms scored by the aligner and JUN's weights, as for "
                 "the trace targets of training. 3-run mean: each pair's count averaged over three greedy runs with the same prompt, "
                 "the article's run among them. Per-benchmark intervals, Spearman's $\\rho$ and the secondary targets of every "
                 'system: data file~S7.')
        return (['% Table of all systems. Values: \\val macros copied by script from results/JUN2/PAPER_VALUES_JUN2R.json.']
                + self.e2_part(1, cap1, 'app:redev-tab-full', '') + self.e2_part(2, cap2, '', notes))

    # ------------------------------------------------------------------ Table E.4
    def seeds(self):
        cap = ('Training seeds and options that JUN does not use: pooled $\\tau_b$, descriptive. (a) Mean: over the three benchmarks; '
               'last column: that mean with $w=0.25$; --: not computed. (b) Mean over the runs of each option (number in parentheses; '
               'D1 and D2: trace adapter alone) and, per benchmark, the difference JUN minus the option with its 95\\% interval.')
        agg = 'r6.agg.jun_seed_combinations.'
        L = ['% Seeds and options not selected. Values: \\val macros copied by script from results/JUN2/PAPER_VALUES_JUN2R.json.',
             '\\begin{table}[tb]', '\\caption{%s}' % cap, '\\label{app:redev-tab-seedcombos}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}ll*{5}{c}@{}}', '\\toprule',
             self.group_line(7, "(a) The nine combinations of a trace seed and a list seed of JUN's configuration"),
             'Trace & List & ReXVal & RadEvalX & RadEval Expert & Mean & Mean, $w=0.25$ \\\\', '\\midrule']
        for t in SEEDS:
            for l in SEEDS:
                s = 'jun_combo_%s_%s' % (t, l)
                L.append(' & '.join([t, l + (' (JUN)' if (t, l) == JUN_SEEDS else '')]
                                    + [self.val('r6.%s.%s.tau' % (st, s)) for st in SETS]
                                    + [self.val('r6.mean.%s.tau' % s), self.val('r6.mean.w025_%s_%s.tau' % (t, l))]) + ' \\\\')
        # summary lines; in the two columns of means the range is printed from the lowest and the highest of the nine keys above
        lo_hi = lambda keys: (lambda k: self.val(k[0]) + '--' + self.val(k[-1]))(sorted(keys, key=self.num))
        means = [['r6.mean.jun_combo_%s_%s.tau' % (t, l) for t in SEEDS for l in SEEDS], ['r6.mean.w025_%s_%s.tau' % (t, l) for t in SEEDS for l in SEEDS]]
        L += ['\\midrule',
              '\\multicolumn{2}{@{}l}{Mean of the nine} & ' + ' & '.join([self.val(agg + st + '.tau') for st in SETS] + [self.val(agg + 'mean'), self.val('r6.agg.w025.mean')]) + ' \\\\',
              '\\multicolumn{2}{@{}l}{Range of the nine} & ' + ' & '.join([self.val(agg + st + '.spread_min') + '--' + self.val(agg + st + '.spread_max') for st in SETS] + [lo_hi(k) for k in means]) + ' \\\\',
              '\\multicolumn{2}{@{}l}{JUN minus the mean [95\\% CI]} & ' + ' & '.join([self.val(agg + st + '.d') + ' ' + self.val(agg + st + '.dci') for st in SETS] + ['--', '--']) + ' \\\\',
              '\\midrule', '\\end{tabular*}\\par',
              '\\begin{tabular*}{\\linewidth}{%s}' % self.colspec([1, 2, 2, 2]),
              self.group_line(8, '(b) Options that JUN does not use'),
              'Option (runs) & ' + self.c('Mean') + ' & ' + ' & '.join(self.c(SET_NAME[st], 2) for st in SETS) + ' \\\\', '\\midrule']
        for c, name in E4_OPTIONS:
            L.append('%s (%s) & ' % (name, self.val('r6.agg.%s.%s.members' % (c, SETS[0])))
                     + ' & '.join([self.val('r6.agg.%s.mean' % c)] + [self.val('r6.agg.%s.%s.%s' % (c, st, x)) for st in SETS for x in ('d', 'dci')]) + ' \\\\')
        L += ['\\bottomrule', '\\end{tabular*}', '\\end{table}']
        return L

    # ------------------------------------------------------------------ Table E.5
    def category(self):
        cap = ("Agreement per error category on ReXVal: pooled $\\tau_b$ between a system's error count in a category and the mean "
               'count of the six radiologists, with its 95\\% interval below. LLM judges: enumeration prompt.')
        L = ['% Agreement per error category. Values: \\val macros copied by script from results/JUN2/PAPER_VALUES_JUN2R.json.',
             '\\begin{table}[tb]', '\\caption{%s}' % cap, '\\label{tab:category}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}l*{6}{c}@{}}', '\\toprule',
             ' & ' + ' & '.join(a for a, _ in E5_HEAD) + ' \\\\',
             'System & ' + ' & '.join(b for _, b in E5_HEAD) + ' \\\\', '\\midrule']
        for i, (s, name) in enumerate(E5_ROWS):
            if i:
                L.append('\\addlinespace[1.5pt]')
            L.append(name + ' & ' + ' & '.join(self.val('r6.cat.rexval200.y_cat%d.%s.tau' % (k, s)) for k in range(1, 7)) + ' \\\\')
            L.append(' & ' + ' & '.join(self.val('r6.cat.rexval200.y_cat%d.%s.ci' % (k, s)) for k in range(1, 7)) + ' \\\\')
        L += ['\\bottomrule', '\\end{tabular*}', '\\end{table}']
        return L


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    opts = [a for a in argv if a.startswith('--')]
    given = {}
    for k in ('--values', '--out-dir'):
        if k in argv:
            given[k] = argv[argv.index(k) + 1]
            args.remove(given[k])
            opts.remove(k)
    if [o for o in opts if o != '--check'] or len(args) > 1:
        sys.exit(__doc__)
    sections = given.get('--out-dir') or (os.path.join(args[0].rstrip('/'), 'sections') if args else DEFAULT_OUT)
    T = Tables(given.get('--values', DEFAULT_VALUES))
    T.checks()
    out = {'appendix_short_tab_systems.tex': T.systems(), 'appendix_short_tab_seeds.tex': T.seeds(),
           'appendix_short_tab_category.tex': T.category(), 'appendix_short_tab_coverage.tex': T.coverage()}
    differ = 0
    for name in sorted(out):
        path, text = os.path.join(sections, name), '\n'.join(out[name]) + '\n'
        nval = len(VAL.findall(text))
        old = open(path).read() if os.path.exists(path) else None
        if '--check' in opts:
            differ += old != text
            print('%-36s %4d values  %s' % (name, nval, 'identical' if old == text else 'DIFFERS from the file on disk'))
        else:
            if old != text:
                os.makedirs(sections, exist_ok=True)
                open(path, 'w').write(text)
            print('%-36s %4d values  %s' % (name, nval, 'unchanged' if old == text else 'written'))
    sys.exit(1 if differ else 0)


if __name__ == '__main__':
    main(sys.argv[1:])
