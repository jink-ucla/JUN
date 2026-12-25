#!/usr/bin/env python3
"""JUN2 evaluation (CPU, private): per-pair scores from raw generations -> pooled Kendall tau-b (cluster bootstrap) on
the registered views, plus paired differences against a reference system. Never prints text.

  e_eval.py --items {mdev,official} [--labels FILE] --target FIELD --tag NAME --views V[,V...] [--ref SYSNAME] \
            [--check-only] --sys NAME=KIND:RAWPATH[:OPTION] ...
VIEWS  test views: the sets of configs/test_registry.json (r_registry; as run rexval200, radevalx100, expert624; membership
       from each set's label-free membership file) with --items official (--labels defaults to
       private/JUN2/official_items.jsonl, written by m_official_items.py); MDEV views rmdev* (manifests/<view>.jsonl)
       with --items mdev --labels FILE (under private/JUN2/mdev; rows pair_uid, dataset rmdev*, cluster = reference, target
       fields). Items load through tau_common.load_items_from. These paths are relative to $JUN_WORK;
       --labels and RAWPATH are opened as given: write them with $JUN_WORK/ in front.
       Any other view is refused; one call reads one view kind.
       --target is any numeric field of the items file (y_total, y_sig, y_panel, y_noenum, ...).
       The oracle kinds read texts from the view manifests and, on MDEV views, from private/JUN2/mdev/judge_mdev*.jsonl
       (the MDEV JL2 manifests carry no texts); rows without texts are skipped.
CHECK  --check-only reports coverage and parse counts per view and reads no target (label-free checks of comparator
       outputs on test pairs). --declared N is accepted for command-line compatibility with the as-run commands and is not
       used.
KINDS  direct_int   first integer of the generation
       direct_ev    expected count from the first-token top logprobs over the digits 0-9 (renormalised)
       enum_n       number of discrepancies of an ENUM JSON generation
                    direct_int, enum_n and enum_sig take an optional OPTION, the runner's reasoning format:
                    think_open (the chat template opens <think> in the prompt) or harmony (gpt-oss); a
                    generation whose reasoning never ended (no '</think>'; no final channel) is unparseable
       jl2          JUN2 contract parsed and scored by jun2lib.score with policy OPTION (default P1); an unparseable or
                    empty generation scores 0 errors (no abstention)
       jl2mean      jl2 averaged over all n generations of the row (self-consistency)
       jl2soft      expected policy weight over the model's status-token distribution (needs --token-logprobs generations)
       jl2enuma1    JUN, the method's Algorithm 1 (the rule r_select.py applies at selection): T = the policy-weighted count over the trace lines that parse (no output or no line -> T = 0);
                    if the list RAW2 does not parse (or is absent) S = T, else S = w*T + (1-w)*L. OPTION policy:w, both
                    required. jl2enumsiga1: the same with the significant-error policy and L = the significant list items
       enummeanb3   two-list control (missing counts 0): mean over the declared runs RAW1+RAW2+... of the enum_n count, an absent or
                    unparseable list counting 0
       jl2multib3   two-trace control (missing counts 0): mean over the declared runs of the jl2 count T (OPTION policy, required),
                    T = 0 for an absent output
       runner       a released evaluator's runner output (rows {pair_uid, result | null, error}; GEMA-Score, MedVAL, chest2err,
                    RadMatch): OPTION [inv:|neg:]FIELD of result (default count; inv: 1 - value, neg: -value); a null result
                    or a non-numeric field is unparseable
       crimson      CRIMSON outputs (OPTION score|count)
       oracle       27B atomisation + aligner (ATOMS[,ATOMS]) scored by OPTION; oracleenum: mean with a 27B ENUM count (ATOMS+ENUM)
       enummean     fusion control: mean of the enum_n counts of RAW1+RAW2+... (no trace)
       enum_sig     number of discrepancies flagged clinically significant
       ncand, nref  trivial baselines: number of candidate / reference sentences (RAWPATH ignored, e.g. '-')
--within gives within-reference tau-b (candidates ranked within each reference cluster) instead of pooled tau-b.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
"""
import os, re, sys, glob, json, math, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import numpy as np  # noqa: E402
import safeio, tau_common as T, gen_parse as SP, jun2lib as J, r_registry as RR  # noqa: E402
safeio.require_private_runner()
WORK = _paths.WORK; MAN = f'{WORK}/private/JUN2/manifests'


# view registry: the official test sets of configs/test_registry.json (membership files, no labels) and the MDEV views
TESTV = tuple(RR.sets())
MDEVV = re.compile(r'rmdev[a-z0-9_]*')
OFFICIAL_ITEMS = f'{WORK}/private/JUN2/official_items.jsonl'
CANDIDATE_TEST_RAW = re.compile(r'.+\.(?:rtest|renum_test)[a-z0-9_]*\.n1\.jsonl')     # JUN-family outputs on test pairs


def view_kind(v):
    if v in TESTV: return 'test'
    if MDEVV.fullmatch(v): return 'mdev'
    raise PermissionError(f'view {v} is not registered: test views {",".join(TESTV)}, MDEV views rmdev*')


def view_file(v):
    return RR.wpath(RR.get(v)['membership']['file']) if view_kind(v) == 'test' else f'{MAN}/{v}.jsonl'


def view_ds(v):
    view_kind(v); return v


def view_ids(v):
    if view_kind(v) == 'test': return RR.membership(v)
    return [json.loads(l)['pair_uid'] for l in open(view_file(v))]


def jl2_manifests(kind=None):
    """JL2-form manifests: the benchmark ones (rexval200, view_*), the registry's test manifests, and the r* MDEV ones."""
    xs = sorted(os.listdir(MAN)) if os.path.isdir(MAN) else []
    legacy = [f'{MAN}/rexval200.jsonl'] + [f'{MAN}/{x}' for x in xs if x.startswith('view_')]
    if kind == 'test': return RR.test_manifests() + legacy
    red = [f'{MAN}/{x}' for x in xs if x.startswith('r') and x.endswith('.jsonl') and not x.startswith(('renum', 'rexval'))]
    return red if kind == 'mdev' else legacy + red


def nsent(files=None):
    """(n_ref_sent, n_cand_sent) per pair from JL2-form manifests (default: every one in MAN; rows without counts skipped)."""
    out = {}
    for f in (files if files is not None else jl2_manifests()):
        if not os.path.exists(f): continue
        for l in open(f):
            r = json.loads(l)
            if 'n_ref_sent' in r: out[r['pair_uid']] = (r['n_ref_sent'], r['n_cand_sent'])
    return out


# ------------------------------------------------- JUN (Algorithm 1) and the controls that count a missing output as 0
def policy_opt(opt):
    if opt not in J.POLICIES: raise ValueError(f'OPTION must name a jun2lib policy, not {opt!r}')
    return opt


def a1_opt(opt):
    """OPTION of the Algorithm 1 kinds: 'policy:w', both required (a typo or a missing w is refused, never defaulted)."""
    pol, sep, w = (opt or '').partition(':')
    if not sep or not w: raise ValueError('the Algorithm 1 kinds need OPTION policy:w, e.g. P8:0.5')
    w = float(w)
    if not 0.0 <= w <= 1.0: raise ValueError('fusion weight w must lie in [0, 1]')
    return policy_opt(pol), w


def first_text(gens):
    """Text of the first generation ('' if it has none), None when the row has no generation (or no row)."""
    return (gens[0].get('text') or '') if gens else None


def trace_items(gens, n):
    """(parsed JL2 items, parse stats) of the first generation after gen_parse.clean; (None, None) without an output."""
    t = first_text(gens)
    return (None, None) if t is None else J.parse_output(SP.clean(t), *n)


def trace_count(its, pol):
    """T: the policy-weighted count over the items that parsed; 0 when there is no output or no line parsed."""
    return float(J.score(its, pol)[0]) if its else 0.0


REASONING = ('think_open', 'harmony')                # OPTION of REASONING_KINDS
REASONING_KINDS = ('direct_int', 'enum_n', 'enum_sig')


def reasoned(t, opt):
    """The generation text a reader parses, or None when the declared reasoning format shows that the reasoning never
    ended (unparseable): think_open needs '</think>' in the output (the template opened the block in the prompt, so an
    output cut inside the reasoning carries no tag), harmony needs gpt-oss's final channel ('assistantfinal' with special
    tokens skipped, '<|channel|>final...<|message|>' with them kept). No OPTION: the text unchanged."""
    if t is None or opt is None: return t
    if opt == 'think_open': return t if '</think>' in t else None
    if opt == 'harmony': return t if 'assistantfinal' in t or SP.HFINAL.search(t) else None
    raise ValueError(f'reasoning OPTION is one of {REASONING}')


def list_enum(gens, opt=None):
    """gen_parse.enumerate_items of the first generation; None when absent or unparseable (OPTION: reasoned)."""
    t = reasoned(first_text(gens), opt)
    return SP.enumerate_items(t) if t is not None else None


def a1_scores(path, opt, ns, sig=False):
    """Algorithm 1 on TRACE+LIST: S = T if the list does not parse, else w*T + (1-w)*L; every pair
    of either file is scored (a pair in neither takes the no-error value 0 at x_test, which Algorithm 1 also gives)."""
    jp, ep = path.split('+'); pol, w = a1_opt(opt); tr, ls = read_raw(jp), read_raw(ep)
    out, st = {}, {'policy': pol, 'w': w, 'list_parsed': 0, 'list_unparsed': 0, 'trace_absent': 0, 'lines': 0, 'bad_lines': 0}
    for k in sorted(set(tr) | set(ls)):
        its, s = trace_items(tr.get(k), ns.get(k, (None, None)))
        if s is None: st['trace_absent'] += 1
        else: st['lines'] += s['lines']; st['bad_lines'] += s['bad_lines']
        T_, e = trace_count(its, pol), list_enum(ls.get(k))
        if e is None: out[k] = T_; st['list_unparsed'] += 1
        else: out[k] = float(w * T_ + (1.0 - w) * float(e['n_sig' if sig else 'n_items'])); st['list_parsed'] += 1
    st['fused'] = len(out)
    return out, st


RUNNER_OPT = re.compile(r'(?:(inv|neg):)?([A-Za-z_][A-Za-z0-9_]*)')


def runner_scores(path, opt):
    """Released-evaluator runner rows {pair_uid, result | null, error}: OPTION [inv:|neg:]FIELD (default count)."""
    m = RUNNER_OPT.fullmatch(opt or 'count')
    if not m: raise ValueError('runner OPTION is [inv:|neg:]FIELD')
    out, st = {}, {'rows': 0, 'unparsed': 0}
    for p in path.split(','):
        for l in open(p):
            if not l.strip(): continue
            r = json.loads(l); res = r.get('result'); st['rows'] += 1
            v = res.get(m.group(2)) if isinstance(res, dict) else None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v): out[r['pair_uid']] = None; st['unparsed'] += 1; continue
            out[r['pair_uid']] = 1.0 - float(v) if m.group(1) == 'inv' else -float(v) if m.group(1) == 'neg' else float(v)
    return out, st


LIST_CAT = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
CATEGORY_KINDS = ('jl2', 'enum_n', 'jl2enuma1')


def _tcats(its, pol):
    v = [0.0] * 6
    for c, x in (J.score(its, pol)[1] if its else {}).items(): v[int(c) - 1] += x
    return v


def _lcats(e):
    v = [0.0] * 6
    for it in e['items']:
        if it['category'] in LIST_CAT: v[LIST_CAT[it['category']]] += 1.0
    return v


def category_scores(kind, path, opt, ns):
    """Per-pair counts by ReXVal error category 1-6 (descriptive): trace items
    by jun2lib.rexval_category under the policy, list items A-F as 1-6; Algorithm 1 for jl2enuma1 (the trace's categories
    when the list does not parse). Absent outputs count 0 in every category."""
    if kind == 'jl2':
        pol = policy_opt(opt or 'P1')
        return {k: _tcats(trace_items(g, ns.get(k, (None, None)))[0], pol) for k, g in read_raw(path).items()}
    if kind == 'enum_n':
        return {k: (_lcats(e) if e else [0.0] * 6) for k, e in ((k, list_enum(g, opt)) for k, g in read_raw(path).items())}
    if kind == 'jl2enuma1':
        jp, ep = path.split('+'); pol, w = a1_opt(opt); tr, ls = read_raw(jp), read_raw(ep); out = {}
        for k in set(tr) | set(ls):
            tc, e = _tcats(trace_items(tr.get(k), ns.get(k, (None, None)))[0], pol), list_enum(ls.get(k))
            out[k] = tc if e is None else [w * a + (1.0 - w) * b for a, b in zip(tc, _lcats(e))]
        return out
    raise ValueError(f'kind {kind} has no typed error categories')


DIG = {str(d): d for d in range(10)}


def read_raw(path):
    """One raw generation file, or several joined by ',' (e.g. a view's rows split over two inference runs)."""
    out = {}
    for p in path.split(','):
        for l in open(p):
            r = json.loads(l); out[r['pair_uid']] = r.get('gens') or []
    return out


AUX = {}
TEXTS = None            # manifests the oracle kinds read texts from; main() sets them from --views (None: the benchmark ones)


def multi_scores(paths, opt, ns):
    """Mean symbolic count over several greedy runs of the same pairs (test-time presentations or several models)."""
    per = [system_scores('jl2', p, opt, ns)[0] for p in paths]
    keys = set().union(*per)
    out = {k: (float(np.mean([d[k] for d in per if d.get(k) is not None])) if any(d.get(k) is not None for d in per) else None) for k in keys}
    return out, {'runs': len(paths)}


def median_scores(paths, opt, ns):
    """Sentence-level committee: per R/C sentence, the median over models of that sentence's policy-weighted errors
    (family merges and dedupe applied within each model's trace); the pair score is the sum of the medians."""
    per = []
    for p in paths:
        d = {}
        for k, gens in read_raw(p).items():
            if not gens: continue
            its, _ = J.parse_output(SP.clean(gens[0]['text']), *ns.get(k, (None, None)))
            s = {}
            for it, w in zip(its, J.item_weights(its, opt or 'P6')):
                s[(it['side'], it['sent'])] = s.get((it['side'], it['sent']), 0.0) + w
            d[k] = s
        per.append(d)
    out = {}
    for k in set().union(*per):
        runs = [d[k] for d in per if k in d]
        sents = set().union(*runs)
        out[k] = float(sum(np.median([r.get(s, 0.0) for r in runs]) for s in sents))
    return out, {'runs': len(paths)}


def _yes_prob(gens, soft):
    ps = {'yes': 0.0, 'no': 0.0}
    for tokn, lp in gens[0].get('first_token_top') or []:
        t = (tokn or '').strip().lower()
        if t in ps: ps[t] += math.exp(lp)
    z = ps['yes'] + ps['no']
    hard = 1.0 if (gens[0]['text'] or '').strip().lower().startswith('yes') else 0.0
    return (ps['yes'] / z if z > 0 else hard) if soft else hard


def verified_scores(path, opt, ns, soft):
    """Diagnostic only (needs a second model): JUN P6 count where each weighted error item is kept with the verifier's
    P(yes) (soft) or only when the verifier answers yes (hard); with a third file, each MATCH line of a present or
    uncertain reference finding adds its omission weight times P(not the same). path = JUN_RAW+VERIFIER_RAW[+MATCH_RAW]
    (rows '<pair>#<item index>')."""
    parts = path.split('+'); jp, vp = parts[0], parts[1]; mp = parts[2] if len(parts) > 2 else None
    ver = {k: _yes_prob(g, soft) for k, g in read_raw(vp).items() if g}
    same = {k: _yes_prob(g, soft) for k, g in read_raw(mp).items() if g} if mp else {}
    P = J.POLICIES[opt or 'P6']
    out = {}
    for k, gens in read_raw(jp).items():
        if not gens: out[k] = None; continue
        its, _ = J.parse_output(SP.clean(gens[0]['text']), *ns.get(k, (None, None)))
        tot = 0.0
        for i, (it, w) in enumerate(zip(its, J.item_weights(its, opt or 'P6'))):
            if w > 0: tot += w * ver.get(f'{k}#{i}', 1.0)
            elif f'{k}#{i}' in same: tot += P['MISSING'][it['polarity']] * (1.0 - same[f'{k}#{i}'])
        out[k] = float(tot)
    return out, {'verified_items': len(ver), 'verified_matches': len(same)}


def system_scores(kind, path, opt, ns):
    if kind == 'crimson':
        # CRIMSON (released scorer, local HF backend; b2b_crimson_v2.py): OPTION score -> 1 - crimson_score (higher = worse);
        # count -> false + missing + attribute errors
        out = {}
        for l in open(path):
            r = json.loads(l); res = r.get('result') or {}
            if opt == 'count':
                c = res.get('error_counts') or {}
                if c: out[r['pair_uid']] = float(c.get('false_findings', 0) + c.get('missing_findings', 0) + c.get('attribute_errors', 0))
            elif isinstance(res.get('crimson_score'), (int, float)):
                out[r['pair_uid']] = 1.0 - float(res['crimson_score'])
        return out, {'rows': len(out)}
    if kind in ('oracle', 'oracleenum'):
        # the trace adapter's teacher: 27B atomisation of both reports + the deterministic aligner (features from
        # JUN2_ALIGN_FEATS) scored by policy OPTION (default P8); oracleenum = mean of that count and the 27B ENUM count
        # (the teacher ensemble). Comparators only: the 27B runs at inference.
        import hashlib, atoms as A
        H = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]
        ap_, ep_ = (path.split('+') + [None])[:2]
        at = {}
        for q in ap_.split(','):
            for l in open(q):
                r = json.loads(l)
                if r.get('gens'): at[r['pair_uid']] = r['gens'][0]['text']
        texts = {}
        for f in (TEXTS or (f'{MAN}/rexval200.jsonl', f'{WORK}/private/manifests/dev924.jsonl')):
            for l in open(f):
                r = json.loads(l)
                if 'reference' in r and 'candidate' in r: texts.setdefault(r['pair_uid'], (r['reference'], r['candidate']))
        out = {}
        for k, (ref, cand) in texts.items():
            ra = A.parse_atoms(at.get(H(ref), ''), len(J.segment(ref))); ca = A.parse_atoms(at.get(H(cand), ''), len(J.segment(cand)))
            if ra is None and ca is None: continue
            out[k] = float(J.score(A.align(ra or [], ca or []), opt or 'P8')[0])
        if kind == 'oracleenum':
            es, _ = system_scores('enum_n', ep_, None, ns)
            out = {k: (float(np.mean([v, es[k]])) if es.get(k) is not None else v) for k, v in out.items()}
        return out, {'rows': len(out), 'align_features': sorted(A.FEATURES)}
    if kind == 'enummean':
        # fusion control: mean of the enum_n counts of several ENUM outputs (RAW1+RAW2+...), no trace
        parts = [system_scores('enum_n', q, None, ns)[0] for q in path.split('+')]
        out = {}
        for k in set().union(*parts):
            v = [d[k] for d in parts if d.get(k) is not None]
            out[k] = float(np.mean(v)) if v else None
        return out, {'runs': len(parts)}
    if kind in ('ncand', 'nref'):
        # trivial length baselines: number of candidate (reference) sentences; path is ignored
        i = 1 if kind == 'ncand' else 0
        return {k: float(v[i]) for k, v in ns.items()}, {'rows': len(ns)}
    if kind in ('jl2ver', 'jl2versoft'):
        return verified_scores(path, opt, ns, kind == 'jl2versoft')
    if kind == 'jl2multi':
        return multi_scores(path.split('+'), opt, ns)
    if kind == 'jl2med':
        return median_scores(path.split('+'), opt, ns)
    if kind in ('lexdir', 'avgdir'):
        # symbolic P6 count of a JUN trace combined with a direct-count model: lexdir = count + 0.01 x direct expected
        # count (tie-break only); avgdir = mean of the two counts
        jp, dp = path.split('+')
        js, _ = system_scores('jl2', jp, 'P6', ns); ds, _ = system_scores('direct_ev', dp, None, ns)
        out = {}
        for k in js:
            if js[k] is None or ds.get(k) is None: out[k] = js[k]; continue
            out[k] = js[k] + 0.01 * ds[k] if kind == 'lexdir' else 0.5 * (js[k] + ds[k])
        return out, {'combined': len(out)}
    if kind in ('jl2enuma1', 'jl2enumsiga1'):
        return a1_scores(path, opt, ns, sig=kind == 'jl2enumsiga1')
    if kind == 'enummeanb3':
        # two-list control (missing counts 0): every declared run counts; an absent or unparseable list counts 0
        parts = [system_scores('enum_n', q, None, ns)[0] for q in path.split('+')]
        keys = set().union(*parts)
        out = {k: float(sum((d.get(k) or 0.0) for d in parts) / len(parts)) for k in keys}
        return out, {'runs': len(parts), 'zero_filled': sum(d.get(k) is None for d in parts for k in keys)}
    if kind == 'jl2multib3':
        # two-trace control (missing counts 0): mean over the declared runs of T (0 for an absent output)
        pol = policy_opt(opt); runs = [read_raw(q) for q in path.split('+')]; out = {}
        for k in set().union(*runs):
            ts = [trace_count(trace_items(r.get(k), ns.get(k, (None, None)))[0], pol) for r in runs]
            out[k] = float(sum(ts) / len(ts))
        return out, {'runs': len(runs), 'policy': pol}
    if kind == 'runner':
        return runner_scores(path, opt)
    if kind == 'lexmean' and '+' in path:
        path, aux = path.split('+', 1)
        for kk, gens in read_raw(aux).items():
            vals = [J.score(J.parse_output(g['text'], *ns.get(kk, (None, None)))[0], 'P6')[0] for g in gens]
            AUX[kk] = float(np.mean(vals)) if vals else None
    raw = read_raw(path); out = {}; stats = {'rows': len(raw), 'missing': 0, 'bad_lines': 0, 'lines': 0, 'truncated': 0}
    for k, gens in raw.items():
        if not gens:
            out[k] = None; stats['missing'] += 1; continue
        if kind == 'direct_int':
            t = reasoned(gens[0]['text'], opt); out[k] = SP.direct_count(t) if t is not None else None
        elif kind == 'direct_ev':
            top = gens[0].get('first_token_top') or []
            ps = {}
            for tokn, lp in top:
                t = (tokn or '').strip()
                if t in DIG: ps[DIG[t]] = ps.get(DIG[t], 0.0) + math.exp(lp)
            z = sum(ps.values())
            out[k] = (sum(d * p for d, p in ps.items()) / z) if z > 0 else SP.direct_count(gens[0]['text'])
        elif kind == 'enum_n':
            e = list_enum(gens, opt); out[k] = e['n_items'] if e else None
        elif kind == 'enum_sig':
            e = list_enum(gens, opt); out[k] = e['n_sig'] if e else None
        elif kind in ('lexsoft', 'lexmean'):
            # symbolic P6 count from the greedy trace; ties broken by the soft expectation (lexsoft) or by the 8-sample
            # mean read from a sibling file given after '+' (lexmean)
            its, _ = J.parse_output(gens[0]['text'], *ns.get(k, (None, None))); hard = J.score(its, 'P6')[0]
            if kind == 'lexsoft':
                tb = float(J.soft_score(gens[0]['tokens'], *ns.get(k, (None, None)), policy='P6')[0]) if gens[0].get('tokens') else hard
            else:
                tb = AUX.get(k)
                tb = hard if tb is None else tb
            out[k] = hard + 0.01 * tb
        elif kind == 'jl2soft':
            g = gens[0]
            if g.get('tokens'):
                out[k] = float(J.soft_score(g['tokens'], *ns.get(k, (None, None)), policy=opt or 'P6')[0])
            else:
                its, _ = J.parse_output(g['text'], *ns.get(k, (None, None))); out[k] = J.score(its, opt or 'P6')[0]
        elif kind in ('jl2', 'jl2mean'):
            vals = []
            for g in (gens if kind == 'jl2mean' else gens[:1]):
                its, st = J.parse_output(SP.clean(g['text']), *ns.get(k, (None, None)))
                stats['bad_lines'] += st['bad_lines']; stats['lines'] += st['lines']; stats['truncated'] += g.get('finish_reason') == 'length'
                vals.append(J.score(its, opt or 'P1')[0])
            out[k] = float(np.mean(vals))
        if out[k] is None: stats['missing'] += 1
    return out, stats


OPTKINDS = ('jl2', 'jl2mean', 'jl2soft', 'jl2multi', 'jl2med', 'jl2ver', 'jl2versoft', 'oracle', 'oracleenum', 'crimson',
            'jl2enuma1', 'jl2enumsiga1', 'jl2multib3', 'runner')
OPT2KINDS = ('jl2enuma1', 'jl2enumsiga1', 'runner')      # OPTION may hold one ':' (policy:w, inv:FIELD)
KINDS = OPTKINDS + ('direct_int', 'direct_ev', 'enum_n', 'enum_sig', 'enummean', 'enummeanb3', 'ncand', 'nref', 'lexdir', 'avgdir',
                    'lexsoft', 'lexmean')


def parse_sys(s):
    """NAME=KIND:RAWPATH[:OPTION] -> (name, kind, path, option); the fused kinds and runner also take a two-part OPTION."""
    name, rest = s.split('=', 1); kind, path = rest.split(':', 1); opt = None
    if kind in OPTKINDS and path.count(':') == 1: path, opt = path.split(':')
    elif kind in OPT2KINDS and path.count(':') == 2: path, opt = path.split(':', 1)
    elif kind in REASONING_KINDS and path.count(':') == 1: path, opt = path.split(':')
    return name, kind, path, opt


def check_option(kind, opt):
    """ValueError unless OPTION is valid for KIND (the readout's declaration check; a typo is never defaulted silently)."""
    if kind not in KINDS: raise ValueError(f'unknown kind {kind}')
    if kind in ('jl2enuma1', 'jl2enumsiga1'): a1_opt(opt)
    elif kind == 'jl2multib3': policy_opt(opt)
    elif kind in ('jl2', 'jl2mean', 'jl2soft', 'jl2multi', 'jl2med', 'jl2ver', 'jl2versoft', 'oracle', 'oracleenum'):
        if opt is not None: policy_opt(opt)
    elif kind == 'crimson':
        if opt not in ('score', 'count'): raise ValueError('crimson OPTION is score or count')
    elif kind == 'runner':
        if not RUNNER_OPT.fullmatch(opt or 'count'): raise ValueError('runner OPTION is [inv:|neg:]FIELD')
    elif kind in REASONING_KINDS:
        if opt is not None and opt not in REASONING: raise ValueError(f'kind {kind} OPTION is {" or ".join(REASONING)} (or none)')
    elif opt is not None: raise ValueError(f'kind {kind} takes no OPTION')


def refuse(why):
    safeio.agg(step='E', status='refused', check=why); raise SystemExit(f'e_eval refused: {why}')


def main():
    global TEXTS
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--views', required=True); ap.add_argument('--ref')
    ap.add_argument('--sys', action='append', required=True); ap.add_argument('--impute-missing', default='none')
    ap.add_argument('--within', action='store_true', help='within-reference tau-b (candidates ranked per reference cluster)')
    ap.add_argument('--items', required=True, choices=('mdev', 'official'), help='MDEV items, or the official items (test views)')
    ap.add_argument('--labels', help='items file (default for official: private/JUN2/official_items.jsonl)')
    ap.add_argument('--target', help='numeric field of the items file: y_total, y_sig, y_panel, y_noenum, ...')
    ap.add_argument('--declared', type=int, help='accepted for compatibility with the as-run commands; not used')
    ap.add_argument('--check-only', action='store_true', help='coverage and parse counts per view; reads no target')
    a = ap.parse_args()
    views = a.views.split(',')
    try: vk = {view_kind(v) for v in views}
    except PermissionError: refuse('unregistered_view')
    if len(vk) != 1: refuse('mixed_view_kinds')
    test = vk == {'test'}
    if (a.items == 'official') != test: refuse('items_do_not_match_views')
    if not a.check_only and not a.target: refuse('no_target')
    labels = a.labels or (OFFICIAL_ITEMS if test else None)
    if not a.check_only and not labels: refuse('labels_required')
    specs = [parse_sys(s) for s in a.sys]
    vfiles = None if test else [view_file(v) for v in views]
    TEXTS = ([f for f in dict.fromkeys([f'{MAN}/rexval200.jsonl', f'{WORK}/private/manifests/dev924.jsonl'] + RR.texts_files()) if os.path.exists(f)]
             if test else vfiles + sorted(glob.glob(f'{WORK}/private/JUN2/mdev/judge_mdev*.jsonl')))          # oracle texts (judge texts on MDEV)
    ns = nsent(jl2_manifests('test') if test else vfiles)
    systems, stats = {}, {}
    for name, kind, path, opt in specs:
        systems[name], stats[name] = system_scores(kind, path, opt, ns)
        if a.impute_missing == 'zero':
            systems[name] = {k: (0.0 if v is None else v) for k, v in systems[name].items()}
    res = {'tag': a.tag, 'within': a.within, 'target': a.target, 'items': a.items, 'views': {}, 'stats': stats}
    if a.check_only:
        res['check_only'] = True
        for v in views:
            ids = view_ids(v); rv = {}
            for name, sd in systems.items():
                have = sum(sd.get(k) is not None for k in ids)
                rv[name] = {'n_view': len(ids), 'n_scored': have, 'coverage': have / len(ids) if ids else None}
                safeio.agg(step='E', task=a.tag, dataset=v, system=name, phase='check', n_view=len(ids), n_scored=have,
                          coverage=round(have / len(ids), 4) if ids else -9)
            res['views'][v] = rv
        safeio.write_agg(f'{WORK}/results/JUN2/E_{a.tag}.json', res)
        return
    items = T.load_items_from(labels); E = T.Evaluator(items)
    for v in views:
        ids = [k for k in view_ids(v) if items.get(k, {}).get(a.target) is not None]
        if not ids: refuse('no_target_in_view')
        rv = {}
        for name, sd in systems.items():
            have = [k for k in ids if sd.get(k) is not None]
            r, _ = E.tau(view_ds(v), sd, have, target=a.target, within=a.within)
            rv[name] = {'tau': r['estimate'], 'ci95': r['ci95'], 'n': r['n'], 'coverage': len(have) / len(ids)}
            safeio.agg(step='E', task=a.tag, dataset=v, system=name, tau=round(r['estimate'], 4) if r['estimate'] is not None else -9,
                      lo=round(r['ci95'][0], 4) if r['ci95'][0] is not None else -9, hi=round(r['ci95'][1], 4) if r['ci95'][1] is not None else -9, n=r['n'], n_view=len(ids))
        if a.ref:
            for name, sd in systems.items():
                if name == a.ref: continue
                common = [k for k in ids if sd.get(k) is not None and systems[a.ref].get(k) is not None]
                ra, da = E.tau(view_ds(v), sd, common, target=a.target, within=a.within); rb, db = E.tau(view_ds(v), systems[a.ref], common, target=a.target, within=a.within)
                if da is None or db is None or ra['estimate'] is None or rb['estimate'] is None: continue
                d = da - db; d = d[np.isfinite(d)]
                diff = {'estimate': ra['estimate'] - rb['estimate'], 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'n': len(common),
                        # one-sided bootstrap p-values for "ref beats system" (p_sup = share of draws with system - ref >= 0) and
                        # "ref is non-inferior to system at margin 0.03" (p_ni = share of draws with system - ref >= 0.03)
                        'p_sup': float(np.mean(d >= 0)), 'p_ni': float(np.mean(d >= 0.03))}
                rv[name]['diff_vs_ref'] = diff
                safeio.agg(step="E", task=a.tag, dataset=v, system=name, variant="vs_" + a.ref, diff=round(diff['estimate'], 4),
                          lo=round(diff['ci95'][0], 4), hi=round(diff['ci95'][1], 4), n=len(common), p_sup=round(diff['p_sup'], 4), p_ni=round(diff['p_ni'], 4))
        res['views'][v] = rv
    safeio.write_agg(f'{WORK}/results/JUN2/E_{a.tag}.json', res)


if __name__ == '__main__':
    main()
