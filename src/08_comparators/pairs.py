#!/usr/bin/env python3
"""Report pairs and output folder of the runs of GREEN, RadMatch, GEMA-Score and CheXbert (docs/COMPARATORS.md, section 3.1). Library: reads no label, prints nothing.
  load(name)        [(pair_uid, reference, candidate)] in manifest order. dev924 = the three main benchmarks in one file; the name of one of
                    them gives its pairs in the same order; cc3_c0 ... cc3_c3 = the four parts of the edited-report checks
  rows(path)        the rows of a JSONL file
  write_rows(path)  a whole JSONL file, mode 600, written at once; an existing file is never overwritten
Outputs go to $JUN_WORK/private/B_official/<NAME>/ (OUT; one folder per evaluator) and .../readout/ (mk_readout.py: one score per pair)."""
import json, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
P = _paths.PRIV
OUT = os.path.join(P, 'B_official')
BENCH = os.path.join(P, 'JUN2', 'manifests')
PRIMARY = ('rexval200', 'radevalx100', 'expert624')
SECONDARY = ('rateeval_t1', 'rateeval_t2', 'radpref', 'radjudge', 'refisco_v0')
SETS = ('dev924',) + SECONDARY


def rows(path):
    with open(path, encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]


def load(name):
    if name == 'dev924' or name in PRIMARY:
        rs = rows(f'{P}/manifests/dev924.jsonl')
        if name in PRIMARY:
            keep = {r['pair_uid'] for r in rows(f'{BENCH}/official_membership.jsonl') if r['set'] == name}
            rs = [r for r in rs if r['pair_uid'] in keep]
    elif name in SECONDARY or name.startswith('cc3'): rs = rows(f'{BENCH}/bench_{name}.jsonl')
    else: raise SystemExit('unknown set')
    ids = [r['pair_uid'] for r in rs]
    assert len(set(ids)) == len(ids), 'repeated pair ids'
    return [(r['pair_uid'], r['reference'], r['candidate']) for r in rs]


def write_rows(path, rs):
    if os.path.exists(path): raise SystemExit(f'exists: {os.path.basename(path)}')
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True); tmp = path + '.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def append(path):
    """A private file (mode 600) opened for appending: the rows of a run in progress."""
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), 'a', encoding='utf-8')
