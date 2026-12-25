"""Manifests for your own report pairs (CPU, private; counts only). Optional helper for users who score their own pairs with
the frozen JUN: it writes the two inputs of scripts/infer_jun.sh in exactly the forms the paper's test manifests use.
Input: a JSONL file of rows {pair_uid, reference, candidate}, or a CSV file with those three columns. pair_uid values must be
unique and match [A-Za-z0-9_.:-]{1,80}.
Writes (write-once: an existing output must be identical), under $JUN_WORK/private/manifests/ unless --out-dir is given:
  <name>_jl2.jsonl    JL2 form {pair_uid, reference, candidate, jun_input, n_ref_sent, n_cand_sent}: the trace adapter's input
                      (m_test_manifests.jl2_rows: jun2lib.format_input, the numbered [R#]/[C#] sentences)
  <name>_enum.jsonl   ENUM form {pair_uid, reference, candidate}: the segmented sentences joined by one space, the list adapter's
                      input (m_test_manifests.enum_rows)
No scoring logic lives here. Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  make_pair_manifests.py PAIRS.jsonl|PAIRS.csv --name NAME [--out-dir DIR]
Then, for example:
  scripts/infer_jun.sh trace $JUN_CKPT/rt2_s1702/merged $JUN_WORK/private/manifests/NAME_jl2.jsonl  $JUN_WORK/private/raw/NAME.trace.jsonl
  scripts/infer_jun.sh list  $JUN_CKPT/rl1_s1703/merged $JUN_WORK/private/manifests/NAME_enum.jsonl $JUN_WORK/private/raw/NAME.list.jsonl
  python src/10_paper/show_frozen_demo.py --jl2-manifest ... --enum-manifest ... --trace-raw ... --list-raw ... --policy P1 --w 0.5
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import re, csv, json, argparse  # noqa: E402
import safeio, m_test_manifests as MT  # noqa: E402

UID = re.compile(r'[A-Za-z0-9_.:\-]{1,80}')
NAME = re.compile(r'[A-Za-z0-9_\-]{1,60}')


def read_pairs(path):
    if path.endswith('.csv'):
        with open(path, newline='') as f: rows = list(csv.DictReader(f))
    else:
        with open(path) as f: rows = [json.loads(l) for l in f if l.strip()]
    out, seen = [], set()
    for r in rows:
        k = str(r.get('pair_uid', ''))
        if not UID.fullmatch(k) or k in seen: sys.exit('make_pair_manifests: pair_uid missing, malformed or repeated')
        seen.add(k); out.append((k, r.get('reference'), r.get('candidate')))
    return out


def write_once(path, rows):
    if os.path.exists(path):
        with open(path) as f: have = [json.loads(l) for l in f if l.strip()]
        if have != rows: sys.exit('make_pair_manifests: an existing output differs; choose another --name')
        return 'kept'
    safeio.write_private(path, rows); return 'written'


def main():
    ap = argparse.ArgumentParser(description='JL2 and ENUM manifests for your own report pairs')
    ap.add_argument('pairs', help='JSONL rows {pair_uid, reference, candidate} or a CSV with those columns')
    ap.add_argument('--name', required=True, help='manifest name: writes <name>_jl2.jsonl and <name>_enum.jsonl')
    ap.add_argument('--out-dir', default=os.path.join(_paths.WORK, 'private', 'manifests'), help='under $JUN_WORK/private')
    a = ap.parse_args()
    safeio.require_private_runner()
    if not NAME.fullmatch(a.name): sys.exit('make_pair_manifests: --name must match [A-Za-z0-9_-]{1,60}')
    out_jl2, out_enum = (os.path.join(a.out_dir, f'{a.name}_{k}.jsonl') for k in ('jl2', 'enum'))
    safeio.require_zones([a.pairs], [out_jl2, out_enum])
    pairs = read_pairs(a.pairs)
    jl2 = MT.jl2_rows([k for k, _, _ in pairs], {k: (r, c) for k, r, c in pairs})
    st = (write_once(out_jl2, jl2), write_once(out_enum, MT.enum_rows(jl2)))
    safeio.agg(step='pair_manifests', pairs=len(jl2), status=f'{st[0]}+{st[1]}')


if __name__ == '__main__':
    main()
