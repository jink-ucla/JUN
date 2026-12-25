"""ReXVal six-reader table (CPU, private; counts only).
Reads the per-rater error table of the PhysioNet ReXVal release (rexval-dataset 1.0.0,
6_valid_raters_per_rater_error_categories.csv: one row per study, candidate type, rater and error category) and writes, per
pair 'rexval-<study:03d>-<candidate_type>', each reader's total and clinically significant error counts (readers in the
order of their rater_index):
  $JUN_WORK/private/A8/raters.jsonl   rows {pair_id, total: [6 floats], sig: [6 floats]} (mode 600)
The file is read by k_loo5.py (the leave-one-radiologist-out comparison, hypothesis H5) and by r_registry.py's ReXVal parser,
which checks it against the per-rater table of configs/test_registry.json (labels.files.raters). Checks: 14,400 records,
6 raters, clinically_significant 'True' or 'False' on every row. Prints one AGG line with the counts.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  build_rexval_raters.py [--rexval-csv FILE]
  (default $JUN_WORK/private/external/rexval-dataset/1.0.0/6_valid_raters_per_rater_error_categories.csv)
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import csv, argparse  # noqa: E402
import numpy as np  # noqa: E402
import safeio  # noqa: E402

DEFAULT_CSV = os.path.join(_paths.WORK, 'private', 'external', 'rexval-dataset', '1.0.0', '6_valid_raters_per_rater_error_categories.csv')
OUT = os.path.join(_paths.WORK, 'private', 'A8', 'raters.jsonl')
N_RECORDS, N_RATERS = 14400, 6


def build(records):
    """{pair_id: (total[6], sig[6])} from the release rows (the as-run construction of the six-reader table)."""
    raters = sorted({int(r['rater_index']) for r in records}); assert len(raters) == N_RATERS, 'ReXVal: six raters expected'
    rmap = {r: i for i, r in enumerate(raters)}; table = {}
    for r in records:
        pair = f"rexval-{int(r['study_number']):03d}-{r['candidate_type']}"
        total, sig = table.setdefault(pair, (np.zeros(N_RATERS), np.zeros(N_RATERS)))
        reader = rmap[int(r['rater_index'])]; value = float(r['num_errors']); total[reader] += value
        flag = r['clinically_significant'].strip().lower()
        if flag == 'true': sig[reader] += value
        else: assert flag == 'false', 'ReXVal: clinically_significant must be True or False'
    return table


def main():
    ap = argparse.ArgumentParser(description='ReXVal six-reader table -> $JUN_WORK/private/A8/raters.jsonl')
    ap.add_argument('--rexval-csv', default=DEFAULT_CSV, help='rexval-dataset 1.0.0 6_valid_raters_per_rater_error_categories.csv')
    a = ap.parse_args()
    safeio.require_private_runner()
    safeio.require_zones([a.rexval_csv], [OUT])
    with open(a.rexval_csv, newline='') as f: records = list(csv.DictReader(f))
    assert len(records) == N_RECORDS, f'ReXVal: {N_RECORDS} per-rater records expected'
    table = build(records)
    safeio.write_private(OUT, [{'pair_id': p, 'total': t.tolist(), 'sig': s.tolist()} for p, (t, s) in sorted(table.items())])
    safeio.agg(step='rexval_raters', records=len(records), raters=N_RATERS, rows=len(table))


if __name__ == '__main__':
    main()
