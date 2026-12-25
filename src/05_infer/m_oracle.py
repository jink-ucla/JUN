#!/usr/bin/env python3
"""JUN2 oracle-atomisation manifest (CPU, private): every distinct reference and candidate text of label-free JL2
manifests (e.g. the test manifests private/JUN2/manifests/rtest_<set>.jsonl of m_test_manifests.py), segmented with
jun2lib.segment and numbered for the 27B atomiser (same prompt as the training pool). One row per distinct text, in order
of first appearance: {pair_uid: sha256(text)[:16], numbered: '1. ...\\n2. ...', n} (the row form of p_cc3_views.py and
r_mdev_build.py); a text with no sentence is skipped. Counts only.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  m_oracle.py --manifest RTEST.jsonl [RTEST2.jsonl ...] --out ATOMIZE.jsonl"""
import os, sys, json, hashlib, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import safeio, jun2lib as J  # noqa: E402
safeio.require_private_runner()
ap = argparse.ArgumentParser()
ap.add_argument('--manifest', nargs='+', required=True, help='label-free JL2 manifests with reference and candidate fields')
ap.add_argument('--out', required=True, help='atomizer manifest (under $JUN_WORK/private)')
a = ap.parse_args()
seen, rows = set(), []
for m in a.manifest:
    for r in map(json.loads, (l for l in open(m) if l.strip())):
        for side in ('reference', 'candidate'):
            s = J.segment(r[side]); uid = hashlib.sha256(r[side].encode()).hexdigest()[:16]
            if uid in seen or not s: continue
            seen.add(uid); rows.append({'pair_uid': uid, 'numbered': '\n'.join(f'{i}. {x}' for i, x in enumerate(s, 1)), 'n': len(s)})
safeio.write_private(a.out, rows); safeio.agg(step='oracle_manifest', n=len(rows))
