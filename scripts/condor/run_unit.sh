#!/usr/bin/env bash
# Generic job wrapper: loads the user's environment file, then runs one command through src/00_common/run_private.py (all of
# the command's output goes to a private log under $JUN_WORK/private/logs/<WP>/; only the receipt JSON is printed) and keeps
# the receipt under $JUN_WORK/private/receipts/<STEP>.json.
#   scripts/condor/run_unit.sh STEP CMD [ARGS...]
# Environment: JUN_ENV_FILE (default ~/jun.env, a filled copy of env.example), JUN_WP (log folder name, default JUN2).
# The as-run cluster also checked that each job used the GPU it was assigned; that check did not change any output and is
# not part of this release.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
ENVF=${JUN_ENV_FILE:-$HOME/jun.env}
[ -f "$ENVF" ] && . "$ENVF"
[ $# -ge 2 ] || { echo "usage: run_unit.sh STEP CMD [ARGS...]" >&2; exit 64; }
STEP=$1; shift
W=${JUN_WORK:-$REPO/work}; mkdir -p "$W/private/receipts"; chmod 700 "$W/private" "$W/private/receipts" 2>/dev/null || true
cd "$REPO"
rc=0
"${JUN_PY_RADEVAL:-python}" "$REPO/src/00_common/run_private.py" --wp "${JUN_WP:-JUN2}" --step "$STEP" -- "$@" \
  > "$W/private/receipts/$STEP.json" || rc=$?
cat "$W/private/receipts/$STEP.json"
exit $rc
