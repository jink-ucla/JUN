"""Safe writers and the output leak gate of the pipeline scripts. Import after the standard header: import safeio
Zones (all under $JUN_WORK, see _paths.WORK): private/ (per-item data and outputs, mode 600), public/ (openly licensed
inputs), qual/ (inputs and outputs for qualitative figures) and results/ (aggregate JSON only).
  write_private(path, rows)       per-item JSONL under $JUN_WORK/private only, mode 600
  write_agg(path, obj)            aggregate JSON under $JUN_WORK/results only; refuses long strings / identifiers
  agg(**kv)                       prints one 'AGG k=v ...' line (numbers, and short labels under label keys)
  require_private_runner()        strict mode only: exit unless started by src/00_common/run_private.py
                                  (which sets JUN_RUN_PRIVATE=1)
  require_zones(inputs, outputs)  strict mode only: data inputs in qual/public/private; each output at least as restricted
Modes. Open mode (default, JUN_STRICT unset): require_private_runner() and require_zones() are no-ops; agg() still applies
the structural checks (numbers or short labels only; identifier-shaped numbers, pair ids, hex runs and clinical vocabulary
are refused) and skips only the keyed shingle-index step when JUN_TEXT_INDEX is unset. Strict mode (JUN_STRICT=1):
scripts refuse to run outside run_private.py, zones are enforced, and agg() requires the shingle index JUN_TEXT_INDEX
(built with textindex.py). Strict mode is recommended whenever a console or log may be seen by a hosted AI tool.
"""
import os, re, sys, json, math, hashlib
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
sys.path.insert(0, _HERE)   # leakcheck and textindex are siblings
from leakcheck import clinical_phrase, walk_json, name_ok  # noqa: E402
import leakcheck as _LC  # noqa: E402
ROOT = _paths.WORK
IDPAT = re.compile(r"(?<![0-9A-Za-z])(?:[sp]?[15]\d{7}|[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8})(?![0-9A-Za-z])")
MAXS = 200
class LeakError(ValueError): pass
def _check(o, path='$'):
    if isinstance(o, bool) or o is None:
        return
    if isinstance(o, int) or (isinstance(o, float) and o == o and abs(o) < 1e18 and o.is_integer()):
        if IDPAT.search(str(int(o))): raise LeakError(f'identifier-like number at {path}')
        if isinstance(o, int): return
    if isinstance(o, str):
        if len(o) > MAXS: raise LeakError(f'string longer than {MAXS} at {path}')
        if IDPAT.search(o): raise LeakError(f'identifier pattern at {path}')
        if clinical_phrase(o): raise LeakError(f'clinical phrase at {path}')
    elif isinstance(o, dict):
        for n, (k, v) in enumerate(o.items()):
            ks = str(k)
            if IDPAT.search(ks) or re.search(r'\d{6,}', ks): raise LeakError(f'id-like key at {path}')
            if len(ks) > 64 or clinical_phrase(ks): raise LeakError(f'text key at {path}')
            _check(v, f'{path}.<key{n}>')
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o): _check(v, f'{path}[{i}]')
    elif isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        raise LeakError(f'non-finite float at {path}; use null')
def _under(path, sub):
    p = os.path.realpath(path); base = os.path.realpath(os.path.join(ROOT, sub))
    if not ROOT or not (p == base or p.startswith(base + os.sep)): raise LeakError(f'path must be under $JUN_WORK/{sub}')
def write_private(path, rows):
    _under(path, 'private'); os.umask(0o077); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    os.chmod(path, 0o600); return path
def _structural(obj):
    reasons = []; walk_json(obj, '$', reasons, MAXS)
    if reasons: raise LeakError('refused: ' + '; '.join(sorted({r.split(' at ')[0] for r in reasons})))
def require_private_runner():
    """Strict mode (JUN_STRICT=1): refuse to run unless started by run_private.py. Open mode: no-op."""
    if _paths.STRICT and os.environ.get('JUN_RUN_PRIVATE') != '1':
        raise SystemExit('JUN_STRICT=1: run this script through src/00_common/run_private.py')
ZONES = ('qual', 'public', 'private')   # in increasing restriction
def zone(path):
    q = os.path.realpath(path); r = os.path.realpath(ROOT) if ROOT else None
    if not r: return 'outside'
    for z in ZONES + ('results',):
        b = os.path.join(r, z)
        if q == b or q.startswith(b + os.sep): return z
    return 'outside'
def require_zones(inputs, outputs):
    """Strict mode (JUN_STRICT=1): refuse a run whose data inputs are outside qual/, public/, private/ (under $JUN_WORK),
    or whose outputs are less restricted. Open mode: no-op."""
    if not _paths.STRICT: return
    zi = [zone(p) for p in inputs]; zo = [zone(p) for p in outputs]
    if any(z not in ZONES for z in zi + zo): raise SystemExit('data inputs and outputs must be under $JUN_WORK/{qual,public,private}')
    need = max(ZONES.index(z) for z in zi) if zi else 0
    if any(ZONES.index(z) < need for z in zo): raise SystemExit('an output is less restricted than its input; write it under a stricter zone')
def write_agg(path, obj):
    _under(path, 'results'); _check(obj); _structural(obj)
    if not name_ok(os.path.relpath(os.path.realpath(path), os.path.realpath(os.path.join(ROOT, 'results')))): raise LeakError('bad file name')
    os.umask(0o077); os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path); return path
def agg(**kv):
    s = ' '.join(f'{k}={v}' for k, v in kv.items()); _check(s)
    if not _LC.agg_ok(s, os.environ.get('JUN_TEXT_INDEX')): raise LeakError('agg line refused (labels only under label keys; numbers elsewhere)')
    print('AGG ' + s, flush=True)
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
