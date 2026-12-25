"""The output leak gate in open and strict mode (synthetic; reads no data; JUN_WORK is an empty temporary folder).
Open mode (default): agg prints numeric lines and short labels, and refuses an identifier-shaped number and clinical words;
write_private writes mode 600 under $JUN_WORK/private only; write_agg writes aggregate JSON under $JUN_WORK/results only and
refuses long strings. Strict mode (JUN_STRICT=1, checked in a child process because _paths reads the mode at import):
without JUN_TEXT_INDEX, agg refuses; outside run_private.py, require_private_runner refuses; require_zones refuses inputs
outside $JUN_WORK/{qual,public,private}.
Run: python3 tests/test_safeio.py   (needs numpy: requirements/core.txt)"""
import os, sys, json, stat, tempfile, subprocess, contextlib, io, atexit, shutil
os.environ['JUN_WORK'] = WORK = tempfile.mkdtemp(prefix='jun_work_')
atexit.register(shutil.rmtree, WORK, True)
for k in ('JUN_STRICT', 'JUN_TEXT_INDEX', 'JUN_RUN_PRIVATE'): os.environ.pop(k, None)
sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio  # noqa: E402

assert not _paths.STRICT and _paths.WORK == os.path.abspath(WORK)


def refused(f, *a, **k):
    try:
        with contextlib.redirect_stdout(io.StringIO()): f(*a, **k)
    except (safeio.LeakError, SystemExit):
        return True
    return False


# open mode: agg
buf = io.StringIO()
with contextlib.redirect_stdout(buf): safeio.agg(step='test', n=3, tau=0.512, status='ok')
assert buf.getvalue() == 'AGG step=test n=3 tau=0.512 status=ok\n', buf.getvalue()
assert refused(safeio.agg, step='test', n=51234567)                   # an identifier-shaped number
assert refused(safeio.agg, step='pneumothorax')                       # a clinical word under a label key
assert refused(safeio.agg, note='free text')                          # text under a non-label key
# open mode: the gates are no-ops
assert safeio.require_private_runner() is None and safeio.require_zones(['/nowhere/in.jsonl'], ['/nowhere/out.jsonl']) is None

# writers and zones
p = safeio.write_private(os.path.join(WORK, 'private', 'x', 'rows.jsonl'), [{'pair_uid': 'a', 'v': 1}])
assert stat.S_IMODE(os.stat(p).st_mode) == 0o600 and json.loads(open(p).read()) == {'pair_uid': 'a', 'v': 1}
assert refused(safeio.write_private, os.path.join(WORK, 'results', 'rows.jsonl'), [{'v': 1}])
assert refused(safeio.write_private, os.path.join(WORK, 'private', '..', 'rows.jsonl'), [{'v': 1}])
q = safeio.write_agg(os.path.join(WORK, 'results', 'T', 'summary.json'), {'tau': 0.5, 'n': 200, 'status': 'ok'})
assert json.load(open(q)) == {'n': 200, 'status': 'ok', 'tau': 0.5}
assert refused(safeio.write_agg, os.path.join(WORK, 'private', 'summary.json'), {'n': 1})
assert refused(safeio.write_agg, os.path.join(WORK, 'results', 'long.json'), {'text': 'x' * 300})
assert refused(safeio.write_agg, os.path.join(WORK, 'results', 'id.json'), {'n': 51234567})
assert safeio.zone(os.path.join(WORK, 'qual', 'a')) == 'qual' and safeio.zone(os.path.join(WORK, 'elsewhere')) == 'outside'

# strict mode, in a child process
CHILD = r'''
import os, sys
sys.path[1:1] = [sys.argv[1]]
import _paths, safeio
assert _paths.STRICT
def refused(f, *a, **k):
    try: f(*a, **k)
    except (safeio.LeakError, SystemExit) as e: return str(e)
    return None
r = refused(safeio.require_private_runner); assert r and 'run_private' in r, r
os.environ['JUN_RUN_PRIVATE'] = '1'
assert safeio.require_private_runner() is None
assert refused(safeio.agg, step='test', n=1)                          # no shingle index: fails closed
w = os.environ['JUN_WORK']
assert refused(safeio.require_zones, ['/nowhere/in.jsonl'], [os.path.join(w, 'private', 'o.jsonl')])
r = refused(safeio.require_zones, [os.path.join(w, 'private', 'i.jsonl')], [os.path.join(w, 'qual', 'o.jsonl')])
assert r and 'less restricted' in r, r
assert safeio.require_zones([os.path.join(w, 'qual', 'i.jsonl')], [os.path.join(w, 'private', 'o.jsonl')]) is None
print('strict ok')
'''
env = dict(os.environ, JUN_STRICT='1', PYTHONDONTWRITEBYTECODE='1'); env.pop('JUN_TEXT_INDEX', None); env.pop('JUN_RUN_PRIVATE', None)
r = subprocess.run([sys.executable, '-B', '-c', CHILD, _paths.SRC], capture_output=True, text=True, env=env)
assert r.returncode == 0 and 'strict ok' in r.stdout, (r.returncode, r.stderr[-2000:])
print('safeio tests passed')
