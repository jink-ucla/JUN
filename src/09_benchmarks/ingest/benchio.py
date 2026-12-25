#!/usr/bin/env python3
"""JUN2 benchmark ingest helpers (stdlib only; imported by the release adapters of src/09_benchmarks/ingest/ as module
'bench_adapter_benchio', whose sha256 the readouts record).
  git_blob_sha1(path), sha256_file(path)     pins of a release file (git blob sha1 = the GitHub / Hugging Face 'oid')
  fetch_pinned(url, dest, size, blob)        HTTPS download of one pinned file (allowlisted hosts, no proxy, size and git blob
                                             sha1 verified before the file appears at dest, mode 600); used only by
                                             run_ingest.py --net
  stage_local(src, dest, size, blob=, sha256=)  the same from a local copy (a project copy or a reviewed mirror)
  text_rows(path)                            texts of a JSON text file: a list of strings or of {'text': ...}, JSON lines of
                                             {'text': ...}, or {'text': [...]} (the Hugging Face json loader's 'text' column)
  csv_columns(path, keep)                    (header, rows with only the columns in keep): label-free reads of a label file
  literal_assign(path, name)                 the value of a top-level literal assignment of a Python file, evaluated from its
                                             AST without executing it (RadJudge/test_cases.py)
  isolated_assign(path, name)                fallback: execute the file in a child process with no network (unshare -rn),
                                             no file growth (prlimit --fsize=0), no builtins import, empty cwd and env
  AdapterRefused                             a release that does not match its adapter's declared format (run_ingest.py
                                             refuses with the reason; nothing is ingested)"""
import os, re, ast, sys, json, csv, shutil, hashlib, tempfile, subprocess
csv.field_size_limit(1 << 30)
ALLOWED_HOSTS = ('huggingface.co', 'raw.githubusercontent.com')
MAX_BYTES = 64 << 20


class AdapterRefused(Exception):
    """A release that does not match the adapter's declared format; the message is a short reason code (no data)."""


def git_blob_sha1(path):
    """sha1 of b'blob <size>\\0' + content: the 'oid' the GitHub and Hugging Face tree APIs report for a regular file."""
    h = hashlib.sha1(b'blob %d\0' % os.path.getsize(path))
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def _verify(path, size, blob=None, sha256=None):
    if size is not None and os.path.getsize(path) != size: raise AdapterRefused('pinned_size_differs')
    if blob is not None and git_blob_sha1(path) != blob: raise AdapterRefused('pinned_git_blob_sha1_differs')
    if sha256 is not None and sha256_file(path) != sha256: raise AdapterRefused('pinned_sha256_differs')


def _private_write(dest):
    os.makedirs(os.path.dirname(dest), mode=0o700, exist_ok=True)
    part = dest + '.part'
    if os.path.lexists(part): os.remove(part)
    return part


def fetch_pinned(url, dest, size, blob=None, sha256=None, timeout=60):
    """Download url (https, an allowlisted host, redirects only to allowlisted hosts) to dest; refuse unless the bytes have
    the pinned size and git blob sha1 (and sha256 when given). Proxy variables are bypassed on purpose (also those that
    run_private.py --no-network points at a dead address): this is an explicit, pinned, allowlisted fetch of a public
    release."""
    import urllib.request, urllib.parse
    u = urllib.parse.urlsplit(url)
    if u.scheme != 'https' or u.hostname not in ALLOWED_HOSTS: raise AdapterRefused('url_not_allowlisted')

    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            v = urllib.parse.urlsplit(newurl)
            if v.scheme != 'https' or v.hostname not in ALLOWED_HOSTS: raise AdapterRefused('redirect_not_allowlisted')
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), Redirect)
    part = _private_write(dest); cap = (size if size is not None else MAX_BYTES) + 1
    with opener.open(urllib.request.Request(url, headers={'User-Agent': 'jun2r-ingest/1'}), timeout=timeout) as r, \
            os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        n = 0
        while True:
            b = r.read(1 << 20)
            if not b: break
            n += len(b)
            if n > cap: break
            f.write(b)
    try: _verify(part, size, blob, sha256)
    except AdapterRefused: os.remove(part); raise
    os.replace(part, dest)
    return dest


def stage_local(src, dest, size=None, blob=None, sha256=None):
    """Copy a local copy of a pinned file to dest (mode 600) and verify the pins on the copy."""
    if blob is None and sha256 is None: raise AdapterRefused('local_copy_without_pin')
    part = _private_write(dest)
    with open(src, 'rb') as a, os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as b: shutil.copyfileobj(a, b)
    try: _verify(part, size, blob, sha256)
    except AdapterRefused: os.remove(part); raise
    os.replace(part, dest)
    return dest


# ------------------------------------------------------------------------------------------------ release readers
def text_rows(path):
    """The texts of a JSON text file, in file order (see the module docstring for the accepted shapes)."""
    with open(path, encoding='utf-8-sig') as f: raw = f.read()
    s = raw.strip()
    if not s: return []
    try: o = json.loads(s); lines = None
    except json.JSONDecodeError: o, lines = None, [json.loads(l) for l in raw.splitlines() if l.strip()]
    if lines is not None: rows = lines
    elif isinstance(o, list): rows = o
    elif isinstance(o, dict) and isinstance(o.get('text'), list) and len(o) == 1: rows = o['text']
    elif isinstance(o, dict) and isinstance(o.get('text'), str): rows = [o]
    else: raise AdapterRefused('text_file_shape_unknown')
    out = []
    for r in rows:
        if isinstance(r, str): out.append(r)
        elif isinstance(r, dict) and isinstance(r.get('text'), str): out.append(r['text'])
        else: raise AdapterRefused('text_row_shape_unknown')
    return out


def csv_columns(path, keep=()):
    """(header, [{column: value} for the columns in keep only], number of rows) of a CSV file; every other column is
    dropped as it is read, so a label column never leaves this function."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f); hdr = list(rd.fieldnames or []); rows = [{k: r.get(k) for k in keep if k in hdr} for r in rd]
    return hdr, rows, len(rows)


def norm_header(h):
    return re.sub(r'[^a-z0-9]+', '_', str(h or '').strip().lower()).strip('_')


def ws(t):
    return ' '.join(str(t or '').split())


# ------------------------------------------------------------------------------------------------ RadJudge test cases
class NotLiteral(Exception):
    pass


def _ev(node, env):
    """Evaluate a literal expression node: constants, lists, tuples, dicts (incl. **literal), names bound earlier at top
    level, '+' of strings / lists / tuples, unary minus, simple f-strings and dict(k=...) calls. Anything else: NotLiteral."""
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.List): return [_ev(e, env) for e in node.elts]
    if isinstance(node, ast.Tuple): return tuple(_ev(e, env) for e in node.elts)
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                m = _ev(v, env)
                if not isinstance(m, dict): raise NotLiteral('dict_unpack')
                out.update(m)
            else: out[_ev(k, env)] = _ev(v, env)
        return out
    if isinstance(node, ast.Name):
        if node.id in env: return env[node.id]
        raise NotLiteral(f'name:{node.id}')
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _ev(node.left, env), _ev(node.right, env)
        if type(a) is type(b) and isinstance(a, (str, list, tuple)): return a + b
        raise NotLiteral('add')
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        a = _ev(node.operand, env)
        if isinstance(a, (int, float)) and not isinstance(a, bool): return -a
        raise NotLiteral('usub')
    if isinstance(node, ast.JoinedStr):
        out = []
        for v in node.values:
            if isinstance(v, ast.Constant): out.append(v.value)
            elif isinstance(v, ast.FormattedValue) and v.conversion == -1 and v.format_spec is None:
                x = _ev(v.value, env)
                if not isinstance(x, (str, int, float)) or isinstance(x, bool): raise NotLiteral('fstring_value')
                out.append(format(x, ''))
            else: raise NotLiteral('fstring')
        return ''.join(out)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict' and not node.args \
            and all(k.arg is not None for k in node.keywords):
        return {k.arg: _ev(k.value, env) for k in node.keywords}
    raise NotLiteral(type(node).__name__)


def _main_guard(st):
    t = st.test
    return isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == '__name__'


def literal_assign(path, name):
    """The value bound to `name` at the top level of a Python source file, computed from its AST without executing any code.
    Top-level statements allowed: docstrings, imports (not run; a name they bind is unknown), function or class definitions
    (not run), `if __name__ == ...` blocks (not run), and assignments / augmented '+=' assignments whose values are literal
    (names may refer to earlier literal assignments). Any other top-level statement, or a non-literal value of `name`,
    raises NotLiteral (the caller may then use isolated_assign)."""
    with open(path, encoding='utf-8') as f: tree = ast.parse(f.read(), filename=os.path.basename(path))
    env, bad = {}, {}
    for st in tree.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant): continue
        if isinstance(st, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for n in getattr(st, 'names', []): env.pop((n.asname or n.name).split('.')[0], None)
            if hasattr(st, 'name'): env.pop(st.name, None)
            continue
        if isinstance(st, ast.If) and _main_guard(st): continue
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            tg = st.targets if isinstance(st, ast.Assign) else [st.target]
            if not all(isinstance(t, ast.Name) for t in tg): raise NotLiteral('assign_target')
            if st.value is None: continue
            try: v = _ev(st.value, env); err = None
            except NotLiteral as e: v, err = None, str(e)
            for t in tg:
                if err is None: env[t.id] = v; bad.pop(t.id, None)
                else: env.pop(t.id, None); bad[t.id] = err
            continue
        if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name) and isinstance(st.op, ast.Add):
            if st.target.id not in env: raise NotLiteral('augassign_unknown')
            a, b = env[st.target.id], _ev(st.value, env)
            if type(a) is not type(b) or not isinstance(a, (str, list, tuple)): raise NotLiteral('augassign')
            env[st.target.id] = a + b; continue
        raise NotLiteral(f'statement:{type(st).__name__}')
    if name in bad: raise NotLiteral(f'value:{bad[name]}')
    if name not in env: raise NotLiteral('name_not_assigned')
    return env[name]


_ISO = r'''
import sys, json
src = sys.stdin.buffer.read().decode('utf-8')
SAFE = {k: __builtins__.__dict__[k] if hasattr(__builtins__, '__dict__') else __builtins__[k] for k in
        ('dict', 'list', 'tuple', 'str', 'int', 'float', 'bool', 'len', 'range', 'enumerate', 'zip', 'sorted', 'min', 'max',
         'sum', 'reversed', 'set', 'frozenset', 'any', 'all', 'isinstance')}
g = {'__builtins__': SAFE, '__name__': 'bench_case_file'}
exec(compile(src, 'case_file.py', 'exec'), g)
def enc(o):
    if isinstance(o, tuple): return {'__tuple__': [enc(x) for x in o]}
    if isinstance(o, list): return [enc(x) for x in o]
    if isinstance(o, dict): return {'__dict__': [[enc(k), enc(v)] for k, v in o.items()]}
    if o is None or isinstance(o, (str, int, float, bool)): return o
    raise TypeError('not plain data')
sys.stdout.write(json.dumps(enc(g[NAME])))
'''


def _dec(o):
    if isinstance(o, list): return [_dec(x) for x in o]
    if isinstance(o, dict) and set(o) == {'__tuple__'}: return tuple(_dec(x) for x in o['__tuple__'])
    if isinstance(o, dict) and set(o) == {'__dict__'}: return {_dec(k): _dec(v) for k, v in o['__dict__']}
    return o


def isolated_assign(path, name, timeout=60):
    """Execute the file in a child interpreter (-I -S) inside a new user+network namespace (unshare -rn: no network), with
    RLIMIT_FSIZE 0 (prlimit: no file can grow), an empty temporary cwd, an empty environment and builtins without __import__
    or open; return the plain-data value bound to `name` (tuples kept). Refuses if the isolation tools are missing."""
    for tool in ('unshare', 'prlimit'):
        if not shutil.which(tool): raise AdapterRefused('isolation_tool_missing')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,60}', name): raise AdapterRefused('bad_name')
    with open(path, 'rb') as f: src = f.read()
    with tempfile.TemporaryDirectory(prefix='jun2r_iso_') as cwd:
        os.chmod(cwd, 0o500)
        p = subprocess.run([shutil.which('unshare'), '-rn', shutil.which('prlimit'), '--fsize=0', '--', sys.executable, '-I', '-S', '-c',
                            _ISO.replace('NAME', repr(name))], input=src, capture_output=True, cwd=cwd, env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8'},
                           timeout=timeout)
    if p.returncode != 0: raise AdapterRefused('isolated_execution_failed')
    return _dec(json.loads(p.stdout.decode('utf-8')))


def assigned_value(path, name):
    """literal_assign, else isolated_assign. Returns (value, how)."""
    try: return literal_assign(path, name), 'ast_literal'
    except NotLiteral: return isolated_assign(path, name), 'isolated_execution'
