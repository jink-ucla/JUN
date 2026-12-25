"""Import and compile smoke test (synthetic: reads no data; JUN_WORK points to an empty temporary folder).
Checks that every .py file of src/, tests/, scripts/ and examples/ parses; that no module basename occurs twice
(the bare-module import strategy of src/_paths.py relies on it); that every local module a file imports exists in the repository;
that no source, script, document or config file holds an absolute machine path (home, scratch, mount, *raid* storage or
interpreter folders);
and that the leaf libraries import.
Run: python3 tests/test_imports.py   (needs numpy and scipy: requirements/core.txt)"""
import os, sys, ast, re, tempfile, atexit, shutil
os.environ['JUN_WORK'] = tempfile.mkdtemp(prefix='jun_work_')
atexit.register(shutil.rmtree, os.environ['JUN_WORK'], True)
os.environ.pop('JUN_STRICT', None)
sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402

REPO = _paths.REPO
FOLDERS = ('src', 'tests', 'scripts', 'examples')
TEXT_FOLDERS = FOLDERS + ('docs', 'configs', 'prompts', 'requirements', 'supplement')
TEXT_FILES = ('README.md', 'NOTICE.md', 'env.example')
TEXT_EXT = ('.py', '.sh', '.md', '.json', '.sub', '.txt', '.example')
ABS = re.compile(r'(?<![\w.])/(?:home|Users|root|tmp|scratch|mnt|media|data|srv|opt|net|nfs|gpfs|lustre|\w*raid\w*|usr/bin/python3?)(?:/|\b)')
files = []
for top in FOLDERS:
    for dp, dn, fn in os.walk(os.path.join(REPO, top)):
        dn[:] = [d for d in dn if d != '__pycache__']
        files += [os.path.join(dp, f) for f in fn if f.endswith('.py')]
files.sort()
assert files, 'no source files found'

# 0. no absolute machine path in any shipped text file (code, scripts, documents, configs, prompts, requirements)
texts = [os.path.join(REPO, f) for f in TEXT_FILES if os.path.exists(os.path.join(REPO, f))]
for top in TEXT_FOLDERS:
    for dp, dn, fn in os.walk(os.path.join(REPO, top)):
        dn[:] = [d for d in dn if d != '__pycache__']
        texts += [os.path.join(dp, f) for f in fn if f.endswith(TEXT_EXT)]
for f in sorted(texts):
    with open(f, encoding='utf-8', errors='replace') as h: hit = ABS.search(h.read())
    assert not hit, f'absolute machine path in {os.path.relpath(f, REPO)}: {hit.group(0)}'

# 1. every file parses (a file that states 'Needs Python >= 3.12' is skipped on older interpreters)
trees, skipped = {}, []
for f in files:
    with open(f, encoding='utf-8') as h: src = h.read()
    try:
        trees[f] = ast.parse(src, f)
    except SyntaxError:
        if sys.version_info < (3, 12) and 'Needs Python >= 3.12' in src: skipped.append(os.path.relpath(f, REPO))
        else: raise

# 2. unique basenames among the importable modules (src/, tests/)
seen = {}
for f in files:
    if os.path.relpath(f, REPO).split(os.sep)[0] not in ('src', 'tests'): continue
    b = os.path.splitext(os.path.basename(f))[0]
    assert b not in seen, f'module name {b} occurs twice: {os.path.relpath(seen[b], REPO)} and {os.path.relpath(f, REPO)}'
    seen[b] = f

# 3. every imported name is the standard library, a repository module or a known third-party package
THIRD = {'numpy', 'scipy', 'pandas', 'sklearn', 'torch', 'transformers', 'peft', 'safetensors', 'huggingface_hub', 'vllm', 'radeval',
         'stanza', 'nltk', 'green_score', 'crepe', 'CRIMSON', 'chest2err', 'accelerate', 'datasets'}
std = set(getattr(sys, 'stdlib_module_names', ())) or set(sys.builtin_module_names)
unknown = []
for f, t in trees.items():
    for n in ast.walk(t):
        names = []
        if isinstance(n, ast.Import): names = [a.name.split('.')[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module: names = [n.module.split('.')[0]]
        for m in names:
            if m not in std and m not in seen and m not in THIRD and m != '_paths' and m != '__future__':
                unknown.append((os.path.relpath(f, REPO), m))
assert not unknown, f'unresolved imports: {unknown}'

# 4. the leaf libraries import (no data is read)
import importlib  # noqa: E402
for m in ('atoms', 'jun2lib', 'reconcile', 'gen_parse', 'cluster_bootstrap', 'safeio', 'r_guard', 'battery_ops', 'battery_sections',
          'cc3lib', 'r_names', 'report_norm'):
    importlib.import_module(m)

# 5. the inert shim stays inert, and a removed function fails loudly
import r_guard  # noqa: E402
assert r_guard.require() is None and r_guard.checked('x') == 'x' and r_guard.denied('x') is False and r_guard.gopen is open
try:
    r_guard.verify_code  # noqa: B018
    raise AssertionError('r_guard exposes a removed function')
except AttributeError:
    pass
print(f'imports test passed ({len(files)} files, {len(seen)} modules' + (f'; not parsed on Python < 3.12: {skipped}' if skipped else '') + ')')
