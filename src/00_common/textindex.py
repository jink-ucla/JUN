"""Deterministic keyed hashed-shingle index of restricted report corpora + file checker.
Never prints or stores text: only keyed 64-bit hashes and integers. The built index (<name>.npz) and its key
(<name>.key, 32 random bytes) are restricted derived data of the credentialed corpora: keep both under
$JUN_WORK/private, mode 600, and never copy or commit them. Point JUN_TEXT_INDEX at the .npz for strict mode.
  build:  python3 -I textindex.py build <index.npz> --corpora corpora.json
          corpora.json = list of {name, format: csv|csv_all|jsonl|json|zip|txt_tree, path (glob allowed), fields, generic}
          (template: configs/corpora.example.json; the paths point to your own credentialed copies)
  check:  python3 -I textindex.py check <index.npz> [--allow FILE ...] <file> [<file> ...]
          shingles that also occur in an --allow file are ignored (e.g. author-written synthetic reports)
Output per file: OK | FLAG <corpus>:<rare_hits>/<records_with_>=2_hits> ... | ERROR <class>,
followed by the path with digit runs of 5+ and hex runs of 10+ masked.
"""
import os, sys, re, json, csv, glob, hashlib, secrets
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
import numpy as np  # noqa: E402
csv.field_size_limit(10**9)
K = 8
TOK = re.compile(r"[a-z0-9]+")
# MIMIC-style identifiers: study s5xxxxxxx, subject p1xxxxxxx, bare 8-digit 5xxxxxxx/1xxxxxxx, dicom 5x8-hex groups
IDPAT = re.compile(r"(?<![0-9A-Za-z])(?:[sp]?[15]\d{7}|[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8})(?![0-9A-Za-z])", re.I)
PW = np.array([pow(1000003, K - 1 - j, 1 << 64) for j in range(K)], dtype=np.uint64)
_KEY = None
_cache = {}
def key_path(idx):
    return os.path.splitext(idx)[0] + '.key'
def use_key(idx, create=False):
    """Load the index key (create it at build time). Every hash depends on it, so a copied index alone is useless."""
    global _KEY, _cache
    kp = key_path(idx)
    if create and not os.path.exists(kp):
        fd = os.open(kp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600); os.write(fd, secrets.token_bytes(32)); os.close(fd)
    k = open(kp, 'rb').read()
    if len(k) != 32: raise ValueError('bad index key')
    if k != _KEY: _KEY = k; _cache = {}
def th(t):
    v = _cache.get(t)
    if v is None:
        if _KEY is None: raise RuntimeError('index key not loaded')
        v = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8, key=_KEY).digest(), 'little'); _cache[t] = v
    return v
def shingles(text):
    toks = TOK.findall(text.lower()); n = len(toks)
    if n < K: return np.empty(0, dtype=np.uint64)
    t = np.fromiter((th(x) for x in toks), dtype=np.uint64, count=n); m = n - K + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for j in range(K): h += t[j:j + m] * PW[j]
    return h
def mask(p):
    return re.sub(r'\d{5,}', '<n>', re.sub(r'[0-9a-fA-F]{10,}', '<h>', p))
def _strings(o, out):
    if isinstance(o, str): out.append(o)
    elif isinstance(o, dict):
        for v in o.values(): _strings(v, out)
    elif isinstance(o, list):
        for v in o: _strings(v, out)
def read_corpus(c):
    f = c["format"]; out = []
    paths = sorted(glob.glob(c["path"], recursive=True)) or [c["path"]]   # a missing path fails loudly below
    for path in paths:
        if f == "csv":
            for r in csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")):
                out += [r.get(k) or "" for k in c["fields"]]
        elif f == "csv_all":
            for row in csv.reader(open(path, newline="", encoding="utf-8", errors="replace")):
                out += [x for x in row if x]
        elif f == "jsonl":
            for l in open(path, encoding="utf-8", errors="replace"):
                try: r = json.loads(l)
                except Exception: continue
                out += [str(r.get(k) or "") for k in c["fields"]]
        elif f == "json":   # every string value of a .json file, or of each line of a .jsonl file
            if path.endswith(".jsonl"):
                for l in open(path, encoding="utf-8", errors="replace"):
                    try: _strings(json.loads(l), out)
                    except Exception: continue
            else:
                _strings(json.load(open(path, encoding="utf-8", errors="replace")), out)
        elif f == "zip":   # e.g. mimic-cxr-reports.zip with files/pXX/pXXXXXXXX/sXXXXXXXX.txt
            import zipfile
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    if n.endswith(".txt"): out.append(z.read(n).decode("utf-8", "replace"))
        elif f == "txt_tree":
            for dp, dn, fn in os.walk(path):
                for x in fn:
                    if x.endswith(".txt"): out.append(open(os.path.join(dp, x), encoding="utf-8", errors="replace").read())
        else:
            raise ValueError("unknown corpus format " + f)
    return out
def corpora(cfg):
    if not cfg: raise ValueError('no corpora given: pass --corpora <json> (template: configs/corpora.example.json)')
    for c in cfg:
        yield c["name"], read_corpus(c), bool(c.get("generic"))
def build(out, cfg):
    os.umask(0o077); use_key(out, create=True)
    names = []; per = {}; generic_names = []
    for name, texts, is_generic in corpora(cfg):
        if is_generic: generic_names.append(name)
        hs, rs = [], []
        for i, t in enumerate(texts):
            if t:
                x = np.unique(shingles(t)); hs.append(x); rs.append(np.full(len(x), i, dtype=np.int64))
        if not hs: raise ValueError(f'corpus {name} is empty')
        H = np.concatenate(hs); R = np.concatenate(rs)
        o = np.argsort(H, kind='stable'); per[name] = (H[o], R[o]); names.append(name)
    gH = np.concatenate([per[n][0] for n in generic_names]) if generic_names else np.empty(0, dtype=np.uint64)
    gu, gc = np.unique(gH, return_counts=True); generic = gu[gc > 2]
    arrs = {}
    for name in names:
        H, R = per[name]; u, c = np.unique(H, return_counts=True)
        notgen = ~np.isin(u, generic, assume_unique=True)
        rare = ((c <= 2) & notgen) if name in generic_names else notgen   # benchmark texts repeat per candidate row
        keep = np.isin(H, u[rare])
        arrs[name + '_H'] = H[keep]; arrs[name + '_R'] = R[keep]
    np.savez(out, names=np.array(names), **arrs)
    os.chmod(out, 0o600)
    print('built', {n: int(len(arrs[n + '_H'])) for n in names})
def file_strings(p):
    data = open(p, encoding='utf-8', errors='replace').read()
    out = [data]
    if p.endswith('.json'):
        try: v = []; _strings(json.loads(data), v); out.append('\n'.join(v))   # decoded values: \uXXXX escapes cannot split tokens
        except Exception: out.append(data.replace('\\n', ' ').replace('\\"', '"'))
    elif p.endswith('.jsonl'):
        v = []
        for l in data.splitlines():
            try: _strings(json.loads(l), v)
            except Exception: continue
        out.append('\n'.join(v))
    return out
def check(idx, files, allow=()):
    use_key(idx)
    z = np.load(idx); names = [str(n) for n in z['names']]
    ah = [shingles(s) for a in allow for s in file_strings(a)]
    allow_h = np.unique(np.concatenate(ah)) if ah else np.empty(0, dtype=np.uint64)
    for p in files:
        mp = mask(p)
        try:
            strs = file_strings(p)
            fh = np.unique(np.concatenate([shingles(s) for s in strs]))
        except Exception as e:
            print(f'ERROR {type(e).__name__}  {mp}'); continue
        if len(allow_h): fh = np.setdiff1d(fh, allow_h, assume_unique=True)
        flags = []
        ids = len(IDPAT.findall(strs[0]))
        if ids: flags.append(f'IDS:{ids}')
        for n in names:
            H = z[n + '_H']; R = z[n + '_R']
            m = np.isin(H, fh)
            if m.any():
                ur, rc = np.unique(R[m], return_counts=True)
                flags.append(f'{n}:{int(m.sum())}/{int((rc >= 2).sum())}')
        print(('FLAG ' + ' '.join(flags) if flags else 'OK') + f'  {mp}')
if __name__ == '__main__':
    a = sys.argv[1:]
    cfg = None; allow = []
    if '--corpora' in a:
        i = a.index('--corpora'); cfg = json.load(open(a[i + 1])); del a[i:i + 2]
    while '--allow' in a:
        i = a.index('--allow'); allow.append(a[i + 1]); del a[i:i + 2]
    if len(a) < 2 or a[0] not in ('build', 'check'): sys.exit(__doc__)
    if a[0] == 'build':
        if cfg is None: sys.exit('build requires --corpora <json> (template: configs/corpora.example.json)')
        build(a[1], cfg)
    else: check(a[1], a[2:], allow)
