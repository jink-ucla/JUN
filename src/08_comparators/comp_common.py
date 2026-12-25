#!/usr/bin/env python3
"""Shared helpers of the JUN2 comparator runners in src/08_comparators/.
Standard library plus safeio; vLLM is imported only inside vllm_generate(). Imported by medval_run.py,
chest2err_run.py, crepe_run.py and radeval_run.py; never run on its own. Every runner (recommended: run through src/00_common/run_private.py, enforced when JUN_STRICT=1) reads one private
manifest (JSONL rows {pair_uid, reference, candidate, ...}); writes one private JSONL output (mode 600), one row per pair, flushed as it goes:
  {"pair_uid": ..., ["gens": [{"text", "finish_reason", "n_tokens"}],] "result": {"count": int >= 0, "score": number or
   null, ...native fields} | null, ["error": "<class>" when result is null,] "meta": {...settings...}}
'result' null = an output the runner could not read (it takes the system's no-error value at scoring; it is never
dropped). 'count' is the error count of the evaluator, 'score' its native score (orientation in each runner's docstring).
Resume: pairs already written are skipped (error rows too: decoding is deterministic or seeded, a retry repeats them); a
partial last line left by a kill is dropped and an unterminated complete one is terminated; an output written with other
settings (meta) or for pairs outside the manifest is refused, so a changed setting needs a new output path.
--smoke: the first 5 manifest rows only, and a manifest whose path names a benchmark (dev924, rtest*, renum_test*, rexval,
radevalx, expert, official, refisco, bench/ or bench_ (the ingest's label-free text manifests bench_<set>.jsonl), labels/,
downloads/) is refused: smoke tests run on synthetic-validation pairs only.
Prints AGG counts only; the exception message of a failed pair (it may quote the output) is never printed or stored."""
import os, re, sys, json, hashlib, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio  # noqa: E402
NATIVE = (ValueError, KeyError, TypeError, AttributeError, IndexError)     # output-reading failures: the pair gets result null
SMOKE_N = 5
BENCH = re.compile(r'(?i)(dev924|rtest|renum_test|rexval|radevalx|expert|official|refisco|(^|/)bench[/_]|(^|/)labels/|(^|/)downloads/)')
HERE = os.path.dirname(os.path.abspath(__file__))


def sha256_file(p):
    return safeio.sha256_file(p)


def code_sha256(runner_file):
    """sha256 over the runner and this module (any edit changes the meta, so a partial output is never resumed across it)."""
    h = hashlib.sha256()
    for p in (os.path.abspath(runner_file), os.path.abspath(__file__)):
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def refuse(name, check):
    safeio.agg(step='comp', unit=name, status='refused', check=check)
    raise SystemExit(f'{name}: refused ({check})')


def base_args(ap):
    ap.add_argument('--model', required=True, help='model directory (local weights)')
    ap.add_argument('--manifest', required=True, help='private JSONL with pair_uid, reference, candidate')
    ap.add_argument('--output', required=True, help='private JSONL output (resumed if it exists)')
    ap.add_argument('--smoke', action='store_true', help='first 5 rows of a non-benchmark manifest (synthetic-validation smoke)')
    return ap


def start(a, name):
    """Checks shared by every runner. Returns the manifest rows (the first 5 in smoke mode)."""
    safeio.require_private_runner(); os.umask(0o077)
    safeio.require_zones([a.manifest], [a.output])
    if a.smoke and BENCH.search(os.path.relpath(os.path.realpath(a.manifest), os.path.realpath(WORK))):
        refuse(name, 'smoke_on_benchmark_manifest')
    rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
    uids = [r.get('pair_uid') if isinstance(r, dict) else None for r in rows]
    if not rows or not all(isinstance(u, str) and u for u in uids) or len(set(uids)) != len(uids): refuse(name, 'manifest_pair_uid')
    if not all(isinstance(r.get('reference'), str) and isinstance(r.get('candidate'), str) for r in rows): refuse(name, 'manifest_texts')
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), mode=0o700, exist_ok=True)
    return rows[:SMOKE_N] if a.smoke else rows


def resume(path, meta, uids, name):
    """(pair_uids already written, rows among them with result null) of an existing output."""
    if not os.path.exists(path): return set(), 0
    with open(path, 'rb') as f: data = f.read()
    done, err, keep = set(), 0, 0
    for line in data.splitlines(keepends=True):
        if line.strip():
            try: r = json.loads(line)
            except Exception: break                                  # a partial last line after a kill: dropped
            if not isinstance(r, dict) or not isinstance(r.get('pair_uid'), str): break
            if r.get('meta') != meta: refuse(name, 'output_written_with_other_settings')
            if r['pair_uid'] not in uids: refuse(name, 'output_from_another_manifest')
            done.add(r['pair_uid']); err += r.get('result') is None
        keep += len(line)
    if keep < len(data) or (data and not data.endswith(b'\n')):
        with open(path, 'r+b') as f:
            f.truncate(keep)
            if keep and not data[:keep].endswith(b'\n'): f.seek(keep); f.write(b'\n')
    return done, err


class Out:
    """Append-only writer: one JSON line per pair, flushed; mode 600 on close."""
    def __init__(self, path):
        self.path = path; self.f = open(path, 'a', encoding='utf-8')

    def write(self, row):
        self.f.write(json.dumps(row) + '\n'); self.f.flush()

    def close(self):
        self.f.close(); os.chmod(self.path, 0o600)


def write_once(path, out_rows):
    """The whole output at once (the batch wrappers): a temporary file at mode 600, then renamed over path."""
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f: f.write(''.join(json.dumps(r) + '\n' for r in out_rows))
    os.chmod(tmp, 0o600); os.replace(tmp, path)


def jsonl_rows(path):
    """Rows of a JSONL file written by a wrapped evaluator, or None if it is missing or does not parse in full."""
    if not os.path.exists(path): return None
    try:
        with open(path, encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]
    except ValueError: return None


def row(uid, meta, result, error=None, gens=None):
    r = {'pair_uid': uid}
    if gens is not None: r['gens'] = gens
    r['result'] = result
    if result is None: r['error'] = error or 'Unread'
    r['meta'] = meta
    return r


def nonneg_int(v):
    """An error count as an int >= 0: ints, integral floats and digit strings; ValueError otherwise."""
    if isinstance(v, bool): raise ValueError('boolean count')
    if isinstance(v, int): x = v
    elif isinstance(v, float) and v.is_integer(): x = int(v)
    elif isinstance(v, str) and re.fullmatch(r'\s*\d{1,4}\s*', v): x = int(v)
    else: raise ValueError('count is not an integer')
    if x < 0: raise ValueError('negative count')
    return x


def float_or_none(v):
    if isinstance(v, bool) or v is None: return None
    try: x = float(v)
    except (TypeError, ValueError): return None
    return x if x == x and abs(x) != float('inf') else None


def json_object_at(t, start):
    """The JSON object whose '{' is the last one before index start, matched string-aware; None if it does not parse."""
    s = t.rfind('{', 0, start)
    if s < 0: return None
    depth, inq, esc = 0, False, False
    for i in range(s, len(t)):
        c = t[i]
        if inq:
            if esc: esc = False
            elif c == '\\': esc = True
            elif c == '"': inq = False
        elif c == '"': inq = True
        elif c == '{': depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                try: return json.loads(t[s:i + 1])
                except ValueError: return None
    return None


def done_agg(name, rows, done, err0, stats):
    safeio.agg(step='comp', unit=name, phase='done', rows=len(rows), written=len(done) + stats['new'], new=stats['new'],
              parsed=stats['parsed'], failed=err0 + stats['failed'], truncated=stats['truncated'], too_long=stats['too_long'])


def vllm_add_args(ap, max_model_len, max_tokens, temperature, top_p, top_k=-1, repetition_penalty=1.0, max_num_seqs=64):
    ap.add_argument('--tp', type=int, default=1); ap.add_argument('--max-model-len', type=int, default=max_model_len)
    ap.add_argument('--max-num-seqs', type=int, default=max_num_seqs); ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--max-tokens', type=int, default=max_tokens); ap.add_argument('--temperature', type=float, default=temperature)
    ap.add_argument('--top-p', type=float, default=top_p); ap.add_argument('--top-k', type=int, default=top_k)
    ap.add_argument('--repetition-penalty', type=float, default=repetition_penalty)
    return ap


def sampling_of(a):
    sp = {'temperature': a.temperature, 'top_p': a.top_p, 'max_tokens': a.max_tokens, 'seed': a.seed, 'n': 1,
          'repetition_penalty': a.repetition_penalty}
    if a.top_k > 0: sp['top_k'] = a.top_k
    return sp


def vllm_meta(a):
    return {'tp': a.tp, 'max_model_len': a.max_model_len, 'max_num_seqs': a.max_num_seqs, 'gpu_mem': a.gpu_mem, 'sampling': sampling_of(a)}


def vllm_generate(a, name, todo, prompt_ids, parse, meta, out):
    """One vLLM model load for every pending pair. prompt_ids(tokenizer, row) -> token ids; parse(text) -> result dict, or a
    NATIVE exception when the output cannot be read (result null, error = the class name). A prompt longer than
    max-model-len - max-tokens is not truncated: result null, error too_long. Returns the counters."""
    from vllm import LLM, SamplingParams
    st = collections.Counter(new=0, parsed=0, failed=0, truncated=0, too_long=0)
    if not todo: return st
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, seed=a.seed,
              gpu_memory_utilization=a.gpu_mem, dtype='auto', max_num_seqs=a.max_num_seqs)
    tok = llm.get_tokenizer(); sp = SamplingParams(**sampling_of(a))
    for i in range(0, len(todo), a.chunk):
        batch, prompts, long_ = todo[i:i + a.chunk], [], set()
        for r in batch:
            ids = list(prompt_ids(tok, r))
            if len(ids) + a.max_tokens > a.max_model_len: long_.add(r['pair_uid']); continue
            prompts.append({'prompt_token_ids': ids})
        gen = iter(llm.generate(prompts, sp, use_tqdm=False) if prompts else [])
        for r in batch:                                              # rows in manifest order, whatever the chunking
            if r['pair_uid'] in long_:
                out.write(row(r['pair_uid'], meta, None, 'too_long', gens=[])); st['new'] += 1; st['too_long'] += 1; st['failed'] += 1
                continue
            c = next(gen).outputs[0]; g = {'text': c.text, 'finish_reason': c.finish_reason, 'n_tokens': len(c.token_ids)}
            st['truncated'] += c.finish_reason == 'length'
            try: res, err = parse(c.text), None
            except NATIVE as e: res, err = None, type(e).__name__
            out.write(row(r['pair_uid'], meta, res, err, gens=[g])); st['new'] += 1
            st['parsed' if res is not None else 'failed'] += 1
        safeio.agg(step='comp', unit=name, written=st['new'], todo=len(todo), parsed=st['parsed'], failed=st['failed'], truncated=st['truncated'])
    return st
