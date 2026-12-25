#!/usr/bin/env python3
"""JUN2 secondary-benchmark ingest (CPU, private; before the candidate adapters are trained). One step per benchmark release:
  1. stage the pinned release into private/JUN2/downloads/<set>/ (under $JUN_WORK): --net downloads every pinned file from
     its pinned URL (Hugging Face revision / GitHub commit; benchio.fetch_pinned), --from DIR copies it from a local copy
     (the release's relative paths under DIR); ReFiSco (credentialed, never downloaded) is copied from the local copy its
     adapter names ($JUN_REFISCO_CSV); every file is verified (bytes and git blob sha1, or sha256) before it is used;
  2. write the label-free non-member texts the adapter declares (RaTE-Eval train split) to
     private/JUN2/manifests/bench_<set>_nonmember.jsonl (the entry's exclusion_texts; write-once);
  3. r_ingest_benchmark.ingest(adapter, set, release): label-free member manifest bench_<set>.jsonl, member exclusion rows,
     results registry entry; the release (labels included) stays in its staged folder for the label readouts;
  4. m_official_membership.topup() when present: the registry-driven exclusion rows (members and non-members);
  5. results/JUN2/ingest_<bench>_stage.json: the pins verified, the source kind, the non-member manifest's rows and sha256,
     the top-up counts and the code's sha256 (counts and hashes only).
A release that does not match its adapter's declared format refuses with a reason (nothing ingested, the staged files are
removed); a header the adapter cannot resolve is written, names only, to private/JUN2/ingest/<set>_schema.json for the
authors. --check stages, runs the adapter and the ingest's dry run, and removes everything it staged. A set already
registered is skipped. --pins FILE overrides the adapter pins (tests on synthetic releases; recorded as pins_overridden).
Adapters and benchio load from src/09_benchmarks/ingest/<name>.py as modules bench_adapter_<name>.
Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1).
  run_ingest.py --bench rateeval|radpref|radjudge|refisco (--net | --from DIR | [refisco: $JUN_REFISCO_CSV]) [--check]"""
import os, sys, json, shutil, argparse, importlib.util
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
import safeio, r_ingest_benchmark as IB, m_official_membership as MO  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = _paths.WORK
REPO = os.path.dirname(os.path.realpath(_paths.SRC))
BENCH = {'rateeval': 'rateeval', 'radpref': 'radpref', 'radjudge': 'radjudge', 'refisco': 'refisco'}


def load(name):
    """src/09_benchmarks/ingest/<name>.py as module bench_adapter_<name> (the name r_registry's 'ingest' parser uses)."""
    mod = f'bench_adapter_{name}'
    if mod not in sys.modules:
        s = importlib.util.spec_from_file_location(mod, os.path.join(HERE, 'ingest', f'{name}.py')); m = importlib.util.module_from_spec(s)
        sys.modules[mod] = m; s.loader.exec_module(m)
    return sys.modules[mod]


def refuse(why, code=2, **kv):
    safeio.agg(step='ingest2', status='refused', check=why, **kv); print(f'run_ingest refused: {why}', file=sys.stderr); sys.exit(code)


def pins_for(mod, set_id, override):
    """{release path: (bytes, git blob sha1, sha256)} of the files staged for the set."""
    out = {}
    for p in mod.files_for(set_id):
        size, blob = mod.FILES[p]; sha = getattr(mod, 'SHA256', {}).get(p)
        if override is not None:
            o = override.get(p) or refuse('pin_override_lacks_a_file')
            size, blob, sha = o.get('bytes'), o.get('git_blob_sha1'), o.get('sha256')
        out[p] = (size, blob, sha)
    return out


def remove_tree(d):
    if os.path.isdir(d) and not os.path.islink(d): shutil.rmtree(d)
    elif os.path.lexists(d): os.remove(d)


def stage(mod, set_id, rel, pins, how, src):
    """Stage the set's pinned files into rel (a fresh directory); returns {path: {bytes, git_blob_sha1, sha256}}."""
    if os.path.lexists(rel): remove_tree(rel)                          # an earlier, interrupted staging of this set
    os.makedirs(rel, mode=0o700)
    B = sys.modules['bench_adapter_benchio']; got = {}
    for p, (size, blob, sha) in pins.items():
        dest = os.path.join(rel, p)
        if not os.path.realpath(dest).startswith(os.path.realpath(rel) + os.sep): refuse('release_path_escapes')
        if how == 'net':
            u = mod.url(p)
            if not u: refuse('release_is_not_downloadable_use_its_local_copy')
            B.fetch_pinned(u, dest, size, blob, sha)
        else:
            s = os.path.join(src, p) if how == 'from' else getattr(mod, 'LOCAL', {}).get(p)
            if not s or not os.path.isfile(s): refuse('local_copy_missing')
            B.stage_local(s, dest, size, blob, sha)
        got[p] = {'bytes': os.path.getsize(dest), 'git_blob_sha1': B.git_blob_sha1(dest), 'sha256': B.sha256_file(dest)}
    return got


def nonmember(ad, set_id, rel, check):
    """Write the adapter's label-free non-member texts (write-once); returns (relative path, rows, sha256) or None."""
    if not hasattr(ad, 'nonmember_rows'): return None
    rows = ad.nonmember_rows(rel); rp = f'private/JUN2/manifests/bench_{set_id}_nonmember.jsonl'; p = os.path.join(WORK, rp)
    if not all(isinstance(r.get('reference'), str) and isinstance(r.get('candidate'), str) for r in rows): refuse('nonmember_rows_without_texts')
    if not check:
        if os.path.exists(p):
            if [json.loads(l) for l in open(p) if l.strip()] != rows: refuse('existing_nonmember_manifest_differs')
        else: safeio.write_private(p, rows)
    return rp, len(rows), safeio.sha256_file(p) if os.path.exists(p) else None


def schema_dump(set_id, ad):
    rep = getattr(ad, 'schema_report', None)
    if rep:
        p = os.path.join(WORK, f'private/JUN2/ingest/{set_id}_schema.json'); os.makedirs(os.path.dirname(p), mode=0o700, exist_ok=True)
        safeio.write_private(p, [rep])


def shown(i, name):
    """A file name the aggregate leak checks accept, else file_<i>."""
    try: safeio._check(name); safeio._structural({'x': name}); return name
    except (safeio.LeakError, ValueError): return f'file_{i:02d}'


def main():
    safeio.require_private_runner()
    ap = argparse.ArgumentParser(); ap.add_argument('--bench', required=True, choices=sorted(BENCH))
    g = ap.add_mutually_exclusive_group(); g.add_argument('--net', action='store_true'); g.add_argument('--from', dest='src')
    ap.add_argument('--check', action='store_true'); ap.add_argument('--pins', help='pin override (tests on synthetic releases)')
    a = ap.parse_args()
    override = json.load(open(a.pins)) if a.pins else None
    mod = load(BENCH[a.bench]); B = sys.modules['bench_adapter_benchio']
    how = 'net' if a.net else 'from' if a.src else 'local'
    if how == 'local' and not getattr(mod, 'LOCAL', None): refuse('choose_net_or_from')
    try: reg = {s['id'] for s in MO.registry()}
    except (OSError, ValueError): refuse('no_valid_registry_run_m_official_membership_first')
    todo = [s for s in mod.SETS if s not in reg]
    if not todo: safeio.agg(step='ingest2', dataset=a.bench, status='already_registered'); return
    code = [os.path.join('src', '09_benchmarks', 'run_ingest.py')] + [os.path.join('src', '09_benchmarks', 'ingest', f'{n}.py') for n in ('benchio', BENCH[a.bench])]
    rec = {'bench': a.bench, 'adapter': mod.ADAPTER.name, 'how': how, 'check': a.check, 'sets': {}, 'labels_read': 0,
           'source': {'repo': getattr(mod, 'REPO', None), 'revision': getattr(mod, 'REVISION', None), 'pins_overridden': override is not None},
           'code': [{'file': c, 'sha256': safeio.sha256_file(os.path.join(REPO, c))} for c in code]}
    for set_id in todo:
        rel = IB.release_dir(set_id, None); ad = mod.ADAPTER(); nm = None; done = False
        try:
            got = stage(mod, set_id, rel, pins_for(mod, set_id, override), how, a.src)
            nm = nonmember(ad, set_id, rel, a.check)
            res = IB.ingest(ad, set_id, rel, dry=a.check); done = not a.check
        except B.AdapterRefused as e:                                 # the release does not match its declared format
            schema_dump(set_id, ad)
            remove_tree(rel)
            if nm and not a.check and os.path.exists(os.path.join(WORK, nm[0])): os.remove(os.path.join(WORK, nm[0]))
            refuse(str(e), dataset=set_id)
        except BaseException:                                         # an unfinished ingest leaves no staged release
            if not done: remove_tree(rel)
            raise
        if a.check: remove_tree(rel)
        rec['sets'][set_id] = {'files': [dict(v, name=shown(i, p)) for i, (p, v) in enumerate(sorted(got.items()))],
                               'nonmember': None if nm is None else {'file': nm[0], 'rows': nm[1], 'sha256': nm[2]},
                               'ingest': None if res is None else {k: res[k] for k in ('pairs', 'clusters', 'manifest', 'seal')}}
        safeio.agg(step='ingest2', dataset=set_id, files=len(got), nonmember=-1 if nm is None else nm[1], pairs=-1 if res is None else res['pairs'],
                  check=int(a.check))
    if not a.check and hasattr(MO, 'topup'):
        t = MO.topup(); rec['topup'] = {k: t[k] for k in ('rows', 'appended', 'sha256_before', 'sha256_after') if k in t}
        safeio.agg(step='ingest2', task='topup', rows=t.get('rows', -1), appended=t.get('appended', -1))
    if a.check: return
    out = f'results/JUN2/ingest_{a.bench}_stage.json'; safeio.write_agg(os.path.join(WORK, out), rec)


if __name__ == '__main__':
    main()
