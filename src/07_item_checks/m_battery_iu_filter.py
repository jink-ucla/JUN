#!/usr/bin/env python3
"""CC3 IU battery filter (CPU, private; counts only). Recommended: run through src/00_common/run_private.py (enforced when JUN_STRICT=1). The IU known-error battery
(public/B3_iu/manifests/battery_iu.jsonl, b3_build_iu.py: FINDINGS of the IU X-ray reports of public/iu_src) shares its
source with RadEvalX. Texts are compared in norm() form: lower case, de-identification tokens (runs of >= 3 x) removed and
every non-alphanumeric character removed (so 'XXXX', 'well-expanded' / 'wellexpanded' or 'AP/lateral' / 'aplateral' do not
separate an IU text from its RadEvalX copy). A battery pair is removed when
  text  its reference or its candidate equals a RadEvalX reference or candidate in norm() form;
  id    its reference comes from an IU report whose number is a RadEvalX report id: RadEvalX pair_uid radevalx-<report_id>
        (build_benchmark_manifests.py); the battery's ref_uid is sha256('iu:<n>.xml')[:16] (b3_build_iu.py), resolved
        through the report names of the IU checksum list (--names). The id mapping must be verified: at least ID_FOUND of the RadEvalX
        ids name an IU report, and for at least ID_AGREE of those the report's FINDINGS (extracted as b3_build_iu.py does)
        agree with the RadEvalX reference: equal in norm() form, or one inside the other starting and ending at word
        boundaries of the longer (a reference that adds the impression), or a word Jaccard of at least ID_JACCARD
        (RadEvalX's references differ from the IU FINDINGS by preprocessing: on the real sets the strict rule matched 47 of
        100 ids, while the word Jaccard of the mapped report had median 0.95 and 10th percentile 0.83, and the best-matching
        of all 3,955 IU reports was the mapped one for 80 of 100, the rest consistent with ties of identical normal texts).
An unverified mapping refuses and writes nothing (the id check's counts are printed); --text-only applies the text
criterion alone, verified or not, and the report names the criterion text_only. RadEvalX members and texts come through
the label-free registry (m_official_membership.members / texts). Paths are relative to $JUN_WORK. Writes
private/JUN2/manifests/battery_iuf.jsonl (the kept rows, unchanged, in input order; write-once) and
results/JUN2/CC3_iu_filter.json (write-once: the id check, the criteria used, pairs and references removed by criterion and
by operator, file sha256).
  m_battery_iu_filter.py [--text-only] [--names CHECKSUMS]   (default configs/iu_xray_sha256.txt, else
                                                             public/iu_src.sha256)"""
import os, sys, re, argparse, hashlib, itertools, statistics, collections, xml.etree.ElementTree as ET
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
WORK = _paths.WORK
import safeio, m_official_membership as MO, cc3lib as C3  # noqa: E402
SRC, NAMES, XML = 'public/B3_iu/manifests/battery_iu.jsonl', 'public/iu_src.sha256', 'public/iu_src'
RX = 'radevalx100'
ID_FOUND, ID_AGREE, ID_JACCARD = 0.9, 0.8, 0.6


def refuse(why):
    safeio.agg(step='cc3_iu_filter', status='refused', check=why); raise SystemExit(f'm_battery_iu_filter refused: {why}')


def findings(path):
    """FINDINGS text of an IU report XML, as b3_build_iu.py extracts it."""
    root = ET.fromstring(open(path, 'rb').read())
    return re.sub(r'\s+', ' ', ' '.join(' '.join(el.itertext()) for el in root.iter('AbstractText') if el.get('Label') == 'FINDINGS')).strip()


def words(t):
    """The [a-z0-9] runs of t in lower case, de-identification tokens (runs of >= 3 x) removed."""
    return re.findall(r'[a-z0-9]+', re.sub(r'x{3,}', ' ', (t or '').lower()))


def norm(t):
    """Comparison form: lower case, de-identification tokens removed, every non-alphanumeric character removed."""
    return ''.join(words(t))


def jaccard(a, b):
    x, y = set(words(a)), set(words(b))
    return len(x & y) / len(x | y) if x | y else 1.0


def inside(a, b):
    """norm(a) occurs in norm(b) starting and ending at word boundaries of b."""
    na, wb = norm(a), words(b); nb, cut = ''.join(wb), set(itertools.accumulate([0] + [len(w) for w in wb]))
    i = nb.find(na)
    while i >= 0:
        if i in cut and i + len(na) in cut: return True
        i = nb.find(na, i + 1)
    return False


def agree(f, r):
    """Texts agree: both non-empty in norm() form, and equal there or one inside the other at word boundaries."""
    a, b = norm(f), norm(r)
    return bool(a and b) and (a == b or inside(f, r) or inside(r, f))


def id_check(rx_ref, iu_findings):
    """(verified, numbers) of the id mapping: rx_ref {report id: RadEvalX reference}, iu_findings {report number: FINDINGS}
    of the IU reports; verified when >= ID_FOUND of the ids name an IU report and >= ID_AGREE of those agree."""
    found = [n for n in rx_ref if n in iu_findings]
    ok = [n for n in found if agree(iu_findings[n], rx_ref[n]) or jaccard(iu_findings[n], rx_ref[n]) >= ID_JACCARD]
    jac = [jaccard(iu_findings[n], rx_ref[n]) for n in found]
    v = bool(rx_ref) and len(found) >= ID_FOUND * len(rx_ref) and bool(found) and len(ok) >= ID_AGREE * len(found)
    return v, {'report_ids': len(rx_ref), 'ids_naming_an_iu_report': len(found), 'findings_agree': len(ok), 'jaccard_median': round(statistics.median(jac), 4) if jac else None,
               'thresholds': {'found': ID_FOUND, 'agree': ID_AGREE, 'jaccard': ID_JACCARD}, 'verified': v}


def main():
    safeio.require_private_runner()
    cfg = os.path.join(_paths.CONFIGS, 'iu_xray_sha256.txt')
    ap = argparse.ArgumentParser(); ap.add_argument('--text-only', action='store_true')
    ap.add_argument('--names', default=cfg if os.path.exists(cfg) else os.path.join(WORK, NAMES), help='IU checksum list (report names)')
    a = ap.parse_args()
    out = os.path.join(WORK, C3.BATTERIES['bat_iu'])
    safeio.require_zones([os.path.join(WORK, SRC), os.path.join(WORK, MO.entry(RX)['texts'])], [out])
    rows = C3.jl(os.path.join(WORK, SRC))
    if len({r['pair_uid'] for r in rows}) != len(rows): refuse('battery_pair_ids_not_unique')
    names = [l.split('  ', 1)[1].strip() for l in open(a.names) if l.strip()]
    num_of = {hashlib.sha256(('iu:' + n).encode()).hexdigest()[:16]: int(n[:-4]) for n in names if re.fullmatch(r'\d+\.xml', n)}
    if any(r['ref_uid'] not in num_of for r in rows): refuse('battery_reference_not_an_iu_report')
    ids = MO.members(RX); tx = MO.texts(RX)
    if not ids or any(not re.fullmatch(r'radevalx-\d+', k) for k in ids): refuse('radevalx_pair_id_not_a_report_id')
    rx_ref = {int(k.split('-')[1]): tx[k][0] for k in ids}
    rx_text = {norm(t) for k in ids for t in tx[k] if isinstance(t, str) and norm(t)}
    iu = set(num_of.values())
    verified, chk = id_check(rx_ref, {n: findings(os.path.join(WORK, XML, f'{n}.xml')) for n in rx_ref if n in iu})
    if not (verified or a.text_only):
        safeio.agg(step='cc3_iu_filter', report_ids=chk['report_ids'], ids_in_iu=chk['ids_naming_an_iu_report'], ids_agree=chk['findings_agree'])
        refuse('id_mapping_not_verified')
    criteria = ['text_only'] if a.text_only else ['id', 'text']
    keep, why, by_op, removed_refs = [], collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(set)
    for r in rows:
        by_id = 'id' in criteria and num_of[r['ref_uid']] in rx_ref
        t_ref, t_cand = norm(r['reference']) in rx_text, norm(r['candidate']) in rx_text
        if not (by_id or t_ref or t_cand):
            keep.append(r); by_op[r['op']]['kept'] += 1; continue
        by_op[r['op']]['removed'] += 1
        why['id'] += by_id; why['text'] += t_ref or t_cand; why['text_reference'] += t_ref; why['text_candidate'] += t_cand
        why['id_only'] += by_id and not (t_ref or t_cand); why['text_only'] += (t_ref or t_cand) and not by_id; why['both'] += by_id and (t_ref or t_cand)
        for c, hit in (('id', by_id), ('text', t_ref or t_cand)):
            if hit: removed_refs[c].add(r['ref_uid'])
    refs_in, refs_kept = {r['ref_uid'] for r in rows}, {r['ref_uid'] for r in keep}
    f, st = C3.write_once(C3.BATTERIES['bat_iu'], keep, refuse)
    res = {'what': 'IU battery filtered against RadEvalX by exact normalized text and, unless --text-only, by IU report id under a verified mapping',
           'source': SRC, 'source_sha256': C3.sha256_file(os.path.join(WORK, SRC)), 'names_sha256': C3.sha256_file(a.names),
           'criteria_used': criteria, 'id_check': chk, 'pairs_in': len(rows), 'pairs_kept': len(keep), 'pairs_removed': len(rows) - len(keep),
           'removed_by': {k: why[k] for k in ('id', 'text', 'text_reference', 'text_candidate', 'id_only', 'text_only', 'both')},
           'references_in': len(refs_in), 'references_kept': len(refs_kept), 'references_removed': len(refs_in - refs_kept),
           'references_removed_by': {c: len(removed_refs[c]) for c in ('id', 'text')},
           'by_op': {op: {'kept': c['kept'], 'removed': c['removed']} for op, c in sorted(by_op.items())},
           'radevalx': {'pairs': len(ids), 'distinct_texts': len(rx_text)},
           'normalization': 'lower case, runs of >= 3 x removed, every non-alphanumeric character removed (norm); containment at word boundaries',
           'output': f, 'code_sha256': C3.sha256_file(os.path.abspath(__file__))}
    jst = C3.write_agg_once('results/JUN2/CC3_iu_filter.json', res, refuse)
    safeio.agg(step='cc3_iu_filter', pairs_in=len(rows), kept=len(keep), removed=len(rows) - len(keep), by_id=why['id'], by_text=why['text'],
              refs_removed=len(refs_in - refs_kept), id_verified=int(verified), text_only=int(a.text_only), ids_in_iu=chk['ids_naming_an_iu_report'],
              ids_agree=chk['findings_agree'], status=st, phase=jst)


if __name__ == '__main__':
    main()
