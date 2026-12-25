"""JUN2 finding atoms: normalisation, canonical families and the deterministic aligner that turns two atomised reports into
gold JL2 statuses. Pure functions; never prints text.

Aligner switches (atoms.FEATURES), each off by default:
  devpos     device tip positions are compared
  meas       measured sizes are compared
  multi      a matched finding carries every differing aspect (side, size, certainty, change), not only the first one
  family2    clinically distinct members of one family no longer restate each other
  norestate  both family-restatement fallbacks are off: a leftover reference finding is MISSING and a leftover candidate
             finding is ADDED even when a related finding restates it
Named versions: v1 = no switch; v2 = devpos,meas,multi,family2; no-restatement (v0) = v1 + norestate.
The frozen JL2 trace training data were built with v2 (JUN2_ALIGN_FEATS=devpos,meas,multi,family2).
The switches are global state: set the environment variable JUN2_ALIGN_FEATS before this module is imported, or call
set_features(spec) before align(); spec is a comma- or plus-separated list of switch names."""
import re, json

SYN = {
    'effusion': 'pleural effusion', 'pleural effusions': 'pleural effusion', 'effusions': 'pleural effusion', 'pleural fluid': 'pleural effusion',
    'enlarged heart': 'cardiomegaly', 'heart enlargement': 'cardiomegaly', 'cardiac enlargement': 'cardiomegaly',
    'enlarged cardiac silhouette': 'cardiomegaly', 'enlargement of the cardiac silhouette': 'cardiomegaly', 'heart size': 'cardiomegaly',
    'cardiac silhouette enlargement': 'cardiomegaly', 'pulmonary vascular congestion': 'vascular congestion',
    'pulmonary venous congestion': 'vascular congestion', 'vascular engorgement': 'vascular congestion', 'congestion': 'vascular congestion',
    'pulmonary venous hypertension': 'vascular congestion', 'interstitial edema': 'pulmonary edema', 'edema': 'pulmonary edema',
    'alveolar edema': 'pulmonary edema', 'pneumothoraces': 'pneumothorax', 'atelectatic changes': 'atelectasis',
    'subsegmental atelectasis': 'atelectasis', 'plate-like atelectasis': 'atelectasis', 'platelike atelectasis': 'atelectasis',
    'discoid atelectasis': 'atelectasis', 'linear atelectasis': 'atelectasis', 'airspace consolidation': 'consolidation',
    'airspace opacity': 'opacity', 'airspace opacities': 'opacity', 'opacification': 'opacity', 'opacities': 'opacity',
    'infiltrate': 'opacity', 'infiltrates': 'opacity', 'airspace disease': 'opacity', 'parenchymal opacity': 'opacity',
    'focal consolidation': 'consolidation', 'pneumonic consolidation': 'pneumonia', 'infection': 'pneumonia',
    'ett': 'endotracheal tube', 'et tube': 'endotracheal tube', 'ng tube': 'enteric tube', 'nasogastric tube': 'enteric tube',
    'orogastric tube': 'enteric tube', 'og tube': 'enteric tube', 'feeding tube': 'enteric tube', 'dobhoff tube': 'enteric tube',
    'picc line': 'picc', 'peripherally inserted central catheter': 'picc', 'central line': 'central venous catheter',
    'central venous line': 'central venous catheter', 'internal jugular catheter': 'central venous catheter',
    'pacer': 'pacemaker', 'pacemaker leads': 'pacemaker', 'pacemaker/icd': 'pacemaker', 'icd': 'pacemaker', 'aicd': 'pacemaker',
    'pacing leads': 'pacemaker', 'pigtail catheter': 'chest tube', 'median sternotomy': 'sternotomy', 'sternotomy wires': 'sternotomy',
    'median sternotomy wires': 'sternotomy', 'tracheostomy': 'tracheostomy tube', 'nodules': 'nodule', 'masses': 'mass',
    'granulomas': 'granuloma', 'fractures': 'fracture', 'rib fracture': 'fracture', 'rib fractures': 'fracture',
    'degenerative change': 'degenerative changes', 'calcified granuloma': 'granuloma', 'aortic knob calcification': 'aortic calcification',
    'atherosclerotic calcification': 'aortic calcification', 'tortuosity of the aorta': 'tortuous aorta', 'aortic tortuosity': 'tortuous aorta',
    'acute cardiopulmonary abnormality': 'acute cardiopulmonary process', 'acute process': 'acute cardiopulmonary process',
    'acute intrathoracic process': 'acute cardiopulmonary process', 'acute cardiopulmonary disease': 'acute cardiopulmonary process',
    'change': 'interval change', 'significant interval change': 'interval change', 'interval changes': 'interval change',
    'hyperexpansion': 'hyperinflation', 'hyperinflated lungs': 'hyperinflation', 'copd': 'emphysema',
    'mediastinal contour abnormality': 'mediastinal widening', 'widened mediastinum': 'mediastinal widening',
    'hilar lymphadenopathy': 'lymphadenopathy', 'pericardial fluid': 'pericardial effusion', 'free air': 'pneumoperitoneum',
    'free intraperitoneal air': 'pneumoperitoneum', 'subcutaneous air': 'subcutaneous emphysema', 'scar': 'scarring',
}
FAMILY = {}
for fam, members in {
    'parenchymal': ['opacity', 'consolidation', 'atelectasis', 'pneumonia', 'aspiration', 'scarring'],
    'fluid': ['pulmonary edema', 'vascular congestion'],
    'heart': ['cardiomegaly'],
    'normal': ['acute cardiopulmonary process'],
    'lines': ['central venous catheter', 'picc'],
    'focal': ['nodule', 'mass', 'granuloma'],
    'air': ['emphysema', 'hyperinflation'],
    'interstitium': ['interstitial lung disease', 'fibrosis'],
}.items():
    for m in members: FAMILY[m] = fam
GENERIC = {'opacity', 'acute cardiopulmonary process'}          # generic terms that subsume specific family members
DISTINCT = {frozenset(('atelectasis', 'pneumonia')), frozenset(('pulmonary edema', 'pneumonia')), frozenset(('scarring', 'pneumonia')),
            frozenset(('nodule', 'mass')), frozenset(('picc', 'central venous catheter'))}
SEV_BUCKET = {}
for b, ws in {1: ['trace', 'minimal', 'tiny', 'mild', 'small', 'slight', 'subtle', 'minimally', 'mildly', 'trivial', 'faint', 'minor'],
              2: ['moderate', 'moderately', 'mild to moderate', 'small to moderate', 'mild-to-moderate', 'small-to-moderate', 'medium'],
              3: ['large', 'severe', 'extensive', 'marked', 'massive', 'moderate to severe', 'moderate to large', 'markedly', 'substantial',
                  'moderate-to-severe', 'moderate-to-large', 'significant', 'dense', 'diffuse']}.items():
    for w in ws: SEV_BUCKET[w] = b
CHG_BUCKET = {'new': 'worse', 'increased': 'worse', 'worsened': 'worse', 'decreased': 'better', 'improved': 'better',
              'resolved': 'better', 'unchanged': 'same'}
ZONES = {'upper': 'upper', 'apex': 'upper', 'apical': 'upper', 'apices': 'upper', 'lower': 'lower', 'base': 'lower', 'bases': 'lower',
         'basilar': 'lower', 'basal': 'lower', 'bibasilar': 'lower', 'retrocardiac': 'lower', 'costophrenic': 'lower', 'middle': 'middle',
         'mid': 'middle', 'lingula': 'middle', 'lingular': 'middle', 'perihilar': 'hilar', 'hilar': 'hilar', 'hilum': 'hilar'}


def norm_f(f):
    f = re.sub(r'\s+', ' ', (f or '').lower().strip().strip('.').strip())
    f = re.sub(r'^(?:a|an|the|small|some|mild)\s+', '', f) if f not in SYN else f
    if f in SYN: return SYN[f]
    if f.endswith('ies') and f[:-3] + 'y' in FAMILY: return f[:-3] + 'y'
    if f.endswith('s') and f[:-1] in FAMILY: return f[:-1]
    return f

# Ontology extension (clinical synonyms of common chest-radiograph findings; knowledge-based, not data-derived).
for _canon, _alts in {
    'low lung volumes': ['hypoinflation', 'low inspiratory volumes', 'low lung volume', 'decreased lung volumes', 'reduced lung volumes',
                         'poor inspiration', 'poor inspiratory effort', 'shallow inspiration', 'low volumes', 'hypoventilation',
                         'lung volumes', 'low lung volumes with bronchovascular crowding', 'bronchovascular crowding'],
    'hyperinflation': ['hyperexpanded lungs', 'overinflation', 'large lung volumes', 'hyperexpanded'],
    'bronchial wall thickening': ['peribronchial thickening', 'peribronchial cuffing', 'bronchial thickening', 'airway thickening'],
    'pulmonary edema': ['interstitial pulmonary edema', 'alveolar pulmonary edema', 'fluid overload', 'chf', 'congestive heart failure',
                        'pulmonary interstitial edema', 'mild pulmonary edema', 'pulmonary edema pattern', 'volume overload'],
    'vascular congestion': ['hilar congestion', 'cephalization', 'pulmonary venous engorgement', 'vascular prominence',
                            'pulmonary vascular engorgement', 'pulmonary vascular redistribution', 'venous congestion'],
    'atelectasis': ['atelectatic change', 'collapse', 'lobar collapse', 'volume loss', 'segmental atelectasis', 'basilar atelectasis',
                    'bibasilar atelectasis', 'compressive atelectasis', 'dependent atelectasis'],
    'opacity': ['haziness', 'hazy opacity', 'patchy opacity', 'airspace process', 'increased density', 'density', 'opacification',
                'reticular opacity', 'patchy opacities', 'lung opacity', 'focal opacity', 'basilar opacity', 'hazy opacities'],
    'consolidation': ['consolidative opacity', 'consolidative process', 'dense consolidation', 'lobar consolidation'],
    'pneumonia': ['infectious process', 'pneumonic infiltrate', 'bronchopneumonia', 'multifocal pneumonia', 'pneumonic process'],
    'pleural effusion': ['pleural fluid collection', 'loculated effusion', 'loculated pleural effusion', 'subpulmonic effusion',
                         'layering effusion', 'pleural effusions'],
    'cardiomegaly': ['enlarged heart size', 'increased heart size', 'heart size enlarged', 'cardiac silhouette enlarged',
                     'heart is enlarged', 'borderline cardiomegaly', 'enlarged cardiac contour', 'cardiac enlargement',
                     'cardiomediastinal enlargement', 'enlarged cardiomediastinal silhouette'],
    'mediastinal widening': ['mediastinal enlargement', 'widening of the mediastinum', 'mediastinal contour', 'mediastinal contours'],
    'tortuous aorta': ['unfolded aorta', 'tortuous thoracic aorta', 'ectatic aorta', 'aortic unfolding', 'tortuosity'],
    'aortic calcification': ['calcified aorta', 'aortic arch calcification', 'atherosclerotic calcifications', 'vascular calcification',
                             'aortic atherosclerosis', 'atherosclerosis', 'calcification of the aorta', 'aortic knob calcifications'],
    'enteric tube': ['gastric tube', 'enteric feeding tube', 'dubhoff tube', 'dobhoff', 'nasogastric catheter', 'feeding catheter'],
    'central venous catheter': ['cvc', 'ij line', 'ij catheter', 'internal jugular line', 'subclavian line', 'subclavian catheter',
                                'central catheter', 'right internal jugular catheter', 'left internal jugular catheter', 'port', 'port-a-cath',
                                'chest port', 'dialysis catheter', 'hemodialysis catheter', 'tunneled catheter'],
    'pulmonary artery catheter': ['swan-ganz catheter', 'swan ganz catheter', 'pa catheter'],
    'pacemaker': ['pacer leads', 'dual-chamber pacemaker', 'cardiac device', 'icd leads', 'pacemaker device', 'single-lead pacemaker',
                  'defibrillator', 'pacemaker/defibrillator', 'cardiac pacemaker', 'pacing device', 'aicd leads'],
    'sternotomy': ['sternal wires', 'cabg changes', 'post-cabg changes', 'post-sternotomy changes', 'median sternotomy changes'],
    'chest tube': ['chest tubes', 'pleural drain', 'pleural catheter', 'thoracostomy tube'],
    'surgical clips': ['clips', 'surgical clip', 'post-surgical clips'],
    'pneumothorax': ['ptx', 'apical pneumothorax'],
    'fracture': ['rib fracture deformity', 'healed fracture', 'old fracture', 'healed rib fractures', 'vertebral fracture', 'compression fracture'],
    'hiatal hernia': ['hiatus hernia'],
    'elevated hemidiaphragm': ['elevation of the hemidiaphragm', 'hemidiaphragm elevation', 'raised hemidiaphragm'],
    'acute cardiopulmonary process': ['acute cardiopulmonary findings', 'acute disease', 'acute abnormality', 'acute findings',
                                      'acute pulmonary process', 'acute chest process', 'acute cardiac or pulmonary process'],
}.items():
    for _a in _alts:
        SYN.setdefault(_a, _canon)
FAMILY.setdefault('low lung volumes', 'volumes'); FAMILY.setdefault('hyperinflation', 'volumes')
_MOD = re.compile(r'^(?:(?:left|right|bilateral|bibasilar|basilar|bibasal|basal|right-sided|left-sided|small|tiny|trace|minimal|mild|'
                  r'moderate|large|severe|extensive|new|increased|decreased|stable|persistent|residual|chronic|possible|probable|likely|'
                  r'subtle|slight|focal|diffuse|patchy|layering|small-to-moderate|mild-to-moderate|moderate-to-large|moderate-to-severe)\s+)+')
_norm_f_base = norm_f


def norm_f(f):
    """Canonical finding: synonym table, then the same after stripping leading side/degree/certainty modifiers."""
    g = _norm_f_base(f)
    if g in FAMILY or g in SEV_BUCKET or g in set(SYN.values()):
        return g
    h = _MOD.sub('', re.sub(r'\s+', ' ', (f or '').lower().strip().strip('.')))
    if h and h != (f or '').lower().strip():
        h2 = _norm_f_base(h)
        if h2 in FAMILY or h2 in set(SYN.values()):
            return h2
    return g


# ------------------------------------------------------------------------------------------------------------ aligner v2
# (1) device tip position is compared, (2) measured sizes are compared, (3) a matched finding carries every differing
# aspect (side, size, certainty, change) instead of the first one only, (4) clinically distinct members of one family no
# longer restate each other. Each switch is off by default, so v1 gold is reproducible:
# set_features('devpos,meas,multi,family2') or the environment variable JUN2_ALIGN_FEATS.
# 'norestate' turns off both family-restatement fallbacks (development heuristics): a leftover reference finding is
# MISSING and a leftover candidate finding is ADDED even when a related finding restates it.
import os as _os
FEATURES = frozenset()


def set_features(spec):
    global FEATURES
    FEATURES = frozenset(x for x in (spec or '').replace('+', ',').split(',') if x)
    unknown = FEATURES - {'devpos', 'meas', 'multi', 'family2', 'norestate'}
    if unknown: raise ValueError(f'unknown aligner features: {sorted(unknown)}')


set_features(_os.environ.get('JUN2_ALIGN_FEATS', ''))
DEVICE_F = {'endotracheal tube', 'tracheostomy tube', 'enteric tube', 'central venous catheter', 'picc', 'pulmonary artery catheter'}
# tip-position classes per device kind, most specific first; positions in one group are clinically acceptable variants
_POS = {
    'airway': [('bronchus', r'mainstem|main stem|bronch'), ('esophagus', r'esophag'), ('high', r'thoracic inlet|clavic|pharyn|high'),
               ('carina', r'carina')],
    'enteric': [('airway', r'bronch|trachea|airway|lung'), ('esophagus', r'esophag|gastroesophageal|ge junction|gej'),
                ('pharynx', r'pharyn|coiled'), ('postpyloric', r'duoden|pylor|jejun'), ('stomach', r'stomach|gastric|fundus|antrum|below the diaphragm|subdiaphragm')],
    'line': [('ventricle', r'ventricle'), ('pulmonary artery', r'pulmonary artery|pulmonary outflow'), ('azygos', r'azygos'),
             ('jugular', r'jugular|neck'), ('subclavian', r'subclavian|axillary'), ('brachiocephalic', r'brachiocephalic|innominate'),
             ('right atrium', r'atri(?:um|al)|\bra\b'), ('cavoatrial', r'cavo-?atrial|caval-?atrial|atriocaval|junction'),
             ('svc', r'\bsvc\b|superior vena cava|vena cava')],
}
_KIND = {'endotracheal tube': 'airway', 'tracheostomy tube': 'airway', 'enteric tube': 'enteric', 'central venous catheter': 'line',
         'picc': 'line', 'pulmonary artery catheter': 'line'}
_OK_GROUP = {'airway': {'carina'}, 'enteric': {'stomach', 'postpyloric'}, 'line': {'svc', 'cavoatrial', 'right atrium'}}
_MEAS = re.compile(r'(\d+(?:\.\d+)?)\s*(mm|cm)\b')


def dev_pos(f, loc):
    """Tip-position class of a device atom ('' if unknown or not a device). For a pulmonary artery catheter the target
    group is the pulmonary artery, not the cavoatrial region."""
    kind = _KIND.get(f)
    if not kind or not loc: return ''
    for name, pat in _POS[kind]:
        if re.search(pat, loc): return name
    return ''


def _pos_ok(f, a, b):
    if not a or not b or a == b: return True
    if f == 'pulmonary artery catheter': return False
    g = _OK_GROUP[_KIND[f]]
    return a in g and b in g


def meas_cm(f, sev, loc):
    """Largest stated measurement in cm (device distances are positions, not sizes)."""
    if f in DEVICE_F: return 0.0
    v = [float(n) / (10.0 if u == 'mm' else 1.0) for n, u in _MEAS.findall(f'{sev} {loc}')]
    return max(v) if v else 0.0


def norm_atom(a, sent):
    sev = (a.get('sev') or '').lower().strip()
    loc = re.sub(r'\s+', ' ', (a.get('loc') or '').lower().strip())
    f = norm_f(a.get('f'))
    if 'family2' in FEATURES and f == 'fracture' and re.search(r'\b(healed|old|remote|chronic)\b', (a.get('f') or '').lower() + ' ' + sev):
        f = 'healed fracture'
    return {'s': sent, 'f': f, 'p': a['p'], 'lat': a.get('lat') or '', 'sev': sev, 'sevb': SEV_BUCKET.get(sev, 0),
            'loc': loc, 'zones': sorted({ZONES[w] for w in re.findall(r'[a-z]+', loc) if w in ZONES}),
            'chg': a.get('chg') or '', 'chgb': CHG_BUCKET.get(a.get('chg') or '', ''),
            'pos': dev_pos(f, loc), 'cm': meas_cm(f, sev, loc)}


def parse_atoms(text, n_sent):
    """Atomizer JSON -> list of normalised atoms (sentence index 1..n), or None if the output is unusable."""
    try:
        o = json.loads(text)
    except Exception:
        return None
    if not isinstance(o, dict) or not isinstance(o.get('s'), list):
        return None
    out, seen = [], set()
    for x in o['s']:
        i = x.get('i')
        if not isinstance(i, int) or not 1 <= i <= n_sent or i in seen:
            return None
        seen.add(i)
        for a in x.get('a') or []:
            if not a.get('f') or a.get('p') not in ('present', 'absent', 'uncertain'):
                continue
            out.append(norm_atom(a, i))
    return out


def attrs_text(a):
    return ', '.join(x for x in (a['sev'], a['lat'], a['loc'], a['chg']) if x)


def signature(atoms):
    return tuple(sorted((a['f'], a['p'], a['lat'], a['sevb'], tuple(a['zones']), a['chgb']) for a in atoms))


DISTINCT2 = {frozenset(('granuloma', 'mass')), frozenset(('scarring', 'consolidation')), frozenset(('scarring', 'aspiration'))}
GRADED2 = {frozenset(('pulmonary edema', 'vascular congestion')), frozenset(('fracture', 'healed fracture'))}   # one finding, other grade


def _level(r, c):
    if r['f'] == c['f']:
        return 2
    fr, fc = FAMILY.get(r['f']), FAMILY.get(c['f'])
    pair = frozenset((r['f'], c['f']))
    if 'family2' in FEATURES and pair in GRADED2:
        return 1
    if fr and fr == fc and pair not in DISTINCT and not ('family2' in FEATURES and pair in DISTINCT2):
        return 1
    return 0


def _sides_ok(r, c, both):
    """'bilateral' on one side equals a left and a right statement of the same finding on the other side."""
    if not (r['lat'] and c['lat']) or r['lat'] == c['lat']:
        return True
    if 'bilateral' in (r['lat'], c['lat']):
        return (r['f'], r['p']) in both or (c['f'], c['p']) in both
    return False


def _diffs(r, c, both=frozenset()):
    """Every differing aspect of a matched pair, in priority order: polarity (exclusive), certainty, location/side (incl.
    device tip position), severity (incl. measured size and edema vs congestion), change. [] means MATCH."""
    pr, pc = r['p'], c['p']
    if {pr, pc} == {'present', 'absent'}:
        return ['CONTRADICTED']
    out = []
    if pr != pc:
        out.append('CERTAINTY')
    if not _sides_ok(r, c, both) or (r['zones'] and c['zones'] and not set(r['zones']) & set(c['zones'])) or \
            ('devpos' in FEATURES and r['f'] == c['f'] and not _pos_ok(r['f'], r.get('pos'), c.get('pos'))):
        out.append('LOCATION')
    sev = r['sevb'] and c['sevb'] and r['sevb'] != c['sevb']
    if 'meas' in FEATURES and r.get('cm') and c.get('cm'):
        lo, hi = sorted((r['cm'], c['cm']))
        sev = sev or (hi - lo >= 0.3 and hi / lo >= 1.25)
    if 'family2' in FEATURES and frozenset((r['f'], c['f'])) in GRADED2:
        sev = True                                          # one continuum (congestion -> edema; healed -> acute fracture)
    if sev:
        out.append('SEVERITY')
    if (r['chgb'] or c['chgb']) and r['chgb'] != c['chgb']:
        out.append('TEMPORAL')
    return out


def _diff(r, c, both=frozenset()):
    """Status of a matched pair, by priority: polarity, certainty, location/side, severity, change."""
    d = _diffs(r, c, both)
    return d[0] if d else 'MATCH'


def _cost(r, c, both=frozenset()):
    st = _diff(r, c, both)
    return (2 - _level(r, c)) * 10 + {'MATCH': 0, 'TEMPORAL': 1, 'SEVERITY': 2, 'LOCATION': 3, 'CERTAINTY': 4, 'CONTRADICTED': 5}[st]


def _pclass(a):
    """Presence class: a hedged finding (uncertain) restates a present one."""
    return 'absent' if a['p'] == 'absent' else 'present'


def _lat_ok(r, c):
    return not (r['lat'] and c['lat'] and r['lat'] != c['lat'] and 'bilateral' not in (r['lat'], c['lat']))


def align(ref, cand):
    """Gold JL2 items for (ref atoms, cand atoms). Each ref atom gets one status; candidate atoms with no counterpart are
    ADDED. Duplicates (the same finding stated twice on one side) take the status of their first statement."""
    def two_sided(atoms):
        sides = {}
        for a in atoms: sides.setdefault((a['f'], a['p']), set()).add(a['lat'])
        return {k for k, v in sides.items() if {'left', 'right'} <= v}
    both = frozenset(two_sided(ref) | two_sided(cand))
    pairs = []
    for i, r in enumerate(ref):
        for j, c in enumerate(cand):
            lv = _level(r, c)
            if lv == 0:
                continue
            pairs.append((_cost(r, c, both), i, j))
    pairs.sort()
    rm, cm = {}, {}
    for cost, i, j in pairs:
        if i in rm or j in cm:
            continue
        rm[i] = j; cm[j] = i
    def statuses(r, c):
        if 'multi' not in FEATURES: return [_diff(r, c, both)]
        return _diffs(r, c, both) or ['MATCH']
    items = []
    for i, r in enumerate(ref):
        if i in rm:
            c = cand[rm[i]]; sts = statuses(r, c); link = c['s']
        else:
            dup = next((k for k in rm if ref[k]['f'] == r['f'] and ref[k]['p'] == r['p'] and ref[k]['lat'] == r['lat']), None)
            bil = next((c for c in cand if c['f'] == r['f'] and c['p'] == r['p'] and c['lat'] == 'bilateral' and r['lat'] in ('left', 'right')), None)
            if dup is not None:
                c = cand[rm[dup]]; sts = statuses(r, c); link = c['s']
            elif bil is not None:
                sts, link = statuses(r, bil), bil['s']
            else:
                fam = None if 'norestate' in FEATURES else \
                    next((c for c in cand if _level(r, c) >= 1 and _pclass(r) == _pclass(c) and _lat_ok(r, c)), None)
                if fam is not None:
                    sts, link = ['MATCH'], fam['s']      # restated by a related finding (e.g. "opacity, likely atelectasis")
                else:
                    sts, link = ['MISSING'], None
        for st in sts:                                  # v2 'multi': one line per differing aspect of the same finding
            items.append({'side': 'R', 'sent': r['s'], 'finding': r['f'], 'polarity': r['p'], 'attrs': attrs_text(r), 'status': st, 'link': link})
    for j, c in enumerate(cand):
        if j in cm:
            continue
        if any(cand[k]['f'] == c['f'] and cand[k]['p'] == c['p'] and cand[k]['lat'] == c['lat'] for k in cm):
            continue                                            # duplicate of a linked candidate statement
        if c['lat'] in ('left', 'right') and any(r['f'] == c['f'] and r['p'] == c['p'] and r['lat'] == 'bilateral' for r in ref):
            continue                                            # one side of a bilateral reference finding
        if 'norestate' not in FEATURES and any(_level(r, c) >= 1 and _pclass(r) == _pclass(c) and _lat_ok(r, c) for r in ref):
            continue                                            # restatement of a (related) finding the reference states
        items.append({'side': 'C', 'sent': c['s'], 'finding': c['f'], 'polarity': c['p'], 'attrs': attrs_text(c), 'status': 'ADDED', 'link': None})
    items.sort(key=lambda it: (0 if it['side'] == 'R' else 1, it['sent']))
    return items
