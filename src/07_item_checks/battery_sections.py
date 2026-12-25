"""FINDINGS-section extraction for MIMIC-CXR free-text reports, plus ID helpers.
Rule: the FINDINGS body starts after a line-initial 'FINDINGS:' or 'FINDING:' header and ends at the
next line-initial upper-case header ('IMPRESSION:', 'CONCLUSION:', 'RECOMMENDATION(S):', 'NOTIFICATION:',
or any other 'WORDS:' header) or at the end of the report. Reports whose header is combined
('FINDINGS AND IMPRESSION:') or missing return None and are not used."""
import re
START = re.compile(r'(?m)^[ \t]*FINDINGS?[ \t]*:')
NEXT = re.compile(r'(?m)^[ \t]*[A-Z][A-Z /&()\-]{2,40}[ \t]*:')
def findings(text):
    if not text: return None
    m = START.search(text)
    if not m: return None
    rest = text[m.end():]
    n = NEXT.search(rest)
    body = rest[:n.start()] if n else rest
    body = re.sub(r'\s+', ' ', body).strip()
    return body or None
def norm_study(x):
    s = str(x).strip().lower()
    return s[1:] if s.startswith('s') else s
def norm_subject(x):
    s = str(x).strip().lower()
    return s[1:] if s.startswith('p') else s
def ids_from_zip_member(name):
    """files/pAA/pXXXXXXXX/sYYYYYYYY.txt -> (subject, study) as digit strings, or None."""
    m = re.match(r'files/p\d+/p(\d+)/s(\d+)\.txt$', name)
    return (m.group(1), m.group(2)) if m else None
