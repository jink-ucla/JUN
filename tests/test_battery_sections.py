import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402
from battery_sections import findings, norm_study, norm_subject, ids_from_zip_member
# author-written synthetic reports in MIMIC layout
r1 = """                                 FINAL REPORT
 EXAMINATION:  CHEST (PA AND LAT)

 INDICATION:  Cough.

 COMPARISON:  None.

 FINDINGS:
 
 There is a small left pleural effusion for this sample.  The heart size is
 within normal limits.  No pneumothorax on this sample film.
 
 IMPRESSION:
 
 Small left pleural effusion.
"""
assert findings(r1) == "There is a small left pleural effusion for this sample. The heart size is within normal limits. No pneumothorax on this sample film.", findings(r1)
r2 = " FINDINGS AND IMPRESSION:\n No acute process.\n"
assert findings(r2) is None
r3 = " FINDINGS: Lungs are clear.  No effusion.\n"
assert findings(r3) == "Lungs are clear. No effusion."
r4 = " FINDINGS:\n Mild cardiomegaly.\n RECOMMENDATION(S):  Follow-up.\n"
assert findings(r4) == "Mild cardiomegaly."
r5 = " IMPRESSION: Normal.\n"
assert findings(r5) is None
assert norm_study('s5123') == '5123' and norm_study(5123) == '5123' and norm_subject('p1999') == '1999'
assert ids_from_zip_member('files/p00/p00000000/s00000000.txt') == ('00000000', '00000000')
assert ids_from_zip_member('files/p00/p00000000/') is None
print('battery_sections tests passed')
