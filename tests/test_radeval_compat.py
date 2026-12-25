"""Optional, radeval environment only (requirements/radeval.txt): radeval_compat keeps RadEval's dense count_nonzero with
current scikit-learn. On random synthetic matrices, the dense shim equals scikit-learn's sparse count_nonzero for every axis,
with and without sample weights. Skips (exit 0) when radeval, scikit-learn or scipy is not installed. Reads no data.
Run: python tests/test_radeval_compat.py"""
import os, sys
sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402,F401
try:
    import numpy as np
    from scipy import sparse
    import sklearn.utils.sparsefuncs as sf
    import radeval  # noqa: F401
except ImportError as e:
    print(f'radeval_compat test skipped ({type(e).__name__}: run it in the radeval environment)'); sys.exit(0)
from radeval_compat import apply  # noqa: E402

original = sf.count_nonzero
apply()
assert getattr(sf.count_nonzero, '_jun_dense_compat', False)
x = np.random.default_rng(20261027).integers(-1, 2, size=(13, 7))
checks = []
for axis in (None, 0, 1):
    for weights in (None, np.linspace(.25, 1.75, 13)):
        expected = original(sparse.csr_matrix(x), axis=axis, sample_weight=weights)
        actual = sf.count_nonzero(x, axis=axis, sample_weight=weights)
        checks.append(float(np.max(np.abs(np.asarray(expected) - np.asarray(actual)))))
assert max(checks) == 0, checks
print(f'radeval_compat test passed ({len(checks)} checks)')
