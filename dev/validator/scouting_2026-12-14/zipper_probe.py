"""Test-time only: record, for every call of tt_zipper_left_to_right, the two chains' stacks and forms."""
import collections, json, os, sys
import numpy as np
import t3toolbox.backend.algebra.tt_operations as tto
from t3toolbox.backend.base.common import is_ndarray
_orig = tto.tt_zipper_left_to_right
_seen = collections.Counter()
def _wrapped(coresA, coresB, left_boundary='ones', start=None):
    try:
        ua, ub = is_ndarray(coresA), is_ndarray(coresB)
        sa = tuple(coresA.shape[1:-3]) if ua else tuple(np.shape(coresA[0])[:-3])
        sb = tuple(coresB.shape[1:-3]) if ub else tuple(np.shape(coresB[0])[:-3])
        kind = 'None' if left_boundary is None else ('ones' if isinstance(left_boundary, str) else 'array')
        f = sys._getframe(1)
        caller = '%s:%s' % (os.path.basename(f.f_code.co_filename), f.f_code.co_name)
        rel = 'equal' if sa == sb else ('A shorter' if len(sa) < len(sb) else ('B shorter' if len(sb) < len(sa) else 'same rank, differ'))
        _seen[(caller, 'uniform' if ua else 'ragged', 'same form' if ua == ub else 'MIXED FORM', rel, kind if start is None else 'start')] += 1
        if rel != 'equal': _seen[('example', caller, str(sa), str(sb))] += 1
    except Exception as e:
        _seen[('probe-error', type(e).__name__)] += 1
    return _orig(coresA, coresB, left_boundary=left_boundary, start=start)
def pytest_configure(config): tto.tt_zipper_left_to_right = _wrapped
def pytest_unconfigure(config):
    os.makedirs(os.path.join(os.path.dirname(__file__), 'out'), exist_ok=True)
    json.dump([[list(k), v] for k, v in _seen.items()], open(os.path.join(os.path.dirname(__file__), 'out', '%d.json' % os.getpid()), 'w'))
