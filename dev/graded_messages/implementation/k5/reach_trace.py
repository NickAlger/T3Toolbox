"""Which uniform paths reach sampling_variables._core_shapes on a sequence (decision 155; the part R closer, from the
reviewer's reach.py): _core_shapes wrapped to count calls with uniform=True on a tuple or a list; each case's outcome and
the engine function an error is raised in.

    PYTHONPATH=TREE:k5/reviewer_tools python -B reach_trace.py
"""
import traceback, numpy as np, k5_common as kc
import t3toolbox.backend.sampling_variables as sv, t3toolbox.backend.ut3_sampling as us
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle
calls = []
orig = sv._core_shapes
def spy(cores, uniform):
    calls.append((uniform, isinstance(cores, (tuple, list))))
    return orig(cores, uniform)
sv._core_shapes = spy
cs = kc.build(0); fr = tuple(cs['uframe']); pt = tuple(cs['ux'].data); w = cs['w'][1]
Dr, Ur, Lr, Rr = cs['frame']
cases = {
 'frame U padded tuple': lambda: sv.sampling_variables('probe', (fr[0], tuple(fr[1])) + fr[2:], w, ('z',), order=(1,)),
 'frame U ragged tuple': lambda: sv.sampling_variables('probe', (fr[0], tuple(Ur)) + fr[2:], w, ('z',), order=(1,)),
 'frame L list of slices': lambda: sv.sampling_variables('probe', fr[:2] + (list(fr[2]),) + fr[3:], w, ('z',), order=(1,)),
 'point G ragged': lambda: sv.sampling_variables('probe', (pt[0], tuple(cs['G'][0])) + pt[2:], w, ('z',), order=(1,)),
 'oracle frame U tuple': lambda: LeastSquaresOracle().query((fr[0], tuple(fr[1])) + fr[2:], LeastSquaresBatch('probe', (1,), w, cs['y_probe'][1]), ('f',)),
}
for label, f in cases.items():
    calls.clear()
    try: f(); out = 'RAN'
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__); fn = [t.name for t in tb if 'sampling_variables' in t.filename]
        out = '%s at %s' % (type(e).__name__, fn[-1:] )
    print('%-26s %-40s _core_shapes(uniform=True, sequence) calls: %d' % (label, out, sum(1 for u, s in calls if u and s)))
