# K7 revision 1 (O4, m5): what each public function that reads a ragged SAMPLE's members does today with a member
# that is not an array (None, a string, a list, a tuple, a dict), mode 1 only, the other members arrays.
# Run: PYTHONPATH=<tree> python -B k7/members_today.py
import traceback
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.backend.probing as probing
import t3toolbox.backend.apply as apply_
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.jets as jets
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch

np.random.seed(0)
shape = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
W = (6,)
ww = [np.random.randn(*W, n) for n in shape]
y = [np.random.randn(*W, n) for n in shape]
y_apply = np.random.randn(*W)
scales = [0.5 + np.random.rand(n) for n in shape]
frame = t3m.MANIFOLD.frame(x)

MEMBERS = {'None': None, 'str': 'abc', 'list': list(ww[1]) if False else ww[1].tolist(),
           'tuple': tuple(map(tuple, ww[1].tolist())), 'dict': {'a': 1},
           'number': 3.0, '0-d': np.array(3.0)}            # K7 part D, decision 182: a number, and a 0-d array


def with_member(member):
    s = list(ww)
    s[1] = member
    return s


CALLS = {
    'probing.t3_probe': lambda s: probing.t3_probe(x.data, s),
    'apply.t3_apply': lambda s: apply_.t3_apply(x.data, s),
    'sampling_variables (ragged probe, z)': lambda s: sv.sampling_variables('probe', frame.data, s, ('z',)),
    'packing.check_vectors': lambda s: packing.check_vectors(s, shape),
    'TuckerTensorTrain.probe': lambda s: x.probe(s),
    'TuckerTensorTrain.apply': lambda s: x.apply(s),
    'LeastSquaresOracle.query (ragged probe batch)':
        lambda s: LeastSquaresOracle().query(x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(y)), ('f',)),
    'LeastSquaresOracle.query (ragged probe batch, its own sums only: y_block_sumsq)':
        lambda s: LeastSquaresOracle().query(x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(y)),
                                             ('y_block_sumsq',)),
    'backend LeastSquaresBatch.check (probe)': lambda s: LeastSquaresBatch('probe', (), tuple(s), tuple(y)).check(),
    'frontend LeastSquaresBatch(...) (probe)': lambda s: fitting.LeastSquaresBatch('probe', (), tuple(s), tuple(y)),
    'prep.probe_rescale_coordinates (backend)': lambda s: prep.probe_rescale_coordinates((), s, y, scales),
    'prep.apply_rescale_coordinates (backend)': lambda s: prep.apply_rescale_coordinates((), s, y_apply, scales),
    'prep.probe_rescale_direction (backend)': lambda s: prep.probe_rescale_direction((1,), [w[None].repeat(2, 0)
                                                                                           if hasattr(w, 'shape')
                                                                                           else w for w in s],
                                                                                    [a[None].repeat(2, 0) for a in y],
                                                                                    2.0),
    'fitting.probe_rescale_coordinates (frontend)': lambda s: fitting.probe_rescale_coordinates((), s, y, scales),
    'fitting.apply_rescale_coordinates (frontend)': lambda s: fitting.apply_rescale_coordinates((), s, y_apply, scales),
}


def verdict(f, s):
    try:
        out = f(s)
    except Exception as e:                                   # noqa: BLE001
        return '%s: %s' % (type(e).__name__, str(e).splitlines()[0][:150])
    try:
        leaves = out if isinstance(out, (tuple, list)) else (out,)
        flat = []
        for l in leaves:
            flat.extend(l if isinstance(l, (tuple, list)) else [l])
        desc = ', '.join('%s%s' % (np.shape(a), '' if np.all(np.isfinite(np.asarray(a, dtype=float)))
                                   else ' NONFINITE') for a in flat[:4] if hasattr(a, 'shape'))
    except Exception:                                        # noqa: BLE001
        desc = type(out).__name__
    return 'RUNS -> ' + desc


for name, f in CALLS.items():
    print('==', name)
    for mname, m in MEMBERS.items():
        print('   %-6s %s' % (mname, verdict(f, with_member(m))))
