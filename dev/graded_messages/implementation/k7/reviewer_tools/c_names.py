"""K7 part ABC reviewer: every registry row calls the function it is named for (a counter wrapped around the named
target, the descriptor kept); and the frontend's public methods not listed, for comparison.
   PYTHONPATH=TREE python -B c_names.py TREE"""
import sys, functools, warnings, unittest.mock as mock, numpy as np
sys.path.insert(0, sys.argv[1] + '/tests')
import test_junk_coverage as J
import t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.uniform_manifold as um, t3toolbox.fitting as fitting
import t3toolbox.optimizers as fopt, t3toolbox.backend.sampling_variables as sv, t3toolbox.backend.data_preparation as prep
from t3toolbox.backend.fitting import LeastSquaresOracle
OWNERS = {'ut3_sampling': J.ut3s, 'utv_sampling': J.utvs, 'sampling_variables': sv, 'data_preparation': prep,
          'LeastSquaresOracle': LeastSquaresOracle, 'UniformTuckerTensorTrain': ut3.UniformTuckerTensorTrain,
          'UT3Tangent': um.UT3Tangent, 'PackedVectors': ut3.PackedVectors, 'LeastSquaresBatch': fitting.LeastSquaresBatch,
          'LocalModel': fitting.LocalModel, 'optimizers': fopt, 'fitting': fitting, 'UNIFORM_COREWISE': type(um.UNIFORM_COREWISE)}
def wrapped(raw, hits):
    def wrap(f):
        @functools.wraps(f)
        def g(*a, **k):
            hits.append(1); return f(*a, **k)
        return g
    if isinstance(raw, staticmethod): return staticmethod(wrap(raw.__func__))
    if isinstance(raw, classmethod): return classmethod(wrap(raw.__func__))
    if isinstance(raw, functools.cached_property):
        new = functools.cached_property(wrap(raw.func)); return new
    if isinstance(raw, property): return property(wrap(raw.fget))
    return wrap(raw)
bad = 0
for table in (J.CASES, J.FRONTEND):
    for name, rows in table.items():
        owner_name, attr = name.split(' (')[0].split('.')
        owner = OWNERS[owner_name]
        raw = owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)
        for k, row in enumerate(rows):
            hits = []
            new = wrapped(raw, hits)
            with mock.patch.object(owner, attr, new), warnings.catch_warnings(), np.errstate(all='ignore'):
                if isinstance(new, functools.cached_property): new.__set_name__(owner, attr)
                warnings.simplefilter('ignore')
                J._ENVS.clear()
                row.call(J.env(None, None))
            J._ENVS.clear()
            if not hits:
                bad += 1; print('ROW DOES NOT CALL ITS NAME:', name, k)
print('rows checked:', sum(len(r) for r in list(J.CASES.values()) + list(J.FRONTEND.values())), '; not calling their name:', bad)
