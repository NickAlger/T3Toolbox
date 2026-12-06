"""K7 build reviewer (Claude), 2026-12-05: part D bar 3, nothing that ran is refused beyond what the note states.

    PYTHONPATH=<tree> python -B b_sweep.py > OUT.tsv       (on the base tree and the built tree; then:)
    python3 b_sweep.py --diff BASE.tsv BUILT.tsv           (every row whose outcome changed)

A malformed-call sweep wider than the table: odd sample members (array-likes the table does not name, numpy scalars,
subclasses, jax) through the six rescalings, the ragged engine, t3_probe, t3_apply and the oracle (f and its own sums);
odd stores (lists, mixed list/tuple, object arrays, ranges, jax arrays, numpy subclasses) through frame_form's readers
on both layouts; the guard's frames. Each row: ROUTE<TAB>OBJECT<TAB>OUTCOME, OUTCOME 'RUNS' or the exception's type.
"""
import array
import decimal
import fractions
import sys
import warnings

if len(sys.argv) == 4 and sys.argv[1] == '--diff':
    a = dict(line.rstrip('\n').rsplit('\t', 1) for line in open(sys.argv[2]) if '\t' in line)
    b = dict(line.rstrip('\n').rsplit('\t', 1) for line in open(sys.argv[3]) if '\t' in line)
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print('%-90s %-22s -> %s' % (k, a.get(k), b.get(k)))
    print('rows %d / %d; changed %d' % (len(a), len(b), sum(a.get(k) != b.get(k) for k in set(a) | set(b))))
    sys.exit(0)

import numpy as np  # noqa: E402

warnings.filterwarnings('ignore')
np.seterr(all='ignore')
import jax.numpy as jnp  # noqa: E402

import t3toolbox.tucker_tensor_train as t3  # noqa: E402
import t3toolbox.manifold as t3m  # noqa: E402
import t3toolbox.uniform_tucker_tensor_train as ut3  # noqa: E402
import t3toolbox.uniform_frame_variations_format as ufvf  # noqa: E402
import t3toolbox.fitting as fitting  # noqa: E402
import t3toolbox.backend.packing as packing  # noqa: E402
import t3toolbox.backend.sampling_variables as sv  # noqa: E402
import t3toolbox.backend.probing as probing  # noqa: E402
import t3toolbox.backend.apply as apply_  # noqa: E402
import t3toolbox.backend.data_preparation as prep  # noqa: E402
import t3toolbox.backend.geometry as bgeo  # noqa: E402
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch  # noqa: E402

np.random.seed(0)
SHAPE = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
frame = t3m.MANIFOLD.frame(x)
uf = ufvf.UT3Frame.from_t3frame(frame, N=7, nD=4, nU=4, rL=4, rR=4).data
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4).data
rng = np.random.default_rng(0)
ww = [rng.standard_normal((6, n)) for n in SHAPE]
yy = [rng.standard_normal((6, n)) for n in SHAPE]
pp1 = [rng.standard_normal((2, 6, n)) for n in SHAPE]
yy1 = [rng.standard_normal((2, 6, n)) for n in SHAPE]
scales = [0.5 + rng.random(n) for n in SHAPE]
y_apply = rng.standard_normal(6)


def outcome(f):
    try:
        f()
        return 'RUNS'
    except Exception as e:                                           # noqa: BLE001
        return type(e).__name__


def members(m):
    """Odd stand-ins for the array m (2-d, W+(N,))."""
    one_row = m.reshape(-1, m.shape[-1])[0]
    extra = {'np.matrix': np.asmatrix(m)} if m.ndim == 2 else {}
    return {**extra, 
        'ndarray': m, 'jax array': jnp.asarray(m), 'masked array': np.ma.asarray(m),
        'float32 array': m.astype(np.float32), 'int array': np.ones(m.shape, int), 'bool array': np.ones(m.shape, bool),
        'complex array': m.astype(complex), 'list of lists': m.tolist(), 'tuple of tuples': tuple(map(tuple, m.tolist())),
        'list of arrays': list(m), 'array.array (row)': array.array('d', one_row.tolist()),
        'memoryview (row)': memoryview(np.ascontiguousarray(one_row)), 'range': range(m.shape[-1]),
        'object array': np.array(list(m) + [None], dtype=object)[:-1], 'np.float64': np.float64(2.0),
        'np.float32': np.float32(2.0), 'np.int64': np.int64(2), 'np.bool_': np.bool_(True), 'int': 2, 'float': 2.0,
        'bool': True, 'complex': 2j, 'Fraction': fractions.Fraction(1, 2), 'Decimal': decimal.Decimal('0.5'),
        'np.str_': np.str_('a'), 'bytes': b'ab', 'None': None, 'str': 'a', 'dict': {'a': 1}, 'set': {1.0},
        '0-d array': np.array(2.0), '1-d row': one_row,
    }


def sample_routes():
    return {
        'fitting.probe_rescale_coordinates': (ww, lambda s: fitting.probe_rescale_coordinates((), s, yy, scales)),
        'fitting.apply_rescale_coordinates': (ww, lambda s: fitting.apply_rescale_coordinates((), s, y_apply, scales)),
        'prep.probe_rescale_coordinates': (ww, lambda s: prep.probe_rescale_coordinates((), s, yy, scales)),
        'prep.apply_rescale_coordinates': (ww, lambda s: prep.apply_rescale_coordinates((), s, y_apply, scales)),
        'prep.probe_rescale_direction': (pp1, lambda s: prep.probe_rescale_direction((1,), s, yy1, 2.0)),
        'prep.apply_rescale_direction': (pp1, lambda s: prep.apply_rescale_direction((1,), s, np.ones((2, 6)), 2.0)),
        'engine probe z': (ww, lambda s: sv.sampling_variables('probe', frame.data, s, ('z',))),
        'engine apply z': (ww, lambda s: sv.sampling_variables('apply', frame.data, s, ('z',))),
        't3_probe': (ww, lambda s: probing.t3_probe(x.data, s)),
        't3_apply': (ww, lambda s: apply_.t3_apply(x.data, s)),
        'TuckerTensorTrain.probe': (ww, lambda s: t3.TuckerTensorTrain(*x.data).probe(s)),
        'oracle f': (ww, lambda s: LeastSquaresOracle().query(x.data, LeastSquaresBatch('probe', (), tuple(s),
                                                                                       tuple(yy)), ('f',))),
        'oracle y_block_sumsq': (ww, lambda s: LeastSquaresOracle().query(
            x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(yy)), ('y_block_sumsq',))),
        'oracle apply y_block_sumsq': (ww, lambda s: LeastSquaresOracle().query(
            x.data, LeastSquaresBatch('apply', (), tuple(s), y_apply), ('y_block_sumsq',))),
    }


for route, (base, f) in sample_routes().items():
    for name, m in members(base[1]).items():
        for container in (list, tuple):
            s = container(base[:1]) + container([m]) + container(base[2:])
            print('%s\tw[1] %s (%s)\t%s' % (route, name, container.__name__, outcome(lambda: f(s))))


def store_forms(store, uniform):
    out = {'as given': store, 'list': list(store) if not uniform else store, 'tuple': tuple(store)
           if not uniform else store}
    if uniform:
        out.update({'jax array': jnp.asarray(store), 'np.matrix-free subclass (masked)': np.ma.asarray(store),
                    'list of slices': list(store), 'tuple of slices': tuple(store), 'float32': store.astype(np.float32)})
    else:
        out.update({'object array': np.array(list(store) + [None], dtype=object)[:-1], 'generator': (c for c in store),
                    'list of jax': [jnp.asarray(c) for c in store], 'map': map(np.asarray, store)})
    return out


def frame_routes(fr, uniform):
    sample = packing.pack_vectors(ww, N=7) if uniform else ww
    return {'frame_form': lambda: sv.frame_form(fr), 'frame_shape': lambda: sv.frame_shape(fr),
            'frame_stack_shape': lambda: sv.frame_stack_shape(fr), 'engine z': lambda: sv.sampling_variables(
                'probe', fr, sample, ('z',)),
            'oracle y_block_sumsq': lambda: LeastSquaresOracle().query(fr, LeastSquaresBatch(
                'probe', (), sample, packing.pack_vectors(yy, N=7) if uniform else tuple(yy)), ('y_block_sumsq',)),
            'frontend _frontend_frame': lambda: fitting._frontend_frame(fr),
            'geometry _require_frame_form': lambda: bgeo._require_frame_form(
                fr, ('uniform' if uniform else 'ragged', 'manifold' if len(fr) in (4, 6) and not
                     (uniform and len(fr) == 4) else 'corewise'), 'x')}


for label, base, uniform in (('ragged frame', frame.data, False), ('uniform frame', uf, True),
                             ('ragged point', x.data, False), ('uniform point', ux, True)):
    n = 4 if label.endswith('frame') else 2
    for i in range(1, n):
        for form, store in store_forms(base[i], uniform).items():
            fr = tuple(base[:i]) + (store,) + tuple(base[i + 1:])
            for route, f in frame_routes(fr, uniform).items():
                if form in ('generator', 'map'):            # one-shot iterables: rebuild per call
                    fr = tuple(base[:i]) + (store_forms(base[i], uniform)[form],) + tuple(base[i + 1:])
                print('%s\tstore %d %s\t%s' % (label + ' ' + route, i, form, outcome(f)))
    for form, fr in (('as a list', list(base)), ('first store a list', ((list(base[0]),) + tuple(base[1:]))
                                                  if not uniform else tuple(base))):
        for route, f in frame_routes(fr, uniform).items():
            print('%s\t%s\t%s' % (label + ' ' + route, form, outcome(f)))
