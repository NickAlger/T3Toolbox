"""K7 part D: no value moves. Two batteries, each run on the base tree (``save``) and on part D's tree (``compare``),
bitwise (container, array module, dtype, shape, bytes, and the identity of an output with its input):

1. K6's battery (``k6/battery.py``), its kind-first calls only (the names of today's library; its old names are gone
   since K6): the six rescalings (the four backend ones and the frontend's two, which part D gives the member check),
   the block norms, ``affine_jet`` (S4, G-3), the data metrics and converters (S4's ``probe_data_metric``), on numpy,
   jax eager and under ``jit``.
2. The engine, the oracle and the frontend local model, which part D's guards sit in front of: ``sampling_variables``
   on both layouts and every kind (many names, with and without directions), the oracle's ``f`` and its own sums,
   and the uniform and ragged ``LocalModel`` (gradient, Gauss-Newton Hessian, evaluate, quadratic, retract) at their
   own frames, plus the uniform model on a trial tangent at a COPY of its frame (the same values: ``frames_equal``
   accepts it on both trees).

    PYTHONPATH=<tree> python -B battery_D.py save FILE
    PYTHONPATH=<tree> python -B battery_D.py compare FILE
"""
import pathlib
import pickle
import sys
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'k6'))
import battery as k6                                                     # noqa: E402

import t3toolbox.tucker_tensor_train as t3                               # noqa: E402
import t3toolbox.uniform_tucker_tensor_train as ut3                      # noqa: E402
import t3toolbox.manifold as t3m                                         # noqa: E402
import t3toolbox.uniform_manifold as ut3m                                # noqa: E402
import t3toolbox.fitting as fitting                                      # noqa: E402
import t3toolbox.backend.packing as packing                              # noqa: E402
import t3toolbox.backend.sampling_variables as sv                        # noqa: E402
import t3toolbox.backend.ufv_conversions as ufv_conversions              # noqa: E402
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch   # noqa: E402

warnings.simplefilter('ignore')


def k6_cases():
    out = []
    for label, old, new, tracked in k6.cases() + (k6.jax_cases(k6.cases()) if k6.jax is not None else []):
        out.append(('k6 ' + label, lambda new=new: k6.call(new), tracked))
    return out


def engine_cases():
    out = []
    shape = (4, 5, 3)
    rng = np.random.default_rng(7)
    np.random.seed(7)
    x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
    rf = t3m.MANIFOLD.frame(x)
    rv = t3m.MANIFOLD.randn(rf, stack_shape=(2,)).variations
    direction = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
    widths = dict(N=7, nD=4, nU=5, rL=3, rR=5)
    uf = ufv_conversions.t3frame_to_ut3frame(rf.data, **widths)
    uv = ufv_conversions.t3variations_to_ut3variations(rv.data, **widths)
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
    ud = ut3.UniformTuckerTensorTrain.from_t3(direction, N=7, n=4, r=4)
    ww = [rng.standard_normal((6, n)) for n in shape]
    index = tuple(rng.integers(0, n, size=6) for n in shape)
    y_probe = [rng.standard_normal((6, n)) for n in shape]
    y = rng.standard_normal(6)
    frame_names = ('z', 'r', 'f', 'r_block_sumsq', 'g', 'Jp', 'Jp_norm_sq', 'JtJp', 'w', 'w_tilde')
    point_names = ('z', 'r', 'f', 'g', 'Jp', 'Kp', 'JtJp', 'w')
    for kind, sample, packed, yr, yp in (
            ('probe', ww, packing.pack_vectors(ww, N=7), y_probe, packing.pack_vectors(y_probe, N=7)),
            ('apply', ww, packing.pack_vectors(ww, N=7), y, y),
            ('entries', index, packing.pack_index(index), y, y)):
        out.append(('engine ragged frame %s' % kind, lambda kind=kind, s=sample, yr=yr: sv.sampling_variables(
            kind, rf.data, s, frame_names, y=yr, variations=rv.data), None))
        out.append(('engine uniform frame %s' % kind, lambda kind=kind, s=packed, yp=yp: sv.sampling_variables(
            kind, uf, s, frame_names, y=yp, variations=uv[:2]), None))
        out.append(('engine ragged point %s' % kind, lambda kind=kind, s=sample, yr=yr: sv.sampling_variables(
            kind, x.data, s, point_names, y=yr, core_directions=direction.data), None))
        out.append(('engine uniform point %s' % kind, lambda kind=kind, s=packed, yp=yp: sv.sampling_variables(
            kind, ux.data, s, point_names, y=yp, core_directions=ud.data[:2]), None))
        batch = LeastSquaresBatch(kind, (), sample if kind != 'probe' else list(ww), yr if kind != 'probe' else list(yr))
        out.append(('oracle ragged %s' % kind, lambda b=batch: LeastSquaresOracle().query(
            x.data, b, ('f', 'g', 'y_block_sumsq', 'f_resolution')), None))
    # the frontend local model, both layers, its own frame; the uniform one also on a copy of its frame
    batch = fitting.LeastSquaresBatch('probe', (), ww, y_probe)
    for layer, point, geometry, b in (('ragged', x, t3m.MANIFOLD, batch),
                                      ('uniform', ux, ut3m.UNIFORM_MANIFOLD, batch.pack(N=7)),
                                      ('ragged corewise', x, t3m.COREWISE, batch),
                                      ('uniform corewise', ux, ut3m.UNIFORM_COREWISE, batch.pack(N=7))):
        model = fitting.local_model(geometry, LeastSquaresOracle(), b, point)
        p = geometry.randn(model.frame)
        out.append(('model %s gradient' % layer, lambda m=model: m.gradient.variations.data[:2]
                    if hasattr(m.gradient, 'variations') else m.gradient, None))
        out.append(('model %s gn_hessian' % layer, lambda m=model, p=p: m.gn_hessian(p).variations.data[:2], None))
        out.append(('model %s evaluate' % layer, lambda m=model, p=p: m.evaluate(p), None))
        out.append(('model %s gn_quadratic' % layer, lambda m=model, p=p: m.gn_quadratic(p), None))
        out.append(('model %s retract' % layer, lambda m=model, p=p: m.retract(p).data[:2], None))
        if layer.startswith('uniform'):
            copy = model.frame.copy()
            q = type(p)(copy, p.variations)
            out.append(('model %s gn_hessian at a copy of its frame' % layer,
                        lambda m=model, q=q: m.gn_hessian(q).variations.data[:2], None))
    return out


def run():
    results = {}
    for label, f, tracked in k6_cases() + engine_cases():
        assert label not in results, label
        try:
            results[label] = ('ok', k6.leaves(f(), tracked))
        except Exception as e:                                         # noqa: BLE001
            results[label] = ('raise', type(e).__name__, str(e))
    return results


if __name__ == '__main__':
    mode, path = sys.argv[1], sys.argv[2]
    results = run()
    print('# battery_D %s: %d cases (%d raised)' % (mode, len(results), sum(v[0] == 'raise' for v in results.values())))
    if mode == 'save':
        pickle.dump(results, open(path, 'wb'))
    else:
        saved = pickle.load(open(path, 'rb'))
        assert set(saved) == set(results), set(saved) ^ set(results)
        bad = [label for label in saved if saved[label] != results[label]]
        for label in bad:
            print('DIFFERS:', label, '\n   base:', str(saved[label])[:300], '\n   tree:', str(results[label])[:300])
        print('%d cases compared, %d differ' % (len(saved), len(bad)))
