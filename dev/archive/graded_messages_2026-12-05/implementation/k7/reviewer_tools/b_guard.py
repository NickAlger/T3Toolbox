"""K7 build reviewer (Claude), 2026-12-05: part D bar 1, the frontend LocalModel's same-frame guard, as a matrix.

    PYTHONPATH=<tree> python -B b_guard.py > OUT.txt          (run on the base tree and on the built tree; diff)

Rows: geometry (uniform manifold, uniform corewise) x model (Gauss-Newton, exact) x every operation that takes a trial
tangent (jacobian, gn_quadratic, gn_hessian, hessian, quadratic, evaluate, retract; curvature_* on the exact model) x
the trial tangent's frame:
  own     the model's frame object (the fast path)            copy    a value-equal copy (new arrays)
  junk    finite junk in every padded slot of the 4 supercores  hostile  inf/-inf/nan there (outside the users' core
  moved   one real slot of D moved by 1                                     contract: the verdict is recorded only)
  masks   other rank masks (a valid tangent there, built under unsafe())
  sizes   other mode sizes, the same supercore shapes        wider   the same point padded wider (n=5, r=5)
  Kstack  a K=(2,)-stacked tangent at the junk frame
x mode (safe, unsafe, jit). An accepted row says whether its result equals, value for value (array_equal), the result
of the same variations at the model's own frame ('= own'), else 'DIFFERS'. Then the ragged guard (MANIFOLD and
COREWISE ragged models; its words must not change), a ragged tangent given to a uniform model, and the cost per call.
"""
import dataclasses
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
import jax  # noqa: E402

import t3toolbox.tucker_tensor_train as t3  # noqa: E402
import t3toolbox.uniform_tucker_tensor_train as ut3  # noqa: E402
import t3toolbox.uniform_manifold as um  # noqa: E402
import t3toolbox.uniform_frame_variations_format as ufvf  # noqa: E402
import t3toolbox.manifold as t3m  # noqa: E402
import t3toolbox.fitting as fitting  # noqa: E402
import t3toolbox.safety as safety  # noqa: E402
import t3toolbox.backend.ufv_masking as ufvm  # noqa: E402
from t3toolbox.backend.fitting import LeastSquaresOracle  # noqa: E402

SHAPE = (4, 5, 3)
np.random.seed(0)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
x2 = t3.TuckerTensorTrain.randn((4, 5, 2), (2, 3, 2), (1, 2, 2, 1))      # other mode sizes, same widths below
rng = np.random.default_rng(0)
ww = [rng.standard_normal((6, n)) for n in SHAPE]
yy = [rng.standard_normal((6, n)) for n in SHAPE]
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
ux2 = ut3.UniformTuckerTensorTrain.from_t3(x2, N=7, n=4, r=4)
uxw = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=5, r=5)
ubatch = fitting.LeastSquaresBatch('probe', (), ut3.PackedVectors.pack(ww, N=7), ut3.PackedVectors.pack(yy, N=7))
rbatch = fitting.LeastSquaresBatch('probe', (), tuple(ww), tuple(yy))
OPS = ('jacobian', 'gn_quadratic', 'gn_hessian', 'hessian', 'quadratic', 'evaluate', 'retract')
EXACT_OPS = ('curvature_hessian', 'curvature_quadratic')


def leaves(out):
    if hasattr(out, 'variations'):
        return list(out.variations.data[:2])
    if hasattr(out, 'array'):
        return [out.array]
    if isinstance(out, ut3.UniformTuckerTensorTrain):
        return list(out.data[:2])
    if isinstance(out, t3.TuckerTensorTrain):
        return [c for fam in out.data for c in fam]
    return [out]


def real_of(F):
    ones = tuple(np.ones(np.shape(a)) for a in F.data[:4]) + tuple(F.data[4:])
    return [np.asarray(a) != 0 for a in ufvm.ufv_apply_frame_masks(ones)]


def with_padding(F, kind, seed=1):
    g = np.random.default_rng(seed)
    out = []
    for a, real in zip(F.data[:4], real_of(F)):
        z = g.standard_normal(a.shape)
        junk = 1e3 * z if kind == 'finite' else np.where(z > .5, np.inf, np.where(z < -.5, -np.inf, np.nan))
        assert (~real).any()
        out.append(np.where(real, a, junk))
    return dataclasses.replace(F, down_tucker_supercore=out[0], up_tt_supercore=out[1], left_tt_supercore=out[2],
                               right_tt_supercore=out[3])


def frames(F, geom):
    D = F.down_tucker_supercore
    realD = real_of(F)[0]
    moved = np.array(D, copy=True)
    moved[tuple(np.argwhere(realD)[0])] += 1.0
    shrunk = [np.array(m, copy=True) for m in F.masks.data]
    k = int(shrunk[0][1].sum()) - 1
    shrunk[0][1, k] = False
    other_masks = dataclasses.replace(F, masks=ufvf.UT3FrameMasks(*shrunk), down_tucker_supercore=np.where(
        np.arange(D.shape[1])[None, :, None] == k, np.where(np.arange(3)[:, None, None] == 1, 0.0, D), D))
    return {
        'own': F,
        'copy': dataclasses.replace(F, **{f: np.array(getattr(F, f), copy=True) for f in
                                          ('down_tucker_supercore', 'up_tt_supercore', 'left_tt_supercore',
                                           'right_tt_supercore')}),
        'junk': with_padding(F, 'finite'),
        'hostile': with_padding(F, 'hostile'),
        'moved': dataclasses.replace(F, down_tucker_supercore=moved),
        'masks': other_masks,
        'sizes': fitting.local_model(geom, LeastSquaresOracle(), fitting.LeastSquaresBatch(
            'probe', (), ut3.PackedVectors.pack([w[:, :n] for w, n in zip(ww, (4, 5, 2))], N=7),
            ut3.PackedVectors.pack([w[:, :n] for w, n in zip(yy, (4, 5, 2))], N=7)), ux2).frame,
        'wider': fitting.local_model(geom, LeastSquaresOracle(), fitting.LeastSquaresBatch(
            'probe', (), ut3.PackedVectors.pack(ww, N=7), ut3.PackedVectors.pack(yy, N=7)), uxw).frame,
    }


def tangent(geom, frame, t_own):
    if frame.masks == t_own.frame.masks and tuple(frame.shape) == tuple(t_own.frame.shape) and all(np.shape(a) == np.shape(b) for a, b in
                                                 zip(frame.data[:4], t_own.frame.data[:4])):
        return um.UT3Tangent(frame, t_own.variations)
    with safety.unsafe():
        return um.UT3Tangent(frame, geom.randn(frame).variations)


def call(model, op, p, mode):
    if mode == 'jit':
        return jax.jit(lambda m, q: leaves(getattr(m, op)(q)))(model, p)
    if mode == 'unsafe':
        with safety.unsafe():
            return leaves(getattr(model, op)(p))
    return leaves(getattr(model, op)(p))


def verdict(model, op, p, mode, ref):
    try:
        got = call(model, op, p, mode)
    except Exception as e:                                       # noqa: BLE001
        return '%s: %s' % (type(e).__name__, str(e).replace('\n', ' ')[:160])
    if ref is None:
        return 'ACCEPTED'
    same = len(got) == len(ref) and all(np.shape(a) == np.shape(b) and np.array_equal(np.asarray(a), np.asarray(b))
                                        for a, b in zip(got, ref))
    return 'ACCEPTED %s' % ('= own' if same else 'DIFFERS')


def main():
    for gname, geom in (('UNIFORM_MANIFOLD', um.UNIFORM_MANIFOLD), ('UNIFORM_COREWISE', um.UNIFORM_COREWISE)):
        for hess in ('gauss_newton', 'exact'):
            model = fitting.local_model(geom, LeastSquaresOracle(), ubatch, ux, hessian=hess)
            F = model.frame
            np.random.seed(3)
            t_own = um.UT3Tangent(F, geom.randn(F).variations)
            fr = frames(F, geom)
            tangents = {name: tangent(geom, f, t_own) for name, f in fr.items()}
            t2 = um.UT3Tangent(F, geom.randn(F).variations)
            tK = um.UT3Tangent.stack_tangents([t_own, t2])
            tangents['Kstack'] = um.UT3Tangent(fr['junk'], tK.variations)
            for op in OPS + (EXACT_OPS if hess == 'exact' else ()):
                refs = {'own': call(model, op, t_own, 'safe')}
                if op != 'retract':                               # jit runs float32 on numpy: its own reference
                    refs['own-jit'] = call(model, op, t_own, 'jit')
                try:
                    refs['Kstack'] = call(model, op, tK, 'safe')
                    if op != 'retract':
                        refs['Kstack-jit'] = call(model, op, tK, 'jit')
                except Exception as e:                            # noqa: BLE001 (a K stack this op does not take)
                    print('%s\t%s\t%s\tKstack-at-own\tsafe\t%s: %s' % (gname, hess, op, type(e).__name__,
                                                                    str(e).splitlines()[0][:100]))
                for name, p in tangents.items():
                    if name == 'Kstack' and 'Kstack' not in refs:
                        continue
                    for mode in ('safe', 'unsafe', 'jit'):
                        if mode == 'jit' and op == 'retract':
                            continue                              # retract returns a point; jit of it not needed here
                        key = ('Kstack' if name == 'Kstack' else 'own') + ('-jit' if mode == 'jit' else '')
                        ref = refs[key] if (name == 'Kstack' or p.variations is t_own.variations) else None
                        print('%s\t%s\t%s\t%s\t%s\t%s' % (gname, hess, op, name, mode,
                                                         verdict(model, op, p, mode, ref)))
            sys.stdout.flush()
    # the ragged guard: its words, unchanged
    for gname, geom in (('MANIFOLD', t3m.MANIFOLD), ('COREWISE', t3m.COREWISE)):
        model = fitting.local_model(geom, LeastSquaresOracle(), rbatch, x)
        F = model.frame
        np.random.seed(4)
        p = geom.randn(F)
        other = geom.frame(t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))) if gname == 'MANIFOLD' else \
            t3m.T3Tangent(model.frame, p.variations).frame
        diffshape = geom.frame(t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1)))
        copy = type(F)(*[tuple(np.array(c, copy=True) for c in fam) for fam in F.data])
        cases = {'copy': t3m.T3Tangent(copy, p.variations), 'other': geom.randn(other) if gname == 'MANIFOLD'
                 else None, 'diffshape': geom.randn(diffshape) if gname == 'MANIFOLD' else None}
        for name, q in cases.items():
            if q is None:
                continue
            for mode in ('safe', 'unsafe', 'jit'):
                print('%s\tgauss_newton\tgn_hessian\t%s\t%s\t%s' % (gname, name, mode,
                                                                    verdict(model, 'gn_hessian', q, mode, None)))
    # a ragged tangent given to a uniform model
    model = fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), ubatch, ux)
    rp = t3m.MANIFOLD.randn(t3m.MANIFOLD.frame(x))
    for mode in ('safe', 'unsafe'):
        print('UNIFORM_MANIFOLD\tgauss_newton\tgn_hessian\tragged-tangent\t%s\t%s'
              % (mode, verdict(model, 'gn_hessian', rp, mode, None)))
    # the cost per eager call (safe mode): own frame object, and a value-equal copy (the masking and the compare)
    F = model.frame
    t_own = um.UNIFORM_MANIFOLD.randn(F)
    t_copy = um.UT3Tangent(frames(F, um.UNIFORM_MANIFOLD)['copy'], t_own.variations)
    for name, p in (('own', t_own), ('copy', t_copy)):
        for _ in range(5):
            model.gn_hessian(p)
        best = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(40):
                model.gn_hessian(p)
            best.append((time.perf_counter() - t0) / 40)
        print('COST\tgn_hessian\t%s\t%.3f ms (best of 5 x 40)' % (name, 1e3 * min(best)), file=sys.stderr)


main()
