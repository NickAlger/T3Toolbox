"""J2's measurement: run before and after the edit of utv_corewise_inner; writes <out>.npz, then compare two.

usage: python j2_measure.py run OUT.npz     |     python j2_measure.py compare A.npz B.npz
"""
import sys, dataclasses as dc
import numpy as np


def run(out):
    import jax
    import jax.numpy as jnp
    import t3toolbox.uniform_manifold as um
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.fitting as fitting
    import t3toolbox.optimizers as fopt
    from t3toolbox.backend import utv_operations, ufv_masking
    from t3toolbox.backend.fitting import LeastSquaresOracle
    res = {}
    rng = np.random.default_rng(0)
    np.random.seed(0)
    shapes = [((5, 6, 4), (2, 3, 2), (1, 2, 3, 1)), ((4, 7, 5, 6), (3, 2, 3, 2), (1, 2, 3, 2, 1))]
    i = 0
    for C, K in [((), ()), ((3,), ()), ((2,), (2,)), ((), (3,)), ((2, 2), ())]:
        for sh, tr, rr in shapes:
            for rep in range(5):
                t = um.UNIFORM_MANIFOLD.random_orthogonal(sh, tr, rr, stack_shape=C, tangent_stack_shape=K)
                u = um.UNIFORM_MANIFOLD.randn_like(t)
                vs = []
                for tan in (t, u):      # finite junk in the variations' padding
                    va = tan.variations
                    real = ufv_masking.ufv_apply_variations_masks(
                        tuple(np.ones(np.shape(s)) for s in va.supercores) + (va.shape, va.masks.data))
                    sc = tuple(np.where(r != 0, s, 1e3 * rng.standard_normal(np.shape(s)))
                               for s, r in zip(va.supercores, real))
                    vs.append(sc + (va.shape, va.masks.data))
                n = len(K) + len(C)
                for k in (n, 0):
                    res['np_%d_%d' % (i, k)] = np.asarray(utv_operations.utv_corewise_inner(vs[0], vs[1], k))
                    jv = [tuple(jnp.asarray(s) for s in v[:2]) + v[2:] for v in vs]
                    res['jax_%d_%d' % (i, k)] = np.asarray(utv_operations.utv_corewise_inner(jv[0], jv[1], k))
                    f = jax.jit(lambda a0, a1, b0, b1, k=k, v=vs: utv_operations.utv_corewise_inner(
                        (a0, a1) + v[0][2:], (b0, b1) + v[1][2:], k))
                    res['jit_%d_%d' % (i, k)] = np.asarray(f(*jv[0][:2], *jv[1][:2]))
                i += 1
    print('inner cases:', i)
    # newton_cg, both uniform geometries; a clean start and a start with finite junk in its padding
    np.random.seed(1)
    shape = (6, 5, 7)
    x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
    ww = [np.random.randn(20, k) for k in shape]
    y = list(x.probe(ww))
    fb = fitting.LeastSquaresBatch('probe', (), ut3.PackedVectors.pack(ww), ut3.PackedVectors.pack(y))
    x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)) * 0.1,
                                              n=4, r=3)
    from t3toolbox.backend import ut3_masking
    real = ut3_masking.ut3_apply_masks(tuple(np.ones(np.shape(s)) for s in x0.supercores) + (x0.shape, x0.masks.data))
    x0j = dc.replace(x0, **{nm: np.where(r != 0, s, 7.0) for nm, s, r in
                           zip(('tucker_supercore', 'tt_supercore'), x0.supercores, real)})
    for gname in ('UNIFORM_MANIFOLD', 'UNIFORM_COREWISE'):
        for sname, start in (('clean', x0), ('junk', x0j)):
            xs, stats = fopt.newton_cg(getattr(um, gname), LeastSquaresOracle(), fb, start, max_newton=6)
            for j, s in enumerate(xs.supercores):
                res['ncg_%s_%s_x%d' % (gname, sname, j)] = np.asarray(s)
            res['ncg_%s_%s_obj' % (gname, sname)] = np.array([h['objective'] for h in stats['history']]) \
                if 'history' in stats else np.array([])
            res['ncg_%s_%s_g' % (gname, sname)] = np.array([h['gnorm'] for h in stats['history']]) \
                if 'history' in stats else np.array([])
            print(gname, sname, 'iterations', len(stats.get('history', [])))
    np.savez(out, **res)


def compare(a, b):
    A, B = np.load(a), np.load(b)
    assert sorted(A.files) == sorted(B.files)
    bad = [k for k in A.files if A[k].tobytes() != B[k].tobytes() or A[k].shape != B[k].shape]
    print('arrays compared:', len(A.files), ' bitwise differences:', len(bad), bad[:10])


if __name__ == '__main__':
    run(sys.argv[2]) if sys.argv[1] == 'run' else compare(sys.argv[2], sys.argv[3])
