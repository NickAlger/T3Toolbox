"""K5, fourth reviewer (Claude), 2026-12-04: a backend user's whole walk on raw arrays, after part R.

    PYTHONPATH=<tree> python -B r4_walk.py

Only `t3toolbox.backend.*` is named (the package's __init__ still loads the frontend). The user holds ragged
data and a uniform point padded wider than its largest mode (N = 13 > 12); the only helpers used between the ragged
data and the uniform layer are `frame_shape`, `frame_stack_shape`, `frame_padded_width`, the checkers and the packers
of `packing`, and `uniform_fitting.pack_batch`. For each kind (probe with jets, apply with jets, entries):
  1. check the ragged data, pack it, query the oracle on the uniform point (f, g, y_block_sumsq, f_resolution) and on
     the uniform frame (JtJp with variations), against the same queries on the ragged point / frame;
  2. one newton_cg run (3 steps, manifold geometry) and one mc_sgd run (manifold, the same draws), uniform against ragged (losses).
Every line prints its relative error; exit 1 on any > 1e-9 (queries) or > 1e-6 (optimizer losses).
"""
import sys

import numpy as np

import t3toolbox.backend.t3_constructors as t3_constructors
import t3toolbox.backend.ut3_conversions as ut3_conversions
import t3toolbox.backend.fv_conversions as fv_conversions
import t3toolbox.backend.ufv_conversions as ufv_conversions
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing
import t3toolbox.backend.fitting as bfit
import t3toolbox.backend.uniform_fitting as uf
import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.optimizers as bopt
import t3toolbox.backend.probing as probing
import t3toolbox.backend.apply as apply_
import t3toolbox.backend.entries as entries

SHAPE, TK, TT, N = (10, 11, 12), (2, 4, 2), (1, 2, 2, 1), 13
np.random.seed(1)
rng = np.random.default_rng(1)
x_true = t3_constructors.t3_corewise_randn(SHAPE, TK, TT)
x0 = t3_constructors.t3_corewise_randn(SHAPE, TK, TT)
u0 = ut3_conversions.t3_to_ut3(x0, N=N)
frame_r, _ = fv_conversions.t3_orthogonal_representations(x0)
frame_u = ufv_conversions.t3frame_to_ut3frame(frame_r, N=N)
bad = []


def rel(a, b):
    a = np.concatenate([np.ravel(np.asarray(t, float)) for t in (a if isinstance(a, (tuple, list)) else [a])])
    b = np.concatenate([np.ravel(np.asarray(t, float)) for t in (b if isinstance(b, (tuple, list)) else [b])])
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def real(sc, ragged):
    '''The real prefix of each slice of a supercore against the ragged cores.'''
    return [np.asarray(sc)[i][tuple([slice(None)] * (np.ndim(sc) - 1 - np.ndim(r)) + [slice(0, s) for s in np.shape(r)])]
            for i, r in enumerate(ragged)]


def report(label, err, tol):
    print('%-62s %.2e %s' % (label, err, 'ok' if err <= tol else 'BAD'))
    if not err <= tol:
        bad.append(label)


# the user's helpers: nothing else crosses the seam
shape, C, Nw = sv.frame_shape(u0), sv.frame_stack_shape(u0), sv.frame_padded_width(u0)
assert (shape, C, Nw) == (SHAPE, (), N) and sv.frame_padded_width(frame_u) == N

for kind, order in (('probe', (1,)), ('apply', (1,)), ('entries', ())):
    W = (17,)
    if kind == 'entries':
        sample = tuple(rng.integers(0, n, size=W) for n in SHAPE)
        packing.check_index(sample, shape)
        y = entries.t3_entries(x_true, sample)
        packed_sample = packing.pack_index(sample)
    else:
        sample = [rng.standard_normal((2,) + W + (n,)) for n in SHAPE]
        packing.check_vectors(sample, order, shape)
        y = (probing.t3_probe if kind == 'probe' else apply_.t3_apply)(x_true, sample, order)
        packed_sample = packing.pack_vectors(sample, N=Nw, len_P=len(order))
    if kind == 'probe':
        packing.check_probe_data(y, sample, order, C)
    batch = bfit.LeastSquaresBatch(kind, order, sample, y)
    packed = uf.pack_batch(batch, N=Nw)
    oracle = bfit.LeastSquaresOracle()
    want = ('f', 'g', 'y_block_sumsq', 'f_resolution')
    vr, _ = oracle.query(x0, batch, want)
    vu, _ = oracle.query(u0, packed, want)
    for name, a, b in zip(want, vu, vr):
        if name == 'g':
            err = max(rel(real(a[0], b[0]), b[0]), rel(real(a[1], b[1]), b[1]))
        else:
            err = rel(a, b)
        report('%s: oracle on the point, %s' % (kind, name), err, 1e-9)
    # a direction at the frame: JtJp with variations (V, H), uniform from the ragged by the converter
    _, var0 = fv_conversions.t3_orthogonal_representations(x0)         # the shapes of a tangent at frame_r
    var_r = tuple(tuple(rng.standard_normal(np.shape(c)) for c in part) for part in var0[:2])
    var_u = ufv_conversions.t3variations_to_ut3variations(var_r, N=N)[:2]
    try:
        (jr,), _ = oracle.query(frame_r, batch, ('Jp_norm_sq',), variations=var_r)
        (ju,), _ = oracle.query(frame_u, packed, ('Jp_norm_sq',), variations=var_u)
        report('%s: oracle on the frame, Jp_norm_sq' % kind, rel(ju, jr), 1e-9)
    except Exception as e:                                 # noqa: BLE001
        report('%s: oracle on the frame raised %s: %s' % (kind, type(e).__name__, str(e)[:120]), np.inf, 0)
    # one optimizer run each: newton_cg on the manifold, mc_sgd on the corewise point
    xr, sr = bopt.newton_cg(bgeo.ManifoldGeometryOps(), oracle, batch, x0, max_newton=3)
    xu, su = bopt.newton_cg(bgeo.UniformManifoldGeometryOps.from_point(u0), oracle, packed, (u0[0], u0[1]),
                            max_newton=3)
    report('%s: newton_cg, losses (3 steps)' % kind, rel(su['losses'], sr['losses']), 1e-6)
    try:
        xr2, sr2 = bopt.mc_sgd(bgeo.ManifoldGeometryOps(), oracle, batch, x0, np.random.default_rng(0), 8,
                               max_iter=6, check_every=2)
        xu2, su2 = bopt.mc_sgd(bgeo.UniformManifoldGeometryOps.from_point(u0), oracle, packed, (u0[0], u0[1]),
                               np.random.default_rng(0), 8, max_iter=6, check_every=2)
        report('%s: mc_sgd, losses (3 steps)' % kind, rel(su2['losses'], sr2['losses']), 1e-6)
    except TypeError as e:
        print('   mc_sgd call form not as guessed: %s' % str(e)[:150])

# (the package's __init__ loads the frontend modules; this script names none of them: its imports are above)
print('WALK %s' % ('CLEAN' if not bad else 'BAD: %s' % bad))
sys.exit(1 if bad else 0)
