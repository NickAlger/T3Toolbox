# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The optimizers from a uniform start ``(x, masks)``. A fit minimizes, over the tensors ``X`` of given ranks,

    f(X) = 1/2 |A X - y|^2 + strength/2 |X|^2

where ``A`` samples the tensor. Here ``A`` is a dense matrix that acts on the entries of ``X``, one row for each number of the data ``y``, and the tests
compute with it and with dense tensors. On a corewise geometry the variable is the cores ``c`` of ``X``, and ``|c|^2`` stands in place of ``|X|^2``.

The path of an optimization is not a claim: two correct runs can part. What is tested:

- **One step** from a point is the Newton step there. ``near_critical`` makes the data so that the step is short, and then it can be read off the new
  tensor: a retraction of second order changes the tangent part of ``X + p`` by ``O(|p|^3)`` only (docs/retraction_order.md).
- **The rate** near a minimizer: superlinear with the exact Hessian, and linear for Gauss-Newton, by a factor that is known.
- **The answer** of a few runs from far: the tensor that the data are of, and a gradient there that is as small as the stop says.
"""
import contextlib
import inspect
import io
import unittest
from types import SimpleNamespace

import numpy as np

import _uniform_reference as ref
import t3toolbox.optimizers as optimizers
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.fitting import ApplyBatch, EntriesBatch, ProbeBatch, augmented_start

SHARING = ('a', 'b', 'a')
GEOMETRIES = {                    # the geometry, the mode sizes, the sharing, and whether its metric is that of the tensors
    'manifold':         (ut3.MANIFOLD, (3, 4, 5), None, True),
    'shared manifold':  (ut3.shared(ut3.MANIFOLD, SHARING), (4, 3, 4), SHARING, True),
    'corewise':         (ut3.COREWISE, (3, 4, 5), None, False),
    'shared corewise':  (ut3.shared(ut3.COREWISE, SHARING), (4, 3, 4), SHARING, False),
    'two modes':        (ut3.MANIFOLD, (5, 6), None, True),
    'three alike':      (ut3.shared(ut3.COREWISE, ('a', 'a', 'a')), (4, 4, 4), ('a', 'a', 'a'), False),
}
RANKS = {2: ((2, 2), (1, 2, 1)), 3: ((2, 3, 2), (1, 2, 2, 1))}      # by the number of modes; a group of modes takes the Tucker rank of its first
WIDTHS = dict(n=4, r=4, N=6)      # of every start: wider than the ranks and the modes


# --------------------------------------------------------------------------------------------------
# A fit in dense arrays. The cores of a T3 of d modes: a list of d Tucker cores (n, N) and d TT cores (r, n, r'), with no padding
# --------------------------------------------------------------------------------------------------
def cores_of(x, masks):
    B, G = ref.real_blocks(x, masks)
    return B + G


def tensor(cores):
    """The entries of the tensor, as one vector."""
    d = len(cores) // 2
    return ref.chain(cores[:d], cores[d:]).ravel()


def vec(cores):
    """The entries of the cores, as one vector."""
    return np.concatenate([core.ravel() for core in cores])


def edges(d):
    """The edges of the ``2 d`` cores, as letters: of three modes ``ai, bj, ck`` and ``paq, qbr, rcs``. The tensor ``X_ijk`` is their contraction, over the legs
    ``p`` and ``s`` of size 1 too."""
    return ['abc'[i] + 'ijk'[i] for i in range(d)] + ['pqrs'[i] + 'abc'[i] + 'pqrs'[i + 1] for i in range(d)]


def units(cores, k):
    """The cores with core ``k`` replaced by the unit arrays of its shape, one for each entry, on an axis ``z`` in front; and the strings of all. The tensor is
    linear in core ``k``, so that is its derivative in the entries of the core."""
    unit = np.eye(cores[k].size).reshape((-1,) + cores[k].shape)
    return cores[:k] + [unit] + cores[k + 1:], [('z' if m == k else '') + letters for m, letters in enumerate(edges(len(cores) // 2))]


def derivative(cores):
    """The matrix of the derivative of ``tensor`` in the entries of the cores."""
    columns = []
    for k in range(len(cores)):
        varied, strings = units(cores, k)
        columns.append(np.einsum(','.join(strings) + '->' + 'ijk'[:len(cores) // 2] + 'z', *varied, optimize='greedy').reshape(-1, cores[k].size))
    return np.concatenate(columns, axis=1)


def second_derivative(cores, w):
    """The matrix of the second derivatives of ``<w, tensor(cores)>`` in the entries of the cores. In core ``m``: ``w`` and the other cores, contracted."""
    d = len(cores) // 2
    w = w.reshape([1] + [B.shape[1] for B in cores[:d]] + [1])
    blocks = [[np.zeros((a.size, b.size)) for b in cores] for a in cores]
    for k in range(2 * d):
        varied, strings = units(cores, k)
        for m in range(k + 1, 2 * d):
            others = [i for i in range(2 * d) if i != m]
            string = ','.join(['p' + 'ijk'[:d] + 'pqrs'[d]] + [strings[i] for i in others]) + '->z' + edges(d)[m]
            blocks[k][m] = np.einsum(string, w, *(varied[i] for i in others), optimize='greedy').reshape(cores[k].size, -1)
    K = np.block(blocks)
    return K + K.T


def tied_directions(cores, sharing):
    """An orthonormal basis, as columns, of the directions of the cores in which the Tucker cores of one label move alike."""
    parts = np.split(np.eye(vec(cores).size), np.cumsum([core.size for core in cores])[:-1], axis=1)
    d = len(cores) // 2
    sharing = range(d) if sharing is None else sharing
    groups = [[i for i in range(d) if sharing[i] == label] for label in dict.fromkeys(sharing)]
    return np.concatenate([sum(parts[i] for i in group) / np.sqrt(len(group)) for group in groups] + parts[d:], axis=1)


def dense_model(cores, A, y, sharing=None, manifold=True, strength=0.0, second_order=True):
    """The gradient and the two Hessians of the fit at the point with these cores, in an orthonormal basis (the columns of ``basis``) of the directions in
    which the point can move: tangent tensors, or on a corewise geometry directions of the cores.

    With ``w`` the gradient of ``f`` in the entries of ``X``, the exact Hessian adds to Gauss-Newton's the second derivative of ``<w, tensor(c)>`` in the cores.
    On the manifold ``w`` is there without its tangent part: the second derivative along a curve is read without the acceleration within the manifold."""
    J, S, X = derivative(cores), tied_directions(cores, sharing), tensor(cores)
    w = A.T @ (A @ X - y)
    if manifold:
        U, s, Vt = np.linalg.svd(J @ S, full_matrices=False)
        rank = int(np.sum(s > 1e-10 * s[0]))
        basis, moves = U[:, :rank], S @ (Vt[:rank].T / s[:rank])        # the tangent tensors, and directions of the cores that give them
        w = w + strength * X
        gradient, A_basis, normal = basis.T @ w, A @ basis, w - basis @ (basis.T @ w)
    else:
        basis, moves, normal = S, S, w
        gradient, A_basis = S.T @ (J.T @ w + strength * vec(cores)), A @ J @ S
    gauss_newton = A_basis.T @ A_basis + strength * np.eye(basis.shape[1])
    exact = gauss_newton + moves.T @ second_derivative(cores, normal) @ moves if second_order else None
    return SimpleNamespace(basis=basis, gradient=gradient, gauss_newton=gauss_newton, exact=exact, A_basis=A_basis)


def step_taken(model, cores, new_cores, manifold=True):
    """The movement between two points, in the basis of the model at the first."""
    return model.basis.T @ (tensor(new_cores) - tensor(cores) if manifold else vec(new_cores) - vec(cores))


def cauchy_step(model):
    """The step along ``-g`` of length ``|g|^3 / <g, GN g>``, the best one there for the Gauss-Newton model."""
    g = model.gradient
    return -(g @ g) / (g @ model.gauss_newton @ g) * g


def left_out(model):
    """How much Gauss-Newton leaves out: the largest ``|eigenvalue|`` of ``GN^{-1} (exact - GN)``. Below 1 the exact Hessian is positive definite. Near a
    minimizer an iteration of Gauss-Newton multiplies the error by ``-GN^{-1} (exact - GN)``, so this is its factor."""
    return np.abs(np.linalg.eigvals(np.linalg.pinv(model.gauss_newton, rcond=1e-10, hermitian=True) @ (model.exact - model.gauss_newton))).max()


# --------------------------------------------------------------------------------------------------
# Samples, data and starts
# --------------------------------------------------------------------------------------------------
JET_WEIGHTS = np.array([1.0, 0.5])                 # one for each jet slot, and one for each mode: y and A have them in them
MODE_WEIGHTS = np.array([1.0, 2.0, 0.5])


def products(*vectors):
    """The outer product of one vector ``(count, N_i)`` for each mode, a row for each sample."""
    out = np.ones((len(vectors[0]), 1))
    for v in vectors:
        out = (out[:, :, None] * v[:, None, :]).reshape(len(v), -1)
    return out


def random_sample(rng, kind, shape, N, count):
    """``count`` samples as a packed batch takes them, and the matrix ``A``: what is measured of ``X`` is ``A @ X``, for probes mode after mode, with
    a block weight for each mode. ``'jet'``: applies along the lines ``w + s p``, their values at ``s = 0`` and then their derivatives there, with a block weight for
    each of the two."""
    if kind == 'jet':
        sample = ref.random_vectors(rng, shape, N, (2, count))
        w, p = ([array[k, :, :n] for n, array in zip(shape, sample.array)] for k in (0, 1))
        values, slopes = products(*w), products(p[0], w[1], w[2]) + products(w[0], p[1], w[2]) + products(w[0], w[1], p[2])
        return sample, np.concatenate([JET_WEIGHTS[0] * values, JET_WEIGHTS[1] * slopes])
    if kind == 'entries':                                                        # no entry twice
        sample = np.stack(np.unravel_index(rng.permutation(np.prod(shape))[:count], shape))
        vectors = [np.eye(n)[index] for n, index in zip(shape, sample)]
    else:
        sample = ref.random_vectors(rng, shape, N, (count,))
        vectors = [array[:, :n] for n, array in zip(shape, sample.array)]
    if kind != 'probe':
        return sample, products(*vectors)
    open_mode = lambda i: [np.broadcast_to(np.eye(n), (count, n, n)) if j == i else v[:, None, :] for j, (n, v) in enumerate(zip(shape, vectors))]
    return sample, np.concatenate([MODE_WEIGHTS[i] * np.einsum('wai,wbj,wck->wabcijk', *open_mode(i)).reshape(count * shape[i], -1) for i in range(3)])


def packed_batch(rng, kind, sample, y, shape, N):
    """The batch of a sample with its data. The data of probes are packed, and hold junk past the mode sizes."""
    if kind == 'jet':
        return ApplyBatch((1,), sample, y.reshape(2, -1) / JET_WEIGHTS[:, None], block_weight=JET_WEIGHTS)
    if kind != 'probe':
        return EntriesBatch(sample, y) if kind == 'entries' else ApplyBatch((), sample, y)
    count = sample.array.shape[1]
    array = 1e3 * rng.standard_normal((3, count, N))
    for i, part in enumerate(np.split(y, np.cumsum(np.multiply(count, shape))[:-1])):
        array[i, :, :shape[i]] = part.reshape(count, shape[i]) / MODE_WEIGHTS[i]
    return ProbeBatch((), sample, ut3.PackedVectors(array, shape), block_weight=MODE_WEIGHTS)


def random_start(rng, name, tucker_ranks=None, tt_ranks=None, **widths):
    """A start for a geometry, tied if it is shared. Its boundary legs have their one real slot anywhere, and its padding holds junk. It is drawn until no
    singular value at an edge is small, but for those that the ranks make zero: near a small one the manifold curves much, and a fit is slow."""
    _, shape, sharing, _ = GEOMETRIES[name]
    ranks = dict(tucker_ranks=tucker_ranks or RANKS[len(shape)][0], tt_ranks=tt_ranks or RANKS[len(shape)][1])
    while True:
        x, masks = ref.random_t3(rng, shape, **ranks, junk=1.0 if sharing else 1e3, **{**WIDTHS, **widths})
        x, masks = ref.tied(x, masks, sharing) if sharing else (x, masks)
        tucker, bonds = ref.edge_singular_values(ref.dense_element(x, masks, left='open', right='open'))
        if all(np.all((s < 1e-10 * s[0]) | (s > 0.1 * s[0])) for s in tucker + bonds):
            return x, masks


def near_critical(rng, name, kind, count, strength=0.0, left_out_there=0.4, gradient=1e-4):
    """A start ``(x, masks)`` and a fit of which it is nearly a critical point, though the residual ``A X - y`` is not small. A residual that is orthogonal to
    each first-order change of ``A X`` gives no gradient. To such a one is added what balances the gradient of the regularizer, and a small change of
    relative size ``gradient``. The size of the first sets how much Gauss-Newton leaves out, nearly ``left_out_there``."""
    _, shape, sharing, manifold = GEOMETRIES[name]
    x, masks = random_start(rng, name)
    cores = cores_of(x, masks)
    sample, A = random_sample(rng, kind, shape, x.N, count)
    z = A @ tensor(cores)
    at_z = dense_model(cores, A, z, sharing, manifold, strength)                  # no residual: the gradient is the regularizer's
    changes = at_z.A_basis
    residual = rng.standard_normal(z.shape)
    residual -= changes @ np.linalg.lstsq(changes, residual, rcond=1e-10)[0]
    residual *= left_out_there / left_out(dense_model(cores, A, z - residual, sharing, manifold))
    small = changes @ rng.standard_normal(changes.shape[1])
    residual += gradient * np.linalg.norm(z) / np.linalg.norm(small) * small - np.linalg.lstsq(changes.T, at_z.gradient, rcond=1e-10)[0]
    y = z - residual
    return x, masks, packed_batch(rng, kind, sample, y, shape, x.N), A, y


def fit_from_far(rng, name, kind, count, **start):
    """A start, and exact data of another tensor of its ranks: each entry of the cores of the start changed by about a third, and tied if the geometry is shared. The
    factors of the start are not equal then, only their real slots are. Returns the start, the batch, ``A``, ``y`` and the tensor to find."""
    _, shape, sharing, _ = GEOMETRIES[name]
    x, masks = random_start(rng, name, **start)
    cores = cores_of(x, masks)
    target = [core + 0.3 * rng.standard_normal(core.shape) for core in cores]
    if sharing:
        target[2] = target[0]
        x = ut3.UT3Supercores(x.tucker_supercore * (1.0 + 0.1 * rng.standard_normal((3, 1, 1))), x.tt_supercore, shape)
    X = tensor(target)
    assert np.linalg.norm(X - tensor(cores)) > 0.2 * np.linalg.norm(X)
    sample, A = random_sample(rng, kind, shape, x.N, count)
    return x, masks, packed_batch(rng, kind, sample, A @ X, shape, x.N), A, A @ X, X


def gradient_norm(name, x, masks, A, y, strength=0.0):
    """``|gradient of f|`` at a point, from dense tensors; on a shared geometry at the point whose factors are the means of those given."""
    _, _, sharing, manifold = GEOMETRIES[name]
    cores = cores_of(x, masks)
    if sharing:
        cores[0] = cores[2] = (cores[0] + cores[2]) / 2
    return np.linalg.norm(dense_model(cores, A, y, sharing, manifold, strength, second_order=False).gradient)


def norm_at_frame(rng, w, frame, masks):
    """The norm of the part of ``w`` in the tangent space that a frame describes: 60 tangent tensors at random coordinates span it."""
    vectors = ref.dense_tangent(ref.random_tangent(rng, frame, masks, K=(60,)), masks).reshape(60, -1)
    _, s, Vt = np.linalg.svd(vectors, full_matrices=False)
    return np.linalg.norm(Vt[s > 1e-10 * s[0]] @ w)


def assert_result(name, start_masks, found, found_masks):
    """What a fit from a start of minimal ranks returns: those ranks, the boundary legs in the slots they had, and tied factors if the geometry is shared."""
    np.testing.assert_array_equal(found_masks.tucker_ranks, start_masks.tucker_ranks)
    np.testing.assert_array_equal(found_masks.tt_ranks, start_masks.tt_ranks)
    np.testing.assert_array_equal(found_masks.tt_edge_mask[[0, -1]], start_masks.tt_edge_mask[[0, -1]])
    if GEOMETRIES[name][2]:
        assert_close(cores_of(found, found_masks)[0], cores_of(found, found_masks)[2])


# --------------------------------------------------------------------------------------------------
# Newton
# --------------------------------------------------------------------------------------------------
class TestNewtonCG(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_one_step_is_the_dense_newton_step(self):
        """One iteration, its linear system solved tightly, moves the point by ``-H^{-1} g``, with ``H`` the Gauss-Newton or the exact Hessian."""
        cases = [('manifold', 'probe', 10, 0.1), ('shared manifold', 'entries', 40, 0.0), ('two modes', 'apply', 28, 0.0), ('corewise', 'apply', 45, 0.0),
                 ('shared corewise', 'probe', 10, 0.0)]
        for name, kind, count, strength in cases:
            geometry, _, sharing, manifold = GEOMETRIES[name]
            x, masks, batch, A, y = near_critical(self.rng, name, kind, count, strength, left_out_there=0.4 if manifold else 20.0, gradient=3e-3)
            cores = cores_of(x, masks)
            if not manifold:                # the exact Hessian in the cores is singular at a critical point; with this strength it is positive definite
                strength = 2.0 * np.linalg.norm(dense_model(cores, A, y, sharing, manifold).exact, 2)
            model = dense_model(cores, A, y, sharing, manifold, strength)
            steps = {hessian: -np.linalg.solve(H, model.gradient) for hessian, H in (('gauss_newton', model.gauss_newton), ('exact', model.exact))}
            self.assertGreater(np.linalg.eigvalsh(model.exact)[0], 0.0)
            # On the manifold the retraction adds O(|p|^3) to the tangent part: |p| is small enough for that, and the gradient large enough for its term in the
            # exact Hessian, which is zero at a critical point, to show.
            rtol = 1e-3 if manifold else 1e-6
            self.assertGreater(np.linalg.norm(steps['exact'] - steps['gauss_newton']), 10 * rtol * np.linalg.norm(steps['exact']))
            for hessian, p in steps.items():
                with self.subTest(name, hessian=hessian):
                    (new, new_masks), _ = optimizers.newton_cg(geometry, batch, (x, masks), optimizers.IdentityRegularizer(strength), hessian=hessian, max_newton=1,
                                                               g0norm_cg=1e9 * np.linalg.norm(model.gradient), cg_forcing_power=1.0, tr_radius0=1e6,
                                                               step_control='trust_region')
                    new_cores = cores_of(new, new_masks)
                    assert_close(step_taken(model, cores, new_cores, manifold), p, rtol=rtol)
                    if manifold:                                                   # outside the tangent space the retraction adds O(|p|^2)
                        assert_close(tensor(new_cores) - tensor(cores), model.basis @ p, rtol=0.05)

    def test_singular_gauss_newton(self):
        """In the cores the Gauss-Newton Hessian is singular, since many cores have one tensor. The step is the shortest solution of its system."""
        for name in ('corewise', 'three alike'):
            with self.subTest(name):
                geometry, _, sharing, _ = GEOMETRIES[name]
                x, masks, batch, A, y = near_critical(self.rng, name, 'apply', 45)
                model = dense_model(cores_of(x, masks), A, y, sharing, manifold=False)
                (new, new_masks), _ = optimizers.newton_cg(geometry, batch, (x, masks), max_newton=1, cg_forcing_power=1.0,
                                                           g0norm_cg=1e9 * np.linalg.norm(model.gradient))
                p = -np.linalg.pinv(model.gauss_newton, rcond=1e-10, hermitian=True) @ model.gradient
                assert_close(step_taken(model, cores_of(x, masks), cores_of(new, new_masks), manifold=False), p, rtol=1e-5)

    def test_one_mode(self):
        """The tensors of one mode are all the vectors, with nothing curved: one step gives the least-squares solution, with either Hessian."""
        x, masks = ref.random_t3(self.rng, (5,), tucker_ranks=(1,), tt_ranks=(1, 1), **WIDTHS)
        sample = ref.random_vectors(self.rng, (5,), x.N, (12,))
        A, y = sample.array[0][:, :5], self.rng.standard_normal(12)
        g = A.T @ (A @ tensor(cores_of(x, masks)) - y)
        for hessian in ('gauss_newton', 'exact'):
            with self.subTest(hessian):
                found, _ = optimizers.newton_cg(ut3.MANIFOLD, ApplyBatch((), sample, y), (x, masks), hessian=hessian, max_newton=1, cg_forcing_power=1.0,
                                                step_control='trust_region', tr_radius0=1e6, g0norm_cg=1e9 * np.linalg.norm(g))
                assert_close(tensor(cores_of(*found)), np.linalg.lstsq(A, y, rcond=None)[0], rtol=1e-7)          # the tolerance of the linear system

    def test_a_radius_that_binds(self):
        """With a trust region smaller than the Newton step, the step has the length of its radius."""
        x, masks, batch, A, y = near_critical(self.rng, 'manifold', 'apply', 45, gradient=1e-2)
        cores = cores_of(x, masks)
        model = dense_model(cores, A, y)
        for hessian, H in (('gauss_newton', model.gauss_newton), ('exact', model.exact)):
            with self.subTest(hessian):
                radius = 0.1 * np.linalg.norm(np.linalg.solve(H, model.gradient))
                x_new, _ = optimizers.newton_cg(ut3.MANIFOLD, batch, (x, masks), hessian=hessian, max_newton=1, step_control='trust_region', tr_radius0=radius)
                step = step_taken(model, cores, cores_of(*x_new))
                assert_close(np.linalg.norm(step), radius, rtol=1e-3)               # the retraction again
                self.assertLess(model.gradient @ step, 0.0)

    def test_the_rate_near_a_minimizer(self):
        """The data are not of the ranks fitted, so Gauss-Newton leaves something out at the minimizer. The exact Hessian converges with
        order 1.5, the one that the default tolerance of the linear systems gives (Dembo, Eisenstat and Steihaug 1982). Gauss-Newton gains the factor of what it
        leaves out at each step. ``test_backend_fits.py`` has the same with shared factors, and order 2."""
        x, masks, batch, A, y = near_critical(self.rng, 'manifold', 'probe', 10, gradient=0.02)
        reference = np.linalg.norm(A.T @ y)                                          # of the stop and of the tolerances: the gradient at zero, in the entries of X
        (found, found_masks), stats = optimizers.newton_cg(ut3.MANIFOLD, batch, (x, masks), hessian='exact', g0norm_newton=reference)
        self.assertEqual(stats['stop_reason'], 'gradient')
        cores = cores_of(found, found_masks)
        self.assertGreater(np.linalg.norm(tensor(cores) - tensor(cores_of(x, masks))), 1e-3 * np.linalg.norm(tensor(cores)))

        minimizer = dense_model(cores, A, y)
        self.assertGreater(np.linalg.eigvalsh(minimizer.exact)[0], 0.0)
        self.assertLess(np.linalg.cond(minimizer.exact), 1e3)
        factor = left_out(minimizer)
        self.assertTrue(0.2 < factor < 0.6, factor)

        nearby = [core + 5e-3 * np.abs(core).mean() * self.rng.standard_normal(core.shape) for core in found.supercores]
        start = ut3.UT3Supercores(*nearby, found.shape), found_masks                 # its padding is noise too

        def gradients(**options):                                                    # at each iterate, over the reference
            iterates = []
            optimizers.newton_cg(ut3.MANIFOLD, batch, start, g0norm_newton=reference, callback=lambda info: iterates.append(info.x_cores), **options)
            points = [(ut3.UT3Supercores(*c, x.shape), ut3.UT3Masks(*m)) for c, m in iterates]
            return np.array([gradient_norm('manifold', *point, A, y) for point in points]) / reference

        with self.subTest('exact'):
            g = gradients(hessian='exact', tr_radius0=np.linalg.norm(tensor(cores)))
            self.assertLess(g[0], 0.1)
            self.assertGreaterEqual(len(g), 4)
            self.assertGreater(np.min(np.log(g[1:]) / np.log(g[:-1])), 1.4)                        # g_{k+1} <= g_k^1.4: order 1.5, with room
        with self.subTest('gauss_newton'):
            g = gradients(max_newton=6, cg_forcing_power=1.0, gtol_rel=0.0)
            self.assertEqual(len(g), 6)
            rate = (g[-1] / g[2]) ** (1 / 3)
            self.assertTrue(0.5 * factor < rate < 1.2 * factor, (rate, factor))
            self.assertLess(np.max(np.log(g[2:]) / np.log(g[1:-1])), 1.3)                          # the test above tells the two apart

    def test_finds_a_low_rank_tensor(self):
        """From far, with exact data of a tensor of the ranks of the start: the tensor is found, and the gradient there, from dense tensors, is what the stop
        says. The factors of a start for a shared geometry differ."""
        cases = [('manifold', 'apply', 50), ('shared manifold', 'probe', 10), ('corewise', 'jet', 30), ('shared corewise', 'entries', 44)]
        for name, kind, count in cases:
            with self.subTest(name):
                geometry, _, sharing, _ = GEOMETRIES[name]
                x, masks, batch, A, y, X = fit_from_far(self.rng, name, kind, count)
                if sharing:
                    self.assertGreater(np.abs(cores_of(x, masks)[0] - cores_of(x, masks)[2]).max(), 1e-3)
                (found, found_masks), stats = optimizers.newton_cg(geometry, batch, (x, masks), max_newton=100, gtol_rel=1e-6, g0_reference='warm_start')
                self.assertEqual(stats['stop_reason'], 'gradient')
                assert_close(tensor(cores_of(found, found_masks)), X, rtol=1e-3)               # the stop is on the gradient: digits are lost to the conditioning
                self.assertLessEqual(gradient_norm(name, found, found_masks, A, y), 1.01e-6 * gradient_norm(name, x, masks, A, y))
                assert_result(name, masks, found, found_masks)

    def test_starts_where_a_singular_value_is_zero(self):
        """From the zero tensor, and from a tensor of lower ranks with zeros at the slots that are new, the target is found."""
        for name, hessian, old_rank in (('shared manifold', 'gauss_newton', 0), ('manifold', 'exact', 1)):
            with self.subTest(name, hessian=hessian):
                x, masks, batch, A, y, X = fit_from_far(self.rng, name, 'probe', 12, N=9)
                zeros = ref.real_slots(x.shape, x.N, masks)
                if old_rank == 1:                                                         # zero at the second real slot of each edge only
                    slot = lambda edge: np.flatnonzero(edge)[1]
                    zeros = [np.zeros_like(entries) for entries in zeros]
                    for i in range(3):
                        zeros[0][i, slot(masks.tucker_edge_mask[i])] = zeros[1][i, :, slot(masks.tucker_edge_mask[i])] = True
                    for i in (1, 2):
                        zeros[1][i - 1, :, :, slot(masks.tt_edge_mask[i])] = zeros[1][i, slot(masks.tt_edge_mask[i])] = True
                start = ut3.UT3Supercores(*(np.where(zero, 0.0, S) for zero, S in zip(zeros, x.supercores)), x.shape)
                self.assertEqual(np.linalg.matrix_rank(tensor(cores_of(start, masks)).reshape(x.shape[0], -1)), old_rank)
                (found, found_masks), stats = optimizers.newton_cg(GEOMETRIES[name][0], batch, (start, masks), hessian=hessian, max_newton=100, gtol_rel=1e-6)
                self.assertEqual(stats['stop_reason'], 'gradient')
                assert_close(tensor(cores_of(found, found_masks)), X, rtol=1e-3)
                assert_result(name, masks, found, found_masks)

    def test_start_of_ranks_that_are_not_minimal(self):
        """A bond of rank 2 allows the first and the last Tucker rank to be 2 at most. On the manifold a start of ranks 3 and 4 there is reduced, and the fit finds
        the target; on the corewise geometry it keeps them. The Tucker cores are stored at a width ``n`` above the stored mode size ``N``, and both fits return
        the widths of their start."""
        cases = [('manifold', (3, 2, 4), [2, 2, 2], dict(max_newton=100, gtol_rel=1e-6)), ('corewise', (3, 2, 4), [3, 2, 4], dict(max_newton=1)),
                 ('manifold', (4, 2, 6), [2, 2, 2], dict(max_newton=100, gtol_rel=1e-6)), ('corewise', (4, 2, 6), [4, 2, 6], dict(max_newton=1))]
        for name, start_ranks, ranks, options in cases:                                  # the last two: above the sizes of modes 0 and 2, which are 3 and 5
            with self.subTest(name, start_ranks=start_ranks):
                x, masks, batch, A, y, X = fit_from_far(self.rng, name, 'probe', 12, tucker_ranks=start_ranks, n=8)
                (found, found_masks), _ = optimizers.newton_cg(GEOMETRIES[name][0], batch, (x, masks), **options)
                self.assertEqual((list(found_masks.tucker_ranks), list(found_masks.tt_ranks)), (ranks, [1, 2, 2, 1]))
                self.assertEqual((found.N, found.n, found.r), (x.N, x.n, x.r))
                if name == 'manifold':
                    assert_close(tensor(cores_of(found, found_masks)), X, rtol=1e-3)

    def test_regularizer(self):
        """The result is a critical point of the misfit plus ``strength/2 |X|^2``, smaller than the tensor that the data are of."""
        x, masks, batch, A, y, X = fit_from_far(self.rng, 'manifold', 'apply', 50)
        strength = 0.01 * np.linalg.norm(A, 2) ** 2
        (found, found_masks), stats = optimizers.newton_cg(ut3.MANIFOLD, batch, (x, masks), optimizers.IdentityRegularizer(strength), hessian='exact',
                                                           max_newton=100, g0_reference='warm_start')
        self.assertEqual(stats['stop_reason'], 'gradient')
        self.assertLessEqual(gradient_norm('manifold', found, found_masks, A, y, strength), 1.01e-8 * gradient_norm('manifold', x, masks, A, y, strength))
        self.assertLess(np.linalg.norm(tensor(cores_of(found, found_masks))), 0.999 * np.linalg.norm(X))

    def test_history(self):
        """Each row describes the point before its step: the objective and its two parts, the norm of the gradient, and the length of the step over that of
        the point, all as they are from dense tensors."""
        for name in ('manifold', 'corewise'):
            _, _, sharing, manifold = GEOMETRIES[name]
            size = lambda cores: np.linalg.norm(tensor(cores) if manifold else vec(cores))
            strength = 0.1
            x, masks, batch, A, y = near_critical(self.rng, name, 'apply', 45, strength if manifold else 0.0)
            points = []
            last, stats = optimizers.newton_cg(GEOMETRIES[name][0], batch, (x, masks), optimizers.IdentityRegularizer(strength), max_newton=3, gtol_rel=0.0,
                                               callback=lambda info: points.append(info.x_cores))
            points = [cores_of(ut3.UT3Supercores(*c, x.shape), ut3.UT3Masks(*m)) for c, m in points] + [cores_of(*last)]
            self.assertEqual([row['iteration'] for row in stats['history']], [0, 1, 2])
            for k, (row, cores, new_cores) in enumerate(zip(stats['history'], points[:-1], points[1:])):
                with self.subTest(name, row=k):
                    misfit = [0.5 * np.sum((A @ tensor(c) - y) ** 2) for c in (cores, new_cores)]
                    rho = [0.5 * strength * size(c) ** 2 for c in (cores, new_cores)]
                    assert_close(row['misfit'], misfit[0])
                    assert_close(row['regularization'], rho[0])
                    assert_close([row['objective'], stats['losses'][k]], [misfit[0] + rho[0]] * 2)
                    assert_close(row['delta_f'], misfit[1] + rho[1] - misfit[0] - rho[0], scale=misfit[0])
                    model = dense_model(cores, A, y, sharing, manifold, strength, second_order=False)
                    assert_close(row['gnorm'], np.linalg.norm(model.gradient), scale=stats['history'][0]['gnorm'], rtol=1e-6)
                    step = np.linalg.norm(step_taken(model, cores, new_cores, manifold))
                    assert_close(row['step_rel'], step / size(cores), rtol=1e-3 if manifold else 1e-7)       # on the manifold the step is short: see near_critical

    def test_switch(self):
        """``hessian='switch'`` begins with Gauss-Newton. With ``switch_k=1`` it goes over to the exact Hessian for good after the first step whose change of the
        objective the exact model predicts better by the factor ``switch_tau``, and ``switch_cg_forcing_power`` is the forcing from there on."""
        x, masks, batch, A, y = near_critical(self.rng, 'manifold', 'probe', 10, gradient=0.05)
        reference = np.linalg.norm(A.T @ y)
        found, stats = optimizers.newton_cg(ut3.MANIFOLD, batch, (x, masks), hessian='switch', switch_k=1, switch_tau=0.01, switch_track='all',
                                            switch_cg_forcing_power=0.7, g0norm_newton=reference)
        self.assertEqual((stats['stop_reason'], stats['switch_track']), ('gradient', 'all'))
        k, rows = stats['switched_at'], stats['history']
        self.assertTrue(0 < k < len(rows))
        self.assertEqual([row['hessian'] for row in rows], ['gauss_newton'] * k + ['exact'] * (len(rows) - k))
        self.assertEqual([row['switch_e_n'] < 0.01 * row['switch_e_gn'] for row in rows[:k]], [False] * (k - 1) + [True])
        for i, row in enumerate(rows[:-1]):                                          # the last row is the point found, with no step
            assert_close(row['forcing_eta'], min(0.5, (row['gnorm'] / reference) ** (0.5 if i < k else 0.7)))
        self.assertLess(gradient_norm('manifold', *found, A, y), 1.01e-8 * reference)

    def test_start_base_point(self):
        """A point of lower ranks, continued at the ranks of the target from the frame that ``augmented_start`` gives it. The first gradient is the part of
        the gradient in the entries of ``X`` that lies in the tangent space of that frame, and the fit finds the target."""
        _, _, batch, A, y, X = fit_from_far(self.rng, 'manifold', 'probe', 12)
        old, old_masks = random_start(self.rng, 'manifold', (1, 1, 1), (1, 1, 1, 1))
        start, _, _ = augmented_start(ut3.MANIFOLD, batch, (old, old_masks), (2, 3, 2), (1, 2, 2, 1))
        x0 = ut3.base_point_to_ut3(*start)
        assert_close(tensor(cores_of(*x0)), tensor(cores_of(old, old_masks)))

        found, stats = optimizers.newton_cg(ut3.MANIFOLD, batch, x0, start_base_point=start, max_newton=100, gtol_rel=1e-6)
        w = A.T @ (A @ tensor(cores_of(old, old_masks)) - y)
        g = norm_at_frame(self.rng, w, start[0].frame, start[1])
        assert_close(stats['history'][0]['gnorm'], g)
        p, masks = ut3.MANIFOLD.base_point(*x0)                                       # another frame at this point: another gradient
        self.assertGreater(abs(norm_at_frame(self.rng, w, p.frame, masks) - g), 1e-7 * g)
        assert_close(tensor(cores_of(*found)), X, rtol=1e-3)
        np.testing.assert_array_equal(found[1].tt_edge_mask[[0, -1]], old_masks.tt_edge_mask[[0, -1]])

        with self.assertRaisesRegex(ValueError, 'start_base_point'):                 # a base point of another tensor
            optimizers.newton_cg(ut3.MANIFOLD, batch, (2.0 * x0[0], x0[1]), start_base_point=start)
        with self.assertRaisesRegex(ValueError, 'start_base_point'):
            optimizers.newton_cg(ut3.COREWISE, batch, x0, start_base_point=start)

    def test_options(self):
        """These options reach the solver. What they do is tested in ``test_backend_fits.py``."""
        x, masks, batch, A, y = near_critical(self.rng, 'manifold', 'probe', 10)
        model = dense_model(cores_of(x, masks), A, y)
        g = np.linalg.norm(model.gradient)

        def run(**options):
            found, stats = optimizers.newton_cg(ut3.MANIFOLD, batch, (x, masks), max_newton=1, **options)
            return step_taken(model, cores_of(x, masks), cores_of(*found)), stats
        assert_close(run(cg_maxiter=1)[0], cauchy_step(model), rtol=1e-3)
        assert_close(run(g0_reference='warm_start')[1]['history'][0]['g0norm'], g)
        assert_close(run(g0norm_newton=3.0 * g)[1]['history'][0]['g0norm'], 3.0 * g)
        self.assertEqual(run(g0norm_newton=3.0 * g, gtol_rel=0.5)[1]['stop_reason'], 'gradient')
        self.assertEqual(run(c_armijo=1e12)[1]['stop_reason'], 'line_search')
        self.assertEqual(run(c_armijo=1e12, on_line_search_failure='accept')[1]['stop_reason'], 'max_newton')

    def test_no_masks(self):
        """``None`` for the masks says that every slot is real."""
        x, _ = ref.random_t3(self.rng, (3, 4, 5), n=2, r=1, N=5, tucker_ranks=(2, 2, 2), tt_ranks=(1, 1, 1, 1))
        every = ut3.UT3Masks(np.ones((3, 2), dtype=bool), np.ones((4, 1), dtype=bool))
        cores = cores_of(x, every)
        sample, A = random_sample(self.rng, 'apply', x.shape, x.N, 40)
        y = A @ tensor(cores) + 1e-2 * self.rng.standard_normal(40)
        model = dense_model(cores, A, y, manifold=False)
        (new, new_masks), _ = optimizers.newton_cg(ut3.COREWISE, ApplyBatch((), sample, y), (x, None), max_newton=1, cg_maxiter=1)
        self.assertTrue(new_masks.tucker_edge_mask.all() and new_masks.tt_edge_mask.all())
        assert_close(step_taken(model, cores, cores_of(new, new_masks), manifold=False), cauchy_step(model), rtol=1e-6)

    def test_what_is_printed(self):
        """``verbose=True`` prints each iteration, and records for each mode the error of the data relative to them, of the batch and of ``val_batch``;
        ``error_table=False`` leaves the table of these out of what is printed.
        ``timing=True`` adds a record of the times for each iteration."""
        x, masks, batch, A, y = near_critical(self.rng, 'manifold', 'probe', 10)
        sample, A_val = random_sample(self.rng, 'probe', x.shape, x.N, 4)
        y_val = self.rng.standard_normal(len(A_val))
        val_batch = packed_batch(self.rng, 'probe', sample, y_val, x.shape, x.N)

        def run(**options):                                                          # the statistics, and the number of lines printed
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                _, stats = optimizers.newton_cg(ut3.MANIFOLD, batch, (x, masks), max_newton=2, val_batch=val_batch, timing=True, **options)
            return stats, len(printed.getvalue().splitlines())
        stats, lines = run(verbose=True)
        self.assertTrue(2 <= run(verbose=True, error_table=False)[1] < lines)
        self.assertEqual(run()[1], 0)
        self.assertEqual((len(stats['history']), len(stats['timing']['rows'])), (2, 2))
        for key, matrix, data, count in (('train_err', A, y, 10), ('val_err', A_val, y_val, 4)):
            residual = matrix @ tensor(cores_of(x, masks)) - data
            of_mode = lambda values: np.array([np.linalg.norm(part) for part in np.split(values, np.cumsum(np.multiply(count, x.shape))[:-1])])
            assert_close(stats['diagnostics'][0][key], of_mode(residual) / of_mode(data))

    def test_curvature_damping_is_refused(self):
        """The damping is a number that is not negative, and is for the exact Hessian on a manifold: elsewhere it would do nothing."""
        x, masks, batch, *_ = near_critical(self.rng, 'manifold', 'apply', 45)
        for geometry, options in ((ut3.MANIFOLD, dict(hessian='exact', curvature_damping=-1e-6)), (ut3.MANIFOLD, dict(curvature_damping=1e-6)),
                                  (ut3.COREWISE, dict(hessian='exact', curvature_damping=1e-6))):
            with self.subTest(repr(geometry), **options), self.assertRaisesRegex(ValueError, 'curvature_damping'):
                optimizers.newton_cg(geometry, batch, (x, masks), **options)


# --------------------------------------------------------------------------------------------------
# The methods of first order. test_backend_fits.py has the definition of one step of each
# --------------------------------------------------------------------------------------------------
def misfit(x, masks, A, y):
    return 0.5 * np.sum((A @ tensor(cores_of(x, masks)) - y) ** 2)


class TestGradientDescent(unittest.TestCase):
    def test_misfit_falls(self):
        """From far, 10 steps bring the misfit below a third."""
        rng = np.random.default_rng(1)
        for name, start in (('shared manifold', dict()), ('corewise', dict()), ('corewise', dict(tucker_ranks=(4, 2, 4)))):      # 4 > 3, the size of mode 0
            with self.subTest(name, **start):
                x, masks, batch, A, y, _ = fit_from_far(rng, name, 'apply', 45, **start)
                found, stats = optimizers.gradient_descent(GEOMETRIES[name][0], batch, (x, masks), n_iter=10)
                assert_result(name, masks, *found)
                cores = cores_of(x, masks)
                if name == 'shared manifold':                          # the start is the point whose factors are the means of those given
                    cores[0] = cores[2] = (cores[0] + cores[2]) / 2
                assert_close(stats['losses'][0], 0.5 * np.sum((A @ tensor(cores) - y) ** 2))
                self.assertLess(misfit(*found, A, y), misfit(x, masks, A, y) / 3)

    def test_options(self):
        """Each option reaches the solver: the step with a regularizer, and the reference of the stop."""
        x, masks, batch, A, y = near_critical(np.random.default_rng(7), 'corewise', 'apply', 45)
        cores = cores_of(x, masks)
        model = dense_model(cores, A, y, manifold=False, strength=0.5)
        run = lambda **options: optimizers.gradient_descent(ut3.COREWISE, batch, (x, masks), optimizers.IdentityRegularizer(0.5), **options)
        assert_close(step_taken(model, cores, cores_of(*run(n_iter=1)[0]), manifold=False), cauchy_step(model), rtol=1e-6)
        g = float(np.linalg.norm(model.gradient))
        self.assertEqual(run(n_iter=3, g0norm=2.0 * g, gtol_rel=0.6)[1]['n_iter'], 1)              # the start is good enough
        with self.assertRaisesRegex(ValueError, 'g0_reference'):                                   # at zero cores every gradient is zero
            run(n_iter=1, g0_reference='zero')


def one_step_on_a_draw(optimizer, **options):
    """One step of a stochastic method on the corewise geometry, on samples 5, ..., 24 at the scale 2, with a regularizer, which is not scaled. Returns the step
    of each core entry and the dense model of that objective."""
    x, masks, batch, A, y = near_critical(np.random.default_rng(8), 'corewise', 'apply', 45)
    samples = np.arange(5, 25)
    found, _ = optimizer(ut3.COREWISE, batch, (x, masks), np.random.default_rng(0), 45, optimizers.IdentityRegularizer(3.0),
                         draw=lambda rng: (batch.take(samples), 2.0), max_iter=1, **options)
    model = dense_model(cores_of(x, masks), 2.0 ** 0.5 * A[samples], 2.0 ** 0.5 * y[samples], manifold=False, strength=3.0)
    return step_taken(model, cores_of(x, masks), cores_of(*found), manifold=False), model


class TestMCSGD(unittest.TestCase):
    def test_one_step(self):
        """The Cauchy step of the objective on the samples drawn."""
        step, model = one_step_on_a_draw(optimizers.mc_sgd)
        assert_close(step, cauchy_step(model), rtol=1e-6)

    def test_misfit_falls(self):
        """From far, 25 steps on 20 of 45 samples bring the misfit below a third."""
        rng = np.random.default_rng(2)
        for name, start in (('manifold', dict()), ('corewise', dict(tucker_ranks=(4, 2, 4)))):       # 4 > 3, the size of mode 0
            with self.subTest(name, **start):
                x, masks, batch, A, y, _ = fit_from_far(rng, name, 'apply', 45, **start)
                found, _ = optimizers.mc_sgd(GEOMETRIES[name][0], batch, (x, masks), rng, 20, max_iter=25)
                assert_result(name, masks, *found)
                self.assertLess(misfit(*found, A, y), misfit(x, masks, A, y) / 3)


class TestAdam(unittest.TestCase):
    def test_one_step(self):
        """The first step moves each entry of the cores by ``lr g / (|g| + eps)``, with ``g`` its gradient on the samples drawn."""
        step, model = one_step_on_a_draw(optimizers.adam, lr=0.03, eps=0.1)
        assert_close(step, -0.03 * model.gradient / (np.abs(model.gradient) + 0.1), rtol=1e-6)

    def test_misfit_falls(self):
        """From far, 60 steps on 15 of 45 samples bring the misfit below a third."""
        rng = np.random.default_rng(3)
        for start in (dict(), dict(tucker_ranks=(5, 3, 5), n=6)):                    # the second: above the size of modes 0 and 2, which is 4
            with self.subTest(**start):
                x, masks, batch, A, y, _ = fit_from_far(rng, 'shared corewise', 'apply', 45, **start)
                found, _ = optimizers.adam(GEOMETRIES['shared corewise'][0], batch, (x, masks), rng, 15, lr=0.03, max_iter=60)
                assert_result('shared corewise', masks, *found)
                self.assertLess(misfit(*found, A, y), misfit(x, masks, A, y) / 3)

    def test_warns_on_a_manifold_geometry(self):
        """Adam's averages are of the entries of the coordinates, which have no meaning on the manifold: it runs there with a warning."""
        rng = np.random.default_rng(4)
        x, masks, batch, *_ = fit_from_far(rng, 'manifold', 'apply', 45)
        with self.assertWarns(RuntimeWarning):
            optimizers.adam(ut3.MANIFOLD, batch, (x, masks), rng, 15, max_iter=1)


def a_fit_with_two_imports(ww, y, shape):
    import t3toolbox as t3t
    import t3toolbox.uniform as ut3
    batch = t3t.ApplyBatch((), ww, y).pack()
    start = ut3.randn(shape, (2, 3, 2), (1, 2, 2, 1))
    found, stats = t3t.newton_cg(ut3.MANIFOLD, batch, start, max_newton=5)
    return start, found, t3t.local_model(ut3.MANIFOLD, batch, found)


class TestTheNamesNeeded(unittest.TestCase):
    def test_two_imports(self):
        """A fit, and the model at its result, are written with ``import t3toolbox`` and ``import t3toolbox.uniform`` alone."""
        self.assertNotIn('backend', inspect.getsource(a_fit_with_two_imports))
        rng = np.random.default_rng(10)
        np.random.seed(10)                                                           # randn draws from it
        shape = (3, 4, 5)
        ww = [rng.standard_normal((45, N)) for N in shape]
        A = products(*ww)
        y = A @ tensor(cores_of(*random_start(rng, 'manifold')))
        start, (x, masks), model = a_fit_with_two_imports(ww, y, shape)
        self.assertEqual((type(x), type(masks)), (ut3.UT3Supercores, ut3.UT3Masks))
        self.assertLess(misfit(x, masks, A, y), misfit(*start, A, y))
        assert_close(model.objective_value, misfit(x, masks, A, y))


class TestWhatIsRefused(unittest.TestCase):
    OPTIMIZERS = {
        'newton_cg':         lambda *args: optimizers.newton_cg(*args, max_newton=1),
        'gradient_descent':  lambda *args: optimizers.gradient_descent(*args, n_iter=1),
        'mc_sgd':            lambda *args: optimizers.mc_sgd(*args, np.random.default_rng(0), 5, max_iter=1),
        'adam':              lambda *args: optimizers.adam(*args, np.random.default_rng(0), 5, max_iter=1),
    }

    def test_refused(self):
        """Each optimizer refuses a point with a wide leg or a stack, which are limitations, and a batch that is not in the form of the point."""
        rng = np.random.default_rng(5)
        shape = (3, 4, 5)
        start = lambda **options: ref.random_t3(rng, shape, tucker_ranks=(2, 3, 2), **{**WIDTHS, **options})
        x, masks = start(tt_ranks=(1, 2, 2, 1))
        ww = [rng.standard_normal((20, N)) for N in shape]
        ragged = ApplyBatch((), ww, rng.standard_normal(20))
        batch = ragged.pack(x.N)
        cases = {
            'a wide left leg':      (batch, start(tt_ranks=(2, 2, 2, 1)), ValueError),
            'a wide right leg':     (batch, start(tt_ranks=(1, 2, 2, 2)), ValueError),
            'a stack':              (batch, start(tt_ranks=(1, 2, 2, 1), stack=(2,)), ValueError),
            'a ragged batch':       (ragged, (x, masks), TypeError),
            'packed to another N':  (ragged.pack(x.N + 1), (x, masks), ValueError),
            'other mode sizes':     (ApplyBatch((), ww[::-1], ragged.y).pack(x.N), (x, masks), ValueError),
        }
        for who, optimizer in self.OPTIMIZERS.items():
            optimizer(ut3.COREWISE, batch, (x, masks))
            for case, (given, point, error) in cases.items():
                with self.subTest(who, case=case), self.assertRaises(error):
                    optimizer(ut3.COREWISE, given, point)

    def test_draws(self):
        """A user's draw returns a batch of the kind of the full one, and the scale of its estimate."""
        rng = np.random.default_rng(6)
        x, masks, batch, *_ = fit_from_far(rng, 'corewise', 'apply', 45)
        jets = ApplyBatch((1,), random_sample(rng, 'jet', x.shape, x.N, 45)[0], np.zeros((2, 45)))
        entries = EntriesBatch(random_sample(rng, 'entries', x.shape, x.N, 45)[0], batch.y)
        for who in ('mc_sgd', 'adam'):
            optimizer = getattr(optimizers, who)
            for case, draw, error in (('no scale', lambda rng: batch, TypeError), ('another kind', lambda rng: (entries, 1.0), ValueError),
                                      ('another order', lambda rng: (jets, 1.0), ValueError)):
                with self.subTest(who, case=case), self.assertRaises(error):
                    optimizer(ut3.COREWISE, batch, (x, masks), rng, 5, draw=draw, max_iter=1)


if __name__ == '__main__':
    unittest.main()
