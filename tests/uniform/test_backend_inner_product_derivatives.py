# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's gradient and Hessian of the inner product with a fixed uniform T3, as a function of the cores.

These functions take ``(tucker_supercore, tt_supercore)`` and the mode sizes ``shape``, and no masks: every rank slot is real, and only what lies past a
mode size is padding. Let ``z`` be fixed, let ``T(theta)`` be the tensor with the cores ``theta = (B, G)``, and write ``ab`` and ``pq`` for the slots
of the two boundary legs of ``z`` and of ``theta``. With a matrix ``L`` between the left legs and ``R`` between the right ones,

    phi(theta) = sum_abpq L_ap R_bq <z_ab, T(theta)_pq>.

- The transpose is the gradient ``g`` of ``phi``: ``<g, w> = D phi [w]`` for every vector ``w`` of the core space.
- The Hessian applied to a direction ``v`` is ``h`` with ``<h, w> = D^2 phi [v, w]`` for every ``w``.

``T`` is linear in each of its ``2d`` cores, so its derivatives are finite sums of tensors, and the expected values are exact. Each claim is checked for
one random ``w`` at each element of the stack, which shows it with probability one.
"""
import copy
import itertools
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ut3_linalg import (ut3_inner_product_corewise_hessian, ut3_inner_product_corewise_hessian_from_sweep,
                                                  ut3_inner_product_corewise_transpose, ut3_precompute_inner_product_sweep)

LEGS = {                                    # z and theta, for the tests of the boundary arguments
    'z wider':       dict(),
    'one width':     dict(rZ=5),
    'one mode':      dict(shape=(4,)),
    'one slot each': dict(rZ=1, r=1),
}

INPUTS = {                                  # z and theta with their stack C, and the stack K of directions
    'no stack':                    (dict(), ()),
    'two axes of directions':      (dict(), (3, 2)),
    'two axes of T3s':             (dict(stack=(2, 3)), ()),
    'both stacks':                 (dict(stack=(2,)), (3,)),
    'no directions':               (dict(), (0,)),
    'one mode':                    (dict(shape=(4,), stack=(2,)), (3,)),
    'two modes':                   (dict(shape=(4, 5)), ()),
    'four modes':                  (dict(shape=(4, 3, 5, 2)), ()),
    'z wider, then narrower':      (dict(nZ=5, rZ=4), ()),
    'more slots than the modes':   (dict(shape=(3, 2, 4), n=7), ()),
    'a mode as wide as the store': (dict(shape=(6, 5, 4), N=6), ()),
}


def random_pair(rng, nZ=3, rZ=6, **options):
    """``z``, of widths ``nZ`` and ``rZ``, and ``theta``, of widths ``n = 4`` and ``r = 5`` or as given, with one shape and one stack. Every rank slot is
    real, and what is past the mode sizes is as large as the rest."""
    theta, _ = ref.random_t3(rng, junk=1.0, tt_ranks=1, **options)              # the ranks are those of the masks, which are dropped
    z, _ = ref.random_t3(rng, shape=theta.shape, stack=theta.stack_shape, n=nZ, r=rZ, N=theta.N, junk=1.0, tt_ranks=1)
    return z, theta


def random_directions(rng, theta, K=()):
    """A stack ``K`` of vectors ``(dB, dG)`` of the core space at each element of ``theta``, as large past the mode sizes as within."""
    return tuple(rng.standard_normal(S.shape[:1] + K + S.shape[1:]) for S in theta.supercores)


def boundaries(rng, C, rZ, r):
    """Each form of the two boundary arguments, by name. ``'open'`` needs ``rZ = r``."""
    matrix = lambda *stack: rng.standard_normal(stack + (rZ, r))
    cases = {'left matrix': (matrix(), 'ones'), 'right matrix': ('ones', matrix()), 'a matrix for each element': (matrix(*C), matrix(*C))}
    if rZ == r:
        cases.update({'left open': ('open', 'ones'), 'right open': ('ones', 'open'), 'both open': ('open', 'open'),
                      'open and a matrix': ('open', matrix())})
    return cases


def between(boundary, c, rZ, r):
    """The matrix between the two legs at stack element ``c``."""
    if isinstance(boundary, str):
        return {'ones': np.ones((rZ, r)), 'open': np.eye(rZ, r)}[boundary]
    return boundary if boundary.ndim == 2 else boundary[c]


def modes_as_one(T):
    """``(left leg, modes, right leg)`` from ``(left leg, N_0, ..., N_{d-1}, right leg)``."""
    return T.reshape(T.shape[0], -1, T.shape[-1])


def cores_at(supercores, shape, s):
    """The ``2d`` cores at place ``s`` of the stack, within the mode sizes: the Tucker cores, then the TT cores."""
    tucker_cores, tt_cores = ref.real_blocks(ut3.UT3Supercores(*supercores, shape), None, s)
    return tucker_cores + tt_cores


def derivative_of_tensor(cores, *vectors):
    """``D T [w]`` or ``D^2 T [v, w]`` with both legs open: the sum of the tensors in which each vector has put its core in the place of another one."""
    d, total = len(cores) // 2, 0.0
    for places in itertools.permutations(range(2 * d), len(vectors)):
        moved = list(cores)
        for k, vector in zip(places, vectors):
            moved[k] = vector[k]
        total = total + ref.chain(moved[:d], moved[d:])
    return total


def assert_is_gradient(rng, g, z, theta, left, right, v=None):
    """``<g, w> = D phi [w]`` for a random ``w`` at each element of the stack ``C``; with ``v``, ``<g, w> = D^2 phi [v, w]`` at each of ``K + C``."""
    like = theta.supercores if v is None else v
    assert [A.shape for A in g] == [A.shape for A in like], [A.shape for A in g]
    stack, shape = like[0].shape[1:-2], theta.shape
    w = tuple(rng.standard_normal(A.shape) for A in like)
    actual, expected = np.zeros(stack), np.zeros(stack)
    for s in np.ndindex(*stack):
        c = s[len(s) - len(theta.stack_shape):]
        g_s, w_s = cores_at(g, shape, s), cores_at(w, shape, s)
        vectors = [w_s] if v is None else [cores_at(v, shape, s), w_s]
        dT = derivative_of_tensor(cores_at(theta.supercores, shape, c), *vectors)
        L, R = (between(b, c, z.r, theta.r) for b in (left, right))
        actual[s] = sum(np.sum(a * b) for a, b in zip(g_s, w_s))
        expected[s] = np.einsum('amb,ap,bq,pmq->', modes_as_one(ref.dense_element(z, None, c, 'open', 'open')), L, R, modes_as_one(dT))
    assert_close(actual, expected)


class TestUt3InnerProductCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """<g, w> = D phi [w]."""
        for name, (options, _) in INPUTS.items():
            with self.subTest(name):
                z, theta = random_pair(self.rng, **options)
                g = ut3_inner_product_corewise_transpose(z.supercores, theta.supercores, theta.shape)
                assert_is_gradient(self.rng, g, z, theta, 'ones', 'ones')

    def test_boundary_legs(self):
        """The same with each form of L and R: a matrix as given, 'ones' the matrix of ones, 'open' the identity."""
        for pair, options in LEGS.items():
            for C in [(), (2, 3)]:
                z, theta = random_pair(self.rng, **options, stack=C)
                for name, (left, right) in boundaries(self.rng, C, z.r, theta.r).items():
                    with self.subTest(name, legs=pair, C=C):
                        g = ut3_inner_product_corewise_transpose(z.supercores, theta.supercores, theta.shape, left, right)
                        assert_is_gradient(self.rng, g, z, theta, left, right)

    def test_a_core_of_zeros(self):
        """An element of the stack with a zero core, as masking an edge of rank zero leaves it, has the gradient of the definition."""
        z, theta = random_pair(self.rng, stack=(2,))
        theta.tt_supercore[1, 0] = 0.0
        g = ut3_inner_product_corewise_transpose(z.supercores, theta.supercores, theta.shape)
        assert_is_gradient(self.rng, g, z, theta, 'ones', 'ones')


class TestUt3PrecomputeInnerProductSweep(unittest.TestCase):
    def test_definition(self):
        """The five arrays, for mode i. zB: the two Tucker cores contracted over the mode. G2: zB on the TT core of z. ZL and ZR: all of phi that is to
        the left of mode i, and to its right. env: ZL and ZR on the TT core of z."""
        rng = np.random.default_rng(1)
        for C in [(), (2, 3)]:
            z, theta = random_pair(rng, stack=C)
            left, right = rng.standard_normal((6, 5)), rng.standard_normal(C + (6, 5))    # one matrix for all elements, and one for each
            sweep = ut3_precompute_inner_product_sweep(z.supercores, theta.supercores, theta.shape, left, right)
            for c in np.ndindex(*C):
                (Bz, Gz), (B, G) = (ref.real_blocks(x, None, c) for x in (z, theta))
                L, R = left, right[c]
                for i in range(3):
                    zB = Bz[i] @ B[i].T
                    ZL, ZR = L, R                                                       # at the ends of the chain
                    if i > 0:
                        ZL = np.einsum('amx,ap,pmy->xy', modes_as_one(ref.chain(Bz[:i], Gz[:i])), L, modes_as_one(ref.chain(B[:i], G[:i])))
                    if i < 2:
                        j = i + 1
                        ZR = np.einsum('xmb,bq,ymq->xy', modes_as_one(ref.chain(Bz[j:], Gz[j:])), R, modes_as_one(ref.chain(B[j:], G[j:])))
                    expected = (zB, np.einsum('azb,zn->anb', Gz[i], zB), ZL, ZR, np.einsum('xa,xzy,yb->azb', ZL, Gz[i], ZR))
                    for name, actual, part in zip(('zB', 'G2', 'ZL', 'ZR', 'env'), sweep, expected):
                        with self.subTest(name, mode=i, C=C, element=c):
                            assert_close(actual[(i,) + c], part)


class TestUt3InnerProductCorewiseHessianFromSweep(unittest.TestCase):
    def test_definition(self):
        """<h, w> = D^2 phi [v, w], with the legs closed as the sweep was told."""
        rng = np.random.default_rng(2)
        for name, (options, K) in INPUTS.items():
            z, theta = random_pair(rng, **options)
            v = random_directions(rng, theta, K)
            for legs in [(), (rng.standard_normal((z.r, theta.r)), rng.standard_normal(theta.stack_shape + (z.r, theta.r)))]:
                with self.subTest(name, matrices=bool(legs)):
                    sweep = ut3_precompute_inner_product_sweep(z.supercores, theta.supercores, theta.shape, *legs)
                    h = ut3_inner_product_corewise_hessian_from_sweep(z.supercores, theta.supercores, v, sweep, theta.shape)
                    assert_is_gradient(rng, h, z, theta, *(legs or ('ones', 'ones')), v=v)


class TestUt3InnerProductCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """<h, w> = D^2 phi [v, w], for each direction v of a stack K."""
        for name, (options, K) in INPUTS.items():
            with self.subTest(name):
                z, theta = random_pair(self.rng, **options)
                v = random_directions(self.rng, theta, K)
                h = ut3_inner_product_corewise_hessian(z.supercores, theta.supercores, v, theta.shape)
                assert_is_gradient(self.rng, h, z, theta, 'ones', 'ones', v)

    def test_boundary_legs(self):
        """The same with each form of L and R."""
        for pair, options in LEGS.items():
            for C, K in [((), ()), ((2,), (3,))]:
                z, theta = random_pair(self.rng, **options, stack=C)
                v = random_directions(self.rng, theta, K)
                for name, (left, right) in boundaries(self.rng, C, z.r, theta.r).items():
                    with self.subTest(name, legs=pair, C=C, K=K):
                        h = ut3_inner_product_corewise_hessian(z.supercores, theta.supercores, v, theta.shape, left, right)
                        assert_is_gradient(self.rng, h, z, theta, left, right, v)

    def test_a_core_of_zeros(self):
        """The same where one element of the stack has a zero core."""
        z, theta = random_pair(self.rng, stack=(2,))
        theta.tt_supercore[1, 0] = 0.0
        v = random_directions(self.rng, theta)
        h = ut3_inner_product_corewise_hessian(z.supercores, theta.supercores, v, theta.shape)
        assert_is_gradient(self.rng, h, z, theta, 'ones', 'ones', v)


class TestArgumentsAreLeftAsTheyWere(unittest.TestCase):
    def test_each_function(self):
        """No function writes into its arguments: a sweep serves many directions, and z, theta and the matrices are the caller's."""
        rng = np.random.default_rng(5)
        z, theta = random_pair(rng)
        zs, thetas, v = z.supercores, theta.supercores, random_directions(rng, theta)
        legs = rng.standard_normal((2, z.r, theta.r))
        sweep = ut3_precompute_inner_product_sweep(zs, thetas, theta.shape, *legs)
        for f, arguments in [(ut3_inner_product_corewise_transpose, (zs, thetas, theta.shape, *legs)),
                             (ut3_precompute_inner_product_sweep, (zs, thetas, theta.shape, *legs)),
                             (ut3_inner_product_corewise_hessian_from_sweep, (zs, thetas, v, sweep, theta.shape)),
                             (ut3_inner_product_corewise_hessian, (zs, thetas, v, theta.shape, *legs))]:
            with self.subTest(f.__name__):
                before = copy.deepcopy(arguments)
                f(*arguments)
                for was, now in zip(before, arguments):
                    for A, B in zip(was, now):
                        assert_close(B, A)


class TestRefusals(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_a_boundary_that_does_not_fit(self):
        """A matrix has the shape (rZ, r) or C + (rZ, r), and legs joined as 'open' have one width."""
        z, theta = random_pair(self.rng, stack=(2, 3))
        v = random_directions(self.rng, theta)
        for f, vectors in [(ut3_inner_product_corewise_transpose, ()), (ut3_precompute_inner_product_sweep, ()),
                           (ut3_inner_product_corewise_hessian, (v,))]:
            for name, boundary in [('open', 'open'), ('widths', np.ones((theta.r, z.r))), ('part of the stack', np.ones((3, z.r, theta.r)))]:
                with self.subTest(f.__name__, boundary=name):
                    with self.assertRaisesRegex(ValueError, f.__name__ + ': .*left'):
                        f(z.supercores, theta.supercores, *vectors, theta.shape, boundary)
                    with self.assertRaisesRegex(ValueError, f.__name__ + ': .*right'):
                        f(z.supercores, theta.supercores, *vectors, theta.shape, 'ones', boundary)

    def test_open_legs_of_two_widths_names_z_and_theta(self):
        z, theta = random_pair(self.rng)
        for f in (ut3_inner_product_corewise_transpose, ut3_precompute_inner_product_sweep):
            with self.subTest(f.__name__), self.assertRaisesRegex(ValueError, 'z and theta'):
                f(z.supercores, theta.supercores, theta.shape, 'open')

    def test_a_mode_size_above_the_padded_width(self):
        """Mode i is the first shape[i] of the N entries stored, so shape[i] <= N."""
        z, theta = random_pair(self.rng)
        zs, thetas, v, shape = z.supercores, theta.supercores, random_directions(self.rng, theta), (4, 5, theta.N + 1)
        sweep = ut3_precompute_inner_product_sweep(zs, thetas, theta.shape)
        for f, arguments in [(ut3_inner_product_corewise_transpose, ()), (ut3_precompute_inner_product_sweep, ()),
                             (ut3_inner_product_corewise_hessian, (v,)), (ut3_inner_product_corewise_hessian_from_sweep, (v, sweep))]:
            with self.subTest(f.__name__), self.assertRaisesRegex(ValueError, f.__name__ + ': shape'):
                f(zs, thetas, *arguments, shape)

    def test_a_direction_of_other_widths(self):
        """dB and dG each have the widths of theta."""
        z, theta = random_pair(self.rng)
        zs, thetas, (dB, dG) = z.supercores, theta.supercores, random_directions(self.rng, theta)
        sweep = ut3_precompute_inner_product_sweep(zs, thetas, theta.shape)
        for name, v in [('dB', (zs[0], dG)), ('dG', (dB, zs[1]))]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, name):
                    ut3_inner_product_corewise_hessian(zs, thetas, v, theta.shape)
                with self.assertRaisesRegex(ValueError, name):
                    ut3_inner_product_corewise_hessian_from_sweep(zs, thetas, v, sweep, theta.shape)

    def test_a_sweep_of_other_widths(self):
        """Each of the five arrays has the widths of z and theta."""
        z, theta = random_pair(self.rng)
        zs, thetas, v = z.supercores, theta.supercores, random_directions(self.rng, theta)
        sweep, other = (ut3_precompute_inner_product_sweep(x, thetas, theta.shape) for x in (zs, thetas))
        for k, name in enumerate(('zB', 'G2', 'ZL', 'ZR', 'env')):
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                ut3_inner_product_corewise_hessian_from_sweep(zs, thetas, v, sweep[:k] + (other[k],) + sweep[k + 1:], theta.shape)


if __name__ == '__main__':
    unittest.main()
