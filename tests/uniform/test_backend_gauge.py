# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's gauge of a tangent vector at a uniform frame, on raw arrays.

Coordinates ``(V, H)`` at a frame ``(D, U, L, R)`` are gauged when these products are zero::

    D[i] V[i]^T                 for every mode i
    L[i]^T H[i]                 for every mode i but the last, each core as a matrix (left bond, down edge) x (right bond)

- ``utv_oblique_gauge_projection`` gives gauged coordinates of the same tangent vector: its tensor, with the boundary legs as axes, stays. At an
  orthonormal frame there is only one such pair (``tests/uniform/test_gauge.py`` says why).
- ``utv_gauge_residual`` is the largest entry of the products, over the norm of the coordinates or over ``scale``, whichever is larger.

Each gives one answer for each element of the stack ``K + C``: a stack ``K`` of vectors at each frame of a stack ``C``.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.utv_operations import utv_gauge_residual, utv_oblique_gauge_projection

VECTOR = ut3.UT3TangentSupercores

RANKS = [  # of D, U, L, R at the edges of three modes, such that an orthonormal frame has them
    ((3, 2, 3), (2, 3, 1), (2, 3, 4, 3), (4, 3, 5, 3)),
    ((4, 3, 1), (1, 2, 3), (3, 1, 2, 1), (2, 4, 2, 2)),
    ((2, 2, 2), (2, 0, 2), (2, 3, 2, 3), (2, 2, 3, 2)),      # V[1] has no entries
]


def masks_over_two_axes(rng):
    """Masks for a stack ``(2, 3)`` of orthonormal frames, with the ranks above in its elements."""
    masks = []
    for family, width in enumerate((5, 4, 5, 6)):                                         # D, U, L, R
        ranks = np.array([[RANKS[k][family] for k in row] for row in [(0, 1, 2), (1, 2, 0)]])     # (2, 3, edges)
        masks.append(ref.random_masks(rng, ranks.shape[-1], (2, 3), width, np.moveaxis(ranks, -1, 0)))
    return ut3.UT3FrameMasks(*masks)


def inputs(rng, orthonormal):
    """``name, v, masks``: vectors with any coordinates. An orthonormal frame has no down rank above its mode size."""
    two_axes = masks_over_two_axes(rng)
    for name, options, K in [('no stack',                            dict(), ()),
                             ('two axes of vectors at one frame',    dict(), (4, 2)),
                             ('a vector at each frame of two axes',  dict(masks=two_axes), ()),
                             ('vectors at each frame',               dict(masks=two_axes), (4,)),
                             ('as many vectors as frames, one mode', dict(shape=(4,), N=6, stack=(2,)), (2,)),
                             *([] if orthonormal else [('down ranks above the modes', dict(shape=(2, 3, 6), stack=(2, 3), nD=7), (4,))])]:
        frame, masks = ref.random_frame(rng, orthonormal=orthonormal, **options)
        yield name, ref.random_tangent(rng, frame, masks, K), masks


def raw(v, masks):
    """The arguments of both functions."""
    return v.frame.supercores, v.coordinates, v.shape, masks.data


def read_only(v):
    """``v``, with coordinates that raise if a function writes into them."""
    for A in v.coordinates:
        A.flags.writeable = False
    return v


def gauge_products(v, masks, s):
    """The ``2d - 1`` matrices that are zero when the vector at place ``s`` of the stack is gauged."""
    D, U, L, R = ref.frame_blocks(v.frame, masks, s[len(v.tangent_stack_shape):])
    V, H = ref.coordinate_blocks(v, masks, s)
    return [D_i @ V_i.T for D_i, V_i in zip(D, V)] + [np.einsum('ajb,ajc->bc', L_i, H_i) for L_i, H_i in zip(L[:-1], H[:-1])]


def largest_and_norm(v, masks):
    """The largest entry of the products, and the norm of the coordinates, for each vector."""
    out = np.zeros((2,) + v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        V, H = ref.coordinate_blocks(v, masks, s)
        out[(0,) + s] = max(np.abs(M).max(initial=0.0) for M in gauge_products(v, masks, s))
        out[(1,) + s] = np.sqrt(sum(np.sum(A ** 2) for A in V + H))
    return out[0], out[1]


def assert_same_tensors(w, v, masks):
    """The tensors of two stacks of vectors, with their boundary legs as axes."""
    assert w.stack_shape == v.stack_shape, (w.stack_shape, v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        assert_close(*(ref.dense_tangent_element(u, masks, s, 'open', 'open') for u in (w, v)))


class TestUtvObliqueGaugeProjection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Gauged coordinates of the same tangent vector: the tensor stays, and the products are zero."""
        for name, v, masks in inputs(self.rng, orthonormal=True):
            with self.subTest(name):
                w = VECTOR(v.frame, utv_oblique_gauge_projection(*raw(read_only(v), masks)))
                assert_same_tensors(w, v, masks)
                for s in np.ndindex(*v.stack_shape):
                    for M in gauge_products(w, masks, s):
                        assert_close(M, np.zeros(M.shape), scale=1.0)


class TestUtvGaugeResidual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The largest entry of the products over the norm of the coordinates, at a frame with no special property."""
        for name, v, masks in inputs(self.rng, orthonormal=False):
            with self.subTest(name):
                largest, norm = largest_and_norm(v, masks)
                assert_close(utv_gauge_residual(*raw(v, masks)), largest / norm)

    def test_each_product_counts(self):
        """Vector (k, i) has one coordinate far larger than the others: that of mode i in V or in H. H[d-1] is under no condition."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (2, 3), junk=1.0)
        for k, i in np.ndindex(2, 3):
            v.coordinates[k][i, k, i] *= 1e6
        largest, norm = largest_and_norm(v, masks)
        np.testing.assert_array_equal(largest > 1e3, [[True, True, True], [True, True, False]])
        assert_close(utv_gauge_residual(*raw(v, masks)), largest / norm)

    def test_scale(self):
        """The largest entry over max(|v|, scale). The scale is one number, or one for each frame, for each vector of K, or for each place of the stack."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3))
        v = ref.random_tangent(self.rng, frame, masks, (4,))
        for A in v.coordinates:
            A *= np.array([1.0, 2.0, 4.0, 8.0]).reshape((4,) + (1,) * (A.ndim - 2))
        largest, norm = largest_and_norm(v, masks)
        for name, shape in [('a number', ()), ('C', (2, 3)), ('K', (4, 1, 1)), ('K + C', (4, 2, 3))]:
            scale = np.median(norm) * np.linspace(0.5, 2.0, int(np.prod(shape))).reshape(shape)
            above = scale > norm
            with self.subTest(name):
                self.assertTrue(above.any() and not above.all())
                assert_close(utv_gauge_residual(*raw(v, masks), scale=scale), largest / np.maximum(norm, scale))

    def test_very_large_and_very_small(self):
        """The residual of s v is that of v, also where the square of the norm overflows or underflows."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (2,))
        largest, norm = largest_and_norm(v, masks)
        s = np.array([1e200, 1e-200])
        w = VECTOR(frame, (v.tucker_coordinates * s[:, None, None], v.tt_coordinates * s[:, None, None, None]))
        assert_close(utv_gauge_residual(*raw(w, masks)), largest / norm)

    def test_zero(self):
        """A zero vector has residual 0, whatever the padding holds, without a scale and with a scale of zero."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks)
        for A, real in zip(v.coordinates, ref.coordinate_real_slots(v.shape, frame.N, masks)):
            A[real] = 0.0
        for scale in (None, 0.0):
            with self.subTest(scale=scale):
                assert_close(utv_gauge_residual(*raw(v, masks), scale=scale), np.array(0.0), scale=1.0)

    def test_edges_of_rank_zero(self):
        """Up edges of rank 0, stored at width 1: V has no real entry, and the products with H are those that are left."""
        edges_width_rank = (3, 4, 2), (3, 1, 0), (4, 4, 2), (4, 4, 2)                 # of D, U, L, R
        masks = ut3.UT3FrameMasks(*(ref.random_masks(self.rng, edges, (), width, rank) for edges, width, rank in edges_width_rank))
        frame, _ = ref.random_frame(self.rng, masks=masks)
        v = ref.random_tangent(self.rng, frame, masks)
        largest, norm = largest_and_norm(v, masks)
        assert_close(utv_gauge_residual(*raw(v, masks)), largest / norm)

    def test_refuses_a_scale_of_another_shape(self):
        """One that does not broadcast to the stack K + C, or that would add to it."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for shape in [(3,), (2, 3), (1, 3, 2), (4, 3, 2)]:
            with self.subTest(shape=str(shape)), self.assertRaisesRegex(ValueError, 'scale'):
                utv_gauge_residual(*raw(v, masks), scale=np.ones(shape))


class TestMasksThatDoNotFit(unittest.TestCase):
    def test_refused(self):
        """Masks that differ from the frame in one width, in d or in the stack are an error. It names the function, or the caller given as ``who``."""
        rng = np.random.default_rng(2)
        frame, masks = ref.random_frame(rng, masks=masks_over_two_axes(rng))
        v = ref.random_tangent(rng, frame, masks, (4,))
        m = masks.data
        cases = [('the width of ' + name, m[:k] + (m[k][..., 1:],) + m[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d', tuple(A[1:] for A in m)), ('a stack axis of size one', tuple(A[:, 1:] for A in m))]
        for function in (utv_oblique_gauge_projection, utv_gauge_residual):
            for name, wrong in cases:
                with self.subTest(name, function=function.__name__):
                    with self.assertRaisesRegex(ValueError, function.__name__):
                        function(*raw(v, masks)[:3], wrong)
                    with self.assertRaisesRegex(ValueError, 'the_caller'):
                        function(*raw(v, masks)[:3], wrong, who='the_caller')


if __name__ == '__main__':
    unittest.main()
