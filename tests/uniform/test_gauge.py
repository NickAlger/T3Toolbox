# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The gauge of a tangent vector at a uniform frame: made, measured, and answered yes or no.

Coordinates ``(V, H)`` at a frame ``(D, U, L, R)`` are gauged when these products are zero::

    D[i] V[i]^T                 for every mode i
    L[i]^T H[i]                 for every mode i but the last, each core as a matrix (left bond, down edge) x (right bond)

- ``gauged`` gives gauged coordinates of the same tangent vector: its tensor, with the boundary legs as axes, stays. This says all of the result: at an
  orthonormal frame the tensors of the ``2d`` chains are orthogonal to each other when the coordinates are gauged, and each has the norm of its
  coordinate, so two gauged vectors of one tensor are equal.
- ``gauge_residual`` is the largest entry of the products, over the norm of the coordinates. ``is_gauged`` says whether it is at most ``atol``.

Each gives one answer for each element of the stack ``K + C``: a stack ``K`` of vectors at each frame of a stack ``C``.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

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


def every_slot(frame):
    """The masks of ``frame`` on which every slot is real."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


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


def residuals(v, masks):
    """The largest entry of the products over the norm of the coordinates, for each vector."""
    out = np.zeros(v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        V, H = ref.coordinate_blocks(v, masks, s)
        out[s] = max(np.abs(M).max(initial=0.0) for M in gauge_products(v, masks, s)) / np.sqrt(sum(np.sum(A ** 2) for A in V + H))
    return out


def assert_same_tensors(w, v, masks, rtol=None):
    """The tensors of two stacks of vectors, with their boundary legs as axes."""
    assert w.stack_shape == v.stack_shape, (w.stack_shape, v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        assert_close(*(ref.dense_tangent_element(u, masks, s, 'open', 'open') for u in (w, v)), rtol=rtol)


def only_last_tt_coordinate(v, t):
    """``v`` with every coordinate but ``H[d-1]`` times ``t``, one number for each vector of the stack ``K``. For ``t = 0`` it is gauged."""
    V, H = (A * np.reshape(t, (1, -1) + (1,) * (A.ndim - 2)) for A in v.coordinates)
    H[-1] = v.tt_coordinates[-1]
    return VECTOR(v.frame, (V, H))


class TestGauged(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_definition(self, v, given, masks, rtol=None):
        """The same tensor at the same frame, and the products are zero."""
        w = ut3.gauged(read_only(v), given)
        self.assertIs(type(w), VECTOR)
        for A, B, real in zip(w.frame.supercores, v.frame.supercores, ref.frame_real_slots(v.shape, v.frame.N, masks)):
            assert_close(np.where(real, A, 0.0), np.where(real, B, 0.0))
        assert_same_tensors(w, v, masks, rtol)
        for s in np.ndindex(*v.stack_shape):
            for M in gauge_products(w, masks, s):
                assert_close(M, np.zeros(M.shape), rtol, scale=1.0)

    def test_definition(self):
        """Gauged coordinates of the same tangent vector."""
        for name, v, masks in inputs(self.rng, orthonormal=True):
            with self.subTest(name):
                self.assertGreater(residuals(v, masks).min(), 1e-6)            # no vector is gauged before
                self.assert_definition(v, masks, masks)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere. What is stored past the mode sizes is still no part of the vector."""
        masks = every_slot(ref.random_frame(self.rng, stack=(2,), nD=3, nU=2, rL=3, rR=3)[0])
        frame, _ = ref.random_frame(self.rng, N=8, masks=masks, orthonormal=True)
        self.assert_definition(ref.random_tangent(self.rng, frame, masks, (3,)), None, masks)

    def test_refuses_a_frame_that_is_not_orthonormal(self):
        """One core, of any family and mode, is not orthonormal in one element of the stack."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for k, i in np.ndindex(4, 3):
            cores = [A.copy() for A in frame.supercores]
            cores[k][i, 1] *= 1.1
            bad = VECTOR(ut3.UT3FrameSupercores(*cores, frame.shape), v.coordinates)
            with self.subTest(family='DULR'[k], mode=i), self.assertRaisesRegex(ValueError, r'\bgauged\b'):
                ut3.gauged(bad, masks)

    def test_unsafe_mode(self):
        """A frame that is orthonormal to 1e-6 is refused in safe mode only. Without the check the vector is gauged, to about that accuracy."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        frame = ut3.UT3FrameSupercores(*((1 + 1e-6) * A for A in frame.supercores), frame.shape)
        v = ref.random_tangent(self.rng, frame, masks)
        with self.assertRaisesRegex(ValueError, r'\bgauged\b'):
            ut3.gauged(v, masks)
        with safety.unsafe():
            self.assert_definition(v, masks, masks, rtol=1e-3)          # 1e-6, with room for the dozen cores and the size of v

    def test_orthonormal_at_the_slots_that_are_real(self):
        """A frame that is orthonormal with its masks is refused with None, where its junk is real."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        with self.assertRaisesRegex(ValueError, r'\bgauged\b'):
            ut3.gauged(ref.random_tangent(self.rng, frame, masks), None)


class TestGaugeResidual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The largest entry of the products over the norm of the coordinates, at a frame with no special property."""
        for name, v, masks in inputs(self.rng, orthonormal=False):
            with self.subTest(name):
                assert_close(ut3.gauge_residual(v, masks), residuals(v, masks))

    def test_each_product_counts(self):
        """Vector (k, i) has one coordinate that is not zero: that of mode i in V or in H. H[d-1] is under no condition, and alone it is gauged."""
        frame, masks = ref.random_frame(self.rng)
        any_v = ref.random_tangent(self.rng, frame, masks, (2, 3))
        v = VECTOR(frame, tuple(np.zeros(A.shape) for A in any_v.coordinates))
        for k, i in np.ndindex(2, 3):
            v.coordinates[k][i, k, i] = any_v.coordinates[k][i, k, i]
        expected = residuals(v, masks)
        np.testing.assert_array_equal(expected > 0.01, [[True, True, True], [True, True, False]])
        assert_close(ut3.gauge_residual(v, masks), expected)

    def test_zero(self):
        """A zero vector has residual 0, whatever the padding holds, beside one that is not zero."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (2,))
        for A, real in zip(v.coordinates, ref.coordinate_real_slots(v.shape, frame.N, masks, (2,))):
            A[:, 0][real[:, 0]] = 0.0
        one = VECTOR(frame, tuple(A[:, 1] for A in v.coordinates))
        assert_close(ut3.gauge_residual(v, masks), np.array([0.0, residuals(one, masks)[()]]))

    def test_very_large_and_very_small(self):
        """The residual of s v is that of v, also where the square of the norm overflows or underflows."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (2,))
        s = np.array([1e200, 1e-200])
        w = VECTOR(frame, (v.tucker_coordinates * s[:, None, None], v.tt_coordinates * s[:, None, None, None]))
        assert_close(ut3.gauge_residual(w, masks), residuals(v, masks))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere. What is stored past the mode sizes is still no part of the vector."""
        frame, masks = ref.random_frame(self.rng, N=8, stack=(2,), junk=1.0)
        v = ref.random_tangent(self.rng, frame, every_slot(frame), (3,))
        assert_close(ut3.gauge_residual(v, None), residuals(v, every_slot(frame)))

    def test_edges_of_rank_zero(self):
        """Up edges of rank 0, stored at width 1: V has no real entry, and the products with H are those that are left."""
        edges_width_rank = (3, 4, 2), (3, 1, 0), (4, 4, 2), (4, 4, 2)                 # of D, U, L, R
        masks = ut3.UT3FrameMasks(*(ref.random_masks(self.rng, edges, (), width, rank) for edges, width, rank in edges_width_rank))
        frame, _ = ref.random_frame(self.rng, masks=masks)
        v = ref.random_tangent(self.rng, frame, masks)
        assert_close(ut3.gauge_residual(v, masks), residuals(v, masks))


class TestIsGauged(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The residual is at most atol: for each vector, with atol just below and just above one of the residuals. With masks, and with None."""
        for name, v, masks in inputs(self.rng, orthonormal=False):
            for given, real in [(masks, masks), (None, every_slot(v.frame))]:
                residual = residuals(v, real)
                middle = np.sort(residual, axis=None)[residual.size // 2]
                for atol in (middle * (1 - 1e-6), middle * (1 + 1e-6)):
                    with self.subTest(name, every_slot_real=given is None, atol=float(atol)):
                        np.testing.assert_array_equal(ut3.is_gauged(v, given, atol=atol), residual <= atol)

    def test_default_atol(self):
        """1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode. An atol of zero is not the default."""
        frame, masks = ref.random_frame(self.rng)
        v = only_last_tt_coordinate(ref.random_tangent(self.rng, frame, masks, (3,), junk=1.0), [0.0, 1e-12, 1e-7])
        _, small, large = residuals(v, masks)
        self.assertTrue(0.0 < small < 1e-10 and 1e-8 < large < 1e-5, (small, large))
        np.testing.assert_array_equal(ut3.is_gauged(v, masks), [True, True, False])
        np.testing.assert_array_equal(ut3.is_gauged(v, masks, atol=0.0), [True, False, False])
        with safety.unsafe():
            np.testing.assert_array_equal(ut3.is_gauged(v, masks), [True, True, False])
        with safety.safe(rtol_double=1e-5):
            np.testing.assert_array_equal(ut3.is_gauged(v, masks), [True, True, True])

    def test_nan(self):
        """A vector with a nan is not gauged, whatever atol is, also where the nan is in ``H[d-1]``; the others of the stack are answered as before."""
        frame, masks = ref.random_frame(self.rng)
        v = only_last_tt_coordinate(ref.random_tangent(self.rng, frame, masks, (2,), junk=1.0), [0.0, 0.0])
        real_V, real_H = ref.coordinate_real_slots(v.shape, frame.N, masks)
        for name, k, mode, real in [('V[0]', 0, 0, real_V[0]), ('H[d-1]', 1, -1, real_H[-1])]:
            with self.subTest(name):
                coordinates = [A.copy() for A in v.coordinates]
                coordinates[k][mode, 1][real] = np.nan
                np.testing.assert_array_equal(ut3.is_gauged(VECTOR(frame, tuple(coordinates)), masks, atol=10.0), [True, False])


class TestWhatTheFunctionsRefuse(unittest.TestCase):
    """What shapes and types tell is refused in unsafe mode too."""

    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.frame, self.masks = ref.random_frame(self.rng, masks=masks_over_two_axes(self.rng), orthonormal=True)

    def assert_refused(self, error, *arguments):
        for function in (ut3.gauged, ut3.gauge_residual, ut3.is_gauged):
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(error, r'\b%s\b' % function.__name__):
                    function(*arguments)
                with safety.unsafe(), self.assertRaisesRegex(error, r'\b%s\b' % function.__name__):
                    function(*arguments)

    def test_masks_that_do_not_fit(self):
        """Masks that differ from those of the frame in one width, in d or in the stack, bare arrays, and none: that every slot is real is said with
        ``None``."""
        v = ref.random_tangent(self.rng, self.frame, self.masks, (4,))
        arrays = self.masks.data
        cases = [('the width of ' + name, (ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:]),), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d',                        (ut3.UT3FrameMasks(*(m[1:] for m in arrays)),), ValueError),
                  ('a stack axis of size one', (ut3.UT3FrameMasks(*(m[:, 1:] for m in arrays)),), ValueError),
                  ('bare masks',               (arrays,), TypeError),
                  ('masks left out',           (), TypeError)]
        for name, given, error in cases:
            with self.subTest(name):
                self.assert_refused(error, v, *given)

    def test_what_is_not_a_vector(self):
        """A covector has other gauge directions, and a point has centers and no coordinates."""
        for cls in (ut3.UT3CotangentSupercores, ut3.UT3BasePointSupercores):
            with self.subTest(cls=cls.__name__):
                self.assert_refused(TypeError, ref.random_tangent(self.rng, self.frame, self.masks, cls=cls), self.masks)


if __name__ == '__main__':
    unittest.main()
