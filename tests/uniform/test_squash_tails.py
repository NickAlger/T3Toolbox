# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The boundary legs of a uniform T3, a frame, a point and a tangent vector, closed for good.

With ``a`` the vector that closes the left leg and ``b`` the one that closes the right leg,

- ``squash_tails(x, masks, a, b)`` is a T3 whose tensor is that of ``x`` closed with ``a`` and ``b``;
- at a frame, ``a`` is contracted into every core that has the left leg, ``L_0``, ``U_0`` and ``H_0``, and ``b`` into every core that has the right leg,
  ``R_{d-1}``, ``U_{d-1}`` and ``H_{d-1}``. So the tensor of a point or a tangent vector is closed too.

A closed leg then has the one real slot 0. A leg that is ``'open'``, and every other edge, stays as it is.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

T3S = {
    'no stack':                              dict(),
    'two stack axes, legs that differ':      dict(stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]]))),
    'one mode':                              dict(shape=(4,), stack=(2,)),
    'a leg of rank 0 in element 0':          dict(stack=(2,), legs=(np.array([0, 3]), 2)),
    'Tucker ranks above the modes':          dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)),
}

FRAMES = {
    'no stack':                              dict(legs=(2, 3)),
    'two stack axes, legs that differ':      dict(stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]]))),
    'one mode':                              dict(shape=(4,), stack=(2,), legs=(2, 3)),
    'legs of rank 0':                        dict(stack=(2,), legs=(np.array([0, 3]), np.array([2, 0]))),
    'down ranks above the modes':            dict(shape=(2, 3, 6), stack=(2, 3), nD=7, legs=(2, 3)),
}


def closings(rng, stack, left_width, right_width):
    """What closes the two legs, in each form: a word, one vector for the whole stack, and one for each element. A vector has an entry for each slot."""
    a, b = rng.standard_normal(left_width), rng.standard_normal(right_width)
    a_C, b_C = rng.standard_normal(stack + (left_width,)), rng.standard_normal(stack + (right_width,))
    return [('ones', 'ones'), (a, b), (a_C, b_C), ('ones', b_C), (a_C, 'ones'), ('open', b), (a, 'open'), ('open', 'open')]


def is_open(boundary):
    return isinstance(boundary, str) and boundary == 'open'


def form(boundary):
    """A name for a boundary argument, for the label of a subtest."""
    return boundary if isinstance(boundary, str) else 'vector %s' % (boundary.shape,)


def at(boundary, c):
    """What closes the leg of stack element ``c``: a word or one vector for all, or that element's own vector."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[c]


def after(boundary):
    """How a leg is read once it is squashed: a closed one has one slot, which ones leave as it is, and an open one is still open."""
    return 'open' if is_open(boundary) else 'ones'


def slot_0_alone(mask):
    """The mask of a closed leg."""
    out = np.zeros_like(mask)
    out[..., 0] = True
    return out


def closed_left(cores, a, real):
    """TT cores with ``a`` contracted into the left bond of the first, which keeps that bond with size 1. ``real``: the real slots of the leg."""
    a = np.ones(len(real)) if isinstance(a, str) else a
    return [np.einsum('a,anb->nb', a[real], cores[0])[None]] + cores[1:]


def closed_right(cores, b, real):
    """TT cores with ``b`` contracted into the right bond of the last."""
    b = np.ones(len(real)) if isinstance(b, str) else b
    return cores[:-1] + [np.einsum('anb,b->an', cores[-1], b[real])[..., None]]


def closed_frame_blocks(frame, masks, c, left, right):
    """The cores ``D, U, L, R`` of stack element ``c`` with the legs closed, by the definition."""
    D, U, L, R = ref.frame_blocks(frame, masks, c)
    left_real, right_real = masks.frame_left_mask[(0,) + c], masks.frame_right_mask[(-1,) + c]
    if not is_open(left):
        U, L = closed_left(U, at(left, c), left_real), closed_left(L, at(left, c), left_real)
    if not is_open(right):
        U, R = closed_right(U, at(right, c), right_real), closed_right(R, at(right, c), right_real)
    return D, U, L, R


def assert_same_cores(actual, expected):
    """The same lists of cores, core by core. Their entries are of size 1, or zero where a leg of rank 0 was closed."""
    assert [len(A) for A in actual] == [len(E) for E in expected]
    for A, E in zip(actual, expected):
        for a, e in zip(A, E):
            assert_close(a, e, scale=1.0)


def assert_frame_masks(actual, masks, left, right):
    """The masks of a frame, but slot 0 alone at a closed leg: the first left bond, and the last right bond."""
    mD, mU, mL, mR = (m.copy() for m in masks.data)
    if not is_open(left):
        mL[0] = slot_0_alone(mL[0])
    if not is_open(right):
        mR[-1] = slot_0_alone(mR[-1])
    for m, expected in zip(actual.data, (mD, mU, mL, mR)):
        np.testing.assert_array_equal(m, expected)


def misfits(width):
    """Boundary arguments that do not fit a leg of ``width`` slots at a stack of 2, each wrong in one respect, and the error of each. The vector for a stack
    of 1 is one that numpy would broadcast."""
    return [(np.ones(width - 1), ValueError), (np.ones(width + 1), ValueError), (np.ones(1), ValueError), (np.ones((1, width)), ValueError),
            ('closed', (TypeError, ValueError))]


# --------------------------------------------------------------------------------------------------
# A T3
# --------------------------------------------------------------------------------------------------
class TestSquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_closed(self):
        """The tensor is that of x, closed with a and b."""
        for name, options in T3S.items():
            x, masks = ref.random_t3(self.rng, **options)
            for left, right in closings(self.rng, x.stack_shape, x.r, x.r):
                if not is_open(left) and not is_open(right):
                    with self.subTest(name, left=form(left), right=form(right)):
                        assert_close(ref.dense(*ut3.squash_tails(x, masks, left, right)), ref.dense(x, masks, left, right))

    def test_open(self):
        """An open leg is still a leg of the tensor, whatever is done to the other."""
        for stack in [(), (2, 3)]:
            x, masks = ref.random_t3(self.rng, stack=stack)
            for left, right in closings(self.rng, stack, x.r, x.r):
                if not is_open(left) and not is_open(right):
                    continue
                y, y_masks = ut3.squash_tails(x, masks, left, right)
                for c in np.ndindex(*stack):
                    with self.subTest(left=form(left), right=form(right), element=c):
                        assert_close(ref.dense_element(y, y_masks, c, after(left), after(right)), ref.dense_element(x, masks, c, at(left, c), at(right, c)))

    def test_default_is_ones(self):
        x, masks = ref.random_t3(self.rng, stack=(2,))
        y, y_masks = ut3.squash_tails(x, masks)
        assert_close(ref.dense(y, y_masks), ref.dense(x, masks))
        self.assertEqual(y_masks.tt_edge_mask[[0, -1]].sum(axis=-1).tolist(), [[1, 1], [1, 1]])       # closed, and not left open

    def test_masks_and_widths(self):
        """Slot 0 alone is real at a closed leg. The other edges, and all the widths, stay."""
        for name, options in T3S.items():
            x, masks = ref.random_t3(self.rng, **options)
            for left, right in closings(self.rng, x.stack_shape, x.r, x.r):
                with self.subTest(name, left=form(left), right=form(right)):
                    y, y_masks = ut3.squash_tails(x, masks, left, right)
                    bonds = masks.tt_edge_mask.copy()
                    if not is_open(left):
                        bonds[0] = slot_0_alone(bonds[0])
                    if not is_open(right):
                        bonds[-1] = slot_0_alone(bonds[-1])
                    np.testing.assert_array_equal(y_masks.tucker_edge_mask, masks.tucker_edge_mask)
                    np.testing.assert_array_equal(y_masks.tt_edge_mask, bonds)
                    self.assertEqual((y.shape, y.N, y.n, y.r), (x.shape, x.N, x.n, x.r))

    def test_without_masks(self):
        """``None``: every slot of a leg is summed, and the masks returned are those of the closed T3."""
        x, _ = ref.random_t3(self.rng, stack=(2,), junk=1.0)
        a = self.rng.standard_normal(x.r)
        y, y_masks = ut3.squash_tails(x, None, a)
        assert_close(ref.dense(y, y_masks), ref.dense(x, None, a))
        self.assertEqual(y_masks.tt_edge_mask.sum(axis=-1).tolist(), [[1, 1], [x.r] * 2, [x.r] * 2, [1, 1]])

    def test_refuses_what_does_not_fit(self):
        """A vector of another width or another stack, and a word that is not one of the two."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        for bad, error in misfits(x.r):
            for side in ('left_boundary', 'right_boundary'):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\bsquash_tails: .*%s' % side.split('_')[0]):
                    ut3.squash_tails(x, masks, **{side: bad})


# --------------------------------------------------------------------------------------------------
# A frame, and what stands at one
# --------------------------------------------------------------------------------------------------
class TestFrameSquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """a is contracted into L_0 and U_0, b into R_{d-1} and U_{d-1}. The other cores stay, and so do the outer bonds of R_0 and L_{d-1}."""
        for name, options in FRAMES.items():
            frame, masks = ref.random_frame(self.rng, **options)
            for left, right in closings(self.rng, frame.stack_shape, frame.rL, frame.rR):
                closed, closed_masks = ut3.frame_squash_tails(frame, masks, left, right)
                for c in np.ndindex(*frame.stack_shape):
                    with self.subTest(name, left=form(left), right=form(right), element=c):
                        assert_same_cores(ref.frame_blocks(closed, closed_masks, c), closed_frame_blocks(frame, masks, c, left, right))

    def test_default_is_ones(self):
        frame, masks = ref.random_frame(self.rng, legs=(2, 3))
        assert_same_cores(ref.frame_blocks(*ut3.frame_squash_tails(frame, masks)), closed_frame_blocks(frame, masks, (), 'ones', 'ones'))

    def test_masks_and_widths(self):
        """Slot 0 alone is real at a closed leg. The other edges, and all the widths, stay."""
        for name, options in FRAMES.items():
            frame, masks = ref.random_frame(self.rng, **options)
            for left, right in closings(self.rng, frame.stack_shape, frame.rL, frame.rR):
                with self.subTest(name, left=form(left), right=form(right)):
                    closed, closed_masks = ut3.frame_squash_tails(frame, masks, left, right)
                    assert_frame_masks(closed_masks, masks, left, right)
                    self.assertEqual(closed.shape, frame.shape)
                    self.assertEqual([S.shape for S in closed.supercores], [S.shape for S in frame.supercores])

    def test_without_masks(self):
        """``None``: every slot is real."""
        frame, masks = ref.random_frame(self.rng, junk=1.0)
        every = ut3.UT3FrameMasks(*(np.ones_like(m) for m in masks.data))
        a, b = self.rng.standard_normal(frame.rL), self.rng.standard_normal(frame.rR)
        closed, closed_masks = ut3.frame_squash_tails(frame, None, a, b)
        assert_frame_masks(closed_masks, every, a, b)
        assert_same_cores(ref.frame_blocks(closed, closed_masks), closed_frame_blocks(frame, every, (), a, b))

    def test_refuses_what_does_not_fit(self):
        """The left leg has the width of the left basis, the right leg that of the right one."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        for side, width in [('left_boundary', frame.rL), ('right_boundary', frame.rR)]:
            for bad, error in misfits(width):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\bframe_squash_tails: .*%s' % side.split('_')[0]):
                    ut3.frame_squash_tails(frame, masks, **{side: bad})


class TestBasePointSquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The frame closed, and a contracted into Hc_0, b into Hc_{d-1}. The centers can be any numbers."""
        for name, options in FRAMES.items():
            frame, masks = ref.random_frame(self.rng, **options)
            p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
            for left, right in closings(self.rng, frame.stack_shape, frame.rL, frame.rR):
                q, q_masks = ut3.base_point_squash_tails(p, masks, left, right)
                for c in np.ndindex(*frame.stack_shape):
                    with self.subTest(name, left=form(left), right=form(right), element=c):
                        V, H = ref.coordinate_blocks(p, masks, c)
                        if not is_open(left):
                            H = closed_left(H, at(left, c), masks.frame_left_mask[(0,) + c])
                        if not is_open(right):
                            H = closed_right(H, at(right, c), masks.frame_right_mask[(-1,) + c])
                        assert_same_cores(ref.frame_blocks(q.frame, q_masks, c), closed_frame_blocks(frame, masks, c, left, right))
                        assert_same_cores(ref.coordinate_blocks(q, q_masks, c), (V, H))

    def test_masks(self):
        """The masks are those of the closed frame, and the result is a point."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3), legs=(2, 3))
        p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        for left, right in closings(self.rng, frame.stack_shape, frame.rL, frame.rR):
            with self.subTest(left=form(left), right=form(right)):
                q, q_masks = ut3.base_point_squash_tails(p, masks, left, right)
                self.assertIsInstance(q, ut3.UT3BasePointSupercores)
                assert_frame_masks(q_masks, masks, left, right)

    def test_every_center_gives_the_closed_tensor(self):
        """Where each center alone in its slot gives the tensor of the point, each closed center gives the closed tensor.

        A T3 ``(B, G)`` is such a point as it stands, though not an orthonormal one: ``D = Vc = B`` and ``U = L = R = Hc = G``."""
        x, x_masks = ref.random_t3(self.rng)
        (B, G), (mn, mr) = x.supercores, x_masks.data
        p, masks = ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(B, G, G, G, x.shape), (B, G)), ut3.UT3FrameMasks(mn, mn, mr, mr)
        a, b = self.rng.standard_normal(x.r), self.rng.standard_normal(x.r)
        q, q_masks = ut3.base_point_squash_tails(p, masks, a, b)
        D, U, L, R = ref.frame_blocks(q.frame, q_masks)
        V, H = ref.coordinate_blocks(q, q_masks)
        X = ref.dense(x, x_masks, a, b)[None, ..., None]                     # the closed legs have size 1
        for i in range(x.d):
            with self.subTest(mode=i):
                assert_close(ref.chain(D[:i] + [V[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:]), X)
                assert_close(ref.chain(D, L[:i] + [H[i]] + R[i + 1:]), X)

    def test_default_is_ones(self):
        """The sum of the chains of a point, one for each center, is closed with ones."""
        frame, masks = ref.random_frame(self.rng, legs=(2, 3))
        p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        q, q_masks = ut3.base_point_squash_tails(p, masks)
        assert_frame_masks(q_masks, masks, 'ones', 'ones')
        assert_close(ref.dense_tangent_element(q, q_masks), ref.dense_tangent_element(p, masks))

    def test_without_masks(self):
        """``None``: every slot is real."""
        frame, masks = ref.random_frame(self.rng, junk=1.0)
        p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores, junk=1.0)
        every = ut3.UT3FrameMasks(*(np.ones_like(m) for m in masks.data))
        q, q_masks = ut3.base_point_squash_tails(p, None)
        assert_frame_masks(q_masks, every, 'ones', 'ones')
        assert_close(ref.dense_tangent_element(q, q_masks), ref.dense_tangent_element(p, every))

    def test_refuses_what_does_not_fit(self):
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        for side, width in [('left_boundary', frame.rL), ('right_boundary', frame.rR)]:
            for bad, error in misfits(width):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\bbase_point_squash_tails: .*%s' % side.split('_')[0]):
                    ut3.base_point_squash_tails(p, masks, **{side: bad})


class TestTangentSquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The tensor of each vector is closed with the a and b of its frame, and it stands at the closed frame."""
        for name, K in [('no stack', ()), ('no stack', (2,)), ('two stack axes, legs that differ', ()), ('two stack axes, legs that differ', (4, 2)),
                        ('one mode', (3,)), ('down ranks above the modes', (3,))]:
            frame, masks = ref.random_frame(self.rng, **FRAMES[name])
            v = ref.random_tangent(self.rng, frame, masks, K)
            for left, right in closings(self.rng, frame.stack_shape, frame.rL, frame.rR):
                w, w_masks = ut3.tangent_squash_tails(v, masks, left, right)
                for c in np.ndindex(*frame.stack_shape):
                    with self.subTest(name, left=form(left), right=form(right), element=c):
                        assert_same_cores(ref.frame_blocks(w.frame, w_masks, c), closed_frame_blocks(frame, masks, c, left, right))
                        for k in np.ndindex(*K):
                            assert_close(ref.dense_tangent_element(w, w_masks, k + c, after(left), after(right)),
                                         ref.dense_tangent_element(v, masks, k + c, at(left, c), at(right, c)))

    def test_default_is_ones(self):
        frame, masks = ref.random_frame(self.rng, legs=(2, 3))
        v = ref.random_tangent(self.rng, frame, masks)
        w, w_masks = ut3.tangent_squash_tails(v, masks)
        assert_frame_masks(w_masks, masks, 'ones', 'ones')
        assert_close(ref.dense_tangent(w, w_masks), ref.dense_tangent(v, masks))

    def test_masks(self):
        """The masks are those of the closed frame, and the result is a tangent vector."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3), legs=(2, 3))
        v = ref.random_tangent(self.rng, frame, masks, (4,))
        for left, right in closings(self.rng, frame.stack_shape, frame.rL, frame.rR):
            with self.subTest(left=form(left), right=form(right)):
                w, w_masks = ut3.tangent_squash_tails(v, masks, left, right)
                self.assertIsInstance(w, ut3.UT3TangentSupercores)
                assert_frame_masks(w_masks, masks, left, right)

    def test_without_masks(self):
        """``None``: every slot is real."""
        frame, masks = ref.random_frame(self.rng, junk=1.0)
        v = ref.random_tangent(self.rng, frame, masks, (2,), junk=1.0)
        every = ut3.UT3FrameMasks(*(np.ones_like(m) for m in masks.data))
        w, w_masks = ut3.tangent_squash_tails(v, None)
        assert_frame_masks(w_masks, every, 'ones', 'ones')
        assert_close(ref.dense_tangent(w, w_masks), ref.dense_tangent(v, every))

    def test_refuses_what_does_not_fit(self):
        """One vector for each of the stack K is refused too: the legs are the frame's, and all vectors at a frame share them."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for side, width in [('left_boundary', frame.rL), ('right_boundary', frame.rR)]:
            for bad, error in misfits(width) + [(np.ones((3, 2, width)), ValueError)]:
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\btangent_squash_tails: .*%s' % side.split('_')[0]):
                    ut3.tangent_squash_tails(v, masks, **{side: bad})

    def test_refuses_a_covector(self):
        """Closing the legs maps vectors, and covectors go the other way."""
        frame, masks = ref.random_frame(self.rng)
        with self.assertRaisesRegex(TypeError, 'tangent_squash_tails'):
            ut3.tangent_squash_tails(ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3CotangentSupercores), masks)


if __name__ == '__main__':
    unittest.main()
