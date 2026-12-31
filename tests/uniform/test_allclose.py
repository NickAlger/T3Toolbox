# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The two kinds of equal for uniform T3s.

- ``allclose`` compares what two T3s represent. With ``X`` and ``Y`` their tensors, the boundary legs closed or open as given, it is
  ``|X - Y| <= atol + rtol max(|X|, |Y|)``, for each element of the stack.
- ``corewise_equal`` compares what is stored: the sizes, the masks, and the numbers at the real slots. It is one answer for the whole stack.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref

INPUTS = {
    'no stack':                      dict(),
    'two stack axes':                dict(stack=(2, 3)),
    'one mode':                      dict(shape=(4,), stack=(2,)),
    'a bond of rank 0 in element 0': dict(stack=(2,), tt_ranks=np.array([[2, 2], [0, 3], [3, 2], [3, 1]])),
    'Tucker ranks above the modes':  dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)),
}

UNEVEN_LEGS = (np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]]))      # the ranks of the two legs, for each element of a stack (2, 3)


def at(boundary, c):
    """What closes the leg of stack element ``c``: a word or one vector for all, or that element's own vector."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[c]


def distance_and_size(x, y, x_masks, y_masks, left='ones', right='ones'):
    """``|X - Y|`` and ``max(|X|, |Y|)`` for each element of the stack."""
    distance, size = np.zeros(x.stack_shape), np.zeros(x.stack_shape)
    for c in np.ndindex(*x.stack_shape):
        X, Y = (ref.dense_element(z, masks, c, at(left, c), at(right, c)) for z, masks in ((x, x_masks), (y, y_masks)))
        distance[c], size[c] = np.linalg.norm(X - Y), max(np.linalg.norm(X), np.linalg.norm(Y))
    return distance, size


def same_tensor(rng, x, masks):
    """Another T3 of the tensors of ``x``: the slots of every edge in another order, and a factor 3 moved from the TT cores to the Tucker cores."""
    p, q = rng.permutation(x.n), rng.permutation(x.r)
    B, G = 3.0 * x.tucker_supercore[..., p, :], x.tt_supercore[..., q, :, :][..., p, :][..., q] / 3.0
    return ut3.UT3Supercores(B, G, x.shape), ut3.UT3Masks(masks.tucker_edge_mask[..., p], masks.tt_edge_mask[..., q])


class TestAllclose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_turns_at(self, x, y, x_masks, y_masks, *boundaries):
        """``|X - Y| <= rtol max(|X|, |Y|)``, for each element of the stack, tried at rtol a millionth below and above the ratio
        ``|X - Y| / max(|X|, |Y|)`` of each element: there its answer turns from False to True."""
        distance, size = distance_and_size(x, y, x_masks, y_masks, *boundaries)
        for turn in np.ravel(distance / size):
            for rtol in (turn * (1 - 1e-6), turn * (1 + 1e-6)):
                np.testing.assert_array_equal(ut3.allclose(x, y, x_masks, y_masks, rtol, 0.0, *boundaries), distance <= rtol * size)

    def test_definition(self):
        """|X - Y| <= rtol max(|X|, |Y|) for each element of the stack; the ranks and all padded widths of x and y differ."""
        for name, options in INPUTS.items():
            x, x_masks = ref.random_t3(self.rng, **options)
            y, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape, n=3, r=6, N=9, legs=(3, 1))
            with self.subTest(name):
                self.assert_turns_at(x, y, x_masks, y_masks)
                self.assert_turns_at(y, x, y_masks, x_masks)          # the larger of the two now on the other side

    def test_atol(self):
        """|X - Y| <= atol + rtol max(|X|, |Y|): atol alone, and with an rtol that gives half of the bound."""
        x, x_masks = ref.random_t3(self.rng, stack=(2, 3))
        y, y_masks = ref.random_t3(self.rng, stack=(2, 3))
        distance, size = distance_and_size(x, y, x_masks, y_masks)
        for c in np.ndindex(2, 3):
            for near in (1 - 1e-6, 1 + 1e-6):
                atol, rtol = near * distance[c], near * distance[c] / size[c]
                np.testing.assert_array_equal(ut3.allclose(x, y, x_masks, y_masks, 0.0, atol), distance <= atol)
                np.testing.assert_array_equal(ut3.allclose(x, y, x_masks, y_masks, rtol / 2, atol / 2), distance <= atol / 2 + rtol / 2 * size)

    def test_default_tolerances(self):
        """By default |X - Y| <= 1e-9 max(|X|, |Y|): one element of a stack in other cores and off by a factor 1 + 1e-10 is close, by 1 + 1e-8 not."""
        x, x_masks = ref.random_t3(self.rng, stack=(3,))
        y, y_masks = same_tensor(self.rng, x, x_masks)
        ref.assert_close(ref.dense(y, y_masks), ref.dense(x, x_masks))
        for off, expected in [(0.0, [True, True, True]), (1e-10, [True, True, True]), (1e-8, [True, False, True])]:
            G = y.tt_supercore.copy()
            G[1, 1] *= 1 + off
            with self.subTest(off=off):
                np.testing.assert_array_equal(ut3.allclose(x, ut3.UT3Supercores(y.tucker_supercore, G, y.shape), x_masks, y_masks), expected)

    def test_default_rtol_follows_the_safety_mode(self):
        """The default rtol is the tolerance that ``safety.safe`` sets, and 1e-9 in unsafe mode: a factor 1 + 1e-8 is close at 1e-7 only.
        An rtol of zero is not the default."""
        x, masks = ref.random_t3(self.rng)
        y = ut3.UT3Supercores(x.tucker_supercore, x.tt_supercore * np.array([1.0, 1 + 1e-8, 1.0])[:, None, None, None], x.shape)
        with safety.safe(rtol_double=1e-7):
            self.assertTrue(ut3.allclose(x, y, masks, masks))
            self.assertFalse(ut3.allclose(x, y, masks, masks, rtol=0.0))
        with safety.unsafe():
            self.assertFalse(ut3.allclose(x, y, masks, masks))

    def test_a_zero_tensor_and_another(self):
        """0 is close to 0, and not to another tensor however small: |X| <= rtol |X| is false."""
        x, x_masks = ref.random_t3(self.rng)
        zero = ut3.UT3Supercores(x.tucker_supercore, 0.0 * x.tt_supercore, x.shape)
        small = ut3.UT3Supercores(x.tucker_supercore, 1e-30 * x.tt_supercore, x.shape)
        self.assertTrue(ut3.allclose(zero, zero, x_masks, x_masks))
        self.assertFalse(ut3.allclose(zero, small, x_masks, x_masks))

    def test_two_forms_of_the_zero_tensor(self):
        """0 is close to 0 whatever the cores, given an ``atol``: here a bond of rank 0 in x, and a Tucker edge of rank 0 in y. A relative bound is 0 there."""
        x, x_masks = ref.random_t3(self.rng, stack=(2, 3), tt_ranks=(2, 0, 3, 3))
        y, y_masks = ref.random_t3(self.rng, stack=(2, 3), tucker_ranks=(2, 3, 0))
        self.assertTrue(np.all(ut3.allclose(x, y, x_masks, y_masks, atol=1e-10)))

    def test_boundary_legs(self):
        """The tensors are those with the legs closed or open as given, one boundary for both; an open leg is one more axis, slot k with slot k."""
        for shape, C, legs in [((4, 5, 6), (2, 3), UNEVEN_LEGS), ((4,), (2, 3), UNEVEN_LEGS), ((4, 5, 6), (), (2, 3))]:
            x, x_masks = ref.random_t3(self.rng, shape, stack=C, legs=legs)
            y, y_masks = ref.random_t3(self.rng, shape, stack=C, junk=1.0)
            y_masks = ref.with_legs_of(y_masks, x_masks)
            a, a_C, b_C = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), C, C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C),
                                      ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
                with self.subTest(name, modes=len(shape), C=C):
                    self.assert_turns_at(x, y, x_masks, y_masks, left, right)

    def test_open_legs_of_different_widths(self):
        """An open leg fits one stored wider if the same slots are real, whichever of the two is the wider one."""
        x, x_masks = ref.random_t3(self.rng, stack=(2, 3), legs=UNEVEN_LEGS)
        y, y_masks = ref.random_t3(self.rng, stack=(2, 3), n=3, r=6, N=9, junk=1.0)
        y_masks = ref.with_legs_of(y_masks, x_masks)
        self.assert_turns_at(x, y, x_masks, y_masks, 'open', 'open')
        self.assert_turns_at(y, x, y_masks, x_masks, 'open', 'open')

    def test_a_closed_leg_need_not_fit(self):
        """Only at an open leg must the same slots be real: at the other end, closed with ones, they differ."""
        x, x_masks = ref.random_t3(self.rng, legs=(2, 3))
        y, y_masks = ref.random_t3(self.rng, legs=(3, 1), junk=1.0)
        for end, boundaries in [(0, ('open', 'ones')), (-1, ('ones', 'open'))]:
            with self.subTest(boundaries=boundaries):
                self.assert_turns_at(x, y, x_masks, ref.with_legs_of(y_masks, x_masks, (end,)), *boundaries)

    def test_without_masks_every_slot_is_real(self):
        """None for the masks of either, or of both: the whole supercores of that one."""
        x, x_masks = ref.random_t3(self.rng, junk=1.0)
        y, y_masks = ref.random_t3(self.rng, junk=1.0)
        for name, mx, my in [('x', None, y_masks), ('y', x_masks, None), ('both', None, None)]:
            with self.subTest(name):
                self.assert_turns_at(x, y, mx, my)

    def test_refuses_open_legs_with_different_real_slots(self):
        """An open leg joins slot k with slot k, so two legs do not fit if as many slots are real but others, or if a slot past the width of x is real:
        in any element of the stack, here the second."""
        x, x_masks = ref.random_t3(self.rng, stack=(2,))
        y, y_masks = ref.random_t3(self.rng, stack=(2,), r=x.r + 1)
        for side, end, boundaries in [('left', 0, ('open', 'ones')), ('right', -1, ('ones', 'open'))]:
            leg = x_masks.tt_edge_mask[end, 1]
            for name, y_leg in [('other slots', np.append(np.roll(leg, 1), False)), ('a slot past the width', np.append(leg, True))]:
                tt_edge_mask = ref.with_legs_of(y_masks, x_masks).tt_edge_mask.copy()
                tt_edge_mask[end, 1] = y_leg
                other = ut3.UT3Masks(y_masks.tucker_edge_mask, tt_edge_mask)
                with self.subTest(name, side=side):
                    with self.assertRaisesRegex(ValueError, side):
                        ut3.allclose(x, y, x_masks, other, None, None, *boundaries)
                    with safety.unsafe(), self.assertRaisesRegex(ValueError, side):
                        ut3.allclose(y, x, other, x_masks, None, None, *boundaries)

    def test_refuses_an_open_leg_without_masks_that_does_not_fit(self):
        """Without masks every slot of an open leg is real, so it does not fit one with padding, whichever of the two has the masks."""
        x, masks = ref.random_t3(self.rng, legs=(2, 3))
        for side, boundaries in [('left', ('open', 'ones')), ('right', ('ones', 'open'))]:
            for mx, my in [(None, masks), (masks, None)]:
                with self.subTest(side=side, without='x' if mx is None else 'y'), self.assertRaisesRegex(ValueError, side):
                    ut3.allclose(x, x, mx, my, None, None, *boundaries)

    def test_refuses_another_shape_or_stack(self):
        """The two are tensors of one shape, in stacks of one shape: another is an error, and not the answer False."""
        x, x_masks = ref.random_t3(self.rng, stack=(2,))
        for name, options in [('shape', dict(shape=(4, 5, 7), stack=(2,))), ('stack', dict(stack=(3,))), ('a stack of one', dict(stack=(1,)))]:
            y, y_masks = ref.random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'allclose'):
                ut3.allclose(x, y, x_masks, y_masks)

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots, real or not."""
        x, masks = ref.random_t3(self.rng, legs=(2, 3))
        with self.assertRaisesRegex(ValueError, 'ut3.allclose: .*left'):
            ut3.allclose(x, x, masks, masks, left_boundary=np.ones(2))
        with self.assertRaisesRegex(ValueError, 'ut3.allclose: .*right'):
            ut3.allclose(x, x, masks, masks, right_boundary=np.ones(3))

    def test_limitation_a_vector_needs_one_width(self):
        """A limitation: with a closing vector the two padded TT widths are equal, since the vector is as wide as both legs."""
        x, masks = ref.random_t3(self.rng, r=5)
        wider, wider_masks = x.widened(r=6), masks.widened(r=6)
        for width in (5, 6):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, 'ut3.allclose'):
                ut3.allclose(x, wider, masks, wider_masks, left_boundary=np.ones(width))

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another T3 than the one they stand with are an error, for each of the two."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        other = ut3.UT3Masks(masks.tucker_edge_mask[:, :1], masks.tt_edge_mask[:, :1])        # of a stack (1,), not (2,)
        for name, mx, my in [('x', other, masks), ('y', masks, other)]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'allclose'):
                ut3.allclose(x, x, mx, my)


class TestCorewiseEqual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.x, self.masks = ref.random_t3(self.rng, (2, 3), stack=(2, 3), n=3, r=3, legs=(2, 1))

    def test_numbers(self):
        """A change of any one stored number is seen if its slot is real, and only then: without a stack, in one with two axes, and with Tucker ranks above
        the mode sizes."""
        for x, masks in [ref.random_t3(self.rng, (2, 3), n=3, r=3, legs=(2, 1)), (self.x, self.masks),
                         ref.random_t3(self.rng, (2, 3), n=5, r=3, legs=(2, 1), tucker_ranks=(3, 4))]:
            for k, real in enumerate(ref.real_slots(x.shape, x.N, masks)):
                for index in np.ndindex(*real.shape):
                    cores = [S.copy() for S in x.supercores]
                    cores[k][index] += 1.0                                       # a number that clearly differs: how fine the comparison is, is not claimed
                    with self.subTest(stack=x.stack_shape, core=k, index=index):
                        self.assertIs(ut3.corewise_equal(x, ut3.UT3Supercores(*cores, x.shape), masks, masks), not real[index])

    def test_masks(self):
        """A change of any one slot of the masks is seen, whatever the slot holds."""
        x, masks = self.x, self.masks
        for k, mask in enumerate(masks.data):
            for index in np.ndindex(*mask.shape):
                other = [m.copy() for m in masks.data]
                other[k][index] = not mask[index]
                with self.subTest(mask=k, index=index):
                    self.assertIs(ut3.corewise_equal(x, x, masks, ut3.UT3Masks(*other)), False)

    def test_sizes(self):
        """Two T3s that differ in one size are not equal, and that is an answer, not an error. The numbers and the real slots are the same, as far as
        both have them."""
        x, masks = self.x, self.masks
        (B, G), (mn, mr) = x.supercores, masks.data
        wider = lambda a, *slots: np.pad(a, [(0, 0)] * (a.ndim - len(slots)) + [(0, k) for k in slots])        # zeros after the last axes
        others = {
            'shape':           (B, G, (2, 2), mn, mr),
            'number of modes': (B[:1], G[:1], (2,), mn[:1], mr[:2]),
            'N':               (wider(B, 0, 1), G, x.shape, mn, mr),
            'n':               (wider(B, 1, 0), wider(G, 0, 1, 0), x.shape, wider(mn, 1), mr),
            'r':               (B, wider(G, 1, 0, 1), x.shape, mn, wider(mr, 1)),
            'stack':           (B[:, :1], G[:, :1], x.shape, mn[:, :1], mr[:, :1]),
            'stack axes':      (B[:, None], G[:, None], x.shape, mn[:, None], mr[:, None]),
        }
        for name, (B_y, G_y, shape, mn_y, mr_y) in others.items():
            y, y_masks = ut3.UT3Supercores(B_y, G_y, shape), ut3.UT3Masks(mn_y, mr_y)
            with self.subTest(name):
                self.assertIs(ut3.corewise_equal(x, y, masks, y_masks), False)
                self.assertIs(ut3.corewise_equal(y, x, y_masks, masks), False)

    def test_a_stack_of_one_t3(self):
        """Two copies of a T3 in a stack are not that T3 without a stack, although every number and every mask is the same."""
        x, masks = ref.random_t3(self.rng)
        y = ut3.UT3Supercores(*(np.stack([S, S], axis=1) for S in x.supercores), x.shape)
        y_masks = ut3.UT3Masks(*(np.stack([m, m], axis=1) for m in masks.data))
        self.assertIs(ut3.corewise_equal(x, y, masks, y_masks), False)
        self.assertIs(ut3.corewise_equal(y, x, y_masks, masks), False)

    def test_without_masks_every_slot_is_real(self):
        """None is the mask that is true everywhere, for either of the two."""
        x, masks = self.x, self.masks
        every = ut3.UT3Masks(*(np.ones_like(m) for m in masks.data))
        for mx, my, expected in [(None, every, True), (every, None, True), (None, None, True), (None, masks, False), (masks, None, False)]:
            with self.subTest(x_masks=str(mx), y_masks=str(my)):
                self.assertIs(ut3.corewise_equal(x, x, mx, my), expected)

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another T3 than the one they stand with are an error, for each of the two, and not the answer False."""
        x, masks = self.x, self.masks
        other = ut3.UT3Masks(masks.tucker_edge_mask[:, :1], masks.tt_edge_mask[:, :1])        # of a stack (1, 3), not (2, 3)
        for name, mx, my in [('x', other, masks), ('y', masks, other)]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'corewise_equal'):
                ut3.corewise_equal(x, x, mx, my)


if __name__ == '__main__':
    unittest.main()
