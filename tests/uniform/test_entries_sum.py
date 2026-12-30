# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Entries of the tensor of a uniform T3, and the sum of all of them.

With ``T_ab`` the tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one, zero where a slot is not real:

- ``entries`` at a multi-index ``i = (i_0, ..., i_(d-1))`` is ``sum_ab u_a T_ab[i] v_b``, or keeps ``a`` or ``b`` as an axis of length ``r``;
- ``sum`` is ``sum_i sum_ab T_ab[i]``.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

INPUTS = {
    'no stack':                      dict(),
    'two stack axes':                dict(stack=(2, 3)),
    'one mode':                      dict(shape=(4,), stack=(2,), N=6),
    'Tucker ranks above the modes':  dict(shape=(3, 2, 4), n=7, tucker_ranks=6),
    'a mode as wide as the store':   dict(shape=(6, 5, 4), N=6),
    'a bond of rank 0 in element 0': dict(stack=(2,), tt_ranks=np.array([[2, 2], [0, 3], [3, 2], [3, 1]])),
}


def at_slots(x, masks, index):
    """``T_ab[i]`` for each multi-index of ``index`` and each stack element, ``W + C + (r, r)``."""
    out = np.zeros(index.shape[1:] + x.stack_shape + (x.r, x.r))
    for c in np.ndindex(x.stack_shape):
        T = ref.dense_element(x, masks, c, 'open', 'open')                              # (real slots a,) + shape + (real slots b,)
        real = np.ix_(masks.tt_edge_mask[(0,) + c], masks.tt_edge_mask[(-1,) + c])
        out[(...,) + c + real] = np.moveaxis(T[(slice(None),) + tuple(index)], 0, -2)   # W + (a, b)
    return out


def modes_first(T, stack):
    """``stack + shape`` as ``shape + stack``: the entries of every tensor of the stack at the multi-indices ``np.indices(shape)``."""
    return np.moveaxis(T, range(len(stack)), range(-len(stack), 0))


# The tensor's shape, the samples W and the stack C, for the tests of the legs
LEG_CASES = [((4, 5, 6), (2, 4), (3, 2)), ((4, 5, 6), (), (2,)), ((4,), (3,), ())]


class TestEntries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """At all multi-indices of the tensor, the entries are the tensor."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                assert_close(ut3.entries(x, np.indices(x.shape), masks), modes_first(ref.dense(x, masks), x.stack_shape))

    def test_one_multi_index(self):
        """An index without sample axes, (d,): one entry of each tensor of the stack."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                x, masks = ref.random_t3(self.rng, stack=stack)
                assert_close(ut3.entries(x, np.array([3, 1, 4]), masks), ref.dense(x, masks)[..., 3, 1, 4])

    def test_no_samples(self):
        """W = (0,): an array without entries, whose other axes are those of any other W."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        self.assertEqual(ut3.entries(x, np.zeros((3, 0), dtype=int), masks, 'open').shape, (0, 2, x.r))

    def test_negative_coordinates_count_from_the_end_of_the_mode(self):
        """Coordinate i - N_i is coordinate i, with N_i the size of the mode and not the width stored. The caller's index stays as it was."""
        x, masks = ref.random_t3(self.rng, stack=(2,), N=8)
        from_the_end = np.indices(x.shape) - np.reshape(x.shape, (3, 1, 1, 1))
        assert_close(ut3.entries(x, from_the_end, masks), modes_first(ref.dense(x, masks), (2,)))
        self.assertTrue(np.array_equal(from_the_end, np.indices(x.shape) - np.reshape(x.shape, (3, 1, 1, 1))))
        middle_from_the_end = np.indices(x.shape)
        middle_from_the_end[1] -= x.shape[1]                                            # one mode counted from its end, the others from the start
        assert_close(ut3.entries(x, middle_from_the_end, masks), modes_first(ref.dense(x, masks), (2,)))

    def test_boundary_vectors(self):
        """sum_ab u_a T_ab[i] v_b, with one vector for all or one for each sample and stack element, W + C + (r,)."""
        for shape, W, C in LEG_CASES:
            x, masks = ref.random_t3(self.rng, shape, C)
            index = np.stack([self.rng.integers(0, N_i, W) for N_i in shape])
            T_ab = at_slots(x, masks, index)
            a, (a_WC, b_WC) = self.rng.standard_normal(x.r), self.rng.standard_normal((2,) + W + C + (x.r,))
            ones = np.ones(x.r)
            for name, left, right, u, v in [('left vector', a, 'ones', a, ones), ('right vector', 'ones', a, ones, a),
                                            ('a vector for each', a_WC, b_WC, a_WC, b_WC)]:
                with self.subTest(name, d=len(shape), W=W, C=C):
                    assert_close(ut3.entries(x, index, masks, left, right), np.einsum('...ab,...a,...b->...', T_ab, u, v))

    def test_boundary_message(self):
        """A message closes a leg with its plain part, zero if it has none; its other parts are not read."""
        W, C = (4,), (2, 3)
        x, masks = ref.random_t3(self.rng, stack=C)
        index = np.stack([self.rng.integers(0, N_i, W) for N_i in x.shape])
        a, b, other = self.rng.standard_normal((3,) + W + C + (x.r,))
        z = ut3.entries(x, index, masks, BoundaryMessage(a, dot=other), BoundaryMessage(b, tilde=other))
        assert_close(z, np.einsum('...ab,...a,...b->...', at_slots(x, masks, index), a, b))
        assert_close(ut3.entries(x, index, masks, BoundaryMessage(dot=other)), np.zeros(W + C), scale=1.0)

    def test_open_legs(self):
        """An open leg is an axis at the end of the result, the left one first, whatever closes the other leg.
        Compared at the real slots of each stack element."""
        for shape, W, C in LEG_CASES:
            x, masks = ref.random_t3(self.rng, shape, C)
            index = np.stack([self.rng.integers(0, N_i, W) for N_i in shape])
            T_ab = at_slots(x, masks, index)
            a, (a_WC, b_WC) = self.rng.standard_normal(x.r), self.rng.standard_normal((2,) + W + C + (x.r,))
            left_real, right_real = masks.tt_edge_mask[0], masks.tt_edge_mask[-1]
            for name, b, vector in [('one vector', a, a), ('a vector for each', a_WC, a_WC), ('a message', BoundaryMessage(a_WC), a_WC)]:
                with self.subTest(name, d=len(shape), W=W, C=C):
                    z = ut3.entries(x, index, masks, 'open', b)
                    assert_close(np.where(left_real, z, 0.0), np.einsum('...ab,...b->...a', T_ab, vector))
                    z = ut3.entries(x, index, masks, b, 'open')
                    assert_close(np.where(right_real, z, 0.0), np.einsum('...ab,...a->...b', T_ab, vector))
            with self.subTest('both open', d=len(shape), W=W, C=C):
                z = ut3.entries(x, index, masks, 'open', 'open')
                assert_close(np.where(left_real[..., :, None] & right_real[..., None, :], z, 0.0), T_ab)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the entries of the whole supercores' tensor."""
        x, _ = ref.random_t3(self.rng, stack=(2,), junk=1.0)
        assert_close(ut3.entries(x, np.indices(x.shape), None), modes_first(ref.dense(x, None), (2,)))

    def test_refuses_a_coordinate_out_of_range(self):
        """In each mode -N_i <= i < N_i, also where the arrays store more than N_i."""
        x, masks = ref.random_t3(self.rng, N=8)
        for mode, N_i in enumerate(x.shape):
            for coordinate in (N_i, -N_i - 1):
                index = np.zeros((3, 4), dtype=int)
                index[mode, 2] = coordinate
                with self.subTest(mode=mode, coordinate=coordinate), self.assertRaisesRegex(IndexError, '^entries: index'):
                    ut3.entries(x, index, masks)

    def test_refuses_what_is_not_an_index(self):
        """The index is one array of integers with a row for each mode."""
        x, masks = ref.random_t3(self.rng)
        index = np.zeros((3, 4), dtype=int)
        for name, wrong, error in [('one row for all modes', index[:1], ValueError), ('a row too many', np.zeros((4, 4), dtype=int), ValueError),
                                   ('real numbers', index.astype(float), ValueError), ('booleans', index.astype(bool), ValueError),
                                   ('a tuple of arrays', tuple(index), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'index'):
                ut3.entries(x, wrong, masks)

    def test_refuses_a_vector_of_another_shape(self):
        """A closing vector has an entry for each of the r slots, real or not; more than one vector is one for each sample and stack element."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        index = np.zeros((3, 4), dtype=int)
        for name, wrong in [('another width', np.ones(x.r - 1)), ('one for each stack element', np.ones((2, x.r))), ('C + W', np.ones((2, 4, x.r)))]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'left'):
                    ut3.entries(x, index, masks, incoming_left=wrong)
                with self.assertRaisesRegex(ValueError, 'right'):
                    ut3.entries(x, index, masks, incoming_right=wrong)


class TestSum(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The sum of all entries of each tensor of the stack."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                T = ref.dense(x, masks)
                assert_close(ut3.sum(x, masks), T.sum(axis=tuple(range(len(x.stack_shape), T.ndim))))

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the sum of the whole supercores' tensor, within the mode sizes."""
        x, _ = ref.random_t3(self.rng, stack=(2,), N=8, junk=1.0)
        assert_close(ut3.sum(x, None), ref.dense(x, None).sum(axis=(1, 2, 3)))


if __name__ == '__main__':
    unittest.main()
