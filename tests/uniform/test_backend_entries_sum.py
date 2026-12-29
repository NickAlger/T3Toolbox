# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's entries of a uniform T3, and the sum of all of them.

These functions take the two supercores, and neither masks nor mode sizes: every entry of the arrays is real, and the tensor has mode size ``N`` in
every mode. With ``T_ab`` that tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one:

- ``ut3_entries`` at a multi-index ``i = (i_0, ..., i_(d-1))`` is ``sum_ab u_a T_ab[i] v_b``, or keeps ``a`` or ``b`` as an axis;
- ``ut3_full_sum`` is ``sum_i sum_ab T_ab[i]``.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.ut3_sampling import ut3_entries, ut3_full_sum

INPUTS = {
    'no stack':                  dict(),
    'two stack axes':            dict(stack=(2, 3)),
    'one mode':                  dict(d=1, stack=(2,)),
    'more slots than the modes': dict(n=6, stack=(2,)),
}


def random_cores(rng, d=3, stack=(), n=2, N=4, r=5):
    """``(tucker_supercore, tt_supercore)`` of shapes ``(d,) + stack + (n, N)`` and ``(d,) + stack + (r, n, r)``."""
    return rng.standard_normal((d,) + stack + (n, N)), rng.standard_normal((d,) + stack + (r, n, r))


def as_t3(cores):
    """The cores as the reference module takes them: every mode of size ``N``."""
    d, N = cores[0].shape[0], cores[0].shape[-1]
    return ut3.UT3Supercores(*cores, (N,) * d)


def modes_first(T, stack):
    """``stack + shape`` as ``shape + stack``: the entries of every tensor of the stack at the multi-indices ``np.indices(shape)``."""
    return np.moveaxis(T, range(len(stack)), range(-len(stack), 0))


def at_slots(x, index):
    """``T_ab[i]`` for each multi-index of ``index`` and each stack element, ``W + C + (r, r)``."""
    C, d = x.stack_shape, x.d
    T = np.stack([ref.dense_element(x, None, c, 'open', 'open') for c in np.ndindex(C)]).reshape(C + (x.r,) + x.shape + (x.r,))
    return np.moveaxis(T, range(len(C) + 1, len(C) + 1 + d), range(d))[tuple(index)]


# The number of modes, the samples W and the stack C, for the tests of the legs
LEG_CASES = [(3, (2, 4), (3, 2)), (3, (), (2,)), (1, (3,), ())]


class TestUt3Entries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """At all multi-indices of the tensor, the entries are the tensor."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x = as_t3(random_cores(self.rng, **options))
                assert_close(ut3_entries(x.supercores, np.indices(x.shape)), modes_first(ref.dense(x, None), x.stack_shape))

    def test_one_multi_index(self):
        """An index without sample axes, (d,): one entry of each tensor of the stack."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                x = as_t3(random_cores(self.rng, stack=stack))
                assert_close(ut3_entries(x.supercores, np.array([3, 1, 2])), ref.dense(x, None)[..., 3, 1, 2])

    def test_no_samples(self):
        """W = (0,): an array without entries, whose other axes are those of any other W."""
        cores = random_cores(self.rng, stack=(2,), r=5)
        self.assertEqual(ut3_entries(cores, np.zeros((3, 0), dtype=int), 'open').shape, (0, 2, 5))

    def test_negative_coordinates_count_from_the_width(self):
        """Coordinate i - N is coordinate i. The caller's index stays as it was."""
        x = as_t3(random_cores(self.rng, stack=(2,)))
        from_the_end = np.indices(x.shape) - x.N
        assert_close(ut3_entries(x.supercores, from_the_end), modes_first(ref.dense(x, None), (2,)))
        self.assertTrue(np.array_equal(from_the_end, np.indices(x.shape) - x.N))
        middle_from_the_end = np.indices(x.shape)
        middle_from_the_end[1] -= x.N                                                   # one mode counted from the end, the others from the start
        assert_close(ut3_entries(x.supercores, middle_from_the_end), modes_first(ref.dense(x, None), (2,)))

    def test_boundary_vectors(self):
        """sum_ab u_a T_ab[i] v_b, with one vector for all or one for each sample and stack element, W + C + (r,)."""
        for d, W, C in LEG_CASES:
            x = as_t3(random_cores(self.rng, d, C))
            index = self.rng.integers(0, x.N, (d,) + W)
            T_ab = at_slots(x, index)
            a, (a_WC, b_WC) = self.rng.standard_normal(x.r), self.rng.standard_normal((2,) + W + C + (x.r,))
            ones = np.ones(x.r)
            for name, left, right, u, v in [('left vector', a, 'ones', a, ones), ('right vector', 'ones', a, ones, a),
                                            ('a vector for each', a_WC, b_WC, a_WC, b_WC)]:
                with self.subTest(name, d=d, W=W, C=C):
                    assert_close(ut3_entries(x.supercores, index, left, right), np.einsum('...ab,...a,...b->...', T_ab, u, v))

    def test_boundary_message(self):
        """A message closes a leg with its plain part, zero if it has none; its other parts are not read."""
        W, C = (4,), (2, 3)
        x = as_t3(random_cores(self.rng, stack=C))
        index = self.rng.integers(0, x.N, (3,) + W)
        a, b, other = self.rng.standard_normal((3,) + W + C + (x.r,))
        z = ut3_entries(x.supercores, index, BoundaryMessage(a, dot=other), BoundaryMessage(b, tilde=other))
        assert_close(z, np.einsum('...ab,...a,...b->...', at_slots(x, index), a, b))
        assert_close(ut3_entries(x.supercores, index, BoundaryMessage(dot=other)), np.zeros(W + C), scale=1.0)

    def test_open_legs(self):
        """An open leg is an axis at the end of the result, the left one first, whatever closes the other leg."""
        for d, W, C in LEG_CASES:
            x = as_t3(random_cores(self.rng, d, C))
            index = self.rng.integers(0, x.N, (d,) + W)
            T_ab = at_slots(x, index)
            a, (a_WC, b_WC) = self.rng.standard_normal(x.r), self.rng.standard_normal((2,) + W + C + (x.r,))
            for name, b, vector in [('one vector', a, a), ('a vector for each', a_WC, a_WC), ('a message', BoundaryMessage(a_WC), a_WC)]:
                with self.subTest(name, d=d, W=W, C=C):
                    assert_close(ut3_entries(x.supercores, index, 'open', b), np.einsum('...ab,...b->...a', T_ab, vector))
                    assert_close(ut3_entries(x.supercores, index, b, 'open'), np.einsum('...ab,...a->...b', T_ab, vector))
            with self.subTest('both open', d=d, W=W, C=C):
                assert_close(ut3_entries(x.supercores, index, 'open', 'open'), T_ab)

    def test_refuses_a_coordinate_out_of_range(self):
        """In each mode -N <= i < N."""
        cores = random_cores(self.rng, N=4)
        for mode in range(3):
            for coordinate in (4, -5):
                index = np.zeros((3, 4), dtype=int)
                index[mode, 2] = coordinate
                with self.subTest(mode=mode, coordinate=coordinate), self.assertRaises(IndexError):
                    ut3_entries(cores, index)

    def test_refuses_what_is_not_an_index(self):
        """The index is one array of integers with a row for each mode."""
        cores = random_cores(self.rng)
        index = np.zeros((3, 4), dtype=int)
        for name, wrong, error in [('one row for all modes', index[:1], ValueError), ('a row too many', np.zeros((4, 4), dtype=int), ValueError),
                                   ('real numbers', index.astype(float), ValueError), ('booleans', index.astype(bool), ValueError),
                                   ('a tuple of arrays', tuple(index), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'index'):
                ut3_entries(cores, wrong)

    def test_refuses_a_vector_of_another_shape(self):
        """A closing vector has an entry for each of the r slots; more than one vector is one for each sample and stack element."""
        cores = random_cores(self.rng, stack=(2,), r=5)
        index = np.zeros((3, 4), dtype=int)
        for name, wrong in [('another width', np.ones(4)), ('one for each stack element', np.ones((2, 5))), ('C + W', np.ones((2, 4, 5)))]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'left'):
                    ut3_entries(cores, index, incoming_left=wrong)
                with self.assertRaisesRegex(ValueError, 'right'):
                    ut3_entries(cores, index, incoming_right=wrong)


class TestUt3FullSum(unittest.TestCase):
    def test_definition(self):
        """The sum of all entries of each tensor of the stack, N in every mode."""
        rng = np.random.default_rng(1)
        for name, options in INPUTS.items():
            with self.subTest(name):
                x = as_t3(random_cores(rng, **options))
                T = ref.dense(x, None)
                assert_close(ut3_full_sum(x.supercores), T.sum(axis=tuple(range(len(x.stack_shape), T.ndim))))


if __name__ == '__main__':
    unittest.main()
