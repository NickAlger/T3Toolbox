# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``PackedVectors``: one vector for each mode, or a stack of them, held as one array.

It means the vectors ``array[i, ..., :N_i]``, of the sizes ``mode_sizes = (N_0, ..., N_{d-1})``. What the array holds past ``N_i`` is padding.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref

INPUTS = {                          # mode sizes, stack, packed width
    'no stack':         ((4, 6, 5), (), 6),
    'two stack axes':   ((4, 6, 5), (2, 3), 8),
    'one mode':         ((4,), (3,), 5),
    'a mode of size 0': ((4, 0), (2,), 5),
}


def real_slots(mode_sizes, stack, N):
    """Which entries of the array are real: ``(d,) + stack + (N,)``, true where the last index is below the mode's size."""
    return np.stack([np.broadcast_to(np.arange(N) < N_i, stack + (N,)) for N_i in mode_sizes])


def random_packed(rng, mode_sizes, stack, N):
    """Standard normal vectors, with junk of size 1e3 in the padding."""
    array = rng.standard_normal((len(mode_sizes),) + stack + (N,))
    return ut3.PackedVectors(np.where(real_slots(mode_sizes, stack, N), array, 1e3 * array), mode_sizes)


def distance_and_size(v, w):
    """``|v - w|`` and ``max(|v|, |w|)``, over the real entries of all modes and of the whole stack together."""
    a, b = (np.concatenate([u.array[i][..., :N_i].ravel() for i, N_i in enumerate(u.mode_sizes)]) for u in (v, w))
    return np.linalg.norm(a - b), max(np.linalg.norm(a), np.linalg.norm(b))


class TestValidate(unittest.TestCase):
    """``validate`` runs when the object is made."""

    def test_mode_sizes_are_kept_as_a_tuple_of_ints(self):
        """Any sequence of integers from 0 to N is taken, and kept as a tuple of Python ints, which jax can hash."""
        for name, sizes in [('tuple', (0, 5)), ('list', [0, 5]), ('array', np.array([0, 5]))]:
            v = ut3.PackedVectors(np.ones((2, 3, 5)), sizes)
            with self.subTest(name):
                self.assertEqual(v.mode_sizes, (0, 5))
                self.assertEqual([type(v.mode_sizes)] + [type(n) for n in v.mode_sizes], [tuple, int, int])

    def test_refuses(self):
        """An array of at least one mode and an edge, and for each mode an integer size from 0 to N: anything else is an error, in every mode."""
        array = np.ones((2, 3, 5))
        for name, error, bad_array, sizes in [
            ('a list of vectors', TypeError,  [np.ones(4), np.ones(5)], (4, 5)),
            ('a number',          TypeError,  1.0,                      (4, 5)),
            ('no edge',           ValueError, np.ones(2),               (1, 1)),
            ('no mode',           ValueError, np.ones((0, 5)),          ()),
            ('too few sizes',     ValueError, array,                    (4,)),
            ('too many sizes',    ValueError, array,                    (4, 5, 5)),
            ('a size above N',    ValueError, array,                    (4, 6)),
            ('a negative size',   ValueError, array,                    (-1, 5)),
            ('a size not whole',  TypeError,  array,                    (4.5, 5)),
            ('one size for all',  TypeError,  array,                    5),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'PackedVectors'):
                    ut3.PackedVectors(bad_array, sizes)
                with safety.unsafe(), self.assertRaisesRegex(error, 'PackedVectors'):
                    ut3.PackedVectors(bad_array, sizes)


class TestSizes(unittest.TestCase):
    def test_d_and_N(self):
        """d is the number of modes and N the packed width, whatever the mode sizes and the stack."""
        v = ut3.PackedVectors(np.ones((3, 2, 4, 7)), (4, 6, 5))
        self.assertEqual((v.d, v.N), (3, 7))


class TestRepr(unittest.TestCase):
    def test_names_the_sizes_and_not_the_values(self):
        """It shows the mode sizes, the width and the array's shape, and no entry of the array."""
        text = repr(ut3.PackedVectors(np.full((3, 2, 7), 1234.5), (4, 6, 5)))
        for part in ('PackedVectors', '(4, 6, 5)', '(3, 2, 7)'):
            self.assertIn(part, text)
        self.assertRegex(text, r'\bN\W+7\b')
        self.assertNotIn('1234', text)


class TestPack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Vector i stands in array[i, ..., :N_i], and N_i is mode size i. The width is the one given, or the largest N_i."""
        for name, (sizes, stack, N) in INPUTS.items():
            vectors = [self.rng.standard_normal(stack + (N_i,)) for N_i in sizes]
            for given, width in [(None, max(sizes)), (N, N)]:
                for container in (list, tuple):
                    with self.subTest(name, N=given, container=container.__name__):
                        v = ut3.PackedVectors.pack(container(vectors), N=given)
                        self.assertEqual(v.mode_sizes, sizes)
                        self.assertEqual(v.array.shape, (len(sizes),) + stack + (width,))
                        for i, N_i in enumerate(sizes):
                            ref.assert_close(v.array[i][..., :N_i], vectors[i])

    def test_jets_of_different_sizes(self):
        """The len(order) leading axes hold the coefficients of a polynomial, of a size that may differ by mode. Each is brought to its largest size
        over the modes, and the coefficients that a mode did not have are zero."""
        for order, jets in [((2,), [(3,), (1,), (2,)]), ((1, 2), [(2, 1), (1, 3), (1, 2)])]:
            vectors = [self.rng.standard_normal(F_i + (2, N_i)) for F_i, N_i in zip(jets, (4, 6, 5))]
            v = ut3.PackedVectors.pack(vectors, 7, order)
            P = tuple(np.max(jets, axis=0))
            self.assertEqual((v.array.shape, v.mode_sizes), ((3,) + P + (2, 7), (4, 6, 5)))
            for i, (F_i, N_i) in enumerate(zip(jets, v.mode_sizes)):
                expected = np.zeros(P + (2, N_i))
                expected[tuple(slice(k) for k in F_i)] = vectors[i]
                with self.subTest(order=order, mode=i):
                    ref.assert_close(v.array[i][..., :N_i], expected)

    def test_a_new_array(self):
        """Writing into the packed array leaves the vectors as they were, also where there is nothing to pad."""
        vector = self.rng.standard_normal((3, 4))
        self.assertFalse(np.shares_memory(ut3.PackedVectors.pack([vector]).array, vector))

    def test_refuses(self):
        """The vectors are a tuple or a list of at least one array, which agree in all axes but the jet axes and the last; N is no less than any N_i;
        the order is a tuple of integers >= 0. Anything else is an error, in every mode: stacks (3,) and (1,) are not broadcast."""
        y = [np.ones((3, 4)), np.ones((3, 5))]
        for name, error, vectors, options in [
            ('one array',                       TypeError,  np.ones((2, 3, 5)),                     {}),
            ('packed already',                  TypeError,  ut3.PackedVectors.pack(y),              {}),
            ('a dictionary',                    TypeError,  {0: y[0], 1: y[1]},                     {}),
            ('a vector that is a list',         TypeError,  [[1.0, 2.0], [3.0]],                    {}),
            ('no vector',                       ValueError, [],                                     {}),
            ('a number for a vector',           ValueError, [1.0, 2.0],                             {}),
            ('stacks that differ',              ValueError, [np.ones((3, 4)), np.ones((1, 4))],     {}),
            ('a stack on one vector only',      ValueError, [np.ones((3, 4)), np.ones(4)],          {}),
            ('stacks that differ, beside jets', ValueError, [np.ones((2, 3, 4)), np.ones((1, 1, 4))], dict(order=(1,))),
            ('more jet axes than there are',    ValueError, y,                                      dict(order=(1, 1))),
            ('N below the largest size',        ValueError, y,                                      dict(N=4)),
            ('N not whole',                     TypeError,  y,                                      dict(N=5.5)),
            ('order a number',                  TypeError,  y,                                      dict(order=1)),
            ('order negative',                  ValueError, y,                                      dict(order=(-1,))),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'PackedVectors.pack'):
                    ut3.PackedVectors.pack(vectors, **options)
                with safety.unsafe(), self.assertRaisesRegex(error, 'PackedVectors.pack'):
                    ut3.PackedVectors.pack(vectors, **options)


class TestUnpack(unittest.TestCase):
    def test_definition(self):
        """Vector i is array[i, ..., :N_i]."""
        rng = np.random.default_rng(1)
        for name, (sizes, stack, N) in INPUTS.items():
            v = random_packed(rng, sizes, stack, N)
            vectors = v.unpack()
            with self.subTest(name):
                self.assertEqual(len(vectors), len(sizes))
                for i, N_i in enumerate(sizes):
                    ref.assert_close(vectors[i], v.array[i][..., :N_i])


class TestAllclose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """|v - w| <= rtol max(|v|, |w|), one answer for all modes and the whole stack: tried at rtol a millionth below and above
        |v - w| / max(|v|, |w|), where it turns from False to True. The packed widths differ."""
        for name, (sizes, stack, N) in INPUTS.items():
            v, w = random_packed(self.rng, sizes, stack, N), random_packed(self.rng, sizes, stack, N + 2)
            distance, size = distance_and_size(v, w)
            for x, y in [(v, w), (w, v)]:                                       # the larger of the two on either side
                for near, expected in [(1 - 1e-6, False), (1 + 1e-6, True)]:
                    with self.subTest(name, first='v' if x is v else 'w', near=near):
                        answer = x.allclose(y, rtol=near * distance / size)
                        self.assertEqual(np.shape(answer), ())
                        self.assertEqual(bool(answer), expected)

    def test_atol(self):
        """|v - w| <= atol + rtol max(|v|, |w|): atol alone, and with an rtol that gives half of the bound."""
        v, w = (random_packed(self.rng, (4, 6, 5), (2, 3), 8) for _ in range(2))
        distance, size = distance_and_size(v, w)
        for near, expected in [(1 - 1e-6, False), (1 + 1e-6, True)]:
            with self.subTest(near=near):
                self.assertEqual(bool(v.allclose(w, 0.0, near * distance)), expected)
                self.assertEqual(bool(v.allclose(w, near * distance / size / 2, near * distance / 2)), expected)

    def test_default_rtol(self):
        """By default rtol is the tolerance that ``safety.safe`` sets, and 1e-9 where it sets none. An rtol of zero is not the default."""
        v = random_packed(self.rng, (4, 6, 5), (2,), 8)
        near, far = (ut3.PackedVectors((1 + off) * v.array, v.mode_sizes) for off in (1e-10, 1e-8))
        self.assertTrue(v.allclose(near))
        self.assertFalse(v.allclose(far))
        with safety.safe(rtol_double=1e-7):
            self.assertTrue(v.allclose(far))
            self.assertFalse(v.allclose(far, rtol=0.0))
        with safety.unsafe():
            self.assertTrue(v.allclose(near))
            self.assertFalse(v.allclose(far))

    def test_default_atol(self):
        """By default atol is zero, so sizes are compared only with each other: 0 is close to 0, and not to vectors of size 1e-30."""
        v = random_packed(self.rng, (4, 6, 5), (2,), 8)
        zero, tiny = (ut3.PackedVectors(np.where(real_slots((4, 6, 5), (2,), 8), a * v.array, v.array), v.mode_sizes) for a in (0.0, 1e-30))
        self.assertTrue(zero.allclose(zero))
        self.assertFalse(zero.allclose(tiny))
        self.assertFalse(tiny.allclose(zero))

    @unittest.expectedFailure   # True, True: the sizes are computed from squares, which overflow to inf and underflow to 0
    def test_very_large_and_very_small(self):
        """A vector and twice the vector are not close, whatever their size: here at 1e200 and at 1e-200."""
        v = random_packed(self.rng, (4, 6, 5), (2,), 8)
        for size in (1e200, 1e-200):
            big, twice = (ut3.PackedVectors(np.where(real_slots((4, 6, 5), (2,), 8), a * size * v.array, v.array), v.mode_sizes) for a in (1.0, 2.0))
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                self.assertFalse(big.allclose(twice))

    def test_refuses(self):
        """The other is a PackedVectors of the same mode sizes and the same stack: anything else is an error in every mode, and not the answer
        False."""
        v = ut3.PackedVectors(np.ones((2, 3, 5)), (4, 5))
        for name, error, other in [
            ('a list of vectors', TypeError,  [np.ones((3, 4)), np.ones((3, 5))]),
            ('an array',          TypeError,  np.ones((2, 3, 5))),
            ('a mode size',       ValueError, ut3.PackedVectors(np.ones((2, 3, 5)), (3, 5))),
            ('number of modes',   ValueError, ut3.PackedVectors(np.ones((1, 3, 5)), (4,))),
            ('stack',             ValueError, ut3.PackedVectors(np.ones((2, 1, 5)), (4, 5))),
            ('stack axes',        ValueError, ut3.PackedVectors(np.ones((2, 5)), (4, 5))),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'PackedVectors.allclose'):
                    v.allclose(other)
                with safety.unsafe(), self.assertRaisesRegex(error, 'PackedVectors.allclose'):
                    v.allclose(other)


class TestCorewiseEqual(unittest.TestCase):
    def test_numbers(self):
        """A change of any one stored number is seen if its slot is real, and only then."""
        rng = np.random.default_rng(3)
        for name, (sizes, stack, N) in INPUTS.items():
            v, real = random_packed(rng, sizes, stack, N), real_slots(sizes, stack, N)
            for index in np.ndindex(*real.shape):
                array = v.array.copy()
                array[index] += 1.0                                             # clearly another number: how fine the comparison is, is not claimed
                with self.subTest(name, index=index):
                    self.assertIs(v.corewise_equal(ut3.PackedVectors(array, sizes)), not real[index])

    def test_sizes_and_other_types(self):
        """What differs in a size, the packed width included, or is no PackedVectors is not equal: an answer, not an error."""
        array = np.ones((2, 1, 5))
        v = ut3.PackedVectors(array, (4, 5))
        for name, other in [
            ('a mode size',       ut3.PackedVectors(array, (3, 5))),
            ('number of modes',   ut3.PackedVectors(array[:1], (4,))),
            ('N',                 ut3.PackedVectors(np.ones((2, 1, 6)), (4, 5))),
            ('stack',             ut3.PackedVectors(np.ones((2, 3, 5)), (4, 5))),
            ('stack axes',        ut3.PackedVectors(array[:, 0], (4, 5))),
            ('an array',          array),
            ('a list of vectors', [array[0, :, :4], array[1]]),
            ('None',              None),
        ]:
            with self.subTest(name):
                self.assertIs(v.corewise_equal(other), False)
                if isinstance(other, ut3.PackedVectors):
                    self.assertIs(other.corewise_equal(v), False)


class TestEquality(unittest.TestCase):
    def test_equality_is_not_defined(self):
        """There are two kinds of equal, ``allclose`` and ``corewise_equal``: ``==`` between two objects is an error, and so is a hash."""
        v, w = (ut3.PackedVectors(np.ones((2, 5)), (4, 5)) for _ in range(2))
        with self.assertRaisesRegex(TypeError, 'PackedVectors'):
            v == w
        with self.assertRaisesRegex(TypeError, 'PackedVectors'):
            hash(v)


if __name__ == '__main__':
    unittest.main()
