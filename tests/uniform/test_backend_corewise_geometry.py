# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend of the flat geometry of the core space: the sum of a point and a vector, its masks, and the projection onto the shared vectors.

A vector ``(dB, dG)`` of the core space has the layout of the point's supercores ``(B, G)``, with a stack ``K`` between the mode axis and the point's own
stack ``C``.

- ``ut3_corewise_add`` is ``(B + dB, G + dG)`` for each of the ``K`` vectors. It takes no masks, so every entry counts;
- ``ut3_corewise_add_masks`` are the masks of those ``K`` points, the point's own at each;
- ``ufv_share_tucker_coordinates_corewise`` is the orthogonal projection, in the dot of the entries, onto the vectors whose Tucker cores are equal within
  each group of modes: each becomes the mean of its group, and ``dG`` stays.
"""
import unittest

import numpy as np

import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.sharing import ufv_share_tucker_coordinates_corewise
from t3toolbox.backend.algebra.ut3_masking import ut3_corewise_add_masks
from t3toolbox.backend.algebra.ut3_operations import ut3_corewise_add

STACKS = [((), ()), ((), (4, 2)), ((2, 3), ()), ((2, 3), (4,)), ((2,), (2,))]               # C, K


class TestUt3CorewiseAdd(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def random_arrays(self, stack, d=3, N=6):
        """A pair of arrays with the layout of supercores, ``n = 4, r = 5``."""
        return self.rng.standard_normal((d,) + stack + (4, N)), self.rng.standard_normal((d,) + stack + (5, 4, 5))

    def test_definition(self):
        """Element k + c is the point c plus the vector k + c."""
        for d, C, K, N in [(3, C, K, 6) for C, K in STACKS] + [(1, (2,), (3,), 6), (3, (2,), (3,), 2)]:       # N = 2: a Tucker rank above the modes
            with self.subTest(d=d, C=C, K=K, N=N):
                cores, directions = self.random_arrays(C, d, N), self.random_arrays(K + C, d, N)
                result = ut3_corewise_add(cores, directions)
                self.assertEqual([A.shape for A in result], [dA.shape for dA in directions])
                for i, k, c in np.ndindex(d, int(np.prod(K)), int(np.prod(C))):
                    k, c = np.unravel_index(k, K) if K else (), np.unravel_index(c, C) if C else ()
                    for S, A, dA in zip(result, cores, directions):
                        assert_close(S[(i, *k, *c)], A[(i, *c)] + dA[(i, *k, *c)])

    def test_refuses_what_does_not_fit(self):
        """Directions that differ in one size from the cores, where numpy would broadcast."""
        B, G = self.random_arrays((2, 3))
        dB, dG = self.random_arrays((4, 2, 3))
        for name, directions in [('d of one',               (dB[:1], dG[:1])),
                                 ('a stack C of size one',  (dB[:, :, :1], dG[:, :, :1])),
                                 ('no stack C',             (dB[:, 0, 0, 0], dG[:, 0, 0, 0])),
                                 ('two stacks K',           (dB, dG[:, :1])),
                                 ('N of one',               (dB[..., :1], dG)),
                                 ('n of one in dB',         (dB[..., :1, :], dG)),
                                 ('n of one in dG',         (dB, dG[..., :1, :])),
                                 ('the left r of one',      (dB, dG[..., :1, :, :])),
                                 ('the right r of one',     (dB, dG[..., :1]))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_corewise_add'):
                ut3_corewise_add((B, G), directions)


class TestUt3CorewiseAddMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The masks of the point c at each place k + c."""
        for C, K in STACKS:
            _, masks = ref.random_t3(self.rng, stack=C)
            for given in (K, list(K)):
                with self.subTest(C=C, K=str(given)):
                    result = ut3_corewise_add_masks(masks.data, given)
                    self.assertEqual([m.shape for m in result], [m.shape[:1] + K + m.shape[1:] for m in masks.data])
                    for k in np.ndindex(*K):
                        for m, expected in zip(result, masks.data):
                            np.testing.assert_array_equal(m[(slice(None), *k)], expected)

    def test_refuses_masks_that_do_not_fit(self):
        """As many bonds as modes, two stacks, numbers, and none."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3))
        mn, mr = masks.data
        for name, given, error in [('as many bonds as modes', (mn, mr[1:]), ValueError), ('two stacks', (mn, mr[:, 1:]), ValueError),
                                   ('numbers', (mn, 1.0 * mr), ValueError), ('none', None, TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'ut3_corewise_add_masks'):
                ut3_corewise_add_masks(given, (4,))


class TestUfvShareTuckerCoordinatesCorewise(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def random_input(self, shape, sharing, S):
        """A vector for each element of a stack S of points, the masks of its legs, equal within each group, and which entries are real."""
        x, masks = ref.random_t3(self.rng, shape, S, junk=1.0)
        _, masks = ref.tied(x, masks, sharing)
        mn, mr = masks.data
        v = ref.random_corewise_vector(self.rng, x, masks)
        return v.coordinates, (mn, mn, mr[:-1], mr[1:]), ref.real_slots(shape, x.N, masks)

    def test_definition(self):
        """At each mode the mean of dB over its group; dG as given."""
        for name, shape, sharing, groups, S in [('modes that are apart',        (4, 5, 4), 'aba', ((0, 2), (1,)), ()),
                                                ('two groups, one of three',    (4, 4, 5, 4, 5), 'aabab', ((0, 1, 3), (2, 4)), (2, 3)),
                                                ('no two modes in one group',   (4, 5, 4), 'abc', ((0,), (1,), (2,)), (2,)),
                                                ('one mode',                    (4,), 'a', ((0,),), (2,)),
                                                ('Tucker ranks above the modes', (1, 2, 1), 'aba', ((0, 2), (1,)), (2, 3))]:
            with self.subTest(name):
                (dB, dG), masks, (real_B, real_G) = self.random_input(shape, sharing, S)
                new_dB, new_dG = ufv_share_tucker_coordinates_corewise((dB, dG), shape, masks, groups)
                real = lambda A, slots: np.where(slots, A, 0.0)
                for group in groups:
                    mean = np.mean(real(dB, real_B)[list(group)], axis=0)
                    for i in group:
                        assert_close(real(new_dB, real_B)[i], mean)
                assert_close(real(new_dG, real_G), real(dG, real_G))

    def test_refuses_what_does_not_fit(self):
        """A group with other Tucker slots, as many, at one mode in one element of the stack; each of the four masks with one slot too few; and none."""
        shape, groups = (4, 4, 5, 4, 5), ((0, 1, 3), (2, 4))
        coordinates, masks, _ = self.random_input(shape, 'aabab', (2, 3))
        for name, mode in [('the third mode of a group', 3), ('the second group', 4)]:
            other = masks[0].copy()
            other[mode, 1, 2] = np.roll(other[mode, 1, 2], 1)
            with self.subTest(name), self.assertRaises(ValueError):
                ufv_share_tucker_coordinates_corewise(coordinates, shape, (other, other, *masks[2:]), groups)
        for k, leg in enumerate(('down', 'up', 'left', 'right')):
            with self.subTest(leg), self.assertRaisesRegex(ValueError, 'ufv_share_tucker_coordinates_corewise'):
                ufv_share_tucker_coordinates_corewise(coordinates, shape, masks[:k] + (masks[k][..., 1:],) + masks[k + 1:], groups)
        with self.subTest('none'), self.assertRaisesRegex(TypeError, 'ufv_share_tucker_coordinates_corewise'):
            ufv_share_tucker_coordinates_corewise(coordinates, shape, None, groups)


if __name__ == '__main__':
    unittest.main()
