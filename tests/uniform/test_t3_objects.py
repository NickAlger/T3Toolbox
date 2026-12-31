# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform T3 and its masks as objects: the arrays ``UT3Supercores`` and ``UT3Masks`` hold, the sizes that are read from them, and what they refuse.

- ``UT3Supercores`` is two arrays, ``(d,) + C + (n, N)`` and ``(d,) + C + (r, n, r)``, and the mode sizes ``shape``, each at most ``N``.
- ``UT3Masks`` is two boolean arrays, ``(d,) + C + (n,)`` and ``(d+1,) + C + (r,)``. The rank of an edge is the number of its real slots.
- ``apply_masks`` puts zeros in the padding, and ``data_size`` counts the entries that are not padding.
"""
import dataclasses
import importlib.util
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

HAS_JAX = importlib.util.find_spec('jax') is not None

INPUTS = {
    'no stack':                              dict(),
    'two stack axes':                        dict(stack=(2, 3)),
    'one mode':                              dict(shape=(4,), stack=(2,)),
    'every mode as wide as the axis':        dict(shape=(5, 5), N=5),
    'the largest mode as wide as the axis':  dict(N=6),
    'a mode axis much wider than any mode':  dict(shape=(4, 5), N=10),
    'an edge of rank 0, and one of rank n':  dict(stack=(2,), tucker_ranks=np.array([[0, 4], [2, 3], [4, 1]])),
    'a bond of rank 0, and legs of rank r':  dict(stack=(2,), tt_ranks=np.array([[5, 1], [0, 3], [3, 2], [2, 5]])),
    'Tucker ranks above the modes':          dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)),
}


class TestUT3Supercores(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_sizes(self):
        """d, N, n, r, the stack and the mode sizes, all different from one another; ``size`` is the number of entries of one dense tensor."""
        for stack in [(), (6,), (2, 6)]:
            with self.subTest(stack=stack):
                B, G = self.rng.standard_normal((3,) + stack + (5, 9)), self.rng.standard_normal((3,) + stack + (4, 5, 4))
                x = ut3.UT3Supercores(B, G, (7, 8, 9))
                assert_close(x.supercores[0], B)
                assert_close(x.supercores[1], G)
                self.assertEqual((x.d, x.N, x.n, x.r, x.stack_shape, x.shape), (3, 9, 5, 4, stack, (7, 8, 9)))
                self.assertEqual(x.uniform_structure, (3, 9, 5, 4, stack))
                self.assertEqual(x.size, 7 * 8 * 9)

    def test_size_of_a_huge_tensor(self):
        """The number of entries is exact where it does not fit in 64 bits, also for mode sizes given as integers of numpy."""
        x = ut3.UT3Supercores(np.zeros((30, 1, 10)), np.zeros((30, 1, 1, 1)), tuple(np.full(30, 10)))
        self.assertEqual(x.shape, (10,) * 30)
        self.assertEqual(x.size, 10 ** 30)

    def test_refuses_parts_that_do_not_fit(self):
        """Each size that two of the parts share, wrong in one of them; also in unsafe mode."""
        B, G, shape = np.zeros((3, 2, 6, 5, 9)), np.zeros((3, 2, 6, 4, 5, 4)), (7, 8, 9)
        ut3.UT3Supercores(B, G, shape)                                          # these fit
        for name, parts, error in [
            ('d of the Tucker supercore',      (B[1:], G, shape), ValueError),
            ('d of the TT supercore',          (B, G[1:], shape), ValueError),
            ('a mode size too few',            (B, G, (7, 8)), ValueError),
            ('the Tucker width',               (B[..., 1:, :], G, shape), ValueError),
            ('the left TT width',              (B, G[..., 1:, :, :], shape), ValueError),
            ('the right TT width',             (B, G[..., 1:], shape), ValueError),
            ('a stack axis of size one',       (B[:, 1:], G, shape), ValueError),
            ('a stack axis too few',           (B, G[:, 0], shape), ValueError),
            ('a mode larger than N',           (B, G, (7, 10, 9)), ValueError),
            ('a negative mode size',           (B, G, (7, -8, 9)), ValueError),
            ('a mode size that is no integer', (B, G, (7, 8.5, 9)), TypeError),
            ('ragged Tucker cores',            (tuple(B), G, shape), TypeError),
            ('ragged TT cores',                (B, tuple(G), shape), TypeError),
            ('no TT supercore',                (B, None, shape), TypeError),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'UT3Supercores'):
                    ut3.UT3Supercores(*parts)
                with safety.unsafe(), self.assertRaisesRegex(error, 'UT3Supercores'):
                    ut3.UT3Supercores(*parts)

    def test_smallest_sizes(self):
        """At least one mode: a limitation. A width and a mode size may be 0."""
        with self.assertRaisesRegex(ValueError, 'UT3Supercores'):
            ut3.UT3Supercores(np.zeros((0, 2, 5)), np.zeros((0, 3, 2, 3)), ())
        ut3.UT3Supercores(np.zeros((2, 0, 5)), np.zeros((2, 0, 0, 0)), (4, 5))
        ut3.UT3Supercores(np.zeros((2, 1, 5)), np.zeros((2, 1, 1, 1)), (4, 0))

    def test_the_zero_tensor(self):
        """An edge of rank 0 is stored at width 1, without a real slot. The tensor is zero, whatever stands in the padding."""
        for name, options in [('Tucker edges', dict(tucker_ranks=0, legs=(1, 1), tt_ranks=1)), ('bonds', dict(tucker_ranks=1, tt_ranks=0, legs=(0, 0))),
                              ('all', dict(tucker_ranks=0, tt_ranks=0, legs=(0, 0)))]:
            x, masks = ref.random_t3(self.rng, n=1, r=1, **options)
            with self.subTest(name):
                np.testing.assert_array_equal(ut3.to_dense(x, masks), np.zeros(x.shape))
                self.assertEqual(ut3.norm(x, masks), 0.0)

    def test_parts_are_not_replaced(self):
        """The object is frozen, so parts that fitted when it was made still do."""
        x, _ = ref.random_t3(self.rng)
        for name in ('tucker_supercore', 'tt_supercore', 'shape'):
            with self.subTest(name), self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(x, name, getattr(x, name))

    def test_copy(self):
        """The same numbers, in arrays of its own: writing to the arrays of the one leaves the other as it was."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                x, _ = ref.random_t3(self.rng, stack=stack)
                B, G = (A.copy() for A in x.supercores)
                y = x.copy()
                for A in x.supercores:
                    A[...] = 0.0
                assert_close(y.tucker_supercore, B)
                assert_close(y.tt_supercore, G)
                self.assertEqual(y.shape, x.shape)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_to_jax_and_to_numpy(self):
        """The same numbers on the other library."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                x, _ = ref.random_t3(self.rng, stack=stack)
                y = x.to_jax()
                z = y.to_numpy()
                for w in (y, z):
                    assert_close(w.tucker_supercore, x.tucker_supercore)
                    assert_close(w.tt_supercore, x.tt_supercore)
                    self.assertEqual(w.shape, x.shape)
                self.assertEqual([type(A) for A in z.supercores], [np.ndarray] * 2)
                self.assertNotIn(np.ndarray, [type(A) for A in y.supercores])

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_contains_jax(self):
        """True if one of the arrays is on jax, whichever it is."""
        x, _ = ref.random_t3(self.rng, stack=(2,))
        y = x.to_jax()
        z = y.to_numpy()
        for name, w, expected in [('numpy', x, False), ('to_jax', y, True), ('to_numpy', z, False),
                                  ('the Tucker supercore', ut3.UT3Supercores(y.tucker_supercore, z.tt_supercore, x.shape), True),
                                  ('the TT supercore', ut3.UT3Supercores(z.tucker_supercore, y.tt_supercore, x.shape), True)]:
            with self.subTest(name):
                self.assertIs(w.contains_jax, expected)

    def test_equality_is_refused(self):
        """``x == y`` could mean the tensors or the cores: the error names the function for each. An object is equal to itself, and has no hash."""
        x, _ = ref.random_t3(self.rng)
        self.assertTrue(x == x)
        self.assertFalse(x != x)
        for name, call in [('==', lambda: x == x.copy()), ('!=', lambda: x != x.copy()), ('== a number', lambda: x == 1.0)]:
            with self.subTest(name):
                with self.assertRaises(TypeError) as caught:
                    call()
                for function in ('ut3.allclose', 'ut3.corewise_equal'):
                    self.assertIn(function, str(caught.exception))
        with self.assertRaises(TypeError):
            hash(x)

    def test_sums_are_refused(self):
        """The sum of two tensors has other masks, so it is ``direct_sum``, which the error names. Python's ``sum`` begins with ``0 + x``."""
        x, _ = ref.random_t3(self.rng)
        y = x.copy()
        for name, call in [('x + y', lambda: x + y), ('x - y', lambda: x - y), ('sum of two', lambda: sum([x, y])), ('sum of one', lambda: sum([x]))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'direct_sum'):
                call()

    def test_sums_with_numbers_are_refused(self):
        """A number, or an array on the left, is not added to the entries."""
        x, _ = ref.random_t3(self.rng)
        for name, call in [('x + 1', lambda: x + 1.0), ('1 - x', lambda: 1.0 - x), ('array + x', lambda: np.ones(3) + x),
                           ('array - x', lambda: np.ones(3) - x)]:
            with self.subTest(name), self.assertRaises(TypeError):
                call()


class TestUT3Masks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_sizes_and_ranks(self):
        """n, r, the stack, and the rank of every edge: the number of its real slots, wherever they are. No rank reaches its width."""
        for stack in [(), (6,), (2, 6)]:
            with self.subTest(stack=stack):
                tucker_ranks, tt_ranks = self.rng.integers(0, 5, (3,) + stack), self.rng.integers(0, 4, (4,) + stack)
                mn, mr = ref.random_masks(self.rng, 3, stack, 5, tucker_ranks), ref.random_masks(self.rng, 4, stack, 4, tt_ranks)
                masks = ut3.UT3Masks(mn, mr)
                np.testing.assert_array_equal(masks.data[0], mn)
                np.testing.assert_array_equal(masks.data[1], mr)
                np.testing.assert_array_equal(masks.tucker_ranks, tucker_ranks)
                np.testing.assert_array_equal(masks.tt_ranks, tt_ranks)
                self.assertEqual((masks.n, masks.r, masks.stack_shape), (5, 4, stack))

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_repr_of_traced_masks(self):
        """In a compiled function that takes the masks: the class, the number of edges, the widths and the stack. The ranks have no values there."""
        import jax
        masks, texts = ut3.UT3Masks(ref.random_masks(self.rng, 3, (2, 6), 5), ref.random_masks(self.rng, 4, (2, 6), 4)), []
        jax.jit(lambda traced: texts.append(repr(traced)))(masks)
        for part in ('UT3Masks', 'tucker_ranks=[3 traced]', 'tt_ranks=[4 traced]', 'n=5', 'r=4', '(2, 6)'):
            with self.subTest(part):
                self.assertIn(part, texts[0])

    def test_refuses_parts_that_do_not_fit(self):
        """One d, one stack, a TT mask for each of d + 1 bonds, and booleans, each wrong in one of the masks; also in unsafe mode."""
        mn, mr = ref.random_masks(self.rng, 3, (2, 6), 5), ref.random_masks(self.rng, 4, (2, 6), 4)
        for name, parts, error in [('d of the Tucker mask', (mn[1:], mr), ValueError), ('d bonds', (mn, mr[1:]), ValueError),
                                   ('a stack axis of size one', (mn[:, 1:], mr), ValueError), ('a stack axis too few', (mn, mr[:, 0]), ValueError),
                                   ('a Tucker mask of numbers', (1 * mn, mr), ValueError), ('a TT mask of numbers', (mn, 1 * mr), ValueError),
                                   ('no TT mask', (mn, None), (TypeError, ValueError))]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'UT3Masks'):
                    ut3.UT3Masks(*parts)
                with safety.unsafe(), self.assertRaisesRegex(error, 'UT3Masks'):
                    ut3.UT3Masks(*parts)

    def test_smallest_sizes(self):
        """At least one mode: a limitation. A width may be 0."""
        with self.assertRaisesRegex(ValueError, 'UT3Masks'):
            ut3.UT3Masks(np.zeros((0, 2), dtype=bool), np.zeros((1, 3), dtype=bool))
        ut3.UT3Masks(np.zeros((2, 0), dtype=bool), np.zeros((3, 0), dtype=bool))

    def test_never_changes(self):
        """Masks are the key of a compiled program: writing to the arrays they were made from does not reach them, and they cannot be written to."""
        mn, mr = ref.random_masks(self.rng, 3, (), 5), ref.random_masks(self.rng, 4, (), 4)
        masks, expected = ut3.UT3Masks(mn, mr), (mn.copy(), mr.copy())
        for given, held, mask in zip((mn, mr), masks.data, expected):
            given[:] = ~given
            np.testing.assert_array_equal(held, mask)
            with self.assertRaises(ValueError):
                held[0, 0] = True
        for name in ('tucker_edge_mask', 'tt_edge_mask'):
            with self.subTest(name), self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(masks, name, getattr(masks, name))

    def test_equal_masks(self):
        """Masks made anew with the same entries are equal with one hash, also from an array that lies otherwise in memory: they are one key."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3))
        for name, order in [('the same order', 'C'), ('the other order', 'F')]:
            with self.subTest(name):
                again = ut3.UT3Masks(*(np.array(m, order=order) for m in masks.data))
                self.assertTrue(again == masks)
                self.assertFalse(again != masks)
                self.assertEqual(hash(again), hash(masks))

    def test_unequal_masks(self):
        """A real slot of one edge at another place, in either mask; a wider edge with the same real slots, the same entries over another stack;
        and what is no masks."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3))
        mn, mr = masks.data
        moved = [m.copy() for m in (mn, mr)]
        for m in moved:
            m[-1, 1, 2] = np.roll(m[-1, 1, 2], 1)                               # the rank stays; it is not 0 and not the width
        turned = [m.reshape(m.shape[:1] + (3, 2) + m.shape[-1:]) for m in (mn, mr)]
        for name, other in [('a Tucker slot', ut3.UT3Masks(moved[0], mr)), ('a TT slot', ut3.UT3Masks(mn, moved[1])),
                            ('a wider Tucker edge', ut3.UT3Masks(np.concatenate([mn, 0 * mn > 0], axis=-1), mr)),
                            ('a wider bond', ut3.UT3Masks(mn, np.concatenate([mr, 0 * mr > 0], axis=-1))),
                            ('another stack', ut3.UT3Masks(*turned)), ('the bare arrays', (mn, mr)), ('None', None)]:
            with self.subTest(name):
                self.assertFalse(masks == other)
                self.assertTrue(masks != other)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_to_jax_and_to_numpy(self):
        """The same entries on the other library."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                _, masks = ref.random_t3(self.rng, stack=stack)
                y = masks.to_jax()
                z = y.to_numpy()
                for w in (y, z):
                    np.testing.assert_array_equal(w.tucker_edge_mask, masks.tucker_edge_mask)
                    np.testing.assert_array_equal(w.tt_edge_mask, masks.tt_edge_mask)
                self.assertNotIn(np.ndarray, [type(m) for m in y.data])
                self.assertEqual([type(m) for m in z.data], [np.ndarray] * 2)


class TestApplyMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The real entries as they are, and zero elsewhere: at the slots that are not real, and past the mode sizes. ``x`` stays as it was."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                B, G = (A.copy() for A in x.supercores)
                y = ut3.apply_masks(x, masks)
                real_B, real_G = ref.real_slots(x.shape, x.N, masks)
                assert_close(y.tucker_supercore, np.where(real_B, B, 0.0))
                assert_close(y.tt_supercore, np.where(real_G, G, 0.0))
                self.assertEqual(y.shape, x.shape)
                assert_close(x.tucker_supercore, B)
                assert_close(x.tt_supercore, G)

    def test_every_slot_real(self):
        """With ``None`` for the masks only what is past the mode sizes becomes zero."""
        x, _ = ref.random_t3(self.rng, stack=(2, 3))
        y = ut3.apply_masks(x, None)
        B = x.tucker_supercore.copy()
        for i, N_i in enumerate(x.shape):
            B[i, ..., N_i:] = 0.0
        assert_close(y.tucker_supercore, B)
        assert_close(y.tt_supercore, x.tt_supercore)


class TestDataSize(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The number of entries of the cores without their padding, added up over the stack."""
        for name, options in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for given in (masks, None):
                with self.subTest(name, every_slot_real=given is None):
                    blocks = [ref.real_blocks(x, given, c) for c in np.ndindex(*x.stack_shape)]
                    self.assertEqual(ut3.data_size(x, given), sum(core.size for pair in blocks for cores in pair for core in cores))


class TestMasksThatDoNotFit(unittest.TestCase):
    def test_refused(self):
        """Masks that differ from those of x in one size, the bare arrays in place of an object, and no masks: that every slot is real is said with
        ``None``."""
        x, masks = ref.random_t3(np.random.default_rng(4), stack=(2, 3))
        mn, mr = masks.data
        for function in (ut3.apply_masks, ut3.data_size):
            for name, args, error in [
                ('the Tucker width',         (x, ut3.UT3Masks(mn[..., 1:], mr)), ValueError),
                ('the TT width',             (x, ut3.UT3Masks(mn, mr[..., 1:])), ValueError),
                ('d',                        (x, ut3.UT3Masks(mn[1:], mr[1:])), ValueError),
                ('a stack axis of size one', (x, ut3.UT3Masks(mn[:, 1:], mr[:, 1:])), ValueError),
                ('no stack',                 (x, ut3.UT3Masks(mn[:, 0, 0], mr[:, 0, 0])), ValueError),
                ('bare masks',               (x, masks.data), TypeError),
                ('bare supercores',          (x.supercores, masks), TypeError),
                ('masks left out',           (x,), TypeError),
            ]:
                with self.subTest(name, function=function.__name__), self.assertRaisesRegex(error, function.__name__):
                    function(*args)


if __name__ == '__main__':
    unittest.main()
