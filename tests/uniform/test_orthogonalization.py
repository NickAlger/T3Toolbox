# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The orthogonalizations of a uniform T3, and the two questions whether one is orthogonal.

Each orthogonalization returns the same tensor, its boundary legs included, with cores that are orthonormal in one direction. ``B_i`` is a Tucker core,
``(n_i, N_i)``, and ``G_i`` a TT core, ``(r_i, n_i, r_{i+1})``::

    down     B_i  over its mode                every i      n_i     becomes  min(n_i, N_i)
    up       G_i  over its two bonds           every i      n_i     becomes  min(n_i, r_i r_{i+1})
    left     G_i  over left bond and Tucker    i < d - 1    r_{i+1} becomes  min(r_i n_i, r_{i+1}),   from left to right
    right    G_i  over Tucker and right bond   i > 0        r_i     becomes  min(n_i r_{i+1}, r_i),   from right to left

The new ranks are as many as there can be orthonormal vectors. Which orthonormal cores come out is not unique, and not tested.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, dense_element, orthogonal_t3, random_t3, real_blocks, real_slots

# The ranks of three elements of a stack, one in each column:
#   first    down lowers n_0, and the boundary legs decide: r_1 = 6 <= 2 n_0 but not <= n_0, and r_2 = 5 <= 3 n_2 but not <= n_2
#   second   left and right lower both inner bonds, and the bond a sweep comes to last falls only because the other one did
#   third    up lowers every n_i
TUCKER_RANKS = np.array([[5, 2, 3], [3, 2, 3], [4, 2, 3]])
TT_RANKS = np.array([[2, 1, 1], [6, 5, 2], [5, 5, 1], [3, 1, 2]])


def inputs(rng):
    """``(name, x, masks)``: ordinary T3s, and some whose cores have not the rank of their size."""
    x, masks = random_t3(rng, stack=(2, 3), n=6, r=7, tucker_ranks=TUCKER_RANKS[:, None], tt_ranks=TT_RANKS[:, None])
    yield 'a stack of different ranks', x, masks
    real_B, real_G = real_slots(x.shape, x.N, masks)
    for name, number in [('cores of rank one', 1.0), ('zero', 0.0)]:
        yield name, ut3.UT3Supercores(np.where(real_B, number, x.tucker_supercore), np.where(real_G, number, x.tt_supercore), x.shape), masks
    x, masks = random_t3(rng)
    yield 'no stack, small numbers', ut3.UT3Supercores(1e-12 * x.tucker_supercore, 1e-12 * x.tt_supercore, x.shape), masks
    yield 'one mode', *random_t3(rng, (3,), n=6, tucker_ranks=5, tt_ranks=np.array([2, 1]))
    yield 'more Tucker slots than mode slots or pairs of bond slots', *random_t3(rng, (3, 2, 4), n=7, r=2, tucker_ranks=np.array([5, 3, 6]),
                                                                                tt_ranks=np.array([1, 2, 2, 1]))
    yield 'single precision', *random_t3(rng, stack=(2,), dtype=np.float32)
    yield 'a bond of rank zero', *random_t3(rng, tt_ranks=np.array([2, 3, 0, 3]))
    yield 'a Tucker edge of rank zero', *random_t3(rng, tucker_ranks=np.array([3, 0, 3]))
    yield 'no masks', random_t3(rng, n=6, r=2, legs=(1, 1), junk=1.0)[0], None


def ranks(x, masks):
    """The Tucker ranks ``(d,) + C`` and the TT ranks ``(d+1,) + C``."""
    if masks is None:
        return np.full((x.d,) + x.stack_shape, x.n), np.full((x.d + 1,) + x.stack_shape, x.r)
    return masks.tucker_edge_mask.sum(axis=-1), masks.tt_edge_mask.sum(axis=-1)


def assert_same_tensor(y, y_masks, x, masks):
    """One tensor for each stack element, with open legs over the same real slots, stored in the same precision."""
    for c in np.ndindex(*x.stack_shape):
        T = dense_element(x, masks, c, 'open', 'open')
        assert_close(dense_element(y, y_masks, c, 'open', 'open'), T, scale=np.abs(T).max() or 1.0)       # at its own size, unless it is zero
    legs = np.ones((2,) + x.stack_shape + (x.r,), dtype=bool) if masks is None else masks.tt_edge_mask[[0, -1]]
    np.testing.assert_array_equal(y_masks.tt_edge_mask[[0, -1]], legs)
    assert {A.dtype for A in y.supercores} == {x.tt_supercore.dtype}


def assert_orthonormal(core, axis):
    """The slices of the core along ``axis`` are orthonormal."""
    M = np.moveaxis(core, axis, -1).reshape(-1, core.shape[axis]) if core.size else np.zeros((0, core.shape[axis]))
    assert_close(M.T @ M, np.eye(core.shape[axis]), scale=1.0)


class TestDownOrthogonalizeTuckerCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``B_i B_i^T = I``, ``n_i`` becomes ``min(n_i, N_i)``, and the bonds stay."""
        for name, x, masks in inputs(np.random.default_rng(0)):
            with self.subTest(name):
                y, y_masks = ut3.down_orthogonalize_tucker_cores(x, masks)
                assert_same_tensor(y, y_masks, x, masks)
                for c in np.ndindex(*x.stack_shape):
                    for B in real_blocks(y, y_masks, c)[0]:
                        assert_orthonormal(B, 0)
                (n, r), (new_n, new_r) = ranks(x, masks), ranks(y, y_masks)
                np.testing.assert_array_equal(new_n, np.minimum(n.T, x.shape).T)
                np.testing.assert_array_equal(new_r, r)


class TestUpOrthogonalizeTTCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``sum_ab G_i[a, j, b] G_i[a, k, b] = I[j, k]``, ``n_i`` becomes ``min(n_i, r_i r_{i+1})``, and the bonds stay."""
        for name, x, masks in inputs(np.random.default_rng(1)):
            with self.subTest(name):
                y, y_masks = ut3.up_orthogonalize_tt_cores(x, masks)
                assert_same_tensor(y, y_masks, x, masks)
                for c in np.ndindex(*x.stack_shape):
                    for G in real_blocks(y, y_masks, c)[1]:
                        assert_orthonormal(G, 1)
                (n, r), (new_n, new_r) = ranks(x, masks), ranks(y, y_masks)
                np.testing.assert_array_equal(new_n, np.minimum(n, r[:-1] * r[1:]))
                np.testing.assert_array_equal(new_r, r)


class TestLeftOrthogonalizeTTCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``sum_aj G_i[a, j, b] G_i[a, j, c] = I[b, c]`` for all ``i`` but the last, ``r_{i+1}`` becomes ``min(r_i n_i, r_{i+1})`` from
        left to right, and the Tucker cores stay."""
        for name, x, masks in inputs(np.random.default_rng(2)):
            with self.subTest(name):
                y, y_masks = ut3.left_orthogonalize_tt_cores(x, masks)
                assert_same_tensor(y, y_masks, x, masks)
                for c in np.ndindex(*x.stack_shape):
                    tucker_cores, tt_cores = real_blocks(y, y_masks, c)
                    for G in tt_cores[:-1]:
                        assert_orthonormal(G, 2)
                    for B, B_x in zip(tucker_cores, real_blocks(x, masks, c)[0]):
                        assert_close(B, B_x, scale=1.0)
                (n, r), (new_n, new_r) = ranks(x, masks), ranks(y, y_masks)
                for i in range(x.d - 1):
                    r[i + 1] = np.minimum(r[i] * n[i], r[i + 1])
                np.testing.assert_array_equal(new_n, n)
                np.testing.assert_array_equal(new_r, r)


class TestRightOrthogonalizeTTCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``sum_jb G_i[a, j, b] G_i[c, j, b] = I[a, c]`` for all ``i`` but the first, ``r_i`` becomes ``min(n_i r_{i+1}, r_i)`` from
        right to left, and the Tucker cores stay."""
        for name, x, masks in inputs(np.random.default_rng(3)):
            with self.subTest(name):
                y, y_masks = ut3.right_orthogonalize_tt_cores(x, masks)
                assert_same_tensor(y, y_masks, x, masks)
                for c in np.ndindex(*x.stack_shape):
                    tucker_cores, tt_cores = real_blocks(y, y_masks, c)
                    for G in tt_cores[1:]:
                        assert_orthonormal(G, 0)
                    for B, B_x in zip(tucker_cores, real_blocks(x, masks, c)[0]):
                        assert_close(B, B_x, scale=1.0)
                (n, r), (new_n, new_r) = ranks(x, masks), ranks(y, y_masks)
                for i in range(x.d - 1, 0, -1):
                    r[i] = np.minimum(n[i] * r[i + 1], r[i])
                np.testing.assert_array_equal(new_n, n)
                np.testing.assert_array_equal(new_r, r)


# --------------------------------------------------------------------------------------------------
def orthogonal_input(rng, toward, dtype=np.float64):
    """A stack ``(2, 3)`` whose Tucker cores have orthonormal rows, and whose TT cores are orthogonal toward core ``toward``: 0 or 2, which these ranks
    allow. Every inner edge has two real slots at least."""
    x, masks = random_t3(rng, stack=(2, 3), tucker_ranks=np.array([[3, 2, 2], [2, 4, 3], [4, 3, 2]])[:, None],
                         tt_ranks=np.array([[2, 1, 3], [4, 2, 2], [3, 4, 2], [2, 3, 1]])[:, None], dtype=dtype)
    return orthogonal_t3(x, masks, toward), masks


def with_core(x, store, i, c, factor):
    """``x`` with one core of stack element ``c`` multiplied by ``factor``: Tucker core ``i`` for ``store=0``, TT core ``i`` for ``store=1``."""
    cores = [A.copy() for A in x.supercores]
    cores[store][(i,) + c] *= factor
    return ut3.UT3Supercores(*cores, x.shape)


class TestIsLeftOrthogonal(unittest.TestCase):
    is_orthogonal, center = staticmethod(ut3.is_left_orthogonal), 2             # the TT core that may be anything

    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.x, self.masks = orthogonal_input(self.rng, self.center)

    def test_each_core(self):
        """True for each stack element. False for the one element in which a core is spoiled, if that is not the TT core that may be anything."""
        everywhere = np.ones((2, 3), dtype=bool)
        np.testing.assert_array_equal(self.is_orthogonal(self.x, self.masks), everywhere)
        elsewhere = everywhere.copy()
        elsewhere[1, 0] = False
        for store in (0, 1):
            for i, factor in [(0, 1.1), (1, 1.1), (2, 1.1), (0, 0.9), (1, 0.9), (2, 0.9)]:
                with self.subTest(store=store, i=i, factor=factor):
                    spoiled = with_core(self.x, store, i, (1, 0), factor)
                    np.testing.assert_array_equal(self.is_orthogonal(spoiled, self.masks), everywhere if (store, i) == (1, self.center) else elsewhere)

    def test_slices_of_norm_one_that_are_not_orthogonal(self):
        """False for the one element in which a Tucker core, or the TT core in the middle, has two equal slices."""
        c, left = (1, 0), self.center == 2
        elsewhere = np.ones((2, 3), dtype=bool)
        elsewhere[c] = False
        for store in (0, 1):
            with self.subTest(store=store):
                cores = [A.copy() for A in self.x.supercores]
                slots = self.masks.tucker_edge_mask[1] if store == 0 else self.masks.tt_edge_mask[2 if left else 1]
                k, l = np.flatnonzero(slots[c])[:2]
                slices = np.moveaxis(cores[store][(1,) + c], 2 if store == 1 and left else 0, 0)       # a view
                slices[l] = slices[k]
                np.testing.assert_array_equal(self.is_orthogonal(ut3.UT3Supercores(*cores, self.x.shape), self.masks), elsewhere)

    def test_tolerance(self):
        """``atol`` bounds the entries of ``B B^T - I``; by default it is 1e-9, or 1e-5 in single precision. Here ``B B^T = (1 + e) I`` in one core of two
        rows, so the Frobenius norm of the deviation is ``sqrt(2) e``."""
        for dtype, e, atol, expected in [(np.float64, 1e-3, 1.2e-3, True), (np.float64, 1e-3, 8e-4, False), (np.float64, 1e-10, 0.0, False),
                                         (np.float64, 1e-10, None, True), (np.float64, 1e-8, None, False), (np.float32, 3e-6, None, True),
                                         (np.float32, 1e-4, None, False)]:
            with self.subTest(dtype=dtype.__name__, e=e, atol=atol):
                x, masks = orthogonal_input(self.rng, self.center, dtype)
                x = with_core(x, 0, 1, (1, 0), np.sqrt(1.0 + e))
                self.assertEqual(self.is_orthogonal(x, masks, atol=atol)[1, 0], expected)

    def test_the_tucker_cores_decide(self):
        """Where there is one mode, or the inner bonds have rank zero, no TT core can fail."""
        for name, (x, masks) in [('one mode', random_t3(self.rng, (4,), tucker_ranks=3)),
                                 ('bonds of rank zero', random_t3(self.rng, tucker_ranks=3, tt_ranks=np.array([2, 0, 0, 3])))]:
            with self.subTest(name):
                x = orthogonal_t3(x, masks, 0 if x.d == 1 else self.center)
                self.assertTrue(self.is_orthogonal(x, masks))
                self.assertFalse(self.is_orthogonal(with_core(x, 0, 0, (), 1.1), masks))

    def test_no_masks(self):
        """``masks=None``: every slot is real, also the one spoiled here, which masks can leave out."""
        full = ut3.UT3Masks(np.ones((3, 3), dtype=bool), np.ones((4, 2), dtype=bool))
        x = orthogonal_t3(random_t3(self.rng, n=3, r=2, legs=(1, 1), junk=1.0)[0], full, self.center)
        self.assertTrue(self.is_orthogonal(x, None))
        B, all_but_one = x.tucker_supercore.copy(), full.tucker_edge_mask.copy()
        B[self.center, 2] *= 1.1                                                 # beside the TT core that may be anything
        all_but_one[self.center, 2] = False
        x = ut3.UT3Supercores(B, x.tt_supercore, x.shape)
        self.assertTrue(self.is_orthogonal(x, ut3.UT3Masks(all_but_one, full.tt_edge_mask)))
        self.assertFalse(self.is_orthogonal(x, None))


class TestIsRightOrthogonal(TestIsLeftOrthogonal):
    """The same claims, from the other end."""
    is_orthogonal, center = staticmethod(ut3.is_right_orthogonal), 0


# --------------------------------------------------------------------------------------------------
class TestLawsOfAll(unittest.TestCase):
    ORTHOGONALIZATIONS = [ut3.down_orthogonalize_tucker_cores, ut3.up_orthogonalize_tt_cores, ut3.left_orthogonalize_tt_cores,
                          ut3.right_orthogonalize_tt_cores]

    def test_prefix_masks_stay_prefix_masks(self):
        """Where the real slots come first on every Tucker edge and inner bond, they do in the result."""
        x, masks = random_t3(np.random.default_rng(5), stack=(3,), n=6, r=7, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS, junk=1.0)
        tt_edge_mask = np.arange(7) < TT_RANKS[..., None]
        tt_edge_mask[[0, -1]] = masks.tt_edge_mask[[0, -1]]                     # the legs keep their gaps
        masks = ut3.UT3Masks(np.arange(6) < TUCKER_RANKS[..., None], tt_edge_mask)
        for function in self.ORTHOGONALIZATIONS:
            with self.subTest(function.__name__):
                _, y_masks = function(x, masks)
                for mask in (y_masks.tucker_edge_mask, y_masks.tt_edge_mask[1:-1]):
                    self.assertFalse(np.any(mask[..., 1:] & ~mask[..., :-1]))

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another number of modes, another stack, or another width at the Tucker edges or at the bonds."""
        rng = np.random.default_rng(6)
        x, _ = random_t3(rng, stack=(2,))
        for name, options in [('modes', dict(shape=(4, 5), stack=(2,))), ('stack', dict(stack=(3,))), ('n', dict(stack=(2,), n=5)),
                              ('r', dict(stack=(2,), r=6))]:
            _, masks = random_t3(rng, **options)
            for function in self.ORTHOGONALIZATIONS + [ut3.is_left_orthogonal, ut3.is_right_orthogonal]:
                with self.subTest(name, function=function.__name__), self.assertRaisesRegex(ValueError, function.__name__):
                    function(x, masks)


if __name__ == '__main__':
    unittest.main()
