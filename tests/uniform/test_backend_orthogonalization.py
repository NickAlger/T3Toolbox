# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The orthogonalizations on raw arrays, the one-core steps two of them are made of, and the residual that says how far cores are from orthogonal.

``B_i`` is a Tucker core, ``(n_i, N_i)``, and ``G_i`` a TT core, ``(r_i, n_i, r_{i+1})``. An orthogonalization keeps the tensor and its boundary legs, and
makes cores orthonormal::

    down     B_i  over its mode                every i      n_i     becomes  min(n_i, N_i)
    up       G_i  over its two bonds           every i      n_i     becomes  min(n_i, r_i r_{i+1})
    left     G_i  over left bond and Tucker    i < d - 1    r_{i+1} becomes  min(r_i n_i, r_{i+1}),   from left to right
    right    G_i  over Tucker and right bond   i > 0        r_i     becomes  min(n_i r_{i+1}, r_i),   from right to left
"""
import unittest

import numpy as np

import t3toolbox.backend.algebra.ut3_orthogonalization as orth
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, dense_element, orthogonal_t3, random_t3, real_blocks, real_slots

SHAPE = (4, 5, 6)

# The ranks of three elements of a stack, one in each column:
#   first    down lowers n_0, and the boundary legs decide: r_1 = 6 <= 2 n_0 but not <= n_0, and r_2 = 5 <= 3 n_2 but not <= n_2
#   second   left and right lower both inner bonds, and the bond a sweep comes to last falls only because the other one did
#   third    up lowers every n_i
TUCKER_RANKS = np.array([[5, 2, 3], [3, 2, 3], [4, 2, 3]])
TT_RANKS = np.array([[2, 1, 1], [6, 5, 2], [5, 5, 1], [3, 1, 2]])


def inputs(rng, junk=1e3):
    """``(name, cores, shape, masks)``: ordinary T3s, and some whose cores have not the rank of their size."""
    x, masks = random_t3(rng, SHAPE, (2, 3), n=6, r=7, tucker_ranks=TUCKER_RANKS[:, None], tt_ranks=TT_RANKS[:, None], junk=junk)
    yield 'a stack of different ranks', x.supercores, SHAPE, masks.data
    for name, number in [('cores of rank one', 1.0), ('zero', 0.0)]:
        yield name, tuple(np.where(real, number, A) for real, A in zip(real_slots(SHAPE, x.N, masks), x.supercores)), SHAPE, masks.data
    x, masks = random_t3(rng, SHAPE, junk=junk)
    yield 'no stack, small numbers', (1e-12 * x.tucker_supercore, 1e-12 * x.tt_supercore), SHAPE, masks.data
    for name, shape, options in [
            ('one mode', (3,), dict(n=6, tucker_ranks=5, tt_ranks=np.array([2, 1]))),
            ('more Tucker slots than pairs of bond slots', (3, 2, 4), dict(n=7, r=2, tucker_ranks=np.array([5, 3, 6]), tt_ranks=np.array([1, 2, 2, 1]))),
            ('a bond of rank zero', SHAPE, dict(tt_ranks=np.array([2, 3, 0, 3])))]:
        x, masks = random_t3(rng, shape, junk=junk, **options)
        yield name, x.supercores, shape, masks.data


def blocks(cores, shape, masks, c=()):
    return real_blocks(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks), c)


def assert_same_tensor(new_cores, new_masks, cores, shape, masks):
    """One tensor for each stack element, with open legs over the same real slots."""
    np.testing.assert_array_equal(new_masks[1][[0, -1]], masks[1][[0, -1]])
    for c in np.ndindex(*masks[0].shape[1:-1]):
        T, S = (dense_element(ut3.UT3Supercores(*a, shape), ut3.UT3Masks(*m), c, 'open', 'open') for a, m in [(cores, masks), (new_cores, new_masks)])
        assert_close(S, T, scale=np.abs(T).max() or 1.0)                        # at its own size, unless it is zero


def gram(core, axis):
    """The inner products of the slices of the core along ``axis``."""
    M = np.moveaxis(core, axis, -1).reshape(-1, core.shape[axis]) if core.size else np.zeros((0, core.shape[axis]))
    return M.T @ M


def assert_orthonormal(core, axis):
    assert_close(gram(core, axis), np.eye(core.shape[axis]), scale=1.0)


def ranks(masks):
    return masks[0].sum(axis=-1), masks[1].sum(axis=-1)


class TestDownOrthogonalizeTuckerSupercores(unittest.TestCase):
    """One step at each mode by itself: ``sum_j G[a, j, b] B[j, o]`` stays, and the rows of ``B`` become orthonormal."""
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_without_masks(self):
        """Every slot is real. The widths stay: the first ``min(n, N)`` rows are orthonormal and the others zero. The two bonds of a core may have
        different widths."""
        for n, N in [(3, 5), (5, 3)]:
            with self.subTest(n=n, N=N):
                B, G = self.rng.standard_normal((2, 4, 3, n, N)), self.rng.standard_normal((2, 4, 3, 3, n, 2))
                new_B, new_G = orth.down_orthogonalize_tucker_supercores(B, G)
                self.assertEqual((new_B.shape, new_G.shape), (B.shape, G.shape))
                assert_close(np.einsum('...ajb,...jo->...aob', new_G, new_B), np.einsum('...ajb,...jo->...aob', G, B))
                for index in np.ndindex(2, 4, 3):
                    assert_orthonormal(new_B[index][:min(n, N)], 0)
                self.assertFalse(np.any(new_B[..., min(n, N):, :]))

    def test_with_masks(self):
        """With masks, and junk in the padding: the same tensor and orthonormal rows on the real slots, where a core has lower rank as well. ``out_mask``
        makes the rows that are not real zero."""
        for name, cores, shape, masks in inputs(self.rng):
            n, N = cores[0].shape[-2:]
            in_mode = (np.arange(N) < np.array(shape)[:, None]).reshape((len(shape),) + (1,) * (masks[0].ndim - 2) + (N,))   # one for all elements
            out_mask = np.arange(n) < np.minimum(masks[0].sum(axis=-1), in_mode.sum(axis=-1))[..., None]
            with self.subTest(name):
                new = orth.down_orthogonalize_tucker_supercores(*cores, row_mask=in_mode, col_mask=masks[0], out_mask=out_mask)
                assert_same_tensor(new, (out_mask, masks[1]), cores, shape, masks)
                for c in np.ndindex(*masks[0].shape[1:-1]):
                    for B in blocks(new, shape, (out_mask, masks[1]), c)[0]:
                        assert_orthonormal(B, 0)
                self.assertFalse(np.any(new[0][~out_mask]))

    def test_row_mask_alone(self):
        """A mask that is left out says that every slot is real."""
        B, G = self.rng.standard_normal((2, 3, 5)), self.rng.standard_normal((2, 3, 3, 2))
        new_B, new_G = orth.down_orthogonalize_tucker_supercores(B, G, row_mask=np.ones((2, 5), dtype=bool))
        assert_close(np.einsum('...ajb,...jo->...aob', new_G, new_B), np.einsum('...ajb,...jo->...aob', G, B))

    def test_col_mask_or_out_mask_alone(self):
        """Slot 1 of the Tucker edge is not real, so two rows hold the tensor. ``out_mask`` makes the third zero."""
        col_mask, out_mask = np.array([[True, False, True]] * 2), np.array([[True, True, False]] * 2)
        B, G = self.rng.standard_normal((2, 3, 5)) * col_mask[:, :, None], self.rng.standard_normal((2, 3, 3, 2)) * col_mask[:, None, :, None]
        for name, options in [('col_mask', dict(col_mask=col_mask)), ('out_mask', dict(out_mask=out_mask))]:
            with self.subTest(name):
                new_B, new_G = orth.down_orthogonalize_tucker_supercores(B, G, **options)
                assert_close(np.einsum('...ajb,...jo->...aob', new_G, new_B), np.einsum('...ajb,...jo->...aob', G, B))
                for i in range(2):
                    assert_orthonormal(new_B[i, :2], 0)
        self.assertFalse(np.any(new_B[:, 2]))


    def test_refuses_masks_that_do_not_fit(self):
        """Masks are boolean, over the modes, the stack, and the slots of their edge; an axis of the stack may have size 1."""
        B, G = self.rng.standard_normal((2, 4, 3, 5)), self.rng.standard_normal((2, 4, 3, 3, 2))
        for name, width in [('row_mask', 5), ('col_mask', 3), ('out_mask', 3)]:
            orth.down_orthogonalize_tucker_supercores(B, G, **{name: np.ones((2, 1, width), dtype=bool)})
            for what, mask in [('not boolean', np.ones((2, 4, width))), ('width', np.ones((2, 4, width + 1), dtype=bool)), ('width 1', np.ones((2, 4, 1), dtype=bool)),
                               ('stack', np.ones((2, 3, width), dtype=bool)), ('no stack', np.ones((2, width), dtype=bool))]:
                with self.subTest(name, mask=what), self.assertRaisesRegex(ValueError, 'down_orthogonalize_tucker_supercores'):
                    orth.down_orthogonalize_tucker_supercores(B, G, **{name: mask})


class TestUpOrthogonalizeTTSupercores(unittest.TestCase):
    """One step at each mode by itself: ``sum_j G[a, j, b] B[j, o]`` stays, and the slices ``G[:, j, :]`` become orthonormal."""
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_without_masks(self):
        """Every slot is real. The widths stay: the first ``min(rL rR, n)`` slices are orthonormal and the others zero. The two bonds of a core may
        have different widths."""
        for n, m in [(4, 4), (7, 6)]:
            with self.subTest(n=n):
                B, G = self.rng.standard_normal((2, 4, 3, n, 5)), self.rng.standard_normal((2, 4, 3, 3, n, 2))
                new_B, new_G = orth.up_orthogonalize_tt_supercores(B, G)
                self.assertEqual((new_B.shape, new_G.shape), (B.shape, G.shape))
                assert_close(np.einsum('...ajb,...jo->...aob', new_G, new_B), np.einsum('...ajb,...jo->...aob', G, B))
                for index in np.ndindex(2, 4, 3):
                    assert_orthonormal(new_G[index][:, :m], 1)
                self.assertFalse(np.any(new_G[..., m:, :]))

    def test_with_masks(self):
        """With masks, and junk in the padding: the same tensor and orthonormal slices on the real slots, where a core has lower rank as well. ``out_mask``
        makes the slices that are not real zero."""
        for name, cores, shape, masks in inputs(self.rng):
            pairs = masks[1][:-1][..., :, None] & masks[1][1:][..., None, :]                                    # (d,) + C + (r, r)
            pairs = pairs.reshape(pairs.shape[:-2] + (-1,))
            out_mask = np.arange(masks[0].shape[-1]) < np.minimum(masks[0].sum(axis=-1), pairs.sum(axis=-1))[..., None]
            with self.subTest(name):
                new = orth.up_orthogonalize_tt_supercores(*cores, row_mask=pairs, col_mask=masks[0], out_mask=out_mask)
                assert_same_tensor(new, (out_mask, masks[1]), cores, shape, masks)
                for c in np.ndindex(*masks[0].shape[1:-1]):
                    for G in blocks(new, shape, (out_mask, masks[1]), c)[1]:
                        assert_orthonormal(G, 1)
                self.assertFalse(np.any(new[1].swapaxes(-3, -2)[~out_mask]))

    def test_row_mask_alone(self):
        """A mask that is left out says that every slot is real."""
        B, G = self.rng.standard_normal((2, 3, 5)), self.rng.standard_normal((2, 3, 3, 2))
        new_B, new_G = orth.up_orthogonalize_tt_supercores(B, G, row_mask=np.ones((2, 6), dtype=bool))
        assert_close(np.einsum('...ajb,...jo->...aob', new_G, new_B), np.einsum('...ajb,...jo->...aob', G, B))

    def test_col_mask_or_out_mask_alone(self):
        """Slot 1 of the Tucker edge is not real, so two slices hold the tensor. ``out_mask`` makes the third zero."""
        col_mask, out_mask = np.array([[True, False, True]] * 2), np.array([[True, True, False]] * 2)
        B, G = self.rng.standard_normal((2, 3, 5)) * col_mask[:, :, None], self.rng.standard_normal((2, 3, 3, 2)) * col_mask[:, None, :, None]
        for name, options in [('col_mask', dict(col_mask=col_mask)), ('out_mask', dict(out_mask=out_mask))]:
            with self.subTest(name):
                new_B, new_G = orth.up_orthogonalize_tt_supercores(B, G, **options)
                assert_close(np.einsum('...ajb,...jo->...aob', new_G, new_B), np.einsum('...ajb,...jo->...aob', G, B))
                for i in range(2):
                    assert_orthonormal(new_G[i, :, :2], 1)
        self.assertFalse(np.any(new_G[:, :, 2]))


    def test_refuses_masks_that_do_not_fit(self):
        """Masks are boolean, over the modes, the stack, and the slots of their edge, or the pairs of bond slots; an axis of the stack may have size 1."""
        B, G = self.rng.standard_normal((2, 4, 3, 5)), self.rng.standard_normal((2, 4, 3, 3, 2))
        for name, width in [('row_mask', 6), ('col_mask', 3), ('out_mask', 3)]:
            orth.up_orthogonalize_tt_supercores(B, G, **{name: np.ones((2, 1, width), dtype=bool)})
            for what, mask in [('not boolean', np.ones((2, 4, width))), ('width', np.ones((2, 4, width + 1), dtype=bool)), ('width 1', np.ones((2, 4, 1), dtype=bool)),
                               ('stack', np.ones((2, 3, width), dtype=bool)), ('no stack', np.ones((2, width), dtype=bool))]:
                with self.subTest(name, mask=what), self.assertRaisesRegex(ValueError, 'up_orthogonalize_tt_supercores'):
                    orth.up_orthogonalize_tt_supercores(B, G, **{name: mask})


class TestUt3DownOrthogonalizeTuckerCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``B_i B_i^T = I``, ``n_i`` becomes ``min(n_i, N_i)``, and the bonds stay."""
        for name, cores, shape, masks in inputs(np.random.default_rng(2)):
            with self.subTest(name):
                new, new_masks = orth.ut3_down_orthogonalize_tucker_cores(cores, shape, masks)
                assert_same_tensor(new, new_masks, cores, shape, masks)
                for c in np.ndindex(*masks[0].shape[1:-1]):
                    for B in blocks(new, shape, new_masks, c)[0]:
                        assert_orthonormal(B, 0)
                (n, r), (new_n, new_r) = ranks(masks), ranks(new_masks)
                np.testing.assert_array_equal(new_n, np.minimum(n.T, shape).T)
                np.testing.assert_array_equal(new_r, r)


class TestUt3UpOrthogonalizeTTCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``sum_ab G_i[a, j, b] G_i[a, k, b] = I[j, k]``, ``n_i`` becomes ``min(n_i, r_i r_{i+1})``, and the bonds stay."""
        for name, cores, shape, masks in inputs(np.random.default_rng(3)):
            with self.subTest(name):
                new, new_masks = orth.ut3_up_orthogonalize_tt_cores(cores, shape, masks)
                assert_same_tensor(new, new_masks, cores, shape, masks)
                for c in np.ndindex(*masks[0].shape[1:-1]):
                    for G in blocks(new, shape, new_masks, c)[1]:
                        assert_orthonormal(G, 1)
                (n, r), (new_n, new_r) = ranks(masks), ranks(new_masks)
                np.testing.assert_array_equal(new_n, np.minimum(n, r[:-1] * r[1:]))
                np.testing.assert_array_equal(new_r, r)


class TestUt3LeftOrthogonalizeTTCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``sum_aj G_i[a, j, b] G_i[a, j, c] = I[b, c]`` for all ``i`` but the last, ``r_{i+1}`` becomes ``min(r_i n_i, r_{i+1})`` from
        left to right, and the Tucker cores stay."""
        for name, cores, shape, masks in inputs(np.random.default_rng(4)):
            with self.subTest(name):
                new, new_masks = orth.ut3_left_orthogonalize_tt_cores(cores, shape, masks)
                assert_same_tensor(new, new_masks, cores, shape, masks)
                for c in np.ndindex(*masks[0].shape[1:-1]):
                    tucker_cores, tt_cores = blocks(new, shape, new_masks, c)
                    for G in tt_cores[:-1]:
                        assert_orthonormal(G, 2)
                    for B, B_old in zip(tucker_cores, blocks(cores, shape, masks, c)[0]):
                        assert_close(B, B_old, scale=1.0)
                (n, r), (new_n, new_r) = ranks(masks), ranks(new_masks)
                for i in range(len(shape) - 1):
                    r[i + 1] = np.minimum(r[i] * n[i], r[i + 1])
                np.testing.assert_array_equal(new_n, n)
                np.testing.assert_array_equal(new_r, r)


class TestUt3RightOrthogonalizeTTCores(unittest.TestCase):
    def test_definition(self):
        """The same tensor, ``sum_jb G_i[a, j, b] G_i[c, j, b] = I[a, c]`` for all ``i`` but the first, ``r_i`` becomes ``min(n_i r_{i+1}, r_i)`` from
        right to left, and the Tucker cores stay."""
        for name, cores, shape, masks in inputs(np.random.default_rng(5)):
            with self.subTest(name):
                new, new_masks = orth.ut3_right_orthogonalize_tt_cores(cores, shape, masks)
                assert_same_tensor(new, new_masks, cores, shape, masks)
                for c in np.ndindex(*masks[0].shape[1:-1]):
                    tucker_cores, tt_cores = blocks(new, shape, new_masks, c)
                    for G in tt_cores[1:]:
                        assert_orthonormal(G, 0)
                    for B, B_old in zip(tucker_cores, blocks(cores, shape, masks, c)[0]):
                        assert_close(B, B_old, scale=1.0)
                (n, r), (new_n, new_r) = ranks(masks), ranks(new_masks)
                for i in range(len(shape) - 1, 0, -1):
                    r[i] = np.minimum(n[i] * r[i + 1], r[i])
                np.testing.assert_array_equal(new_n, n)
                np.testing.assert_array_equal(new_r, r)


class TestUt3OrthogonalityResidual(unittest.TestCase):
    """For each stack element, the largest entry of ``|M^T M - I|`` over the cores: ``M`` is a Tucker core as a matrix with its rank slots as columns, or
    a TT core with its right bond (its left bond for 'right') as columns. The last TT core (the first for 'right') does not count."""
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """Also where an edge has rank 0 and its cores no real entry, at the smallest width, 1."""
        cases = list(inputs(self.rng))
        for name, options in [('Tucker edges of rank 0', dict(n=1, tucker_ranks=0)), ('bonds of rank 0', dict(r=1, tt_ranks=0))]:
            x, masks = random_t3(self.rng, SHAPE, (2,), **options)
            cases.append((name, x.supercores, SHAPE, masks.data))
        for name, cores, shape, masks in cases:
            for side, checked, axis in [('left', slice(None, -1), 2), ('right', slice(1, None), 0)]:
                with self.subTest(name, side=side):
                    residual = orth.ut3_orthogonality_residual(cores, shape, masks, side)
                    expected = np.zeros(masks[0].shape[1:-1])
                    for c in np.ndindex(*expected.shape):
                        tucker_cores, tt_cores = blocks(cores, shape, masks, c)
                        grams = [gram(B, 0) for B in tucker_cores] + [gram(G, axis) for G in tt_cores[checked]]
                        expected[c] = max(np.abs(M - np.eye(len(M))).max(initial=0.0) for M in grams)
                    assert_close(residual, expected)

    def orthogonal(self, center):
        """A stack of two T3s, orthogonal toward TT core ``center``: 0 or 2, which these ranks allow."""
        x, masks = random_t3(self.rng, SHAPE, (2,), tucker_ranks=np.array([[3, 2], [2, 4], [4, 3]]), tt_ranks=np.array([[2, 1], [4, 2], [3, 4], [2, 3]]))
        return orthogonal_t3(x, masks, center).supercores, masks.data

    def test_scaled_core(self):
        """Zero for orthogonal cores, and ``|s^2 - 1|`` where one core is ``s`` times an orthonormal one, unless it is the one that does not count."""
        s = np.array([0.9, 1.2])                                                # one for each element
        for side, center in [('left', 2), ('right', 0)]:
            cores, masks = self.orthogonal(center)
            assert_close(orth.ut3_orthogonality_residual(cores, SHAPE, masks, side), np.zeros(2), scale=1.0)
            for store, i in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]:
                with self.subTest(side=side, store=store, i=i):
                    new = [A.copy() for A in cores]
                    new[store][i] *= s.reshape((2,) + (1,) * (new[store].ndim - 2))
                    expected = np.zeros(2) if (store, i) == (1, center) else np.abs(s ** 2 - 1.0)
                    assert_close(orth.ut3_orthogonality_residual(tuple(new), SHAPE, masks, side), expected, scale=1.0)

    def test_repeated_slice(self):
        """1 where two slices of one core are the same unit vector: their inner product. Here in element 1."""
        for side, center, store, i in [('left', 2, 0, 1), ('left', 2, 1, 0), ('left', 2, 1, 1), ('right', 0, 0, 1), ('right', 0, 1, 1), ('right', 0, 1, 2)]:
            with self.subTest(side=side, store=store, i=i):
                cores, masks = self.orthogonal(center)
                new = [A.copy() for A in cores]
                if store == 0:
                    slices, slots = new[0][i, 1], masks[0][i, 1]
                elif side == 'left':
                    slices, slots = np.moveaxis(new[1][i, 1], 2, 0), masks[1][i + 1, 1]                 # a view
                else:
                    slices, slots = new[1][i, 1], masks[1][i, 1]
                k, l = np.flatnonzero(slots)[:2]
                slices[l] = slices[k]
                assert_close(orth.ut3_orthogonality_residual(tuple(new), SHAPE, masks, side), np.array([0.0, 1.0]), scale=1.0)

    def test_side(self):
        """In any case, and no other word."""
        cores, masks = self.orthogonal(2)                                       # left-orthogonal, and not right-orthogonal
        assert_close(orth.ut3_orthogonality_residual(cores, SHAPE, masks, 'LEFT'), np.zeros(2), scale=1.0)
        with self.assertRaisesRegex(ValueError, 'side'):
            orth.ut3_orthogonality_residual(cores, SHAPE, masks, 'up')


class TestRefusals(unittest.TestCase):
    def test_masks_that_do_not_fit(self):
        """Masks of another number of modes, another stack, or another width at the Tucker edges or at the bonds."""
        rng = np.random.default_rng(7)
        x, _ = random_t3(rng, SHAPE, (2,))
        for name, options in [('modes', dict(shape=(4, 5), stack=(2,))), ('stack', dict(stack=())), ('n', dict(stack=(2,), n=5)),
                              ('r', dict(stack=(2,), r=6))]:
            masks = random_t3(rng, **options)[1].data
            for function, side in [(orth.ut3_down_orthogonalize_tucker_cores, ()), (orth.ut3_up_orthogonalize_tt_cores, ()),
                                   (orth.ut3_left_orthogonalize_tt_cores, ()), (orth.ut3_right_orthogonalize_tt_cores, ()),
                                   (orth.ut3_orthogonality_residual, ('left',))]:
                with self.subTest(name, function=function.__name__), self.assertRaisesRegex(ValueError, function.__name__):
                    function(x.supercores, SHAPE, masks, *side)


if __name__ == '__main__':
    unittest.main()
