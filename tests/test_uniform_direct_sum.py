# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform T3s are added by their direct sum, and the sum is in how it is closed: by the operands' closing vectors joined end to end.
There is no sum that shares the legs. ``allclose`` compares tensors closed as ``to_dense`` closes them, or with their legs open, slot for slot.

The operands have wide legs with gaps, masks of their own, other widths, and junk in the padding. Expected values come from the T3s cut out
by the masks (``cut_out``), by plain contractions or by the ragged library."""
import functools
import unittest

import numpy as np

import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
from test_uniform_legs import cut_out, dense, on_the_legs, with_ends

UT3 = ut3.UniformTuckerTensorTrain
SHAPE = (4, 5, 3)
OPEN = dict(left_boundary='open', right_boundary='open')
relerr = lambda a, b: np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b)
joined = lambda *vectors: np.concatenate(vectors, axis=-1)


def randn(rng, C=(), n=4, r=5, N=6, shape=SHAPE):
    """A uniform T3 whose masks mark random slots on every edge, the legs included, two at least; and junk in the padding."""
    def mask(edges, width):
        out = np.zeros((edges,) + C + (width,), dtype=bool)
        for at in np.ndindex(out.shape[:-1]):
            out[at][rng.permutation(width)[:rng.integers(2, width)]] = True
        return out
    d = len(shape)
    return UT3(rng.standard_normal((d,) + C + (n, N)), rng.standard_normal((d,) + C + (r, n, r)), shape, ut3.UT3Masks(mask(d, n), mask(d + 1, r)))


def closed(u, a='ones', b='ones'):
    """The tensor of ``u`` closed by vectors as wide as its legs, read slot by slot from the T3s cut out; no library contraction."""
    out = np.zeros(u.stack_shape + u.shape)
    for c in np.ndindex(u.stack_shape):
        left, right = (np.flatnonzero(m[c]) for m in (u.masks.tt_edge_mask[0], u.masks.tt_edge_mask[-1]))
        a_c, b_c = (np.ones(u.r) if isinstance(v, str) else v if v.ndim == 1 else v[c] for v in (a, b))
        out[c] = np.einsum('a...b,a,b->...', dense(cut_out(u, c)), a_c[left], b_c[right])
    return out


def open_tensor(u):
    """The tensor of ``u`` with its legs as axes ``r`` wide, zero off the real slots."""
    masks = u.masks.tt_edge_mask
    return np.array([on_the_legs(dense(cut_out(u, c)), masks[0][c], masks[-1][c]) for c in np.ndindex(u.stack_shape)]).reshape(
        u.stack_shape + (u.r,) + u.shape + (u.r,))


class TestDirectSum(unittest.TestCase):
    def operands(self):
        for C in ((), (2,), (2, 3)):
            with self.subTest(C=C):
                rng = np.random.default_rng(len(C))
                yield rng, C, randn(rng, C), randn(rng, C, n=3, r=4, N=5)

    def test_the_legs_and_masks_are_joined_and_no_slot_moves(self):
        for _, C, x, y in self.operands():
            z = x.direct_sum(y)
            self.assertEqual((z.n, z.r), (x.n + y.n, x.r + y.r))
            for got, mx, my in zip(z.masks.data, x.masks.data, y.masks.data):
                np.testing.assert_array_equal(got, joined(mx, my))
            Z, X, Y = z.to_dense(**OPEN), open_tensor(x), open_tensor(y)
            s = len(C)
            block = lambda i, j: np.moveaxis(np.moveaxis(Z, s, 0)[i], -1, 0)[j]
            at = lambda T: np.moveaxis(np.moveaxis(T, s, 0), -1, 0)
            first, second = slice(None, x.r), slice(x.r, None)
            self.assertLessEqual(relerr(block(first, first), at(X)), 1e-12)
            self.assertLessEqual(relerr(block(second, second), at(Y)), 1e-12)
            self.assertFalse(np.any(block(first, second)) or np.any(block(second, first)))

    def test_closed_by_the_joined_vectors_it_is_the_sum(self):
        for rng, C, x, y in self.operands():
            for lead in {(), C}:
                ax, bx, ay, by = (rng.standard_normal(lead + (r,)) for r in (x.r, x.r, y.r, y.r))
                expected = closed(x, ax, bx) + closed(y, ay, by)
                z = x.direct_sum(y)
                left, right = joined(ax, ay), joined(bx, by)
                self.assertLessEqual(relerr(z.to_dense(left, right), expected), 1e-12)
                s = z.squash_tails(left, right)
                self.assertLessEqual(relerr(s.to_dense(), expected), 1e-12)
                np.testing.assert_array_equal(s.tt_ranks[[0, -1]], np.ones((2,) + C))
            self.assertLessEqual(relerr(x.direct_sum(y).to_dense(), closed(x) + closed(y)), 1e-12)
            self.assertLessEqual(relerr(x.direct_sum(-y).to_dense(), closed(x) - closed(y)), 1e-12)

    def test_in_one_environment_it_is_the_ragged_sum(self):
        """``(a, a)`` and ``(b, b)``: two T3s on the same legs, which is where the ragged ``x + y`` is defined."""
        for rng, C, x, y in self.operands():
            y = randn(rng, C, n=3)
            masks = np.array(y.masks.tt_edge_mask)
            masks[[0, -1]] = x.masks.tt_edge_mask[[0, -1]]
            y = UT3(y.tucker_supercore, y.tt_supercore, y.shape, ut3.UT3Masks(y.masks.tucker_edge_mask, masks))
            a, b = rng.standard_normal((2, x.r))
            got = x.direct_sum(y).to_dense(joined(a, a), joined(b, b))
            for c in np.ndindex(C):
                expected = (cut_out(x, c) + cut_out(y, c)).to_dense(a[masks[0][c]], b[masks[-1][c]])
                self.assertLessEqual(relerr(got[c], expected), 1e-12)

    def test_the_pieces_of_a_cut_chain(self):
        """The direct sums of the pieces, joined, are the direct sum of the wholes. The sums that share the legs, the ragged
        ``+``, joined, are not the sum of the wholes: they have cross terms, which is why there is no such sum here."""
        for rng, C, x, y in self.operands():
            for cut in (1, 2):
                pieces = [x.segment(*at).direct_sum(y.segment(*at)) for at in ((0, cut), (cut, 3))]
                whole = open_tensor(x.direct_sum(y))
                self.assertLessEqual(relerr(open_tensor(UT3.concatenate(pieces)), whole), 1e-12)
        x, y = (t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (2, 3, 3, 2)) for _ in range(2))
        shared = t3.TuckerTensorTrain.concatenate([x.segment(*at) + y.segment(*at) for at in ((0, 1), (1, 3))])
        self.assertGreater(relerr(shared.to_dense(**OPEN), (x + y).to_dense(**OPEN)), 0.1)

    def test_over_a_stack(self):
        rng = np.random.default_rng(0)
        x = randn(rng, (2, 3))
        rows = x.unstack()
        fold = lambda parts: functools.reduce(UT3.direct_sum, parts)
        for axis, expected, k in ((None, fold([u for row in rows for u in row]), 6), ((1, 0), fold([row[j] for j in range(3) for row in rows]), 6),
                                  (0, UT3.stack([fold([row[j] for row in rows]) for j in range(3)]), 2),
                                  (-1, UT3.stack([fold(row) for row in rows]), 3), ((), x, 1)):
            with self.subTest(axis=axis):
                got = x.direct_sum_stack(axis)
                self.assertEqual((got.n, got.r), (k * x.n, k * x.r))
                if axis != (1, 0):                         # the axes are taken in ascending order
                    self.assertTrue(got.corewise_equal(expected))
                axes = (0, 1) if axis in (None, (1, 0)) else axis % 2 if isinstance(axis, int) else axis
                self.assertLessEqual(relerr(got.to_dense(), closed(x).sum(axis=axes)), 1e-12)
                a, b = rng.standard_normal((2, x.r))
                self.assertLessEqual(relerr(got.to_dense(np.tile(a, k), np.tile(b, k)), closed(x, a, b).sum(axis=axes)), 1e-12)

    def test_plus_and_minus_are_refused(self):
        rng = np.random.default_rng(0)
        x, y = randn(rng), randn(rng)
        for f in (lambda: x + y, lambda: x - y):
            with self.assertRaisesRegex(TypeError, r'direct_sum(.|\n)*squash_tails'):
                f()
        for other in (1.5, None, np.ones(SHAPE)):
            for f in (lambda: x + other, lambda: x - other, lambda: other + x, lambda: other - x):
                with self.assertRaisesRegex(TypeError, r'direct_sum(.|\n)*takes a UniformTuckerTensorTrain'):
                    f()
        with self.assertRaisesRegex(TypeError, r'sum\(\[x, y\]\)\. Write x\.direct_sum\(y\)'):
            sum([x, y])


class TestAllclose(unittest.TestCase):
    def pairs(self):
        """``x`` in another gauge, on the same legs, at other widths of the Tucker edges."""
        for C in ((), (2,)):
            x = randn(np.random.default_rng(3), C)
            with self.subTest(C=C):
                yield x, x.t3svd()[0].widened(n=x.n + 2)

    def test_two_forms_of_one_tensor(self):
        for x, z in self.pairs():
            self.assertFalse(x.corewise_equal(z))
            self.assertEqual(np.shape(x.allclose(z)), x.stack_shape)
            a, b = np.random.default_rng(5).standard_normal((2,) + x.stack_shape + (x.r,))
            for boundaries in ({}, OPEN, dict(left_boundary=a, right_boundary='open'), dict(left_boundary=a, right_boundary=b)):
                self.assertTrue(np.all(x.allclose(z, **boundaries)))
                self.assertFalse(np.any(x.allclose(z * (1 + 1e-6), **boundaries)))
                for scale, close in ((1e-10, False), (1e-12, True)):     # a relative difference below the root of rounding
                    self.assertEqual({close}, set(np.ravel(x.allclose(z * (1 + scale), rtol=1e-11, **boundaries)).tolist()))

    def test_closed_with_ones_by_default(self):
        """As the ragged one: legs of other widths and in other slots, closed with ones, are no difference."""
        for x, z in self.pairs():
            self.assertTrue(np.all(x.allclose(z.widened(r=x.r + 3))))
            self.assertTrue(np.all(x.allclose(z.squash_tails())))
            self.assertFalse(np.any(x.allclose(z.squash_tails() * (1 + 1e-6))))

    def test_the_norm_of_the_difference(self):
        """Of two unrelated chains on the same legs, at one width and at two."""
        for C in ((), (2,)):
            rng = np.random.default_rng(4)
            for r in (5, 7):
                x, y = randn(rng, C), randn(rng, C, n=3, r=r)
                ends = np.pad(x.masks.tt_edge_mask, [(0, 0)] * (1 + len(C)) + [(0, r - x.r)])
                y = with_ends(y, ends[0], ends[-1])
                X = np.pad(open_tensor(x), [(0, 0)] * len(C) + [(0, r - x.r)] + [(0, 0)] * 3 + [(0, r - x.r)])
                expected = np.sqrt(np.sum((X - open_tensor(y)) ** 2, axis=(-5, -4, -3, -2, -1)))
                np.testing.assert_allclose(ut3_linalg._ut3_difference_norm(*(z.widened(r=r).apply_masks().supercores for z in (x, y)), x.shape), expected, rtol=1e-12)

    def test_an_open_leg_is_compared_slot_for_slot(self):
        x = UT3.from_t3(t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1)))
        G, masks = np.array(x.tt_supercore), np.array(x.masks.tt_edge_mask)
        G[0], masks[0] = G[0, ::-1], masks[0, ::-1]                                             # slot 0 of the left leg moved to slot 1
        moved = UT3(x.tucker_supercore, G, x.shape, ut3.UT3Masks(x.masks.tucker_edge_mask, masks))
        with self.assertRaisesRegex(ValueError, r'UniformTuckerTensorTrain.allclose: the left leg of x .* differ at slots \[0, 1\]'):
            x.allclose(moved, **OPEN)
        self.assertTrue(x.allclose(moved))

    def test_open_legs_of_two_widths(self):
        for x, z in self.pairs():
            wide = z.widened(r=x.r + 1)
            for boundaries in (OPEN, dict(right_boundary='open'), dict(left_boundary='open')):
                self.assertTrue(np.all(x.allclose(wide, **boundaries)))
                self.assertFalse(np.any(x.allclose(wide * (1 + 1e-6), **boundaries)))


if __name__ == '__main__':
    unittest.main()
