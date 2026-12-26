# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The uniform functions of the chain, ``cores = (tucker_supercore, tt_supercore)`` alone, against dense contractions on the whole
``N``-box: random full arrays, every slot real, no masks and no ragged layer; and beside them the functions of the masks,
``masks = (shape, tucker_edge_mask, tt_edge_mask)``. A function that has both halves is also asked that masking and it commute."""
import unittest

import numpy as np

import t3toolbox.backend.algebra.ut3_masking as um
import t3toolbox.backend.algebra.ut3_operations as uo

n, r, N = 4, 6, 5                                       # and d is at most 3
STACKS = ((), (2,), (2, 3))


def cores_of(rng, d, C=(), n=n, r=r, N=N):
    return rng.standard_normal((d,) + C + (n, N)), rng.standard_normal((d,) + C + (r, n, r))


def masks_of(rng, d, C=(), n=n, r=r, N=N):
    """Gappy masks, the legs' too, unlike in each stack element."""
    return tuple(int(k) for k in rng.integers(2, N + 1, d)), rng.random((d,) + C + (n,)) < 0.6, rng.random((d + 1,) + C + (r,)) < 0.6


def dense(cores):
    """The tensor with both legs as axes, ``C + (r,) + (N,)*d + (r,)``."""
    B, G = cores
    T = np.einsum('...anb,...no->...aob', G[0], B[0])
    for Bi, Gi in zip(B[1:], G[1:]):
        s = Bi.ndim - 2
        core = np.einsum('...anb,...no->...aob', Gi, Bi)
        T = np.einsum(T, list(range(s)) + list(range(s, T.ndim)), core, list(range(s)) + [T.ndim - 1, T.ndim, T.ndim + 1],
                      list(range(T.ndim - 1)) + [T.ndim, T.ndim + 1])
    return T


def masked(cores, masks):
    """The supercores, zero outside the real slots, by plain loops over the edges."""
    B, G = (np.array(a) for a in cores)
    shape, mn, mr = masks
    for i in range(len(shape)):
        B[i] *= mn[i][..., :, None] * (np.arange(B.shape[-1]) < shape[i])
        G[i] *= mr[i][..., :, None, None] * mn[i][..., None, :, None] * mr[i + 1][..., None, None, :]
    return B, G


class Case(unittest.TestCase):

    def assert_close(self, a, b):
        self.assertEqual(np.shape(a), np.shape(b))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11 * (1.0 + np.max(np.abs(b), initial=0.0)))

    def assert_equal_arrays(self, got, want):
        self.assertEqual(len(got), len(want))
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a, b)

    def assert_masks(self, got, shape, tucker, tt):
        self.assertEqual(got[0], tuple(shape))
        for a, b in zip(got[1:], (tucker, tt)):
            self.assertIs(type(a), np.ndarray)
            self.assertEqual(a.dtype, bool)
            np.testing.assert_array_equal(a, b)

    def cases(self, d_min=1):
        rng = np.random.default_rng(0)
        for d in range(d_min, 4):
            for C in STACKS:
                with self.subTest(d=d, C=C):
                    yield rng, d, C


class TestTheSupercores(Case):
    """Each function of the chain against the dense tensor."""

    def test_reverse(self):
        for rng, d, C in self.cases():
            x, s = cores_of(rng, d, C), len(C)
            backwards = tuple(range(s)) + tuple(reversed(range(s, s + d + 2)))
            self.assert_close(dense(uo.ut3_reverse(x)), dense(x).transpose(backwards))

    def test_segment(self):
        """The two pieces of a cut chain, contracted over the cut bond, are the chain; slices are Python's."""
        for rng, d, C in self.cases(d_min=2):
            x, s = cores_of(rng, d, C), len(C)
            for cut in range(1, d):
                first, second = uo.ut3_segment(x, None, cut), uo.ut3_segment(x, cut - d)
                self.assertEqual((len(first[0]), len(second[0])), (cut, d - cut))
                A, B = dense(first), dense(second)
                a = list(range(s + cut + 2))
                b = list(range(s)) + [a[-1]] + list(range(len(a), len(a) + d - cut + 1))
                self.assert_close(np.einsum(A, a, B, b, a[:-1] + b[s + 1:]), dense(x))
            with self.assertRaisesRegex(ValueError, 'at least one site'):
                uo.ut3_segment(x, 1, 1)

    def test_concatenate(self):
        for rng, d, C in self.cases():
            pieces, s = [cores_of(rng, k, C) for k in (d, 1, 2)], len(C)
            want = dense(pieces[0])
            for p in pieces[1:]:
                P, a = dense(p), list(range(want.ndim))
                b = list(range(s)) + [a[-1]] + list(range(len(a), len(a) + P.ndim - s - 1))
                want = np.einsum(want, a, P, b, a[:-1] + b[s + 1:])
            self.assert_close(dense(uo.ut3_concatenate(pieces)), want)

    def test_concatenate_refuses(self):
        rng = np.random.default_rng(0)
        x = cores_of(rng, 2, (2,))
        for other in (dict(n=n + 1), dict(r=r + 1), dict(N=N + 1)):
            with self.subTest(other), self.assertRaisesRegex(ValueError, 'different widths'):
                uo.ut3_concatenate([x, cores_of(rng, 1, (2,), **other)])
        with self.assertRaisesRegex(ValueError, 'different stack shapes'):
            uo.ut3_concatenate([x, cores_of(rng, 1, (3,))])
        with self.assertRaisesRegex(ValueError, 'at least one piece'):
            uo.ut3_concatenate([])

    def test_widened(self):
        """The tensor with zero slots appended to its two legs."""
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            y = uo.ut3_widened(x, n=n + 2, r=r + 3)
            self.assertEqual((y[0].shape, y[1].shape), ((d,) + C + (n + 2, N), (d,) + C + (r + 3, n + 2, r + 3)))
            self.assert_close(dense(y), np.pad(dense(x), [(0, 0)] * len(C) + [(0, 3)] + [(0, 0)] * d + [(0, 3)]))
            self.assert_close(dense(uo.ut3_widened(x, n=n + 1)), dense(x))
            with self.assertRaisesRegex(ValueError, 'must be >= the present ones'):
                uo.ut3_widened(x, r=r - 1)

    def test_unstack_and_stack(self):
        """Element ``c`` of the tree has the tensor ``T[c]``."""
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            tree, T = uo.ut3_unstack(x), dense(x)
            for c in np.ndindex(C):
                leaf = tree
                for k in c:
                    leaf = leaf[k]
                self.assert_close(dense(leaf), T[c])
            self.assert_equal_arrays(uo.ut3_stack(tree), x)


class TestTheMasks(Case):
    """The exact masks that each function of the masks returns: host boolean arrays, and ``shape`` a tuple."""

    def test_reverse(self):
        for rng, d, C in self.cases():
            shape, mn, mr = m = masks_of(rng, d, C)
            self.assert_masks(um.ut3_reverse_masks(m), [shape[d - 1 - i] for i in range(d)], [mn[d - 1 - i] for i in range(d)],
                              [mr[d - i] for i in range(d + 1)])

    def test_segment(self):
        for rng, d, C in self.cases():
            shape, mn, mr = m = masks_of(rng, d, C)
            for a in range(d):
                for b in range(a + 1, d + 1):
                    self.assert_masks(um.ut3_segment_masks(m, a, b), [shape[i] for i in range(a, b)], [mn[i] for i in range(a, b)],
                                      [mr[i] for i in range(a, b + 1)])
            with self.assertRaisesRegex(ValueError, 'at least one site'):
                um.ut3_segment_masks(m, d)

    def test_concatenate(self):
        """The pieces of a cut chain join into the chain's masks."""
        for rng, d, C in self.cases(d_min=2):
            m = masks_of(rng, d, C)
            for cut in range(1, d):
                self.assert_masks(um.ut3_concatenate_masks([um.ut3_segment_masks(m, 0, cut), um.ut3_segment_masks(m, cut)]), *m)

    def test_a_seam_that_does_not_fit(self):
        """One slot moved, in one element of a stack: as many real slots, at other places."""
        rng = np.random.default_rng(0)
        for C in STACKS:
            with self.subTest(C=C):
                (s1, n1, r1), (s2, n2, r2) = masks_of(rng, 2, C), masks_of(rng, 1, C)
                r1[-1] = r2[0] = [True, False, True, False, False, True]
                um.ut3_concatenate_masks([(s1, n1, r1), (s2, n2, r2)])
                r2[(0,) + (0,) * len(C)] = [True, True, False, False, False, True]
                with self.assertRaisesRegex(ValueError, r'at bond 2: the right leg of piece 0 and the left leg of piece 1 do not fit: '
                                                        r'their real slots differ at slots \[1, 2\]'):
                    um.ut3_concatenate_masks([(s1, n1, r1), (s2, n2, r2)])

    def test_concatenate_refuses(self):
        rng = np.random.default_rng(0)
        m = masks_of(rng, 2, (2,))
        for other in (dict(n=n + 1), dict(r=r + 1)):
            with self.subTest(other), self.assertRaisesRegex(ValueError, 'different widths'):
                um.ut3_concatenate_masks([m, masks_of(rng, 1, (2,), **other)])
        with self.assertRaisesRegex(ValueError, 'different stack shapes'):
            um.ut3_concatenate_masks([m, masks_of(rng, 1, (3,))])
        with self.assertRaisesRegex(ValueError, 'at least one piece'):
            um.ut3_concatenate_masks([])

    def test_widened(self):
        for rng, d, C in self.cases():
            shape, mn, mr = m = masks_of(rng, d, C)
            wide = lambda mask, k: np.concatenate([mask, np.zeros(mask.shape[:-1] + (k,), dtype=bool)], axis=-1)
            self.assert_masks(um.ut3_widened_masks(m, n=n + 2, r=r + 3), shape, wide(mn, 2), wide(mr, 3))
            self.assert_masks(um.ut3_widened_masks(m, r=r + 1), shape, mn, wide(mr, 1))
            with self.assertRaisesRegex(ValueError, 'must be >= the present ones'):
                um.ut3_widened_masks(m, n=n - 1)

    def test_unstack_and_stack(self):
        for rng, d, C in self.cases():
            shape, mn, mr = m = masks_of(rng, d, C)
            tree = um.ut3_unstack_masks(m)
            for c in np.ndindex(C):
                leaf = tree
                for k in c:
                    leaf = leaf[k]
                self.assert_masks(leaf, shape, [mn[i][c] for i in range(d)], [mr[i][c] for i in range(d + 1)])
            self.assert_masks(um.ut3_stack_masks(tree), *m)

    def test_a_stack_has_one_shape(self):
        rng = np.random.default_rng(0)
        _, mn, mr = masks_of(rng, 2)
        with self.assertRaisesRegex(ValueError, 'one shape'):
            um.ut3_stack_masks((((4, 5), mn, mr), ((5, 4), mn, mr)))


class TestTheTwoHalves(Case):
    """``masked(f(cores), f_masks(masks)) = f(masked(cores, masks))``, exactly, on gappy masks and legs."""

    def test_masking_commutes(self):
        PAIRS = {'reverse': (uo.ut3_reverse, um.ut3_reverse_masks, ()),
                 'segment': (uo.ut3_segment, um.ut3_segment_masks, (0, -1)),
                 'widened': (uo.ut3_widened, um.ut3_widened_masks, (n + 1, r + 2))}
        for rng, d, C in self.cases(d_min=2):
            x, m = cores_of(rng, d, C), masks_of(rng, d, C)
            for name, (on_cores, on_masks, args) in PAIRS.items():
                with self.subTest(name):
                    self.assert_equal_arrays(masked(on_cores(x, *args), on_masks(m, *args)), on_cores(masked(x, m), *args))

    def test_concatenate(self):
        for rng, d, C in self.cases(d_min=2):
            m = masks_of(rng, d, C)
            xx = [cores_of(rng, 1, C), cores_of(rng, d - 1, C)]
            mm = [um.ut3_segment_masks(m, 0, 1), um.ut3_segment_masks(m, 1)]
            self.assert_equal_arrays(masked(uo.ut3_concatenate(xx), um.ut3_concatenate_masks(mm)),
                                     uo.ut3_concatenate([masked(p, q) for p, q in zip(xx, mm)]))

    def test_unstack(self):
        rng = np.random.default_rng(0)
        x, m = cores_of(rng, 3, (2,)), masks_of(rng, 3, (2,))
        for cores, masks, want in zip(uo.ut3_unstack(x), um.ut3_unstack_masks(m), uo.ut3_unstack(masked(x, m))):
            self.assert_equal_arrays(masked(cores, masks), want)


if __name__ == '__main__':
    unittest.main()
