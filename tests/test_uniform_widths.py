# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The padded widths of a uniform T3 come from the widths of the input and from integers the caller gives, never from the
values of a mask: for the functions that change ranks, over many rank patterns stored at the same widths."""
import unittest

import numpy as np

import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.t3_svd as t3_svd
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo

SHAPE, N = (5, 6, 5), 6           # modes 0 and 2 can share a factor
WIDTHS = (7, 6)                   # (n, r); n is above every mode size
SHARING = (0, 1, 0)

# name: Tucker ranks, TT ranks, gaps between the real slots; a rank is one number, or one per element of a stack of 2
PATTERNS = {
    'plain':              ((3, 3, 3),                (1, 3, 3, 1),                          False),
    'uneven':             ((2, 4, 2),                (1, 2, 3, 1),                          False),
    'full':               ((7, 7, 7),                (6, 6, 6, 6),                          False),
    'not minimal':        ((6, 2, 6),                (1, 6, 5, 1),                          False),
    'wide legs':          ((3, 4, 3),                (2, 3, 4, 3),                          False),
    'rank 1':             ((1, 1, 1),                (1, 1, 1, 1),                          False),
    'rank 0':             ((0, 2, 0),                (1, 0, 2, 1),                          False),
    'gaps':               ((3, 4, 3),                (1, 3, 4, 1),                          True),
    'gaps, wide legs':    ((3, 6, 3),                (3, 4, 2, 2),                          True),
    'stack':              (((2, 6), (3, 1), (2, 6)), ((1, 1), (2, 5), (3, 2), (1, 1)),      False),
    'stack, gaps, legs':  (((5, 1), (2, 4), (5, 1)), ((2, 1), (4, 2), (1, 3), (1, 3)),      True),
}


def _mask(ranks, width, gaps, rng):
    ranks = np.asarray(ranks)
    mask = np.zeros(ranks.shape + (width,), dtype=bool)
    for index in np.ndindex(ranks.shape):
        slots = rng.permutation(width) if gaps else np.arange(width)
        mask[index][slots[:ranks[index]]] = True
    return mask


def _point(name, tied=False, squashed=False):
    """The pattern's uniform T3, with junk in the padding."""
    tucker_ranks, tt_ranks, gaps = PATTERNS[name]
    if squashed:
        ones = np.ones_like(np.asarray(tt_ranks[0])).tolist()
        tt_ranks = (ones,) + tuple(tt_ranks[1:-1]) + (ones,)
    rng = np.random.default_rng(sorted(PATTERNS).index(name))
    n, r = WIDTHS
    tkm, ttm = _mask(tucker_ranks, n, gaps, rng), _mask(tt_ranks, r, gaps, rng)
    C = tkm.shape[1:-1]
    tk, tt = rng.standard_normal((3,) + C + (n, N)), rng.standard_normal((3,) + C + (r, n, r))
    tkm[2] = tkm[0]
    if tied:
        tk[2] = tk[0]
    return tk, tt, SHAPE, (tkm, ttm)


def _elements(data):
    """The ragged cores of every stack element: the real slots, in their order."""
    tk, tt, shape, (tkm, ttm) = data
    for c in np.ndindex(tkm.shape[1:-1]):
        yield (tuple(tk[(i,) + c][tkm[(i,) + c]][:, :shape[i]] for i in range(len(shape))),
               tuple(tt[(i,) + c][np.ix_(ttm[(i,) + c], tkm[(i,) + c], ttm[(i + 1,) + c])] for i in range(len(shape))))


def _dense(cores):
    """The tensor of ragged cores, its boundary legs open."""
    (A, B, C), (F, G, H) = cores
    return np.einsum('ax,by,cz,paq,qbr,rcs->pxyzs', A, B, C, F, G, H)


class TestWidths(unittest.TestCase):
    def assert_same_tensor(self, data, expected, tol=1e-11):
        got = [_dense(cores) for cores in _elements(data)]
        self.assertEqual(len(got), len(expected))
        for a, b in zip(got, expected):
            self.assertEqual(a.shape, b.shape)
            self.assertLessEqual(np.linalg.norm(a - b), tol * np.linalg.norm(b))

    def assert_widths(self, data, C, n, r):
        tk, tt, shape, (tkm, ttm) = data
        self.assertEqual((tk.shape, tt.shape, shape), ((3,) + C + (n, N), (3,) + C + (r, n, r), SHAPE))
        self.assertEqual((tkm.shape, ttm.shape), ((3,) + C + (n,), (4,) + C + (r,)))

    def test_t3svd(self):
        n, r = WIDTHS
        for name in PATTERNS:
            for sharing in (None, SHARING):
                for caps in ({}, dict(max_tucker_ranks=2, max_tt_ranks=2), dict(max_tucker_ranks=(1, 5, 1))):
                    with self.subTest(pattern=name, sharing=sharing, caps=caps):
                        x = _point(name, tied=sharing is not None)
                        C = x[3][0].shape[1:-1]
                        y, ss_tucker, ss_tt = ut3_svd.ut3svd(x, sharing=sharing, **caps)
                        self.assert_widths(y, C, n, r)
                        self.assertEqual((ss_tucker.shape, ss_tt.shape), ((3,) + C + (n,), (4,) + C + (r,)))
                        self.assertTrue(np.all(ss_tucker[~y[3][0]] == 0) and np.all(ss_tt[~y[3][1]] == 0))
                        ragged = [t3_svd.t3svd(cores, sharing=sharing, **caps) for cores in _elements(x)]
                        self.assert_same_tensor(y, [_dense(z) for z, _, _ in ragged])
                        for c, (_, s_tucker, s_tt) in zip(np.ndindex(C), ragged):
                            for got, want in ((ss_tucker, s_tucker), (ss_tt, s_tt)):
                                for i, s in enumerate(want):
                                    padded = np.zeros(got.shape[-1])
                                    padded[:len(s)] = s
                                    self.assertLessEqual(np.linalg.norm(got[(i,) + c] - padded), 1e-11 * np.linalg.norm(s))

    def test_rank_adjustment_sweep(self):
        for name in PATTERNS:
            for sharing in (None, SHARING):
                for direction in ('right_to_left', 'left_to_right'):
                    with self.subTest(pattern=name, sharing=sharing, direction=direction):
                        x = _point(name, tied=sharing is not None)
                        y = ut3_svd.ut3_rank_adjustment_sweep(x, direction, sharing=sharing)
                        self.assert_widths(y, x[3][0].shape[1:-1], *WIDTHS)
                        self.assert_same_tensor(y, [_dense(cores) for cores in _elements(x)])

    def test_uniform_minimal(self):
        for name in PATTERNS:
            if name == 'rank 0':
                continue                                           # a fit starts from the ranks of a manifold
            for sharing in (None, SHARING):
                with self.subTest(pattern=name, sharing=sharing):
                    x = _point(name, tied=sharing is not None, squashed=True)
                    y = bfit.uniform_minimal(x, sharing)
                    self.assert_widths(y, x[3][0].shape[1:-1], *WIDTHS)
                    self.assert_same_tensor(y, [_dense(cores) for cores in _elements(x)])

    def test_retract(self):
        """The point ``x + v`` truncated to the point's ranks, against the ragged retraction of each stack element."""
        n, r = WIDTHS
        for name in PATTERNS:
            if name == 'rank 0':
                continue
            for sharing in (None, SHARING):
                with self.subTest(pattern=name, sharing=sharing):
                    x = ut3._from_data(_point(name, tied=sharing is not None))
                    C, K = x.stack_shape, (2,)
                    geometry = t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
                    p = geometry.base_point(x)
                    v = geometry.randn(p.frame if sharing is None else p, K)
                    points = [p] if C == () else list(p.unstack())
                    tangents = [v] if C == () else list(v.unstack_frame())
                    with safety.unsafe():       # at full Tucker rank v's Tucker part is rounding, which reads as untied
                        y = geometry.retract(p, v)
                        ragged = [geometry.retract(a.to_t3basepoint(), b.unstack_tangents()[k].to_t3tangent()).data
                                  for k in range(2) for a, b in zip(points, tangents)]
                    self.assert_widths(y.data, K + C, min(n, N), r)    # the frame's: nD = min(n, N), and rL = rR = r
                    self.assert_same_tensor(y.data, [_dense(cores) for cores in ragged], tol=1e-9)

    def test_retract_in_an_optimizer(self):
        """The optimizers' retraction returns a point at the widths of the point, also when the frame is narrower."""
        for name in ('plain', 'uneven', 'stack'):
            with self.subTest(pattern=name):
                x = bfit.uniform_minimal(_point(name, squashed=True))
                geometry = bgeo.UniformManifoldGeometryOps.from_point(x)
                frame, centers = ufv_conversions.ut3_orthogonal_representations(x)
                self.assertLess(frame[0].shape[-2], x[0].shape[-2])
                v = (0.1 * centers[0], 0.1 * centers[1])
                tucker, tt = geometry.retract(frame, centers, v)
                self.assertEqual((tucker.shape, tt.shape), (x[0].shape, x[1].shape))
                y = utv_operations.utv_retract(frame, centers, v)
                self.assert_same_tensor((tucker, tt, SHAPE, x[3]), [_dense(cores) for cores in _elements(y)])


class TestWidenedAndNarrowed(unittest.TestCase):
    assert_same_tensor, assert_widths = TestWidths.assert_same_tensor, TestWidths.assert_widths

    def test_round_trip(self):
        n, r = WIDTHS
        for name in PATTERNS:
            with self.subTest(pattern=name):
                x = _point(name)
                C = x[3][0].shape[1:-1]
                want = [_dense(cores) for cores in _elements(x)]
                wide = ut3_operations.ut3_widened(x, n=n + 2, r=r + 3)
                self.assert_widths(wide, C, n + 2, r + 3)
                self.assert_same_tensor(wide, want, tol=0)
                self.assertFalse(wide[3][0][..., n:].any() or wide[3][1][..., r:].any())
                back = ut3_operations.ut3_narrowed(wide, n=n, r=r)
                for a, b in zip(back[:2] + back[3], x[:2] + x[3]):
                    self.assertTrue(np.array_equal(a, b))
                self.assert_widths(ut3_operations.ut3_widened(x, r=r + 1), C, n, r + 1)
                self.assert_widths(ut3_operations.ut3_narrowed(wide, n=n + 1), C, n + 1, r + 3)

    def test_narrowed_to_the_ranks_after_a_t3svd(self):
        for name in PATTERNS:
            with self.subTest(pattern=name):
                x, _, _ = ut3._from_data(_point(name)).t3svd()
                n, r = int(x.tucker_ranks.max()), int(x.tt_ranks.max())
                y = x.narrowed(n=n, r=r)
                self.assert_widths(y.data, x.stack_shape, n, r)
                self.assert_same_tensor(y.data, [_dense(cores) for cores in _elements(x.data)], tol=0)
                self.assert_widths(y.widened(*WIDTHS).data, x.stack_shape, *WIDTHS)

    def test_narrowed_keeps_every_real_slot(self):
        x = ut3._from_data(_point('uneven'))                       # Tucker ranks (2, 4, 2), TT ranks (1, 2, 3, 1)
        with self.assertRaisesRegex(ValueError, r'Tucker edge 1 has 2 real slot\(s\) past the width 2'):
            x.narrowed(n=2)
        with self.assertRaisesRegex(ValueError, r'TT edge 2 has 1 real slot\(s\) past the width 2'):
            x.narrowed(r=2)
        tk, tt, shape, (tkm, ttm) = _point('uneven')               # a leg's slot is a slot like any other
        ttm = ttm.copy()
        ttm[0] = np.arange(WIDTHS[1]) == WIDTHS[1] - 1
        with self.assertRaisesRegex(ValueError, r'TT edge 0 has 1 real slot\(s\) past the width 5'):
            ut3_operations.ut3_narrowed((tk, tt, shape, (tkm, ttm)), r=5)

    def test_wrong_way(self):
        x, (n, r) = ut3._from_data(_point('rank 1')), WIDTHS
        for call in (lambda: x.widened(n=n - 1), lambda: x.widened(r=r - 1),
                     lambda: x.narrowed(n=n + 1), lambda: x.narrowed(r=r + 1), lambda: x.narrowed(r=-1)):
            with self.assertRaisesRegex(ValueError, 'the widths'):
                call()


if __name__ == '__main__':
    unittest.main()
