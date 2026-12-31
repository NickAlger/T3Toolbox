# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The padded widths of a uniform T3 come from the widths of the input and from integers the caller gives, never from the
values of a mask: for the functions that change ranks, over many rank patterns stored at the same widths."""
import unittest

import numpy as np

import _frames_as_data as frames_as_data
from _masking_caller import orthogonal_representations, retracted
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.t3_svd as t3_svd
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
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
    return _uniform(tucker_ranks, tt_ranks, WIDTHS, gaps, sorted(PATTERNS).index(name), tied)


def _uniform(tucker_ranks, tt_ranks, widths, gaps, seed, tied=False):
    """A random uniform T3 of these ranks at these widths, with junk in the padding."""
    rng = np.random.default_rng(seed)
    n, r = widths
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


def _widened(x, n=None, r=None):
    """The raw data of a uniform T3 at larger widths: its supercores and its masks widened."""
    return (*ut3_operations.ut3_widened(x[:2], n=n, r=r), x[2], ut3_masking.ut3_widened_masks(x[3], n=n, r=r))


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
                        cores, masks, ss_tucker, ss_tt = ut3_svd.ut3svd(x[:2], x[2], x[3], sharing=sharing, **caps)
                        y = (*cores, SHAPE, masks)
                        self.assert_widths(y, C, n, r)
                        self.assertEqual((ss_tucker.shape, ss_tt.shape), ((3,) + C + (n,), (4,) + C + (r,)))
                        self.assertTrue(np.all(ss_tucker[~y[3][0]] == 0) and np.all(ss_tt[~y[3][1]] == 0))
                        ragged = [t3_svd.t3svd(cores, sharing=sharing, **caps) for cores in _elements(x)]
                        self.assert_same_tensor(y, [_dense(z) for z, _, _ in ragged])
                        for c, (_, s_tucker, s_tt) in zip(np.ndindex(C), ragged):
                            for got, want, mask in ((ss_tucker, s_tucker, y[3][0]), (ss_tt, s_tt, y[3][1])):
                                for i, s in enumerate(want):
                                    padded = np.zeros(got.shape[-1])
                                    padded[np.flatnonzero(mask[(i,) + c])[:len(s)]] = s      # on the real slots
                                    self.assertLessEqual(np.linalg.norm(got[(i,) + c] - padded), 1e-11 * np.linalg.norm(s))

    def test_rank_adjustment_sweep(self):
        for name in PATTERNS:
            for sharing in (None, SHARING):
                for direction in ('right_to_left', 'left_to_right'):
                    with self.subTest(pattern=name, sharing=sharing, direction=direction):
                        x = _point(name, tied=sharing is not None)
                        cores, masks = ut3_svd.ut3_rank_adjustment_sweep(x[:2], x[2], x[3], direction, sharing=sharing)
                        y = (*cores, SHAPE, masks)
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
                    self.assert_widths(y.data, K + C, n, r)            # the frame's, which are the point's: nD = n, and rL = rR = r
                    self.assert_same_tensor(y.data, [_dense(cores) for cores in ragged], tol=1e-9)

    def test_retract_in_an_optimizer(self):
        """The optimizers' retraction returns a point at the widths of the point, which are those of its frame, also where a mode is narrower."""
        for name in ('plain', 'uneven', 'stack'):
            with self.subTest(pattern=name):
                x = bfit.uniform_minimal(_point(name, squashed=True))
                geometry = bgeo.UniformManifoldGeometryOps.from_point(x)
                frame, centers = orthogonal_representations(x)
                self.assertEqual(frame[0].shape[-2], x[0].shape[-2])
                v = (0.1 * centers[0], 0.1 * centers[1])
                tucker, tt = geometry.retract(frame, centers, v)
                self.assertEqual((tucker.shape, tt.shape), (x[0].shape, x[1].shape))
                y = retracted(frame, centers, v)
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
                wide = _widened(x, n=n + 2, r=r + 3)
                self.assert_widths(wide, C, n + 2, r + 3)
                self.assert_same_tensor(wide, want, tol=0)
                self.assertFalse(wide[3][0][..., n:].any() or wide[3][1][..., r:].any())
                cores, masks = ut3_operations.ut3_narrowed(wide[:2], wide[3], n=n, r=r)
                for a, b in zip(cores + masks, x[:2] + x[3]):
                    self.assertTrue(np.array_equal(a, b))
                self.assert_widths(_widened(x, r=r + 1), C, n, r + 1)
                cores, masks = ut3_operations.ut3_narrowed(wide[:2], wide[3], n=n + 1)
                self.assert_widths((*cores, SHAPE, masks), C, n + 1, r + 3)

    def test_narrowed_to_the_ranks_after_a_t3svd(self):
        for name in PATTERNS:
            with self.subTest(pattern=name):
                x, _, _ = ut3._from_data(_point(name)).t3svd()
                n = max(1, int(x.tucker_ranks.max()))                                    # rank 0 is stored at width 1
                r = int(np.nonzero(x.masks.tt_edge_mask)[-1].max(initial=-1)) + 1       # a leg's slots stay, so the last one counts
                self.assertTrue(name in ('gaps', 'gaps, wide legs', 'stack, gaps, legs') or r == x.tt_ranks.max())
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
            ut3_operations.ut3_narrowed((tk, tt), (tkm, ttm), r=5)

    def test_wrong_way(self):
        x, (n, r) = ut3._from_data(_point('rank 1')), WIDTHS
        for call in (lambda: x.widened(n=n - 1), lambda: x.widened(r=r - 1),
                     lambda: x.narrowed(n=n + 1), lambda: x.narrowed(r=r + 1), lambda: x.narrowed(r=-1)):
            with self.assertRaisesRegex(ValueError, 'the widths'):
                call()


# Rank increases at the widths (3, 3): the old ranks, the target's. A new block is 3 wide by default.
OLD_WIDTHS = (3, 3)
INCREASES = {
    'one Tucker edge':  (((2, 2, 2), (1, 2, 2, 1)),  ((2, 3, 2), (1, 2, 2, 1))),
    'one bond':         (((3, 3, 3), (1, 3, 2, 1)),  ((3, 3, 3), (1, 3, 3, 1))),
    'every edge':       (((2, 2, 2), (1, 2, 2, 1)),  ((3, 4, 3), (1, 3, 3, 1))),
    'the whole block':  (((2, 2, 2), (1, 2, 2, 1)),  ((5, 5, 5), (1, 5, 5, 1))),
    'nothing':          (((2, 3, 2), (1, 2, 2, 1)),  ((2, 3, 2), (1, 2, 2, 1))),
    'from rank 1':      (((1, 1, 1), (1, 1, 1, 1)),  ((3, 3, 3), (1, 3, 3, 1))),
    'the zero tensor':  (((0, 0, 0), (1, 0, 0, 1)),  ((3, 3, 3), (1, 3, 3, 1))),
    'a stack':          ((((2, 1), (3, 1), (2, 1)), ((1, 1), (2, 1), (2, 1), (1, 1))),
                         (((3, 2), (3, 4), (3, 2)), ((1, 1), (3, 2), (2, 2), (1, 1)))),
}


def _old_point(name, tied):
    """(x_old, its frame, its centers and their masks): the empty frame and no centers for the zero tensor."""
    x = _uniform(*INCREASES[name][0], OLD_WIDTHS, gaps=name != 'one bond', seed=sorted(INCREASES).index(name), tied=tied)
    x[3][1][0], x[3][1][-1] = np.arange(3) < 1, np.arange(3) < 1               # the legs' real slot first, as squashed
    if name == 'the zero tensor':
        return x, frames_as_data.ufv_empty_frame(SHAPE, N), None, None
    frame, centers = orthogonal_representations(x)
    return x, frame, centers, ufv_masking.ufv_coordinate_masks(frame[5])


class TestAugmentedFrameWidths(unittest.TestCase):
    assert_same_tensor = TestWidths.assert_same_tensor

    def assert_frame_of(self, frame, old, widths, target, centers=None):
        """``frame``: at ``widths``, with the stores of the target ranks, orthonormal, holding the old
        point, whose centers there are ``centers`` (None: the old ones, placed)."""
        x, _, old_centers, old_masks = old
        (D, U, L, R), masks, C, (nD, nU, rL, rR) = frame[:4], frame[5], x[3][0].shape[1:-1], widths
        self.assertEqual([A.shape for A in (D, U, L, R)],
                         [(3,) + C + s for s in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR))])
        self.assertEqual([m.shape for m in masks], [(3,) + C + (nD,), (3,) + C + (nU,), (4,) + C + (rL,), (4,) + C + (rR,)])
        self.assertTrue(np.array_equal(masks[0].sum(axis=-1), target[0]))
        self.assertTrue(np.array_equal(masks[2].sum(axis=-1)[:-1], target[1][:-1]))
        D, U, L, R = ufv_masking.ufv_apply_frame_masks(frame[:4], frame[4], frame[5])
        for i, *c in np.ndindex((3,) + C):
            at = (i,) + tuple(c)
            d, u, l, r, l1, r1 = (m[j][tuple(c)] for m, j in zip(masks + masks[2:], (i, i, i, i, i + 1, i + 1)))
            grams = [(np.einsum('ax,bx->ab', D[at], D[at]), d), (np.einsum('anb,amb->nm', U[at], U[at]), u)]
            grams += [(np.einsum('anb,anc->bc', L[at], L[at]), l1)] if i < 2 else []       # the last left core and the first
            grams += [(np.einsum('anb,cnb->ac', R[at], R[at]), r)] if i > 0 else []        #   right core are carriers
            for gram, real in grams:
                self.assertLessEqual(np.linalg.norm(gram - np.diag(real.astype(float))), 1e-12)
        if centers is None:
            centers = frames_as_data.ufv_augmented_centers(old_centers, old_masks, frame)
        point = (*ufv_operations.ufv_point_cores(frame[:4], centers), frame[4], ufv_masking.ufv_point_cores_masks(frame[5]))
        got = [_dense(cores) for cores in _elements(point)]
        for a, b in zip(got, [_dense(cores) for cores in _elements(x)]):
            self.assertLessEqual(np.linalg.norm(a - b), 1e-12 * np.linalg.norm(b))

    def cases(self):
        for name, (_, target) in INCREASES.items():
            for sharing in (None, SHARING):
                with self.subTest(increase=name, sharing=sharing):
                    yield _old_point(name, sharing is not None), tuple(np.asarray(r) for r in target), sharing

    def test_augmented_frame(self):
        for old, target, sharing in self.cases():
            empty = old[2] is None
            for blocks in ((3, 3), (4, 5)) if empty else ((None, None), (4, 5)):
                frame, split = frames_as_data.ufv_augmented_frame(
                    old[1], *target, sharing=sharing, tucker_block=blocks[0], tt_block=blocks[1])
                Na, Rb = (0, 1) if empty else OLD_WIDTHS
                self.assertEqual(split, (Na, Rb))
                nT, rT = Na + (blocks[0] or 3), Rb + (blocks[1] or 3)
                self.assert_frame_of(frame, old, (nT, nT, rT, rT), target)

    def test_a_pass_keeps_the_widths(self):
        """One aligning pass, at the frame's own ranks and truncating back to the old point's."""
        rng = np.random.default_rng(0)
        for old, target, sharing in self.cases():
            frame, split = frames_as_data.ufv_augmented_frame(old[1], *target, sharing=sharing, tucker_block=4,
                                                                        tt_block=5)
            nT, rT = frame[0].shape[-2], frame[2].shape[-1]
            v = tuple(rng.standard_normal(s) for s in ufv_operations.ufv_coordinate_shapes(frame[:4]))
            own = tuple(m.sum(axis=-1) for m in old[0][3])
            for ranks in ((None, None), own):
                got, _ = frames_as_data.utv_align_augmented_frame(frame, v, split, *ranks, sharing=sharing)
                self.assert_frame_of(got, old, (nT, nT, rT, rT), target if ranks[0] is None else own)

    def test_the_loop_runs_at_one_width(self):
        """Every pass, oversampled, truncating or later, sees a frame at the old widths plus the level plus the oversampling."""
        rng = np.random.default_rng(2)
        for name, (_, target) in INCREASES.items():
            if name in ('nothing', 'a stack'):
                continue                                                    # no pass; refused
            old = _old_point(name, False)
            for oversampling, level in ((2, (6, 6, 5, 5)), (0, (6, 6, 5, 6))):
                seen = []

                def project(frame, hint):
                    seen.append((frame[0].shape, frame[2].shape))
                    return tuple(rng.standard_normal(s) for s in ufv_operations.ufv_coordinate_shapes(frame[:4]))
                with self.subTest(increase=name, oversampling=oversampling):
                    frame, _ = frames_as_data.ufv_aligned_augmented_frame(
                        old[1], *target, None, project, level, oversampling=oversampling, max_passes=5, tol=0.0)
                    Na, Rb = (0, 1) if old[2] is None else OLD_WIDTHS
                    nT, rT = Na + 6, Rb + max(level[2:]) + oversampling     # the Tucker block stops at N = 6
                    self.assertEqual(seen, [((3, nT, N), (3, rT, nT, rT))] * 5)
                    self.assert_frame_of(frame, old, level, tuple(np.asarray(k) for k in target))

    def test_augmented_start(self):
        """The start has the widths of x_old's frame, whatever the target ranks."""
        rng = np.random.default_rng(1)
        n, r = 5, 5
        index = np.stack([rng.integers(0, k, 30) for k in SHAPE])
        batch = bfit.EntriesBatch(index, rng.standard_normal(30))
        for name, (_, target) in INCREASES.items():
            if name == 'a stack':
                continue                                                # refused: the alignment stops on a tolerance
            for sharing in (None, SHARING):
                for max_passes in (0, 5):
                    with self.subTest(increase=name, sharing=sharing, max_passes=max_passes):
                        x = _widened(_old_point(name, sharing is not None)[0], n=n, r=r)
                        (frame, centers), _, _ = bfit.augmented_start(batch, x, *target, sharing=sharing, max_passes=max_passes)
                        widths = ufv_masking.ufv_frame_widths(N, n, r)
                        self.assert_frame_of(frame, (x, None, None, None), widths,
                                             tuple(np.asarray(k) for k in target), centers)
                        self.assertEqual((centers[0].shape, centers[1].shape), ((3, n, N), (3, r, n, r)))

    def test_a_target_above_the_widths(self):
        """Refused with the call that makes room; that call does."""
        batch = bfit.EntriesBatch(np.zeros((3, 1), dtype=int), np.ones(1))
        for name in ('every edge', 'the zero tensor'):
            x = _old_point(name, False)[0]
            for target in (((4, 4, 4), (1, 3, 3, 1)), ((3, 4, 3), (1, 3, 3, 1)), ((3, 4, 4), (1, 3, 4, 1))):
                with self.subTest(old=name, target=target):
                    n, r = max(3, *target[0]), max(3, *target[1])
                    with self.assertRaisesRegex(ValueError, r'n=3 and r=3. Widen it first: x_old.widened\(n=%d, r=%d\)' % (n, r)):
                        bfit.augmented_start(batch, x, *target)
                    bfit.augmented_start(batch, _widened(x, n=n, r=r), *target, max_passes=1)

    def test_the_frontend(self):
        """The default blocks are as wide as x_old, the zero tensor's too."""
        for name in ('every edge', 'the zero tensor'):
            x = ut3._from_data(_old_point(name, False)[0])
            p, (Na, Rb) = ubv.UT3BasePoint.augmented(x, (3, 3, 3), (1, 3, 3, 1))
            self.assertEqual((p.frame.nD - Na, p.frame.rL - Rb), OLD_WIDTHS)
            self.assertTrue(p.to_ut3().allclose(x))
            with self.assertRaisesRegex(ValueError, 'tucker_block = 3 wide'):
                ubv.UT3BasePoint.augmented(x, (5, 6, 5), (1, 5, 5, 1))
            p, _ = ubv.UT3BasePoint.augmented(x, (5, 6, 5), (1, 5, 5, 1), tucker_block=6, tt_block=5)
            self.assertEqual((p.frame.nD - Na, p.frame.rL - Rb), (6, 5))


if __name__ == '__main__':
    unittest.main()
