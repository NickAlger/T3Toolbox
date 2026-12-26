# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""A uniform function that keeps the boundary legs leaves them exactly as they were: slot ``k`` of a leg is component ``k`` of what
the caller joins to it, so the end masks and the slots do not move, wide and with gaps as they may be.

Tensors are compared slot for slot: an open leg is an axis as wide as the padding, zero off its real slots. The expected one
is the ragged library's result for the T3 cut out by the masks, put back into those slots."""
import unittest

import numpy as np

import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as opt
import t3toolbox.safety as safety
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.optimization.fitting as bfit

WIDTHS = (5, 6)                       # (n, r)
OPEN = ('open', 'open')
bits = lambda *rows: np.array(rows, dtype=bool)

# the end masks: one row for each stack element
WIDE = bits([1, 0, 1, 1, 0, 0]), bits([0, 1, 0, 0, 1, 0])
WIDE_STACK = bits([1, 0, 1, 1, 0, 0], [0, 0, 0, 1, 0, 1]), bits([0, 1, 0, 0, 1, 0], [1, 1, 0, 0, 0, 1])
ONE_SLOT = bits([0, 0, 0, 1, 0, 0]), bits([0, 0, 0, 0, 0, 1])

# name: shape, Tucker ranks, interior TT ranks, end masks, sharing labels that fit
CASES = {
    'wide':         ((6, 5, 6), (3, 4, 3),                 (4, 5),           WIDE,       (0, 1, 0)),
    'stacked':      ((6, 5, 6), ((3, 2), (4, 3), (3, 2)),  ((4, 2), (5, 3)), WIDE_STACK, (0, 1, 0)),
    'one slot':     ((6, 5, 6), (3, 4, 3),                 (3, 3),           ONE_SLOT,   (0, 1, 0)),
    'one mode':     ((6,),      (4,),                      (),               WIDE,       (0,)),
    'two modes':    ((6, 6),    (5, 5),                    (4,),             WIDE,       (0, 0)),
}


def uniform(name, tied):
    """The case's uniform T3: gaps in every mask, the end masks as given, junk in the padding."""
    shape, tucker_ranks, bonds, (left, right), sharing = CASES[name]
    rng, (n, r), d, N = np.random.default_rng(sorted(CASES).index(name)), WIDTHS, len(shape), 7
    C = (len(left),) if len(left) > 1 else ()

    def mask(ranks, width):
        out = np.zeros((len(ranks),) + C + (width,), dtype=bool)
        for at in np.ndindex(out.shape[:-1]):
            out[at][rng.permutation(width)[:np.asarray(ranks)[at]]] = True
        return out
    tkm = mask(tucker_ranks, n)
    ttm = np.concatenate([left.reshape((1,) + C + (r,)), mask(bonds, r).reshape((d - 1,) + C + (r,)), right.reshape((1,) + C + (r,))])
    tk, tt = rng.standard_normal((d,) + C + (n, N)), rng.standard_normal((d,) + C + (r, n, r))
    for i in range(d):
        j = sharing.index(sharing[i])
        tkm[i] = tkm[j]
        if tied:
            tk[i] = tk[j]
    return ut3.UniformTuckerTensorTrain(tk, tt, shape, ut3.UT3Masks(tkm, ttm))


def slots(u, c):
    """The real slots of every Tucker edge and bond of the stack element ``c``."""
    return tuple([np.flatnonzero(m[(slice(None),) + c][i]) for i in range(len(m))] for m in u.masks.data)


def cut_out(u, c):
    """The ragged T3 of the stack element ``c``: the real slots, in their order."""
    kn, kr = slots(u, c)
    at = lambda sc, i: np.asarray(sc)[(i,) + c]
    return t3.TuckerTensorTrain(
        tuple(at(u.tucker_supercore, i)[np.ix_(kn[i], np.arange(N))] for i, N in enumerate(u.shape)),
        tuple(at(u.tt_supercore, i)[np.ix_(kr[i], kn[i], kr[i + 1])] for i in range(u.d)))


def dense(x):
    """The tensor of a ragged T3 with its legs as axes, by plain contractions."""
    T = np.eye(x.tt_ranks[0])
    for B, G in zip(*x.data):
        T = np.einsum('...a,abc,bn->...nc', T, G, B)
    return T


def on_the_legs(T, left, right):
    """A tensor whose legs list the real slots, put into those slots of legs as wide as the masks."""
    out = np.zeros((len(left),) + T.shape[1:-1] + (len(right),))
    out[np.ix_(left, *(range(N) for N in T.shape[1:-1]), right)] = T
    return out


CAPS = dict(max_tucker_ranks=2, max_tt_ranks=2)
METHODS = {     # name: (the uniform function, the ragged one, whether it takes sharing)
    'down_orthogonalize':   (lambda x, s: x.down_orthogonalize_tucker_cores(),  lambda x, s: x, False),
    'up_orthogonalize':     (lambda x, s: x.up_orthogonalize_tt_cores(),        lambda x, s: x, False),
    'left_orthogonalize':   (lambda x, s: x.left_orthogonalize_tt_cores(),      lambda x, s: x, False),
    'right_orthogonalize':  (lambda x, s: x.right_orthogonalize_tt_cores(),     lambda x, s: x, False),
    't3svd':                (lambda x, s: x.t3svd(sharing=s)[0],                lambda x, s: x, True),
    't3svd, capped':        (lambda x, s: x.t3svd(sharing=s, **CAPS)[0],        lambda x, s: x.t3svd(sharing=s, **CAPS)[0], True),
    't3svd, orthogonal in': (lambda x, s: x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores().t3svd(
                                 assume_orthogonal=True, **CAPS)[0],            lambda x, s: x.t3svd(**CAPS)[0], False),
    'adjust, to the left':  (lambda x, s: x.rank_adjustment_sweep('right_to_left', sharing=s), lambda x, s: x, True),
    'adjust, to the right': (lambda x, s: x.rank_adjustment_sweep('left_to_right', sharing=s), lambda x, s: x, True),
    'base_point':           (lambda x, s: (t3m.MANIFOLD if s is None else t3m.shared(t3m.MANIFOLD, s)).base_point(x).to_ut3(),
                             lambda x, s: x, True),
    'base point of a t3svd': (lambda x, s: ubv.ut3svd_orthogonal_representations(x, sharing=s, **CAPS)[0].to_ut3(),
                              lambda x, s: x.t3svd(sharing=s, **CAPS)[0], True),
}


class TestLegsStay(unittest.TestCase):
    def assert_on_the_same_legs(self, y, end_masks, expected, tol=1e-10):
        """``y`` has these end masks, and its tensors, slot for slot, are the ``expected`` ones, whose legs list the real slots."""
        ttm = y.masks.tt_edge_mask
        for got, want in zip((ttm[0], ttm[-1]), end_masks):
            np.testing.assert_array_equal(got, np.broadcast_to(want, got.shape))
        left, right = (np.asarray(m) for m in (ttm[0], ttm[-1]))
        for c, T in expected:
            W = on_the_legs(T, left[c], right[c])
            Y = on_the_legs(dense(cut_out(y, c)), left[c], right[c])
            self.assertLessEqual(np.linalg.norm(Y - W), tol * np.linalg.norm(W))

    def cases(self, takes_sharing=True):
        for name in CASES:
            for sharing in (None, CASES[name][-1]) if takes_sharing else (None,):
                with self.subTest(case=name, sharing=sharing):
                    yield name, uniform(name, tied=sharing is not None), sharing

    def test_a_t3_in_a_t3_out(self):
        for method, (function, ragged, takes_sharing) in METHODS.items():
            with self.subTest(method=method):
                for _, x, sharing in self.cases(takes_sharing):
                    y = function(x, sharing)
                    self.assert_on_the_same_legs(y, x.masks.tt_edge_mask[[0, -1]],
                                                 [(c, dense(ragged(cut_out(x, c), sharing))) for c in np.ndindex(x.stack_shape)])

    def test_the_frame(self):
        """The tensor's legs are ``left[0]`` and ``right[d]``."""
        for _, x, sharing in self.cases():
            p = t3m.MANIFOLD.base_point(x)
            np.testing.assert_array_equal(p.frame.masks.frame_left_mask[0], x.masks.tt_edge_mask[0])
            np.testing.assert_array_equal(p.frame.masks.frame_right_mask[-1], x.masks.tt_edge_mask[-1])
            self.assertTrue(np.all(p.frame.is_orthogonal()))

    def test_uniform_minimal(self):
        for sharing in (None, (0, 1, 0)):
            for ranks in ((3, 3), (6, 6)):                       # with minimal ranks, and with wasted ones
                with self.subTest(sharing=sharing, ranks=ranks):
                    x = uniform('one slot', tied=sharing is not None)
                    if ranks == (6, 6):
                        x = ut3.UniformTuckerTensorTrain(x.tucker_supercore, x.tt_supercore, x.shape, ut3.UT3Masks(
                            x.masks.tucker_edge_mask, np.stack([x.masks.tt_edge_mask[0], *np.ones((2, 6), bool), x.masks.tt_edge_mask[-1]])))
                    y = ut3._from_data(bfit.uniform_minimal(x.data, sharing))
                    self.assertTrue(np.all(y.has_minimal_ranks(sharing)))
                    self.assert_on_the_same_legs(y, x.masks.tt_edge_mask[[0, -1]], [((), dense(cut_out(x, ())))])

    def test_retract(self):
        """Against the ragged retraction, and against the truncation of the T3 with ``d + 2`` modes whose first and last modes
        are the legs: the legs are axes of what is truncated, and no closing enters."""
        for name, x, sharing in self.cases():
            geometry = t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
            p = geometry.base_point(x)
            for K in ((), (2,)):
                np.random.seed(0)
                with self.subTest(K=K), safety.unsafe():    # at full Tucker rank v's Tucker part is rounding, which reads as untied
                    v = geometry.randn(p.frame if sharing is None else p, K)
                    y = geometry.retract(p, v)
                    self.assertEqual(y.r, x.r)
                    expected = []
                    for k in np.ndindex(K):
                        for c in np.ndindex(x.stack_shape):
                            at = p.unstack()[c[0]] if c else p
                            w = v.unstack_frame()[c[0]] if c else v
                            w = w.unstack_tangents()[k[0]] if k else w
                            q, w = at.to_t3basepoint(), w.to_t3tangent()
                            expected.append((k + c, dense(geometry.retract(q, w))))
                            if sharing is None:
                                expected.append((k + c, legs_as_modes_truncation(q, w)))
                    self.assert_on_the_same_legs(y, x.masks.tt_edge_mask[[0, -1]], expected, tol=1e-8)


def legs_as_modes_truncation(p, v):
    """``p + v`` truncated to ``p``'s ranks by the T3-SVD of the T3 whose first and last modes are the legs, with the identity
    for their cores: a tensor whose first and last axes are the legs."""
    z = p.to_t3() + v.to_t3()
    k, l = z.tt_ranks[0], z.tt_ranks[-1]
    extended = t3.TuckerTensorTrain((np.eye(k),) + z.tucker_cores + (np.eye(l),),
                                    (np.eye(k)[None],) + z.tt_cores + (np.eye(l)[..., None],))
    tucker, tt = p.frame.down_ranks, tuple(p.frame.left_ranks[:-1]) + (p.frame.right_ranks[-1],)
    return extended.t3svd(max_tucker_ranks=(k,) + tuple(tucker) + (l,), max_tt_ranks=(1,) + tt + (1,))[0].to_dense()


def with_a_slot_in_front(frame):
    """The uniform frame with a slot of junk put in front of every edge but the tensor's two legs, which get one behind."""
    D, U, L, R, shape, (mD, mU, mL, mR) = frame
    d = len(shape)
    grow = lambda a, axis, legs: np.stack([np.insert(a[i], 0 if i not in legs else a.shape[axis], 7.0, axis=axis) for i in range(len(a))])
    first, last = (0,), (d - 1,)                         # the core whose left bond is left[0]; whose right bond is right[d]
    U, L, R = grow(U, -3, first), grow(L, -3, first), grow(R, -3, ())
    U, L, R = grow(U, -1, last), grow(L, -1, ()), grow(R, -1, last)
    return (grow(D, -2, ()), *(grow(A, -2, ()) for A in (U, L, R)), shape,
            tuple(grow(m.astype(float), -1, legs) == 1 for m, legs in ((mD, ()), (mU, ()), (mL, (0,)), (mR, (d,)))))


class TestFramesAreCompactedAroundTheLegs(unittest.TestCase):
    def assert_compacted(self, frame, old, widths):
        """The legs' masks are the old ones, padded or cut; every other mask is a prefix, the outer legs of the end cores included."""
        _, _, left, right = (np.asarray(m) for m in frame[5])
        for row, old_row in ((left[0], old[5][2][0]), (right[-1], old[5][3][-1])):
            k = min(row.shape[-1], old_row.shape[-1])
            np.testing.assert_array_equal(row[..., :k], old_row[..., :k])
            self.assertFalse(row[..., k:].any() or old_row[..., k:].any())
        for m in (*frame[5][:2], left[1:], right[:-1]):
            self.assertFalse(np.any(m[..., 1:] & ~m[..., :-1]))
        self.assertEqual([m.shape[-1] for m in frame[5]], list(widths))

    def test_compact_frame(self):
        """A frame with padding in front of every other edge, compacted: its legs stay, and the point, whose centers are placed
        there, is the old one slot for slot."""
        for name, widths in (('wide', (5, 5, 6, 6)), ('wide', (7, 8, 9, 6)), ('wide', (6, 5, 6, 5)), ('stacked', (5, 5, 6, 6))):
            with self.subTest(case=name, widths=widths):
                x = uniform(name, tied=False)
                p = t3m.MANIFOLD.base_point(x)
                old_masks = ufv_masking.ufv_coordinate_masks(p.frame.masks.data)
                wide = with_a_slot_in_front(p.frame.data)
                frame = uniform_augmented_frames.ufv_compact_frame(wide, widths)
                self.assert_compacted(frame, p.frame.data, widths)
                for f in (wide, frame):
                    centers = uniform_augmented_frames.ufv_augmented_centers(p.centers, old_masks, f)
                    y = ut3._from_data(ufv_operations.ufv_point_cores(f, centers))
                    for c in np.ndindex(x.stack_shape):
                        ends = [m[c] for m in (y.masks.tt_edge_mask[0], y.masks.tt_edge_mask[-1])]
                        w = max(len(m) for m in ends)
                        x_ends = [np.pad(m[c], (0, w - 6)) for m in (x.masks.tt_edge_mask[0], x.masks.tt_edge_mask[-1])]
                        Y, X = on_the_legs(dense(cut_out(y, c)), *ends), on_the_legs(dense(cut_out(x, c)), *x_ends)
                        self.assertLessEqual(np.linalg.norm(Y - X), 1e-10 * np.linalg.norm(X))

    def test_a_leg_is_not_cut(self):
        frame = t3m.MANIFOLD.base_point(uniform('wide', tied=False)).frame.data                  # last real slots 3 and 4
        for widths, side in (((5, 5, 3, 6), 'left'), ((5, 5, 6, 4), 'right')):
            with self.assertRaisesRegex(ValueError, 'real'):
                uniform_augmented_frames.ufv_compact_frame(frame, widths)
        x = uniform('one slot', tied=False)
        frame = t3m.MANIFOLD.base_point(x.t3svd(max_tt_ranks=2)[0]).frame.data                   # slots 3 and 5, ranks at most 2
        for widths, message in (((5, 5, 3, 6), 'left boundary leg exceeds its level width 3: slot 3'),
                                ((5, 5, 6, 5), 'right boundary leg exceeds its level width 5: slot 5')):
            with self.assertRaisesRegex(ValueError, message):
                uniform_augmented_frames.ufv_compact_frame(frame, widths)

    def test_the_aligned_frame(self):
        """The loop returns the masks of what it compacted: from an old point whose one slot is not the first."""
        old = t3m.MANIFOLD.base_point(uniform('one slot', tied=False).t3svd(**CAPS)[0]).frame
        rng = np.random.default_rng(0)
        project = lambda frame, hint: tuple(rng.standard_normal(s) for s in ufv_operations.ufv_coordinate_shapes(frame))
        for max_passes in (0, 4):
            frame, _ = uniform_augmented_frames.ufv_aligned_augmented_frame(
                old.data, (3, 3, 3), (1, 3, 3, 1), None, project, (5, 5, 6, 6), max_passes=max_passes)
            self.assert_compacted(frame, old.data, (5, 5, 6, 6))
            self.assertTrue(ubv.UT3Frame(*frame[:5], ubv.UT3FrameMasks(*frame[5])).is_orthogonal())
            for a, b in zip(ufv_masking.ufv_apply_frame_masks(frame), frame[:4]):
                np.testing.assert_array_equal(a, b)


class TestTheOptimizersAskForSlotZero(unittest.TestCase):
    def test_the_refusal_names_squash_tails(self):
        """A limitation of the optimizers: one real slot at each end, and it is slot 0. ``squash_tails`` puts it there."""
        x = uniform('one slot', tied=False).t3svd(**CAPS)[0]
        rng = np.random.default_rng(0)
        index = np.stack([rng.integers(0, N, 40) for N in x.shape])
        batch = fitting.EntriesBatch(index, rng.standard_normal(40))
        f = lambda start: opt.newton_cg(t3m.MANIFOLD, batch, start, max_newton=1)
        with self.assertRaisesRegex(ValueError, 'squash_tails'):
            f(x)
        f(x.squash_tails())


if __name__ == '__main__':
    unittest.main()
