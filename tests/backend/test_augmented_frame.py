# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The ragged augmented frames (``t3toolbox/backend/algebra/augmented_frames.py``): a frame with random new vectors, and with new vectors aligned with a hint.

What is expected is computed in dense vectors: the bases of a frame at every edge multiplied out, and a tangent as a sum over its varied core. The frames have old frames of
several ranks, legs of size 1 and wider ones that grow, and stacks. That the functions run under jax is in ``tests/test_dispatch.py``.
"""
import functools
import itertools
import unittest
import unittest.mock

import numpy as np

import _augmented_frame_cycle_case as cycle_case
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.algebra.augmented_frames import (fv_align_frame, fv_aligned_augmented_frame, fv_augment_frame, fv_augmented_centers, fv_empty_frame,
                                                        fv_oversample_ranks)
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.algebra.fv_operations import fv_frame_core_shapes, fv_orthonormalized
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.tv_operations import tv_dense_to_cotangent, tv_project_dense_onto_tangent_space, tv_to_t3

POINTS = (((5,), (2,), (1, 1)), ((5, 6, 7), (2, 3, 2), (1, 3, 2, 1)), ((5, 6, 5), (2, 2, 2), (2, 3, 3, 1)), ((4, 5, 4, 5), (2, 2, 2, 2), (1, 2, 3, 2, 1)))   # N, n, r
SHARED = ((6, 5, 6, 6), (2, 2, 2, 2), (1, 2, 3, 2, 1))
SHARING = ('a', 'b', 'a', 'a')


def frame_ranks(frame):
    down, up, left, right = frame
    return (tuple(D.shape[-2] for D in down), tuple(U.shape[-2] for U in up), tuple(L.shape[-3] for L in left) + (left[-1].shape[-1],),
            tuple(R.shape[-3] for R in right) + (right[-1].shape[-1],))


def element(tree, c):                                  # of a stack
    return tuple(element(part, c) for part in tree) if isinstance(tree, (tuple, list)) else tree[c]


def old_frame_of(rng, N, n, r, C=(), sharing=None):
    """The frame of a random point."""
    d = len(N)
    B = [rng.standard_normal(C + (n[i], N[i])) for i in range(d)]
    if sharing is not None:
        B = [B[sharing.index(label)] for label in sharing]
    return t3_orthogonal_representations((B, [rng.standard_normal(C + (r[i], n[i], r[i + 1])) for i in range(d)]))[0]


def larger(frame, by, legs=False):
    """The frame's ranks and ``by`` more, as an orthonormal frame can have them. ``legs``: also of the legs that the environment comes in on."""
    N = [D.shape[-1] for D in frame[0]]
    down, up, left, right = (tuple(k + by for k in store) for store in frame_ranks(frame))
    if not legs:
        left, right = (left[0] - by,) + left[1:], right[:-1] + (right[-1] - by,)
    return ranks.compute_orthonormal_frame_ranks(N, down, up, left, right)


def random_tangent(rng, frame):
    (nD, nU, rL, rR), C = frame_ranks(frame), frame[0][0].shape[:-2]
    return (tuple(rng.standard_normal(C + (nU[i], D.shape[-1])) for i, D in enumerate(frame[0])),
            tuple(rng.standard_normal(C + (rL[i], nD[i], rR[i + 1])) for i in range(len(nD))))


def bases(frame):
    """The vectors of a frame at every edge, as columns, in dense vectors. Of no stack."""
    (down, up, left, right), d = frame, len(frame[0])
    L, R = [np.eye(left[0].shape[0])], [np.eye(right[-1].shape[-1])]
    for i in range(d):
        j, N = d - 1 - i, down[i].shape[1]
        L.append(np.einsum('xa,anb,no->xob', L[i], left[i], down[i]).reshape(len(L[i]) * N, left[i].shape[-1]))
        R.insert(0, np.einsum('anb,no,yb->oya', right[j], down[j], R[0]).reshape(len(R[0]) * down[j].shape[1], right[j].shape[0]))
    U = [np.einsum('xa,aub,yb->xyu', L[i], up[i], R[i + 1]).reshape(len(L[i]) * len(R[i + 1]), up[i].shape[1]) for i in range(d)]
    return {**{('D', i): down[i].T for i in range(d)}, **{('U', i): U[i] for i in range(d)}, **{('L', i): L[i] for i in range(d + 1)}, **{('R', i): R[i] for i in range(d + 1)}}


def edges(d):                                          # L[i], R[i] at bond i; but for the two that stand for the environment
    return [('D', i) for i in range(d)] + [('L', i + 1) for i in range(d)] + [('R', i) for i in reversed(range(d))] + [('U', i) for i in range(d)]


def far_side(edge):
    store, i = edge
    return {'D': 'U', 'U': 'D', 'L': 'R', 'R': 'L'}[store], i


def dense_tangent(frame, coordinates):
    """The tensor of a tangent, legs open: the sum over its varied core."""
    (down, up, _, _), (V, H), Q = frame, coordinates, bases(frame)
    shape = (Q['L', 0].shape[0], *(D.shape[1] for D in down), Q['R', len(down)].shape[0])
    return sum((np.einsum('xa,anb,no,yb->xoy', Q['L', i], H[i], down[i], Q['R', i + 1])
                + np.einsum('xa,aub,uo,yb->xoy', Q['L', i], up[i], V[i], Q['R', i + 1])).reshape(shape) for i in range(len(down)))


def values_of(frame, coordinates):
    """The covector ``<t, .>`` of a tangent ``t``, by its values on the vectors of the frame."""
    C = frame[0][0].shape[:-2]
    t = np.array([dense_tangent(element(frame, c), element(coordinates, c)) for c in np.ndindex(*C)])
    return tv_dense_to_cotangent(frame, t.reshape(C + t.shape[1:]), 'open', 'open')


def step(frame, old, values, new_ranks, ends=(None, None), **options):
    return augmented_frames._align_step(frame, values, ends, frame_ranks(old), new_ranks, **options)


def unfolded(T, edge):
    """A tensor with two legs as the matrix (this side of an edge) x (far side of it)."""
    (store, i), N = edge, T.shape[1:-1]
    if store in 'DU':
        M = np.moveaxis(T, i + 1, 0).reshape(N[i], -1)
        return M if store == 'D' else M.T
    M = T.reshape(T.shape[0] * int(np.prod(N[:i])), -1)
    return M if store == 'L' else M.T


def old_bases(old, frame):
    """The bases of the old frame, as vectors for the legs of the new one, whose first slots are the old ones."""
    down, up, left, right = (list(cores) for cores in old)
    first = [(0, frame[2][0].shape[0] - left[0].shape[0]), (0, 0), (0, 0)]
    last = [(0, 0), (0, 0), (0, frame[3][-1].shape[-1] - right[-1].shape[-1])]
    left[0], up[0] = np.pad(left[0], first), np.pad(up[0], first)
    right[-1], up[-1] = np.pad(right[-1], last), np.pad(up[-1], last)
    Q = bases((down, up, left, right))
    Q['L', 0], Q['R', len(down)] = np.eye(len(Q['L', 0]), old[2][0].shape[0]), np.eye(len(Q['R', len(down)]), old[3][-1].shape[-1])
    return Q


def aligned_bases(frame, old, coordinates, new_ranks, update='DULR', sharing=None):
    """The definition of an alignment step: at every edge ``A``, and the leading left singular vectors of ``P_B (1 - P_A) t (1 - P_A')``, or of the present new vectors where
    the core is not updated. Also the movement, and the edges where this does not settle one subspace."""
    d, t, A, present = len(frame[0]), dense_tangent(frame, coordinates), old_bases(old, frame), bases(frame)
    size = dict(zip(edges(d), [*new_ranks[0], *new_ranks[2][1:], *reversed(new_ranks[3][:-1]), *new_ranks[1]]))
    new, movement, open_ = {('L', 0): present['L', 0], ('R', d): present['R', d]}, 0.0, set()
    off = lambda Q, M: M - Q @ (Q.T @ M)
    for edge in edges(d):
        store, i = edge
        group = [i] if store != 'D' or sharing is None else [j for j in range(d) if sharing[j] == sharing[i]]
        B = {'D': lambda: np.eye(len(A[edge])), 'L': lambda: np.kron(new['L', i - 1], new['D', i - 1]), 'R': lambda: np.kron(new['D', i], new['R', i + 1]),
             'U': lambda: np.kron(new['L', i], new['R', i + 1])}[store]()
        P = B @ (B.T @ present[edge][:, A[edge].shape[1]:])
        M = np.hstack([off(A[far_side((store, j))], unfolded(t, (store, j)).T).T for j in group])
        far = A[far_side(edge)]
        silent = edge in (('L', d), ('R', 0)) and far.shape[0] == far.shape[1]      # the far side is the environment alone, and its leg did not grow
        if store not in update or silent:                                   # it stays near its present vectors
            M = P
        elif np.linalg.norm(M) < 1e-10:                                     # the tangent says nothing
            open_.add(edge)
        if open_ & {'L': {('L', i - 1), ('D', i - 1)}, 'R': {('D', i), ('R', i + 1)}, 'U': {('L', i), ('R', i + 1)}}.get(store, set()):
            open_.add(edge)
        k = size[edge] - A[edge].shape[1]
        W, s, _ = np.linalg.svd(off(A[edge], B @ (B.T @ M)))
        s = np.append(s, np.zeros(k + 1))
        if k > 0 and (s[k - 1] < 1e-8 * s[0] or s[k - 1] - s[k] < 1e-8 * s[0]):
            open_.add(edge)
        new[edge] = np.hstack([A[edge], W[:, :k]])
        movement = max(movement, np.linalg.norm(off(new[edge], P)))
    return new, movement, open_


class FrameAsserts(unittest.TestCase):
    def assert_contains(self, new, old, new_ranks):
        """Orthonormal, of the ranks, and with the old cores in the leading slots, beside them zeros."""
        self.assertEqual(frame_ranks(new), new_ranks)
        for cores, old_cores, vectors in zip(new, old, (-2, -2, -1, -3)):
            for core, old_core in zip(cores, old_cores):
                M = np.moveaxis(core, vectors, -1)
                C = M.shape[:core.ndim - (2 if cores is new[0] else 3)]
                M = M.reshape(C + (int(np.prod(M.shape[len(C):-1])), M.shape[-1]))
                gram = np.einsum('...xa,...xb->...ab', M, M)
                np.testing.assert_allclose(gram, np.broadcast_to(np.eye(M.shape[-1]), gram.shape), atol=1e-12)
                slots = np.zeros(core.shape)
                slots[tuple(slice(0, n) for n in old_core.shape)] = old_core
                first = np.arange(core.shape[vectors]) < old_core.shape[vectors]
                np.testing.assert_allclose(np.compress(first, core, axis=vectors), np.compress(first, slots, axis=vectors), atol=1e-12)

    def assert_same_subspaces(self, frame, expected, left_out=()):
        for edge, Q in bases(frame).items():
            if edge not in left_out:
                np.testing.assert_allclose(Q @ Q.T, expected[edge] @ expected[edge].T, atol=1e-9, err_msg=str(edge))

    def assert_tangents_kept(self, rng, old, new, messages, coordinates=None, atol=1e-10):
        """A tangent at the old frame in an environment that varies, ``(a, a') chain (b', b)``, is one at the new frame, its coordinates padded with zeros."""
        (X_L, X_R), (Y_L, Y_R) = messages
        C, (_, _, rL, rR) = old[0][0].shape[:-2], frame_ranks(old)
        v = random_tangent(rng, old) if coordinates is None else coordinates[0]
        w = fv_augmented_centers(v if coordinates is None else coordinates[1], new)
        a, a1, b1, b = (rng.standard_normal(C + (k,)) for k in (rL[0], rR[0], rL[-1], rR[-1]))
        row, column = (lambda x, X: np.einsum('...i,...ij->...j', x, X)), (lambda Y, x: np.einsum('...ij,...j->...i', Y, x))
        closed = lambda frame, v, left, right: t3_to_dense(tv_to_t3(frame, v), np.concatenate(left, axis=-1), np.concatenate(right, axis=-1))
        np.testing.assert_allclose(closed(new, w, (row(a, X_L), row(a1, X_R)), (column(Y_L, b1), column(Y_R, b))), closed(old, v, (a, a1), (b1, b)), atol=atol)


class TestEmptyFrame(unittest.TestCase):
    def test_it_is_the_frame_of_the_zero_tensor(self):
        """The frame of a T3 of ranks 0, with legs of the sizes given."""
        for N, legs, C in itertools.product(((5,), (5, 6, 7)), ((1, 1), (2, 3)), ((), (2,))):
            x = t3.TuckerTensorTrain.zeros(N, (0,) * len(N), legs[:1] + (0,) * (len(N) - 1) + legs[1:], stack_shape=C)
            expected, got = t3_orthogonal_representations(x.data)[0], fv_empty_frame(N, *legs, stack_shape=C)
            self.assertEqual([[c.shape for c in cores] for cores in got], [[c.shape for c in cores] for cores in expected])


class TestFrameCoreShapes(unittest.TestCase):
    def test_they_are_the_shapes_of_a_frame_with_these_ranks(self):
        rng = np.random.default_rng(5)
        for C in ((), (2, 3)):
            with self.subTest(C=C):
                frame = old_frame_of(rng, (5, 6, 5), (2, 3, 2), (2, 3, 2, 1), C)
                self.assertEqual(fv_frame_core_shapes((5, 6, 5), *frame_ranks(frame), C), tuple(tuple(core.shape for core in cores) for cores in frame))


class TestAugmentFrame(FrameAsserts):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_it_contains_the_old_frame(self):
        for (N, n, r), C, legs, by in itertools.product(POINTS, ((), (2, 3)), (False, True), (0, 1, 9)):
            for old in (old_frame_of(self.rng, N, n, r, C), fv_empty_frame(N, r[0], r[-1], C)):
                with self.subTest(N=N, C=C, legs=legs, by=by, old=frame_ranks(old)):
                    target = larger(old, by, legs)
                    new, *messages = fv_augment_frame(old, *target)
                    self.assert_contains(new, old, target)
                    self.assert_tangents_kept(self.rng, old, new, messages)

    def test_ranks_that_no_orthonormal_frame_has_are_lowered(self):
        old = old_frame_of(self.rng, *POINTS[1])
        new, _, _ = fv_augment_frame(old, (9, 9, 9), (9, 9, 9), (1, 9, 9, 9), (9, 9, 9, 1))
        self.assertEqual(frame_ranks(new), ((5, 6, 7), (9, 9, 9), (1, 5, 9, 9), (9, 9, 7, 1)))             # N; rL <= rL n; rR <= n rR; nU <= rL rR

    def test_the_new_vectors_are_uniformly_random(self):
        """Uniform among the unit vectors orthogonal to the ``m`` old ones: the mean of ``p p^T`` is the projector off these, divided by its rank."""
        old = old_frame_of(self.rng, (6, 5), (2, 2), (1, 2, 1))
        A, draws = old[0][0], 1500
        mean = sum(np.outer(p, p) for p in (fv_augment_frame(old, *larger(old, 1), seed=seed)[0][0][0][2] for seed in range(draws))) / draws
        self.assertLess(np.linalg.norm(mean - (np.eye(6) - A.T @ A) / 4), 3 * draws ** -0.5)

    def test_a_second_call_with_the_same_seed_draws_new_vectors(self):
        """In two steps the factor is what it is in one. A stream begun again would give vectors that the frame has."""
        old = old_frame_of(self.rng, *POINTS[1])
        once, _, _ = fv_augment_frame(old, *larger(old, 2))
        middle, _, _ = fv_augment_frame(old, *larger(old, 1))
        twice, _, _ = fv_augment_frame(middle, *larger(middle, 1))
        for D, E in zip(once[0], twice[0]):
            np.testing.assert_allclose(D, E, atol=1e-12)

    def test_the_elements_of_a_stack_have_vectors_of_their_own(self):
        new, _, _ = fv_augment_frame(fv_empty_frame((5, 6), stack_shape=(2,)), (1, 1), (1, 1), (1, 1, 1), (1, 1, 1))
        self.assertGreater(np.abs(new[0][0][0] - new[0][0][1]).max(), 0.01)

    def test_tied_factors_stay_tied(self):
        old = old_frame_of(self.rng, *SHARED, sharing=SHARING)
        new, _, _ = fv_augment_frame(old, *larger(old, 2), sharing=SHARING)
        for j in (2, 3):
            np.testing.assert_array_equal(new[0][0], new[0][j])

    def test_lower_ranks_and_untied_ranks_are_refused(self):
        old = old_frame_of(self.rng, *SHARED, sharing=SHARING)
        down, *others = larger(old, 1)
        for bad in ((1,) + down[1:], (4,) + down[1:]):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, 'fv_augment_frame: down_ranks'):
                fv_augment_frame(old, bad, *others, sharing=SHARING)


class TestAlignmentStep(FrameAsserts):
    """One pass of the alignment, against its definition in dense matrices."""
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def case(self, point, by=2, C=(), legs=False, sharing=None):
        old = old_frame_of(self.rng, *point, C, sharing)
        frame, _, _ = fv_augment_frame(old, *larger(old, by, legs), sharing=sharing)
        return old, frame, random_tangent(self.rng, frame)

    def check(self, old, frame, v, new_ranks, **options):
        new, movement = step(frame, old, values_of(frame, v), new_ranks, **options)
        self.assert_contains(new, old, new_ranks)
        C = frame[0][0].shape[:-2]
        self.assertEqual(movement.shape, C)
        for c in np.ndindex(*C):
            expected, moved, left_out = aligned_bases(*(element(tree, c) for tree in (frame, old, v)), new_ranks, **options)
            self.assert_same_subspaces(element(new, c), expected, left_out)
            self.assertTrue(not left_out or len(frame[0]) == 1)             # of one mode alone: a leaf and its core, and no bond beyond them
            if not left_out:
                self.assertAlmostEqual(float(movement[c]), moved, places=9)

    def test_against_the_definition(self):
        for point, C, legs in itertools.product(POINTS, ((), (2,)), (False, True)):
            old, frame, v = self.case(point, C=C, legs=legs)
            keep = frame_ranks(frame)
            cut = larger(old, 1, legs)
            cut = ranks.compute_orthonormal_frame_ranks(point[0], *cut[:2], keep[2][:1] + cut[2][1:], cut[3][:-1] + keep[3][-1:])         # the environment's legs stay
            for new_ranks in (keep, cut):
                with self.subTest(point=point, C=C, legs=legs, new_ranks=new_ranks):
                    self.check(old, frame, v, new_ranks)

    def test_some_cores_alone(self):
        """The others stay as near to their present vectors as the new subspaces let them."""
        old, frame, v = self.case(POINTS[3])
        for update in ('DL', 'UR', 'D', 'U', 'L', 'R'):
            with self.subTest(update=update):
                self.check(old, frame, v, frame_ranks(frame), update=update)

    def test_tied_factors(self):
        old, frame, v = self.case(SHARED, sharing=SHARING)
        for new_ranks in (frame_ranks(frame), larger(old, 1)):
            self.check(old, frame, v, new_ranks, sharing=SHARING)

    def test_from_the_zero_tensor(self):
        old = fv_empty_frame((5, 6, 5))
        frame, _, _ = fv_augment_frame(old, *ranks.compute_orthogonal_representation_ranks((5, 6, 5), (3, 3, 3), (1, 3, 3, 1)))
        new, _ = step(frame, old, values_of(frame, random_tangent(self.rng, frame)), frame_ranks(frame))
        self.assert_contains(new, old, frame_ranks(frame))

    def test_a_multiple_gives_the_same_subspaces(self):
        old, frame, v = self.case(POINTS[1])
        V, H = values_of(frame, v)
        expected = bases(step(frame, old, (V, H), frame_ranks(frame))[0])
        self.assert_same_subspaces(step(frame, old, (tuple(1e6 * x for x in V), tuple(1e6 * x for x in H)), frame_ranks(frame))[0], expected)

    def test_a_hint_that_is_zero(self):
        """It says nothing of any vector, and they all stay."""
        old, frame, v = self.case(POINTS[3])
        new, movement = step(frame, old, tuple(tuple(0.0 * x for x in cores) for cores in values_of(frame, v)), frame_ranks(frame))
        self.assert_contains(new, old, frame_ranks(frame))
        self.assert_same_subspaces(new, bases(frame))
        self.assertLess(float(movement), 1e-12)

    def test_a_hint_of_rank_one(self):
        """It has less to say than there are new vectors: the frame is orthonormal and contains the old one, and nothing is nan."""
        old, frame, _ = self.case(POINTS[3])
        one = functools.reduce(np.multiply.outer, [self.rng.standard_normal(n) for n in POINTS[3][0]])
        new, movement = step(frame, old, tv_dense_to_cotangent(frame, one), frame_ranks(frame))
        self.assert_contains(new, old, frame_ranks(frame))
        self.assertTrue(np.isfinite(movement))

    def test_a_hint_that_is_large_along_the_old_frame(self):
        """What a hint has in the tangents at the old frame changes nothing, and costs no more than its rounding: eps times its size."""
        old, frame, v = self.case(POINTS[3])
        t, u = dense_tangent(frame, v), dense_tangent(old, random_tangent(self.rng, old))
        t, u = t / np.linalg.norm(t), u / np.linalg.norm(u)
        expected = bases(step(frame, old, tv_dense_to_cotangent(frame, t, 'open', 'open'), frame_ranks(frame))[0])
        new, _ = step(frame, old, tv_dense_to_cotangent(frame, t + 1e6 * u, 'open', 'open'), frame_ranks(frame))
        self.assert_contains(new, old, frame_ranks(frame))                  # orthonormal to 1e-12
        for edge, Q in bases(new).items():
            np.testing.assert_allclose(Q @ Q.T, expected[edge] @ expected[edge].T, atol=1e-6, err_msg=str(edge))          # 1e4 times eps * 1e6

    def test_a_piece_in_its_environment(self):
        """Cut the last mode off a chain. Its vectors stay, so to the modes before it is an environment that stands still, and the step on these is that of the whole chain. What the
        hint has beyond the vectors of the environment is given with the values. In the mirror image the environment is on the left."""
        N, old_ranks, new_ranks = (5, 6, 4), ((2, 2, 4), (2, 2, 1), (1, 2, 2, 1), (1, 2, 2, 1)), ((3, 4, 4), (3, 4, 1), (1, 3, 4, 1), (1, 4, 2, 1))         # all of D[2], no new R[2]
        nD, nU, rL, rR = old_ranks
        draw = lambda *shape: self.rng.standard_normal(shape)
        old, _, _, _ = fv_orthonormalized((tuple(draw(nD[i], N[i]) for i in range(3)), tuple(draw(rL[i], nU[i], rR[i + 1]) for i in range(3)),
                                           tuple(draw(rL[i], nD[i], rL[i + 1]) for i in range(3)), tuple(draw(rR[i], nD[i], rR[i + 1]) for i in range(3))))
        self.assertEqual(frame_ranks(old), old_ranks)
        frame, _, _ = fv_augment_frame(old, *new_ranks)
        v = random_tangent(self.rng, frame)
        V, H = values_of(frame, v)
        Q = bases(frame)
        h = Q['L', 2].T @ dense_tangent(frame, v).reshape(N[0] * N[1], N[2])                                  # h(L_k, e_o), o in the last mode
        beyond = h - (h @ Q['R', 2]) @ Q['R', 2].T

        mirror = lambda cores: tuple(core.swapaxes(0, -1) if core.ndim == 3 else core for core in reversed(cores))
        first, last = (lambda cores: cores[:2]), (lambda cores: cores[1:])
        for side, frame_, old_, values, part, bonds, ends in (
                ('right', frame, old, (V, H), first, slice(0, 3), (None, beyond)),
                ('left', *(tuple(mirror(F[i]) for i in (0, 1, 3, 2)) for F in (frame, old)), (mirror(V), mirror(H)), last, slice(1, 4), (beyond, None))):
            with self.subTest(environment=side):
                ranks_of_part = lambda F: tuple(part(r) if k < 2 else r[bonds] for k, r in enumerate(frame_ranks(F)))
                on_part = lambda ends: augmented_frames._align_step(tuple(map(part, frame_)), tuple(map(part, values)), ends, ranks_of_part(old_), ranks_of_part(frame_))[0]
                whole, _ = step(frame_, old_, values, frame_ranks(frame_))
                expected = bases(tuple(map(part, whole)))
                self.assert_same_subspaces(on_part(ends), expected)
                edge = ('L', 2) if side == 'right' else ('R', 0)                                              # out of the piece, towards the environment
                without = bases(on_part((None, None)))[edge]
                self.assertGreater(np.linalg.norm(without @ without.T - expected[edge] @ expected[edge].T), 1e-2)      # it matters


    def test_why_the_cores_take_turns(self):
        """With this hint, the gradient of a fit, updating all cores at once ends in a cycle of two frames. In two halves that take turns the iteration settles."""
        old, _ = t3_orthogonal_representations((cycle_case.OLD_TUCKER_CORES, cycle_case.OLD_TT_CORES))
        target = ranks.compute_orthogonal_representation_ranks(cycle_case.SHAPE, cycle_case.TUCKER_RANKS, cycle_case.TT_RANKS)
        start, _, _ = fv_augment_frame(old, *target)
        for turns, settles in ((('DULR',), False), (('DL', 'UR'), True)):
            with self.subTest(turns):
                frames = [start]
                for k in range(300):
                    new, movement = step(frames[-1], old, tv_dense_to_cotangent(frames[-1], cycle_case.S), target, update=turns[k % len(turns)])
                    frames = [*frames[-2:], new]
                last, before, two_before = (bases(frame) for frame in reversed(frames))
                apart = lambda Q, P: max(np.linalg.norm(Q[edge] @ Q[edge].T - P[edge] @ P[edge].T) for edge in Q)
                self.assertLess(apart(last, two_before), 1e-6)
                self.assertEqual(float(movement) < 1e-6, settles)
                self.assertEqual(apart(last, before) < 1e-6, settles)


def hint_values(frame, hint):
    """Of a dense hint, its legs open. It has nothing beyond the ends."""
    return tv_dense_to_cotangent(frame, hint, 'open', 'open'), (None, None)


def held(frame, hint):
    """The norm of a hint's projection onto the tangent space. The coordinates are gauged, so it is theirs."""
    V, H = tv_project_dense_onto_tangent_space(frame, hint, left_boundary='open', right_boundary='open')
    return np.sqrt(sum(np.sum(x ** 2, axis=(-2, -1)) for x in V) + sum(np.sum(x ** 2, axis=(-3, -2, -1)) for x in H))


class TestOversampledRanks(unittest.TestCase):
    def test_by_hand(self):
        """Two more at each edge, but at bond 2 the mode beyond it has 3 dimensions. The legs of the environment stay."""
        target = ranks.compute_orthogonal_representation_ranks((6, 7, 3), (2, 2, 2), (1, 2, 2, 1))
        self.assertEqual(fv_oversample_ranks((6, 7, 3), target, 2), ((4, 4, 3), (4, 4, 3), (1, 4, 3, 1), (1, 4, 3, 1)))

    def test_they_are_ranks_of_an_orthonormal_frame_at_least_the_target(self):
        rng = np.random.default_rng(4)
        for _ in range(200):
            d = int(rng.integers(1, 5))
            N = tuple(int(k) for k in rng.integers(1, 8, d))
            target = ranks.compute_orthonormal_frame_ranks(N, *(tuple(int(k) for k in rng.integers(1, 8, m)) for m in (d, d, d + 1, d + 1)))
            larger = fv_oversample_ranks(N, target, int(rng.integers(0, 6)))
            self.assertEqual(larger, ranks.compute_orthonormal_frame_ranks(N, *larger))
            self.assertTrue(all(a >= b for store, wanted in zip(larger, target) for a, b in zip(store, wanted)))
            self.assertEqual((larger[2][0], larger[3][-1]), (target[2][0], target[3][-1]))


class TestAlignedAugmentedFrame(FrameAsserts):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.N, self.target = (5, 6, 5), ((4, 4, 4), (4, 4, 4), (1, 4, 4, 4), (4, 4, 4, 1))
        self.old, self.hint = old_frame_of(self.rng, self.N, (2, 2, 2), (1, 2, 2, 1)), self.rng.standard_normal((1, 5, 6, 5, 1))
        self.target = ranks.compute_orthonormal_frame_ranks(self.N, *self.target)

    def any_frame(self, C, sharing):
        """Numbers without a property, of ranks that no orthonormal frame has, and wide legs."""
        N, nD, nU, rL, rR = (6, 5, 6, 6), (7, 2, 7, 7), (2, 9, 2, 3), (2, 2, 3, 2, 3), (4, 2, 3, 2, 3)
        draw = lambda *shape: self.rng.standard_normal(C + shape)
        down = [draw(nD[i], N[i]) for i in range(4)]
        if sharing is not None:
            down = [down[sharing.index(label)] for label in sharing]
        return (tuple(down), tuple(draw(rL[i], nU[i], rR[i + 1]) for i in range(4)), tuple(draw(rL[i], nD[i], rL[i + 1]) for i in range(4)),
                tuple(draw(rR[i], nD[i], rR[i + 1]) for i in range(4)))

    def test_it_contains_any_old_frame_and_holds_more_of_the_hint_than_a_random_one(self):
        for C, sharing, kind in itertools.product(((), (2,)), (None, SHARING), ('of a point', 'any', 'zero')):
            old = {'of a point': lambda: old_frame_of(self.rng, *SHARED, C, sharing), 'any': lambda: self.any_frame(C, sharing),
                   'zero': lambda: fv_empty_frame(SHARED[0], 2, 1, C)}[kind]()
            with self.subTest(C=C, sharing=sharing, kind=kind):
                v = random_tangent(self.rng, old)
                start, w, _, _ = fv_orthonormalized(old, v)
                target = larger(start, 1, legs=True)
                sizes = (target[2][0], *SHARED[0], target[3][-1])
                hint = sum(np.einsum('...a,...b,...c,...d,...e,...f->...abcdef', *(self.rng.standard_normal(C + (k,)) for k in sizes)) for _ in range(3))      # of rank 3
                new, left, right, _ = fv_aligned_augmented_frame(old, *target, hint, hint_values, sharing)
                self.assert_contains(new, start, target)
                self.assert_tangents_kept(self.rng, old, new, (left, right), (v, w), atol=1e-7)
                self.assertTrue(np.all(held(new, hint) > 2 * held(fv_augment_frame(start, *target, sharing=sharing)[0], hint)))
                if sharing is not None:
                    np.testing.assert_array_equal(new[0][0], new[0][2])

    def passes(self, **options):
        """What each pass is asked for: the ranks, as 'large', 'cut' or 'target', and the cores it updates."""
        seen, one_step = [], augmented_frames._align_step

        @functools.wraps(one_step)
        def recorded(frame, values, ends, old_ranks, new_ranks, update, sharing):
            seen.append(('cut ' if frame_ranks(frame) != new_ranks else 'target ' if new_ranks == self.target else 'large ') + ''.join(update))
            return one_step(frame, values, ends, old_ranks, new_ranks, update, sharing)

        with unittest.mock.patch.object(augmented_frames, '_align_step', recorded):
            movements = fv_aligned_augmented_frame(self.old, *self.target, self.hint, hint_values, **options)[3]
        self.assertEqual(len(movements), len(seen))
        return seen

    def test_the_stages(self):
        for options, expected in (
                (dict(oversampled_passes=3, max_passes=6), ['large DL', 'large UR', 'large DL', 'cut DULR', 'target DL', 'target UR']),
                (dict(oversampled_passes=2, max_passes=3), ['large DL', 'large UR', 'cut DULR']),
                (dict(oversampled_passes=0, max_passes=1), ['cut DULR']),
                (dict(oversampled_passes=5, max_passes=20, tol=np.inf), ['large DL', 'large UR', 'cut DULR', 'target DL', 'target UR']),             # settled at once
                (dict(oversampled_passes=2, max_passes=5, tol=0.0), ['large DL', 'large UR', 'cut DULR', 'target DL', 'target UR'])):
            with self.subTest(options):
                self.assertEqual(self.passes(**options), expected)

    def test_it_settles_at_a_fixed_point(self):
        """Then one more step moves nothing."""
        new, _, _, movements = fv_aligned_augmented_frame(self.old, *self.target, self.hint, hint_values, oversampling=0, oversampled_passes=0, max_passes=5000, tol=1e-9)
        self.assertLess(len(movements), 5000)
        self.assertLess(float(step(new, self.old, hint_values(new, self.hint)[0], self.target)[1]), 1e-7)

    def test_no_passes_give_the_random_frame(self):
        new, _, _, movements = fv_aligned_augmented_frame(self.old, *self.target, None, None, max_passes=0, seed=5)
        expected, _, _ = fv_augment_frame(fv_orthonormalized(self.old)[0], *self.target, seed=5)
        self.assertEqual(movements, ())
        for a, b in zip(sum(new, ()), sum(expected, ())):
            np.testing.assert_array_equal(a, b)

    def test_ranks_that_add_nothing(self):
        """The old frame comes back, and the hint is not asked for."""
        new, _, _, movements = fv_aligned_augmented_frame(self.old, *frame_ranks(self.old), None, None)
        self.assertEqual(movements, ())
        self.assert_contains(new, self.old, frame_ranks(self.old))

    def test_a_hint_that_is_nan_does_not_settle(self):
        nan = lambda frame, hint: (tuple(tuple(np.nan * x for x in cores) for cores in hint_values(frame, hint)[0]), (None, None))
        try:
            movements = fv_aligned_augmented_frame(self.old, *self.target, self.hint, nan, oversampled_passes=2, max_passes=6, tol=np.inf)[3]
        except np.linalg.LinAlgError:                                       # numpy's SVD may refuse a nan
            return
        self.assertEqual(len(movements), 6)

    def test_the_messages_where_the_cut_shortens_the_ends(self):
        """Where the environment is wide, the end cores are oversampled at their outer legs too, and then cut. The messages are of the final sizes."""
        draw = lambda *shape: self.rng.standard_normal(shape)
        any_ = ([draw(2, 6), draw(2, 7), draw(2, 6)], [draw(5, 2, 3), draw(3, 2, 3), draw(3, 2, 5)], [draw(5, 2, 3), draw(3, 2, 3), draw(3, 2, 2)],
                [draw(2, 2, 3), draw(3, 2, 3), draw(3, 2, 5)])
        old, _, _, _ = fv_orthonormalized(any_)
        target = larger(old, 1)
        more = fv_oversample_ranks((6, 7, 6), target)
        self.assertTrue(more[3][0] > target[3][0] and more[2][-1] > target[2][-1])
        new, left, right, _ = fv_aligned_augmented_frame(old, *target, draw(5, 6, 7, 6, 5), hint_values)
        self.assert_contains(new, old, target)
        self.assert_tangents_kept(self.rng, old, new, (left, right))

    def test_what_align_frame_refuses(self):
        """Ranks that no orthonormal frame has are lowered. Those below the old ones, or above the frame's, raise, and so do others on the legs of the environment."""
        start, _, _ = fv_augment_frame(self.old, *fv_oversample_ranks(self.N, self.target, 1))
        align = lambda target: fv_align_frame(start, frame_ranks(self.old), target, self.hint, hint_values, oversampled_passes=1, max_passes=2)[0]
        down, up, left, right = self.target
        self.assertEqual(frame_ranks(align((down, up, (1, 9) + left[2:], right))), self.target)
        for bad in (((1, 4, 4), up, left, right), ((5, 6, 5), (6, 9, 6), (1, 5, 30, 1), (1, 30, 5, 1)), (down, up, (2,) + left[1:], right)):
            with self.subTest(bad), self.assertRaises(ValueError):
                align(bad)

    def test_refusals(self):
        align = functools.partial(fv_aligned_augmented_frame, self.old)
        with self.assertRaisesRegex(ValueError, 'max_passes'):
            align(*self.target, self.hint, hint_values, oversampled_passes=2, max_passes=2)
        with self.assertRaisesRegex(ValueError, 'down_ranks'):
            align((1, 4, 4), *self.target[1:], self.hint, hint_values)


if __name__ == '__main__':
    unittest.main()
