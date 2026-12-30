# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The ranks that a uniform frame can use, and the dimension of its tangent space: ``frame_orthonormal_ranks``, ``frame_has_orthonormal_ranks``,
``frame_minimal_ranks``, ``frame_has_minimal_ranks``, ``tangent_space_dimension`` and ``frame_has_tangent_space_ranks`` of :py:mod:`t3toolbox.uniform`.

``T`` is the tensor of a T3 at the frame, ``D``, ``L_0, ..., L_{d-2}, H``, with random cores of the frame's ranks and its boundary legs open. The rank that
``T`` needs at an edge is that of ``T`` as a matrix between the two sides of the edge. Random cores need the largest rank that any cores of these sizes
need, since a smaller one is an algebraic condition on the entries (docs/t3svd_minimal_ranks.md).

The functions read the ranks of a frame and none of its numbers, so most frames here are not orthonormal. ``frame_ranks`` gives the ranks of a frame at a T3, and
``NOT_OF_A_T3`` has ranks that no such frame has.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import (chain, coordinate_real_slots, dense_tangent_element, edge_ranks, frame_blocks, orthonormal_frame, random_frame, random_masks,
                                random_tangent)


# --------------------------------------------------------------------------------------------------
# Inputs: frames with the ranks that the frame of a T3 has
# --------------------------------------------------------------------------------------------------
def frame_ranks(shape, n, r):
    """The ranks ``D, U, L, R`` of an orthonormal frame at a T3 of Tucker ranks ``n``, ``(d,) + C``, and TT ranks ``r``, ``(d+1,) + C``: each core has no more
    orthonormal columns than rows, first along the left sweep, and then along the right one, which starts from the bonds that the left one leaves. A rank that
    the T3 cannot use can differ between ``D`` and ``U``, or between ``L`` and ``R``."""
    n, r = np.array(n), np.array(r)
    D, L, R = np.minimum(n.T, shape).T, r.copy(), r.copy()
    for i in range(len(shape)):
        L[i + 1] = np.minimum(L[i] * D[i], r[i + 1])
    for i in reversed(range(len(shape))):
        R[i] = np.minimum(D[i] * R[i + 1], L[i])
    return D, np.minimum(D, L[:-1] * R[1:]), L, R


def own_ranks(n, r):
    """The ranks ``D, U, L, R`` of the frame that the cores of a T3 are themselves, its Tucker cores as ``D`` and its TT cores as ``U``, ``L`` and ``R``. It is
    not orthonormal, and a Tucker rank can be above its mode size."""
    return [np.array(k) for k in (n, n, r, r)]


NOT_OF_A_T3 = [      # shape, and the ranks D, U, L, R of an orthonormal frame that is the frame of no T3
    ((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1)),
    ((4, 5, 6), (2, 3, 2), (2, 1, 2), (1, 2, 2, 1), (1, 2, 2, 1)),
    ((4, 4), (3, 1), (2, 1), (2, 2, 2), (2, 2, 3)),                     # legs of 2 and 3
    ((3, 4, 3), (2, 2, 3), (3, 2, 1), (2, 3, 1, 1), (2, 2, 3, 2)),      # left and right ranks that cross
]


def full_masks(d, stack, *widths):
    """Masks on which every slot is real, for a frame of the widths ``nD, nU, rL, rR``."""
    return ut3.UT3FrameMasks(*(np.ones((edges,) + stack + (width,), dtype=bool) for edges, width in zip((d, d, d + 1, d + 1), widths)))


def frame_with(rng, shape, ranks):
    """A random frame with the ranks ``D, U, L, R``, with one or more slots of padding on every edge."""
    ranks = [np.asarray(k) for k in ranks]
    masks = ut3.UT3FrameMasks(*(random_masks(rng, len(k), k.shape[1:], width + k.max(), k) for k, width in zip(ranks, (2, 1, 1, 3))))
    return random_frame(rng, shape, masks=masks)


SHAPE, SHARING = (5, 6, 5, 5), ('a', 'b', 'a', 'a')


def many_ranks(rng):
    """The ranks ``n, r`` of a stack of 2 x 30 T3s, equal at the modes that ``SHARING`` ties."""
    n, r = rng.integers(1, 6, (4, 2, 30)), rng.choice([1, 1, 1, 2, 5], (5, 2, 30))
    n[2] = n[3] = n[0]
    return n, r


# --------------------------------------------------------------------------------------------------
# What is expected
# --------------------------------------------------------------------------------------------------
def t3_at(rng, frame, masks, c, sharing=None):
    """The cores of a T3 at frame ``c`` of the stack: ``D``, and ``L_0, ..., L_{d-2}`` with a random last core ``H``. Modes of equal label get
    one Tucker core."""
    D, _, L, R = frame_blocks(frame, masks, c)
    H = rng.standard_normal((L[-1].shape[0], D[-1].shape[0], R[-1].shape[2]))
    labels = list(range(frame.d) if sharing is None else sharing)
    return [D[labels.index(label)] for label in labels], L[:-1] + [H]


def needed_ranks(rng, frame, masks, sharing=None):
    """The ranks that each ``T`` needs at the Tucker edges, ``(d,) + C``, and at the bonds, ``(d+1,) + C``, where a boundary leg counts with its size. Modes of
    equal label share one edge: the matrix there is their matricizations side by side."""
    labels = range(frame.d) if sharing is None else sharing
    groups = [tuple(i for i, label in enumerate(labels) if label == g) for g in set(labels)]
    n, r = np.zeros((frame.d,) + frame.stack_shape, dtype=int), np.zeros((frame.d + 1,) + frame.stack_shape, dtype=int)
    for c in np.ndindex(*frame.stack_shape):
        T = chain(*t3_at(rng, frame, masks, c, sharing))
        n[(slice(None),) + c], r[(slice(None),) + c] = edge_ranks(T, groups)
        r[(0,) + c], r[(-1,) + c] = T.shape[0], T.shape[-1]
    return n, r


def dimension_of_span(tensors):
    """How many of the tensors are linearly independent. They are more than that, so that they span the space they are drawn from."""
    s = np.linalg.svd(np.array([T.ravel() for T in tensors]), compute_uv=False)
    dimension = int(np.sum(s > 1e-10 * s[0]))
    assert dimension < len(tensors)
    return dimension


def tangent_tensors(rng, frame, masks, c, count):
    """The tensors of random tangent vectors at frame ``c`` of the stack, with the boundary legs open."""
    v = random_tangent(rng, frame, masks, K=(count,))
    return [dense_tangent_element(v, masks, (k,) + c, 'open', 'open') for k in range(count)]


def tied_tangent_tensors(rng, frame, masks, c, sharing, count):
    """The tensors of random tangent vectors at a T3 with tied Tucker factors: the sum over the cores of ``T`` with that core replaced by a direction, where
    modes of equal label have one direction."""
    B, G = t3_at(rng, frame, masks, c, sharing)
    out = []
    for _ in range(count):
        dB = {label: rng.standard_normal(B_i.shape) for label, B_i in zip(sharing, B)}
        out.append(sum(chain(B[:i] + [dB[sharing[i]]] + B[i + 1:], G) + chain(B, G[:i] + [rng.standard_normal(G[i].shape)] + G[i + 1:])
                       for i in range(len(B))))
    return out


def assert_ranks(actual, expected):
    for a, e in zip(actual, expected):
        np.testing.assert_array_equal(a, e)


def matrix_rank(M):
    """The numerical rank of a matrix, which may have a side of size 0."""
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > 1e-10 * s[0])) if s.size else 0


def ranks_of_the_bases(D, U, L, R):
    """The dimensions of the spaces that the cores of a frame span: the rows of ``D_i``; the left basis ``L_0 ... L_{k-1}`` with its ``D``, and the right
    basis ``R_k ... R_{d-1}``, each a matrix from bond ``k`` to its leg and modes; and the slices of ``U_i`` between the left basis and the right one."""
    d = len(D)
    left, right = [np.eye(L[0].shape[0])], [np.eye(R[-1].shape[2])]             # (legs and modes, bond) and (bond, modes and leg)
    for i in range(d):
        left.append(np.einsum('xa,anb,nN->xNb', left[-1], L[i], D[i]).reshape(-1, L[i].shape[2]))
        right.insert(0, np.einsum('anb,nN,by->aNy', R[d - 1 - i], D[d - 1 - i], right[0]).reshape(R[d - 1 - i].shape[0], -1))
    up = [np.einsum('xa,acb,by->cxy', left[i], U[i], right[i + 1]).reshape(U[i].shape[1], -1) for i in range(d)]
    return tuple([matrix_rank(M) for M in family] for family in (D, up, left, right))


# --------------------------------------------------------------------------------------------------
class TestFrameOrthonormalRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """They are the dimensions of the spaces that generic cores of the frame's ranks span, for each element. A family that spans less than its rank has
        no orthonormal basis of that rank; the frame has orthonormal ranks where none does."""
        shape = (3, 4, 3)
        for name, stack in [('a stack', (2, 15)), ('no stack', ())]:
            with self.subTest(name):
                ranks = [self.rng.integers(1, high, (edges,) + stack) for edges, high in ((3, 6), (3, 6), (4, 8), (4, 8))]
                frame, masks = frame_with(self.rng, shape, ranks)
                actual, has = ut3.frame_orthonormal_ranks(frame, masks), ut3.frame_has_orthonormal_ranks(frame, masks)
                self.assertEqual(np.shape(has), stack)
                for c in np.ndindex(*stack):
                    expected = ranks_of_the_bases(*frame_blocks(frame, masks, c))
                    assert_ranks([k[(slice(None),) + c] for k in actual], expected)
                    self.assertEqual(has[c], all(np.array_equal(k[(slice(None),) + c], e) for k, e in zip(ranks, expected)))

    def test_an_orthonormal_frame(self):
        """Its ranks are orthonormal ranks."""
        frame, masks = random_frame(self.rng, stack=(2, 5), orthonormal=True)
        assert_ranks(ut3.frame_orthonormal_ranks(frame, masks), (masks.down_ranks, masks.up_ranks, masks.left_ranks, masks.right_ranks))
        self.assertTrue(np.all(ut3.frame_has_orthonormal_ranks(frame, masks)))

    def test_every_slot_real(self):
        """``masks=None``: the ranks are the widths. Between legs of 2 and 3 there is room for 6 up vectors."""
        frame, _ = random_frame(self.rng, (8,), masks=full_masks(1, (4,), 7, 9, 2, 3))
        assert_ranks(ut3.frame_orthonormal_ranks(frame, None), ([4 * [7]], [4 * [6]], [4 * [2], 4 * [2]], [4 * [3], 4 * [3]]))
        np.testing.assert_array_equal(ut3.frame_has_orthonormal_ranks(frame, None), 4 * [False])


class TestFrameMinimalRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """They are the ranks that ``T`` needs. The boundary legs keep their sizes."""
        for name, shape, ranks in [('a stack', SHAPE, frame_ranks(SHAPE, *many_ranks(self.rng))),
                                   ('no stack', (4, 5, 6), frame_ranks((4, 5, 6), (3, 5, 2), (1, 2, 4, 2))),
                                   ('one mode', (5,), frame_ranks((5,), (5,), (2, 2))),
                                   ('a Tucker rank above the mode size', (2, 5, 6), own_ranks((3, 3, 2), (3, 3, 2, 2))),
                                   ('a bond of rank 0', (4, 5, 6), frame_ranks((4, 5, 6), (3, 3, 3), (2, 3, 0, 3))),
                                   ('a Tucker edge of rank 0', (4, 5, 6), frame_ranks((4, 5, 6), (3, 0, 3), (2, 3, 3, 3)))]:
            with self.subTest(name):
                frame, masks = frame_with(self.rng, shape, ranks)
                expected = needed_ranks(self.rng, frame, masks)
                self.assertTrue(np.any(expected[0] < masks.down_ranks))
                assert_ranks(ut3.frame_minimal_ranks(frame, masks), expected)

    def test_sharing(self):
        """With tied factors, the Tucker rank of a group is that of its matricizations side by side. It can be more than one mode alone could use."""
        for name, (n, r) in [('a stack', many_ranks(self.rng)), ('no stack', ((5, 2, 5, 5), (1, 1, 1, 1, 1)))]:
            with self.subTest(name):
                frame, masks = frame_with(self.rng, SHAPE, frame_ranks(SHAPE, n, r))
                expected = needed_ranks(self.rng, frame, masks, SHARING)
                self.assertTrue(np.any(expected[0] > needed_ranks(self.rng, frame, masks)[0]))
                assert_ranks(ut3.frame_minimal_ranks(frame, masks, sharing=SHARING), expected)

    def test_a_group_loses_a_rank_to_the_bonds(self):
        """The bonds are lowered first, and then the group. Mode 1 lowers bond 1 from 5 to 2, which leaves the three tied modes 2 + 1 + 1 columns together,
        one short of the rank 5 of their factor."""
        frame, masks = frame_with(self.rng, SHAPE, frame_ranks(SHAPE, (5, 2, 5, 5), (1, 5, 1, 1, 1)))
        self.assertEqual(masks.left_ranks[1], 5)
        assert_ranks(needed_ranks(self.rng, frame, masks, SHARING), ([4, 2, 4, 4], [1, 2, 1, 1, 1]))
        assert_ranks(ut3.frame_minimal_ranks(frame, masks, sharing=SHARING), ([4, 2, 4, 4], [1, 2, 1, 1, 1]))

    def test_reversed(self):
        """The frame read from its other end, where left and right change places, has the ranks in reverse. Here no T3 has the frame's ranks."""
        for shape, *ranks in NOT_OF_A_T3:
            with self.subTest(shape=shape, ranks=ranks):
                D, U, L, R = (k[::-1] for k in ranks)
                n, r = ut3.frame_minimal_ranks(*frame_with(self.rng, shape, ranks))
                assert_ranks(ut3.frame_minimal_ranks(*frame_with(self.rng, shape[::-1], (D, U, R, L))), (n[::-1], r[::-1]))

    def test_no_t3_has_the_ranks_of_the_frame(self):
        """The ranks of the largest T3 with ``n_i`` within both ``D`` and ``U``, and ``r_k`` within both ``L`` and ``R``: by hand. The definition above needs
        a T3 at the frame."""
        for (shape, *ranks), expected in zip(NOT_OF_A_T3, [([1, 1], [1, 1, 1]), ([2, 1, 2], [1, 2, 2, 1]), ([2, 1], [2, 2, 3]), ([2, 2, 1], [2, 2, 1, 2])]):
            with self.subTest(shape=shape, ranks=ranks):
                assert_ranks(ut3.frame_minimal_ranks(*frame_with(self.rng, shape, ranks)), expected)

    def test_every_slot_real(self):
        """``masks=None``: the ranks are the widths, here four different ones. Between legs of 2 and 3, a Tucker rank of 7 comes down to 6."""
        frame, _ = random_frame(self.rng, (8,), masks=full_masks(1, (4,), 7, 6, 2, 3))
        assert_ranks(ut3.frame_minimal_ranks(frame, None), ([4 * [6]], [4 * [2], 4 * [3]]))


class TestFrameHasMinimalRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Whether the four ranks are those of the orthonormal frame at a T3 whose ranks ``T`` needs, for each element. Half of the elements are made so."""
        n, r = many_ranks(self.rng)
        for sharing in (SHARING, None):
            with self.subTest(sharing=sharing):
                needed = needed_ranks(self.rng, *frame_with(self.rng, SHAPE, frame_ranks(SHAPE, n, r)), sharing)
                n[:, 1], r[:, 1] = needed[0][:, 1], needed[1][:, 1]
                frame, masks = frame_with(self.rng, SHAPE, frame_ranks(SHAPE, n, r))
                of_minimal = frame_ranks(SHAPE, *needed_ranks(self.rng, frame, masks, sharing))
                expected = np.all([np.all(m.sum(axis=-1) == k, axis=0) for m, k in zip(masks.data, of_minimal)], axis=0)
                self.assertTrue(np.all(expected[1]) and not np.all(expected[0]))
                self.assertTrue(np.any(masks.right_ranks[0] < masks.left_ranks[0]))  # a leg that is wider than the network can fill
                np.testing.assert_array_equal(ut3.frame_has_minimal_ranks(frame, masks, sharing=sharing), expected)

    def test_one_rank_that_is_off(self):
        """In a frame of minimal ranks ``D = U`` and ``L = R``, here on the boundary legs too. One edge of the four that differs is enough, whichever it is."""
        minimal = np.array([2, 3, 2,  2, 3, 2,  2, 3, 3, 2,  2, 3, 3, 2])           # D, U, L, R
        for step in (-1, 1):
            with self.subTest(step=step):
                ranks = np.concatenate([minimal[:, None], minimal[:, None] + step * np.eye(14, dtype=int)], axis=1)      # a column for each element
                frame, masks = frame_with(self.rng, (4, 5, 6), np.split(ranks, [3, 6, 10]))
                np.testing.assert_array_equal(ut3.frame_has_minimal_ranks(frame, masks), [True] + 14 * [False])

    def test_single_frames(self):
        """Without a stack: ranks that are minimal, and ranks that are not."""
        up_too_large = [np.array(k) for k in ((1,), (2,), (1, 1), (1, 1))]           # D, U, L, R
        tied_ranks = frame_ranks((6, 6, 4), (4, 4, 2), (1, 2, 2, 1))                # mode 0 alone could use 2 of the 4
        for name, shape, ranks, sharing, expected in [('one mode', (6,), own_ranks((1,), (1, 1)), None, True),
                                                      ('one mode, the up rank too large', (6,), up_too_large, None, False),
                                                      ('a Tucker rank above the mode size', (2, 5, 6), own_ranks((3, 3, 2), (3, 3, 2, 2)), None, False),
                                                      ('rank 0', (4, 5, 6), frame_ranks((4, 5, 6), (0, 0, 0), (2, 0, 0, 2)), None, True),
                                                      ('tied factors', (6, 6, 4), tied_ranks, (0, 0, 1), True),
                                                      ('the same, not tied', (6, 6, 4), tied_ranks, None, False)]:
            with self.subTest(name):
                self.assertEqual(ut3.frame_has_minimal_ranks(*frame_with(self.rng, shape, ranks), sharing=sharing), expected)

    def test_every_slot_real(self):
        """``masks=None``: the ranks are the widths."""
        for nD, nU, r, expected in [(2, 2, 2, True), (4, 1, 1, False)]:
            with self.subTest(nD=nD):
                frame, _ = random_frame(self.rng, (5, 6), masks=full_masks(2, (4,), nD, nU, r, r))
                np.testing.assert_array_equal(ut3.frame_has_minimal_ranks(frame, None), 4 * [expected])

    def test_unequal_ranks_in_a_group(self):
        """They are not the ranks of tied factors, minimal as they are for factors that are not. Here they differ in the second element."""
        n, r = [[3, 3], [3, 3], [3, 2]], [[2, 2], [3, 3], [3, 3], [2, 2]]
        frame, masks = frame_with(self.rng, (5, 6, 5), frame_ranks((5, 6, 5), n, r))
        np.testing.assert_array_equal(ut3.frame_has_minimal_ranks(frame, masks), [True, True])
        np.testing.assert_array_equal(ut3.frame_has_minimal_ranks(frame, masks, sharing=(0, 1, 0)), [True, False])


class TestTangentSpaceDimension(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def small_ranks(self):
        """The ranks of a stack of 2 x 5 T3s of shape (3, 4, 3), equal at modes 0 and 2."""
        n, r = self.rng.integers(1, 4, (3, 2, 5)), self.rng.integers(1, 3, (4, 2, 5))
        n[2] = n[0]
        return n, r

    def test_definition(self):
        """It is the dimension of the space that the tensors of the tangent vectors at the frame span, for each element, with ranks to spare or without.

        Random cores will do. A change of basis on each edge makes them orthonormal and keeps the space, and the dimension at an orthonormal frame is the
        number of gauged coordinates, which the ranks give."""
        for name, shape, ranks in [('a stack', (3, 4, 3), frame_ranks((3, 4, 3), *self.small_ranks())),
                                   ('no stack', (3, 4, 3), frame_ranks((3, 4, 3), (3, 4, 2), (1, 4, 3, 2))),
                                   ('one mode', (5,), frame_ranks((5,), (3,), (2, 3))),
                                   ('a leg wider than the network can fill', (4, 5, 6), frame_ranks((4, 5, 6), (2, 3, 2), (5, 2, 2, 1))),
                                   ('a Tucker rank above the mode size', (2, 5, 6), own_ranks((3, 3, 2), (3, 3, 2, 2))),
                                   ('a bond of rank 0', (3, 4, 3), frame_ranks((3, 4, 3), (2, 2, 2), (2, 2, 0, 1)))]:
            with self.subTest(name):
                frame, masks = frame_with(self.rng, shape, ranks)
                dimension = ut3.tangent_space_dimension(frame, masks)
                self.assertEqual(np.shape(dimension), frame.stack_shape)
                for c in np.ndindex(*frame.stack_shape):
                    self.assertEqual(np.asarray(dimension)[c], dimension_of_span(tangent_tensors(self.rng, frame, masks, c, 145)))

    def test_other_frames(self):
        """The same at frames whose ranks are those of no T3's frame: orthonormal ones, generic ones, and generic cores of more rank than they can fill."""
        wide = [self.rng.integers(1, high, (edges, 6)) for edges, high in ((3, 5), (3, 5), (4, 4), (4, 4))]
        cases = [(shape, ranks, orthonormal) for shape, *ranks in NOT_OF_A_T3 for orthonormal in (True, False)] + [((3, 4, 3), wide, False)]
        for shape, ranks, orthonormal in cases:
            with self.subTest(shape=shape, orthonormal=orthonormal):
                frame, masks = frame_with(self.rng, shape, ranks)
                frame = orthonormal_frame(frame, masks) if orthonormal else frame
                dimension = ut3.tangent_space_dimension(frame, masks)
                for c in np.ndindex(*frame.stack_shape):
                    self.assertEqual(np.asarray(dimension)[c], dimension_of_span(tangent_tensors(self.rng, frame, masks, c, 145)))

    def test_trace_of_the_gauge_projection(self):
        """At an orthonormal frame, ``gauged`` is a projection of the coordinates along those that give the zero tensor, and its trace is the dimension of
        what it keeps: of the space of tangents. No dense tensor is made, so the frames are larger. An entry of the trace is a unit coordinate at a real
        slot, gauged, at that slot."""
        shape = (12, 14, 13, 15)
        for ranks in [((5, 4, 6, 3), (4, 6, 3, 3), (2, 6, 5, 4, 2), (2, 4, 6, 3, 2)), ((3, 5, 2, 6), (3, 2, 8, 5), (1, 3, 4, 7, 3), (6, 4, 6, 5, 3))]:
            with self.subTest(ranks=ranks):
                frame, masks = frame_with(self.rng, shape, ranks)
                frame = orthonormal_frame(frame, masks)
                slots = [np.argwhere(real) for real in coordinate_real_slots(shape, frame.N, masks)]
                K = (sum(map(len, slots)),)
                at = [tuple(np.insert(s, 1, k, axis=1).T) for s, k in zip(slots, np.split(np.arange(*K), [len(slots[0])]))]
                V, H = np.zeros((4,) + K + (frame.nU, frame.N)), np.zeros((4,) + K + (frame.rL, frame.nD, frame.rR))
                V[at[0]], H[at[1]] = 1.0, 1.0
                V, H = ut3.gauged(ut3.UT3TangentSupercores(frame, (V, H)), masks).coordinates
                self.assertAlmostEqual(ut3.tangent_space_dimension(frame, masks), np.sum(V[at[0]]) + np.sum(H[at[1]]), places=8)

    def test_sharing(self):
        """With tied factors, it is the dimension of the space that the tied tangent vectors span. They are the derivative of the map from tied cores
        to ``T``. In the frame without a stack, modes 0 and 2 could each use 2 of their 3 ranks."""
        for name, (n, r) in [('a stack', self.small_ranks()), ('no stack', ((3, 2, 3), (1, 2, 2, 1)))]:
            with self.subTest(name):
                frame, masks = frame_with(self.rng, (3, 4, 3), frame_ranks((3, 4, 3), n, r))
                dimension = ut3.tangent_space_dimension(frame, masks, sharing=(0, 1, 0))
                self.assertEqual(np.shape(dimension), frame.stack_shape)
                for c in np.ndindex(*frame.stack_shape):
                    self.assertEqual(np.asarray(dimension)[c], dimension_of_span(tied_tangent_tensors(self.rng, frame, masks, c, (0, 1, 0), 145)))

    def test_every_slot_real(self):
        """``masks=None``: the ranks are the widths. The ``M x N`` matrices of rank ``k`` have dimension ``k (M + N - k)``."""
        frame, _ = random_frame(self.rng, (5, 6), masks=full_masks(2, (4,), 4, 1, 1, 1))
        np.testing.assert_array_equal(ut3.tangent_space_dimension(frame, None), 4 * [1 * (5 + 6 - 1)])


class TestFrameHasTangentSpaceRanks(unittest.TestCase):
    """Whether the space of tangents has the dimension of the tangent space at the largest T3 with ``n_i`` within both ``D`` and ``U``, and ``r_k`` within both
    ``L`` and ``R``."""
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_at_the_frame_of_a_t3(self):
        """It has, for each element, also where the T3 has ranks to spare."""
        n, r = self.rng.integers(1, 6, (3, 2, 10)), self.rng.integers(1, 6, (4, 2, 10))
        frame, masks = frame_with(self.rng, (4, 5, 6), frame_ranks((4, 5, 6), n, r))
        self.assertFalse(np.all(ut3.frame_has_minimal_ranks(frame, masks)))
        np.testing.assert_array_equal(ut3.frame_has_tangent_space_ranks(frame, masks), np.ones((2, 10), dtype=bool))

    def test_definition(self):
        """By the spans of the tangents at frames of any ranks, and of the derivative of the map from cores of the ranks ``n, r`` to their tensor."""
        shape = (3, 4, 3)
        D, U, L, R = (self.rng.integers(1, 3, (edges, 8)) for edges in (3, 3, 4, 4))
        frame, masks = frame_with(self.rng, shape, (D, U, L, R))
        t3 = frame_with(self.rng, shape, own_ranks(np.minimum(D, U), np.concatenate([L[:1], np.minimum(L, R)[1:-1], R[-1:]])))
        expected = [dimension_of_span(tangent_tensors(self.rng, frame, masks, (c,), 100))
                    == dimension_of_span(tied_tangent_tensors(self.rng, *t3, (c,), (0, 1, 2), 100)) for c in range(8)]
        self.assertTrue(any(expected) and not all(expected))
        np.testing.assert_array_equal(ut3.frame_has_tangent_space_ranks(frame, masks), expected)

    def test_single_frames(self):
        """Without a stack: the frame of a T3, and those of none. And with ``masks=None``: 2 left and 2 up ranks at one mode are no more than a T3 has, and 1 up rank
        beside 2 down ranks is less than its bonds could fill."""
        self.assertTrue(ut3.frame_has_tangent_space_ranks(*frame_with(self.rng, (4, 5, 6), frame_ranks((4, 5, 6), (3, 5, 2), (1, 2, 4, 2)))))
        for shape, *ranks in NOT_OF_A_T3:
            self.assertFalse(ut3.frame_has_tangent_space_ranks(*frame_with(self.rng, shape, ranks)))
        for nU, expected in [(2, True), (1, False)]:
            frame, _ = random_frame(self.rng, (5, 6), masks=full_masks(2, (4,), 2, nU, 2, 2))
            np.testing.assert_array_equal(ut3.frame_has_tangent_space_ranks(frame, None), 4 * [expected])


class TestRefusals(unittest.TestCase):
    """What does not fit together raises, in safe and in unsafe mode."""
    FUNCTIONS = (ut3.frame_minimal_ranks, ut3.frame_has_minimal_ranks, ut3.tangent_space_dimension)
    WITHOUT_SHARING = (ut3.frame_orthonormal_ranks, ut3.frame_has_orthonormal_ranks, ut3.frame_has_tangent_space_ranks)

    def setUp(self):
        self.rng = np.random.default_rng(3)

    def assert_refused(self, f, *args, **options):
        with self.assertRaises(ValueError):
            f(*args, **options)
        with safety.unsafe(), self.assertRaises(ValueError):
            f(*args, **options)

    def test_masks_of_another_width(self):
        """Each of the four masks, one slot wider than the frame's."""
        frame, masks = random_frame(self.rng, stack=(2,))
        for k in range(4):
            wider = [np.pad(m, [(0, 0), (0, 0), (0, int(j == k))]) for j, m in enumerate(masks.data)]
            for f in self.FUNCTIONS + self.WITHOUT_SHARING:
                with self.subTest(f.__name__, mask=k):
                    self.assert_refused(f, frame, ut3.UT3FrameMasks(*wider))

    def test_labels_that_do_not_fit(self):
        """One label too few, and one label for modes of different sizes."""
        frame, masks = frame_with(self.rng, (5, 6, 5), frame_ranks((5, 6, 5), (3, 3, 3), (2, 3, 3, 2)))
        for sharing in [(0, 1), (0, 0, 1)]:
            for f in self.FUNCTIONS:
                with self.subTest(f.__name__, sharing=sharing):
                    self.assert_refused(f, frame, masks, sharing=sharing)

    def test_sharing_away_from_the_frame_of_a_t3(self):
        """A limitation: with tied factors, the ranks of a frame have to be those of the frame of a T3, in every element. Here one rank of one element is
        lowered: of ``U`` or of ``R``. And at the frames that no T3 has, labels that tie nothing are refused too."""
        n, r = [[2, 2], [3, 3], [2, 2]], [[1, 1], [2, 2], [2, 2], [1, 1]]
        cases = [((5, 6, 5), frame_ranks((5, 6, 5), n, r), (0, 1, 0)) for _ in range(2)]
        cases[0][1][1][1, 1] -= 1
        cases[1][1][3][1, 1] -= 1
        for shape, ranks, sharing in cases + [(shape, ranks, range(len(shape))) for shape, *ranks in NOT_OF_A_T3]:
            frame, masks = frame_with(self.rng, shape, ranks)
            for f in (ut3.frame_minimal_ranks, ut3.tangent_space_dimension):
                with self.subTest(f.__name__, shape=shape):
                    self.assert_refused(f, frame, masks, sharing=tuple(sharing))

    def test_unequal_ranks_in_a_group(self):
        """Down ranks that differ within a group, in one element of the stack, have no minimal ranks and no dimension."""
        n, r = [[3, 3], [3, 3], [3, 2]], [[2, 2], [3, 3], [3, 3], [2, 2]]
        frame, masks = frame_with(self.rng, (5, 6, 5), frame_ranks((5, 6, 5), n, r))
        for f in (ut3.frame_minimal_ranks, ut3.tangent_space_dimension):
            with self.subTest(f.__name__):
                self.assert_refused(f, frame, masks, sharing=(0, 1, 0))


if __name__ == '__main__':
    unittest.main()
