# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Sampling the tensor of a tangent vector: ``tangent_entries``, ``tangent_apply``, ``tangent_probe``.

Let ``S(T)`` be the entries of a tensor ``T`` at some multi-indices, or ``T`` contracted with a vector in every mode (``apply``), or in every mode but one
(``probe``). It is linear in ``T``, so its derivative ``J v`` along a tangent vector ``v`` is ``S`` of the tensor of ``v``, the sum of the ``2 d`` chains
that have a coordinate at one mode, ``L`` cores before it and ``R`` cores after it. This holds for each sample (stack ``W``), each vector ``v`` at a frame
(``K``) and each frame (``C``), and for each Taylor coefficient where the vectors of the sample are polynomials. The frame need not be orthonormal.

What closes a boundary leg can move as well: a ``BoundaryMessage`` has a ``plain`` part and its derivative ``dot``. Cut the chain into pieces ``X``, ``M``,
``Y``, matrices over the two cut bonds, and let a subscript say which cores a piece is made of. The tensor of ``v`` is then

    X' M_R Y_R + X_L M' Y_R + X_L M_L Y'

where ``X'`` is the tensor of the piece of ``v``: its left leg is a bond of the left chain, and its right leg one of the right chain. So the middle piece is
given ``(X_L, X')`` and ``(Y_R, Y')``, and the two parts of one message stand on legs of different sizes.

The expected values are those of the library's dense definitions, given the real blocks.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

INPUTS = {                                  # the shape, and the stacks C of the frames, K of the vectors v and W of the samples
    'no stack, one sample':         ((4, 5, 6), (), (), ()),
    'vectors at one frame':         ((4, 5, 6), (), (3,), (4,)),
    'one vector at each frame':     ((4, 5, 6), (2, 3), (), (4,)),
    'two axes of each':             ((4, 5, 6), (2, 4), (3, 2), (2, 3)),
    'no samples':                   ((4, 5, 6), (2,), (3,), (0,)),
    'one mode':                     ((4,), (2,), (3,), (4,)),
}

RANKS = {                                   # of the edges down, up, left and right, for the two frames of a stack and three modes
    'a bond of rank 0 in each chain': (2, 2, [[2, 2], [0, 3], [3, 2], [3, 1]], [[2, 2], [3, 2], [2, 0], [3, 1]]),
    'a left leg of rank 0':           (2, 2, [[0, 2], [2, 3], [3, 2], [3, 1]], 2),               # the first frame has only zero tensors
    'a right leg of rank 0':          (2, 2, 2, [[2, 2], [3, 2], [2, 2], [3, 0]]),               # and here the second
    'a Tucker edge of rank 0':        ([[2, 2], [0, 3], [3, 2]], [[2, 0], [1, 3], [3, 2]], 2, 3),
    'Tucker ranks above the modes':   (7, 8, 2, 3),
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C, K and W
    'a point and a direction':           ((1,), (2,), (2,), (3,), (4,)),
    'fewer coefficients than returned':  ((3,), (3,), (2,), (3,), (4,)),
    'more coefficients than returned':   ((1,), (3,), (2,), (3,), (4,)),
    'two variables, one sample':         ((2, 1), (2, 3), (2,), (3,), ()),
    'two variables, two sample axes':    ((1, 2), (2, 3), (2,), (3,), (4, 2)),
    'order zero, which keeps its axis':  ((0,), (2,), (2,), (3,), (4,)),
    'one frame, one vector, samples':    ((2,), (2,), (), (), (4,)),
    'one frame, one vector, one sample': ((2, 1), (2, 3), (), (), ()),
    'vectors at one frame':              ((1,), (2,), (), (3,), (4,)),
    'one vector at each frame':          ((1,), (2,), (3,), (), (4,)),
}

CLOSED = {                                  # where a leg is closed with vectors: the shape, and the stacks C, K and W
    'two axes of each':      ((4, 5, 6), (2, 4), (3, 2), (2, 3)),
    'one sample':            ((4, 5, 6), (2,), (3,), ()),
    'one frame, one vector': ((4, 5, 6), (), (), (4,)),
    'one mode':              ((4,), (2,), (3,), (4,)),
}

CUTS = {                                    # a chain to cut after its first and before its last mode: its shape, the order, `still`
    'two modes between':                 ((4, 3, 5, 2), (), False),
    'one mode between, jets':            ((4, 3, 2), (2,), False),
    'two modes between, two variables':  ((4, 3, 5, 2), (1, 1), False),
    'jets, and the ends do not move':    ((4, 3, 5, 2), (2,), True),
}


# --------------------------------------------------------------------------------------------------
# The definitions, at place s of the stack K + C
# --------------------------------------------------------------------------------------------------
def at(boundary, c, real):
    """What closes a leg of the frame ``c``, at its real slots: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    if isinstance(boundary, str):
        return boundary
    return boundary[real] if boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)][..., real]


def plain_sample(kind, shape, sample):
    """The sample as the definitions take it: for each mode its row of the index, or its vectors without their padding."""
    return list(sample) if kind == 'entries' else [w[..., :N_i] for w, N_i in zip(sample.array, shape)]


def derivative(kind, v, sample, masks, s=(), order=(), left='ones', right='ones'):
    """``J v`` of the vector at place ``s = k + c``: ``S`` of its tensor. An open leg is an axis over its real slots."""
    c = s[len(s) - len(v.frame.stack_shape):]
    return sampling_definitions.Jp(kind, ref.frame_blocks(v.frame, masks, c), plain_sample(kind, v.shape, sample), order=order,
                                   coordinates=ref.coordinate_blocks(v, masks, s),
                                   incoming_left=at(left, c, masks.frame_left_mask[(0,) + c]),
                                   incoming_right=at(right, c, masks.frame_right_mask[(-1,) + c]))


def of_chain(which, kind, frame, sample, masks, c=(), order=(), left='ones', right='ones'):
    """``S`` of the frame's ``'left'`` or ``'right'`` chain: the T3 with Tucker cores ``D`` and TT cores ``L``, or ``R``. Both its legs are bonds of that
    chain."""
    D, _, L, R = ref.frame_blocks(frame, masks, c)
    G, m = (L, masks.frame_left_mask) if which == 'left' else (R, masks.frame_right_mask)
    return sampling_definitions.z(kind, (D, G, G, G), plain_sample(kind, frame.shape, sample), order=order, centers=(D, G),
                                  incoming_left=at(left, c, m[(0,) + c]), incoming_right=at(right, c, m[(-1,) + c]))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def random_index(rng, shape, W):
    """Multi-indices into a tensor of this shape, one integer array ``(d,) + W``."""
    return np.stack([rng.integers(0, N_i, W) for N_i in shape])


def random_vector(rng, shape=(4, 5, 6), C=(), K=(), **options):
    """A stack ``K`` of tangent vectors at each frame of a stack ``C``, and the masks."""
    frame, masks = ref.random_frame(rng, shape, C, **options)
    return ref.random_tangent(rng, frame, masks, K, junk=options.get('junk', 1e3)), masks


def vector_of_ranks(rng, ranks, K):
    """The same for three modes and two frames, with the given ranks. Every edge has a slot of padding."""
    masks = ut3.UT3FrameMasks(*(ref.random_masks(rng, edges, (2,), np.max(rank) + 1, np.array(rank)) for edges, rank in zip((3, 3, 4, 4), ranks)))
    return random_vector(rng, C=(2,), K=K, masks=masks)


def every_slot_real(frame):
    """The masks that ``masks=None`` stands for."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in [(d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR)]))


def closing_vectors(rng, frame, W):
    """What closes the left and the right leg: one vector for all, or one for each sample and frame."""
    WC = W + frame.stack_shape
    return {'left vector': (rng.standard_normal(frame.rL), 'ones'), 'right vector': ('ones', rng.standard_normal(frame.rR)),
            'a vector for each': (rng.standard_normal(WC + (frame.rL,)), rng.standard_normal(WC + (frame.rR,)))}


def cut_in_three(rng, kind, shape, order=(), still=False):
    """A vector, and its modes but the first and the last, each as arguments ``(v, sample, masks)``; and the messages of those two: over the cut bond the
    values ``(X_L, X')`` and ``(Y_R, Y')`` of ``S``, for each Taylor coefficient, with junk where a slot is not real. ``still``: the coordinates of the
    first and the last mode are zero, and these send no ``dot`` part."""
    K, C, W, F = (2,), (3,), (4,), tuple(n + 1 for n in order)
    v, masks = random_vector(rng, shape, C, K)
    sample = random_index(rng, shape, W) if kind == 'entries' else ref.random_vectors(rng, shape, v.frame.N, F + W)
    if still:
        for A in v.coordinates:
            A[[0, -1]] = 0.0

    def modes(i, j):
        frame = ut3.UT3FrameSupercores(*(S[i:j] for S in v.frame.supercores), shape[i:j])
        return (ut3.UT3TangentSupercores(frame, tuple(A[i:j] for A in v.coordinates)),
                sample[i:j] if kind == 'entries' else ut3.PackedVectors(sample.array[i:j], shape[i:j]),
                ut3.UT3FrameMasks(masks.down_mask[i:j], masks.up_mask[i:j], masks.frame_left_mask[i:j + 1], masks.frame_right_mask[i:j + 1]))

    def message(piece, which, plain_real, dot_real, **open_leg):
        u, u_sample, u_masks = piece
        contracted = 'entries' if kind == 'entries' else 'apply'                        # also for a probe of the modes between
        plain = 1e3 * rng.standard_normal(F + W + C + plain_real.shape[-1:])
        dot = 1e3 * rng.standard_normal(F + W + K + C + dot_real.shape[-1:])
        for k, c in np.ndindex(*K, *C):
            plain[..., c, plain_real[c]] = of_chain(which, contracted, u.frame, u_sample, u_masks, (c,), order, **open_leg)
            dot[..., k, c, dot_real[c]] = derivative(contracted, u, u_sample, u_masks, (k, c), order, **open_leg)
        return BoundaryMessage(plain) if still else BoundaryMessage(plain, dot=dot)

    d, mL, mR = len(shape), masks.frame_left_mask, masks.frame_right_mask
    return ((v, sample, masks), modes(1, d - 1), message(modes(0, 1), 'left', mL[1], mR[1], right='open'),
            message(modes(d - 1, d), 'right', mR[d - 1], mL[d - 1], left='open'))


def misfits(v, masks):
    """Arguments that do not fit a vector ``v`` with ``C = (2,)`` and ``K = (3,)`` and samples ``W = (4,)``, each wrong in one respect: what replaces the
    good argument, and the error and the name it is refused with."""
    frame, (mD, mU, mL, mR) = v.frame, masks.data
    out = {
        'a covector':             (dict(v=ut3.UT3CotangentSupercores(frame, v.coordinates)), TypeError, 'v'),
        'bare arrays':            (dict(v=(frame.supercores, v.coordinates)), TypeError, 'v'),
        'masks of a T3':          (dict(masks=ut3.UT3Masks(mD, mL)), TypeError, 'masks'),
        'masks of another nD':    (dict(masks=ut3.UT3FrameMasks(mD[..., 1:], mU, mL, mR)), ValueError, 'masks'),
        'masks of another nU':    (dict(masks=ut3.UT3FrameMasks(mD, mU[..., 1:], mL, mR)), ValueError, 'masks'),
        'masks of another rL':    (dict(masks=ut3.UT3FrameMasks(mD, mU, mL[..., 1:], mR)), ValueError, 'masks'),
        'masks of another rR':    (dict(masks=ut3.UT3FrameMasks(mD, mU, mL, mR[..., 1:])), ValueError, 'masks'),
        'masks of other modes':   (dict(masks=ut3.UT3FrameMasks(mD[:2], mU[:2], mL[:3], mR[:3])), ValueError, 'masks'),
        'masks without a stack':  (dict(masks=ut3.UT3FrameMasks(mD[:, 0], mU[:, 0], mL[:, 0], mR[:, 0])), ValueError, 'masks'),
    }
    for side, r, other in [('incoming_left', frame.rL, frame.rR), ('incoming_right', frame.rR, frame.rL)]:
        for name, wrong in [('as wide as the other leg', np.ones(other)), ('without W', np.ones((2, r))), ('without C', np.ones((4, r))),
                            ('for each v', np.ones((4, 3, 2, r))), ('a message for each v', BoundaryMessage(np.ones((4, 3, 2, r)))),
                            ('a dot part as wide as the plain one', BoundaryMessage(np.ones((4, 2, r)), dot=np.ones((4, 3, 2, r)))),
                            ('a dot part without K', BoundaryMessage(np.ones((4, 2, r)), dot=np.ones((4, 2, other))))]:
            out['%s: %s' % (side, name)] = (dict([(side, wrong)]), ValueError, side)
    return out


def misfits_of_an_index(shape):
    """The same for the index of ``entries``. One coordinate, in the last sample, is out of the range of its mode."""
    good = np.zeros((3, 4), dtype=int)
    out = {'a row too few': (dict(index=good[:2]), ValueError, 'index'),
           'real numbers':  (dict(index=np.zeros((3, 4))), ValueError, 'index'),
           'a tuple':       (dict(index=tuple(good)), TypeError, 'index')}
    for i, N_i in enumerate(shape):
        for coordinate in (N_i, -N_i - 1):
            index = good.copy()
            index[i, 3] = coordinate
            out['coordinate %d in mode %d' % (coordinate, i)] = (dict(index=index), IndexError, '^tangent_entries: index')
    return out


def misfits_of_vectors(v, ww):
    """The same for the vectors ``ww`` of ``apply`` and ``probe``, for the order, and for a message where there are jets."""
    A, shape = ww.array, ww.mode_sizes
    jets = dict(ww=ut3.PackedVectors(np.stack([A, A], axis=1), shape), order=(1,))
    return {
        **{'ww of another size of mode %d' % i: (dict(ww=ut3.PackedVectors(A, shape[:i] + (shape[i] - 1,) + shape[i + 1:])), ValueError, 'ww')
           for i in range(3)},
        'a left message without F':  (dict(incoming_left=BoundaryMessage(np.ones((4, 2, v.frame.rL))), **jets), ValueError, 'incoming_left'),
        'a right message without F': (dict(incoming_right=BoundaryMessage(np.ones((4, 2, v.frame.rR))), **jets), ValueError, 'incoming_right'),
        'ww of another width':       (dict(ww=ut3.PackedVectors(np.ones(A.shape[:-1] + (A.shape[-1] + 1,)), shape)), ValueError, 'ww'),
        'ww not packed':             (dict(ww=list(A)), TypeError, 'ww'),
        'fewer axes than the order': (dict(order=(1, 1)), ValueError, '(ww|order)'),
        'order not a tuple':         (dict(order=1), TypeError, '^tangent_(apply|probe): order'),
        'jets with no slots':        (dict(ww=ut3.PackedVectors(np.ones((A.shape[0], 0) + A.shape[1:]), shape), order=(1,)), ValueError, '^tangent_(apply|probe): ww'),
    }


class TestTangentEntries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The entries of the tensor of v, shape W + K + C."""
        for name, (shape, C, K, W) in INPUTS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, shape, C, K)
                index = random_index(self.rng, shape, W)
                Jv = ut3.tangent_entries(v, index, masks)
                self.assertEqual(Jv.shape, W + K + C)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('entries', v, index, masks, s))

    def test_ranks(self):
        """The same where an edge has rank 0, which makes the chains through it zero, and where Tucker ranks are above the mode sizes."""
        for name, ranks in RANKS.items():
            with self.subTest(name):
                v, masks = vector_of_ranks(self.rng, ranks, K=(3,))
                index = random_index(self.rng, v.shape, (4,))
                Jv = ut3.tangent_entries(v, index, masks)
                for s in np.ndindex(3, 2):
                    assert_close(Jv[(...,) + s], derivative('entries', v, index, masks, s), scale=1.0)      # some are zero

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the entries of the tensor of the whole supercores."""
        v, _ = random_vector(self.rng, C=(2,), junk=1.0)
        index = random_index(self.rng, v.shape, (4,))
        Jv = ut3.tangent_entries(v, index, None)
        for c in range(2):
            assert_close(Jv[:, c], derivative('entries', v, index, every_slot_real(v.frame), (c,)))

    def test_negative_coordinates_count_from_the_end_of_the_mode(self):
        """Coordinate i - N_i is coordinate i, with N_i the size of the mode and not the width stored."""
        v, masks = random_vector(self.rng, N=8)
        index = random_index(self.rng, v.shape, (4,))
        some_negative = index - np.reshape(v.shape, (3, 1)) * [[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
        assert_close(ut3.tangent_entries(v, some_negative, masks), derivative('entries', v, index, masks))

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and frame."""
        for case, (shape, C, K, W) in CLOSED.items():
            v, masks = random_vector(self.rng, shape, C, K)
            index = random_index(self.rng, shape, W)
            for name, (left, right) in closing_vectors(self.rng, v.frame, W).items():
                with self.subTest(case, closed_with=name):
                    Jv = ut3.tangent_entries(v, index, masks, left, right)
                    for s in np.ndindex(*K, *C):
                        assert_close(Jv[(...,) + s], derivative('entries', v, index, masks, s, (), left, right))

    def test_open_legs(self):
        """An open leg is an axis at the end, the left one first, whose slot a is slot a of the leg."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,), legs=([2, 4], [3, 1]))
        index = random_index(self.rng, v.shape, (4,))
        a, b = closing_vectors(self.rng, v.frame, (4,))['a vector for each']
        left_open, right_open, both_open = (ut3.tangent_entries(v, index, masks, left, right)
                                            for left, right in [('open', b), (a, 'open'), ('open', 'open')])
        for k, c in np.ndindex(3, 2):
            left_real, right_real = masks.frame_left_mask[0, c], masks.frame_right_mask[-1, c]
            of_definition = lambda left, right: derivative('entries', v, index, masks, (k, c), (), left, right)
            assert_close(left_open[:, k, c, left_real], of_definition('open', b))
            assert_close(right_open[:, k, c, right_real], of_definition(a, 'open'))
            assert_close(both_open[:, k, c][:, left_real][..., right_real], of_definition('open', 'open'))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the entries of the whole."""
        for shape, still in [((4, 3, 5, 2), False), ((4, 3, 2), False), ((4, 3, 5, 2), True)]:
            with self.subTest(d=len(shape), still=still):
                whole, middle, left, right = cut_in_three(self.rng, 'entries', shape, still=still)
                Jv = ut3.tangent_entries(*middle, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('entries', *whole, s))

    def test_a_message_without_a_plain_part(self):
        """The coordinates of v do not enter: from the left, J v is S of the right chain closed by the dot part, and from the right, S of the left chain.
        The other leg is open."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,))
        index = random_index(self.rng, v.shape, (4,))
        for side, other, chain, mask in [('left', 'right', 'right', masks.frame_right_mask[-1]), ('right', 'left', 'left', masks.frame_left_mask[0])]:
            dot = self.rng.standard_normal((4, 3, 2) + mask.shape[-1:])
            Jv = ut3.tangent_entries(v, index, masks, **{'incoming_' + side: BoundaryMessage(dot=dot), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c, mask[c]], of_chain(chain, 'entries', v.frame, index, masks, (c,), **{side: dot[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector; the masks are those of its frame; a leg is closed once for all vectors v, and a dot part for each; the index is
        within the mode sizes."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,), N=8)                         # wide: an index past any mode is within the width stored
        good = dict(v=v, index=np.zeros((3, 4), dtype=int), masks=masks)
        ut3.tangent_entries(**good)
        for name, (wrong, error, named) in {**misfits(v, masks), **misfits_of_an_index(v.shape)}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.tangent_entries(**{**good, **wrong})


class TestTangentApply(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The tensor of v contracted with a vector in every mode, shape W + K + C."""
        for name, (shape, C, K, W) in INPUTS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, shape, C, K)
                ww = ref.random_vectors(self.rng, shape, v.frame.N, W)
                Jv = ut3.tangent_apply(v, ww, masks)
                self.assertEqual(Jv.shape, W + K + C)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', v, ww, masks, s))

    def test_ranks(self):
        """The same where an edge has rank 0, which makes the chains through it zero, and where Tucker ranks are above the mode sizes."""
        for name, ranks in RANKS.items():
            with self.subTest(name):
                v, masks = vector_of_ranks(self.rng, ranks, K=(3,))
                ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
                Jv = ut3.tangent_apply(v, ww, masks)
                for s in np.ndindex(3, 2):
                    assert_close(Jv[(...,) + s], derivative('apply', v, ww, masks, s), scale=1.0)           # some are zero

    def test_jets(self):
        """The Taylor coefficients up to the order in each variable, where the vectors are polynomials: shape F + W + K + C."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, C=C, K=K)
                ww = ref.random_vectors(self.rng, v.shape, v.frame.N, F_in + W)
                Jv = ut3.tangent_apply(v, ww, masks, order)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', v, ww, masks, s, order))

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the tensor of the whole supercores, contracted."""
        v, _ = random_vector(self.rng, C=(2,), junk=1.0)
        ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
        Jv = ut3.tangent_apply(v, ww, None)
        for c in range(2):
            assert_close(Jv[:, c], derivative('apply', v, ww, every_slot_real(v.frame), (c,)))

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and frame, which are constant in the jet variables."""
        for order, (case, (shape, C, K, W)) in product([(), (1,)], CLOSED.items()):
            v, masks = random_vector(self.rng, shape, C, K)
            ww = ref.random_vectors(self.rng, shape, v.frame.N, (2,) * len(order) + W)
            for name, (left, right) in closing_vectors(self.rng, v.frame, W).items():
                with self.subTest(case, order=order, closed_with=name):
                    Jv = ut3.tangent_apply(v, ww, masks, order, left, right)
                    for s in np.ndindex(*K, *C):
                        assert_close(Jv[(...,) + s], derivative('apply', v, ww, masks, s, order, left, right))

    def test_open_legs(self):
        """An open leg is an axis at the end, the left one first, whose slot a is slot a of the leg."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,), legs=([2, 4], [3, 1]))
        a, b = closing_vectors(self.rng, v.frame, (4,))['a vector for each']
        for order in [(), (1,)]:
            ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (2,) * len(order) + (4,))
            left_open, right_open, both_open = (ut3.tangent_apply(v, ww, masks, order, left, right)
                                                for left, right in [('open', b), (a, 'open'), ('open', 'open')])
            for k, c in np.ndindex(3, 2):
                left_real, right_real = masks.frame_left_mask[0, c], masks.frame_right_mask[-1, c]
                of_definition = lambda left, right: derivative('apply', v, ww, masks, (k, c), order, left, right)
                with self.subTest(order=order, k=k, c=c):
                    assert_close(left_open[..., k, c, left_real], of_definition('open', b))
                    assert_close(right_open[..., k, c, right_real], of_definition(a, 'open'))
                    assert_close(both_open[..., k, c, :, :][..., left_real, :][..., right_real], of_definition('open', 'open'))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the value of the whole."""
        for name, (shape, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'apply', shape, order, still)
                Jv = ut3.tangent_apply(*middle, order, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('apply', *whole, s, order))

    def test_a_message_without_a_plain_part(self):
        """The coordinates of v do not enter: from the left, J v is S of the right chain closed by the dot part, and from the right, S of the left chain.
        The other leg is open."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,))
        ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
        for side, other, chain, mask in [('left', 'right', 'right', masks.frame_right_mask[-1]), ('right', 'left', 'left', masks.frame_left_mask[0])]:
            dot = self.rng.standard_normal((4, 3, 2) + mask.shape[-1:])
            Jv = ut3.tangent_apply(v, ww, masks, **{'incoming_' + side: BoundaryMessage(dot=dot), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c, mask[c]], of_chain(chain, 'apply', v.frame, ww, masks, (c,), **{side: dot[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector; the masks are those of its frame; a leg is closed once for all vectors v, and a dot part for each; ww has the
        mode sizes of v, and the jet axes of the order."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,))
        good = dict(v=v, ww=ref.random_vectors(self.rng, v.shape, v.frame.N, (4,)), masks=masks)
        ut3.tangent_apply(**good)
        for name, (wrong, error, named) in {**misfits(v, masks), **misfits_of_vectors(v, good['ww'])}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.tangent_apply(**{**good, **wrong})


class TestTangentProbe(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The tensor of v contracted with a vector in every mode but i, for each i: a vector of shape W + K + C + (N_i,)."""
        for name, (shape, C, K, W) in INPUTS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, shape, C, K)
                ww = ref.random_vectors(self.rng, shape, v.frame.N, W)
                Jv = ut3.tangent_probe(v, ww, masks)
                self.assertEqual((Jv.array.shape, Jv.mode_sizes), ((v.d,) + W + K + C + (v.frame.N,), shape))
                for s in np.ndindex(*K, *C):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', v, ww, masks, s)):
                        assert_close(Jv_i[(...,) + s + (slice(None),)], expected)

    def test_ranks(self):
        """The same where an edge has rank 0, which makes the chains through it zero, and where Tucker ranks are above the mode sizes."""
        for name, ranks in RANKS.items():
            with self.subTest(name):
                v, masks = vector_of_ranks(self.rng, ranks, K=(3,))
                ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
                Jv = ut3.tangent_probe(v, ww, masks)
                for k, c in np.ndindex(3, 2):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', v, ww, masks, (k, c))):
                        assert_close(Jv_i[:, k, c], expected, scale=1.0)                                    # some are zero

    def test_jets(self):
        """The Taylor coefficients up to the order in each variable, where the vectors are polynomials: shape F + W + K + C + (N_i,)."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, C=C, K=K)
                ww = ref.random_vectors(self.rng, v.shape, v.frame.N, F_in + W)
                Jv = ut3.tangent_probe(v, ww, masks, order)
                for s in np.ndindex(*K, *C):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', v, ww, masks, s, order)):
                        assert_close(Jv_i[(...,) + s + (slice(None),)], expected)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the tensor of the whole supercores, contracted."""
        v, _ = random_vector(self.rng, C=(2,), junk=1.0)
        ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
        Jv = ut3.tangent_probe(v, ww, None)
        for c in range(2):
            for Jv_i, expected in zip(Jv.unpack(), derivative('probe', v, ww, every_slot_real(v.frame), (c,))):
                assert_close(Jv_i[:, c], expected)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and frame, which are constant in the jet variables."""
        for order, (case, (shape, C, K, W)) in product([(), (1,)], CLOSED.items()):
            v, masks = random_vector(self.rng, shape, C, K)
            ww = ref.random_vectors(self.rng, shape, v.frame.N, (2,) * len(order) + W)
            for name, (left, right) in closing_vectors(self.rng, v.frame, W).items():
                with self.subTest(case, order=order, closed_with=name):
                    Jv = ut3.tangent_probe(v, ww, masks, order, left, right)
                    for s in np.ndindex(*K, *C):
                        for Jv_i, expected in zip(Jv.unpack(), derivative('probe', v, ww, masks, s, order, left, right)):
                            assert_close(Jv_i[(...,) + s + (slice(None),)], expected)

    def test_open_left_leg(self):
        """An open left leg is an axis before the mode, whose slot a is slot a of the leg."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,), legs=([2, 4], 3))
        _, b = closing_vectors(self.rng, v.frame, (4,))['a vector for each']
        for order in [(), (1,)]:
            ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (2,) * len(order) + (4,))
            Jv = ut3.tangent_probe(v, ww, masks, order, 'open', b)
            for k, c in np.ndindex(3, 2):
                with self.subTest(order=order, k=k, c=c):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', v, ww, masks, (k, c), order, 'open', b)):
                        assert_close(Jv_i[..., k, c, :, :][..., masks.frame_left_mask[0, c], :], expected)

    def test_refuses_an_open_right_leg(self):
        """A limitation: a PackedVectors has its mode axis last, and an open right leg would come after it."""
        v, masks = random_vector(self.rng)
        ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
        with self.assertRaisesRegex(TypeError, 'incoming_right'):
            ut3.tangent_probe(v, ww, masks, incoming_right='open')

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the probes of the whole at their modes."""
        for name, (shape, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'probe', shape, order, still)
                Jv = ut3.tangent_probe(*middle, order, left, right)
                for k, c in np.ndindex(2, 3):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', *whole, (k, c), order)[1:-1]):
                        assert_close(Jv_i[..., k, c, :], expected)

    def test_a_message_without_a_plain_part(self):
        """The coordinates of v do not enter: from the left, J v is S of the right chain closed by the dot part, and from the right, S of the left
        chain."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,))
        ww = ref.random_vectors(self.rng, v.shape, v.frame.N, (4,))
        for side, chain, r in [('left', 'right', v.frame.rR), ('right', 'left', v.frame.rL)]:
            dot = self.rng.standard_normal((4, 3, 2, r))
            Jv = ut3.tangent_probe(v, ww, masks, **{'incoming_' + side: BoundaryMessage(dot=dot)})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    for Jv_i, expected in zip(Jv.unpack(), of_chain(chain, 'probe', v.frame, ww, masks, (c,), **{side: dot[:, k]})):
                        assert_close(Jv_i[:, k, c], expected)

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector; the masks are those of its frame; a leg is closed once for all vectors v, and a dot part for each; ww has the
        mode sizes of v, and the jet axes of the order."""
        v, masks = random_vector(self.rng, C=(2,), K=(3,))
        good = dict(v=v, ww=ref.random_vectors(self.rng, v.shape, v.frame.N, (4,)), masks=masks)
        ut3.tangent_probe(**good)
        for name, (wrong, error, named) in {**misfits(v, masks), **misfits_of_vectors(v, good['ww'])}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.tangent_probe(**{**good, **wrong})


if __name__ == '__main__':
    unittest.main()
