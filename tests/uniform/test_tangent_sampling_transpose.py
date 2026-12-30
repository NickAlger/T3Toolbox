# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The transposes of ``tangent_entries``, ``tangent_apply`` and ``tangent_probe``: covectors at a uniform frame.

Let ``S`` be one of the three sampling functions, and ``J v`` the values of ``S`` at the tensor of a tangent vector ``v`` at the frame. For ``c`` of the
form of a value of ``S``, ``J^T c`` is the covector at the frame with ``<J^T c, v> = <c, J v>`` for every ``v``. On the left the products of real
coordinates are summed; on the right the products of numbers over the samples, the Taylor coefficients, the open legs and, for ``probe``, the modes.
The tests take ``J v`` from the library's dense definitions, and one random ``v`` at each frame: two covectors that agree there are equal, with
probability one.

``c`` can hold a stack ``K``, with a covector for each element, and the frame a stack ``C``: the result has the stack ``K + C``. With
``sum_over_samples=False`` the sum over the samples is left out, and the stack is ``W + K + C``.
No frame here is orthonormal, since ``J`` does not ask for one.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

# Ranks, edge by stack element, with a zero at:
ZERO_LEFT  = np.array([[2, 0, 3], [0, 3, 1], [3, 2, 2], [3, 1, 4]])     # left bond 1 in element 0, and the left leg in element 1
ZERO_RIGHT = np.array([[2, 1, 3], [3, 2, 4], [1, 3, 0], [2, 1, 3]])     # right bond 2 in element 2
ZERO_DOWN  = np.array([[2, 2], [0, 3], [3, 2]])                         # the down edge of mode 1 in element 0
ZERO_UP    = np.array([[2, 1], [3, 0], [1, 2]])                         # the up edge of mode 1 in element 1

INPUTS = {                                  # the frame with its stack C, the samples W, and the stack K in c
    'no stack, one sample':          (dict(), (), ()),
    'no samples':                    (dict(stack=(2,)), (0,), ()),
    'K alone, one sample':           (dict(), (), (3,)),
    'C alone, two sample axes':      (dict(stack=(2, 3)), (4, 2), ()),
    'two axes of each':              (dict(stack=(2, 3)), (4, 2), (3, 2)),
    'one mode':                      (dict(shape=(4,), stack=(2,), N=6), (5,), (3,)),
    'Tucker ranks above the modes':  (dict(shape=(3, 2, 4), ranks=(5, 6, None, None)), (3,), ()),
    'a bond or a leg of rank 0':     (dict(stack=(3,), ranks=(None, None, ZERO_LEFT, ZERO_RIGHT)), (3,), ()),
    'a Tucker edge of rank 0':       (dict(stack=(2,), ranks=(ZERO_DOWN, ZERO_UP, None, None)), (3,), ()),
}

JETS = {                                    # order, the stored jet sizes of the vectors, the stack C, the samples W, and the stack K in c
    'a point and a direction':             ((1,), (2,), (3,), (4,), (2,)),
    'fewer coefficients than returned':    ((3,), (2,), (3,), (4,), (2,)),
    'more coefficients than returned':     ((1,), (3,), (3,), (4,), (2,)),
    'two variables, one sample':           ((2, 1), (2, 3), (3,), (), (2,)),
    'two variables, two sample axes':      ((1, 2), (2, 3), (3,), (4, 2), (2,)),
    'order zero, which keeps its axis':    ((0,), (2,), (3,), (4,), (2,)),
    'one frame, one covector, samples':    ((2,), (2,), (), (4,), ()),
    'one frame, one covector, one sample': ((2, 1), (2, 3), (), (), ()),
    'covectors at one frame':              ((1,), (2,), (), (4,), (3,)),
    'one covector at each frame':          ((1,), (2,), (3,), (4,), ()),
}

CLOSED = {                                  # where a leg is closed with vectors: the shape, the stack C, W, K, and the order
    'two axes of each, jets':  ((4, 5, 6), (2, 3), (4, 2), (2,), (1,)),
    'a stack, one sample':     ((4, 5, 6), (2,), (), (3,), ()),
    'no stack, samples':       ((4, 5, 6), (), (4,), (), ()),
    'one mode':                ((4,), (2,), (4,), (), ()),
}


PIECES = {                                  # of a chain of four modes, the first mode of a piece and the one after its last
    'two modes inside': (1, 3),
    'one mode inside':  (1, 2),
    'the left end':     (0, 2),
    'the right end':    (2, 4),
}


def sizes(order):
    """The jet axes F of a value: orders 0 to n in each variable."""
    return tuple(n + 1 for n in order)


def random_index(rng, shape, W):
    """Multi-indices ``(d,) + W``. With eight samples or more, some of them share a coordinate in a mode of size 6 or less."""
    return np.stack([rng.integers(0, N_i, W) for N_i in shape])


def random_frame(rng, shape=(4, 5, 6), stack=(), legs=(2, 3), ranks=None, **options):
    """``ref.random_frame`` with both legs wide. ``ranks``, in place of ``legs``: those of the edges of ``D, U, L, R``, each as ``ref.random_masks``
    takes them, ``None`` for random ones."""
    if ranks is not None:
        d = len(shape)
        options['masks'] = ut3.UT3FrameMasks(*(ref.random_masks(rng, edges, stack, width, its)
                                               for edges, width, its in zip((d, d, d + 1, d + 1), (7, 8, 5, 6), ranks)))
    return ref.random_frame(rng, shape, stack, legs=legs, **options)


def every_slot(frame):
    """The masks that ``None`` stands for."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


# --------------------------------------------------------------------------------------------------
# <J^T c, v> and <c, J v>
# --------------------------------------------------------------------------------------------------
def is_open(leg):
    return isinstance(leg, str) and leg == 'open'


def dense_arguments(kind, frame, sample, masks, p, order=(), left='ones', right='ones'):
    """What the dense definitions take for element ``p`` of the stack ``C``: the arguments, and the options.

    They have no stack and no padding, and an open leg has its real slots only."""
    def closing(vector, real):                                                  # a word, one vector for all, or W + C + (r,)
        if isinstance(vector, str):
            return vector
        return vector[real] if vector.ndim == 1 else vector[(...,) + p + (real,)]

    vectors = list(sample) if kind == 'entries' else [w[..., :N_i] for w, N_i in zip(sample.array, frame.shape)]
    return (kind, ref.frame_blocks(frame, masks, p), vectors), dict(order=order, incoming_left=closing(left, masks.frame_left_mask[(0,) + p]),
                                                                    incoming_right=closing(right, masks.frame_right_mask[(-1,) + p]))


def pair_with_derivative(kind, v, sample, c, masks, K=(), order=(), left='ones', right='ones', sum_over_samples=True):
    """``<c, J v>``, ``K + C``, or without the sum over the samples ``W + K + C``. ``v`` has the stack ``C``."""
    F, C = sizes(order), v.frame.stack_shape
    W = sample.shape[1:] if kind == 'entries' else sample.array.shape[1 + len(F):-1]
    out = np.zeros((() if sum_over_samples else W) + K + C)
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, v.frame, sample, masks, p, order, left, right)
        Jv = sampling_definitions.Jp(*arguments, coordinates=ref.coordinate_blocks(v, masks, p), **options)
        for c_i, Jv_i in zip(c.array, Jv) if kind == 'probe' else [(c, Jv)]:
            c_i = c_i[(slice(None),) * len(F + W + K) + p]                      # F + W + K + E, with E the open legs and the mode
            if kind == 'probe':
                c_i = c_i[..., :Jv_i.shape[-1]]
            if is_open(left):
                c_i = np.compress(masks.frame_left_mask[(0,) + p], c_i, axis=len(F + W + K))
            if is_open(right):
                c_i = np.compress(masks.frame_right_mask[(-1,) + p], c_i, axis=-1)
            Jv_i = Jv_i.reshape(F + W + (1,) * len(K) + Jv_i.shape[len(F + W):])        # the stack K is on c and not on v
            products = c_i * Jv_i                                               # F + W + K + E: all is summed but K, and W where it is kept
            kept = range(len(F + W) if sum_over_samples else len(F), len(F + W + K))
            out[(...,) + p] += products.sum(axis=tuple(axis for axis in range(products.ndim) if axis not in kept))
    return out


def assert_pairs(g, frame, masks, v, expected):
    """``g`` is a covector at ``frame``, with ``<g, v> = expected`` for each element of its stack. ``v`` is zero at the slots that are not real."""
    assert isinstance(g, ut3.UT3CotangentSupercores)
    assert g.shape == frame.shape
    for got, expected_core, real in zip(g.frame.supercores, frame.supercores, ref.frame_real_slots(frame.shape, frame.N, masks)):
        assert_close(got[real], expected_core[real])
    (gV, gH), (vV, vH) = g.coordinates, v.coordinates
    got = np.einsum('i...ab,i...ab->...', gV, vV) + np.einsum('i...abc,i...abc->...', gH, vH)
    assert_close(got, expected, scale=max(1.0, np.abs(expected).max(initial=0.0)))          # zero where there are no samples


def assert_transpose(rng, kind, g, frame, sample, c, masks, K=(), **options):
    """``g`` is ``J^T c``: ``<g, v> = <c, J v>`` for a random ``v`` at each element of ``C``."""
    v = ref.random_tangent(rng, frame, masks, junk=0.0)
    assert_pairs(g, frame, masks, v, pair_with_derivative(kind, v, sample, c, masks, K, **options))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def cut_out(rng, kind, start, stop, order=(), open_left=False):
    """A stack of frames of four modes, a sample and a ``c`` with a stack ``K = (3,)``; the same for the piece of modes ``start`` to ``stop - 1``; and what
    the piece has at its two legs: a message from the rest of the chain or, at an end of the whole, that end's own treatment. That is ``'open'`` for
    ``entries`` and ``apply`` and closing vectors for ``probe``, unless ``open_left``, for a piece at the left end.

    ``<c, J v>``, for a ``v`` that moves the piece's cores only, depends on them through the outer sides: down cores with left cores on the left, and
    with right cores on the right. ``plain`` is a side contracted with its vectors, ``F + W + C + (rL,)`` or ``(rR,)``. For ``probe`` the values at the
    outer modes depend on ``v`` too, through their side with ``c`` in place of one of its vectors: ``tilde`` is the sum of those,
    ``F + W + K + C + (rL,)`` or ``(rR,)``. Each term of ``<c, J v>`` has ``c`` once, so none has a ``tilde`` on both sides. Where the whole has an open
    leg, so has the ``c`` of the outer modes, and ``tilde`` has an axis for it, after ``W``. The parts that the functions do not read hold junk, and so do
    the slots that are not real."""
    F, W, K, C = sizes(order), (4,), (3,), (2,)
    frame, masks = random_frame(rng, shape=(4, 3, 5, 2), stack=C)
    left_mask, right_mask = masks.frame_left_mask, masks.frame_right_mask
    sample = random_index(rng, frame.shape, W) if kind == 'entries' else ref.random_vectors(rng, frame.shape, frame.N, F + W)
    left, right = 'ones', 'ones'                                                                    # how the whole chain is closed
    if kind == 'probe':
        c = ref.random_vectors(rng, frame.shape, frame.N, F + W + K + C + ((frame.rL,) if open_left else ()))
        left, right = (rng.standard_normal(W + C + (r,)) for r in (frame.rL, frame.rR))
        left = 'open' if open_left else left
    elif start == 0:
        left, c = 'open', np.where(left_mask[0], 1.0, 1e3) * rng.standard_normal(F + W + K + C + (frame.rL,))
    elif stop == 4:
        right, c = 'open', np.where(right_mask[4], 1.0, 1e3) * rng.standard_normal(F + W + K + C + (frame.rR,))
    else:
        c = rng.standard_normal(F + W + K + C)

    plain = [1e3 * rng.standard_normal(F + W + C + (r,)) for r in (frame.rL, frame.rR)]
    leg = (frame.rL,) if open_left else ()
    tilde = [1e3 * rng.standard_normal(F + W + leg + K + C + (r,)) for r in (frame.rL, frame.rR)]
    dot = [1e3 * rng.standard_normal(F + W + K + C + (r,)) for r in (frame.rR, frame.rL)]       # of the other chain's width
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, frame, sample, masks, p, order, left, right)
        at_left, at_right = (...,) + p + (left_mask[(start,) + p],), (...,) + p + (right_mask[(stop,) + p],)
        if start > 0:
            plain[0][at_left] = sampling_definitions.mu(*arguments, start, **options)               # what arrives at the piece from the left
        if stop < 4:
            plain[1][at_right] = sampling_definitions.nu(*arguments, stop - 1, **options)           # and from the right
        for k in np.ndindex(*K) if kind == 'probe' else ():
            seed = [np.flip(c_i[(slice(None),) * len(F + W) + k + p][..., :N_i], range(len(F))) for c_i, N_i in zip(c.array, frame.shape)]
            at_left, at_right = (...,) + k + p + at_left[-1:], (...,) + k + p + at_right[-1:]
            if start > 0:
                tilde[0][at_left] = sampling_definitions.mu_tilde(*arguments, start, w_tilde=seed, **options)
            if open_left:                                                                           # one for each real slot of the leg
                real = left_mask[(0,) + p]
                by_slot = sampling_definitions.nu_tilde(*arguments, stop - 1, w_tilde=[c_i[..., real, :] for c_i in seed], **options)
                for j, slot in enumerate(np.flatnonzero(real)):
                    tilde[1][(slice(None),) * len(F + W) + (slot,) + at_right[1:]] = by_slot[..., j, :]
            elif stop < 4:
                tilde[1][at_right] = sampling_definitions.nu_tilde(*arguments, stop - 1, w_tilde=seed, **options)

    def cut(a):
        return a[start:stop] if kind == 'entries' else ut3.PackedVectors(a.array[start:stop], frame.shape[start:stop])

    mD, mU, mL, mR = masks.data
    piece = (ut3.UT3FrameSupercores(*(S[start:stop] for S in frame.supercores), frame.shape[start:stop]), cut(sample), cut(c) if kind == 'probe' else c,
             ut3.UT3FrameMasks(mD[start:stop], mU[start:stop], mL[start:stop + 1], mR[start:stop + 1]))
    legs = dict(incoming_left=left if start == 0 else BoundaryMessage(plain[0], dot=dot[0], tilde=tilde[0]),
                incoming_right=right if stop == 4 else BoundaryMessage(plain[1], dot=dot[1], tilde=tilde[1]))
    return (frame, sample, c, masks, dict(left=left, right=right)), piece, legs


def assert_part_of_the_whole(rng, kind, g, piece, whole, start, stop, order=(), sum_over_samples=True):
    """``g`` is the part of ``J^T c`` of the whole chain at the modes of the piece: ``<g, v> = <c, J v>`` where ``v`` is zero at the other modes."""
    frame, sample, c, masks, closed = whole
    v = ref.random_tangent(rng, frame, masks, junk=0.0)
    for A in v.coordinates:
        A[:start], A[stop:] = 0.0, 0.0
    v_piece = ut3.UT3TangentSupercores(piece[0], tuple(A[start:stop] for A in v.coordinates))
    expected = pair_with_derivative(kind, v, sample, c, masks, (3,), order, sum_over_samples=sum_over_samples, **closed)
    assert_pairs(g, piece[0], piece[3], v_piece, expected)


def misfits(rng, frame, masks):
    """Masks and closing vectors that do not fit a ``frame`` with the stack ``(2,)`` and samples ``(3,)``, each wrong in one respect: the masks, the
    options, and the name of the argument that is refused."""
    def wider(k):                                                                                   # the k-th of the four masks has a slot more
        return ut3.UT3FrameMasks(*(np.concatenate([m, m[..., :1]], axis=-1) if j == k else m for j, m in enumerate(masks.data)))

    message_left, message_right = (BoundaryMessage(np.ones((1, 2, r))) for r in (frame.rL, frame.rR))       # for one sample
    return {
        'masks without a stack':       (random_frame(rng, frame.shape)[1], {}, 'masks'),
        'masks of another nD':         (wider(0), {}, 'masks'),
        'masks of another nU':         (wider(1), {}, 'masks'),
        'masks of another rL':         (wider(2), {}, 'masks'),
        'masks of another rR':         (wider(3), {}, 'masks'),
        'left vector of width rR':     (masks, dict(incoming_left=np.ones(frame.rR)), 'incoming_left'),
        'right vector of width rL':    (masks, dict(incoming_right=np.ones(frame.rL)), 'incoming_right'),
        'left vectors without W':      (masks, dict(incoming_left=np.ones((2, frame.rL))), 'incoming_left'),
        'right vectors without C':     (masks, dict(incoming_right=np.ones((3, frame.rR))), 'incoming_right'),
        'left message of one sample':  (masks, dict(incoming_left=message_left), 'incoming_left'),
        'right message of one sample': (masks, dict(incoming_right=message_right), 'incoming_right'),
    }


# --------------------------------------------------------------------------------------------------
# The tests
# --------------------------------------------------------------------------------------------------
class TestTangentEntriesTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (options, W, K) in INPUTS.items():
            with self.subTest(name):
                frame, masks = random_frame(self.rng, **options)
                index, c = random_index(self.rng, frame.shape, W), self.rng.standard_normal(W + K + frame.stack_shape)
                assert_transpose(self.rng, 'entries', ut3.tangent_entries_transpose(frame, index, c, masks), frame, index, c, masks, K)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W in [(4, 2), ()]:
            with self.subTest(W=W):
                frame, masks = random_frame(self.rng, stack=(2,))
                index, c = random_index(self.rng, frame.shape, W), self.rng.standard_normal(W + (3, 2))
                g = ut3.tangent_entries_transpose(frame, index, c, masks, sum_over_samples=False)
                assert_transpose(self.rng, 'entries', g, frame, index, c, masks, (3,), sum_over_samples=False)

    def test_negative_coordinates_count_from_the_end_of_the_mode(self):
        """Coordinate i - N_i is coordinate i, with N_i the size of the mode and not the width stored."""
        frame, masks = random_frame(self.rng, N=8)
        index, c = random_index(self.rng, frame.shape, (5,)), self.rng.standard_normal(5)
        g = ut3.tangent_entries_transpose(frame, index - np.reshape(frame.shape, (3, 1)), c, masks)
        assert_transpose(self.rng, 'entries', g, frame, index, c, masks)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and element of C; also for each sample."""
        for case, (shape, C, W, K, _) in CLOSED.items():
            frame, masks = random_frame(self.rng, shape, C)
            index, c = random_index(self.rng, shape, W), self.rng.standard_normal(W + K + C)
            a, a_WC = (self.rng.standard_normal(stack + (frame.rL,)) for stack in ((), W + C))
            b, b_WC = (self.rng.standard_normal(stack + (frame.rR,)) for stack in ((), W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', b), ('a vector for each', a_WC, b_WC)]:
                for summed in (True, False):
                    with self.subTest(case, closed_with=name, sum_over_samples=summed):
                        g = ut3.tangent_entries_transpose(frame, index, c, masks, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        assert_transpose(self.rng, 'entries', g, frame, index, c, masks, K, left=left, right=right, sum_over_samples=summed)

    def test_open_legs(self):
        """An open leg is an axis at the end of c, the left one first, and is summed over its real slots; also for each sample."""
        frame, masks = random_frame(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]])))
        index = random_index(self.rng, frame.shape, (4,))
        a_WC, b_WC = (self.rng.standard_normal((4, 2, 3, r)) for r in (frame.rL, frame.rR))
        at_left, at_right = (np.where(mask, 1.0, 1e3) for mask in (masks.frame_left_mask[0], masks.frame_right_mask[-1]))      # junk where not real
        for name, left, right, size in [('left', 'open', b_WC, at_left), ('right', a_WC, 'open', at_right),
                                        ('both', 'open', 'open', at_left[..., :, None] * at_right[..., None, :])]:
            c = size * self.rng.standard_normal((4, 2) + size.shape)
            legs = dict(incoming_left=left, incoming_right=right)
            for summed in (True, False):
                with self.subTest(name, sum_over_samples=summed):
                    g = ut3.tangent_entries_transpose(frame, index, c, masks, sum_over_samples=summed, **legs)
                    assert_transpose(self.rng, 'entries', g, frame, index, c, masks, (2,), left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A piece of a chain, given what the rest sends, has the covector of the whole there; also for each sample."""
        for name, (start, stop) in PIECES.items():
            whole, piece, legs = cut_out(self.rng, 'entries', start, stop)
            for summed in (True, False):
                with self.subTest(name, sum_over_samples=summed):
                    g = ut3.tangent_entries_transpose(*piece, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'entries', g, piece, whole, start, stop, sum_over_samples=summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        frame, masks = random_frame(self.rng)
        index, c = random_index(self.rng, frame.shape, (4,)), self.rng.standard_normal(4)
        for side, r in [('left', frame.rL), ('right', frame.rR)]:
            with self.subTest(side):
                g = ut3.tangent_entries_transpose(frame, index, c, masks, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'entries', g, frame, index, c, masks, **{side: np.zeros(r)})

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the covector on the whole supercores, within the mode sizes."""
        frame, _ = random_frame(self.rng, stack=(2,), N=8, junk=1.0)
        index, c = random_index(self.rng, frame.shape, (4,)), self.rng.standard_normal((4, 2))
        assert_transpose(self.rng, 'entries', ut3.tangent_entries_transpose(frame, index, c, None), frame, index, c, every_slot(frame))

    def test_refuses_what_is_not_a_frame_or_its_masks(self):
        """A point is not its frame, and the masks of a T3 are not those of a frame at it."""
        frame, masks = random_frame(self.rng)
        index, c = random_index(self.rng, frame.shape, (3,)), np.ones(3)
        point, t3_masks = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores), ref.random_t3(self.rng, frame.shape)[1]
        with self.subTest('a point'), self.assertRaisesRegex(TypeError, 'frame'):
            ut3.tangent_entries_transpose(point, index, c, masks)
        with self.subTest('masks of a T3'), self.assertRaisesRegex(TypeError, 'masks'):
            ut3.tangent_entries_transpose(frame, index, c, t3_masks)

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the index, the masks and the closing vectors are those of the frame and the samples."""
        frame, masks = random_frame(self.rng, stack=(2,), N=8)
        index, c = np.zeros((3, 3), dtype=int), np.ones((3, 2))
        for name, wrong, options in [
            ('c without samples',           c[0],                 {}),
            ('c of fewer samples',          c[:2],                {}),
            ('c without the stack C',        c[:, 0],              {}),
            ('c of another stack',          c[:, :1],             {}),
            ('c without the open leg',      c,                    dict(incoming_left='open')),
        ]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\bc\b'):
                ut3.tangent_entries_transpose(frame, index, wrong, masks, **options)
        for name, wrong, error in [('one row for all modes', index[:1], ValueError), ('real numbers', index.astype(float), ValueError),
                                   ('booleans', index.astype(bool), ValueError), ('a tuple of arrays', tuple(index), TypeError)]:
            with self.subTest('index', given=name), self.assertRaisesRegex(error, 'index'):
                ut3.tangent_entries_transpose(frame, wrong, c, masks)
        for name, (its_masks, options, named) in misfits(self.rng, frame, masks).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, named):
                ut3.tangent_entries_transpose(frame, index, c, its_masks, **options)

    def test_refuses_a_coordinate_out_of_range(self):
        """In each mode -N_i <= i < N_i, also where the arrays store more than N_i."""
        frame, masks = random_frame(self.rng, N=8)
        for mode, N_i in enumerate(frame.shape):
            for coordinate in (N_i, -N_i - 1):
                index = np.zeros((3, 4), dtype=int)
                index[mode, 2] = coordinate
                with self.subTest(mode=mode, coordinate=coordinate), self.assertRaisesRegex(IndexError, '^tangent_entries_transpose: index'):
                    ut3.tangent_entries_transpose(frame, index, np.ones(4), masks)


class TestTangentApplyTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (options, W, K) in INPUTS.items():
            with self.subTest(name):
                frame, masks = random_frame(self.rng, **options)
                ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, W), self.rng.standard_normal(W + K + frame.stack_shape)
                assert_transpose(self.rng, 'apply', ut3.tangent_apply_transpose(frame, ww, c, masks), frame, ww, c, masks, K)

    def test_jets(self):
        """c has a number for each Taylor coefficient up to the order in each variable, F + W + K + C."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                frame, masks = random_frame(self.rng, stack=C)
                ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, F_in + W), self.rng.standard_normal(sizes(order) + W + K + C)
                g = ut3.tangent_apply_transpose(frame, ww, c, masks, order=order)
                assert_transpose(self.rng, 'apply', g, frame, ww, c, masks, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W, order in [((4, 2), ()), ((4,), (1, 2)), ((), ())]:
            with self.subTest(W=W, order=order):
                frame, masks = random_frame(self.rng, stack=(2,))
                ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, sizes(order) + W), self.rng.standard_normal(sizes(order) + W + (3, 2))
                g = ut3.tangent_apply_transpose(frame, ww, c, masks, order=order, sum_over_samples=False)
                assert_transpose(self.rng, 'apply', g, frame, ww, c, masks, (3,), order=order, sum_over_samples=False)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and element of C; with jets it is the same at every s. Also for each
        sample."""
        for case, (shape, C, W, K, order) in CLOSED.items():
            frame, masks = random_frame(self.rng, shape, C)
            ww, c = ref.random_vectors(self.rng, shape, frame.N, sizes(order) + W), self.rng.standard_normal(sizes(order) + W + K + C)
            a, a_WC = (self.rng.standard_normal(stack + (frame.rL,)) for stack in ((), W + C))
            b, b_WC = (self.rng.standard_normal(stack + (frame.rR,)) for stack in ((), W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', b), ('a vector for each', a_WC, b_WC)]:
                for summed in (True, False):
                    with self.subTest(case, closed_with=name, sum_over_samples=summed):
                        g = ut3.tangent_apply_transpose(frame, ww, c, masks, order=order, sum_over_samples=summed,
                                                        incoming_left=left, incoming_right=right)
                        assert_transpose(self.rng, 'apply', g, frame, ww, c, masks, K, order=order, left=left, right=right, sum_over_samples=summed)

    def test_open_legs(self):
        """An open leg is an axis at the end of c, the left one first, and is summed over its real slots; also for each sample."""
        frame, masks = random_frame(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]])))
        a_WC, b_WC = (self.rng.standard_normal((4, 2, 3, r)) for r in (frame.rL, frame.rR))
        at_left, at_right = (np.where(mask, 1.0, 1e3) for mask in (masks.frame_left_mask[0], masks.frame_right_mask[-1]))      # junk where not real
        for name, left, right, size in [('left', 'open', b_WC, at_left), ('right', a_WC, 'open', at_right),
                                        ('both', 'open', 'open', at_left[..., :, None] * at_right[..., None, :])]:
            legs = dict(incoming_left=left, incoming_right=right)
            for order, summed in product([(), (1,)], (True, False)):
                with self.subTest(name, order=order, sum_over_samples=summed):
                    ww = ref.random_vectors(self.rng, frame.shape, frame.N, sizes(order) + (4,))
                    c = size * self.rng.standard_normal(sizes(order) + (4, 2) + size.shape)
                    g = ut3.tangent_apply_transpose(frame, ww, c, masks, order=order, sum_over_samples=summed, **legs)
                    assert_transpose(self.rng, 'apply', g, frame, ww, c, masks, (2,), order=order, left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A piece of a chain, given what the rest sends, has the covector of the whole there; also for each sample."""
        for name, (start, stop) in PIECES.items():
            for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
                with self.subTest(name, order=order, sum_over_samples=summed):
                    whole, piece, legs = cut_out(self.rng, 'apply', start, stop, order)
                    g = ut3.tangent_apply_transpose(*piece, order=order, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'apply', g, piece, whole, start, stop, order, summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        frame, masks = random_frame(self.rng)
        ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, (4,)), self.rng.standard_normal(4)
        for side, r in [('left', frame.rL), ('right', frame.rR)]:
            with self.subTest(side):
                g = ut3.tangent_apply_transpose(frame, ww, c, masks, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'apply', g, frame, ww, c, masks, **{side: np.zeros(r)})

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the covector on the whole supercores, within the mode sizes."""
        frame, _ = random_frame(self.rng, stack=(2,), N=8, junk=1.0)
        ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, (4,)), self.rng.standard_normal((4, 2))
        assert_transpose(self.rng, 'apply', ut3.tangent_apply_transpose(frame, ww, c, None), frame, ww, c, every_slot(frame))

    def test_refuses_what_is_not_a_frame_or_its_masks(self):
        """A point is not its frame, and the masks of a T3 are not those of a frame at it."""
        frame, masks = random_frame(self.rng)
        ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, (3,)), np.ones(3)
        point, t3_masks = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores), ref.random_t3(self.rng, frame.shape)[1]
        with self.subTest('a point'), self.assertRaisesRegex(TypeError, 'frame'):
            ut3.tangent_apply_transpose(point, ww, c, masks)
        with self.subTest('masks of a T3'), self.assertRaisesRegex(TypeError, 'masks'):
            ut3.tangent_apply_transpose(frame, ww, c, t3_masks)

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the masks and the closing vectors are those of the frame and the samples."""
        frame, masks = random_frame(self.rng, stack=(2,))
        ww, c = ref.random_vectors(self.rng, frame.shape, frame.N, (3,)), np.ones((3, 2))
        jets, other_sizes = ref.random_vectors(self.rng, frame.shape, frame.N, (2, 3)), frame.shape[:-1] + (frame.shape[-1] - 1,)
        for name, its_ww, its_c, options, error, named in [
            ('c without samples',           ww,   c[0],                 {},                         ValueError, r'\bc\b'),
            ('c of fewer samples',          ww,   c[:2],                {},                         ValueError, r'\bc\b'),
            ('c without the stack C',        ww,   c[:, 0],              {},                         ValueError, r'\bc\b'),
            ('c of another stack',          ww,   c[:, :1],             {},                         ValueError, r'\bc\b'),
            ('c without jets',              jets, c,                    dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c of another order',          jets, np.ones((3, 3, 2)),   dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c without the open leg',      ww,   c,                    dict(incoming_left='open'), ValueError, r'\bc\b'),
            ('order not a tuple',           jets, np.ones((2, 3, 2)),   dict(order=1),              TypeError,  '^tangent_apply_transpose: order'),
            ('jets with no slots',          ut3.PackedVectors(np.ones((frame.d, 0, 3, frame.N)), frame.shape), np.ones((2, 3, 2)), dict(order=(1,)), ValueError, '^tangent_apply_transpose: ww'),
            ('vectors of other mode sizes', ut3.PackedVectors(ww.array, other_sizes), c, {},        ValueError, 'ww'),
            ('vectors of another width',    ref.random_vectors(self.rng, frame.shape, frame.N + 1, (3,)), c, {}, ValueError, 'ww'),
            ('vectors not packed',          list(ww.unpack()), c,       {},                         TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3.tangent_apply_transpose(frame, its_ww, its_c, masks, **options)
        for name, (its_masks, options, named) in misfits(self.rng, frame, masks).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, named):
                ut3.tangent_apply_transpose(frame, ww, c, its_masks, **options)


class TestTangentProbeTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """J^T c, summed over the samples and the modes, for each element of K + C."""
        for name, (options, W, K) in INPUTS.items():
            with self.subTest(name):
                frame, masks = random_frame(self.rng, **options)
                ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, lead) for lead in (W, W + K + frame.stack_shape))
                assert_transpose(self.rng, 'probe', ut3.tangent_probe_transpose(frame, ww, c, masks), frame, ww, c, masks, K)

    def test_jets(self):
        """c has a vector for each Taylor coefficient up to the order in each variable, F + W + K + C + (N_i,)."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                frame, masks = random_frame(self.rng, stack=C)
                ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, lead) for lead in (F_in + W, sizes(order) + W + K + C))
                g = ut3.tangent_probe_transpose(frame, ww, c, masks, order=order)
                assert_transpose(self.rng, 'probe', g, frame, ww, c, masks, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W, order in [((4, 2), ()), ((4,), (1, 2)), ((), ())]:
            with self.subTest(W=W, order=order):
                frame, masks = random_frame(self.rng, stack=(2,))
                ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, sizes(order) + lead) for lead in (W, W + (3, 2)))
                g = ut3.tangent_probe_transpose(frame, ww, c, masks, order=order, sum_over_samples=False)
                assert_transpose(self.rng, 'probe', g, frame, ww, c, masks, (3,), order=order, sum_over_samples=False)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and element of C; with jets it is the same at every s. Also for each
        sample."""
        for case, (shape, C, W, K, order) in CLOSED.items():
            frame, masks = random_frame(self.rng, shape, C)
            ww, c = (ref.random_vectors(self.rng, shape, frame.N, sizes(order) + lead) for lead in (W, W + K + C))
            a, a_WC = (self.rng.standard_normal(stack + (frame.rL,)) for stack in ((), W + C))
            b, b_WC = (self.rng.standard_normal(stack + (frame.rR,)) for stack in ((), W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', b), ('a vector for each', a_WC, b_WC)]:
                for summed in (True, False):
                    with self.subTest(case, closed_with=name, sum_over_samples=summed):
                        g = ut3.tangent_probe_transpose(frame, ww, c, masks, order=order, sum_over_samples=summed,
                                                        incoming_left=left, incoming_right=right)
                        assert_transpose(self.rng, 'probe', g, frame, ww, c, masks, K, order=order, left=left, right=right, sum_over_samples=summed)

    def test_open_left_leg(self):
        """An open left leg is an axis of c before the mode, and is summed over its real slots; also for each sample."""
        frame, masks = random_frame(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), 3))
        b_WC = self.rng.standard_normal((4, 2, 3, frame.rR))
        legs = dict(incoming_left='open', incoming_right=b_WC)
        for order, summed in product([(), (1,)], (True, False)):
            with self.subTest(order=order, sum_over_samples=summed):
                ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, sizes(order) + lead) for lead in ((4,), (4, 2, 2, 3, frame.rL)))
                c = ut3.PackedVectors(np.where(masks.frame_left_mask[0], 1.0, 1e3)[..., None] * c.array, frame.shape)      # junk where not real
                g = ut3.tangent_probe_transpose(frame, ww, c, masks, order=order, sum_over_samples=summed, **legs)
                assert_transpose(self.rng, 'probe', g, frame, ww, c, masks, (2,), order=order, left='open', right=b_WC, sum_over_samples=summed)

    def test_refuses_an_open_right_leg(self):
        """A limitation: a PackedVectors has its mode axis last, and an open right leg would come after it."""
        frame, masks = random_frame(self.rng)
        ww = ref.random_vectors(self.rng, frame.shape, frame.N, (3,))
        with self.assertRaisesRegex(TypeError, 'incoming_right'):
            ut3.tangent_probe_transpose(frame, ww, ww, masks, incoming_right='open')

    def test_messages(self):
        """A piece of a chain, given what the rest sends, has the covector of the whole there; also for each sample."""
        for name, (start, stop) in PIECES.items():
            for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
                with self.subTest(name, order=order, sum_over_samples=summed):
                    whole, piece, legs = cut_out(self.rng, 'probe', start, stop, order)
                    g = ut3.tangent_probe_transpose(*piece, order=order, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'probe', g, piece, whole, start, stop, order, summed)

    def test_message_beside_an_open_leg(self):
        """The left leg of the whole is open, and the piece at that end is sent a tilde part with an axis for its slots: it has the covector of the whole
        there; also for each sample."""
        for order, summed in [((), True), ((2,), False)]:
            with self.subTest(order=order, sum_over_samples=summed):
                whole, piece, legs = cut_out(self.rng, 'probe', 0, 2, order, open_left=True)
                g = ut3.tangent_probe_transpose(*piece, order=order, sum_over_samples=summed, **legs)
                assert_part_of_the_whole(self.rng, 'probe', g, piece, whole, 0, 2, order, summed)

    def test_message_without_some_parts(self):
        """A part that a message does not have is zero: without a tilde part it is a closing vector, and without any the leg is closed with zero."""
        frame, masks = random_frame(self.rng, stack=(2,))
        ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, lead) for lead in ((4,), (4, 3, 2)))
        for side, r in [('left', frame.rL), ('right', frame.rR)]:
            a_WC = self.rng.standard_normal((4, 2, r))
            for name, message, vector in [('no tilde', BoundaryMessage(a_WC), a_WC), ('empty', BoundaryMessage(), np.zeros(r))]:
                with self.subTest(name, side=side):
                    g = ut3.tangent_probe_transpose(frame, ww, c, masks, **{'incoming_' + side: message})
                    assert_transpose(self.rng, 'probe', g, frame, ww, c, masks, (3,), **{side: vector})

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the covector on the whole supercores, within the mode sizes."""
        frame, _ = random_frame(self.rng, stack=(2,), N=8, junk=1.0)
        ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, lead) for lead in ((4,), (4, 2)))
        assert_transpose(self.rng, 'probe', ut3.tangent_probe_transpose(frame, ww, c, None), frame, ww, c, every_slot(frame))

    def test_refuses_what_is_not_a_frame_or_its_masks(self):
        """A point is not its frame, and the masks of a T3 are not those of a frame at it."""
        frame, masks = random_frame(self.rng)
        ww, c = (ref.random_vectors(self.rng, frame.shape, frame.N, (3,)) for _ in range(2))
        point, t3_masks = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores), ref.random_t3(self.rng, frame.shape)[1]
        with self.subTest('a point'), self.assertRaisesRegex(TypeError, 'frame'):
            ut3.tangent_probe_transpose(point, ww, c, masks)
        with self.subTest('masks of a T3'), self.assertRaisesRegex(TypeError, 'masks'):
            ut3.tangent_probe_transpose(frame, ww, c, t3_masks)

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the masks and the closing vectors are those of the frame and the samples."""
        frame, masks = random_frame(self.rng, stack=(2,))
        ww, jets, c, c_jets = (ref.random_vectors(self.rng, frame.shape, frame.N, lead) for lead in ((3,), (2, 3), (3, 2), (2, 3, 2)))
        other_sizes = frame.shape[:-1] + (frame.shape[-1] - 1,)
        no_samples, fewer, no_stack, other_stack = (ut3.PackedVectors(array, frame.shape) for array in
                                                    (c.array[:, 0], c.array[:, :2], c.array[:, :, 0], c.array[:, :, :1]))
        for name, its_ww, its_c, options, error, named in [
            ('c without samples',           ww,   no_samples,                 {},                         ValueError, r'\bc\b'),
            ('c of fewer samples',          ww,   fewer,                      {},                         ValueError, r'\bc\b'),
            ('c without the stack C',        ww,   no_stack,                   {},                         ValueError, r'\bc\b'),
            ('c of another stack',          ww,   other_stack,                {},                         ValueError, r'\bc\b'),
            ('c without jets',              jets, c,                          dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c without the open leg',      ww,   c,                          dict(incoming_left='open'), ValueError, r'\bc\b'),
            ('c of other mode sizes',       ww,   ut3.PackedVectors(c.array, other_sizes), {},            ValueError, r'\bc\b'),
            ('c of another width',          ww,   ref.random_vectors(self.rng, frame.shape, frame.N + 1, (3, 2)), {}, ValueError, r'\bc\b'),
            ('c not packed',                ww,   list(c.unpack()),           {},                         TypeError,  r'\bc\b'),
            ('order not a tuple',           jets, c_jets,                     dict(order=1),              TypeError,  '^tangent_probe_transpose: order'),
            ('jets with no slots',          ut3.PackedVectors(np.ones((frame.d, 0, 3, frame.N)), frame.shape), c_jets, dict(order=(1,)), ValueError, '^tangent_probe_transpose: ww'),
            ('vectors of other mode sizes', ut3.PackedVectors(ww.array, other_sizes), c, {},              ValueError, 'ww'),
            ('vectors of another width',    ref.random_vectors(self.rng, frame.shape, frame.N + 1, (3,)), c, {},  ValueError, 'ww'),
            ('vectors not packed',          list(ww.unpack()), c,             {},                         TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3.tangent_probe_transpose(frame, its_ww, its_c, masks, **options)
        tilde_left, tilde_right = (BoundaryMessage(np.ones((3, 2, r)), tilde=np.ones((3, 1, r))) for r in (frame.rL, frame.rR))    # for another stack
        for name, (its_masks, options, named) in {**misfits(self.rng, frame, masks),
                                                  'left tilde part':  (masks, dict(incoming_left=tilde_left), 'incoming_left'),
                                                  'right tilde part': (masks, dict(incoming_right=tilde_right), 'incoming_right')}.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, named):
                ut3.tangent_probe_transpose(frame, ww, c, its_masks, **options)


if __name__ == '__main__':
    unittest.main()
