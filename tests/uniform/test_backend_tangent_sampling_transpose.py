# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's transposes of ``utv_entries``, ``utv_apply`` and ``utv_probe``.

These functions take a frame as its four supercores ``(D, U, L, R)`` and neither masks nor mode sizes: every slot is real, and every mode has the size
``N``.

Let ``S`` be one of the three sampling functions, and ``J v`` the values of ``S`` at the tensor of a tangent vector ``v = (V, H)`` at the frame. For
``c`` of the form of a value of ``S``, ``J^T c`` is the pair of arrays ``(gV, gH)``, shaped like ``v``, with ``<J^T c, v> = <c, J v>`` for every ``v``,
where ``<., .>`` is the sum of the products of all numbers. As in the frontend's tests, ``J v`` is that of the library's dense definitions, for one random
``v`` at each frame, which shows the claim with probability one.

``c`` can hold a stack ``K``, with a covector for each element, and the frame a stack ``C``: the result has the stack ``K + C``. With
``sum_over_samples=False`` the sum over the samples is left out, and the stack is ``W + K + C``. No frame here is orthonormal.
"""
import unittest

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.utv_sampling import utv_apply_transpose, utv_entries_transpose, utv_probe_transpose

N, rL, rR = 4, 2, 5                         # the width of every mode, and of the bonds of the left and of the right chain

INPUTS = {                                  # the number of modes, the stack C, the samples W, the stack K in c, and the widths nD and nU
    'no stack, one sample':         (3, (), (), (), 2, 3),
    'no samples':                   (3, (2,), (0,), (), 2, 3),
    'K alone, one sample':          (3, (), (), (3,), 2, 3),
    'C alone, two sample axes':     (3, (2, 3), (4, 2), (), 2, 3),
    'two axes of each':             (3, (2, 3), (4, 2), (3, 2), 2, 3),
    'one mode':                     (1, (2,), (5,), (3,), 2, 3),
    'Tucker ranks above the modes': (3, (2,), (3,), (), 5, 6),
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

LEGS = {                                    # the tests of the boundary legs: the number of modes, the stack C, W, K, and the order
    'two axes of each, jets':  (3, (2, 3), (4, 2), (2,), (1,)),
    'a stack, one sample':     (3, (2,), (), (3,), ()),
    'no stack, samples':       (3, (), (4,), (), ()),
    'one mode':                (1, (2,), (4,), (), ()),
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


def random_frame(rng, d=3, stack=(), nD=2, nU=3):
    """The four supercores ``(D, U, L, R)``."""
    return tuple(rng.standard_normal((d,) + stack + core) for core in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR)))


def random_coordinates(rng, frame):
    """``(V, H)``, of shapes ``(d,) + C + (nU, N)`` and ``(d,) + C + (rL, nD, rR)``: one tangent vector at each frame."""
    D, U, _, _ = frame
    return rng.standard_normal(D.shape[:-2] + (U.shape[-2], N)), rng.standard_normal(D.shape[:-2] + (rL, D.shape[-2], rR))


# --------------------------------------------------------------------------------------------------
# <J^T c, v> and <c, J v>
# --------------------------------------------------------------------------------------------------
def dense_arguments(kind, frame, sample, p, order=(), left='ones', right='ones'):
    """What the dense definitions take for element ``p`` of the stack ``C``: the arguments, and the options. They have no stack."""
    def closing(vector):                                                        # a word, one vector for all, or W + C + (r,)
        return vector if isinstance(vector, str) or vector.ndim == 1 else vector[(...,) + p + (slice(None),)]

    cores = tuple(list(S[(slice(None),) + p]) for S in frame)
    return (kind, cores, list(sample)), dict(order=order, incoming_left=closing(left), incoming_right=closing(right))


def pair_with_derivative(kind, frame, v, sample, c, K=(), order=(), left='ones', right='ones', sum_over_samples=True):
    """``<c, J v>``, ``K + C``, or without the sum over the samples ``W + K + C``. ``v`` has the stack ``C``."""
    F, C = sizes(order), frame[0].shape[1:-2]
    W = sample.shape[1:] if kind == 'entries' else sample.shape[1 + len(F):-1]
    out = np.zeros((() if sum_over_samples else W) + K + C)
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, frame, sample, p, order, left, right)
        Jv = sampling_definitions.Jp(*arguments, coordinates=tuple(list(A[(slice(None),) + p]) for A in v), **options)
        for c_i, Jv_i in zip(c, Jv) if kind == 'probe' else [(c, Jv)]:
            c_i = c_i[(slice(None),) * len(F + W + K) + p]                      # F + W + K + E, with E the open legs and the mode
            Jv_i = Jv_i.reshape(F + W + (1,) * len(K) + Jv_i.shape[len(F + W):])        # the stack K is on c and not on v
            products = c_i * Jv_i                                               # F + W + K + E: all is summed but K, and W where it is kept
            kept = range(len(F + W) if sum_over_samples else len(F), len(F + W + K))
            out[(...,) + p] += products.sum(axis=tuple(axis for axis in range(products.ndim) if axis not in kept))
    return out


def assert_pairs(g, v, expected):
    """``<g, v> = expected`` for each element of the stack of ``g``, whose arrays are shaped like those of ``v``."""
    (gV, gH), (vV, vH) = g, v
    assert gV.shape == vV.shape[:1] + expected.shape + vV.shape[-2:], gV.shape
    assert gH.shape == vH.shape[:1] + expected.shape + vH.shape[-3:], gH.shape
    got = np.einsum('i...ab,i...ab->...', gV, vV) + np.einsum('i...abc,i...abc->...', gH, vH)
    assert_close(got, expected, scale=max(1.0, np.abs(expected).max(initial=0.0)))          # zero where there are no samples


def assert_transpose(rng, kind, g, frame, sample, c, K=(), **options):
    """``g`` is ``J^T c``: ``<g, v> = <c, J v>`` for a random ``v`` at each element of ``C``."""
    v = random_coordinates(rng, frame)
    assert_pairs(g, v, pair_with_derivative(kind, frame, v, sample, c, K, **options))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def cut_out(rng, kind, start, stop, order=(), open_end=False):
    """A stack of frames of four modes, a sample and a ``c`` with a stack ``K = (3,)``; the same for the piece of modes ``start`` to ``stop - 1``; and what
    the piece has at its two legs: a message from the rest of the chain or, at an end of the whole, that end's own treatment. That is ``'open'`` for
    ``entries`` and ``apply`` and, unless ``open_end``, closing vectors for ``probe``.

    ``<c, J v>``, for a ``v`` that moves the piece's cores only, depends on them through the outer sides: down cores with left cores on the left, and
    with right cores on the right. ``plain`` is a side contracted with its vectors, ``F + W + C + (rL,)`` or ``(rR,)``. For ``probe`` the values at the
    outer modes depend on ``v`` too, through their side with ``c`` in place of one of its vectors: ``tilde`` is the sum of those,
    ``F + W + K + C + (rL,)`` or ``(rR,)``. Each term of ``<c, J v>`` has ``c`` once, so none has a ``tilde`` on both sides. Where the whole has an open
    leg, so has the ``c`` of the outer modes, and ``tilde`` has an axis for it, after ``W``. The parts that the functions do not read hold junk."""
    F, W, K, C = sizes(order), (4,), (3,), (2,)
    frame = random_frame(rng, d=4, stack=C)
    sample = rng.integers(0, N, (4,) + W) if kind == 'entries' else rng.standard_normal((4,) + F + W + (N,))
    if kind == 'probe' and not open_end:                                        # left, right: how the whole chain is closed
        left, right = (rng.standard_normal(W + C + (r,)) for r in (rL, rR))
    else:
        left, right = 'open' if start == 0 else 'ones', 'open' if stop == 4 else 'ones'
    leg_left, leg_right = open_sizes(left, right)
    c = rng.standard_normal((4,) + F + W + K + C + leg_left + (N,) + leg_right if kind == 'probe' else F + W + K + C + leg_left + leg_right)

    plain = [1e3 * rng.standard_normal(F + W + C + (r,)) for r in (rL, rR)]
    legs = leg_left + leg_right if kind == 'probe' else ()                      # the open leg is at the piece's own end, so one tilde has it
    tilde = [1e3 * rng.standard_normal(F + W + legs + K + C + (r,)) for r in (rL, rR)]
    dot = [1e3 * rng.standard_normal(F + W + K + C + (r,)) for r in (rR, rL)]                       # of the other chain's width
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, frame, sample, p, order, left, right)
        if start > 0:
            plain[0][(...,) + p + (slice(None),)] = sampling_definitions.mu(*arguments, start, **options)       # what arrives from the left
        if stop < 4:
            plain[1][(...,) + p + (slice(None),)] = sampling_definitions.nu(*arguments, stop - 1, **options)    # and from the right
        for k in np.ndindex(*K) if kind == 'probe' else ():
            seed = [np.flip(c_i[(slice(None),) * len(F + W) + k + p], range(len(F))) for c_i in c]
            if start > 0:
                mu_tilde = sampling_definitions.mu_tilde(*arguments, start, w_tilde=seed, **options)            # F + W + (rL,) + (rR,), rR if open
                tilde[0][(...,) + k + p + (slice(None),)] = np.moveaxis(mu_tilde, -1, -2) if leg_right else mu_tilde
            if stop < 4:
                tilde[1][(...,) + k + p + (slice(None),)] = sampling_definitions.nu_tilde(*arguments, stop - 1, w_tilde=seed, **options)

    piece = tuple(S[start:stop] for S in frame), sample[start:stop], c[start:stop] if kind == 'probe' else c
    legs = dict(incoming_left=left if start == 0 else BoundaryMessage(plain[0], dot=dot[0], tilde=tilde[0]),
                incoming_right=right if stop == 4 else BoundaryMessage(plain[1], dot=dot[1], tilde=tilde[1]))
    return (frame, sample, c, dict(left=left, right=right)), piece, legs


def assert_part_of_the_whole(rng, kind, g, whole, start, stop, order=(), sum_over_samples=True):
    """``g`` is the part of ``J^T c`` of the whole chain at the modes of the piece: ``<g, v> = <c, J v>`` where ``v`` is zero at the other modes."""
    frame, sample, c, closed = whole
    v = random_coordinates(rng, frame)
    for A in v:
        A[:start], A[stop:] = 0.0, 0.0
    expected = pair_with_derivative(kind, frame, v, sample, c, (3,), order, sum_over_samples=sum_over_samples, **closed)
    assert_pairs(g, tuple(A[start:stop] for A in v), expected)


def misfits(frame):
    """Superframe and closing vectors that do not fit, for a ``frame`` of three modes with the stack ``(2,)`` and samples ``(3,)``, each wrong in one
    respect: the superframe, the options, the error and the name of the argument that is refused."""
    D, U, L, R = frame
    message_left, message_right = (BoundaryMessage(np.ones((1, 2, r))) for r in (rL, rR))          # for one sample
    return {
        'U of another number of modes': ((D, U[:2], L, R), {}, ValueError, 'up_tt_supercore'),
        'L of another number of modes': ((D, U, L[:2], R), {}, ValueError, 'left_tt_supercore'),
        'R of another number of modes': ((D, U, L, R[:2]), {}, ValueError, 'right_tt_supercore'),
        'U of another stack':           ((D, U[:, :1], L, R), {}, ValueError, 'up_tt_supercore'),
        'L of another stack':           ((D, U, L[:, :1], R), {}, ValueError, 'left_tt_supercore'),
        'R of another stack':           ((D, U, L, R[:, :1]), {}, ValueError, 'right_tt_supercore'),
        'L of another nD':              ((D, U, L[..., :1, :], R), {}, ValueError, 'left_tt_supercore'),
        'R of another nD':              ((D, U, L, R[..., :1, :]), {}, ValueError, 'right_tt_supercore'),
        'L of another rL':              ((D, U, L[..., :1, :, :1], R), {}, ValueError, 'left_tt_supercore'),
        'R of another rR':              ((D, U, L, R[..., :1, :, :1]), {}, ValueError, 'right_tt_supercore'),
        'a ragged frame':               (tuple(list(S) for S in frame), {}, TypeError, 'down_tucker_supercore'),
        'left vector of width rR':      (frame, dict(incoming_left=np.ones(rR)), ValueError, 'incoming_left'),
        'right vector of width rL':     (frame, dict(incoming_right=np.ones(rL)), ValueError, 'incoming_right'),
        'left vectors without W':       (frame, dict(incoming_left=np.ones((2, rL))), ValueError, 'incoming_left'),
        'right vectors without C':      (frame, dict(incoming_right=np.ones((3, rR))), ValueError, 'incoming_right'),
        'left message of one sample':   (frame, dict(incoming_left=message_left), ValueError, 'incoming_left'),
        'right message of one sample':  (frame, dict(incoming_right=message_right), ValueError, 'incoming_right'),
    }


def closings(rng, W, C):
    """The ways to treat the two legs: closed with one vector, or with one for each sample and element of ``C``, or open."""
    a, a_WC = (rng.standard_normal(stack + (rL,)) for stack in ((), W + C))
    b, b_WC = (rng.standard_normal(stack + (rR,)) for stack in ((), W + C))
    return [('left vector', a, 'ones'), ('right vector', 'ones', b), ('a vector for each', a_WC, b_WC),
            ('left open', 'open', b_WC), ('right open', a_WC, 'open'), ('both open', 'open', 'open')]


def open_sizes(left, right):
    """The sizes of the open legs, as two tuples: ``(rL,)`` and ``(rR,)``, or ``()`` for a leg that is closed."""
    return tuple((r,) if isinstance(leg, str) and leg == 'open' else () for leg, r in ((left, rL), (right, rR)))


# --------------------------------------------------------------------------------------------------
# The tests
# --------------------------------------------------------------------------------------------------
class TestUtvEntriesTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (d, C, W, K, nD, nU) in INPUTS.items():
            with self.subTest(name):
                frame, index = random_frame(self.rng, d, C, nD, nU), self.rng.integers(0, N, (d,) + W)
                c = self.rng.standard_normal(W + K + C)
                assert_transpose(self.rng, 'entries', utv_entries_transpose(frame, index, c), frame, index, c, K)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W in [(4, 2), ()]:
            with self.subTest(W=W):
                frame, index = random_frame(self.rng, stack=(2,)), self.rng.integers(0, N, (3,) + W)
                c = self.rng.standard_normal(W + (3, 2))
                g = utv_entries_transpose(frame, index, c, sum_over_samples=False)
                assert_transpose(self.rng, 'entries', g, frame, index, c, (3,), sum_over_samples=False)

    def test_negative_coordinates_count_from_the_width(self):
        """Coordinate i - N is coordinate i."""
        frame, index, c = random_frame(self.rng), self.rng.integers(0, N, (3, 5)), self.rng.standard_normal(5)
        assert_transpose(self.rng, 'entries', utv_entries_transpose(frame, index - N, c), frame, index, c)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and element of C, or is an axis at the end of c, the left one first.
        Also for each sample."""
        for case, (d, C, W, K, _) in LEGS.items():
            frame, index = random_frame(self.rng, d, C), self.rng.integers(0, N, (d,) + W)
            for name, left, right in closings(self.rng, W, C):
                with self.subTest(case, legs=name):
                    leg_left, leg_right = open_sizes(left, right)
                    c = self.rng.standard_normal(W + K + C + leg_left + leg_right)
                    for summed in (True, False):
                        g = utv_entries_transpose(frame, index, c, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        assert_transpose(self.rng, 'entries', g, frame, index, c, K, left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A piece of a chain, given what the rest sends, has the covector of the whole there; also for each sample."""
        for name, (start, stop) in PIECES.items():
            whole, piece, legs = cut_out(self.rng, 'entries', start, stop)
            for summed in (True, False):
                with self.subTest(name, sum_over_samples=summed):
                    g = utv_entries_transpose(*piece, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'entries', g, whole, start, stop, sum_over_samples=summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        frame, index, c = random_frame(self.rng), self.rng.integers(0, N, (3, 4)), self.rng.standard_normal(4)
        for side, r in [('left', rL), ('right', rR)]:
            with self.subTest(side):
                g = utv_entries_transpose(frame, index, c, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'entries', g, frame, index, c, **{side: np.zeros(r)})

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the index, the frame and the closing vectors fit each other."""
        frame = random_frame(self.rng, stack=(2,))
        index, c = np.zeros((3, 3), dtype=int), np.ones((3, 2))
        for name, wrong, options in [
            ('c without samples',           c[0],               {}),
            ('c of fewer samples',          c[:2],              {}),
            ('c without the stack C',       c[:, 0],            {}),
            ('c of another stack',          c[:, :1],           {}),
            ('c without the open leg',      c,                  dict(incoming_left='open')),
        ]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\bc\b'):
                utv_entries_transpose(frame, index, wrong, **options)
        for name, wrong, error in [('one row for all modes', index[:1], ValueError), ('real numbers', index.astype(float), ValueError),
                                   ('booleans', index.astype(bool), ValueError), ('a tuple of arrays', tuple(index), TypeError),
                                   ('beyond the width', index + N, IndexError), ('below minus the width', index - N - 1, IndexError)]:
            with self.subTest('index', given=name), self.assertRaisesRegex(error, 'index'):
                utv_entries_transpose(frame, wrong, c)
        for name, (its_frame, options, error, named) in misfits(frame).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                utv_entries_transpose(its_frame, index, c, **options)


class TestUtvApplyTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (d, C, W, K, nD, nU) in INPUTS.items():
            with self.subTest(name):
                frame, ww = random_frame(self.rng, d, C, nD, nU), self.rng.standard_normal((d,) + W + (N,))
                c = self.rng.standard_normal(W + K + C)
                assert_transpose(self.rng, 'apply', utv_apply_transpose(frame, ww, c), frame, ww, c, K)

    def test_jets(self):
        """c has a number for each Taylor coefficient up to the order in each variable, F + W + K + C."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                frame, ww = random_frame(self.rng, stack=C), self.rng.standard_normal((3,) + F_in + W + (N,))
                c = self.rng.standard_normal(sizes(order) + W + K + C)
                assert_transpose(self.rng, 'apply', utv_apply_transpose(frame, ww, c, order), frame, ww, c, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W, order in [((4, 2), ()), ((4,), (1, 2)), ((), ())]:
            with self.subTest(W=W, order=order):
                frame, ww = random_frame(self.rng, stack=(2,)), self.rng.standard_normal((3,) + sizes(order) + W + (N,))
                c = self.rng.standard_normal(sizes(order) + W + (3, 2))
                g = utv_apply_transpose(frame, ww, c, order, sum_over_samples=False)
                assert_transpose(self.rng, 'apply', g, frame, ww, c, (3,), order=order, sum_over_samples=False)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and element of C, or is an axis at the end of c, the left one first.
        Also for each sample."""
        for case, (d, C, W, K, order) in LEGS.items():
            frame, ww = random_frame(self.rng, d, C), self.rng.standard_normal((d,) + sizes(order) + W + (N,))
            for name, left, right in closings(self.rng, W, C):
                with self.subTest(case, legs=name):
                    leg_left, leg_right = open_sizes(left, right)
                    c = self.rng.standard_normal(sizes(order) + W + K + C + leg_left + leg_right)
                    for summed in (True, False):
                        g = utv_apply_transpose(frame, ww, c, order, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        assert_transpose(self.rng, 'apply', g, frame, ww, c, K, order=order, left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A piece of a chain, given what the rest sends, has the covector of the whole there; also for each sample."""
        for name, (start, stop) in PIECES.items():
            for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
                with self.subTest(name, order=order, sum_over_samples=summed):
                    whole, piece, legs = cut_out(self.rng, 'apply', start, stop, order)
                    g = utv_apply_transpose(*piece, order, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'apply', g, whole, start, stop, order, summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        frame, ww, c = random_frame(self.rng), self.rng.standard_normal((3, 4, N)), self.rng.standard_normal(4)
        for side, r in [('left', rL), ('right', rR)]:
            with self.subTest(side):
                g = utv_apply_transpose(frame, ww, c, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'apply', g, frame, ww, c, **{side: np.zeros(r)})

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the frame and the closing vectors fit each other."""
        frame = random_frame(self.rng, stack=(2,))
        ww, jets, c = np.ones((3, 3, N)), np.ones((3, 2, 3, N)), np.ones((3, 2))
        for name, its_ww, its_c, options, error, named in [
            ('c without samples',           ww,          c[0],               {},                         ValueError, r'\bc\b'),
            ('c of fewer samples',          ww,          c[:2],              {},                         ValueError, r'\bc\b'),
            ('c without the stack C',       ww,          c[:, 0],            {},                         ValueError, r'\bc\b'),
            ('c of another stack',          ww,          c[:, :1],           {},                         ValueError, r'\bc\b'),
            ('c without jets',              jets,        c,                  dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c of another order',          jets,        np.ones((3, 3, 2)), dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c without the open leg',      ww,          c,                  dict(incoming_left='open'), ValueError, r'\bc\b'),
            ('order not a tuple',           jets,        np.ones((2, 3, 2)), dict(order=1),              TypeError,  'order'),
            ('vectors for other modes',     ww[:2],      c,                  {},                         ValueError, 'ww'),
            ('vectors of another width',    ww[..., :3], c,                  {},                         ValueError, 'ww'),
            ('vectors not packed',          list(ww),    c,                  {},                         TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                utv_apply_transpose(frame, its_ww, its_c, **options)
        for name, (its_frame, options, error, named) in misfits(frame).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                utv_apply_transpose(its_frame, ww, c, **options)


class TestUtvProbeTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """J^T c, summed over the samples and the modes, for each element of K + C."""
        for name, (d, C, W, K, nD, nU) in INPUTS.items():
            with self.subTest(name):
                frame, ww = random_frame(self.rng, d, C, nD, nU), self.rng.standard_normal((d,) + W + (N,))
                c = self.rng.standard_normal((d,) + W + K + C + (N,))
                assert_transpose(self.rng, 'probe', utv_probe_transpose(frame, ww, c), frame, ww, c, K)

    def test_jets(self):
        """c has a vector for each Taylor coefficient up to the order in each variable, (d,) + F + W + K + C + (N,)."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                frame, ww = random_frame(self.rng, stack=C), self.rng.standard_normal((3,) + F_in + W + (N,))
                c = self.rng.standard_normal((3,) + sizes(order) + W + K + C + (N,))
                assert_transpose(self.rng, 'probe', utv_probe_transpose(frame, ww, c, order), frame, ww, c, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W, order in [((4, 2), ()), ((4,), (1, 2)), ((), ())]:
            with self.subTest(W=W, order=order):
                frame, ww = random_frame(self.rng, stack=(2,)), self.rng.standard_normal((3,) + sizes(order) + W + (N,))
                c = self.rng.standard_normal((3,) + sizes(order) + W + (3, 2, N))
                g = utv_probe_transpose(frame, ww, c, order, sum_over_samples=False)
                assert_transpose(self.rng, 'probe', g, frame, ww, c, (3,), order=order, sum_over_samples=False)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and element of C, or is an axis of c: the left one before the mode, the
        right one after it. Also for each sample."""
        for case, (d, C, W, K, order) in LEGS.items():
            frame, ww = random_frame(self.rng, d, C), self.rng.standard_normal((d,) + sizes(order) + W + (N,))
            for name, left, right in closings(self.rng, W, C):
                with self.subTest(case, legs=name):
                    leg_left, leg_right = open_sizes(left, right)
                    c = self.rng.standard_normal((d,) + sizes(order) + W + K + C + leg_left + (N,) + leg_right)
                    for summed in (True, False):
                        g = utv_probe_transpose(frame, ww, c, order, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        assert_transpose(self.rng, 'probe', g, frame, ww, c, K, order=order, left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A piece of a chain, given what the rest sends, has the covector of the whole there; also for each sample."""
        for name, (start, stop) in PIECES.items():
            for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
                with self.subTest(name, order=order, sum_over_samples=summed):
                    whole, piece, legs = cut_out(self.rng, 'probe', start, stop, order)
                    g = utv_probe_transpose(*piece, order, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'probe', g, whole, start, stop, order, summed)

    def test_message_beside_an_open_leg(self):
        """The whole has an open leg, and the piece at that end is sent a tilde part with an axis for its slots: it has the covector of the whole
        there; also for each sample."""
        for name in ('the left end', 'the right end'):
            for order, summed in [((), True), ((2,), False)]:
                with self.subTest(name, order=order, sum_over_samples=summed):
                    whole, piece, legs = cut_out(self.rng, 'probe', *PIECES[name], order, open_end=True)
                    g = utv_probe_transpose(*piece, order, sum_over_samples=summed, **legs)
                    assert_part_of_the_whole(self.rng, 'probe', g, whole, *PIECES[name], order, summed)

    def test_message_without_some_parts(self):
        """A part that a message does not have is zero: without a tilde part it is a closing vector, and without any the leg is closed with zero."""
        frame, ww = random_frame(self.rng, stack=(2,)), self.rng.standard_normal((3, 4, N))
        c = self.rng.standard_normal((3, 4, 3, 2, N))
        for side, r in [('left', rL), ('right', rR)]:
            a_WC = self.rng.standard_normal((4, 2, r))
            for name, message, vector in [('no tilde', BoundaryMessage(a_WC), a_WC), ('empty', BoundaryMessage(), np.zeros(r))]:
                with self.subTest(name, side=side):
                    g = utv_probe_transpose(frame, ww, c, **{'incoming_' + side: message})
                    assert_transpose(self.rng, 'probe', g, frame, ww, c, (3,), **{side: vector})

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the frame and the closing vectors fit each other."""
        frame = random_frame(self.rng, stack=(2,))
        ww, jets, c = np.ones((3, 3, N)), np.ones((3, 2, 3, N)), np.ones((3, 3, 2, N))
        for name, its_ww, its_c, options, error, named in [
            ('c for other modes',          ww,          c[:2],                 {},                          ValueError, r'\bc\b'),
            ('c without samples',          ww,          c[:, 0],               {},                          ValueError, r'\bc\b'),
            ('c of fewer samples',         ww,          c[:, :2],              {},                          ValueError, r'\bc\b'),
            ('c without the stack C',      ww,          c[:, :, 0],            {},                          ValueError, r'\bc\b'),
            ('c of another stack',         ww,          c[:, :, :1],           {},                          ValueError, r'\bc\b'),
            ('c of another width',         ww,          c[..., :3],            {},                          ValueError, r'\bc\b'),
            ('c without jets',             jets,        c,                     dict(order=(1,)),            ValueError, r'\bc\b'),
            ('c without the open leg',     ww,          c,                     dict(incoming_right='open'), ValueError, r'\bc\b'),
            ('c not packed',               ww,          list(c),               {},                          TypeError,  r'\bc\b'),
            ('order not a tuple',          jets,        np.ones((3, 2, 3, 2, N)), dict(order=1),            TypeError,  'order'),
            ('vectors for other modes',    ww[:2],      c,                     {},                          ValueError, 'ww'),
            ('vectors of another width',   ww[..., :3], c,                     {},                          ValueError, 'ww'),
            ('vectors not packed',         list(ww),    c,                     {},                          TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                utv_probe_transpose(frame, its_ww, its_c, **options)
        tilde_left, tilde_right = (BoundaryMessage(np.ones((3, 2, r)), tilde=np.ones((3, 1, r))) for r in (rL, rR))     # for another stack
        tilde_parts = {'left tilde part':  (frame, dict(incoming_left=tilde_left), ValueError, 'incoming_left'),
                       'right tilde part': (frame, dict(incoming_right=tilde_right), ValueError, 'incoming_right')}
        for name, (its_frame, options, error, named) in {**misfits(frame), **tilde_parts}.items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                utv_probe_transpose(its_frame, ww, c, **options)


if __name__ == '__main__':
    unittest.main()
