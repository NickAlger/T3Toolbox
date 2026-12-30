# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's sampling of the tensor of a tangent vector: ``utv_entries``, ``utv_apply``, ``utv_probe``.

These functions take a frame ``(D, U, L, R)`` and coordinates ``(V, H)`` at it as bare supercores, and neither masks nor mode sizes: every slot is real,
and every mode has the size ``N``. Let ``S(T)`` be the entries of a tensor ``T`` at some multi-indices, or ``T`` contracted with a vector in every mode
(``apply``), or in every mode but one (``probe``). The value is ``S`` of the tensor of the vector, the sum of the ``2 d`` chains that have a coordinate at
one mode, ``L`` cores before it and ``R`` cores after it. This holds for each sample (stack ``W``), each vector at a frame (``K``) and each frame (``C``),
and for each Taylor coefficient where the vectors of the sample are polynomials. The frame need not be orthonormal.

What closes a boundary leg can move as well: a ``BoundaryMessage`` has a ``plain`` part and its derivative ``dot``. Cut the chain into pieces ``X``, ``M``,
``Y``, matrices over the two cut bonds, and let a subscript say which cores a piece is made of. The tensor of the vector is then

    X' M_R Y_R + X_L M' Y_R + X_L M_L Y'

where ``X'`` is the tensor of the piece of the vector: its left leg is a bond of the left chain, and its right leg one of the right chain. So the middle
piece is given ``(X_L, X')`` and ``(Y_R, Y')``, and the two parts of one message stand on legs of different sizes.

The expected values are those of the library's dense definitions.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.utv_sampling import utv_apply, utv_entries, utv_probe

N, nD, nU, rL, rR = 4, 3, 2, 5, 6           # the size of every mode, and of the four kinds of edges

INPUTS = {                                  # the number of modes, and the stacks C of the frames, K of the vectors and W of the samples
    'no stack, one sample':         (3, (), (), ()),
    'vectors at one frame':         (3, (), (3,), (4,)),
    'one vector at each frame':     (3, (2, 3), (), (4,)),
    'two axes of each':             (3, (2, 4), (3, 2), (2, 3)),
    'no samples':                   (3, (2,), (3,), (0,)),
    'one mode':                     (1, (2,), (3,), (4,)),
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

LEGS = {                                    # the tests of the boundary legs: the number of modes, and the stacks C, K and W
    'two axes of each':       (3, (2, 4), (3, 2), (2, 3)),
    'one sample':             (3, (2,), (3,), ()),
    'one frame, one vector':  (3, (), (), (4,)),
    'one mode':               (1, (2,), (3,), (4,)),
}

CUTS = {                                    # a chain to cut after its first and before its last mode: the number of modes, the order, `still`
    'two modes between':                 (4, (), False),
    'one mode between, jets':            (3, (2,), False),
    'two modes between, two variables':  (4, (1, 1), False),
    'jets, and the ends do not move':    (4, (2,), True),
}


def random_frame(rng, d=3, C=()):
    """``(D, U, L, R)``, not orthonormal."""
    return tuple(rng.standard_normal((d,) + C + core) for core in [(nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR)])


def random_coordinates(rng, d=3, stack=()):
    """``(V, H)``, with ``stack = K + C``."""
    return tuple(rng.standard_normal((d,) + stack + core) for core in [(nU, N), (rL, nD, rR)])


def ways_to_close(rng, W, C):
    """What closes the left and the right leg: one vector for all, or one for each sample and frame; or the leg is open."""
    a, b, a_WC, b_WC = (rng.standard_normal(shape) for shape in [(rL,), (rR,), W + C + (rL,), W + C + (rR,)])
    return {'left vector': (a, 'ones'), 'right vector': ('ones', b), 'a vector for each': (a_WC, b_WC),
            'left open': ('open', b_WC), 'right open': (a_WC, 'open'), 'both open': ('open', 'open')}


# --------------------------------------------------------------------------------------------------
# The definitions, at place s of the stack K + C. One array, with the modes of a probe on its first axis
# --------------------------------------------------------------------------------------------------
def at(boundary, c):
    """What closes a leg of the frame ``c``: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)]


def derivative(kind, frame, coordinates, sample, s=(), order=(), left='ones', right='ones'):
    """``S`` of the tensor of the vector at place ``s = k + c``."""
    c = s[coordinates[0].ndim - frame[0].ndim:]
    return np.asarray(sampling_definitions.Jp(kind, tuple(list(A[(slice(None),) + c]) for A in frame), list(sample), order=order,
                                              coordinates=tuple(list(A[(slice(None),) + s]) for A in coordinates),
                                              incoming_left=at(left, c), incoming_right=at(right, c)))


def of_chain(which, kind, frame, sample, c=(), order=(), left='ones', right='ones'):
    """``S`` of the frame's ``'left'`` or ``'right'`` chain: the T3 with Tucker cores ``D`` and TT cores ``L``, or ``R``. Both its legs are bonds of that
    chain."""
    D, _, L, R = (list(A[(slice(None),) + c]) for A in frame)
    G = L if which == 'left' else R
    return np.asarray(sampling_definitions.z(kind, (D, G, G, G), list(sample), order=order, centers=(D, G),
                                             incoming_left=at(left, c), incoming_right=at(right, c)))


def cut_in_three(rng, kind, d, order=(), still=False):
    """A vector of ``d`` modes, and its modes but the first and the last, each as arguments ``(frame, coordinates, sample)``; and the messages of those
    two: over the cut bond the values ``(X_L, X')`` and ``(Y_R, Y')`` of ``S``, for each Taylor coefficient. ``still``: the coordinates of the first and
    the last mode are zero, and these send no ``dot`` part."""
    K, C, W, F = (2,), (3,), (4,), tuple(n + 1 for n in order)
    frame, coordinates = random_frame(rng, d, C), random_coordinates(rng, d, K + C)
    sample = rng.integers(0, N, (d,) + W) if kind == 'entries' else rng.standard_normal((d,) + F + W + (N,))
    if still:
        for A in coordinates:
            A[[0, -1]] = 0.0

    def modes(i, j):
        return tuple(A[i:j] for A in frame), tuple(A[i:j] for A in coordinates), sample[i:j]

    def message(piece, which, r_plain, r_dot, **open_leg):
        its_frame, its_coordinates, its_sample = piece
        contracted = 'entries' if kind == 'entries' else 'apply'                        # also for a probe of the modes between
        plain, dot = np.zeros(F + W + C + (r_plain,)), np.zeros(F + W + K + C + (r_dot,))
        for k, c in np.ndindex(*K, *C):
            plain[..., c, :] = of_chain(which, contracted, its_frame, its_sample, (c,), order, **open_leg)
            dot[..., k, c, :] = derivative(contracted, its_frame, its_coordinates, its_sample, (k, c), order, **open_leg)
        return BoundaryMessage(plain) if still else BoundaryMessage(plain, dot=dot)

    return ((frame, coordinates, sample), modes(1, d - 1), message(modes(0, 1), 'left', rL, rR, right='open'),
            message(modes(d - 1, d), 'right', rR, rL, left='open'))


def misfits(frame, coordinates):
    """Arguments that do not fit a frame with ``C = (2,)``, coordinates with ``K = (3,)`` and samples ``W = (4,)``, each wrong in one respect: what
    replaces the good argument, and the error and the name it is refused with. Where two arguments, or two parts of one, disagree, either may be named."""
    (D, U, L, R), (V, H) = frame, coordinates
    store = '(down|up|left|right)_(tucker|tt)_supercore'
    out = {
        'a ragged frame':               (dict(frame=tuple(list(A) for A in frame)), TypeError, store),
        'a frame of two lengths':       (dict(frame=(D, U, L, R[:2])), ValueError, store),
        'a frame of two stacks':        (dict(frame=(D, U, L, R[:, 0])), ValueError, store),
        'D of another nD':              (dict(frame=(D[..., 1:, :], U, L, R)), ValueError, store),
        'U of another nU':              (dict(frame=(D, U[..., 1:, :], L, R)), ValueError, '(up_tt_supercore|V)'),
        'L of another rL':              (dict(frame=(D, U, L[..., 1:, :, 1:], R)), ValueError, store),
        'R of another rR':              (dict(frame=(D, U, L, R[..., 1:, :, 1:])), ValueError, store),
        'ragged coordinates':           (dict(coordinates=(list(V), list(H))), TypeError, '[VH]'),
        'coordinates of other modes':   (dict(coordinates=(V[:2], H[:2])), ValueError, '[VH]'),
        'V of another N':               (dict(coordinates=(V[..., 1:], H)), ValueError, 'V'),
        'V of another nU':              (dict(coordinates=(V[..., 1:, :], H)), ValueError, 'V'),
        'H of another rL':              (dict(coordinates=(V, H[..., 1:, :, :])), ValueError, 'H'),
        'H of another nD':              (dict(coordinates=(V, H[..., 1:, :])), ValueError, 'H'),
        'H of another rR':              (dict(coordinates=(V, H[..., 1:])), ValueError, 'H'),
        'coordinates without C':        (dict(coordinates=(V[:, :, 0], H[:, :, 0])), ValueError, '[VH]'),
        'coordinates, C before K':      (dict(coordinates=(np.moveaxis(V, 1, 2), np.moveaxis(H, 1, 2))), ValueError, '[VH]'),
        'coordinates of two stacks':    (dict(coordinates=(V, H[:, 0])), ValueError, '[VH]'),
    }
    for side, r, other in [('incoming_left', rL, rR), ('incoming_right', rR, rL)]:
        for name, wrong in [('as wide as the other leg', np.ones(other)), ('without W', np.ones((2, r))), ('without C', np.ones((4, r))),
                            ('for each vector', np.ones((4, 3, 2, r))), ('a message for each vector', BoundaryMessage(np.ones((4, 3, 2, r)))),
                            ('a dot part as wide as the plain one', BoundaryMessage(np.ones((4, 2, r)), dot=np.ones((4, 3, 2, r)))),
                            ('a dot part without K', BoundaryMessage(np.ones((4, 2, r)), dot=np.ones((4, 2, other))))]:
            out['%s: %s' % (side, name)] = (dict([(side, wrong)]), ValueError, side)
    return out


MISFITS_OF_VECTORS = {                      # the same for the vectors of apply and probe, W = (4,), for the order, and for a message where there are jets
    'vectors for other modes':      (dict(ww=np.ones((2, 4, N))), ValueError, 'ww'),
    'vectors of another width':     (dict(ww=np.ones((3, 4, N - 1))), ValueError, 'ww'),
    'vectors not packed':           (dict(ww=[np.ones((4, N))] * 3), TypeError, 'ww'),
    'fewer axes than the order':    (dict(order=(1, 1)), ValueError, '(ww|order)'),
    'order not a tuple':            (dict(order=1), TypeError, 'order'),
    'a left message without F':     (dict(ww=np.ones((3, 2, 4, N)), order=(1,), incoming_left=BoundaryMessage(np.ones((4, 2, rL)))),
                                     ValueError, 'incoming_left'),
    'a right message without F':    (dict(ww=np.ones((3, 2, 4, N)), order=(1,), incoming_right=BoundaryMessage(np.ones((4, 2, rR)))),
                                     ValueError, 'incoming_right'),
}


def misfits_of_an_index():
    """The same for the index of ``entries``. One coordinate, in the last sample, is out of range."""
    good = np.zeros((3, 4), dtype=int)
    out = {'a row too few': (dict(index=good[:2]), ValueError, 'index'),
           'real numbers':  (dict(index=np.zeros((3, 4))), ValueError, 'index'),
           'a tuple':       (dict(index=tuple(good)), TypeError, 'index')}
    for i in range(3):
        for coordinate in (N, -N - 1):
            index = good.copy()
            index[i, 3] = coordinate
            out['coordinate %d in mode %d' % (coordinate, i)] = (dict(index=index), IndexError, 'index')
    return out


class TestUtvEntries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The entries of the tensor of the vector, shape W + K + C."""
        for name, (d, C, K, W) in INPUTS.items():
            with self.subTest(name):
                frame, coordinates, index = random_frame(self.rng, d, C), random_coordinates(self.rng, d, K + C), self.rng.integers(0, N, (d,) + W)
                Jv = utv_entries(frame, coordinates, index)
                self.assertEqual(Jv.shape, W + K + C)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('entries', frame, coordinates, index, s))

    def test_negative_coordinates_count_from_the_width(self):
        """Coordinate i - N is coordinate i."""
        frame, coordinates, index = random_frame(self.rng), random_coordinates(self.rng), self.rng.integers(0, N, (3, 4))
        some_negative = index - N * np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
        assert_close(utv_entries(frame, coordinates, some_negative), derivative('entries', frame, coordinates, index))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and frame; or it is an axis at the end, the left one first."""
        for case, (d, C, K, W) in LEGS.items():
            frame, coordinates, index = random_frame(self.rng, d, C), random_coordinates(self.rng, d, K + C), self.rng.integers(0, N, (d,) + W)
            for name, (left, right) in ways_to_close(self.rng, W, C).items():
                with self.subTest(case, legs=name):
                    Jv = utv_entries(frame, coordinates, index, left, right)
                    for s in np.ndindex(*K, *C):
                        Jv_s = Jv[(slice(None),) * len(W) + s]
                        assert_close(Jv_s, derivative('entries', frame, coordinates, index, s, (), left, right))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the entries of the whole."""
        for d, still in [(4, False), (3, False), (4, True)]:
            with self.subTest(d=d, still=still):
                whole, middle, left, right = cut_in_three(self.rng, 'entries', d, still=still)
                Jv = utv_entries(*middle, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('entries', *whole, s))

    def test_a_message_without_a_plain_part(self):
        """The coordinates do not enter: from the left, the value is S of the right chain closed by the dot part, and from the right, S of the left chain.
        The other leg is open."""
        frame, coordinates, index = random_frame(self.rng, 3, (2,)), random_coordinates(self.rng, 3, (3, 2)), self.rng.integers(0, N, (3, 4))
        for side, other, chain, r in [('left', 'right', 'right', rR), ('right', 'left', 'left', rL)]:
            dot = self.rng.standard_normal((4, 3, 2, r))
            Jv = utv_entries(frame, coordinates, index, **{'incoming_' + side: BoundaryMessage(dot=dot), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c], of_chain(chain, 'entries', frame, index, (c,), **{side: dot[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """The coordinates have the layout of the frame and the stack K + C; a leg is closed once for all vectors, and a dot part is one for each."""
        good = dict(frame=random_frame(self.rng, 3, (2,)), coordinates=random_coordinates(self.rng, 3, (3, 2)), index=np.zeros((3, 4), dtype=int))
        utv_entries(**good)
        for name, (wrong, error, named) in {**misfits(good['frame'], good['coordinates']), **misfits_of_an_index()}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                utv_entries(**{**good, **wrong})


class TestUtvApply(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The tensor of the vector contracted with a vector in every mode, shape W + K + C."""
        for name, (d, C, K, W) in INPUTS.items():
            with self.subTest(name):
                frame, coordinates, ww = random_frame(self.rng, d, C), random_coordinates(self.rng, d, K + C), self.rng.standard_normal((d,) + W + (N,))
                Jv = utv_apply(frame, coordinates, ww)
                self.assertEqual(Jv.shape, W + K + C)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', frame, coordinates, ww, s))

    def test_jets(self):
        """The Taylor coefficients up to the order in each variable, where the vectors are polynomials: shape F + W + K + C."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                frame, coordinates = random_frame(self.rng, 3, C), random_coordinates(self.rng, 3, K + C)
                ww = self.rng.standard_normal((3,) + F_in + W + (N,))
                Jv = utv_apply(frame, coordinates, ww, order)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', frame, coordinates, ww, s, order))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and frame, which are constant in the jet variables; or it is an axis at the
        end, the left one first."""
        for order, (case, (d, C, K, W)) in product([(), (1,)], LEGS.items()):
            frame, coordinates = random_frame(self.rng, d, C), random_coordinates(self.rng, d, K + C)
            ww = self.rng.standard_normal((d,) + (2,) * len(order) + W + (N,))
            for name, (left, right) in ways_to_close(self.rng, W, C).items():
                with self.subTest(case, order=order, legs=name):
                    Jv = utv_apply(frame, coordinates, ww, order, left, right)
                    for s in np.ndindex(*K, *C):
                        Jv_s = Jv[(slice(None),) * len(order + W) + s]                    # after F and W
                        assert_close(Jv_s, derivative('apply', frame, coordinates, ww, s, order, left, right))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the value of the whole."""
        for name, (d, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'apply', d, order, still)
                Jv = utv_apply(*middle, order, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('apply', *whole, s, order))

    def test_a_message_without_a_plain_part(self):
        """The coordinates do not enter: from the left, the value is S of the right chain closed by the dot part, and from the right, S of the left chain.
        The other leg is open."""
        frame, coordinates, ww = random_frame(self.rng, 3, (2,)), random_coordinates(self.rng, 3, (3, 2)), self.rng.standard_normal((3, 4, N))
        for side, other, chain, r in [('left', 'right', 'right', rR), ('right', 'left', 'left', rL)]:
            dot = self.rng.standard_normal((4, 3, 2, r))
            Jv = utv_apply(frame, coordinates, ww, **{'incoming_' + side: BoundaryMessage(dot=dot), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c], of_chain(chain, 'apply', frame, ww, (c,), **{side: dot[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """The coordinates have the layout of the frame and the stack K + C; a leg is closed once for all vectors, and a dot part is one for each."""
        good = dict(frame=random_frame(self.rng, 3, (2,)), coordinates=random_coordinates(self.rng, 3, (3, 2)), ww=np.ones((3, 4, N)))
        utv_apply(**good)
        for name, (wrong, error, named) in {**misfits(good['frame'], good['coordinates']), **MISFITS_OF_VECTORS}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                utv_apply(**{**good, **wrong})


class TestUtvProbe(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The tensor of the vector contracted with a vector in every mode but one, the modes first: shape (d,) + W + K + C + (N,)."""
        for name, (d, C, K, W) in INPUTS.items():
            with self.subTest(name):
                frame, coordinates, ww = random_frame(self.rng, d, C), random_coordinates(self.rng, d, K + C), self.rng.standard_normal((d,) + W + (N,))
                Jv = utv_probe(frame, coordinates, ww)
                self.assertEqual(Jv.shape, (d,) + W + K + C + (N,))
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s + (slice(None),)], derivative('probe', frame, coordinates, ww, s))

    def test_jets(self):
        """The Taylor coefficients up to the order in each variable, where the vectors are polynomials: shape (d,) + F + W + K + C + (N,)."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                frame, coordinates = random_frame(self.rng, 3, C), random_coordinates(self.rng, 3, K + C)
                ww = self.rng.standard_normal((3,) + F_in + W + (N,))
                Jv = utv_probe(frame, coordinates, ww, order)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s + (slice(None),)], derivative('probe', frame, coordinates, ww, s, order))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and frame, which are constant in the jet variables; or it is an axis: the left
        one before the mode, the right one after it."""
        for order, (case, (d, C, K, W)) in product([(), (1,)], LEGS.items()):
            frame, coordinates = random_frame(self.rng, d, C), random_coordinates(self.rng, d, K + C)
            ww = self.rng.standard_normal((d,) + (2,) * len(order) + W + (N,))
            for name, (left, right) in ways_to_close(self.rng, W, C).items():
                with self.subTest(case, order=order, legs=name):
                    Jv = utv_probe(frame, coordinates, ww, order, left, right)
                    for s in np.ndindex(*K, *C):
                        Jv_s = Jv[(slice(None),) * (1 + len(order + W)) + s]                    # after the modes, F and W
                        assert_close(Jv_s, derivative('probe', frame, coordinates, ww, s, order, left, right))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the probes of the whole at their modes."""
        for name, (d, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'probe', d, order, still)
                Jv = utv_probe(*middle, order, left, right)
                for k, c in np.ndindex(2, 3):
                    assert_close(Jv[..., k, c, :], derivative('probe', *whole, (k, c), order)[1:-1])

    def test_a_message_without_a_plain_part(self):
        """The coordinates do not enter: from the left, the value is S of the right chain closed by the dot part, and from the right, S of the left chain.
        The other leg is open."""
        frame, coordinates, ww = random_frame(self.rng, 3, (2,)), random_coordinates(self.rng, 3, (3, 2)), self.rng.standard_normal((3, 4, N))
        for side, other, chain, r in [('left', 'right', 'right', rR), ('right', 'left', 'left', rL)]:
            dot = self.rng.standard_normal((4, 3, 2, r))
            Jv = utv_probe(frame, coordinates, ww, **{'incoming_' + side: BoundaryMessage(dot=dot), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, :, k, c], of_chain(chain, 'probe', frame, ww, (c,), **{side: dot[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """The coordinates have the layout of the frame and the stack K + C; a leg is closed once for all vectors, and a dot part is one for each."""
        good = dict(frame=random_frame(self.rng, 3, (2,)), coordinates=random_coordinates(self.rng, 3, (3, 2)), ww=np.ones((3, 4, N)))
        utv_probe(**good)
        for name, (wrong, error, named) in {**misfits(good['frame'], good['coordinates']), **MISFITS_OF_VECTORS}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                utv_probe(**{**good, **wrong})


if __name__ == '__main__':
    unittest.main()
