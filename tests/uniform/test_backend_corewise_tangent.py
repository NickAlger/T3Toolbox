# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's derivative of sampling a uniform T3, as its cores move: ``ut3_entries_corewise_tangent``, ``ut3_apply_corewise_tangent``,
``ut3_probe_corewise_tangent``.

These functions take ``(tucker_supercore, tt_supercore)`` and directions ``(dB, dG)`` for them, and neither masks nor mode sizes: every slot is real, and
every mode has the size ``N``. Let ``S`` be the entries of the tensor of these cores at some multi-indices, or that tensor contracted with a vector in
every mode (``apply``), or in every mode but one (``probe``). It is linear in each of the ``2 d`` cores. So its derivative ``J v`` along ``v = (dB, dG)``
is the sum of the ``2 d`` values of ``S`` with one core replaced by its direction. This holds for each sample (stack ``W``), each direction at a point
(``K``) and each point (``C``), and for each Taylor coefficient where the vectors of the sample are polynomials.

What closes a boundary leg can move as well: a ``BoundaryMessage`` has a ``plain`` part ``a`` and its derivative ``dot``, and the derivative of ``S``
closed by ``a`` has one term more, ``S`` closed by ``dot``. Such messages come from cutting a chain. Write it as a product ``X M Y`` of three pieces,
matrices over the two cut bonds. Then ``(X M Y)' = X' M Y + X M' Y + X M Y'``, and the middle piece computes this from its own cores and the messages
``(X, X')`` and ``(Y, Y')``.

The expected values are those of the library's dense definitions.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.ut3_sampling import ut3_apply_corewise_tangent, ut3_entries_corewise_tangent, ut3_probe_corewise_tangent

N, r = 4, 5                                 # the size of every mode, and of every bond and boundary leg

INPUTS = {                                  # the number of modes, the stacks C, K and W, and the Tucker rank n
    'no stack, one sample':         (3, (), (), (), 3),
    'directions at one point':      (3, (), (3,), (4,), 3),
    'one direction at each point':  (3, (2, 3), (), (4,), 3),
    'two axes of each':             (3, (2, 4), (3, 2), (2, 3), 3),
    'no samples':                   (3, (2,), (3,), (0,), 3),
    'one mode':                     (1, (2,), (3,), (4,), 3),
    'Tucker ranks above the modes': (3, (2,), (3,), (4,), 6),
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C, K and W
    'a point and a direction':              ((1,), (2,), (2,), (3,), (4,)),
    'fewer coefficients than returned':     ((3,), (2,), (2,), (3,), (4,)),
    'more coefficients than returned':      ((1,), (3,), (2,), (3,), (4,)),
    'two variables, one sample':            ((2, 1), (2, 3), (2,), (3,), ()),
    'two variables, two sample axes':       ((1, 2), (2, 3), (2,), (3,), (4, 2)),
    'order zero, which keeps its axis':     ((0,), (2,), (2,), (3,), (4,)),
    'one point, one direction, samples':    ((2,), (2,), (), (), (4,)),
    'one point, one direction, one sample': ((2, 1), (2, 3), (), (), ()),
    'directions at one point':              ((1,), (2,), (), (3,), (4,)),
    'one direction at each point':          ((1,), (2,), (3,), (), (4,)),
}

LEGS = {                                    # the tests of the boundary legs: the number of modes, and the stacks C, K and W
    'two axes of each':         (3, (2, 4), (3, 2), (2, 3)),
    'one sample':               (3, (2,), (3,), ()),
    'one point, one direction': (3, (), (), (4,)),
    'one mode':                 (1, (2,), (3,), (4,)),
}

CUTS = {                                    # a chain to cut after its first and before its last mode: the number of modes, the order, `still`
    'two modes between':                 (4, (), False),
    'one mode between, jets':            (3, (2,), False),
    'two modes between, two variables':  (4, (1, 1), False),
    'jets, and the ends do not move':    (4, (2,), True),
}


def random_cores(rng, d=3, stack=(), n=3):
    """``(tucker_supercore, tt_supercore)`` of shapes ``(d,) + stack + (n, N)`` and ``(d,) + stack + (r, n, r)``, or directions for them."""
    return rng.standard_normal((d,) + stack + (n, N)), rng.standard_normal((d,) + stack + (r, n, r))


def ways_to_close(rng, W, C):
    """What closes the left and the right leg: one vector for all, or one for each sample and point; or the leg is open."""
    a, a_WC, b_WC = (rng.standard_normal(stack + (r,)) for stack in ((), W + C, W + C))
    return {'left vector': (a, 'ones'), 'right vector': ('ones', a), 'a vector for each': (a_WC, b_WC),
            'left open': ('open', b_WC), 'right open': (a_WC, 'open'), 'both open': ('open', 'open')}


# --------------------------------------------------------------------------------------------------
# The definitions, at place s of the stack K + C. One array, with the modes of a probe on its first axis
# --------------------------------------------------------------------------------------------------
def at(boundary, c):
    """What closes a leg of the point ``c``: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)]


def value(kind, cores, sample, c=(), order=(), left='ones', right='ones'):
    """``S`` at the point ``c``."""
    B, G = (list(A[(slice(None),) + c]) for A in cores)
    return np.asarray(sampling_definitions.z(kind, (B, G, G, G), list(sample), order=order, centers=(B, G),
                                             incoming_left=at(left, c), incoming_right=at(right, c)))


def derivative(kind, cores, sample, directions, s=(), order=(), left='ones', right='ones'):
    """``J v`` of the direction at place ``s = k + c``: the sum over the cores of ``S`` with that core replaced by its direction.

    The definitions take a frame ``(D, U, L, R)`` and coordinates ``(V, H)``; a T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)``, and a direction is
    the coordinates ``(dB, dG)``."""
    c = s[directions[0].ndim - cores[0].ndim:]
    B, G = (list(A[(slice(None),) + c]) for A in cores)
    dB, dG = (list(A[(slice(None),) + s]) for A in directions)
    return np.asarray(sampling_definitions.Jp(kind, (B, G, G, G), list(sample), order=order, coordinates=(dB, dG),
                                              incoming_left=at(left, c), incoming_right=at(right, c)))


def cut_in_three(rng, kind, d, order=(), still=False):
    """A chain of ``d`` modes, its modes but the first and the last, each as arguments ``(cores, sample, directions)``, and the messages of those two:
    over the cut bond the value of ``S`` and its derivative, for each Taylor coefficient. ``still``: the first and the last mode do not move, and send
    no ``dot`` part."""
    K, C, W, F = (2,), (3,), (4,), tuple(n + 1 for n in order)
    cores, directions = random_cores(rng, d, C), random_cores(rng, d, K + C)
    sample = rng.integers(0, N, (d,) + W) if kind == 'entries' else rng.standard_normal((d,) + F + W + (N,))
    if still:
        for A in directions:
            A[[0, -1]] = 0.0

    def message(end, **open_leg):
        plain, dot = np.zeros(F + W + C + (r,)), np.zeros(F + W + K + C + (r,))
        its_cores, its_directions = [A[end] for A in cores], [A[end] for A in directions]
        contracted = 'entries' if kind == 'entries' else 'apply'                        # also for a probe of the modes between
        for k, c in np.ndindex(*K, *C):
            plain[..., c, :] = value(contracted, its_cores, sample[end], (c,), order, **open_leg)
            dot[..., k, c, :] = derivative(contracted, its_cores, sample[end], its_directions, (k, c), order, **open_leg)
        return BoundaryMessage(plain) if still else BoundaryMessage(plain, dot=dot)

    middle = tuple(A[1:-1] for A in cores), sample[1:-1], tuple(A[1:-1] for A in directions)
    return (cores, sample, directions), middle, message(slice(0, 1), right='open'), message(slice(d - 1, d), left='open')


def misfits(cores, directions):
    """Arguments that do not fit ``cores`` with ``C = (2,)``, directions with ``K = (3,)`` and samples ``W = (4,)``, each wrong in one respect: what
    replaces the good argument, and the error and the name it is refused with."""
    (B, G), (dB, dG) = cores, directions
    out = {
        'cores of other modes':         (dict(cores=(B, G[:2])), ValueError, '(tucker|tt)_supercore'),
        'cores of a ragged T3':         (dict(cores=(list(B), list(G))), TypeError, '(tucker|tt)_supercore'),
        'directions of a ragged T3':    (dict(core_directions=(list(dB), list(dG))), TypeError, 'd[BG]'),
        'directions of other modes':    (dict(core_directions=(dB[:2], dG[:2])), ValueError, 'd[BG]'),
        'directions of another N':      (dict(core_directions=(dB[..., :3], dG)), ValueError, 'dB'),
        'directions of another n':      (dict(core_directions=(dB[..., :2, :], dG[..., :2, :])), ValueError, 'd[BG]'),
        'directions of another r':      (dict(core_directions=(dB, dG[..., :4, :, :4])), ValueError, 'dG'),
        'directions without C':         (dict(core_directions=(dB[:, :, 0], dG[:, :, 0])), ValueError, 'd[BG]'),
        'directions with C before K':   (dict(core_directions=(np.moveaxis(dB, 1, 2), np.moveaxis(dG, 1, 2))), ValueError, 'd[BG]'),
        'directions of two stacks':     (dict(core_directions=(dB, dG[:, 0])), ValueError, 'd[BG]'),
    }
    for side in ('incoming_left', 'incoming_right'):
        for name, wrong in [('too short', np.ones(r - 1)), ('without W', np.ones((2, r))), ('without C', np.ones((4, r))),
                            ('for each direction', np.ones((4, 3, 2, r))), ('a message for each direction', BoundaryMessage(np.ones((4, 3, 2, r)))),
                            ('a dot part without K', BoundaryMessage(np.ones((4, 2, r)), dot=np.ones((4, 2, r))))]:
            out['%s: %s' % (side, name)] = (dict([(side, wrong)]), ValueError, side)
    return out


MISFITS_OF_VECTORS = {                      # the same for the vectors of apply and probe, W = (4,), and for the order
    'vectors for other modes':      (dict(ww=np.ones((2, 4, N))), ValueError, 'ww'),
    'vectors of another width':     (dict(ww=np.ones((3, 4, N - 1))), ValueError, 'ww'),
    'vectors not packed':           (dict(ww=[np.ones((4, N))] * 3), TypeError, 'ww'),
    'fewer axes than the order':    (dict(order=(1, 1)), ValueError, '(ww|order)'),
    'order not a tuple':            (dict(order=1), TypeError, 'order'),
}


class TestUt3EntriesCorewiseTangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """J v, shape W + K + C."""
        for name, (d, C, K, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, d, C, n), random_cores(self.rng, d, K + C, n)
                index = self.rng.integers(0, N, (d,) + W)
                Jv = ut3_entries_corewise_tangent(cores, index, directions)
                self.assertEqual(Jv.shape, W + K + C)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('entries', cores, index, directions, s))

    def test_negative_coordinates_count_from_the_width(self):
        """Coordinate i - N is coordinate i."""
        cores, directions, index = random_cores(self.rng), random_cores(self.rng), self.rng.integers(0, N, (3, 4))
        assert_close(ut3_entries_corewise_tangent(cores, index - N, directions), derivative('entries', cores, index, directions))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and point, which stay as the cores move; or it is an axis at the end, the
        left one first."""
        for case, (d, C, K, W) in LEGS.items():
            cores, directions, index = random_cores(self.rng, d, C), random_cores(self.rng, d, K + C), self.rng.integers(0, N, (d,) + W)
            for name, (left, right) in ways_to_close(self.rng, W, C).items():
                with self.subTest(case, legs=name):
                    Jv = ut3_entries_corewise_tangent(cores, index, directions, left, right)
                    for s in np.ndindex(*K, *C):
                        assert_close(Jv[(slice(None),) * len(W) + s], derivative('entries', cores, index, directions, s, (), left, right))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the derivative of the whole."""
        for d, still in [(4, False), (3, False), (4, True)]:
            with self.subTest(d=d, still=still):
                whole, middle, left, right = cut_in_three(self.rng, 'entries', d, still=still)
                Jv = ut3_entries_corewise_tangent(*middle, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('entries', *whole, s))

    def test_a_message_without_a_plain_part(self):
        """The leg is closed by zero, which moves along the dot part da: J v is S closed by da. The other leg is open."""
        cores, directions, index = random_cores(self.rng, 3, (2,)), random_cores(self.rng, 3, (3, 2)), self.rng.integers(0, N, (3, 4))
        da = self.rng.standard_normal((4, 3, 2, r))
        for side, other in [('left', 'right'), ('right', 'left')]:
            Jv = ut3_entries_corewise_tangent(cores, index, directions, **{'incoming_' + side: BoundaryMessage(dot=da), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c], value('entries', cores, index, (c,), **{side: da[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """The directions have the layout of the cores and the stack K + C; a leg is closed once for all directions."""
        good = dict(cores=random_cores(self.rng, 3, (2,)), index=np.zeros((3, 4), dtype=int), core_directions=random_cores(self.rng, 3, (3, 2)))
        ut3_entries_corewise_tangent(**good)
        too_large, too_small = good['index'].copy(), good['index'].copy()
        too_large[0, 3], too_small[0, 3] = N, -N - 1                                    # in the last sample
        of_index = {'a row too few':    (dict(index=good['index'][:2]), ValueError, 'index'),
                    'real numbers':     (dict(index=np.zeros((3, 4))), ValueError, 'index'),
                    'a tuple':          (dict(index=tuple(good['index'])), TypeError, 'index'),
                    'too large':        (dict(index=too_large), IndexError, 'index'),
                    'too small':        (dict(index=too_small), IndexError, 'index')}
        for name, (wrong, error, named) in {**misfits(good['cores'], good['core_directions']), **of_index}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3_entries_corewise_tangent(**{**good, **wrong})


class TestUt3ApplyCorewiseTangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """J v, shape W + K + C."""
        for name, (d, C, K, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, d, C, n), random_cores(self.rng, d, K + C, n)
                ww = self.rng.standard_normal((d,) + W + (N,))
                Jv = ut3_apply_corewise_tangent(cores, ww, directions)
                self.assertEqual(Jv.shape, W + K + C)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', cores, ww, directions, s))

    def test_jets(self):
        """The Taylor coefficients of J v up to the order in each variable, where the vectors are polynomials: shape F + W + K + C."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, 3, C), random_cores(self.rng, 3, K + C)
                ww = self.rng.standard_normal((3,) + F_in + W + (N,))
                Jv = ut3_apply_corewise_tangent(cores, ww, directions, order)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', cores, ww, directions, s, order))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and point, which stay as the cores move and are constant in the
        jet variables; or it is an axis at the end, the left one first."""
        for order, (case, (d, C, K, W)) in product([(), (1,)], LEGS.items()):
            cores, directions = random_cores(self.rng, d, C), random_cores(self.rng, d, K + C)
            ww = self.rng.standard_normal((d,) + (2,) * len(order) + W + (N,))
            for name, (left, right) in ways_to_close(self.rng, W, C).items():
                with self.subTest(case, order=order, legs=name):
                    Jv = ut3_apply_corewise_tangent(cores, ww, directions, order, left, right)
                    for s in np.ndindex(*K, *C):
                        Jv_s = Jv[(slice(None),) * len(order + W) + s]                    # after F and W
                        assert_close(Jv_s, derivative('apply', cores, ww, directions, s, order, left, right))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the derivative of the whole."""
        for name, (d, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'apply', d, order, still)
                Jv = ut3_apply_corewise_tangent(*middle, order, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('apply', *whole, s, order))

    def test_a_message_without_a_plain_part(self):
        """The leg is closed by zero, which moves along the dot part da: J v is S closed by da. The other leg is open."""
        cores, directions, ww = random_cores(self.rng, 3, (2,)), random_cores(self.rng, 3, (3, 2)), self.rng.standard_normal((3, 4, N))
        da = self.rng.standard_normal((4, 3, 2, r))
        for side, other in [('left', 'right'), ('right', 'left')]:
            Jv = ut3_apply_corewise_tangent(cores, ww, directions, **{'incoming_' + side: BoundaryMessage(dot=da), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c], value('apply', cores, ww, (c,), **{side: da[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """The directions have the layout of the cores and the stack K + C; a leg is closed once for all directions."""
        good = dict(cores=random_cores(self.rng, 3, (2,)), ww=np.ones((3, 4, N)), core_directions=random_cores(self.rng, 3, (3, 2)))
        ut3_apply_corewise_tangent(**good)
        for name, (wrong, error, named) in {**misfits(good['cores'], good['core_directions']), **MISFITS_OF_VECTORS}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3_apply_corewise_tangent(**{**good, **wrong})


class TestUt3ProbeCorewiseTangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """J v, one array with the modes first: shape (d,) + W + K + C + (N,)."""
        for name, (d, C, K, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, d, C, n), random_cores(self.rng, d, K + C, n)
                ww = self.rng.standard_normal((d,) + W + (N,))
                Jv = ut3_probe_corewise_tangent(cores, ww, directions)
                self.assertEqual(Jv.shape, (d,) + W + K + C + (N,))
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s + (slice(None),)], derivative('probe', cores, ww, directions, s))

    def test_jets(self):
        """The Taylor coefficients of J v up to the order in each variable, where the vectors are polynomials: shape (d,) + F + W + K + C + (N,)."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, 3, C), random_cores(self.rng, 3, K + C)
                ww = self.rng.standard_normal((3,) + F_in + W + (N,))
                Jv = ut3_probe_corewise_tangent(cores, ww, directions, order)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s + (slice(None),)], derivative('probe', cores, ww, directions, s, order))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and point, which stay as the cores move and are constant in the
        jet variables; or it is an axis: the left one before the mode, the right one after it."""
        for order, (case, (d, C, K, W)) in product([(), (1,)], LEGS.items()):
            cores, directions = random_cores(self.rng, d, C), random_cores(self.rng, d, K + C)
            ww = self.rng.standard_normal((d,) + (2,) * len(order) + W + (N,))
            for name, (left, right) in ways_to_close(self.rng, W, C).items():
                with self.subTest(case, order=order, legs=name):
                    Jv = ut3_probe_corewise_tangent(cores, ww, directions, order, left, right)
                    for s in np.ndindex(*K, *C):
                        Jv_s = Jv[(slice(None),) * (1 + len(order + W)) + s]                    # after the modes, F and W
                        assert_close(Jv_s, derivative('probe', cores, ww, directions, s, order, left, right))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the derivatives of the whole at its modes."""
        for name, (d, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'probe', d, order, still)
                Jv = ut3_probe_corewise_tangent(*middle, order, left, right)
                for k, c in np.ndindex(2, 3):
                    assert_close(Jv[..., k, c, :], derivative('probe', *whole, (k, c), order)[1:-1])

    def test_a_message_without_a_plain_part(self):
        """The leg is closed by zero, which moves along the dot part da: J v is S closed by da. The other leg is open."""
        cores, directions, ww = random_cores(self.rng, 3, (2,)), random_cores(self.rng, 3, (3, 2)), self.rng.standard_normal((3, 4, N))
        da = self.rng.standard_normal((4, 3, 2, r))
        for side, other in [('left', 'right'), ('right', 'left')]:
            Jv = ut3_probe_corewise_tangent(cores, ww, directions, **{'incoming_' + side: BoundaryMessage(dot=da), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, :, k, c], value('probe', cores, ww, (c,), **{side: da[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """The directions have the layout of the cores and the stack K + C; a leg is closed once for all directions."""
        good = dict(cores=random_cores(self.rng, 3, (2,)), ww=np.ones((3, 4, N)), core_directions=random_cores(self.rng, 3, (3, 2)))
        ut3_probe_corewise_tangent(**good)
        for name, (wrong, error, named) in {**misfits(good['cores'], good['core_directions']), **MISFITS_OF_VECTORS}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3_probe_corewise_tangent(**{**good, **wrong})


if __name__ == '__main__':
    unittest.main()
