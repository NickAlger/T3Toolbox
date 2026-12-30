# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's contractions of a uniform T3 with vectors: in every mode (``ut3_apply``), and in every mode but one (``ut3_probe``).

These functions take ``(tucker_supercore, tt_supercore)`` and neither masks nor mode sizes: every slot is real, and every mode has the size ``N``. So
the inputs here are T3s of one mode size, whose cores differ, and the masks of the reference module are dropped. Let ``T_ab`` be the tensor at slot
``a`` of the left boundary leg and slot ``b`` of the right one, and ``T = sum_ab u_a T_ab v_b`` with ``u, v`` what closes the legs. With one vector
``w_i`` for each mode, stored as one array:

- ``ut3_apply`` is the number ``T(w_0, ..., w_{d-1})``;
- ``ut3_probe`` is, for each mode ``i``, the vector ``T(w_0, ..., w_{i-1}, . , w_{i+1}, ..., w_{d-1})``;
- where the ``w_i`` are polynomials in ``s = (s_1, ..., s_m)``, so is each result, and ``order`` says which Taylor coefficients to return.

This holds for each sample and for each element of the stack. The expected values are those of the library's dense definitions.
"""
import unittest

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.ut3_sampling import ut3_apply, ut3_probe

INPUTS = {                                  # the number of modes, the stacks C and W, and the width n
    'no stack, one sample':         (3, (), (), 4),
    'no stack, two sample axes':    (3, (), (4, 2), 4),
    'no samples':                   (3, (2,), (0,), 4),
    'two stack axes, one sample':   (3, (2, 3), (), 4),
    'two axes of each':             (3, (2, 3), (4, 2), 4),
    'one mode':                     (1, (2,), (3,), 4),
    'Tucker ranks above the modes': (3, (2,), (3,), 8),
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C and W
    'a point and a direction':          ((1,), (2,), (3,), (4,)),
    'fewer coefficients than returned': ((3,), (2,), (3,), (4,)),
    'more coefficients than returned':  ((1,), (3,), (3,), (4,)),
    'two variables, one sample':        ((2, 1), (2, 3), (3,), ()),
    'two variables, two sample axes':   ((1, 2), (2, 3), (3,), (4, 2)),
    'order zero, which keeps its axis': ((0,), (2,), (3,), (4,)),
    'one T3, samples':                  ((2,), (2,), (), (4,)),
    'one T3, one sample':               ((2, 1), (2, 3), (), ()),
}

LEGS = {                                    # the tests of the boundary legs: the number of modes, the stacks C and W, and the order
    'two axes of each, jets':  (3, (2, 3), (4, 2), (1,)),
    'a stack, one sample':     (3, (2,), (), ()),
    'no stack, samples':       (3, (), (4,), ()),
    'one mode':                (1, (2,), (4,), ()),
}


def random_cores(rng, d=3, stack=(), n=4):
    """Supercores on which every slot is real: ``d`` modes of size 6, bonds and boundary legs of size 5."""
    x, _ = ref.random_t3(rng, shape=(6,) * d, stack=stack, n=n, r=5, N=6, junk=1.0)
    return x.supercores


def at(boundary, c):
    """What closes a leg of stack element ``c``: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)]


def definition(kind, cores, ww, c=(), order=(), left='ones', right='ones'):
    """``'apply'`` or ``'probe'`` of stack element ``c`` by the dense definitions; one array, with the modes of a probe on its first axis.

    The definitions take a frame ``(D, U, L, R)`` and the centers of its base point; a T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)`` with
    the centers ``(B, G)``."""
    B, G = (list(S[(slice(None),) + c]) for S in cores)
    return np.asarray(sampling_definitions.z(kind, (B, G, G, G), list(ww), order=order, centers=(B, G),
                                             incoming_left=at(left, c), incoming_right=at(right, c)))


def cut_in_three(rng, order):
    """A stack of T3s of four modes, vectors for it, its two middle modes as a T3 of their own, and what the two outer modes send to those: the
    polynomials ``left`` and ``right``, ``F + W + C + (r,)``, one vector over the cut bond for each Taylor coefficient. Each message has
    a dot part as well, which these functions do not read."""
    B, G = random_cores(rng, d=4, stack=(3,))
    ww = rng.standard_normal((4,) + tuple(n + 1 for n in order) + (4, 6))
    left = np.stack([definition('apply', (B[:1], G[:1]), ww[:1], (c,), order, right='open') for c in range(3)], axis=-2)
    right = np.stack([definition('apply', (B[3:], G[3:]), ww[3:], (c,), order, left='open') for c in range(3)], axis=-2)
    return (B, G), ww, (B[1:3], G[1:3]), ww[1:3], BoundaryMessage(left, dot=left), BoundaryMessage(right, dot=right)


def misfits(cores):
    """Arguments ``(cores, ww, options)`` for ``cores`` of three modes with a stack ``(2,)``, each wrong in one respect, and the error and the name it
    is refused with."""
    B, G = cores
    ww, jets, r = np.ones((3, 4, 6)), np.ones((3, 2, 4, 6)), G.shape[-1]
    message = BoundaryMessage(np.ones((2, 1, 2, r)))                                # for one sample, where there are four
    return {
        'cores of another number of modes': ((B, G[:2]), ww, {}, ValueError, 'tt_supercore'),
        'cores of another stack':           ((B, G[:, :1]), ww, {}, ValueError, 'tt_supercore'),
        'cores of a ragged T3':             ((list(B), list(G)), ww, {}, TypeError, 'tucker_supercore'),
        'vectors for other modes':          (cores, ww[:2], {}, ValueError, 'ww'),
        'vectors of another width':         (cores, ww[..., :5], {}, ValueError, 'ww'),
        'vectors not packed':               (cores, list(ww), {}, TypeError, 'ww'),
        'order not a tuple':                (cores, jets, dict(order=1), TypeError, 'order'),
        'left vector too short':            (cores, ww, dict(incoming_left=np.ones(r - 1)), ValueError, 'incoming_left'),
        'right vector too short':           (cores, ww, dict(incoming_right=np.ones(r - 1)), ValueError, 'incoming_right'),
        'left vectors without W':           (cores, ww, dict(incoming_left=np.ones((2, r))), ValueError, 'incoming_left'),
        'right vectors without C':          (cores, ww, dict(incoming_right=np.ones((4, r))), ValueError, 'incoming_right'),
        'left message of one sample':       (cores, jets, dict(order=(1,), incoming_left=message), ValueError, 'incoming_left'),
        'right message of one sample':      (cores, jets, dict(order=(1,), incoming_right=message), ValueError, 'incoming_right'),
    }


class TestUt3Apply(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """T(w_0, ..., w_{d-1}), shape W + C."""
        for name, (d, C, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, d, C, n), self.rng.standard_normal((d,) + W + (6,))
                z = ut3_apply(cores, ww)
                self.assertEqual(z.shape, W + C)
                for c in np.ndindex(*C):
                    assert_close(z[(...,) + c], definition('apply', cores, ww, c))

    def test_jets(self):
        """The Taylor coefficients of T(w_0(s), ..., w_{d-1}(s)) up to the order in each variable, shape F + W + C."""
        for name, (order, F_in, C, W) in JETS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, stack=C), self.rng.standard_normal((3,) + F_in + W + (6,))
                z = ut3_apply(cores, ww, order)
                for c in np.ndindex(*C):
                    assert_close(z[(...,) + c], definition('apply', cores, ww, c, order))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and stack element, or is an axis at the end, the left one first."""
        for case, (d, C, W, order) in LEGS.items():
            cores, ww = random_cores(self.rng, d, C), self.rng.standard_normal((d,) + (2,) * len(order) + W + (6,))
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (5,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC),
                                      ('left open', 'open', b_WC), ('right open', a_WC, 'open'), ('both open', 'open', 'open')]:
                with self.subTest(case, legs=name):
                    z = ut3_apply(cores, ww, order, incoming_left=left, incoming_right=right)
                    for c in np.ndindex(*C):
                        z_c = z[(slice(None),) * (len(order + W)) + c]        # after F and W
                        assert_close(z_c, definition('apply', cores, ww, c, order, left, right))

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the value of the whole."""
        for order in [(), (2,), (1, 1)]:
            with self.subTest(order=order):
                cores, ww, middle, vv, left, right = cut_in_three(self.rng, order)
                z = ut3_apply(middle, vv, order, incoming_left=left, incoming_right=right)
                for c in range(3):
                    assert_close(z[..., c], definition('apply', cores, ww, (c,), order))

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the value."""
        cores, ww = random_cores(self.rng), self.rng.standard_normal((3, 4, 6))
        for side in ('incoming_left', 'incoming_right'):
            with self.subTest(side):
                assert_close(ut3_apply(cores, ww, **{side: BoundaryMessage()}), np.zeros(4), scale=1.0)

    def test_refuses_what_does_not_fit(self):
        """Cores, vectors and boundary vectors that do not fit each other."""
        for name, (cores, ww, options, error, named) in misfits(random_cores(self.rng, stack=(2,))).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_apply(cores, ww, **options)


class TestUt3Probe(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """z[i] = T(w_0, ..., w_{i-1}, . , w_{i+1}, ..., w_{d-1}), shape (d,) + W + C + (N,)."""
        for name, (d, C, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, d, C, n), self.rng.standard_normal((d,) + W + (6,))
                z = ut3_probe(cores, ww)
                self.assertEqual(z.shape, (d,) + W + C + (6,))
                for c in np.ndindex(*C):
                    assert_close(z[(...,) + c + (slice(None),)], definition('probe', cores, ww, c))

    def test_jets(self):
        """The Taylor coefficients of each probe up to the order in each variable, shape (d,) + F + W + C + (N,)."""
        for name, (order, F_in, C, W) in JETS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, stack=C), self.rng.standard_normal((3,) + F_in + W + (6,))
                z = ut3_probe(cores, ww, order)
                for c in np.ndindex(*C):
                    assert_close(z[(...,) + c + (slice(None),)], definition('probe', cores, ww, c, order))

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and stack element, or is an axis: the left one before the mode, the right
        one after it."""
        for case, (d, C, W, order) in LEGS.items():
            cores, ww = random_cores(self.rng, d, C), self.rng.standard_normal((d,) + (2,) * len(order) + W + (6,))
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (5,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC),
                                      ('left open', 'open', b_WC), ('right open', a_WC, 'open'), ('both open', 'open', 'open')]:
                with self.subTest(case, legs=name):
                    z = ut3_probe(cores, ww, order, incoming_left=left, incoming_right=right)
                    for c in np.ndindex(*C):
                        z_c = z[(slice(None),) * (len(order + W) + 1) + c]        # after the modes, F and W
                        assert_close(z_c, definition('probe', cores, ww, c, order, left, right))

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the probes of the whole there."""
        for order in [(), (2,), (1, 1)]:
            with self.subTest(order=order):
                cores, ww, middle, vv, left, right = cut_in_three(self.rng, order)
                z = ut3_probe(middle, vv, order, incoming_left=left, incoming_right=right)
                for c in range(3):
                    assert_close(z[..., c, :], definition('probe', cores, ww, (c,), order)[1:3])

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the value."""
        cores, ww = random_cores(self.rng), self.rng.standard_normal((3, 4, 6))
        for side in ('incoming_left', 'incoming_right'):
            with self.subTest(side):
                assert_close(ut3_probe(cores, ww, **{side: BoundaryMessage()}), np.zeros((3, 4, 6)), scale=1.0)

    def test_refuses_what_does_not_fit(self):
        """Cores, vectors and boundary vectors that do not fit each other."""
        for name, (cores, ww, options, error, named) in misfits(random_cores(self.rng, stack=(2,))).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_probe(cores, ww, **options)


if __name__ == '__main__':
    unittest.main()
