# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's transposes of the derivatives of ``ut3_entries``, ``ut3_apply`` and ``ut3_probe`` in the two supercores.

These functions take ``(tucker_supercore, tt_supercore)`` and neither masks nor mode sizes: every slot is real, and every mode has the size ``N``.

Let ``S`` be one of the three, and ``J`` its derivative as the cores move. For ``c`` of the form of a value of ``S``, ``J^T c`` is the pair of arrays
``(dB, dG)``, shaped like the cores, with ``<J^T c, v> = <c, J v>`` for every ``v``, where ``<., .>`` is the sum of the products of all numbers. As in the
frontend's tests, ``J v`` is that of the library's dense definitions, for one random ``v`` at each point, which shows the claim with probability one.

``c`` can hold a stack ``K``, with a covector for each element, and the cores a stack ``C``: the result has the stack ``K + C``. With
``sum_over_samples=False`` the sum over the samples is left out, and the stack is ``W + K + C``.
"""
import unittest

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.ut3_sampling import ut3_apply_corewise_transpose, ut3_entries_corewise_transpose, ut3_probe_corewise_transpose

INPUTS = {                                  # the number of modes, the stack C, the samples W, the stack K in c, and the width n
    'no stack, one sample':         (3, (), (), (), 2),
    'no samples':                   (3, (2,), (0,), (), 2),
    'K alone, one sample':          (3, (), (), (3,), 2),
    'C alone, two sample axes':     (3, (2, 3), (4, 2), (), 2),
    'two axes of each':             (3, (2, 3), (4, 2), (3, 2), 2),
    'one mode':                     (1, (2,), (5,), (3,), 2),
    'Tucker ranks above the modes': (3, (2,), (3,), (), 5),
}

JETS = {                                    # order, the stored jet sizes of the vectors, the stack C, the samples W, and the stack K in c
    'a point and a direction':             ((1,), (2,), (3,), (4,), (2,)),
    'fewer coefficients than returned':    ((3,), (2,), (3,), (4,), (2,)),
    'more coefficients than returned':     ((1,), (3,), (3,), (4,), (2,)),
    'two variables, one sample':           ((2, 1), (2, 3), (3,), (), (2,)),
    'two variables, two sample axes':      ((1, 2), (2, 3), (3,), (4, 2), (2,)),
    'order zero, which keeps its axis':    ((0,), (2,), (3,), (4,), (2,)),
    'one point, one covector, samples':    ((2,), (2,), (), (4,), ()),
    'one point, one covector, one sample': ((2, 1), (2, 3), (), (), ()),
    'covectors at one point':              ((1,), (2,), (), (4,), (3,)),
    'one covector at each point':          ((1,), (2,), (3,), (4,), ()),
}

LEGS = {                                    # the tests of the boundary legs: the number of modes, the stack C, W, K, and the order
    'two axes of each, jets':  (3, (2, 3), (4, 2), (2,), (1,)),
    'a stack, one sample':     (3, (2,), (), (3,), ()),
    'no stack, samples':       (3, (), (4,), (), ()),
    'one mode':                (1, (2,), (4,), (), ()),
}


def sizes(order):
    """The jet axes F of a value: orders 0 to n in each variable."""
    return tuple(n + 1 for n in order)


def random_cores(rng, d=3, stack=(), n=2, N=4, r=3):
    """``(tucker_supercore, tt_supercore)`` of shapes ``(d,) + stack + (n, N)`` and ``(d,) + stack + (r, n, r)``."""
    return rng.standard_normal((d,) + stack + (n, N)), rng.standard_normal((d,) + stack + (r, n, r))


# --------------------------------------------------------------------------------------------------
# <J^T c, v> and <c, J v>
# --------------------------------------------------------------------------------------------------
def dense_arguments(kind, cores, sample, p, order=(), left='ones', right='ones'):
    """What the dense definitions take for element ``p`` of the stack ``C``: the arguments, and the options. They have no stack, and a T3 with cores
    ``(B, G)`` is the frame ``(B, G, G, G)`` there."""
    def closing(vector):                                                        # a word, one vector for all, or W + C + (r,)
        return vector if isinstance(vector, str) or vector.ndim == 1 else vector[(...,) + p + (slice(None),)]

    B, G = (list(S[(slice(None),) + p]) for S in cores)
    return (kind, (B, G, G, G), list(sample)), dict(order=order, incoming_left=closing(left), incoming_right=closing(right))


def pair_with_derivative(kind, cores, v, sample, c, K=(), order=(), left='ones', right='ones', sum_over_samples=True):
    """``<c, J v>``, ``K + C``, or without the sum over the samples ``W + K + C``. ``v`` has the shapes of the cores."""
    F, C = sizes(order), cores[0].shape[1:-2]
    W = sample.shape[1:] if kind == 'entries' else sample.shape[1 + len(F):-1]
    out = np.zeros((() if sum_over_samples else W) + K + C)
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, cores, sample, p, order, left, right)
        Jv = sampling_definitions.Jp(*arguments, coordinates=tuple(list(A[(slice(None),) + p]) for A in v), **options)
        for c_i, Jv_i in zip(c, Jv) if kind == 'probe' else [(c, Jv)]:
            c_i = c_i[(slice(None),) * len(F + W + K) + p]                      # F + W + K + E, with E the open legs and the mode
            f, w, k, e = (int(np.prod(axes)) for axes in (F, W, K, Jv_i.shape[len(F + W):]))
            products = np.einsum('fwke,fwe->' + ('k' if sum_over_samples else 'wk'), c_i.reshape(f, w, k, e), Jv_i.reshape(f, w, e))
            out[(...,) + p] += products.reshape(out.shape[:out.ndim - len(C)])
    return out


def assert_pairs(g, v, expected):
    """``<g, v> = expected`` for each element of the stack of ``g``, whose arrays are shaped like those of ``v``."""
    (dB, dG), (vB, vG) = g, v
    assert dB.shape == vB.shape[:1] + expected.shape + vB.shape[-2:], dB.shape
    assert dG.shape == vG.shape[:1] + expected.shape + vG.shape[-3:], dG.shape
    got = np.einsum('i...ab,i...ab->...', dB, vB) + np.einsum('i...abc,i...abc->...', dG, vG)
    assert_close(got, expected, scale=max(1.0, np.abs(expected).max(initial=0.0)))          # zero where there are no samples


def assert_transpose(rng, kind, g, cores, sample, c, K=(), **options):
    """``g`` is ``J^T c``: ``<g, v> = <c, J v>`` for a random ``v`` at each element of ``C``."""
    v = tuple(rng.standard_normal(A.shape) for A in cores)
    assert_pairs(g, v, pair_with_derivative(kind, cores, v, sample, c, K, **options))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def cut_in_three(rng, kind, order=()):
    """A stack of T3s of four modes, a sample and a ``c`` with a stack ``K = (3,)``; the same for the two middle modes alone; and what the two outer
    modes send to those.

    ``<c, S>`` depends on the middle cores through the outer sides. ``plain`` is a side contracted with its vectors, ``F + W + C + (r,)``. For
    ``probe`` the values at the outer modes depend on the middle cores too, through their side with ``c`` in place of one of its vectors: ``tilde`` is
    the sum of those, ``F + W + K + C + (r,)``. Each term of ``<c, S>`` has ``c`` once, so none has a ``tilde`` on both sides. The parts that the
    functions do not read hold junk."""
    F, W, K, C = sizes(order), (4,), (3,), (2,)
    B, G = cores = random_cores(rng, d=4, stack=C)
    sample = rng.integers(0, 4, (4,) + W) if kind == 'entries' else rng.standard_normal((4,) + F + W + (4,))
    c = rng.standard_normal((4,) + F + W + K + C + (4,) if kind == 'probe' else F + W + K + C)
    plain = np.zeros((2,) + F + W + C + (3,))
    dot, tilde = 1e3 * rng.standard_normal((2, 2) + F + W + K + C + (3,))
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, cores, sample, p, order)
        plain[0][(...,) + p + (slice(None),)] = sampling_definitions.mu(*arguments, 1, **options)       # what arrives at mode 1 from the left
        plain[1][(...,) + p + (slice(None),)] = sampling_definitions.nu(*arguments, 2, **options)       # what arrives at mode 2 from the right
        for k in np.ndindex(*K) if kind == 'probe' else ():
            seed = [np.flip(c_i[(slice(None),) * len(F + W) + k + p], range(len(F))) for c_i in c]
            tilde[0][(...,) + k + p + (slice(None),)] = sampling_definitions.mu_tilde(*arguments, 1, w_tilde=seed, **options)
            tilde[1][(...,) + k + p + (slice(None),)] = sampling_definitions.nu_tilde(*arguments, 2, w_tilde=seed, **options)
    messages = {side: BoundaryMessage(plain[i], dot=dot[i], tilde=tilde[i]) for i, side in enumerate(('incoming_left', 'incoming_right'))}
    return (cores, sample, c), ((B[1:3], G[1:3]), sample[1:3], c[1:3] if kind == 'probe' else c), messages


def assert_middle_of_the_whole(rng, kind, g, whole, order=(), sum_over_samples=True):
    """``g`` is the part of ``J^T c`` of the whole chain at its two middle modes: ``<g, v> = <c, J v>`` where ``v`` moves the middle cores only."""
    cores, sample, c = whole
    v = tuple(rng.standard_normal(A.shape) for A in cores)
    for A in v:
        A[[0, 3]] = 0.0
    expected = pair_with_derivative(kind, cores, v, sample, c, (3,), order, sum_over_samples=sum_over_samples)
    assert_pairs(g, tuple(A[1:3] for A in v), expected)


def misfits(cores):
    """Cores and closing vectors that do not fit, for ``cores`` of three modes with the stack ``(2,)`` and samples ``(3,)``, each wrong in one respect:
    the cores, the options, the error and the name of the argument that is refused."""
    B, G = cores
    r = G.shape[-1]
    message = BoundaryMessage(np.ones((1, 2, r)))                                               # for one sample
    return {
        'cores of another number of modes': ((B, G[:2]), {}, ValueError, 'tt_supercore'),
        'cores of another stack':           ((B, G[:, :1]), {}, ValueError, 'tt_supercore'),
        'cores of a ragged T3':             ((list(B), list(G)), {}, TypeError, 'tucker_supercore'),
        'left vector too short':            (cores, dict(incoming_left=np.ones(r - 1)), ValueError, 'incoming_left'),
        'right vector too short':           (cores, dict(incoming_right=np.ones(r - 1)), ValueError, 'incoming_right'),
        'left vectors without W':           (cores, dict(incoming_left=np.ones((2, r))), ValueError, 'incoming_left'),
        'right vectors without C':          (cores, dict(incoming_right=np.ones((3, r))), ValueError, 'incoming_right'),
        'left message of one sample':       (cores, dict(incoming_left=message), ValueError, 'incoming_left'),
        'right message of one sample':      (cores, dict(incoming_right=message), ValueError, 'incoming_right'),
    }


def closings(rng, r, W, C):
    """The ways to treat the two legs: closed with one vector, or with one for each sample and element of ``C``, or open."""
    a, a_WC, b_WC = (rng.standard_normal(stack + (r,)) for stack in ((), W + C, W + C))
    return [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC),
            ('left open', 'open', b_WC), ('right open', a_WC, 'open'), ('both open', 'open', 'open')]


# --------------------------------------------------------------------------------------------------
# The tests
# --------------------------------------------------------------------------------------------------
class TestUt3EntriesCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (d, C, W, K, n) in INPUTS.items():
            with self.subTest(name):
                cores, index = random_cores(self.rng, d, C, n), self.rng.integers(0, 4, (d,) + W)
                c = self.rng.standard_normal(W + K + C)
                assert_transpose(self.rng, 'entries', ut3_entries_corewise_transpose(cores, index, c), cores, index, c, K)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C; an open leg is still summed over."""
        for W, ends in [((4, 2), 'ones'), ((4,), 'open'), ((), 'ones')]:
            with self.subTest(W=W, ends=ends):
                cores, index = random_cores(self.rng, stack=(2,)), self.rng.integers(0, 4, (3,) + W)
                c = self.rng.standard_normal(W + (3, 2) + (3, 3) * (ends == 'open'))
                g = ut3_entries_corewise_transpose(cores, index, c, sum_over_samples=False, incoming_left=ends, incoming_right=ends)
                assert_transpose(self.rng, 'entries', g, cores, index, c, (3,), left=ends, right=ends, sum_over_samples=False)

    def test_negative_coordinates_count_from_the_width(self):
        """Coordinate i - N is coordinate i."""
        cores, index, c = random_cores(self.rng, N=4), self.rng.integers(0, 4, (3, 5)), self.rng.standard_normal(5)
        assert_transpose(self.rng, 'entries', ut3_entries_corewise_transpose(cores, index - 4, c), cores, index, c)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and element of C, or is an axis at the end of c, the left one first."""
        for case, (d, C, W, K, _) in LEGS.items():
            cores, index = random_cores(self.rng, d, C), self.rng.integers(0, 4, (d,) + W)
            for name, left, right in closings(self.rng, 3, W, C):
                with self.subTest(case, legs=name):
                    legs = (3,) * sum(isinstance(leg, str) and leg == 'open' for leg in (left, right))
                    c = self.rng.standard_normal(W + K + C + legs)
                    g = ut3_entries_corewise_transpose(cores, index, c, incoming_left=left, incoming_right=right)
                    assert_transpose(self.rng, 'entries', g, cores, index, c, K, left=left, right=right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the covector of the whole there; also for each sample."""
        whole, middle, messages = cut_in_three(self.rng, 'entries')
        for summed in (True, False):
            with self.subTest(sum_over_samples=summed):
                g = ut3_entries_corewise_transpose(*middle, sum_over_samples=summed, **messages)
                assert_middle_of_the_whole(self.rng, 'entries', g, whole, sum_over_samples=summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        cores, index, c = random_cores(self.rng), self.rng.integers(0, 4, (3, 4)), self.rng.standard_normal(4)
        for side in ('left', 'right'):
            with self.subTest(side):
                g = ut3_entries_corewise_transpose(cores, index, c, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'entries', g, cores, index, c, **{side: np.zeros(3)})

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the index, the cores and the closing vectors fit each other."""
        cores = random_cores(self.rng, stack=(2,))
        index, c = np.zeros((3, 3), dtype=int), np.ones((3, 2))
        for name, wrong, options in [
            ('c without samples',           c[0],               {}),
            ('c of fewer samples',          c[:2],              {}),
            ('c without the stack C',       c[:, 0],            {}),
            ('c of another stack',          c[:, :1],           {}),
            ('c without the open leg',      c,                  dict(incoming_left='open')),
            ('c with a leg that is closed', np.ones((3, 2, 3)), {}),
        ]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\bc\b'):
                ut3_entries_corewise_transpose(cores, index, wrong, **options)
        for name, wrong, error in [('one row for all modes', index[:1], ValueError), ('real numbers', index.astype(float), ValueError),
                                   ('booleans', index.astype(bool), ValueError), ('a tuple of arrays', tuple(index), TypeError),
                                   ('beyond the width', index + 4, IndexError)]:
            with self.subTest('index', given=name), self.assertRaisesRegex(error, 'index'):
                ut3_entries_corewise_transpose(cores, wrong, c)
        for name, (its_cores, options, error, named) in misfits(cores).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_entries_corewise_transpose(its_cores, index, c, **options)


class TestUt3ApplyCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (d, C, W, K, n) in INPUTS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, d, C, n), self.rng.standard_normal((d,) + W + (4,))
                c = self.rng.standard_normal(W + K + C)
                assert_transpose(self.rng, 'apply', ut3_apply_corewise_transpose(cores, ww, c), cores, ww, c, K)

    def test_jets(self):
        """c has a number for each Taylor coefficient up to the order in each variable, F + W + K + C."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, stack=C), self.rng.standard_normal((3,) + F_in + W + (4,))
                c = self.rng.standard_normal(sizes(order) + W + K + C)
                assert_transpose(self.rng, 'apply', ut3_apply_corewise_transpose(cores, ww, c, order), cores, ww, c, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C; an open leg is still summed over."""
        for W, order, ends in [((4, 2), (), 'ones'), ((4,), (1, 2), 'open'), ((), (), 'ones')]:
            with self.subTest(W=W, order=order, ends=ends):
                cores, ww = random_cores(self.rng, stack=(2,)), self.rng.standard_normal((3,) + sizes(order) + W + (4,))
                c = self.rng.standard_normal(sizes(order) + W + (3, 2) + (3, 3) * (ends == 'open'))
                g = ut3_apply_corewise_transpose(cores, ww, c, order, sum_over_samples=False, incoming_left=ends, incoming_right=ends)
                assert_transpose(self.rng, 'apply', g, cores, ww, c, (3,), order=order, left=ends, right=ends, sum_over_samples=False)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and element of C, or is an axis at the end of c, the left one first."""
        for case, (d, C, W, K, order) in LEGS.items():
            cores, ww = random_cores(self.rng, d, C), self.rng.standard_normal((d,) + sizes(order) + W + (4,))
            for name, left, right in closings(self.rng, 3, W, C):
                with self.subTest(case, legs=name):
                    legs = (3,) * sum(isinstance(leg, str) and leg == 'open' for leg in (left, right))
                    c = self.rng.standard_normal(sizes(order) + W + K + C + legs)
                    g = ut3_apply_corewise_transpose(cores, ww, c, order, incoming_left=left, incoming_right=right)
                    assert_transpose(self.rng, 'apply', g, cores, ww, c, K, order=order, left=left, right=right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the covector of the whole there; also for each sample."""
        for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
            with self.subTest(order=order, sum_over_samples=summed):
                whole, middle, messages = cut_in_three(self.rng, 'apply', order)
                g = ut3_apply_corewise_transpose(*middle, order, sum_over_samples=summed, **messages)
                assert_middle_of_the_whole(self.rng, 'apply', g, whole, order, summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        cores, ww, c = random_cores(self.rng), self.rng.standard_normal((3, 4, 4)), self.rng.standard_normal(4)
        for side in ('left', 'right'):
            with self.subTest(side):
                g = ut3_apply_corewise_transpose(cores, ww, c, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'apply', g, cores, ww, c, **{side: np.zeros(3)})

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the cores and the closing vectors fit each other."""
        cores = random_cores(self.rng, stack=(2,))
        ww, jets, c = np.ones((3, 3, 4)), np.ones((3, 2, 3, 4)), np.ones((3, 2))
        for name, its_ww, its_c, options, error, named in [
            ('c without samples',           ww,          c[0],               {},                         ValueError, r'\bc\b'),
            ('c of fewer samples',          ww,          c[:2],              {},                         ValueError, r'\bc\b'),
            ('c without the stack C',       ww,          c[:, 0],            {},                         ValueError, r'\bc\b'),
            ('c of another stack',          ww,          c[:, :1],           {},                         ValueError, r'\bc\b'),
            ('c without jets',              jets,        c,                  dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c of another order',          jets,        np.ones((3, 3, 2)), dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c without the open leg',      ww,          c,                  dict(incoming_left='open'), ValueError, r'\bc\b'),
            ('c with a leg that is closed', ww,          np.ones((3, 2, 3)), {},                         ValueError, r'\bc\b'),
            ('order not a tuple',           jets,        np.ones((2, 3, 2)), dict(order=1),              TypeError,  'order'),
            ('vectors for other modes',     ww[:2],      c,                  {},                         ValueError, 'ww'),
            ('vectors of another width',    ww[..., :3], c,                  {},                         ValueError, 'ww'),
            ('vectors not packed',          list(ww),    c,                  {},                         TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_apply_corewise_transpose(cores, its_ww, its_c, **options)
        for name, (its_cores, options, error, named) in misfits(cores).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_apply_corewise_transpose(its_cores, ww, c, **options)


class TestUt3ProbeCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """J^T c, summed over the samples and the modes, for each element of K + C."""
        for name, (d, C, W, K, n) in INPUTS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, d, C, n), self.rng.standard_normal((d,) + W + (4,))
                c = self.rng.standard_normal((d,) + W + K + C + (4,))
                assert_transpose(self.rng, 'probe', ut3_probe_corewise_transpose(cores, ww, c), cores, ww, c, K)

    def test_jets(self):
        """c has a vector for each Taylor coefficient up to the order in each variable, (d,) + F + W + K + C + (N,)."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                cores, ww = random_cores(self.rng, stack=C), self.rng.standard_normal((3,) + F_in + W + (4,))
                c = self.rng.standard_normal((3,) + sizes(order) + W + K + C + (4,))
                assert_transpose(self.rng, 'probe', ut3_probe_corewise_transpose(cores, ww, c, order), cores, ww, c, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C; an open leg is still summed over."""
        for W, order, ends in [((4, 2), (), 'ones'), ((4,), (1, 2), 'open'), ((), (), 'ones')]:
            with self.subTest(W=W, order=order, ends=ends):
                cores, ww = random_cores(self.rng, stack=(2,)), self.rng.standard_normal((3,) + sizes(order) + W + (4,))
                c = self.rng.standard_normal((3,) + sizes(order) + W + ((3, 2, 3, 4, 3) if ends == 'open' else (3, 2, 4)))
                g = ut3_probe_corewise_transpose(cores, ww, c, order, sum_over_samples=False, incoming_left=ends, incoming_right=ends)
                assert_transpose(self.rng, 'probe', g, cores, ww, c, (3,), order=order, left=ends, right=ends, sum_over_samples=False)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and element of C, or is an axis of c: the left one before the mode, the
        right one after it."""
        for case, (d, C, W, K, order) in LEGS.items():
            cores, ww = random_cores(self.rng, d, C), self.rng.standard_normal((d,) + sizes(order) + W + (4,))
            for name, left, right in closings(self.rng, 3, W, C):
                with self.subTest(case, legs=name):
                    leg_left, leg_right = ((3,) if isinstance(leg, str) and leg == 'open' else () for leg in (left, right))
                    c = self.rng.standard_normal((d,) + sizes(order) + W + K + C + leg_left + (4,) + leg_right)
                    g = ut3_probe_corewise_transpose(cores, ww, c, order, incoming_left=left, incoming_right=right)
                    assert_transpose(self.rng, 'probe', g, cores, ww, c, K, order=order, left=left, right=right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the covector of the whole there; also for each sample."""
        for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
            with self.subTest(order=order, sum_over_samples=summed):
                whole, middle, messages = cut_in_three(self.rng, 'probe', order)
                g = ut3_probe_corewise_transpose(*middle, order, sum_over_samples=summed, **messages)
                assert_middle_of_the_whole(self.rng, 'probe', g, whole, order, summed)

    def test_message_beside_an_open_leg(self):
        """A chain of three modes with the leg at one end open, and the piece of the two modes at that end. The value at the other mode has an axis for the
        leg, and so has the tilde part that the piece is sent, after the samples. The piece has the covector of the whole there."""
        B, G = cores = random_cores(self.rng)
        for order in [(), (2,)]:
            F, W = sizes(order), (5,)
            ww = self.rng.standard_normal((3,) + F + W + (4,))
            for side in ('left', 'right'):
                with self.subTest(order=order, open=side):
                    c = self.rng.standard_normal((3,) + F + W + ((3, 4) if side == 'left' else (4, 3)))
                    arguments, options = dense_arguments('probe', cores, ww, (), order, **{side: 'open'})
                    seed = [np.flip(c_i, range(len(F))) for c_i in c]
                    if side == 'left':
                        sites, away = slice(0, 2), 2
                        plain = sampling_definitions.nu(*arguments, 1, **options)
                        tilde = sampling_definitions.nu_tilde(*arguments, 1, w_tilde=seed, **options)           # F + W + the leg + the bond
                        legs = dict(incoming_left='open', incoming_right=BoundaryMessage(plain, tilde=tilde))
                    else:
                        sites, away = slice(1, 3), 0
                        plain = sampling_definitions.mu(*arguments, 1, **options)
                        tilde = sampling_definitions.mu_tilde(*arguments, 1, w_tilde=seed, **options)           # F + W + the bond + the leg
                        legs = dict(incoming_left=BoundaryMessage(plain, tilde=np.moveaxis(tilde, -1, -2)), incoming_right='open')
                    g = ut3_probe_corewise_transpose((B[sites], G[sites]), ww[sites], c[sites], order, **legs)
                    v = tuple(self.rng.standard_normal(A.shape) for A in cores)
                    for A in v:
                        A[away] = 0.0
                    assert_pairs(g, tuple(A[sites] for A in v), pair_with_derivative('probe', cores, v, ww, c, order=order, **{side: 'open'}))

    def test_message_without_some_parts(self):
        """A part that a message does not have is zero: without a tilde part it is a closing vector, and without any the leg is closed with zero."""
        cores, ww = random_cores(self.rng, stack=(2,)), self.rng.standard_normal((3, 4, 4))
        c, a_WC = self.rng.standard_normal((3, 4, 3, 2, 4)), self.rng.standard_normal((4, 2, 3))
        for side in ('left', 'right'):
            for name, message, vector in [('no tilde', BoundaryMessage(a_WC), a_WC), ('empty', BoundaryMessage(), np.zeros(3))]:
                with self.subTest(name, side=side):
                    g = ut3_probe_corewise_transpose(cores, ww, c, **{'incoming_' + side: message})
                    assert_transpose(self.rng, 'probe', g, cores, ww, c, (3,), **{side: vector})

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the cores and the closing vectors fit each other."""
        cores = random_cores(self.rng, stack=(2,))
        ww, jets, c = np.ones((3, 3, 4)), np.ones((3, 2, 3, 4)), np.ones((3, 3, 2, 4))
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
            ('order not a tuple',          jets,        np.ones((3, 2, 3, 2, 4)), dict(order=1),            TypeError,  'order'),
            ('vectors for other modes',    ww[:2],      c,                     {},                          ValueError, 'ww'),
            ('vectors of another width',   ww[..., :3], c,                     {},                          ValueError, 'ww'),
            ('vectors not packed',         list(ww),    c,                     {},                          TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_probe_corewise_transpose(cores, its_ww, its_c, **options)
        tilde = BoundaryMessage(np.ones((3, 2, 3)), tilde=np.ones((3, 1, 3)))                   # the tilde part for another stack
        for name, (its_cores, options, error, named) in {**misfits(cores),
                                                         'left tilde part':  (cores, dict(incoming_left=tilde), ValueError, 'incoming_left'),
                                                         'right tilde part': (cores, dict(incoming_right=tilde), ValueError, 'incoming_right')}.items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3_probe_corewise_transpose(its_cores, ww, c, **options)


if __name__ == '__main__':
    unittest.main()
