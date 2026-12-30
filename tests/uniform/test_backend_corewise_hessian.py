# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's Hessian of a sampling function in the cores of a uniform T3, applied to a direction of the cores.

These functions take the cores ``(B, G) = (tucker_supercore, tt_supercore)`` and neither masks nor mode sizes: every slot is real, and every mode has the
size ``N``. So the inputs here are T3s of one mode size, whose cores differ. Let ``z(B, G)`` be what is sampled of the tensor with these cores: its
entries at multi-indices, its values at one vector for each mode (``apply``), or its contractions with a vector in every mode but one (``probe``). For
fixed numbers ``c`` of the form of ``z``, the sum of products ``phi(B, G) = <c, z(B, G)>`` is a function of the cores. Each function here gives, for a
direction ``(dB, dG)``,

    the derivative, at e = 0, of the gradient of phi at (B + e dB, G + e dG).

This holds for each direction of a stack ``K`` and each element of the stack ``C`` of the T3. The sum runs over the samples too; with
``sum_over_samples=False`` it does not, and there is a result for each. The expected values are those of the library's dense definitions.
That is slow, so a stack is compared at one place (``places``), and the tests of legs and of jets have T3s of two modes.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox.backend.sampling.ut3_sampling import ut3_apply_corewise_hessian, ut3_entries_corewise_hessian, ut3_probe_corewise_hessian

INPUTS = {                                  # the number of modes, the stacks C, K and W, and the width n
    'no stack, one sample':         (3, (), (), (), 2),
    'four modes':                   (4, (), (), (3,), 2),
    'no samples':                   (3, (2,), (3,), (0,), 2),
    'two axes of directions':       (3, (), (3, 4), (5,), 2),
    'two axes of T3s':              (3, (3, 4), (), (), 2),
    'all three stacks':             (3, (4,), (3,), (5, 2), 2),
    'two axes of each':             (3, (5, 3), (3, 4), (4, 2), 2),
    'one mode':                     (1, (4,), (3,), (5,), 2),
    'Tucker ranks above the modes': (3, (), (), (3,), 5),
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C, K and W
    'a point and a direction':          ((1,), (2,), (4,), (), (4,)),
    'fewer coefficients than returned': ((3,), (2,), (4,), (), (4,)),
    'more coefficients than returned':  ((1,), (3,), (4,), (), (4,)),
    'two variables, two sample axes':   ((1, 2), (2, 3), (4,), (), (4, 2)),
    'order zero, which keeps its axis': ((0,), (2,), (4,), (), ()),
    'one T3, one direction':            ((2,), (2,), (), (), (4,)),
    'directions at one T3':             ((1, 2), (2, 3), (), (3,), (4,)),
}

LEGS = {                                    # the tests of the boundary legs: the number of modes, and the stacks C, K and W
    'all three stacks':     (2, (4,), (3,), (5,)),
    'a stack, one sample':  (2, (4,), (), ()),
    'one mode, no stack':   (1, (), (), (4,)),
}


def places(stack):
    """The places of a stack that are compared with the dense definition, which is slow: the last but one in each axis, or both of a stack of two. The
    elements differ, so one that has the result of another place is wrong there. With three or more in an axis it is neither the first nor the last. And
    for two axes of different sizes ``n, m`` read in the wrong order, place ``(n-2, m-2)`` gets the result of another: ``(n-2) m + (m-2)`` is
    ``(m-2) n + (n-2)`` only for ``n = m``."""
    return list(np.ndindex(*stack)) if np.prod(stack) <= 2 else [tuple(size - 2 for size in stack)]


def random_cores(rng, d=3, stack=(), n=2):
    """Supercores on which every slot is real: ``d`` modes of size 4, bonds and boundary legs of size 3."""
    x, _ = ref.random_t3(rng, shape=(4,) * d, stack=stack, n=n, r=3, N=4, junk=1.0)
    return x.supercores


def random_directions(rng, cores, K=()):
    """A stack ``K`` of directions ``(dB, dG)`` at each element of the stack of ``cores``."""
    return tuple(rng.standard_normal(S.shape[:1] + K + S.shape[1:]) for S in cores)


def at(boundary, e):
    """What closes a leg of stack element ``e``: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[(...,) + e + (slice(None),)]


def arguments(kind, cores, sample, c, core_directions, s=(), order=(), left='ones', right='ones'):
    """The arguments of the dense definitions for place ``s`` of the stack ``K + C``.

    The definitions take a frame ``(D, U, L, R)`` and the centers of its base point; a T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)`` with
    the centers ``(B, G)``. They take ``c`` as ``w_tilde``, with every jet axis turned round."""
    e = s[len(s) - (cores[0].ndim - 3):]
    B, G = (list(S[(slice(None),) + e]) for S in cores)
    directions = tuple(list(S[(slice(None),) + s]) for S in core_directions)
    samples = sample.ndim - 1 if kind == 'entries' else sample.ndim - 2 - len(order)
    place = (slice(None, None, -1),) * len(order) + (slice(None),) * samples + e                            # in F + W + C
    w_tilde = [c_i[place] for c_i in c] if kind == 'probe' else c[place]
    return (kind, (B, G, G, G), list(sample)), dict(order=order, centers=(B, G), core_directions=directions, w_tilde=w_tilde,
                                                    incoming_left=at(left, e), incoming_right=at(right, e))


def assert_is_hessian(blocks, kind, cores, sample, c, core_directions, order=(), left='ones', right='ones'):
    """``blocks`` are, at the ``places`` of the stack ``K + C``, the Hessian of ``<c, z>`` applied to the direction, by the dense definition
    ``Kp``."""
    for s in places(core_directions[0].shape[1:-2]):
        args, options = arguments(kind, cores, sample, c, core_directions, s, order, left, right)
        for actual, expected in zip(blocks, sampling_definitions.Kp(*args, **options)):
            assert_close(actual[(slice(None),) + s], np.stack(expected), scale=max(1.0, np.abs(expected).max()))      # zero where there is no sample


def zero_but_at(array, w, axis):
    """``array`` with zeros at every sample but ``w``, where ``axis`` is the first sample axis. With this for ``c``, the sum over the samples is the term
    of sample ``w``."""
    place, out = (slice(None),) * axis + w, np.zeros_like(array)
    out[place] = array[place]
    return out


def cut_in_three(rng, kind, order=(), K=()):
    """A stack of T3s of four modes with samples, ``c`` and directions; the same for its two middle modes alone; and what the two outer modes send to
    those. Returns the arguments of the whole, those of the middle, and the two messages.

    The middle cores meet the outer modes only at the two cut bonds, so ``<c, z>``, as a function of the middle cores, and its derivative along the
    direction depend on an outer mode only through four vectors over its bond, polynomials in the jet variables. These are the parts of a message: the
    outer mode contracted with its sample (``plain``), the derivative of that along the direction (``dot``), and for a probe the same two with the outer
    mode's ``c`` in place of its sample (``tilde``, ``tilde_dot``). They are the sampling variables ``mu`` and ``nu_L`` of the dense definitions, computed
    at the ``places`` that are compared. Every other number holds junk: other places, and the parts that ``apply`` and ``entries`` do not read."""
    (B, G), F, W = random_cores(rng, 4, (3,)), tuple(n + 1 for n in order), (5,)
    dB, dG = random_directions(rng, (B, G), K)
    sample = rng.integers(0, 4, (4,) + W) if kind == 'entries' else rng.standard_normal((4,) + F + W + (4,))
    c = rng.standard_normal((4,) + F + W + (3, 4)) if kind == 'probe' else rng.standard_normal(F + W + (3,))

    messages = []
    for variable, site in [('mu', 1), ('nu_L', 2)]:                                  # what arrives at mode 1 from the left, at mode 2 from the right
        parts = {part: 1e3 * rng.standard_normal(F + W + stack + (3, 3)) for part, stack in dict(plain=(), dot=K, tilde=(), tilde_dot=K).items()}
        for s in places(K + (3,)):
            args, options = arguments(kind, (B, G), sample, c, (dB, dG), s, order)
            for part, array in parts.items():
                if kind == 'probe' or part in ('plain', 'dot'):
                    name = variable if part == 'plain' else variable + '_' + part
                    at_s = s if part in ('dot', 'tilde_dot') else s[-1:]
                    array[(...,) + at_s + (slice(None),)] = getattr(sampling_definitions, name)(*args, site, **options)
        messages.append(BoundaryMessage(**parts))

    middle = ((B[1:3], G[1:3]), sample[1:3], c[1:3] if kind == 'probe' else c, (dB[1:3], dG[1:3]))
    return ((B, G), sample, c, (dB, dG)), middle, messages


def assert_is_middle_of_hessian(blocks, kind, cores, sample, c, core_directions, order=()):
    """``blocks``, of the two middle modes, are the middle part of the Hessian of the whole T3 of four modes applied to the direction."""
    for s in places(core_directions[0].shape[1:-2]):
        args, options = arguments(kind, cores, sample, c, core_directions, s, order)
        for actual, expected in zip(blocks, sampling_definitions.Kp(*args, **options)):
            assert_close(actual[(slice(None),) + s], np.stack(expected[1:3]))


def misfits(kind):
    """Cores of three modes with a stack ``(2,)``, four samples, ``c`` and one direction at each T3, which fit; and changes of them, each wrong in one
    respect, with the error and the name each is refused with."""
    B, G = random_cores(np.random.default_rng(0), stack=(2,))
    ww, index, good = np.ones((3, 4, 4)), np.zeros((3, 4), dtype=int), np.ones((4, 2, 3))
    c = np.ones((3, 4, 2, 4)) if kind == 'probe' else np.ones((4, 2))
    changes = [
        ('cores of another number of modes', dict(cores=(B, G[:2])),                      ValueError, 'cores'),
        ('cores of another stack',           dict(cores=(B, G[:, :1])),                   ValueError, 'cores'),
        ('cores of a ragged T3',             dict(cores=(list(B), list(G))),              TypeError, 'tucker_supercore'),
        ('directions of another width n',    dict(core_directions=(B[:, :, :1], G[:, :, :, :1])),               ValueError, 'core_directions'),
        ('directions without the stack',     dict(core_directions=(B[:, 0], G[:, 0])),    ValueError, 'core_directions'),
        ('two stacks K',                     dict(core_directions=(np.stack([B] * 3, 1), np.stack([G] * 4, 1))), ValueError, 'core_directions'),
        ('c for other samples',              dict(c=c[:, :3] if kind == 'probe' else c[:3]), ValueError, 'c'),
        ('c for a stack K',                  dict(c=np.ones((3, 4, 3, 2, 4)) if kind == 'probe' else np.ones((4, 3, 2))), ValueError, 'c'),
        ('c without an open leg',            dict(incoming_left='open'),                  ValueError, 'c'),
        ('left vector too short',            dict(incoming_left=np.ones(2)),              ValueError, 'incoming_left'),
        ('right vector too short',           dict(incoming_right=np.ones(2)),             ValueError, 'incoming_right'),
        ('left vectors without W',           dict(incoming_left=np.ones((2, 3))),         ValueError, 'incoming_left'),
        ('right vectors without C',          dict(incoming_right=np.ones((4, 3))),        ValueError, 'incoming_right'),
    ]
    for side in ('incoming_left', 'incoming_right'):
        for part in ('plain', 'dot', 'tilde', 'tilde_dot') if kind == 'probe' else ('plain', 'dot'):
            parts = {**dict(plain=good, dot=good, tilde=good, tilde_dot=good), part: good[:1]}
            changes.append(('%s of one sample, %s' % (part, side), {side: BoundaryMessage(**parts)}, ValueError, side))
    if kind == 'entries':
        changes += [
            ('an index without a mode',      dict(index=index[:2]),                       ValueError, 'index'),
            ('a coordinate N',               dict(index=np.array([[0] * 4, [0] * 4, [0, 4, 0, 0]])),  IndexError, 'index'),
            ('a coordinate -N - 1',          dict(index=np.array([[0] * 4, [0, -5, 0, 0], [0] * 4])), IndexError, 'index'),
            ('an index of real numbers',     dict(index=index.astype(float)),             ValueError, 'index'),
        ]
    else:
        changes += [
            ('vectors of another width',     dict(ww=ww[..., :3]),                        ValueError, 'ww'),
            ('vectors not packed',           dict(ww=list(ww)),                           TypeError, 'ww'),
            ('order not a tuple',            dict(order=1),                               TypeError, 'order'),
        ]
    return dict(cores=(B, G), c=c, core_directions=(B, G), **(dict(index=index) if kind == 'entries' else dict(ww=ww))), changes


class TestUt3EntriesCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def draw(self, d, C, K, W, n=2, legs=()):
        """Cores, samples, ``c`` and directions. ``legs``: the axes of the open legs."""
        cores = random_cores(self.rng, d, C, n)
        return cores, self.rng.integers(0, 4, (d,) + W), self.rng.standard_normal(W + C + legs), random_directions(self.rng, cores, K)

    def test_definition(self):
        """The Hessian of phi = sum_w c_w T[i_w], applied to each direction at each T3."""
        for name, (d, C, K, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, index, c, v = self.draw(d, C, K, W, n)
                dB, dG = ut3_entries_corewise_hessian(cores, index, c, v)
                self.assertEqual((dB.shape, dG.shape), ((d,) + K + C + (n, 4), (d,) + K + C + (3, n, 3)))
                assert_is_hessian((dB, dG), 'entries', cores, index, c, v)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and stack element; or it is open, an axis of z and of c at the end, the left
        one first."""
        for case, (d, C, K, W) in LEGS.items():
            (a, b), (a_WC, b_WC) = (self.rng.standard_normal((2,) + stack + (3,)) for stack in ((), W + C))
            for name, left, right, axes in [
                ('one vector', a, b, ()),
                ('a vector for each', a_WC, b_WC, ()),
                ('left open', 'open', b_WC, (3,)),
                ('right open', a_WC, 'open', (3,)),
                ('both open', 'open', 'open', (3, 3)),
            ]:
                with self.subTest(case, legs=name):
                    cores, index, c, v = self.draw(d, C, K, W, legs=axes)
                    blocks = ut3_entries_corewise_hessian(cores, index, c, v, incoming_left=left, incoming_right=right)
                    assert_is_hessian(blocks, 'entries', cores, index, c, v, (), left, right)

    def test_one_for_each_sample(self):
        """sum_over_samples=False: the term of each sample, with the sample stack in front, W + K + C."""
        a_WC, b_WC = self.rng.standard_normal((2, 5, 4, 3))
        for name, W, K, left, right, axes in [
            ('a vector for each', (5,), (3,), a_WC, b_WC, ()),
            ('both open', (3, 5), (), 'open', 'open', (3, 3)),
            ('one sample', (), (3,), 'ones', 'ones', ()),
        ]:
            with self.subTest(legs=name):
                cores, index, c, v = self.draw(3, (4,), K, W, legs=axes)
                blocks = ut3_entries_corewise_hessian(cores, index, c, v, sum_over_samples=False, incoming_left=left, incoming_right=right)
                self.assertEqual(blocks[0].shape, (3,) + W + K + (4,) + (2, 4))
                for w in places(W):
                    of_w = tuple(A[(slice(None),) + w] for A in blocks)
                    assert_is_hessian(of_w, 'entries', cores, index, zero_but_at(c, w, 0), v, (), left, right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the middle part of the Hessian of the whole. With
        sum_over_samples=False the results of the samples add up to it."""
        whole, middle, (left, right) = cut_in_three(self.rng, 'entries', (), (4,))
        blocks, each = (ut3_entries_corewise_hessian(*middle, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        for summed in (True, False))
        for name, of_middle in [('summed', blocks), ('one for each sample', [A.sum(axis=1) for A in each])]:
            with self.subTest(name):
                assert_is_middle_of_hessian(of_middle, 'entries', *whole)

    def test_part_left_out_of_a_message_is_zero(self):
        """A message without one of its parts has the result of the message with zeros there."""
        cores, index, c, v = self.draw(2, (), (), (5,))
        for side in ('incoming_left', 'incoming_right'):
            parts = {part: self.rng.standard_normal((5, 3)) for part in ('plain', 'dot')}
            for part in parts:
                with self.subTest(side, part=part):
                    without, zeros = {**parts, part: None}, {**parts, part: np.zeros_like(parts[part])}
                    actual, expected = (ut3_entries_corewise_hessian(cores, index, c, v, **{side: BoundaryMessage(**given)})
                                        for given in (without, zeros))
                    for A, E in zip(actual, expected):
                        assert_close(A, E)

    def test_refuses_what_does_not_fit(self):
        """Cores, samples, c, directions and boundary vectors that do not fit each other."""
        good, changes = misfits('entries')
        ut3_entries_corewise_hessian(**good)
        for name, change, error, named in changes:
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3_entries_corewise_hessian(**{**good, **change})


class TestUt3ApplyCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def draw(self, d, C, K, W, n=2, F_in=(), F=(), legs=()):
        """Cores, samples, ``c`` and directions. ``F_in``: the jet sizes stored; ``F``: those returned; ``legs``: the axes of the open legs."""
        cores = random_cores(self.rng, d, C, n)
        return (cores, self.rng.standard_normal((d,) + F_in + W + (4,)), self.rng.standard_normal(F + W + C + legs),
                random_directions(self.rng, cores, K))

    def test_definition(self):
        """The Hessian of phi = sum_w c_w T(w_0, ..., w_{d-1}), applied to each direction at each T3."""
        for name, (d, C, K, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, ww, c, v = self.draw(d, C, K, W, n)
                dB, dG = ut3_apply_corewise_hessian(cores, ww, c, v)
                self.assertEqual((dB.shape, dG.shape), ((d,) + K + C + (n, 4), (d,) + K + C + (3, n, 3)))
                assert_is_hessian((dB, dG), 'apply', cores, ww, c, v)

    def test_jets(self):
        """With z the Taylor coefficients of T(w_0(s), ..., w_{d-1}(s)): <c, z> sums over them too, c in the order of z."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                cores, ww, c, v = self.draw(2, C, K, W, F_in=F_in, F=tuple(n + 1 for n in order))
                assert_is_hessian(ut3_apply_corewise_hessian(cores, ww, c, v, order), 'apply', cores, ww, c, v, order)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and stack element; or it is open, an axis of z and of c at the end, the left
        one first."""
        for order, (case, (d, C, K, W)) in product([(), (1,)], LEGS.items()):
            F = tuple(n + 1 for n in order)
            (a, b), (a_WC, b_WC) = (self.rng.standard_normal((2,) + stack + (3,)) for stack in ((), W + C))
            for name, left, right, axes in [
                ('one vector', a, b, ()),
                ('a vector for each', a_WC, b_WC, ()),
                ('left open', 'open', b_WC, (3,)),
                ('right open', a_WC, 'open', (3,)),
                ('both open', 'open', 'open', (3, 3)),
            ]:
                with self.subTest(case, order=order, legs=name):
                    cores, ww, c, v = self.draw(d, C, K, W, F_in=F, F=F, legs=axes)
                    blocks = ut3_apply_corewise_hessian(cores, ww, c, v, order, incoming_left=left, incoming_right=right)
                    assert_is_hessian(blocks, 'apply', cores, ww, c, v, order, left, right)

    def test_one_for_each_sample(self):
        """sum_over_samples=False: the term of each sample, with the sample stack in front, W + K + C."""
        a_WC, b_WC = self.rng.standard_normal((2, 5, 4, 3))
        for order, (name, W, K, left, right, axes) in product([(), (1,)], [
            ('a vector for each', (5,), (3,), a_WC, b_WC, ()),
            ('both open', (3, 5), (), 'open', 'open', (3, 3)),
            ('one sample', (), (3,), 'ones', 'ones', ()),
        ]):
            with self.subTest(legs=name, order=order):
                F = tuple(n + 1 for n in order)
                cores, ww, c, v = self.draw(3, (4,), K, W, F_in=F, F=F, legs=axes)
                blocks = ut3_apply_corewise_hessian(cores, ww, c, v, order, sum_over_samples=False, incoming_left=left, incoming_right=right)
                self.assertEqual(blocks[0].shape, (3,) + W + K + (4,) + (2, 4))
                for w in places(W):
                    of_w = tuple(A[(slice(None),) + w] for A in blocks)
                    assert_is_hessian(of_w, 'apply', cores, ww, zero_but_at(c, w, len(order)), v, order, left, right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the middle part of the Hessian of the whole. With
        sum_over_samples=False the results of the samples add up to it."""
        for order in [(), (1,)]:
            whole, middle, (left, right) = cut_in_three(self.rng, 'apply', order, (4,))
            blocks, each = (ut3_apply_corewise_hessian(*middle, order=order, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                            for summed in (True, False))
            for name, of_middle in [('summed', blocks), ('one for each sample', [A.sum(axis=1) for A in each])]:
                with self.subTest(name, order=order):
                    assert_is_middle_of_hessian(of_middle, 'apply', *whole, order)

    def test_part_left_out_of_a_message_is_zero(self):
        """A message without one of its parts has the result of the message with zeros there."""
        cores, ww, c, v = self.draw(2, (), (), (5,), F_in=(2,), F=(2,))
        for side in ('incoming_left', 'incoming_right'):
            parts = {part: self.rng.standard_normal((2, 5, 3)) for part in ('plain', 'dot')}
            for part in parts:
                with self.subTest(side, part=part):
                    without, zeros = {**parts, part: None}, {**parts, part: np.zeros_like(parts[part])}
                    actual, expected = (ut3_apply_corewise_hessian(cores, ww, c, v, order=(1,), **{side: BoundaryMessage(**given)})
                                        for given in (without, zeros))
                    for A, E in zip(actual, expected):
                        assert_close(A, E)

    def test_refuses_what_does_not_fit(self):
        """Cores, samples, c, directions and boundary vectors that do not fit each other."""
        good, changes = misfits('apply')
        ut3_apply_corewise_hessian(**good)
        for name, change, error, named in changes:
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3_apply_corewise_hessian(**{**good, **change})


class TestUt3ProbeCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def draw(self, d, C, K, W, n=2, F_in=(), F=(), mode_and_legs=(4,)):
        """Cores, samples, ``c`` and directions. ``F_in``: the jet sizes stored; ``F``: those returned; ``mode_and_legs``: the mode axis of ``c``, between
        the axes of the open legs."""
        cores = random_cores(self.rng, d, C, n)
        return (cores, self.rng.standard_normal((d,) + F_in + W + (4,)), self.rng.standard_normal((d,) + F + W + C + mode_and_legs),
                random_directions(self.rng, cores, K))

    def test_definition(self):
        """The Hessian of phi = sum_w sum_i c_wi . T(w_0, ..., w_{i-1}, . , w_{i+1}, ..., w_{d-1}), applied to each direction at each T3."""
        for name, (d, C, K, W, n) in INPUTS.items():
            with self.subTest(name):
                cores, ww, c, v = self.draw(d, C, K, W, n)
                dB, dG = ut3_probe_corewise_hessian(cores, ww, c, v)
                self.assertEqual((dB.shape, dG.shape), ((d,) + K + C + (n, 4), (d,) + K + C + (3, n, 3)))
                assert_is_hessian((dB, dG), 'probe', cores, ww, c, v)

    def test_jets(self):
        """With z the Taylor coefficients of each probe: <c, z> sums over them too, c in the order of z."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                cores, ww, c, v = self.draw(2, C, K, W, F_in=F_in, F=tuple(n + 1 for n in order))
                assert_is_hessian(ut3_probe_corewise_hessian(cores, ww, c, v, order), 'probe', cores, ww, c, v, order)

    def test_boundary_legs(self):
        """Each leg is closed with one vector, or with one for each sample and stack element; or it is open, an axis of the probes and of c, the left one
        before the mode and the right one after it."""
        for order, (case, (d, C, K, W)) in product([(), (1,)], LEGS.items()):
            F = tuple(n + 1 for n in order)
            (a, b), (a_WC, b_WC) = (self.rng.standard_normal((2,) + stack + (3,)) for stack in ((), W + C))
            for name, left, right, axes in [
                ('one vector', a, b, (4,)),
                ('a vector for each', a_WC, b_WC, (4,)),
                ('left open', 'open', b_WC, (3, 4)),
                ('right open', a_WC, 'open', (4, 3)),
                ('both open', 'open', 'open', (3, 4, 3)),
            ]:
                with self.subTest(case, order=order, legs=name):
                    cores, ww, c, v = self.draw(d, C, K, W, F_in=F, F=F, mode_and_legs=axes)
                    blocks = ut3_probe_corewise_hessian(cores, ww, c, v, order, incoming_left=left, incoming_right=right)
                    assert_is_hessian(blocks, 'probe', cores, ww, c, v, order, left, right)

    def test_one_for_each_sample(self):
        """sum_over_samples=False: the term of each sample, with the sample stack in front, W + K + C."""
        a_WC, b_WC = self.rng.standard_normal((2, 5, 4, 3))
        for order, (name, W, K, left, right, axes) in product([(), (1,)], [
            ('a vector for each', (5,), (3,), a_WC, b_WC, (4,)),
            ('both open', (3, 5), (), 'open', 'open', (3, 4, 3)),
            ('one sample', (), (3,), 'ones', 'ones', (4,)),
        ]):
            with self.subTest(legs=name, order=order):
                F = tuple(n + 1 for n in order)
                cores, ww, c, v = self.draw(3, (4,), K, W, F_in=F, F=F, mode_and_legs=axes)
                blocks = ut3_probe_corewise_hessian(cores, ww, c, v, order, sum_over_samples=False, incoming_left=left, incoming_right=right)
                self.assertEqual(blocks[0].shape, (3,) + W + K + (4,) + (2, 4))
                for w in places(W):
                    of_w = tuple(A[(slice(None),) + w] for A in blocks)
                    assert_is_hessian(of_w, 'probe', cores, ww, zero_but_at(c, w, 1 + len(order)), v, order, left, right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the middle part of the Hessian of the whole. With
        sum_over_samples=False the results of the samples add up to it."""
        for order in [(), (1,)]:
            whole, middle, (left, right) = cut_in_three(self.rng, 'probe', order, (4,))
            blocks, each = (ut3_probe_corewise_hessian(*middle, order=order, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                            for summed in (True, False))
            for name, of_middle in [('summed', blocks), ('one for each sample', [A.sum(axis=1) for A in each])]:
                with self.subTest(name, order=order):
                    assert_is_middle_of_hessian(of_middle, 'probe', *whole, order)

    def test_part_left_out_of_a_message_is_zero(self):
        """A message without one of its parts has the result of the message with zeros there."""
        cores, ww, c, v = self.draw(2, (), (), (5,), F_in=(2,), F=(2,))
        for side in ('incoming_left', 'incoming_right'):
            parts = {part: self.rng.standard_normal((2, 5, 3)) for part in ('plain', 'dot', 'tilde', 'tilde_dot')}
            for part in parts:
                with self.subTest(side, part=part):
                    without, zeros = {**parts, part: None}, {**parts, part: np.zeros_like(parts[part])}
                    actual, expected = (ut3_probe_corewise_hessian(cores, ww, c, v, order=(1,), **{side: BoundaryMessage(**given)})
                                        for given in (without, zeros))
                    for A, E in zip(actual, expected):
                        assert_close(A, E)

    def test_refuses_what_does_not_fit(self):
        """Cores, samples, c, directions and boundary vectors that do not fit each other."""
        good, changes = misfits('probe')
        ut3_probe_corewise_hessian(**good)
        for name, change, error, named in changes:
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3_probe_corewise_hessian(**{**good, **change})


if __name__ == '__main__':
    unittest.main()
