# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``sampling_variables(..., chunk_ndim=k)``: the first ``len(W) - k`` sample axes are run in sequence.

The statement tested: the call with ``chunk_ndim=k`` is the plain call, output by output, in values (to rounding), shapes and
dtypes, for every ``k`` from 0 to beyond ``len(W)``. The plain call does not use the code under test, and is itself checked
against the dense reference elsewhere. The cases are those of the stacked and the uniform engine tests (every size different
from its neighbours, ranks below the padded widths, junk in the padding). numpy; under jax, ``tests/test_dispatch.py``.
"""
import os
import sys
import unittest

import numpy as np

import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, HeldVariables

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sampling_stacks as stacked
import test_sampling_uniform as uniform

KINDS = ('probe', 'apply', 'entries')
CALLS = ('_manifold', '_corewise')
C, K = (2,), (3,)


def ragged_case(kind, call, W, C=C, K=K, order=(2,), seed=0):
    case = stacked.Case(kind, C, K, W, order if kind != 'entries' else (), call, seed)
    case.ends = dict(left=(stacked.rL[0], stacked.rR[0]), right=(stacked.rR[-1], stacked.rL[-1]))
    return case, case.at, tuple(case.sample)


def uniform_case(kind, call, W, C=C, K=K, order=(2,), seed=0):
    """Padded wider than the ranks, which vary over ``C``; with no variation at the ends, where a leg must have one size."""
    order = order if kind != 'entries' else ()
    case = uniform.UniformCase(kind, C, K, True, False, order, (2,) * len(order) or None, call, W=W, seed=seed)
    case.ends = dict(left=(uniform.rL[0], uniform.rR[0]), right=(uniform.rR[-1], uniform.rL[-1]))
    return case, case.frame, case.sample


MAKERS = (ragged_case, uniform_case)


def arrays_of(value):
    if isinstance(value, BoundaryMessage):
        value = value.parts
    if value is None:
        return [None]
    if isinstance(value, (tuple, list)):
        return [array for item in value for array in arrays_of(item)]
    return [value]


class InSequence(unittest.TestCase):

    def assert_same(self, got, plain, label):
        if isinstance(plain, (tuple, BoundaryMessage)):     # else an array, or numpy's scalar for one with no axes
            self.assertIs(type(got), type(plain), label)
        got, plain = arrays_of(got), arrays_of(plain)
        self.assertEqual(len(got), len(plain), label)
        for a, b in zip(got, plain):
            self.assertEqual(a is None, b is None, label)
            if b is not None:
                self.assertEqual((np.shape(a), a.dtype), (np.shape(b), b.dtype), label)
                self.assertLessEqual(np.linalg.norm(np.ravel(a - b)), 1e-12 * np.linalg.norm(np.ravel(b)), label)

    def check(self, kind, frame, sample, want, len_W, **arguments):
        """Every ``k`` against the plain call, whose outputs are returned."""
        plain = sv.sampling_variables(kind, frame, sample, want, **arguments)
        self.assertGreater(sum(np.linalg.norm(np.ravel(a)) for a in arrays_of(plain) if a is not None), 0)
        for k in range(len_W + 2):
            got = sv.sampling_variables(kind, frame, sample, want, chunk_ndim=k, **arguments)
            for name, a, b in zip(want, got, plain):
                self.assert_same(a, b, '%s chunk_ndim=%d' % (name, k))
        return dict(zip(want, plain))


class TestTheIdentity(InSequence):

    def test_every_variable(self):
        """Every name of a call (the echoed sample among them), with ``K``, ``C`` and a line at jet shape ``(2,)``."""
        for make in MAKERS:
            for kind in KINDS:
                for call, W in zip(CALLS * 2, ((4,), (4, 2), (4, 2), (2, 3, 2))):
                    case, frame, sample = make(kind, call, W)
                    for summed in (True, False):
                        with self.subTest(make=make.__name__, kind=kind, call=call, W=W, sum_over_samples=summed):
                            self.check(kind, frame, sample, tuple(sv._names(kind, call)), len(W), sum_over_samples=summed,
                                       **case.arguments())

    def test_other_stacks_and_jets(self):
        for make in MAKERS:
            for kind in KINDS:
                for C_, K_, order in (((), (), ()), ((2, 3), (), (1, 1)), ((), (2, 3), ())):
                    with self.subTest(make=make.__name__, kind=kind, C=C_, K=K_, order=order):
                        case, frame, sample = make(kind, '_manifold', (4, 2), C_, K_, order)
                        self.check(kind, frame, sample, ('f', 'z', 'g', 'JtJp', 'Kp', 'Jp', 'mu'), 2, **case.arguments())

    def test_ranks_that_vary_over_the_stack(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                order = (2,) if kind != 'entries' else ()
                case = uniform.UniformCase(kind, (3,), (2,), True, True, order, order or None, '_manifold', W=(4, 2))
                self.check(kind, case.frame, case.sample, case.names(), 2, **case.arguments())

    def test_a_right_basis_padded_wider_than_the_left(self):
        """There a direction ``G_dot`` comes in, and ``Kp`` goes out, in the layout of the point's cores, ``max(rL, rR)`` wide."""
        case, (D, U, L, R, shape, (down, up, left, right)), sample = uniform_case('probe', '_manifold', (4, 2))
        wide = lambda A, *axes: np.pad(A, [(0, 2 if k - A.ndim in axes else 0) for k in range(A.ndim)])
        frame = (D, wide(U, -1), L, wide(R, -3, -1), shape, (down, up, left, wide(right, -1)))
        arguments = case.arguments()
        (V, H), (Vc, Hc), (D_dot, G_dot) = (arguments.pop(name) for name in ('coordinates', 'centers', 'core_directions'))
        plain = self.check('probe', frame, sample, ('z', 'Kp', 'JtJp'), 2, **arguments, coordinates=(V, wide(H, -1)),
                           centers=(Vc, wide(Hc, -1)), core_directions=(D_dot, wide(G_dot, -3, -1)))
        self.assertEqual(plain['Kp'][1].shape[-1], R.shape[-1] + 2)

    def test_a_sequence_of_length_one_and_an_empty_one(self):
        for make in MAKERS:
            for W in ((1, 4), (1,), (4, 1)):
                with self.subTest(make=make.__name__, W=W):
                    case, frame, sample = make('probe', '_manifold', W)
                    self.check('probe', frame, sample, ('f', 'g', 'z', 'Kp'), len(W), **case.arguments())
            case, frame, sample = make('apply', '_manifold', (0, 4))
            for k in range(3):
                f, z = sv.sampling_variables('apply', frame, sample, ('f', 'z'), chunk_ndim=k, **case.arguments())
                self.assertEqual((f.tolist(), z.shape), ([0.0, 0.0], (3, 0, 4, 2)))

    def test_no_sample_stack(self):
        case, frame, sample = ragged_case('probe', '_manifold', ())
        self.check('probe', frame, sample, ('f', 'g', 'z'), 0, **case.arguments())

    def test_single_precision(self):
        case, frame, sample = ragged_case('probe', '_manifold', (4, 2))
        arguments = dict(case.arguments(), y=[y.astype(np.float32) for y in case.y])
        for k in range(2):
            f, z = sv.sampling_variables('probe', frame, sample, ('f', 'z'), chunk_ndim=k, **arguments)
            self.assertEqual({f.dtype, z[0].dtype}, {np.dtype(np.float32)})


class TestWhatIsSliced(InSequence):

    def test_data_shared_by_a_stack_and_by_the_samples(self):
        """Axes of 1 that broadcast: a ``C`` axis of ``y``; ``W`` and ``C`` axes of the full weight, one at a time."""
        W = (4, 2)
        for make in MAKERS:
            for kind in KINDS:
                case, frame, sample = make(kind, '_manifold', W)
                arguments = case.arguments()
                first = case.m + (make is uniform_case and kind == 'probe')             # W's first axis in y

                def ones(value, *axes):
                    cut = lambda a: a[tuple(slice(0, 1) if j in axes else slice(None) for j in range(a.ndim))]
                    return [cut(a) for a in value] if isinstance(value, (list, tuple)) else cut(value)
                for y_axes, weight_axes in (((2,), (0,)), ((), (1,)), ((2,), (0, 1)), ((), (0, 1, 2))):
                    with self.subTest(make=make.__name__, kind=kind, y=y_axes, full_weight=weight_axes):
                        shared = dict(arguments, y=ones(arguments['y'], *(first + j for j in y_axes)),
                                      full_weight=ones(arguments['full_weight'], *(first + j for j in weight_axes)))
                        self.check(kind, frame, sample, ('f', 'g', 'JtJp', 'y_norm_sq', 'r_block_norm_sq', 'w_tilde'), 2, **shared)

    def test_held_variables(self):
        """Held variables that keep ``W``, held sums and held blocks, read and wanted; one block of a pair held."""
        for make in MAKERS:
            for kind in KINDS:
                for summed in (True, False):
                    case, frame, sample = make(kind, '_manifold', (4, 2))
                    arguments = dict(case.arguments(), sum_over_samples=summed)
                    names = ('xi', 'mu', 'nu', 'eta', 'r', 'f', 'V_tilde', 'H_tilde', 'Jp', 'g', 'V_tilde_dot')
                    held = dict(zip(names, sv.sampling_variables(kind, frame, sample, names, **arguments)))
                    double = lambda v: tuple(map(double, v)) if isinstance(v, tuple) else 2 * v     # to see that it is read
                    for which, want in ((('xi', 'mu', 'nu', 'eta', 'r'), ('f', 'g', 'Kp', 'r', 'JtJp')),
                                        (('V_tilde',), ('g', 'V_tilde', 'H_tilde')), (('H_tilde', 'f'), ('g', 'f')),
                                        (('g',), ('g', 'z')), (('V_tilde', 'H_tilde'), ('g',)), (('V_tilde_dot',), ('Kp',)),
                                        (('Jp',), ('JtJp', 'Jp_norm_sq', 'Jp'))):
                        with self.subTest(make=make.__name__, kind=kind, sum_over_samples=summed, held=which):
                            self.check(kind, frame, sample, want, 2, **arguments,
                                       held=HeldVariables(**{name: double(held[name]) for name in which}))

    def test_a_transpose(self):
        """The direction stack read off a held seed, with no direction given."""
        for make in MAKERS:
            for kind in KINDS:
                case, frame, sample = make(kind, '_corewise', (4, 2))
                arguments = case.arguments()
                seed, = sv.sampling_variables(kind, frame, sample, ('JtJp_seed',), **arguments)
                with self.subTest(make=make.__name__, kind=kind):
                    self.check(kind, frame, sample, ('JtJp',), 2, order=case.order, held=HeldVariables(JtJp_seed=seed))


class TestTheBoundary(InSequence):

    def message(self, rng, case, side, parts, K_tilde=()):
        """A random incoming message; ``parts`` of ``'plain dot tilde tilde_dot'``."""
        own, other = case.ends[side]                    # the leg's size, and in the other basis (a dot part at a frame)
        if case.call == '_corewise':
            own = other = case.point_ends[side]
        stacks = dict(plain=(), dot=case.K, tilde=K_tilde, tilde_dot=case.K)
        F = tuple(n + 1 for n in case.order)
        return BoundaryMessage(**{part: rng.standard_normal(F + case.W + stacks[part] + case.C + (other if part == 'dot' else own,))
                                  for part in parts.split()})

    def cases(self, call=None):
        for make in MAKERS:
            for kind in KINDS:
                for call_ in CALLS if call is None else (call,):
                    case, frame, sample = make(kind, call_, (4, 2))
                    module = stacked if make is ragged_case else uniform
                    case.point_ends = dict(left=module.rL[0], right=module.rR[-1] if make is ragged_case else module.rL[-1])
                    with self.subTest(make=make.__name__, kind=kind, call=call_):
                        yield kind, case, frame, sample

    def test_open_legs_and_vectors(self):
        rng = np.random.default_rng(1)
        for kind, case, frame, sample in self.cases():
            left, right = (case.ends[side][0] if case.call == '_manifold' else case.point_ends[side] for side in ('left', 'right'))
            names = [name for name in sv._names(kind, case.call)]
            no_data = {name: value for name, value in case.arguments().items() if name not in ('y', 'full_weight')}
            for ends in (dict(incoming_right='open'), dict(incoming_left='open', incoming_right='open')):
                want = tuple(name for name in names if sv._letter(name) in ('mu', 'nu', 'eta', 'xi', 'z', 'Jp')
                             and 'tilde' not in name)
                plain = self.check(kind, frame, sample, want, 2, **no_data, **ends)
                self.check(kind, frame, sample, tuple(names), 2, **dict(no_data, y=plain['z'], held=HeldVariables(
                    r=plain['z'])), **ends)             # the seed and what is made from it, a held value with legs
            a, b = rng.standard_normal((4, 2) + C + (left,)), rng.standard_normal(right)
            self.check(kind, frame, sample, tuple(names), 2, **case.arguments(), incoming_left=a, incoming_right=b)

    def test_messages(self):
        rng = np.random.default_rng(2)
        for kind, case, frame, sample in self.cases():
            corewise = case.call == '_corewise'
            arguments = case.arguments()
            if not corewise:
                del arguments['core_directions']        # at a frame a message moves along the coordinates
            parts = 'plain dot tilde' + (' tilde_dot' if corewise else '')
            sent = ('outgoing_left', 'outgoing_right')
            for left, right in ((parts, parts), ('plain', 'plain dot'), ('dot', 'plain tilde')):
                ends = dict(incoming_left=self.message(rng, case, 'left', left),
                            incoming_right=self.message(rng, case, 'right', right))
                self.check(kind, frame, sample, ('z', 'g', 'Jp') + (('Kp',) if corewise else ()) + sent, 2, **arguments, **ends)
            no_data = {name: value for name, value in arguments.items() if name != 'y'}
            ends = dict(incoming_left=self.message(rng, case, 'left', 'plain dot tilde', case.K),
                        incoming_right=self.message(rng, case, 'right', 'plain dot tilde', case.K))
            self.check(kind, frame, sample, ('JtJp', 'Jp') + sent, 2, **no_data, **ends)
            unread = BoundaryMessage(ends['incoming_left'].plain, dot=np.ones(1))       # z does not read the dot part
            self.check(kind, frame, sample, ('z',), 2, **arguments, incoming_left=unread)


class TestWhatIsRefused(InSequence):

    def test_chunk_ndim(self):
        case, frame, sample = ragged_case('probe', '_manifold', (4, 2))
        for wrong, error in ((-1, ValueError), (1.0, TypeError), (True, TypeError), ('all', TypeError)):
            with self.subTest(chunk_ndim=wrong), self.assertRaisesRegex(error, 'chunk_ndim'):
                sv.sampling_variables('probe', frame, sample, ('xi',), order=case.order, chunk_ndim=wrong)

    def test_a_wrong_call_raises_as_the_plain_one(self):
        """In the words of the plain call, about the shapes of the whole call; a size-1 sample axis of a message among them."""
        for make in MAKERS:
            case, frame, sample = make('apply', '_corewise', (4, 2))
            arguments = case.arguments()
            size = stacked.rL[0] if make is ragged_case else uniform.rL[0]
            for what, wrong in (('y', dict(y=case.y[:, :1])), ('weight', dict(full_weight=case.weight[:, :3])),
                                ('message', dict(incoming_left=BoundaryMessage(np.ones((3, 1, 2, 2, size))))),
                                ('held', dict(held=HeldVariables(r=case.y[:, :1])))):
                with self.subTest(make=make.__name__, what=what):
                    messages = []
                    for k in (None, 0, 1):
                        with self.assertRaises(ValueError) as caught:
                            sv.sampling_variables('apply', frame, sample, ('f', 'g'), chunk_ndim=k, **dict(arguments, **wrong))
                        messages.append(str(caught.exception))
                    self.assertEqual(messages, messages[:1] * 3)


if __name__ == '__main__':
    unittest.main()
