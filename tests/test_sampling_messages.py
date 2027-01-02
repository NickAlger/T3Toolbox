# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The messages at the two ends of a chain: what arrives (``incoming_left``, ``incoming_right``) and what a piece sends
(``outgoing_left``, ``outgoing_right``).

The statement tested is the meaning of a message: a chain cut in two, each piece sampled with what the other sends, gives
the whole. The whole is one call with no message, so it does not use the code under test; the direction and the seed are
in both pieces, so every part of a message matters. Ragged and uniform, with stacks ``W``, ``K`` and ``C`` and with jets.
"""
import unittest

import numpy as np

from _masking_caller import masked_sampling_variables, orthogonal_representations, uniform_t3
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.manifold as t3m
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage as Message

N, n, r, D, CUT = (4, 5, 3, 4), (3, 2, 3, 2), (2, 3, 4, 3, 2), 4, 2
W, K = (5,), (2,)
LEFT, RIGHT = slice(0, CUT), slice(CUT, D)


def flat(x):
    return np.concatenate([flat(y) for y in x]) if isinstance(x, (tuple, list)) else np.ravel(x)


class Case:
    """A point, a direction, samples and seeds on one layer, whole; and the arguments of a call on some of its sites."""

    def __init__(self, kind, call, order, C, uniform, seed=0, W=W):
        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        self.kind, self.call, self.order, self.uniform = kind, call, order, uniform
        F = tuple(a + 1 for a in order)
        x = t3.TuckerTensorTrain.randn(N, n, r, stack_shape=C)
        self.shape, self.masks = N, None
        self.legs = (5, 5) if uniform else (r[0], r[-1])                    # a uniform leg is as wide as the padding
        if uniform:
            x = uniform_t3(x.data, N=6, n=4, r=5)
            frame, centers = orthogonal_representations(x)
        else:
            point, x = t3m.MANIFOLD.base_point(x), x.data
            frame, centers = point.frame.data, point.data[1]
        at = frame if call == 'manifold' else x
        stores = 4 if call == 'manifold' else 2
        self.stores, self.masks = at[:stores], at[stores + 1] if uniform else ()
        like = (centers if call == 'manifold' else x[:2])
        if uniform:                                                         # padded alike: noise, its padding included
            self.direction = tuple(rng.standard_normal(a.shape[:1] + K + a.shape[1:]) for a in like)
            self.centers = like
        else:
            self.direction = tuple(tuple(rng.standard_normal(K + a.shape) for a in part) for part in like)
            self.centers = like
        NN = (6,) * D if uniform else N
        real = [np.arange(m) < k for m, k in zip(NN, N)]
        jets = lambda stack: [rng.standard_normal(stack + (m,)) * keep for m, keep in zip(NN, real)]
        pack = np.stack if uniform else tuple
        self.sample = pack(jets(F + W)) if kind != 'entries' else tuple(rng.integers(0, k, W) for k in N)
        if kind == 'entries' and uniform:
            self.sample = np.stack(self.sample)
        self.c = {q: pack(jets(F + W + q + C)) if kind == 'probe' else rng.standard_normal(F + W + q + C) for q in ((), K)}
        self.y = pack(jets(F + W + C)) if kind == 'probe' else rng.standard_normal(F + W + C)

    def of(self, sites):
        cut = lambda part: part[sites]
        frame = tuple(map(cut, self.stores))
        if self.uniform:
            bonds = slice(sites.start, sites.stop + 1)
            tucker = 2 if self.call == 'manifold' else 1
            frame += (self.shape[sites], tuple(m[sites if k < tucker else bonds] for k, m in enumerate(self.masks)))
        return frame, cut(self.sample), sites

    def ask(self, sites, want, seed=None, y=False, direction=True, **messages):
        frame, sample, sites = self.of(sites)
        per_mode = lambda v: v[sites] if self.kind == 'probe' else v
        args = dict(order=self.order, **messages)
        if direction:
            args['coordinates' if self.call == 'manifold' else 'core_directions'] = tuple(p[sites] for p in self.direction)
        if seed is not None:
            name, stack = seed
            args['held'] = sv.HeldVariables(**{name: per_mode(self.c[stack])})
        if y:
            args['y'] = per_mode(self.y)
            if self.call == 'manifold':
                args['centers'] = tuple(p[sites] for p in self.centers)
        return masked_sampling_variables(self.kind, frame, sample, want, **args)


# what is asked: (the variable, on which calls, the arguments of ask, whether it is per site, a block pair, or one value)
QUESTIONS = (
    ('Jp',   ('manifold', 'corewise'), dict(), 'value'),
    ('JtJp', ('manifold', 'corewise'), dict(seed=('JtJp_seed', K), direction=False), 'blocks'),       # J^T c
    ('JtJp', ('manifold', 'corewise'), dict(), 'blocks'),                                             # J^T J p
    ('Kp',   ('corewise',), dict(seed=('w_tilde', ())), 'blocks'),
    ('z',    ('manifold', 'corewise'), dict(y=True), 'value'),
    ('g',    ('manifold', 'corewise'), dict(y=True), 'blocks'),
)


class TestTwoPiecesAreTheWhole(unittest.TestCase):

    def close(self, a, b, tol=1e-11):
        a, b = flat(a), flat(b)
        self.assertEqual(a.shape, b.shape)
        self.assertLess(np.linalg.norm(a - b), tol * np.linalg.norm(b))

    def exchange(self, case, name, kw, at_left='ones', at_right='ones'):
        """What arrives at the cut from the left and from the right. Three exchanges: the plain and dot parts are right after one,
        a seed made from them after two, the tilde parts after three. ``at_left``, ``at_right``: what closes the whole."""
        to_left = to_right = 'ones'
        for _ in range(3):
            to_right, to_left = (case.ask(LEFT, (name, 'outgoing_right'), incoming_left=at_left, incoming_right=to_left, **kw)[1],
                                 case.ask(RIGHT, (name, 'outgoing_left'), incoming_left=to_right, incoming_right=at_right, **kw)[1])
        return to_right, to_left

    def pieces(self, case, name, kw):
        to_right, to_left = self.exchange(case, name, kw)
        return (case.ask(LEFT, (name,), incoming_right=to_left, **kw)[0],
                case.ask(RIGHT, (name,), incoming_left=to_right, **kw)[0])

    def check(self, uniform, orders=((), (2,)), stacks=((), (3,))):
        for kind in ('probe', 'apply', 'entries'):
            for order in orders if kind != 'entries' else ((),):
                for C in stacks:
                    for call in ('manifold', 'corewise'):
                        case = Case(kind, call, order, C, uniform)
                        for name, calls, kw, form in QUESTIONS:
                            if call not in calls:
                                continue
                            with self.subTest(kind=kind, order=order, C=C, call=call, name=name, args=str(kw)):
                                whole, = case.ask(slice(0, D), (name,), **kw)
                                a, b = self.pieces(case, name, kw)
                                if form == 'blocks':
                                    self.close([tuple(p) + tuple(q) for p, q in zip(a, b)], [tuple(p) for p in whole])
                                elif kind == 'probe':
                                    self.close(tuple(a) + tuple(b), tuple(whole))
                                else:                                # each piece knows the value of the whole
                                    self.close(a, whole)
                                    self.close(b, whole)

    def test_ragged(self):
        self.check(uniform=False)

    def test_uniform(self):
        self.check(uniform=True)

    def check_open(self, kind, call, order, C, uniform, side):
        """The whole has the leg at one end open. The messages are made with the slots of the leg as a last sample axis, ``W + (r,)``, on which the
        leg is closed with the identity. The piece without the leg is called like that too; the piece with it is called with the leg open."""
        case = Case(kind, call, order, C, uniform)
        size, at = case.legs[side == 'right'], len(order) + len(W)              # the leg's axis among the samples of one mode
        pack = np.stack if uniform else tuple
        slots = Case(kind, call, order, C, uniform, W=W + (size,))
        slots.sample = pack([np.repeat(np.expand_dims(a, at), size, axis=at) for a in case.sample])
        in_place = lambda a: np.moveaxis(a, at, -2 if side == 'left' and kind == 'probe' else -1)       # around the mode's axis
        value = (lambda v: pack([in_place(a) for a in v])) if kind == 'probe' else in_place
        case.c = {q: value(c) for q, c in slots.c.items()}
        identity = np.broadcast_to(np.eye(size).reshape((size,) + (1,) * len(C) + (size,)), W + (size,) + C + (size,))
        for name, calls, kw, form in QUESTIONS[:4]:                             # those without data
            if call not in calls:
                continue
            with self.subTest(kind=kind, call=call, order=order, C=C, uniform=uniform, side=side, name=name, args=str(kw)):
                whole, = case.ask(slice(0, D), (name,), **{'incoming_' + side: 'open'}, **kw)
                to_right, to_left = self.exchange(slots, name, kw, **{'at_' + side: identity})
                if side == 'right':
                    a, = slots.ask(LEFT, (name,), incoming_right=to_left, **kw)
                    b, = case.ask(RIGHT, (name,), incoming_left=to_right, incoming_right='open', **kw)
                else:
                    a, = case.ask(LEFT, (name,), incoming_left='open', incoming_right=to_left, **kw)
                    b, = slots.ask(RIGHT, (name,), incoming_left=to_right, **kw)
                if form == 'blocks':
                    self.close([tuple(p) + tuple(q) for p, q in zip(a, b)], [tuple(p) for p in whole])
                else:
                    a, b = (value(a), b) if side == 'right' else (a, value(b))
                    if kind == 'probe':
                        self.close(tuple(a) + tuple(b), tuple(whole))
                    else:
                        self.close(a, whole)
                        self.close(b, whole)

    def test_with_an_open_leg(self):
        for uniform in (False, True):
            for side in ('left', 'right'):
                for call in ('manifold', 'corewise'):
                    for order, C in (((), ()), ((1,), (3,))):
                        self.check_open('probe', call, order, C, uniform, side)
                    self.check_open('apply', call, (1,), (3,), uniform, side)
                    self.check_open('entries', call, (), (3,), uniform, side)


class TestTheForms(unittest.TestCase):
    """What an incoming message may be, on both layers."""

    def cases(self, kind='probe', call='corewise', order=()):
        for uniform in (False, True):
            with self.subTest(uniform=uniform):
                yield Case(kind, call, order, (3,), uniform)

    def same(self, a, b):
        np.testing.assert_allclose(flat(a), flat(b), rtol=1e-12, atol=1e-12)

    def test_a_vector_is_the_message_that_does_not_move(self):
        wide = np.random.default_rng(1).standard_normal(W + (3, 5))
        for case in self.cases():
            a = wide[..., :case.legs[0]]
            self.same(case.ask(slice(0, D), ('Jp',), incoming_left=a), case.ask(slice(0, D), ('Jp',), incoming_left=Message(a)))
        for case in self.cases(order=(2,)):                                 # constant in the jets as well
            a = wide[..., :case.legs[0]]
            jets = np.stack([a, 0 * a, 0 * a])
            self.same(case.ask(slice(0, D), ('Jp',), incoming_left=a), case.ask(slice(0, D), ('Jp',), incoming_left=Message(jets)))

    def test_no_plain_part_is_zero(self):
        wide = np.random.default_rng(2).standard_normal(W + K + (3, 5))
        for case in self.cases():
            dot = wide[..., :case.legs[0]]
            args = dict(incoming_left=Message(dot=dot))
            zero = dict(incoming_left=Message(0 * dot[:, 0], dot))
            self.assertGreater(np.linalg.norm(flat(case.ask(slice(0, D), ('Jp',), **args))), 1.0)
            self.same(case.ask(slice(0, D), ('Jp',), **args), case.ask(slice(0, D), ('Jp',), **zero))

    def test_parts_that_are_not_read_pass(self):
        wide = np.random.default_rng(3).standard_normal(W + (3, 5))
        for case in self.cases():
            a = wide[..., :case.legs[0]]
            for name, message in (('z', Message(a, dot=np.ones(1), tilde_dot=a)), ('Jp', Message(a, tilde=np.ones(1)))):
                self.same(case.ask(slice(0, D), (name,), incoming_left=message), case.ask(slice(0, D), (name,), incoming_left=a))

    def test_an_open_leg_beside_a_message(self):
        """A moving message at the left, the right leg open: the leg's axis is one call for each unit vector."""
        rng = np.random.default_rng(4)
        plain, dot = rng.standard_normal(W + (3, 5)), rng.standard_normal(W + K + (3, 5))
        for case in self.cases(kind='apply'):
            message = Message(plain[..., :case.legs[0]], dot[..., :case.legs[0]])
            opened, = case.ask(slice(0, D), ('Jp',), incoming_left=message, incoming_right='open')
            for k, e in enumerate(np.eye(case.legs[1])):                       # zero at a slot that is not real
                self.same(opened[..., k], case.ask(slice(0, D), ('Jp',), incoming_left=message, incoming_right=e))

    def test_a_part_with_an_axis_for_the_open_leg(self):
        """The right leg open, and each part of a message at the left with an axis for its slots, or the same for all: the leg's axis is one call for
        each unit vector, with the message of that slot."""
        rng = np.random.default_rng(6)
        for case in self.cases():
            r_left, r_right = case.legs
            parts = dict(plain=rng.standard_normal(W + (r_right, 3, r_left)), dot=rng.standard_normal(W + (r_right,) + K + (3, r_left)))
            for alike in ((), ('plain',), ('dot',)):                            # the same for every slot, given without the axis
                given = {part: x[:, 0] if part in alike else x for part, x in parts.items()}
                opened = case.ask(slice(0, D), ('Jp',), incoming_left=Message(**given), incoming_right='open')[0]
                for k, e in enumerate(np.eye(r_right)):
                    message = Message(**{part: x if part in alike else x[:, k] for part, x in given.items()})
                    closed = case.ask(slice(0, D), ('Jp',), incoming_left=message, incoming_right=e)[0]
                    self.same([Jp[..., k] for Jp in opened], tuple(closed))

    def test_what_is_refused(self):
        rng = np.random.default_rng(5)
        wide, wide_dot = rng.standard_normal(W + (3, 5)), rng.standard_normal(W + K + (3, 5))
        for case in self.cases():
            a, dot = wide[..., :case.legs[0]], wide_dot[..., :case.legs[0]]
            for what, message, pattern in (('a wrong size', Message(a[..., :1]), r'incoming_left\.plain has shape \(5, 3, 1\), where this call needs \(5, 3, %d\)' % case.legs[0]),
                                           ('another K', Message(a, dot[:, :1]), r'incoming_left\.dot has shape'),
                                           ('a tuple', (a, dot, None, None), 'incoming_left must be one of: .*BoundaryMessage; got a tuple')):
                with self.subTest(what=what), self.assertRaisesRegex((ValueError, TypeError), pattern):
                    case.ask(slice(0, D), ('Jp',), incoming_left=message)
            by_slot = lambda size: Message(np.ones(W + (size, 3, case.legs[0])))
            for what, message, right in (('an axis for a leg that is closed', by_slot(case.legs[1]), 'ones'), ('an axis of another size', by_slot(case.legs[1] + 1), 'open')):
                with self.subTest(what=what), self.assertRaisesRegex(ValueError, r'incoming_left\.plain has shape'):
                    case.ask(slice(0, D), ('Jp',), incoming_left=message, incoming_right=right)
            with self.subTest(what='two seeds, one tilde'), self.assertRaisesRegex(ValueError, 'two seeds'):
                case.ask(slice(0, D), ('g', 'JtJp'), y=True, incoming_left=Message(a, tilde=a))
            with self.subTest(what='two seeds, one tilde sent'), self.assertRaisesRegex(ValueError, 'two seeds'):
                case.ask(slice(0, D), ('g', 'JtJp', 'outgoing_left'), y=True)
        with self.assertRaisesRegex(TypeError, 'dot is an array'):
            Message(a, dot='anything')
        frame = Case('probe', 'manifold', (), (3,), False)
        a, dot = wide[..., :r[0]], wide_dot[..., :r[0]]
        with self.assertRaisesRegex(ValueError, 'give the direction as coordinates'):
            sv.sampling_variables('probe', frame.stores, frame.sample, ('Kp',), core_directions=(frame.stores[0], frame.stores[2]),
                                  centers=frame.centers, y=frame.y, incoming_left=Message(a, dot))


if __name__ == '__main__':
    unittest.main()
