"""What the signatures of the uniform T3, its weights and the geometries state of their returns holds, on T3s with gaps in the
masks, junk in the padding, wide boundary legs, ranks above the minimal ones and ranks that vary over the stack. The words are read
from the signatures (``signature_statements``), so a property stated later is asked here too; what each means is in
``_properties.holds``. An inherited property (``squashed if self``) is asked where the argument has it."""
import itertools
import unittest

import numpy as np

import _properties
import t3toolbox.experimental.weights as t3w
import t3toolbox as t3t
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.base.type_patterns import signature_statements

T3, UT3 = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain
SHAPE, SHARING = (6, 6, 7), ('a', 'a', 'b')
OPEN = dict(left_boundary='open', right_boundary='open')


def scattered(x, rng):
    """The uniform T3 ``x`` with its real slots moved to other places of wider paddings, and 7.0 in the padding. The two modes
    that share a factor keep their slots in one place."""
    B, G, shape, (mn, mr) = x.data
    d, C, n, r, N = x.d, x.stack_shape, x.n + 2, x.r + 2, x.N + 1
    B2, G2 = np.full((d,) + C + (n, N), 7.0), np.full((d,) + C + (r, n, r), 7.0)
    mn2, mr2 = np.zeros((d,) + C + (n,), bool), np.zeros((d + 1,) + C + (r,), bool)
    for c in itertools.product(*map(range, C)):
        old_n, old_r = ([np.flatnonzero(m[(i,) + c]) for i in range(len(m))] for m in (mn, mr))
        new_n = [np.sort(rng.choice(n, len(s), replace=False)) for s in old_n]
        new_r = [np.sort(rng.choice(r, len(s), replace=False)) for s in old_r]
        if len(new_n[0]) == len(new_n[1]):
            new_n[1] = new_n[0]
        for i in range(d):
            rows = np.arange(shape[i])
            B2[(i,) + c][np.ix_(new_n[i], rows)] = B[(i,) + c][np.ix_(old_n[i], rows)]
            G2[(i,) + c][np.ix_(new_r[i], new_n[i], new_r[i + 1])] = G[(i,) + c][np.ix_(old_r[i], old_n[i], old_r[i + 1])]
            mn2[(i,) + c][new_n[i]] = True
        for i in range(d + 1):
            mr2[(i,) + c][new_r[i]] = True
    return UT3(B2, G2, shape, ut3.UT3Masks(mn2, mr2))


def points():
    rng = np.random.default_rng(0)
    np.random.seed(0)
    for ranks, stack in ((((3, 3, 2), (1, 3, 2, 1)), ()), (((2, 2, 2), (2, 5, 2, 3)), ()), (((3, 3, 2), (2, 3, 2, 2)), (2,))):
        x = UT3.from_t3(T3.randn(SHAPE, *ranks, stack_shape=stack))
        right = x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
        yield from (x, x.t3svd()[0], right, scattered(x, rng), scattered(x.t3svd()[0], rng), scattered(right, rng))
        yield scattered(UT3.from_t3(T3.randn(SHAPE, *ranks).orthogonalize_relative_to_tucker_core(2)), rng)
    yield scattered(UT3.randn(SHAPE, np.array([[2, 4], [2, 4], [2, 3]]), np.array([[1, 1], [2, 4], [2, 3], [1, 1]]), stack_shape=(2,)), rng)


class TestTheReturns(unittest.TestCase):
    def ask(self, function, result, arguments, **flags):
        """Each property that ``function`` states of its return: whether ``result`` has it."""
        for target, found in signature_statements(function).items():
            if not target.startswith('return'):
                continue
            y = result[int(target[7:-1])] if target != 'return' else result
            for classes, statement in found:
                for p in statement.properties if isinstance(y, classes) else ():
                    given = arguments.get(p.condition)
                    if p.condition is not None and (bool(flags.get(p.condition)) == p.negated if given is None else
                                                    not _properties.holds(p.word, given, flags.get('sharing'))):
                        continue
                    self.asked.add((function.__qualname__, p.word))
                    with self.subTest(function=function.__qualname__, word=p.word, x=repr(arguments), **flags):
                        self.assertTrue(_properties.holds(p.word, y, flags.get('sharing')))

    def setUp(self):
        self.asked = set()

    def test_a_t3_and_its_weights(self):
        for x in points():
            for name, given in (('apply_masks', ()), ('reverse', ()), ('segment', (0, 2)), ('segment', (1, 3)), ('squash_tails', ()),
                                ('__mul__', (2.0,)), ('__truediv__', (2.0,)), ('__neg__', ()),
                                ('unscale_modes', (ut3.PackedVectors.pack([np.arange(1.0, N + 1) for N in SHAPE], N=x.N),)),
                                ('down_orthogonalize_tucker_cores', ()), ('up_orthogonalize_tt_cores', ()),
                                ('left_orthogonalize_tt_cores', ()), ('right_orthogonalize_tt_cores', ()),
                                ('pushforward', (t3m.COREWISE.randn(x, (2,)),)),
                                ('pushforward_on_point_legs', (t3m.COREWISE.randn(x, (2,)),))):
                self.ask(getattr(UT3, name), getattr(UT3, name)(x, *given), {'self': x})
            for legs in ({}, OPEN):
                self.ask(UT3.t3svd, x.t3svd(max_tt_ranks=2), {'self': x})
                for direction in ('right_to_left', 'left_to_right'):
                    self.ask(UT3.rank_adjustment_sweep, x.rank_adjustment_sweep(direction), {'self': x})
            w = t3w.UT3Weights(np.ones(x.tucker_supercore.shape[:-1]), np.ones(x.masks.tt_edge_mask.shape), x.masks)
            self.ask(t3w.ut3_absorb_weights, t3w.ut3_absorb_weights(x, w), {'x': x})
            for name in ('reciprocal', 'sqrt'):
                self.ask(getattr(t3w.UT3Weights, name), getattr(w, name)(), {'self': w})
            self.ask(t3w.UT3Weights.from_ut3svd, t3w.UT3Weights.from_ut3svd(x, n=12, r=15), {'x': x})
            for y in _properties.elements(x):
                self.ask(UT3.from_t3, UT3.from_t3(y, n=6, r=7, N=9), {'x': y})
                self.ask(t3w.UT3Weights.from_t3weights, t3w.UT3Weights.from_t3weights(t3w.T3Weights.from_t3svd(y), n=9, r=15), {})
        for name, given in (('zeros', ((2, 3, 2), (2, 1, 3, 1))), ('randn', ((2, 3, 2), (2, 1, 3, 1))), ('ones', ())):
            self.ask(getattr(UT3, name), getattr(UT3, name)(SHAPE, *given), {})
        self.assertGreater(len(self.asked), 55)          # every word was asked of something

    def test_the_geometries(self):
        M, S = t3m.MANIFOLD, t3m.shared(t3m.MANIFOLD, SHARING)
        for x in points():
            for y in (x, _properties.elements(x)[0]):
                for legs in ({}, OPEN):
                    p = M.base_point(y)
                    self.ask(type(M).base_point, p, {'x': y})
                    self.ask(type(M).retract, M.retract(p, M.randn(p.frame, (2,))), {'x': p})
                    if len(set(map(tuple, np.asarray(y.tucker_ranks).reshape(3, -1)[:2]))) == 1:
                        p = S.base_point(y)
                        self.ask(type(S).base_point, p, {'x': y}, sharing=SHARING)
                        self.ask(type(S).retract, S.retract(p, S.randn(p, (2,))), {'x': p}, sharing=SHARING)
                for G, sharing in ((t3m.COREWISE, None), (t3m.shared(t3m.COREWISE, SHARING), SHARING)):
                    if sharing and len(set(map(tuple, np.asarray(y.tucker_ranks).reshape(3, -1)[:2]))) != 1:
                        continue
                    q = G.base_point(y)
                    self.ask(type(G).base_point, q, {'x': y}, sharing=sharing)
                    self.ask(type(G).retract, G.retract(q, G.randn(q, (2,))), {'x': q}, sharing=sharing)
        self.assertGreater(len(self.asked), 20)


if __name__ == '__main__':
    unittest.main()
