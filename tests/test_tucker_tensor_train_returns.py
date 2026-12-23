# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the methods of ``TuckerTensorTrain`` state of the T3 they return (``Spec(properties=)``) is so: on ranks that are not
minimal, wide legs, stacks and tied factors. The words are read from the signatures, and asked with ``_properties.holds``, which
shares nothing with the library's checkers."""
import inspect
import unittest

import numpy as np

import _properties
import t3toolbox.experimental.weights as t3w
import t3toolbox.corewise_vectors as cv
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.base.type_patterns import signature_statements

T3 = t3.TuckerTensorTrain
SHAPE, SHARING = (6, 6, 5), ('a', 'a', 'b')
RANKS = (((4, 4, 3), (1, 3, 4, 1)), ((4, 4, 7), (2, 3, 4, 3)), ((2, 2, 2), (1, 2, 2, 1)), ((2, 2, 3), (2, 4, 3, 2)))


def points():
    """Random T3s, and each in the two orthogonal forms that a property asks about."""
    np.random.seed(0)
    for ranks in RANKS:
        for C in ((), (2,)):
            x = T3.randn(SHAPE, *ranks, stack_shape=C)
            yield from (x, x.orthogonalize_relative_to_tt_core(0), x.orthogonalize_relative_to_tucker_core(2))


class TestWhatTheReturnsState(unittest.TestCase):

    def ask(self, method, *args, **kwargs):
        """Each property stated of the return, or of its first part, whose condition the arguments meet; how many."""
        returned = method(*args, **kwargs)
        y = returned[0] if isinstance(returned, tuple) else returned
        values = inspect.signature(method).bind(*args, **kwargs).arguments
        sharing = values.get('sharing')                                   # minimal ranks are the shared ones only with a sharing
        asked = 0
        for target, found in signature_statements(method).items():
            if not target.startswith('return'):
                continue
            for p in (p for _, statement in found for p in statement.properties):
                condition = values.get(p.condition)
                if p.condition == 'sharing':
                    if sharing is None:
                        continue
                elif p.condition is not None and not _properties.holds(p.word, condition, sharing):
                    continue
                asked += 1
                with self.subTest(method=method.__name__, word=p.word, kwargs=str(kwargs)[:80]):
                    self.assertTrue(_properties.holds(p.word, y, sharing, i_d=values.get('ii')))
        return asked

    def test_the_methods(self):
        asked = dict()
        def ask(method, *args, **kwargs):                                 # noqa: E306
            asked[method.__name__] = asked.get(method.__name__, 0) + self.ask(method, *args, **kwargs)
        for x in points():
            ones = [np.arange(1., N + 1) for N in SHAPE]
            v = cv.T3CorewiseTangent(x.data)
            w = t3w.T3Weights(tuple(np.ones(x.stack_shape + (n,)) for n in x.tucker_ranks),
                             tuple(np.ones(x.stack_shape + (r,)) for r in x.tt_ranks))
            for method, args in ((T3.segment, (1, 3)), (T3.reverse, ()), (T3.unscale_modes, (ones,)), (T3.__neg__, ()),
                                 (T3.__truediv__, (2.0,)), (T3.sum, (1,)), (T3.sum_stack_corewise, ()), (T3.pushforward, (v,)),
                                 (T3.down_orthogonalize_tucker_cores, ()), (T3.up_orthogonalize_tt_cores, ()),
                                 (T3.left_orthogonalize_tt_cores, ()), (T3.right_orthogonalize_tt_cores, ()),
                                 (t3w.t3_absorb_weights, (w,))):
                ask(method, x, *args)
            for ii in range(3):
                for method in (T3.down_svd_tucker_core, T3.up_svd_tt_core,
                               T3.orthogonalize_relative_to_tucker_core, T3.orthogonalize_relative_to_tt_core):
                    ask(method, x, ii)
            for ii in range(2):                                           # each moves a factor to a neighbour
                ask(T3.left_svd_tt_core, x, ii)
                ask(T3.right_svd_tt_core, x, ii + 1)
            tied = x.share(SHARING)
            for y, sharing in ((x, None), (tied, SHARING)):
                ask(T3.t3svd, y, 2, sharing=sharing)
                ask(T3.rank_adjustment_sweep, y, sharing=sharing)
            ask(T3.share, x, SHARING, 3)
            n = tuple(k + 1 for k in tied.tucker_ranks)
            ask(T3.resize, tied, SHAPE, n, tied.tt_ranks, sharing=SHARING)
        ask(T3.ones, SHAPE, (2,))
        ask(T3.t3svd_dense, np.random.randn(2, *SHAPE), (2,), 2, 3)
        self.assertEqual([name for name, n in asked.items() if n == 0], [])


if __name__ == '__main__':
    unittest.main()
