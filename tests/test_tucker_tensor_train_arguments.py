# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What ``TuckerTensorTrain``, ``T3Weights`` and the weighted functions parse (stage B3c of the matcher arc).

The frontend parses under its own names, so the outermost function refuses first: a wrong argument is refused by
the method's name (``TuckerTensorTrain.inner``) and the argument's name as the user sees it (``self``, ``other``),
not by the backend function it delegates to. The sentence is not pinned.
"""
import re
import unittest

import numpy as np

import t3toolbox.experimental.weights as t3w
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3


def _t3(rng, shape, tucker_ranks, tt_ranks, stack=()):
    return t3.TuckerTensorTrain(tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape)),
                                tuple(rng.standard_normal(stack + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1]))
                                      for i in range(len(shape))))


def _weights(rng, tucker_ranks, tt_ranks, stack=()):
    return t3w.T3Weights(tuple(rng.uniform(0.5, 2.0, stack + (n,)) for n in tucker_ranks),
                        tuple(rng.uniform(0.5, 2.0, stack + (r,)) for r in tt_ranks))


class TestTheClassesCheckTheirArrays(unittest.TestCase):
    """The constructors parse their arrays and refuse a misfit by the class's name and the arrays' names."""

    def test_refusals_name_the_class_and_the_arrays(self):
        rng = np.random.default_rng(0)
        B = [rng.standard_normal((n, N)) for n, N in zip((2, 3, 4), (5, 6, 7))]
        G = [rng.standard_normal(s) for s in ((1, 2, 3), (3, 3, 4), (4, 4, 1))]
        w = ([np.ones(2), np.ones(3), np.ones(4)], [np.ones(1), np.ones(3), np.ones(4), np.ones(1)])
        rows = [
            ('TuckerTensorTrain', 'tucker_cores', ValueError, lambda: t3.TuckerTensorTrain([b.T for b in B], G)),
            ('TuckerTensorTrain', 'tt_cores', ValueError, lambda: t3.TuckerTensorTrain(B, [G[0], G[2], G[1]])),
            ('TuckerTensorTrain', 'tt_cores', ValueError, lambda: t3.TuckerTensorTrain(B, G[:2])),
            ('TuckerTensorTrain', 'tt_cores', ValueError, lambda: t3.TuckerTensorTrain(B, [G[0][0]] + G[1:])),
            ('TuckerTensorTrain', 'tucker_cores', ValueError,
             lambda: t3.TuckerTensorTrain([np.ones((3,) + b.shape) for b in B[:1]] + B[1:], G)),
            ('TuckerTensorTrain', 'tucker_cores', TypeError, lambda: t3.TuckerTensorTrain(B[0], G)),
            ('TuckerTensorTrain', 'tucker_cores', ValueError, lambda: t3.TuckerTensorTrain([], [])),
            ('T3Weights', 'tt_weights', ValueError, lambda: t3w.T3Weights(w[0], w[1][:3])),
            ('T3Weights', 'tucker_weights', ValueError, lambda: t3w.T3Weights([np.ones((2, 2))] + w[0][1:], w[1])),
            ('T3Weights', 'tucker_weights', ValueError, lambda: t3w.T3Weights([], [np.ones(1)])),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: .*%s' % (name, re.escape(argument))):
                    call()


class TestTheMethodsRefuseFirst(unittest.TestCase):
    """Each method that parses refuses a wrong argument by its own name, before the backend function it calls."""

    def test_refusals_name_the_method_and_the_argument(self):
        rng = np.random.default_rng(1)
        shape, n, r = (5, 6, 7), (2, 3, 4), (2, 3, 4, 5)
        x = _t3(rng, shape, n, r, stack=(3,))
        y = _t3(rng, (5, 6, 8), (3, 3, 3), (1, 2, 2, 1), stack=(3,))              # another mode size
        u = _t3(rng, shape, n, r)                                                  # another stack
        w = _weights(rng, n, r, stack=(3,))
        w_other = _weights(rng, (3, 3, 3), (1, 2, 2, 1), stack=(3,))
        wrong = np.ones(4)                                                         # no leg of x has size 4
        TTT = t3.TuckerTensorTrain
        rows = [
            ('TuckerTensorTrain.get_core_shapes', 'tt_ranks', lambda: TTT.get_core_shapes(shape, n, r[:3])),
            ('TuckerTensorTrain.get_minimal_ranks', 'tucker_ranks', lambda: TTT.get_minimal_ranks(shape, n[:2], r)),
            ('TuckerTensorTrain.get_minimal_ranks', 'left_boundary',
             lambda: TTT.get_minimal_ranks(shape, n, r, left_boundary=wrong)),
            ('TuckerTensorTrain.minimal_ranks', 'right_boundary', lambda: x.minimal_ranks(right_boundary=wrong)),
            ('TuckerTensorTrain.oversampled_ranks', 'sharing', lambda: x.oversampled_ranks(1, sharing=(0, 1))),
            ('TuckerTensorTrain.has_minimal_ranks', 'left_boundary', lambda: x.has_minimal_ranks(left_boundary=wrong)),
            ('TuckerTensorTrain.has_numerically_minimal_ranks', 'left_boundary',
             lambda: x.has_numerically_minimal_ranks(left_boundary=wrong)),
            ('TuckerTensorTrain.has_shared_tucker_factors', 'sharing', lambda: x.has_shared_tucker_factors((0, 0))),
            ('TuckerTensorTrain.to_dense', 'left_boundary', lambda: x.to_dense(left_boundary=wrong)),
            ('TuckerTensorTrain.squash_tails', 'right_boundary', lambda: x.squash_tails(right_boundary=wrong)),
            ('TuckerTensorTrain.resize', 'new_tt_ranks', lambda: x.resize(shape, n, r[:3])),
            ('TuckerTensorTrain.stack', 'xx[1]', lambda: TTT.stack((x, y))),
            ('TuckerTensorTrain.zeros', 'tt_ranks', lambda: TTT.zeros(shape, n, r[:3])),
            ('TuckerTensorTrain.ones', 'stack_shape', lambda: TTT.ones(shape, stack_shape=4)),
            ('TuckerTensorTrain.randn', 'tucker_ranks', lambda: TTT.randn(shape, n[:2], r)),
            ('TuckerTensorTrain.from_canonical', 'factors',
             lambda: TTT.from_canonical([np.ones((2, 5)), np.ones((3, 6))])),
            ('TuckerTensorTrain.from_tensor_train', 'tt_cores',
             lambda: TTT.from_tensor_train([np.ones((1, 5, 2)), np.ones((3, 6, 1))])),
            ('TuckerTensorTrain.from_vector', 'tucker_ranks', lambda: TTT.from_vector(x.to_vector(), shape, n[:2], r)),
            ('TuckerTensorTrain.from_vector', 'x_flat',
             lambda: TTT.from_vector(np.append(x.to_vector(), 0.0), shape, n, r, stack_shape=(3,))),
            ('TuckerTensorTrain.from_vector', 'x_flat',
             lambda: TTT.from_vector(x.to_vector()[:-1], shape, n, r, stack_shape=(3,))),
            ('TuckerTensorTrain.__add__', 'other', lambda: x + y),
            ('TuckerTensorTrain.__add__', 'other', lambda: x + u),
            ('TuckerTensorTrain.__add__', 'other', lambda: x + np.ones((3, 7, 6, 5))),
            ('TuckerTensorTrain.__sub__', 'other', lambda: x - y),
            ('TuckerTensorTrain.__mul__', 'other', lambda: x * y),
            ('TuckerTensorTrain.__mul__', 'other', lambda: x * np.ones(shape)),
            ('TuckerTensorTrain.t3m', 'other', lambda: x.t3m(u)),
            ('TuckerTensorTrain.allclose', 'other', lambda: x.allclose(y)),
            ('TuckerTensorTrain.inner', 'other', lambda: x.inner(y)),
            ('TuckerTensorTrain.inner', 'right_boundary', lambda: x.inner(x, right_boundary=wrong)),
            ('TuckerTensorTrain.inner', 'other', lambda: x.inner(np.ones((3,) + shape[::-1]))),
            ('TuckerTensorTrain.norm', 'left_boundary', lambda: x.norm(left_boundary=wrong)),
            ('TuckerTensorTrain.sum', 'right_boundary', lambda: x.sum(right_boundary=wrong)),
            ('TuckerTensorTrain.left_svd_tt_core', 'right_boundary', lambda: x.left_svd_tt_core(2, right_boundary=wrong)),
            ('TuckerTensorTrain.right_svd_tt_core', 'left_boundary', lambda: x.right_svd_tt_core(0, left_boundary=wrong)),
            ('TuckerTensorTrain.t3svd', 'sharing', lambda: x.t3svd(sharing=(0, 0))),
            ('TuckerTensorTrain.t3svd', 'left_boundary', lambda: x.t3svd(left_boundary=wrong)),
            ('TuckerTensorTrain.share', 'right_boundary', lambda: x.share((0, 1, 2), right_boundary=wrong)),
            ('TuckerTensorTrain.continuation_ranks', 'left_boundary', lambda: u.continuation_ranks(left_boundary=wrong)),
            ('TuckerTensorTrain.rank_adjustment_sweep', 'sharing', lambda: x.rank_adjustment_sweep(sharing=(0, 1))),
            ('TuckerTensorTrain.t3svd_dense', 'stack_shape', lambda: TTT.t3svd_dense(np.ones(shape), stack_shape=(4,))),
            ('T3Weights.has_shared_tucker_weights', 'sharing', lambda: w.has_shared_tucker_weights((0, 1))),
            ('T3Weights.allclose', 'other', lambda: w.allclose(w_other)),
            ('T3Weights.concatenate', 'other', lambda: w.concatenate(_weights(rng, n, r, stack=(2,)))),
            ('T3Weights.kronecker', 'other', lambda: w.kronecker(_weights(rng, n[:2], r[:3]))),
            ('t3_absorb_weights', 'weights', lambda: t3w.t3_absorb_weights(x, w_other)),
            ('t3_absorb_weights', 'weights', lambda: t3w.t3_absorb_weights(x, _weights(rng, n, r, stack=(2,)))),
            ('t3_absorb_weights', 'weights', lambda: t3w.t3_absorb_weights(x, _weights(rng, n, r, stack=()))),
            ('t3_weighted_norm', 'weights', lambda: t3w.t3_weighted_norm(u, w)),
            ('t3_weighted_inner', 'x_B', lambda: t3w.t3_weighted_inner(x, w, y, w_other)),
            ('t3_weighted_inner', 'weights_B', lambda: t3w.t3_weighted_inner(x, w, x, w_other)),
        ]
        for name, argument, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex((TypeError, ValueError), r'^%s: .*%s' % (re.escape(name),
                                                                                       re.escape(argument))):
                    call()


class TestNewlyRefused(unittest.TestCase):
    """Inputs the old code took and the parse now refuses, because the function's meaning excludes them."""

    def test_a_closing_vector_that_cannot_close_the_leg(self):
        """The rank methods read only whether a boundary is None, and took any vector; a vector of another size than
        the leg is a mistake there as everywhere else."""
        x = _t3(np.random.default_rng(2), (5, 6, 7), (2, 3, 4), (2, 3, 4, 5))
        for method in ('minimal_ranks', 'has_minimal_ranks'):
            with self.subTest(method=method):
                getattr(x, method)(left_boundary=np.ones(2))                      # the leg's size: accepted
                with self.assertRaisesRegex(ValueError, r'^TuckerTensorTrain\.%s: left_boundary' % method):
                    getattr(x, method)(left_boundary=np.ones(3))

    def test_a_t3_of_the_other_layer(self):
        """x + ux, x - ux and x * ux took a uniform T3 for a number and built a T3 that failed later. Ragged works with
        ragged and uniform with uniform: each binary method of either class refuses the other, saying how to convert."""
        x = _t3(np.random.default_rng(4), (5, 6, 7), (2, 3, 4), (1, 3, 4, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        rows = [('TuckerTensorTrain.__add__', lambda: x + ux), ('TuckerTensorTrain.__sub__', lambda: x - ux),
                ('TuckerTensorTrain.__mul__', lambda: x * ux), ('TuckerTensorTrain.__truediv__', lambda: x / ux),
                ('TuckerTensorTrain.inner', lambda: x.inner(ux)), ('TuckerTensorTrain.t3m', lambda: x.t3m(ux)),
                ('TuckerTensorTrain.allclose', lambda: x.allclose(ux)),
                ('UniformTuckerTensorTrain.__add__', lambda: ux + x),
                ('UniformTuckerTensorTrain.__sub__', lambda: ux - x),
                ('UniformTuckerTensorTrain.__mul__', lambda: ux * x),
                ('UniformTuckerTensorTrain.__truediv__', lambda: ux / x),
                ('UniformTuckerTensorTrain.inner', lambda: ux.inner(x)),
                ('UniformTuckerTensorTrain.allclose', lambda: ux.allclose(x))]
        for name, call in rows:
            with self.subTest(method=name):
                with self.assertRaisesRegex(TypeError,
                                            r'^%s: self .* other .*from_t3\(x\).*to_t3\(\)' % re.escape(name)):
                    call()

    def test_weights_of_another_stack_in_allclose(self):
        """Unstacked weights against stacked ones were compared over the whole stack at once."""
        rng = np.random.default_rng(3)
        w0, w3 = _weights(rng, (2, 3), (1, 2, 1)), _weights(rng, (2, 3), (1, 2, 1), stack=(3,))
        with self.assertRaisesRegex(ValueError, r'^T3Weights\.allclose: .*other'):
            w0.allclose(w3)


if __name__ == '__main__':
    unittest.main()
