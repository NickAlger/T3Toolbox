# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the T3 linear algebra, orthogonalization, SVD, rank and sharing functions of ``backend/algebra`` parse
(stage B3b of the matcher arc).

A wrong argument is refused by the function's name and the argument's name (the sentence is not pinned). Inputs that
the mathematics has and that the parse now states are accepted, and agree with a computation that does not use them:
a negative mode index, a stack of ``z`` in front of the point's in the corewise transpose, Tucker factors with no TT
cores in the sharing residual, sharing labels in a list, rank arrays per stack element.
"""
import re
import unittest

import numpy as np

import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.t3_linalg as t3la
import t3toolbox.backend.algebra.t3_orthogonalization as t3orth
import t3toolbox.backend.algebra.t3_svd as t3svd
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3


def _t3(rng, shape, tucker_ranks, tt_ranks, stack=()):
    tucker = tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape))
    tt = tuple(rng.standard_normal(stack + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1])) for i in range(len(shape)))
    return tucker, tt


def _leaves(tree):
    """The arrays of nested tuples, in order."""
    if isinstance(tree, (tuple, list)):
        return [leaf for t in tree for leaf in _leaves(t)]
    return [tree]


def _weights(rng, tucker_ranks, tt_ranks, stack=()):
    return (tuple(rng.uniform(0.5, 2.0, stack + (n,)) for n in tucker_ranks),
            tuple(rng.uniform(0.5, 2.0, stack + (r,)) for r in tt_ranks))


class TestRefusals(unittest.TestCase):
    """Each converted function refuses a wrong argument by its own name and the argument's."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        shape, n, r = (4, 5, 6), (2, 3, 2), (1, 3, 4, 1)
        x = _t3(rng, shape, n, r, stack=(3,))
        y = _t3(rng, shape, (3, 2, 3), (1, 2, 2, 1), stack=(3,))
        other_shape = _t3(rng, (4, 5, 7), n, r, stack=(3,))
        other_stack = _t3(rng, shape, n, r, stack=(2,))
        short = (x[0][:2], x[1])                                             # a Tucker core missing
        open_x = _t3(rng, shape, n, (2, 3, 4, 3), stack=(3,))
        open_y = _t3(rng, shape, (3, 2, 3), (3, 2, 2, 3), stack=(3,))       # its left leg 3 against x's 2
        w = _weights(rng, n, r, stack=(3,))
        sv = (np.array([3., 2.]), np.array([3., 2., 1.]), np.array([2., 1.]))
        sv_tt = (np.array([1.]), np.array([2., 1.]), np.array([2., 1.]), np.array([1.]))
        dense = rng.standard_normal(shape)
        z, theta = _t3(rng, shape, (3, 3, 3), (1, 3, 3, 1)), _t3(rng, shape, n, r)
        rows = [
            ('t3_add', 'y', ValueError, lambda: t3la.t3_add(x, other_shape)),
            ('t3_add', 'y', ValueError, lambda: t3la.t3_add(x, other_stack)),
            ('t3_sum_stack', 'x', ValueError, lambda: t3la.t3_sum_stack(short)),
            ('t3_sum_stack', 'axis', ValueError, lambda: t3la.t3_sum_stack(x, axis=1)),
            ('t3_add', 'left leg', ValueError, lambda: t3la.t3_add(open_x, open_y)),
            ('t3_scale', 'x', ValueError, lambda: t3la.t3_scale(short, 2.0)),
            ('t3_plus_scalar', 'x', ValueError, lambda: t3la.t3_plus_scalar(short, 2.0)),
            ('t3_inner_product', 'y', ValueError, lambda: t3la.t3_inner_product(x, other_shape)),
            ('t3_inner_product', 'left_boundary', ValueError,
             lambda: t3la.t3_inner_product(open_x, open_y, left_boundary='open')),
            ('t3_inner_product', 'right_boundary', ValueError,
             lambda: t3la.t3_inner_product(x, y, right_boundary=np.ones(2))),
            ('t3_norm', 'left_boundary', ValueError, lambda: t3la.t3_norm(x, left_boundary=np.ones(5))),
            ('t3_mult', 'y', ValueError, lambda: t3la.t3_mult(x, other_stack)),
            ('t3m_form_then_round', 'y', ValueError, lambda: t3la.t3m_form_then_round(x, other_shape, max_tt_ranks=2)),
            ('t3m_inplace_fused', 'x', ValueError, lambda: t3la.t3m_inplace_fused(short, y, max_tt_ranks=2)),
            ('t3m_swap', 'y', ValueError, lambda: t3la.t3m_swap(x, other_stack, max_tt_ranks=2)),
            ('t3m_swap', 'oversample', ValueError, lambda: t3la.t3m_swap(x, y, max_tt_ranks=2, oversample=0.5)),
            ('t3_weighted_norm', 'weights', ValueError,
             lambda: t3w_backend.t3_weighted_norm(x, _weights(rng, n, r, stack=(2,)))),
            ('t3_weighted_inner', 'weights_B', ValueError,
             lambda: t3w_backend.t3_weighted_inner(x, w, y, _weights(rng, n, r, stack=(3,)))),
            ('t3_inner_product_corewise_transpose', 'core_pair', ValueError,
             lambda: t3la.t3_inner_product_corewise_transpose(z, _t3(rng, (4, 5, 7), n, r))),
            ('t3_precompute_inner_product_sweep', 'left_boundary', ValueError,
             lambda: t3la.t3_precompute_inner_product_sweep(_t3(rng, shape, (3, 3, 3), (2, 3, 3, 1)), theta,
                                                            left_boundary='open')),
            ('t3_inner_product_corewise_hessian', 'core_directions', ValueError,
             lambda: t3la.t3_inner_product_corewise_hessian(z, theta, z)),
            ('t3_inner_product_corewise_hessian_from_sweep', 'sweep', ValueError,
             lambda: t3la.t3_inner_product_corewise_hessian_from_sweep(
                 z, theta, theta, t3la.t3_precompute_inner_product_sweep(theta, theta))),
            ('t3_orthogonality_residual', 'x', ValueError, lambda: t3orth.t3_orthogonality_residual(short, 'left')),
            ('t3_left_orthogonalize', 'x', ValueError, lambda: t3orth.t3_left_orthogonalize(short)),
            ('t3_right_orthogonalize', 'x', ValueError, lambda: t3orth.t3_right_orthogonalize(short)),
            ('t3_up_orthogonalize_tt_cores', 'x', ValueError, lambda: t3orth.t3_up_orthogonalize_tt_cores(short)),
            ('t3_down_orthogonalize_tucker_cores', 'x', ValueError,
             lambda: t3orth.t3_down_orthogonalize_tucker_cores(short)),
            ('t3_down_svd_tucker_core', 'ii', ValueError, lambda: t3orth.t3_down_svd_tucker_core(x, 3)),
            ('t3_left_svd_tt_core', 'ii', ValueError, lambda: t3orth.t3_left_svd_tt_core(x, -4)),
            ('t3_left_svd_tt_core', 'last TT core', ValueError,
             lambda: t3orth.t3_left_svd_tt_core(x, 2)),
            ('t3_right_svd_tt_core', 'first TT core', ValueError,
             lambda: t3orth.t3_right_svd_tt_core(x, 0)),
            ('t3_down_svd_tt_core', 'x', ValueError, lambda: t3orth.t3_down_svd_tt_core(short, 0)),
            ('t3_up_svd_tt_core', 'ii', ValueError, lambda: t3orth.t3_up_svd_tt_core(x, 7)),
            ('t3_orthogonalize_relative_to_tucker_core', 'ii', ValueError,
             lambda: t3orth.t3_orthogonalize_relative_to_tucker_core(x, 3)),
            ('t3_orthogonalize_relative_to_tt_core', 'x', ValueError,
             lambda: t3orth.t3_orthogonalize_relative_to_tt_core(short, 1)),
            ('t3svd', 'sharing', ValueError, lambda: t3svd.t3svd(x, sharing=(0, 0))),
            ('t3_rank_adjustment_sweep', 'direction', ValueError, lambda: t3svd.t3_rank_adjustment_sweep(x, 'up')),
            ('t3_rank_adjustment_sweep', 'x', ValueError, lambda: t3svd.t3_rank_adjustment_sweep(short)),
            ('t3_share_tucker_factors', 'sharing', ValueError,
             lambda: t3svd.t3_share_tucker_factors(x, (0, 0, 1, 1))),
            ('dense_tucker_svd', 'max_ranks', ValueError, lambda: t3svd.dense_tucker_svd(dense, max_ranks=[2, 2])),
            ('dense_ttsvd', 'min_ranks', ValueError, lambda: t3svd.dense_ttsvd(dense, min_ranks=[1, 2, 2])),
            ('dense_t3svd', 'stack_shape', ValueError, lambda: t3svd.dense_t3svd(dense, stack_shape=(5,))),
            # a negative cap on the ranks, for all edges or for one
            ('t3svd', 'max_tt_ranks', ValueError, lambda: t3svd.t3svd(x, max_tt_ranks=-1)),
            ('t3svd', 'max_tucker_ranks', ValueError, lambda: t3svd.t3svd(x, max_tucker_ranks=(2, -1, None))),
            ('dense_t3svd', 'max_tt_ranks', ValueError, lambda: t3svd.dense_t3svd(dense, max_tt_ranks=(1, 2, -1, 1))),
            ('dense_t3svd', 'max_tucker_ranks', ValueError, lambda: t3svd.dense_t3svd(dense, max_tucker_ranks=-1)),
            ('dense_tucker_svd', 'max_ranks', ValueError, lambda: t3svd.dense_tucker_svd(dense, max_ranks=(2, -1, 2))),
            ('dense_ttsvd', 'max_ranks', ValueError, lambda: t3svd.dense_ttsvd(dense, max_ranks=-1)),
            ('t3m_inplace_fused', 'max_tt_ranks', ValueError, lambda: t3la.t3m_inplace_fused(x, y, max_tt_ranks=-1)),
            ('t3m_swap', 'max_tucker_ranks', ValueError, lambda: t3la.t3m_swap(x, y, max_tucker_ranks=(2, -1, 2))),
            # an axis of the stack given twice
            ('t3_sum_stack', 'axis', ValueError, lambda: t3la.t3_sum_stack(x, (0, -1))),
            ('compute_minimal_ranks', 'tt_ranks', ValueError, lambda: ranks.compute_minimal_ranks(shape, n, r[:3])),
            ('compute_minimal_ranks', 'tucker_ranks', ValueError,
             lambda: ranks.compute_minimal_ranks(shape, np.ones((3, 2), dtype=int), np.ones((4, 5), dtype=int))),
            ('oversampled_ranks', 'tucker_ranks', ValueError, lambda: ranks.oversampled_ranks(shape, n[:2], r, 1)),
            ('edge_condition_numbers', 'tt_singular_values', ValueError,
             lambda: ranks.edge_condition_numbers(sv, (np.ones((2, 3)),))),
            ('compute_continuation_ranks', 'tt_singular_values', ValueError,
             lambda: ranks.compute_continuation_ranks(shape, sv, sv_tt[:3])),
            ('compute_continuation_ranks', 'tucker_singular_values', TypeError,
             lambda: ranks.compute_continuation_ranks(shape, np.ones((3, 2)), sv_tt)),
            ('compute_raw_sweep_ranks', 'cap_tt_ranks', ValueError,
             lambda: ranks.compute_raw_sweep_ranks(shape, n, r, n, r[:3])),
            ('compute_orthogonal_representation_ranks', 'shape', ValueError,
             lambda: ranks.compute_orthogonal_representation_ranks(shape[:2], n, r)),
            ('compute_manifold_dim', 'sharing', ValueError,
             lambda: ranks.compute_manifold_dim(shape, n, r, sharing=(0, 1))),
            ('frame_has_minimal_ranks', 'right_ranks', ValueError,
             lambda: ranks.frame_has_minimal_ranks(shape, n, n, r, r[:3])),
            ('validate_sharing', 'shape', ValueError, lambda: sharing.validate_sharing((0, 0, 1), (4, 4))),
            ('canonical_groups', 'sharing', ValueError, lambda: sharing.canonical_groups((0, 0), shape)),
            ('tucker_sharing_residual', 'tucker_factors', ValueError,
             lambda: sharing.tucker_sharing_residual(x[0][:2] + other_stack[0][2:], (0, 0, 1))),
            ('tucker_factors_shared', 'sharing', ValueError, lambda: sharing.tucker_factors_shared(x[0], (0, 0))),
            ('tucker_tie_factors', 'tucker_factors', ValueError, lambda: sharing.tucker_tie_factors(short[0], (0, 0, 1))),
            ('t3_tucker_weights_sharing_residual', 'weights', ValueError,
             lambda: t3w_backend.t3_tucker_weights_sharing_residual((w[0], w[1][:3]), (0, 0, 1))),
            ('t3_tucker_weights_shared', 'sharing', ValueError,
             lambda: t3w_backend.t3_tucker_weights_shared(w, (0, 1))),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: .*%s' % (name, re.escape(argument))):
                    call()

    def test_rank_caps_are_given_by_name(self):
        """The two rank caps of a T3-SVD are both integers: given by position they raise, on both layers, in place of being swapped."""
        x = t3.TuckerTensorTrain(*_t3(np.random.default_rng(0), (4, 5, 6), (2, 3, 2), (1, 3, 4, 1)))
        ux, masks = ut3.from_t3(x)
        sharing_labels = (0, 1, 2)
        for name, call in [('TuckerTensorTrain.t3svd', x.t3svd),
                           ('TuckerTensorTrain.share', lambda *caps: x.share(sharing_labels, *caps)),
                           ('backend t3svd', lambda *caps: t3svd.t3svd(x.data, *caps)),
                           ('backend t3_share_tucker_factors', lambda *caps: t3svd.t3_share_tucker_factors(x.data, sharing_labels, *caps)),
                           ('ut3.t3svd', lambda *caps: ut3.t3svd(ux, masks, *caps)),
                           ('backend ut3svd', lambda *caps: ut3_svd.ut3svd(ux.supercores, ux.shape, masks.data, *caps))]:
            with self.subTest(name):
                call()
                with self.assertRaises(TypeError):
                    call(2, 3)


class TestAccepted(unittest.TestCase):
    """Inputs the mathematics has, written into the patterns, give what a computation without them gives."""

    def test_a_negative_mode_counts_from_the_end(self):
        """At d = 3, ii = -2 is ii = 1."""
        rng = np.random.default_rng(1)
        x = _t3(rng, (4, 5, 6), (2, 3, 2), (1, 3, 4, 1))
        for f in (t3orth.t3_left_svd_tt_core, t3orth.t3_right_svd_tt_core, t3orth.t3_down_svd_tt_core,
                  t3orth.t3_up_svd_tt_core, t3orth.t3_down_svd_tucker_core,
                  t3orth.t3_orthogonalize_relative_to_tucker_core, t3orth.t3_orthogonalize_relative_to_tt_core):
            with self.subTest(function=f.__name__):
                a, b = _leaves(f(x, -2)), _leaves(f(x, 1))
                self.assertEqual(len(a), len(b))
                for p, q in zip(a, b):
                    np.testing.assert_array_equal(p, q)

    def test_z_may_carry_a_stack_of_its_own_in_the_corewise_transpose(self):
        """A stack K of z in front of the point's C: the gradient of each element of K."""
        rng = np.random.default_rng(2)
        theta = _t3(rng, (4, 5, 6), (2, 3, 2), (1, 3, 2, 1), stack=(2,))
        z = _t3(rng, (4, 5, 6), (3, 3, 3), (1, 3, 3, 1), stack=(3, 2))
        grad = t3la.t3_inner_product_corewise_transpose(z, theta)
        for k in range(3):
            zk = tuple(tuple(G[k] for G in part) for part in z)
            ref = t3la.t3_inner_product_corewise_transpose(zk, theta)
            for got, want in zip(grad[0] + grad[1], ref[0] + ref[1]):
                np.testing.assert_allclose(got[k], want, rtol=1e-12, atol=1e-12)

    def test_the_sharing_residual_of_factors_with_a_stack(self):
        """Factors with a stack, as a tangent's Tucker coordinates (K+C): one residual per stack element."""
        rng = np.random.default_rng(3)
        tucker, _ = _t3(rng, (4, 4, 5), (2, 2, 3), (1, 2, 2, 1), stack=(3, 2))
        tied = (tucker[0], tucker[0], tucker[2])
        self.assertTrue(np.array_equal(sharing.tucker_sharing_residual(tied, (0, 0, 1)), np.zeros((3, 2))))
        self.assertTrue(np.all(sharing.tucker_sharing_residual(tucker, (0, 0, 1)) > 0))

    def test_sharing_labels_in_a_list(self):
        """A list of labels is the tuple of its labels."""
        rng = np.random.default_rng(4)
        x = _t3(rng, (4, 4, 5), (2, 2, 3), (1, 2, 2, 1))
        self.assertEqual(sharing.validate_sharing([0, 0, 1], (4, 4, 5)), sharing.validate_sharing((0, 0, 1), (4, 4, 5)))
        np.testing.assert_array_equal(sharing.tucker_sharing_residual(x[0], [0, 0, 1]),
                                      sharing.tucker_sharing_residual(x[0], (0, 0, 1)))

    def test_ranks_per_stack_element_are_each_element_alone(self):
        """Rank arrays (d,)+C and (d+1,)+C: each column is the sequence call."""
        tucker = np.array([[2, 2], [3, 5], [2, 1]])
        tt = np.array([[1, 1], [2, 2], [2, 1], [1, 1]])
        got = ranks.compute_minimal_ranks((3, 10, 4), tucker, tt)
        for c in range(2):
            want = ranks.compute_minimal_ranks((3, 10, 4), tuple(tucker[:, c]), tuple(tt[:, c]))
            self.assertEqual((tuple(got[0][:, c]), tuple(got[1][:, c])), want)

    def test_caps_as_an_integer_array(self):
        """Rank caps as a sequence of d+1 integers or an integer array of d+1 give one result."""
        rng = np.random.default_rng(5)
        x = _t3(rng, (4, 5, 6), (3, 4, 3), (1, 3, 4, 1))
        a, _, _ = t3svd.t3svd(x, max_tt_ranks=(1, 2, 3, 1))
        b, _, _ = t3svd.t3svd(x, max_tt_ranks=np.array([1, 2, 3, 1]))
        for p, q in zip(a[0] + a[1], b[0] + b[1]):
            np.testing.assert_array_equal(p, q)


if __name__ == '__main__':
    unittest.main()
