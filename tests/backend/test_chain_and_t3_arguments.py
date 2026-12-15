# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the chain and T3 functions of ``backend/algebra`` parse (stage B3a of the matcher arc).

A wrong argument is refused by the function's name and the argument's name (the sentence is not pinned). Inputs that
the mathematics has and that the parse now states are accepted, and agree with a computation that does not use them:
a closing vector per base point shared by a stack of chains, weights shared by a stack of T3s, the zippers' one call
path with a tuple and a supercore (to be repaired in stage B5), a list where a tuple of sizes is due.
"""
import re
import unittest

import numpy as np

import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.t3_operations as t3o
import t3toolbox.backend.algebra.tt_operations as tto
import t3toolbox.backend.algebra.tt_orthogonalization as tt_orth


def _t3(rng, shape, tucker_ranks, tt_ranks, stack=()):
    tucker = tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape))
    tt = tuple(rng.standard_normal(stack + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1])) for i in range(len(shape)))
    return tucker, tt


def _weights(rng, tucker_ranks, tt_ranks, stack=()):
    return (tuple(rng.uniform(0.5, 2.0, stack + (n,)) for n in tucker_ranks),
            tuple(rng.uniform(0.5, 2.0, stack + (r,)) for r in tt_ranks))


class TestRefusals(unittest.TestCase):
    """Each converted function refuses a wrong argument by its own name and the argument's."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        shape, n, r = (4, 5, 6), (2, 3, 2), (2, 3, 4, 1)
        x = _t3(rng, shape, n, r, stack=(3,))
        y = _t3(rng, shape, (3, 3, 3), (1, 2, 2, 1), stack=(3,))
        w = _weights(rng, n, r, stack=(3,))
        tucker, tt = x
        short = (tucker[:2], tt)                                          # a Tucker core missing
        broken_tt = (tt[0], rng.standard_normal((3, 5, 3, 4)), tt[2])     # bond 1 is 3 on the left core, 5 here
        A = [G[0] for G in tt]
        Adot = [np.stack([G, G]) for G in A]
        rows = [
            ('t3_zeros', 'tucker_ranks', ValueError, lambda: t3k.t3_zeros(shape, (2, 3), r)),
            ('t3_corewise_randn', 'tt_ranks', ValueError, lambda: t3k.t3_corewise_randn(shape, n, (1, 2, 2))),
            ('t3_ones', 'stack_shape', TypeError, lambda: t3k.t3_ones(shape, stack_shape=4)),
            ('t3_to_dense', 'x', ValueError, lambda: t3c.t3_to_dense(short)),
            ('t3_to_dense', 'left_boundary', ValueError, lambda: t3c.t3_to_dense(x, left_boundary=np.ones(3))),
            ('t3_to_dense_chain', 'tt_cores', ValueError, lambda: t3c.t3_to_dense_chain(tucker, broken_tt)),
            ('t3_from_vector', 'tt_ranks', ValueError, lambda: t3c.t3_from_vector(np.ones(500), shape, n, r[:3])),
            ('t3_from_vector', 'x_flat', ValueError,
             lambda: t3c.t3_from_vector(np.append(t3c.t3_to_vector(x), 0.0), shape, n, r, stack_shape=(3,))),
            ('t3_from_vector', 'x_flat', ValueError,
             lambda: t3c.t3_from_vector(t3c.t3_to_vector(x)[:-1], shape, n, r, stack_shape=(3,))),
            ('t3_to_tensor_train', 'x', ValueError, lambda: t3c.t3_to_tensor_train(short)),
            ('t3_from_tensor_train', 'tt_cores', ValueError, lambda: t3c.t3_from_tensor_train(broken_tt)),
            ('t3_from_canonical', 'factors', ValueError,
             lambda: t3c.t3_from_canonical([np.ones((2, 4)), np.ones((3, 5))])),
            ('t3_absorb_tucker_into_tt', 'tucker_cores', TypeError,
             lambda: t3o.t3_absorb_tucker_into_tt(np.stack(tucker[:1]), tt[:1])),
            ('t3_pushforward', 'directions', ValueError, lambda: t3o.t3_pushforward(x, y)),
            ('t3_squash_tails', 'right_boundary', ValueError,
             lambda: t3o.t3_squash_tails(x, right_boundary=np.ones((2, 1)))),
            ('t3_segment', 'data', ValueError, lambda: t3o.t3_segment(short, 0, 1)),
            ('t3_segment', 'start', ValueError, lambda: t3o.t3_segment(x, 2, 1)),
            ('t3_concatenate', 'xx[0]', ValueError, lambda: t3o.t3_concatenate([t3o.t3_segment(x, 0, 1), y])),
            ('t3_concatenate', 'xx[1]', ValueError,
             lambda: t3o.t3_concatenate([t3o.t3_segment(x, 0, 2), t3o.t3_segment(_t3(rng, shape, n, r, (2,)), 2)])),
            ('tucker_change_core_shapes', 'new_shape', ValueError,
             lambda: t3o.tucker_change_core_shapes(tucker, (4, 5), n)),
            ('t3_stack', 'xx[1]', ValueError, lambda: t3o.t3_stack((t3o.t3_unstack(x)[0], t3o.t3_unstack(y)[0]))),
            ('t3_unstack', 'x', ValueError, lambda: t3o.t3_unstack(short)),
            ('t3_core_shapes', 'tt_ranks', ValueError, lambda: t3o.t3_core_shapes(shape, n, r[:3])),
            ('t3_sum', 'x', ValueError, lambda: t3o.t3_sum(short)),
            ('t3_sum', 'axis', ValueError, lambda: t3o.t3_sum(x, axis=3)),
            ('t3_absorb_weights', 'weights', ValueError,
             lambda: t3o.t3_absorb_weights(x, _weights(rng, n, r, stack=(1,)))),
            ('t3_concatenate_weights', 'weights_B', ValueError,
             lambda: t3o.t3_concatenate_weights(w, _weights(rng, n[:2], r[:3], stack=(3,)))),
            ('t3_kronecker_weights', 'weights_B', ValueError,
             lambda: t3o.t3_kronecker_weights(w, _weights(rng, n, r, stack=(2,)))),
            ('tt_reverse', 'tt_cores', ValueError, lambda: tto.tt_reverse([np.ones((2, 3))])),
            ('tt_squash_tails', 'left_boundary', ValueError, lambda: tto.tt_squash_tails(tt, np.ones(5))),
            ('tt_change_core_shapes', 'new_tt_ranks', ValueError, lambda: tto.tt_change_core_shapes(tt, n, r[:3])),
            ('tt_zipper_left_to_right', 'coresB', ValueError,
             lambda: tto.tt_zipper_left_to_right(tt, [G[..., :1, :] for G in tt])),
            ('tt_zipper_left_to_right', 'left_boundary', ValueError,                # left legs of 2 and 3
             lambda: tto.tt_zipper_left_to_right(tt, _t3(rng, shape, n, (3, 3, 4, 1), (3,))[1], left_boundary=None)),
            ('tt_zipper_right_to_left', 'start', ValueError,
             lambda: tto.tt_zipper_right_to_left(tt, tt, start=np.ones((3, 1, 2)))),
            ('tt_zipper_tangent_left_to_right', 'coresB_dot', ValueError,
             lambda: tto.tt_zipper_tangent_left_to_right(A, A, Adot, Adot[:2])),
            ('tt_zipper_tangent_right_to_left', 'zippers', ValueError,
             lambda: tto.tt_zipper_tangent_right_to_left(A, A, Adot, Adot, zippers=[np.ones((2, 2))] * 4)),
            ('tt_left_orthogonalize', 'tt_cores', ValueError, lambda: tt_orth.tt_left_orthogonalize(broken_tt)),
            ('tt_left_orthogonalize', 'pad_masks', ValueError,
             lambda: tt_orth.tt_left_orthogonalize(tt, pad_masks=(None, None, None))),
            ('tt_right_orthogonalize', 'tt_cores', ValueError, lambda: tt_orth.tt_right_orthogonalize(broken_tt)),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: .*%s' % (name, re.escape(argument))):
                    call()


class TestAccepted(unittest.TestCase):
    """Inputs the mathematics has, written into the patterns, give what a computation without them gives."""

    def test_a_closing_vector_per_base_point_is_shared_by_a_stack_of_chains(self):
        """Chain A of stack K+C, chain B of stack C, a vector of stack C: the zipper of each element of K."""
        rng = np.random.default_rng(1)
        _, A = _t3(rng, (4, 5, 6), (2, 3, 2), (3, 2, 2, 3), stack=(4, 2))       # K = (4,), C = (2,)
        _, B = _t3(rng, (4, 5, 6), (2, 3, 2), (3, 3, 1, 3), stack=(2,))
        b = rng.standard_normal((2, 3))
        for zipper, boundary in ((tto.tt_zipper_left_to_right, 'left_boundary'),
                                 (tto.tt_zipper_right_to_left, 'right_boundary')):
            with self.subTest(zipper=zipper.__name__):
                Z = zipper(A, B, **{boundary: b})
                for k in range(4):
                    Zk = zipper([G[k] for G in A], B, **{boundary: b})
                    self.assertTrue(all(np.allclose(z[k], zk) for z, zk in zip(Z, Zk)))

    def test_weights_shared_by_a_stack(self):
        """Weights with no stack on a stacked T3 are the same weights for each element; a stack of 1 is refused."""
        rng = np.random.default_rng(2)
        x = _t3(rng, (4, 5), (2, 3), (2, 3, 1), stack=(3,))
        w = _weights(rng, (2, 3), (2, 3, 1))
        wC = tuple(tuple(np.broadcast_to(v, (3,) + v.shape) for v in part) for part in w)
        shared, per_element = t3o.t3_absorb_weights(x, w), t3o.t3_absorb_weights(x, wC)
        self.assertTrue(all(np.allclose(a, b) for p, q in zip(shared, per_element) for a, b in zip(p, q)))
        self.assertTrue(t3o.t3_weights_consistent(x, w) and t3o.t3_weights_consistent(x, wC))
        self.assertFalse(t3o.t3_weights_consistent(x, _weights(rng, (2, 3), (2, 3, 1), stack=(1,))))
        self.assertFalse(t3o.t3_weights_consistent(x, _weights(rng, (2, 3), (2, 3, 2), stack=(3,))))

    def test_the_zippers_accept_a_tuple_and_a_supercore_for_now(self):
        """The call path of ut3_linalg into t3_linalg._inner_product_frame_transpose: chain A a tuple, chain B a
        supercore. The supercore is read as its cores (stage B5 repairs the path)."""
        rng = np.random.default_rng(3)
        _, A = _t3(rng, (4, 4, 4), (3, 3, 3), (1, 3, 3, 1))
        _, B = _t3(rng, (4, 4, 4), (3, 3, 3), (3, 3, 3, 3))                     # one shape for every core
        for zipper in (tto.tt_zipper_left_to_right, tto.tt_zipper_right_to_left):
            with self.subTest(zipper=zipper.__name__):
                mixed, ragged = zipper(A, np.stack(B)), zipper(A, B)
                self.assertTrue(all(np.array_equal(m, g) for m, g in zip(mixed, ragged)))

    def test_the_other_mix_of_forms_is_refused(self):
        """A supercore for chain A beside a tuple for chain B is not the known call path: the parse refuses it."""
        rng = np.random.default_rng(4)
        _, A = _t3(rng, (4, 4, 4), (3, 3, 3), (3, 3, 3, 3))
        _, B = _t3(rng, (4, 4, 4), (3, 3, 3), (1, 3, 3, 1))
        for zipper in (tto.tt_zipper_left_to_right, tto.tt_zipper_right_to_left):
            with self.subTest(zipper=zipper.__name__):
                with self.assertRaisesRegex(TypeError, r'^%s: coresA is uniform and coresB is ragged' % zipper.__name__):
                    zipper(np.stack(A), B)

    def test_the_tangent_zippers_take_the_zippers_as_the_zipper_returns_them(self):
        """Beside supercores, the tuple that tt_zipper_*_to_* returns is the same matrices as their stack."""
        rng = np.random.default_rng(5)
        _, A = _t3(rng, (4, 4, 4), (3, 3, 3), (3, 3, 3, 3))
        _, B = _t3(rng, (4, 4, 4), (3, 3, 3), (3, 3, 3, 3))
        Ad, Bd = (np.stack([rng.standard_normal((2,) + G.shape) for G in X], axis=0) for X in (A, B))
        A, B = np.stack(A), np.stack(B)
        for zipper, tangent in ((tto.tt_zipper_left_to_right, tto.tt_zipper_tangent_left_to_right),
                                (tto.tt_zipper_right_to_left, tto.tt_zipper_tangent_right_to_left)):
            with self.subTest(tangent=tangent.__name__):
                Z = zipper(A, B)
                from_tuple = tangent(A, B, Ad, Bd, zippers=Z)
                from_stack = tangent(A, B, Ad, Bd, zippers=np.stack(Z))
                computed = tangent(A, B, Ad, Bd)
                self.assertTrue(all(np.array_equal(a, b) and np.array_equal(a, c)
                                    for a, b, c in zip(from_tuple, from_stack, computed)))

    def test_kronecker_weights_with_one_operand_unstacked(self):
        """Weights of stack () beside weights of stack C: the per-element products; two stacks C refused."""
        rng = np.random.default_rng(6)
        wA = _weights(rng, (2, 3), (2, 3, 1), stack=(3,))
        wB = _weights(rng, (3, 2), (1, 2, 2))
        for product in (t3o.t3_kronecker_weights(wA, wB), t3o.t3_kronecker_weights(wB, wA)):
            self.assertEqual([w.shape for w in product[1]], [(3, 2), (3, 6), (3, 2)])
        product = t3o.t3_kronecker_weights(wA, wB)
        for c in range(3):
            element = t3o.t3_kronecker_weights(tuple(tuple(w[c] for w in part) for part in wA), wB)
            self.assertTrue(all(np.allclose(p[c], e) for P, E in zip(product, element) for p, e in zip(P, E)))
            self.assertTrue(all(np.allclose(e, np.kron(a, b)) for E, A, B in zip(element, wA, wB)
                                for e, a, b in zip(E, [w[c] for w in A], B)))
        with self.assertRaisesRegex(ValueError, r'^t3_kronecker_weights: weights_A .* weights_B'):
            t3o.t3_kronecker_weights(wA, _weights(rng, (3, 2), (1, 2, 2), stack=(2,)))

    def test_any_sequence_of_integers_for_sizes(self):
        """A list, a range, a numpy integer array and concrete jax integers are sizes; floats and booleans are not."""
        expected = ([(2, 2, 4), (2, 3, 5)], [(2, 1, 2, 3), (2, 3, 3, 1)])
        sizes = [([4, 5], [2, 3], [1, 3, 1], [2]), (range(4, 6), range(2, 4), np.array([1, 3, 1]), np.array([2]))]
        try:
            import jax.numpy as jnp
            sizes.append((jnp.array([4, 5]), (jnp.int32(2), 3), [1, jnp.array(3), 1], jnp.array([2])))
        except ImportError:
            pass
        for shape, tucker_ranks, tt_ranks, stack in sizes:
            with self.subTest(shape=type(shape).__name__):
                tucker, tt = t3k.t3_zeros(shape, tucker_ranks, tt_ranks, stack_shape=stack)
                self.assertEqual(([B.shape for B in tucker], [G.shape for G in tt]), expected)
        for wrong in ((4.0, 5), (4, True)):
            with self.subTest(wrong=wrong):
                with self.assertRaisesRegex(TypeError, r'^t3_zeros: shape must be a sequence of integers'):
                    t3k.t3_zeros(wrong, (2, 3), (1, 3, 1))

if __name__ == '__main__':
    unittest.main()
