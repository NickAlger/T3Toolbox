# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the frame and coordinates functions of ``backend/algebra`` parse (stage B4a of the matcher arc).

A wrong argument is refused by the function's name and the argument's name (the sentence is not pinned). Inputs that
the mathematics has and that the parse now states are accepted, and agree with a computation that does not use them:
a term of a stack of tangents is a T3 on the tangents' stack ``K + C``; a tangent index may count from the end; one
tangent paired with each of a stack; weights with no stack shared by a stack of tangents.
"""
import re
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.tv_operations as tvo


def _tied(x, labels):   # a T3's cores (tucker_cores, tt_cores), its Tucker factors tied by the mean
    return sharing.tucker_tie_factors(x[0], labels), tuple(x[1])


def _t3(rng, shape, tucker_ranks, tt_ranks, stack=()):
    tucker = tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape))
    tt = tuple(rng.standard_normal(stack + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1])) for i in range(len(shape)))
    return tucker, tt


def _frame_and_centers(rng, stack=(), tt_ranks=(1, 3, 2, 1), tucker_ranks=(2, 3, 2), **legs):
    return fvc.t3_orthogonal_representations(_t3(rng, (5, 6, 7), tucker_ranks, tt_ranks, stack), **legs)


def _coordinates(rng, frame, K=()):
    tucker_shapes, tt_shapes = fvo.fv_coordinate_shapes(frame)
    C = frame[0][0].shape[:-2]
    return (tuple(rng.standard_normal(K + C + s) for s in tucker_shapes),
            tuple(rng.standard_normal(K + C + s) for s in tt_shapes))


def _frame_weights(rng, frame, stack):
    tucker_shapes, tt_shapes = fvo.fv_coordinate_shapes(frame)
    return (tuple(rng.uniform(0.5, 2, stack + (s[1],)) for s in tt_shapes),        # down: nD
            tuple(rng.uniform(0.5, 2, stack + (s[0],)) for s in tucker_shapes),    # up:   nU
            tuple(rng.uniform(0.5, 2, stack + (s[0],)) for s in tt_shapes),        # left: rL[i]
            tuple(rng.uniform(0.5, 2, stack + (s[2],)) for s in tt_shapes))        # right: rR[i+1]


class TestRefusals(unittest.TestCase):
    """Each converted function refuses a wrong argument by its own name and the argument's."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        frame, centers = _frame_and_centers(rng, stack=(3,))
        other_frame, other_centers = _frame_and_centers(rng, stack=(3,), tucker_ranks=(3, 3, 2))    # rL[1] = 3, not 2
        broken = (frame[0][:2],) + frame[1:]                                  # a down core missing
        v = _coordinates(rng, frame, K=(4,))
        shapes = fvo.fv_coordinate_shapes(frame)
        flat = np.concatenate([c.reshape(-1) for c in v[0] + v[1]])
        w = _frame_weights(rng, frame, (3,))
        x = _t3(rng, (5, 6, 7), (2, 3, 2), (1, 3, 2, 1), (3,))
        wide, wide_centers = _frame_and_centers(rng, stack=(3,), tt_ranks=(2, 3, 2, 1), left_boundary=None)
        tied = t3.TuckerTensorTrain(*_tied(_t3(rng, (6, 6, 7), (2, 2, 2), (1, 3, 2, 1)), (0, 0, 1)))
        tied_frame, tied_centers = fvc.t3_orthogonal_representations(tied.data)
        companion = sharing.fv_shared_frame_data(tied_frame, tied_centers, sharing.validate_sharing((0, 0, 1), (6, 6, 7)))
        stacked = t3.TuckerTensorTrain(*_tied(_t3(rng, (6, 6, 7), (2, 2, 2), (1, 3, 2, 1), (2,)), (0, 0, 1)))
        stacked_frame, stacked_centers = fvc.t3_orthogonal_representations(stacked.data)
        stacked_companion = sharing.fv_shared_frame_data(stacked_frame, stacked_centers, companion.groups)
        v_tied = _coordinates(rng, tied_frame, K=(4,))
        rows = [
            ('fv_coordinate_shapes', 'frame', ValueError, lambda: fvo.fv_coordinate_shapes(broken)),
            ('fv_coordinates_from_vector', 'flat', ValueError,
             lambda: fvo.fv_coordinates_from_vector(np.append(flat, 0.0), shapes, (4, 3))),
            ('fv_coordinates_from_vector', 'flat', ValueError,
             lambda: fvo.fv_coordinates_from_vector(flat, shapes, (3,))),                    # K forgotten: too long
            ('fv_coordinates_from_vector', 'coordinate_shapes', ValueError,
             lambda: fvo.fv_coordinates_from_vector(flat, (shapes[0][:2], shapes[1]), (4, 3))),
            ('fv_coordinates_zeros', 'stack_shape', TypeError, lambda: fvo.fv_coordinates_zeros(shapes, 4)),
            ('fv_coordinates_randn', 'coordinate_shapes', ValueError,
             lambda: fvo.fv_coordinates_randn((shapes[0], shapes[1][:2]))),
            ('fv_coordinates_unit', 'coordinate_shapes', ValueError,
             lambda: fvo.fv_coordinates_unit((shapes[0][:1], shapes[1]), (False, 0, (0, 0)))),
            ('fv_frame_reverse', 'frame', ValueError, lambda: fvo.fv_frame_reverse(broken)),
            ('fv_squash_tails', 'left_boundary', ValueError, lambda: fvo.fv_squash_tails(frame, np.ones(2))),
            ('fv_segment', 'frame', ValueError, lambda: fvo.fv_segment(broken, 0, 1)),
            ('fv_segment', 'start', ValueError, lambda: fvo.fv_segment(frame, 2, 1)),
            ('fv_concatenate', 'frames[1]', ValueError,
             lambda: fvo.fv_concatenate([fvo.fv_segment(frame, 0, 1), fvo.fv_segment(_frame_and_centers(rng, (2,))[0], 1)])),
            ('fv_concatenate', 'frames[1]', ValueError,                        # the left bases at the seam: 2 and 3
             lambda: fvo.fv_concatenate([fvo.fv_segment(frame, 0, 1), fvo.fv_segment(other_frame, 1)])),
            ('fv_frame_orthogonality_residual', 'frame', ValueError, lambda: fvo.fv_frame_orthogonality_residual(broken)),
            ('fv_point_cores', 'centers', ValueError, lambda: fvo.fv_point_cores(frame, other_centers)),
            ('fv_point_coordinates', 'centers', ValueError, lambda: fvo.fv_point_coordinates((centers[0][:2], centers[1]))),
            ('fv_centers_consistency_residual', 'centers', ValueError,
             lambda: fvo.fv_centers_consistency_residual(frame, (None, other_centers[1]))),
            ('fv_zero_point_frame', 'frame', ValueError, lambda: fvo.fv_zero_point_frame(broken)),
            ('fv_center_factors', 'centers', ValueError, lambda: fvo.fv_center_factors(frame, other_centers)),
            ('fv_lift_factors', 'centers', ValueError, lambda: fvo.fv_lift_factors(frame, other_centers, 0.0)),
            ('fv_lift_factors', 'left_boundary', TypeError, lambda: fvo.fv_lift_factors(frame, centers, 0.0, None, np.ones(1))),
            ('fv_lift_factors', 'left boundary leg', ValueError, lambda: fvo.fv_lift_factors(wide, wide_centers, 0.0)),
            ('fv_absorb_weights', 'weights', ValueError, lambda: fvo.fv_absorb_weights(v, _frame_weights(rng, frame, (1,)))),
            ('fv_concatenate_weights', 'weights_B', ValueError,
             lambda: fvo.fv_concatenate_weights(w, tuple(f[:2] for f in w))),
            ('fv_kronecker_weights', 'weights_B', ValueError,
             lambda: fvo.fv_kronecker_weights(w, _frame_weights(rng, frame, (2,)))),
            ('t3weights_to_t3frameweights', 't3_weights', ValueError,
             lambda: fvo.t3weights_to_t3frameweights((w[0], w[2]))),                         # d+1 TT weights due, d given
            ('fv_weighted_norm', 'weights', ValueError, lambda: fvo.fv_weighted_norm(v, tuple(f[:2] for f in w), 2)),
            ('fv_weighted_inner', 'coordinates_B', ValueError,
             lambda: fvo.fv_weighted_inner(_coordinates(rng, frame), v, w, 1)),
            ('t3_corewise_frame', 'x_cores', ValueError, lambda: fvc.t3_corewise_frame((x[0][:2], x[1]))),
            ('fv_to_t3', 'coordinates', ValueError,                            # their stack (4, 2) does not end in (3,)
             lambda: fvc.fv_to_t3((True, 0), frame, _coordinates(rng, _frame_and_centers(rng, (2,))[0], K=(4,)))),
            ('fv_to_t3', 'frame', TypeError, lambda: fvc.fv_to_t3((True, 0), v, frame)),        # the wrong order
            ('fv_to_t3', 'index', ValueError, lambda: fvc.fv_to_t3((True, 3), frame, v)),
            ('t3_orthogonal_representations', 'x', ValueError, lambda: fvc.t3_orthogonal_representations((x[0][:2], x[1]))),
            ('t3_orthogonal_representations', 'left_boundary', ValueError,
             lambda: fvc.t3_orthogonal_representations(x, left_boundary=np.ones(2))),
            ('t3_to_dense', 'x', ValueError, lambda: t3c.t3_to_dense(((x[0][0][0],) + x[0][1:], x[1]))),   # a core unstacked
            ('fv_shared_frame_data', 'centers', ValueError,
             lambda: sharing.fv_shared_frame_data(tied_frame, centers, companion.groups)),
            ('fv_share_tucker_coordinates', 'coordinates_data', ValueError,  # (4,) does not end in the companion's (2,)
             lambda: sharing.fv_share_tucker_coordinates(v_tied, stacked_companion)),
            ('fv_tied_ambient_directions', 'coordinates_data', ValueError,
             lambda: sharing.fv_tied_ambient_directions(v_tied, stacked_companion)),
            ('fv_tied_lift_factors', 'shared_data.svd_s', ValueError,
             lambda: sharing.fv_tied_lift_factors(tied_frame, tied_centers, 0.0, stacked_companion)),
            ('fv_share_tucker_coordinates_corewise', 'coordinates_data', ValueError,
             lambda: sharing.fv_share_tucker_coordinates_corewise((x[0][:2], x[1]), companion.groups)),
            ('fv_tied_coordinates_residual', 'coordinates', ValueError,
             lambda: sharing.fv_tied_coordinates_residual(v_tied, stacked_companion)),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: (.|\n)*%s' % (name, re.escape(argument))):
                    call()

    def test_a_stack_that_does_not_end_in_the_frames_reads_plainly(self):
        """The place for confusion between K and C: the message shows both stacks."""
        rng = np.random.default_rng(1)
        frame, _ = _frame_and_centers(rng, stack=(3,))
        v = _coordinates(rng, _frame_and_centers(rng, (2,))[0], K=(4,))
        with self.assertRaises(ValueError) as caught:
            fvc.fv_to_t3((False, 1), frame, v)
        self.assertIn('(4, 2', str(caught.exception))
        self.assertIn('(3,', str(caught.exception))

    def test_a_predicate_does_not_raise(self):
        rng = np.random.default_rng(2)
        frame, _ = _frame_and_centers(rng, stack=(3,))
        v = _coordinates(rng, frame, K=(4,))
        self.assertTrue(fvo.fv_weights_consistent(v, _frame_weights(rng, frame, (3,))))
        self.assertTrue(fvo.fv_weights_consistent(v, _frame_weights(rng, frame, ())))
        self.assertFalse(fvo.fv_weights_consistent(v, _frame_weights(rng, frame, (1,))))
        self.assertFalse(fvo.fv_weights_consistent(v, tuple(f[:2] for f in _frame_weights(rng, frame, (3,)))))


class TestAccepted(unittest.TestCase):
    """Inputs the mathematics has, written into the patterns, give what a computation without them gives."""

    def test_a_term_of_a_stack_of_tangents_is_a_t3_on_the_tangents_stack(self):
        rng = np.random.default_rng(3)
        frame, _ = _frame_and_centers(rng, stack=(2,))
        v = _coordinates(rng, frame, K=(4,))                                  # K = (4,), C = (2,)
        for index in ((False, 0), (False, 2), (True, 1), (True, 2)):
            with self.subTest(index=index):
                term = fvc.fv_to_t3(index, frame, v)
                self.assertEqual({c.shape[:2] for c in term[0] + term[1]}, {(4, 2)})
                x = t3.TuckerTensorTrain(*term)                               # an honest T3: one stack
                dense = np.stack([t3c.t3_to_dense(fvc.fv_to_t3(index, frame, tuple(tuple(c[k] for c in part)
                                                                                     for part in v)))
                                  for k in range(4)])                         # one tangent at a time
                np.testing.assert_allclose(x.to_dense(), dense, rtol=1e-12, atol=1e-12)

    def test_an_index_may_count_from_the_end(self):
        rng = np.random.default_rng(4)
        frame, _ = _frame_and_centers(rng)
        v = _coordinates(rng, frame)
        for use_tt in (False, True):
            for ii in (-3, -1):
                a, b = fvc.fv_to_t3((use_tt, ii), frame, v), fvc.fv_to_t3((use_tt, ii + 3), frame, v)
                self.assertTrue(all(p is q for p, q in zip(a[0] + a[1], b[0] + b[1])))

    def test_a_uniform_term_takes_the_tangents_stack_too(self):
        """Frames whose cores have one shape stack into supercores; a term of a stack of tangents was refused there."""
        rng = np.random.default_rng(5)
        D = tuple(rng.standard_normal((2, 3, 6)) for _ in range(3))
        G = tuple(rng.standard_normal((2, 4, 3, 4)) for _ in range(3))
        frame = (D, G, G, G)
        v = (tuple(rng.standard_normal((5, 2, 3, 6)) for _ in range(3)), tuple(rng.standard_normal((5, 2, 4, 3, 4))
                                                                              for _ in range(3)))
        uniform = tuple(np.stack(store) for store in frame)
        for index in ((False, 1), (True, 2)):
            ragged_term = fvc.fv_to_t3(index, frame, v)
            uniform_term = fvc.fv_to_t3(index, uniform, tuple(np.stack(part) for part in v))
            for part in range(2):
                np.testing.assert_array_equal(uniform_term[part], np.stack(ragged_term[part]))

    def test_one_tangent_is_paired_with_each_of_a_stack(self):
        rng = np.random.default_rng(6)
        frame, _ = _frame_and_centers(rng, stack=(2,))
        A, B = _coordinates(rng, frame, K=(4,)), _coordinates(rng, frame)
        B_over_K = tuple(tuple(np.broadcast_to(c, (4,) + c.shape) for c in part) for part in B)
        for weights_stack in ((2,), ()):                                     # with no stack, C is not known
            w = _frame_weights(rng, frame, weights_stack)
            np.testing.assert_allclose(fvo.fv_weighted_inner(A, B, w, 2), fvo.fv_weighted_inner(A, B_over_K, w, 2),
                                       rtol=1e-14)

    def test_weights_with_no_stack_are_shared_by_the_stack(self):
        rng = np.random.default_rng(7)
        frame, _ = _frame_and_centers(rng, stack=(2,))
        v = _coordinates(rng, frame, K=(4,))
        w = _frame_weights(rng, frame, ())
        w_over_C = tuple(tuple(np.broadcast_to(c, (2,) + c.shape) for c in f) for f in w)
        (V, H), (V2, H2) = fvo.fv_absorb_weights(v, w), fvo.fv_absorb_weights(v, w_over_C)
        for a, b in zip(V + H, V2 + H2):
            np.testing.assert_array_equal(a, b)

    def test_a_tangents_dense_tensor_is_the_sum_of_its_terms(self):
        """``tv_to_dense`` over a stack of tangents, each boundary form, against one tangent at a time."""
        rng = np.random.default_rng(8)
        frame, _ = _frame_and_centers(rng, stack=(2,), tt_ranks=(2, 3, 2, 3), left_boundary=None, right_boundary=None)
        v = _coordinates(rng, frame, K=(4,))
        b_left = {'ones': 'ones', 'open': None, 'one': rng.standard_normal(2), 'C': rng.standard_normal((2, 2)),
                  'K+C': rng.standard_normal((4, 2, 2))}
        for form, left in b_left.items():
            with self.subTest(left_boundary=form):
                got = tvo.tv_to_dense(frame, v, left, None)
                for k in range(4):
                    one = tuple(tuple(c[k] for c in part) for part in v)
                    left_k = left[k] if form == 'K+C' else left
                    expected = sum(t3c.t3_to_dense(fvc.fv_to_t3(index, frame, one), left_k, None)
                                   for index in [(False, i) for i in range(3)] + [(True, i) for i in range(3)])
                    np.testing.assert_allclose(got[k], expected, rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
