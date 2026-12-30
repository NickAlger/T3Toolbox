# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the tangent functions of ``backend/algebra/tv_operations.py`` parse (stage B4b of the matcher arc).

A wrong argument is refused by the function's name and the argument's name (the sentence is not pinned). The
tangent is where the stacks are easy to confuse: its frame is at ``C``, its coordinates at ``K + C``. Inputs the
mathematics has are accepted and agree with a computation that does not use them: a closing vector per frame shared
by the tangents at it; core directions with the point's last bond.
"""
import re
import unittest

import numpy as np

import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.tv_operations as tvo


def _t3(rng, shape, tucker_ranks, tt_ranks, stack=()):
    tucker = tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape))
    tt = tuple(rng.standard_normal(stack + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1])) for i in range(len(shape)))
    return tucker, tt


def _frame_and_centers(rng, stack=(), tt_ranks=(1, 3, 2, 1)):
    return fvc.t3_orthogonal_representations(_t3(rng, (5, 6, 7), (2, 3, 2), tt_ranks, stack))


def _coordinates(rng, frame, K=(), C=None):
    tucker_shapes, tt_shapes = fvo.fv_coordinate_shapes(frame)
    C = frame[0][0].shape[:-2] if C is None else C
    return (tuple(rng.standard_normal(K + C + s) for s in tucker_shapes),
            tuple(rng.standard_normal(K + C + s) for s in tt_shapes))


def _one(tree, k):
    """Element ``k`` of the leading axis of every array of a tree of tuples."""
    return tuple(_one(t, k) for t in tree) if isinstance(tree, tuple) else tree[k]


class TestRefusals(unittest.TestCase):
    """Each converted function refuses a wrong argument by its own name and the argument's."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        frame, centers = _frame_and_centers(rng, stack=(3,))
        v = _coordinates(rng, frame, K=(4,))
        elsewhere = _coordinates(rng, frame, K=(4,), C=(2,))                 # K + C = (4, 2) does not end in (3,)
        lf = fvo.fv_lift_factors(frame, centers, 1e-3)
        y = tuple(tuple(rng.standard_normal((4,) + a.shape) for a in part) for part in fvo.fv_point_cores(frame, centers))
        y_wrong_end = (y[0], y[1][:-1] + (rng.standard_normal((4, 3, 2, 1, 2)),))   # the last bond is not rR[d] = 1
        wide, wide_centers = _frame_and_centers(rng, stack=(3,), tt_ranks=(2, 3, 2, 1))
        rows = [
            ('tv_to_dense', 'coordinates', ValueError, lambda: tvo.tv_to_dense(frame, elsewhere)),
            ('tv_to_dense', 'frame', TypeError, lambda: tvo.tv_to_dense(v, frame)),                   # the wrong order
            ('tv_to_dense', 'left_boundary', ValueError,                                             # a trailing part
             lambda: tvo.tv_to_dense(frame, _coordinates(rng, frame, K=(4, 5)), rng.standard_normal((5, 3, 1)))),
            ('tv_orthogonal_gauge_projection', 'coordinates', ValueError,
             lambda: tvo.tv_orthogonal_gauge_projection(frame, elsewhere)),
            ('tv_oblique_gauge_projection', 'coordinates', ValueError,
             lambda: tvo.tv_oblique_gauge_projection(frame, _coordinates(rng, frame, C=(1,)))),     # size 1 for 3
            ('tv_to_t3', 'coordinates', ValueError, lambda: tvo.tv_to_t3(frame, elsewhere)),
            ('tv_project_t3_onto_tangent_space', 'x', ValueError,
             lambda: tvo.tv_project_t3_onto_tangent_space(frame, _t3(rng, (5, 6, 8), (2, 2, 2), (1, 2, 2, 1), (3,)))),
            ('tv_project_t3_onto_tangent_space', 'left boundary leg', ValueError,
             lambda: tvo.tv_project_t3_onto_tangent_space(wide, _t3(rng, (5, 6, 7), (2, 2, 2), (1, 2, 2, 1), (3,)))),
            ('tv_project_dense_onto_tangent_space', 'left_boundary', ValueError,
             lambda: tvo.tv_project_dense_onto_tangent_space(wide, rng.standard_normal((3, 5, 6, 7)), None, np.ones(3))),
            ('tv_project_dense_onto_tangent_space', 'Z', ValueError,
             lambda: tvo.tv_project_dense_onto_tangent_space(frame, rng.standard_normal((2, 5, 6, 7)))),
            ('tv_corewise_lift', 'coordinates', ValueError, lambda: tvo.tv_corewise_lift(frame, elsewhere, lf)),
            ('tv_corewise_lift', 'lift_factors.tucker_pinvs', ValueError,
             lambda: tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(*_frame_and_centers(rng, stack=(2,)), 1e-3))),
            ('tv_corewise_lift_transpose', 'core_directions', ValueError,
             lambda: tvo.tv_corewise_lift_transpose(frame, y_wrong_end, lf)),
            ('tv_unstack_tangent_stack', 'coordinates', ValueError, lambda: tvo.tv_unstack_tangent_stack(frame, elsewhere)),
            ('tv_unstack_frame_stack', 'coordinates', ValueError, lambda: tvo.tv_unstack_frame_stack(frame, elsewhere)),
            ('tv_gauge_residual', 'coordinates', ValueError, lambda: tvo.tv_gauge_residual(frame, elsewhere)),
            ('tv_gauge_residual', 'scale', ValueError, lambda: tvo.tv_gauge_residual(frame, v, scale=np.ones((2, 4, 3)))),
            ('tv_retract', 'centers', ValueError,
             lambda: tvo.tv_retract(frame, _frame_and_centers(rng, stack=(2,))[1], _coordinates(rng, frame))),
            ('tv_to_dense', 'left_boundary', ValueError,                                             # per tangent
             lambda: tvo.tv_to_dense(frame, v, rng.standard_normal((4, 3, 1)))),
            ('tv_squash_tails', 'left_boundary', ValueError,                                         # per tangent
             lambda: tvo.tv_squash_tails(frame, v, rng.standard_normal((4, 3, 1)))),
            ('tv_segment', 'coordinates', ValueError, lambda: tvo.tv_segment(frame, (v[0], v[1][:2]), 0, 1)),
            ('tv_concatenate', 'pieces[1][1]', ValueError,
             lambda: tvo.tv_concatenate([tvo.tv_segment(frame, v, 0, 1), (fvo.fv_segment(frame, 1), (v[0][:1], v[1][1:]))])),
            ('tv_concatenate', 'pieces[1][1]', ValueError,                                           # K = (4,) and (2,)
             lambda: tvo.tv_concatenate([tvo.tv_segment(frame, v, 0, 1),
                                         tvo.tv_segment(frame, _coordinates(rng, frame, K=(2,)), 1)])),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: (.|\n)*%s' % (name, re.escape(argument))):
                    call()

    def test_the_confusions_of_K_and_C_read_plainly(self):
        """A frame at ``C = (3,)``: coordinates whose stack does not end in it, the two given in the other order, and
        coordinates with no stack at all."""
        rng = np.random.default_rng(1)
        frame, _ = _frame_and_centers(rng, stack=(3,))
        with self.assertRaises(ValueError) as caught:
            tvo.tv_to_dense(frame, _coordinates(rng, frame, K=(4,), C=(2,)))
        self.assertIn('disagree on C', str(caught.exception))
        self.assertIn('(4, 2, 2, 5)', str(caught.exception))
        self.assertIn('(3, 2, 5)', str(caught.exception))
        with self.assertRaisesRegex(TypeError, 'other order'):
            tvo.tv_to_dense(_coordinates(rng, frame, K=(4,)), frame)
        with self.assertRaisesRegex(ValueError, r'^tv_to_dense: coordinates.V\[0\] has shape \(2, 5\)(.|\n)*C has 1 axis'):
            tvo.tv_to_dense(frame, _coordinates(rng, frame, C=()))

    def test_a_refusal_names_the_caller_given(self):
        rng = np.random.default_rng(2)
        frame, _ = _frame_and_centers(rng)
        with self.assertRaisesRegex(ValueError, r'^ManifoldGeometry.inner: coordinates'):
            tvo.tv_oblique_gauge_projection(frame, _coordinates(rng, frame, C=(2,))[:1] + ((),), who='ManifoldGeometry.inner')


class TestAccepted(unittest.TestCase):
    """Inputs the mathematics has, written into the patterns, give what a computation without them gives."""

    def test_a_closing_vector_per_frame_is_shared_by_the_tangents_at_it(self):
        rng = np.random.default_rng(3)
        frame, _ = _frame_and_centers(rng, stack=(2,), tt_ranks=(2, 3, 2, 3))
        v = _coordinates(rng, frame, K=(4,))
        a, b = rng.standard_normal((2, 2)), rng.standard_normal((2, 3))       # C + (rL[0],), C + (rR[d],)
        dense = tvo.tv_to_dense(frame, v, a, b)
        squashed_frame, squashed = tvo.tv_squash_tails(frame, v, a, b)
        for k in range(4):
            one = _one(v, k)
            expected = tvo.tv_to_dense(frame, one, a, b)                      # one tangent at each frame
            np.testing.assert_allclose(dense[k], expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(tvo.tv_to_dense(squashed_frame, _one(squashed, k)), expected,
                                       rtol=1e-12, atol=1e-12)

    def test_the_lift_transpose_takes_the_point_cores_shapes(self):
        """The last TT direction has the bonds of ``Hc[d-1]``, ``(rL[d-1], rR[d])``, not those of a left core."""
        rng = np.random.default_rng(4)
        frame, centers = _frame_and_centers(rng, stack=(2,), tt_ranks=(1, 3, 2, 5))
        lf = fvo.fv_lift_factors(frame, centers, 1e-2)
        v = _coordinates(rng, frame, K=(3,))
        y = tuple(tuple(rng.standard_normal((3,) + a.shape) for a in part) for part in fvo.fv_point_cores(frame, centers))
        self.assertNotEqual(frame[2][-1].shape[-1], frame[3][-1].shape[-1])  # rL[d] = 4, rR[d] = 5 here
        Lv, LTy = tvo.tv_corewise_lift(frame, v, lf), tvo.tv_corewise_lift_transpose(frame, y, lf)
        self.assertEqual(Lv[1][-1].shape, y[1][-1].shape)
        dot = lambda a, b: sum(np.sum(p * q, axis=tuple(range(-p.ndim + 2, 0))) for p, q in zip(a[0] + a[1], b[0] + b[1]))
        np.testing.assert_allclose(dot(Lv, y), dot(v, LTy), rtol=1e-12)

    def test_a_scale_on_a_trailing_part_of_the_stack(self):
        """``scale`` broadcasts against ``K + C`` by numpy's rule, as before: one scale per element of a trailing
        part is that scale repeated."""
        rng = np.random.default_rng(5)
        frame, _ = _frame_and_centers(rng, stack=(3,))
        v = _coordinates(rng, frame, K=(4, 5))
        s = rng.uniform(1, 2, (5, 3))
        np.testing.assert_array_equal(tvo.tv_gauge_residual(frame, v, scale=s),
                                      tvo.tv_gauge_residual(frame, v, scale=np.broadcast_to(s, (4, 5, 3))))

    def test_one_tensor_is_projected_at_every_frame(self):
        """``x`` with axes of size 1 for a stack of frames: each frame's projection of the one tensor. With no stack: refused."""
        rng = np.random.default_rng(7)
        frame, _ = _frame_and_centers(rng, stack=(2, 3))
        x = _t3(rng, (5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        x_over_C = tuple(tuple(np.broadcast_to(c, (2, 3) + c.shape) for c in part) for part in x)
        x_once = tuple(tuple(c[None, None] for c in part) for part in x)
        got, expected = tvo.tv_project_t3_onto_tangent_space(frame, x_once), tvo.tv_project_t3_onto_tangent_space(frame, x_over_C)
        for a, b in zip(got[0] + got[1], expected[0] + expected[1]):
            self.assertEqual(a.shape[:2], (2, 3))
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
        for bad in (x, tuple(tuple(c[0] for c in part) for part in x_over_C)):
            with self.assertRaisesRegex(ValueError, r'^tv_project_t3_onto_tangent_space: x'):
                tvo.tv_project_t3_onto_tangent_space(frame, bad)

    def test_a_tangents_dense_tensor_is_its_t3s(self):
        rng = np.random.default_rng(6)
        frame, _ = _frame_and_centers(rng, stack=(2,), tt_ranks=(2, 3, 2, 3))
        v = _coordinates(rng, frame, K=(4,))
        closing = rng.standard_normal(2), rng.standard_normal(3)
        np.testing.assert_allclose(t3c.t3_to_dense(tvo.tv_to_t3(frame, v), *tvo.tv_to_t3_boundaries(frame, v, *closing)),
                                   tvo.tv_to_dense(frame, v, *closing), rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
