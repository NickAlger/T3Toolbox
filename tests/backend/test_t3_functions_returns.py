# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The properties that the signatures of ``t3_operations``, ``t3_linalg`` and their uniform twins state of what they return: each
stated word, by the plain contractions of ``tests/_properties.py``, on T3s that have it, with legs of size 1 and wide, a stack, and masks
with and without gaps. And what the comments of the truncating products say of their results."""
import unittest

import numpy as np

import _properties
import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox.backend.algebra.t3_linalg as t3la
import t3toolbox.backend.algebra.t3_operations as t3ops
import t3toolbox.backend.algebra.t3_orthogonalization as orth
import t3toolbox.backend.algebra.ut3_linalg as ut3la
import t3toolbox.backend.algebra.ut3_masking as ut3m
import t3toolbox.backend.algebra.ut3_operations as ut3ops
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.base.type_patterns import signature_statements

randn = np.random.randn


def _points():
    """Ragged T3s: minimal ranks or not, legs of size 1 or wide, a stack or none; as they are and in the orthogonal forms."""
    for ranks in ((2, 3, 2), (4, 5, 7)):
        for legs in ((1, 1), (2, 3)):
            for C in ((), (2,)):
                x = t3.TuckerTensorTrain.randn((4, 5, 6), ranks, (legs[0], 2, 3, legs[1]), stack_shape=C).data
                yield from (x, orth.t3_left_orthogonalize(x), orth.t3_right_orthogonalize(x),
                            orth.t3_orthogonalize_relative_to_tucker_core(x, 2))


def _with_gaps(data):
    """The same uniform T3 with its slots reversed, so that the padding comes first."""
    tk, tt, shape, (mn, mr) = data
    return tk[..., ::-1, :], tt[..., ::-1, ::-1, ::-1], shape, (mn[..., ::-1], mr[..., ::-1])


def _halves(on_cores, on_masks, data, *args):
    """An operation of two halves on the raw data of a uniform T3: its supercores by one, its masks by the other."""
    shape, *masks = on_masks((data[2], *data[3]), *args)
    return on_cores(data[:2], *args) + (shape, tuple(masks))


class TestStatedPropertiesOfReturns(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)

    def _check(self, function, call, points):
        found = signature_statements(function)['return']
        words = [p for _, statement in found for p in statement.properties]
        asked = dict.fromkeys(words, 0)
        for x in points:
            y = call(x)
            for p in words:
                if p.condition is None or _properties.holds(p.word, x):
                    asked[p] += 1
                    self.assertTrue(_properties.holds(p.word, y), '%s: %s' % (function.__name__, p.word))
        self.assertTrue(words and all(asked.values()), asked)

    def test_ragged(self):
        def weights(x):
            return tuple(randn(*B.shape[:-1]) for B in x[0]), tuple(randn(*G.shape[:-2]) for G in x[1]) + (randn(*x[1][-1][..., 0, 0, :].shape),)
        for function, call in (
                (t3la.t3_scale,          lambda x: t3la.t3_scale(x, 2.5)),
                (t3ops.t3_pushforward,   lambda x: t3ops.t3_pushforward(x, x)),
                (t3ops.t3_segment,       lambda x: t3ops.t3_segment(x, 0, 2)),
                (t3ops.t3_segment,       lambda x: t3ops.t3_segment(x, 1)),
                (t3ops.t3_sum,           lambda x: t3ops.t3_sum(x, (0,))),
                (t3w_backend.t3_absorb_weights, lambda x: t3w_backend.t3_absorb_weights(x, weights(x)))):
            with self.subTest(function=function.__name__):
                self._check(function, call, _points())

    def test_uniform(self):
        def points():
            for x in _points():
                ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x), N=7, n=8, r=4).data
                yield from (ux, _with_gaps(ux))

        def weights(x):
            return x[3][0] * 1.5, x[3][1] * 1.5, x[3]
        for function, call in (
                (ut3la.ut3_scale,                lambda x: ut3la.ut3_scale(x, 2.5)),
                (ut3la._ut3_left_orthogonalized, ut3la._ut3_left_orthogonalized),
                (ut3ops.ut3_squash_tails,        ut3ops.ut3_squash_tails),
                (ut3ops.ut3_corewise_add,        lambda x: ut3ops.ut3_corewise_add(x, x[:2])),
                (ut3ops.ut3_pushforward,         lambda x: ut3ops.ut3_pushforward(x, x[:2])),
                (ut3ops.ut3_pushforward_on_point_legs, lambda x: ut3ops.ut3_pushforward_on_point_legs(x, x[:2])),
                (ut3ops.ut3_narrowed,            lambda x: ut3ops.ut3_narrowed(_halves(ut3ops.ut3_widened, ut3m.ut3_widened_masks, x, 9, 6), 8, 5)),
                (t3w_backend.ut3_absorb_weights,      lambda x: t3w_backend.ut3_absorb_weights(x, weights(x)))):
            with self.subTest(function=function.__name__):
                self._check(function, call, points())

    def test_uniform_supercores_alone(self):
        def points():                                                    # every slot is real, so all the ranks of a kind are equal
            for C in ((), (2,)):
                x = t3.TuckerTensorTrain.randn((5, 5, 5), (3, 3, 3), (2, 2, 2, 2), stack_shape=C).data
                yield from (tuple(np.stack(cores) for cores in y) for y in (x, orth.t3_right_orthogonalize(x)))
        for a, b in ((0, 2), (1, None)):
            self._check(ut3ops.ut3_segment, lambda x: ut3ops.ut3_segment(x, a, b), points())

    def test_uniform_masks_alone(self):
        def points():
            for x in _points():
                ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x), N=7, n=8, r=4).data
                yield from ((shape, *masks) for _, _, shape, masks in (ux, _with_gaps(ux)))
        for function, args in ((ut3m.ut3_widened_masks, (9, 6)), (ut3m.ut3_segment_masks, (0, 2)), (ut3m.ut3_segment_masks, (1,)),
                               (ut3m.ut3_reverse_masks, ())):
            with self.subTest(function=function.__name__, args=args):
                self._check(function, lambda m: function(m, *args), points())

    def test_pieces_and_reversals_of_orthogonal_forms(self):
        left, right = 'orthogonal(tt[d-1])', 'orthogonal(tt[0])'
        for legs in ((1, 1), (2, 3)):
            x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (legs[0], 2, 3, legs[1])).data
            ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*orth.t3_left_orthogonalize(x)), n=5, r=4).data
            for a, b in ((0, 2), (1, 3)):
                self.assertTrue(_properties.holds(left, t3ops.t3_segment(orth.t3_left_orthogonalize(x), a, b)))
                self.assertTrue(_properties.holds(left, _halves(ut3ops.ut3_segment, ut3m.ut3_segment_masks, ux, a, b)))
            self.assertTrue(_properties.holds(right, _halves(ut3ops.ut3_reverse, ut3m.ut3_reverse_masks, ux)))

    def test_truncating_products(self):
        left, right = 'orthogonal(tt[d-1])', 'orthogonal(tt[0])'
        for C in ((), (2,)):
            for wide in (False, True):
                rx, ry = ((2, 3, 3, 3), (2, 2, 3, 2)) if wide else ((1, 3, 3, 1), (1, 2, 3, 1))
                x, y = (t3.TuckerTensorTrain.randn((4, 5, 6), n, r, stack_shape=C).data
                        for n, r in (((2, 3, 2), rx), ((2, 1, 2), ry)))
                for cap in (3, 50):
                    results = [(left, t3la.t3m_form_then_round(x, y, max_tt_ranks=cap)),
                               (left, t3la.t3m_inplace_fused(x, y, max_tt_ranks=cap))]
                    if not wide:                # by swaps: legs of size 1 only
                        results += [(right, t3la.t3m_swap(x, y, max_tt_ranks=cap)),
                                    (left,  t3la.t3m_swap(x, y, max_tt_ranks=cap, oversample=2))]
                    exact = t3.TuckerTensorTrain(*t3la.t3_mult(x, y))
                    for form, z in results:
                        z = t3.TuckerTensorTrain(*z)
                        with self.subTest(C=C, wide=wide, cap=cap, form=form):
                            self.assertTrue(_properties.holds(form, z))
                            self.assertEqual(z.tt_ranks[::3], exact.tt_ranks[::3])      # the legs
                            self.assertTrue(all(np.less_equal(z.tucker_ranks, exact.tucker_ranks)))
                            self.assertTrue(all(np.less_equal(z.tt_ranks, exact.tt_ranks)))


if __name__ == '__main__':
    unittest.main()
