"""The property words mean what ``_properties.holds`` says, and the returns that state one have it. The definitions are first
shown to tell: each is false of an object without the property. The rest of the suite asks them of every stated return in test
mode (``_comment_test_mode.py``); here are the methods whose returns state one, on both layers, with gaps, stacks and open legs."""
import unittest

import numpy as np

import _properties
import t3toolbox as t3t
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform as ut3
import t3toolbox.uniform_tangent_vectors as ubv        # the older classes, in TestTheReturns

T3, UT3 = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain
SHAPE, SHARING = (6, 6, 7), ('a', 'a', 'b')
OPEN = dict(left_boundary='open', right_boundary='open')


class TestTheDefinitions(unittest.TestCase):
    def test_each_is_false_of_something(self):
        np.random.seed(0)
        x = T3.randn(SHAPE, (3, 3, 2), (1, 3, 2, 1))
        p, wide = t3m.MANIFOLD.base_point(x), T3.randn(SHAPE, (2, 2, 2), (1, 5, 2, 1))                       # r[1] > r[0]*n[0]
        u, masks = ut3.from_t3(x)
        raw = lambda x, masks: (*x.supercores, x.shape, masks.data)
        bad = bvf.T3Frame((2.0 * p.frame.down_tucker_cores[0],) + tuple(p.frame.down_tucker_cores[1:]), *p.frame.data[1:])
        for word, y in (('orthogonal(tt[d-1])', x), ('orthogonal(tt[0])', x), ('orthogonal(tucker[1])', x), ('tied', x), ('tied', raw(u, masks)),
                        ('minimal ranks', wide), ('minimal ranks', raw(*ut3.from_t3(wide))), ('prefix masks', raw(u.direct_sum(u), masks.direct_sum(masks))), ('orthonormal frame', bad),
                        ('gauged', t3m.MANIFOLD.randn(p.frame, entrywise=True)),
                        ('squashed', T3.randn(SHAPE, (2, 2, 2), (1, 2, 2, 3)))):
            with self.subTest(word=word, layer=type(y).__name__):
                self.assertFalse(_properties.holds(word, y, SHARING))


class TestTheReturns(unittest.TestCase):
    def points(self, uniform):
        rng = np.random.default_rng(0)
        np.random.seed(0)
        for k in range(10):
            n, r = [int(v) for v in rng.integers(1, 5, 2)], [int(v) for v in rng.integers(1, 5, 4)]
            if k % 2:
                r[0] = r[3] = 1
            x = T3.randn(SHAPE, (n[0], n[0], n[1]), tuple(r), stack_shape=(2,) if k % 3 == 0 else ())
            x = UT3.from_t3(x) if uniform else x
            yield x if k % 5 != 4 else x.direct_sum(x) if uniform else x + x         # uniform: gaps in the masks

    def check(self, what, y, words, x=None, sharing=None):
        for word in words:
            conditional = word.endswith(' if x')
            word = word[:-5] if conditional else word
            if not conditional or _properties.holds(word, x, sharing):
                with self.subTest(what=what, word=word, ranks=x and str(x.ranks) if hasattr(x, 'ranks') else None):
                    self.assertTrue(_properties.holds(word, y, sharing))

    def test_the_methods_of_a_t3(self):
        for uniform in (False, True):
            prefix, prefix_if = (['prefix masks'], ['prefix masks if x']) if uniform else ([], [])
            for x in self.points(uniform):
                self.check('t3svd', x.t3svd()[0], ['orthogonal(tt[d-1])', 'minimal ranks'] + prefix)
                self.check('t3svd, open', x.t3svd()[0], ['orthogonal(tt[d-1])', 'minimal ranks'] + prefix)
                self.check('t3svd, capped', x.t3svd(max_tt_ranks=2)[0], ['orthogonal(tt[d-1])'] + prefix)
                self.check('rank_adjustment_sweep', x.squash_tails().rank_adjustment_sweep(), ['minimal ranks if x'] + prefix,
                           x.squash_tails())
                self.check('reverse', x.reverse(), ['minimal ranks if x'] + prefix_if, x)
                for name, call in (('squash_tails', x.squash_tails), ('segment', lambda: x.segment(0, 2)),
                                   ('down', x.down_orthogonalize_tucker_cores), ('up', x.up_orthogonalize_tt_cores),
                                   ('left', x.left_orthogonalize_tt_cores), ('right', x.right_orthogonalize_tt_cores)):
                    self.check(name, call(), prefix_if, x)
                if not uniform:
                    for i in range(3):
                        self.check('towards TT core %d' % i, x.orthogonalize_relative_to_tt_core(i),
                                   ['orthogonal(tt[%d])' % i, 'minimal ranks if x'], x)
                        self.check('towards Tucker core %d' % i, x.orthogonalize_relative_to_tucker_core(i),
                                   ['orthogonal(tucker[%d])' % i, 'minimal ranks if x'], x)

    def test_frames_and_tangents(self):
        for uniform in (False, True):
            representation = ubv.ut3_orthogonal_representations if uniform else bvf.t3_orthogonal_representations
            for x in self.points(uniform):
                p = representation(x)
                self.check('the orthogonal representation', p, ['orthonormal frame'])
                self.check('gauged', t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, entrywise=True).gauged(), ['gauged'])
                self.check('retract', t3m.MANIFOLD.retract(t3m.MANIFOLD.base_point(x), t3m.MANIFOLD.randn(
                    t3m.MANIFOLD.base_point(x).frame)), ['orthogonal(tt[d-1])', 'minimal ranks if x'], t3m.MANIFOLD.base_point(x))

    def test_shared(self):
        S = t3m.shared(t3m.MANIFOLD, SHARING)
        for uniform in (False, True):
            np.random.seed(0)
            x = T3.randn(SHAPE, (3, 3, 2), (1, 3, 2, 1))
            p = S.base_point(UT3.from_t3(x) if uniform else x)
            y = S.retract(p, S.randn(p))
            self.check('base point', p, ['orthonormal frame', 'tied'], sharing=SHARING)
            self.check('retract', y, ['orthogonal(tt[d-1])', 'tied', 'minimal ranks if x'], p, SHARING)
            self.check('t3svd', y.t3svd(sharing=SHARING)[0], ['orthogonal(tt[d-1])', 'tied'], sharing=SHARING)


if __name__ == '__main__':
    unittest.main()
