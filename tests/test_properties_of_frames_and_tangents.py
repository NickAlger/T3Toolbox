# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The returns of the frames, base points, tangents and frame weights that state a property have it (``_properties.holds``), on both
layers, with gaps in the masks, stacks, open legs and ranks above the minimal ones. The words are read from the signatures."""
import unittest

import numpy as np

import _properties
import t3toolbox.experimental.weights as t3w
import t3toolbox as t3t
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
from t3toolbox.backend.base.type_patterns import signature_statements

T3, UT3 = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain
SHAPE = (6, 5, 7)
OPEN = dict(left_boundary=None, right_boundary=None)
RANKS = [((2, 3, 2), (1, 2, 2, 1)), ((5, 5, 6), (1, 3, 2, 1)), ((2, 3, 2), (2, 3, 2, 3)), ((3, 2, 4), (2, 7, 2, 2))]


def points():
    """(uniform, x), the uniform ones with prefix masks and with gaps."""
    np.random.seed(0)
    for n, r in RANKS:
        for C in ((), (2,)):
            x = T3.randn(SHAPE, n, r, stack_shape=C)
            u = UT3.from_t3(x)
            yield from ((False, x), (True, u), (True, u + u))


class TestTheReturns(unittest.TestCase):
    def check(self, function, y, target='return', /, **arguments):
        """``y``, what ``function`` returned, has what its signature states; ``arguments``: those named after an ``if``."""
        asked, sharing = 0, arguments.pop('sharing', None)
        for classes, statement in signature_statements(function)[target]:
            for p in statement.properties if isinstance(y, classes) else ():
                if p.condition == 'sharing':
                    asked_for = sharing is not None
                else:
                    asked_for = p.condition is None or _properties.holds(p.word, arguments[p.condition])
                if asked_for:
                    asked += 1
                    with self.subTest(function=function.__qualname__, word=p.word):
                        self.assertTrue(_properties.holds(p.word, y, sharing))
        return asked

    def test_frames(self):
        asked = 0
        for uniform, x in points():
            Frame, make = (ubv.UT3Frame, ubv.ut3_orthogonal_representations) if uniform else (bvf.T3Frame, bvf.t3_orthogonal_representations)
            for legs in ({}, OPEN):
                f = make(x, **legs).frame
                asked += self.check(Frame.reverse, f.reverse(), self=f)
                asked += self.check(Frame.segment, f.segment(1), self=f)
                asked += self.check(Frame.random_orthogonal_like, Frame.random_orthogonal_like(f))
                if uniform:
                    asked += self.check(Frame.squash_tails, f.squash_tails(), self=f)
                elif not x.stack_shape:
                    asked += self.check(ubv.UT3Frame.from_t3frame, ubv.UT3Frame.from_t3frame(f, N=9), frame=f)
        for n, r in RANKS:
            for Frame in (bvf.T3Frame, ubv.UT3Frame):
                asked += self.check(Frame.random_orthogonal, Frame.random_orthogonal(SHAPE, n, r))
        self.assertGreater(asked, 150)

    def test_base_points(self):
        for uniform, x in points():
            Point, make, svd = ((ubv.UT3BasePoint, ubv.ut3_orthogonal_representations, ubv.ut3svd_orthogonal_representations) if uniform
                                else (bvf.T3BasePoint, bvf.t3_orthogonal_representations, bvf.t3svd_orthogonal_representations))
            for legs in ({}, OPEN):
                p = make(x, **legs)
                self.check(make, p, x=x)
                q, *svals = svd(x, max_tt_ranks=2, **legs)
                self.check(svd, q, 'return[0]')
                self.check(Point.reverse, p.reverse(), self=p)
                self.check(Point.segment, p.segment(0, 2), self=p)
                self.check(Point.to_ut3 if uniform else Point.to_t3, p.to_ut3() if uniform else p.to_t3(), self=p)
                self.assertTrue(np.all(p.as_tangent().is_gauged(**legs)))
                if uniform:
                    self.check(Point.squash_tails, p.squash_tails(), self=p)
                    sigma = t3w.UT3Weights(*svals, x.t3svd(max_tt_ranks=2, **legs)[0].masks)
                    W = t3w.UT3FrameWeights.from_ut3weights(sigma)
                    self.check(t3w.UT3FrameWeights.from_ut3weights, W, weights=sigma)
                    self.check(t3w.UT3FrameWeights.reciprocal, W.reciprocal(), self=W)
                    self.check(t3w.UT3FrameWeights.sqrt, W.sqrt(), self=W)
                else:
                    self.check(ubv.UT3BasePoint.from_t3basepoint, ubv.UT3BasePoint.from_t3basepoint(p), x=p)

    def test_tangents(self):
        for uniform, x in points():
            Tangent = ubv.UT3Tangent if uniform else bvf.T3Tangent
            for legs in ({}, OPEN):
                v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x, **legs).frame, (3,), **legs)            # gauged
                self.assertTrue(np.all(v.normalized(**legs).is_gauged(**legs)))
                self.check(Tangent.reverse, v.reverse(), self=v)
                self.check(Tangent.segment, v.segment(1), self=v)
                if not uniform:
                    self.check(ubv.UT3Tangent.from_t3tangent, ubv.UT3Tangent.from_t3tangent(v), tangent=v)

    def test_augmented_frames(self):
        np.random.seed(0)
        x, hint = T3.randn(SHAPE, (2, 2, 1), (1, 2, 1, 1), stack_shape=(2,)), T3.randn(SHAPE, (4, 4, 4), (1, 4, 4, 1), stack_shape=(2,))
        target = ((3, 4, 4), (1, 3, 3, 1))
        p = bvf.T3BasePoint.augmented(x, *target)
        q, split = ubv.UT3BasePoint.augmented(UT3.from_t3(x), *target)
        self.check(bvf.T3BasePoint.augmented, p)
        self.check(ubv.UT3BasePoint.augmented, q, 'return[0]')
        sharing = ('a', 'b', 'a')
        tied = T3.randn((6, 5, 6), (2, 2, 2), (1, 2, 2, 1)).share(sharing)
        self.check(bvf.T3BasePoint.augmented, bvf.T3BasePoint.augmented(tied, (4, 4, 4), (1, 4, 4, 1), sharing=sharing), sharing=sharing)
        self.check(ubv.UT3BasePoint.augmented, ubv.UT3BasePoint.augmented(UT3.from_t3(tied), (4, 4, 4), (1, 4, 4, 1), sharing=sharing)[0],
                   'return[0]', sharing=sharing)
        frame, _ = t3t.MANIFOLD.project_ambient(p.frame, hint).align_augmented((2, 2, 1), (1, 2, 1, 1))
        self.check(bvf.T3Tangent.align_augmented, frame, 'return[0]')
        frame, _ = t3t.MANIFOLD.project_ambient(q.frame, UT3.from_t3(hint)).align_augmented(split)
        self.check(ubv.UT3Tangent.align_augmented, frame, 'return[0]')


if __name__ == '__main__':
    unittest.main()
