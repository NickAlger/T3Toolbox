"""Frames, base points and tangents on inputs that used to be answered wrongly without a word, or not at all: open boundary legs, stacks
of different shapes, an axis outside the tangents' stack, an array for a scalar, part of an index. Found by the signature audit
(2026-12-22)."""
import unittest
import warnings

import numpy as np

import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox as t3t
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
from t3toolbox.backend.algebra.ranks import compute_minimal_ranks
from t3toolbox.backend.algebra import fv_operations as fvo, ufv_masking as ufvm, ufv_operations as ufvo

T3, UT3, M = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain, t3m.MANIFOLD
OPEN = dict(left_boundary='open', right_boundary='open')
SHAPE = (5, 6, 7)


class TestOpenLegs(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_centers_are_compared_with_the_legs_open(self):
        """A center changed by something that sums to zero over the leg: the closed tensors agree, the open ones do not. The residual
        is the largest difference of the open tensors."""
        x = T3.randn(SHAPE, (2, 3, 2), (2, 2, 2, 3))
        p = M.base_point(x)
        D, _, L, R = p.frame.data
        Vc, Hc = p.centers
        dense = x.to_dense(**OPEN)
        for site, axis in ((0, 0), (1, None)):       # at the left leg; and a middle center, which any closing shows
            change = 0.1 * np.random.randn(*Hc[site].shape)
            change = change if axis is None else change - change.mean(axis=axis, keepdims=True)
            wrong = Hc[:site] + (Hc[site] + change,) + Hc[site + 1:]
            cores = L[:site] + (wrong[site],) + R[site + 1:]
            tensor = np.einsum('anb,bmc,cke,ni,mj,kl->aijle', *cores, *D)
            expected = np.linalg.norm(tensor - dense)
            self.assertGreater(expected, 1e-4)
            q = bvf.T3BasePoint(p.frame, (Vc, wrong))
            with self.subTest(site=site):
                np.testing.assert_allclose(q.consistency_residual, expected, rtol=1e-8)
                self.assertFalse(q.is_consistent())
                np.testing.assert_allclose(ubv.UT3BasePoint.from_t3basepoint(q).consistency_residual, expected, rtol=1e-8)
        self.assertLess(p.consistency_residual, 1e-12 * np.linalg.norm(dense))
        self.assertLess(ubv.UT3BasePoint.from_t3basepoint(p).consistency_residual, 1e-12 * np.linalg.norm(dense))

    def test_random_orthogonal_keeps_the_legs_it_was_asked_for(self):
        for cls in (bvf.T3Frame, ubv.UT3Frame):
            f = cls.random_orthogonal(SHAPE, (2, 3, 2), (2, 2, 2, 3))
            with self.subTest(cls=cls.__name__):
                self.assertEqual((int(f.left_ranks[0]), int(f.right_ranks[-1])), (2, 3))
                self.assertTrue(f.is_orthogonal())

    def test_a_padded_point_is_squashed_by_its_user(self):
        x = T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 3))
        for y, cls in ((x, bvf.T3BasePoint), (UT3.from_t3(x), ubv.UT3BasePoint)):
            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(ValueError, 'x_old must be squashed, a limitation'):
                    cls.augmented(y, (3, 4, 3), (1, 3, 3, 1))
                cls.augmented(y.squash_tails(), (3, 4, 3), (1, 3, 3, 1))


class TestStacksAndIndices(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        x = T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=(3,))
        self.points = [M.base_point(x), M.base_point(UT3.from_t3(x, n=4, r=3))]

    def test_a_stack_has_one_shape(self):
        p, q = (M.base_point(UT3.from_t3(T3.randn(N, (2, 2), (1, 2, 1)), N=7)) for N in ((5, 7), (7, 5)))
        for call in (lambda: ubv.UT3Frame.stack([p.frame, q.frame]), lambda: ubv.UT3BasePoint.stack([p, q])):
            with self.assertRaisesRegex(ValueError, 'one shape'):
                call()
        self.assertEqual(ubv.UT3BasePoint.stack([p, p]).stack_shape, (2,))

    def test_base_points_are_stacked_and_nothing_else(self):
        for p in self.points:
            with self.subTest(p=type(p).__name__), self.assertRaisesRegex(TypeError, 'stacks U?T3BasePoint objects; got a U?T3Tangent'):
                type(p).stack([M.randn(p.frame)] * 2)

    def test_the_sum_over_the_tangents_stack(self):
        for p in self.points:
            v = M.randn(p.frame, (2, 4))
            dense = np.asarray(v.to_dense())         # (2, 4) + (3,) + SHAPE
            with self.subTest(p=type(p).__name__):
                for axis in (0, 1, -1, (0, 1), [1], None):
                    over = (0, 1) if axis is None else tuple(k % 2 for k in np.atleast_1d(axis))
                    np.testing.assert_allclose(v.sum_tangents(axis=axis).to_dense(), dense.sum(axis=over), atol=1e-12)
                for axis in (2, -3, (0, 2)):         # 2 is an axis of the base points
                    with self.assertRaisesRegex(ValueError, 'out of range'):
                        v.sum_tangents(axis=axis)

    def test_a_vector_is_scaled_by_a_scalar(self):
        for p in self.points:
            v = M.randn(p.frame)
            with self.subTest(p=type(p).__name__):
                np.testing.assert_allclose((np.float64(2.0) * v).to_dense(), 2.0 * np.asarray(v.to_dense()))
                for s in (np.arange(3.0).reshape(3, 1, 1), np.ones(1)):
                    with self.assertRaisesRegex(TypeError, r'v \* s takes a'):
                        v * s

    def test_a_unit_has_one_entry(self):
        for p in self.points:
            T = type(M.randn(p.frame))
            with self.subTest(p=type(p).__name__):
                np.testing.assert_allclose(T.unit(p.frame, (True, 1, (1, 2, 0))).coordinate_norm(), 1.0)
                for index in ((True, 1, (0, 0)), (False, 0, (0,))):
                    with self.assertRaisesRegex(ValueError, 'one for each axis'):
                        T.unit(p.frame, index)
        with self.assertRaisesRegex(ValueError, 'in the padding'):
            ubv.UT3Tangent.unit(self.points[1].frame, (True, 1, (2, 0, 0)))          # rL[1] = 2, padded to 3

    def test_weights_have_one_stack(self):
        weights = lambda C: tuple(tuple(np.random.rand(*C, 2) for _ in range(3)) for _ in range(4))
        uniform = lambda W, C: tuple(np.stack(f) for f in W) + (tuple(np.ones((3,) + C + (2,), bool) for _ in range(4)),)
        A, B = weights((3,)), weights((3,))
        expected = [np.stack([np.stack([np.kron(a[c], b[c]) for c in range(3)]) for a, b in zip(fa, fb)]) for fa, fb in zip(A, B)]
        for got in (t3w_backend.fv_kronecker_weights(A, B), t3w_backend.ufv_kronecker_weights(uniform(A, (3,)), uniform(B, (3,)))[:4]):
            for g, e in zip(got, expected):
                np.testing.assert_allclose(np.stack(tuple(g)), e)
        for CA, CB in (((3,), ()), ((), (2,)), ((2,), (1,))):
            A, B = weights(CA), weights(CB)
            for call in (lambda: t3w_backend.fv_kronecker_weights(A, B), lambda: t3w_backend.ufv_kronecker_weights(uniform(A, CA), uniform(B, CB))):
                with self.subTest(CA=CA, CB=CB), self.assertRaises(ValueError):
                    call()

    def test_the_pieces_of_a_uniform_frame_are_frames(self):
        f = M.base_point(UT3.from_t3(T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)))).frame
        (D, U, L, R), (down, up, left, right) = f.supercores, f.masks.data
        for a, b in zip(ufvo.ufv_concatenate([f.supercores]) + ufvm.ufv_concatenate_masks([f.masks.data]), f.supercores + f.masks.data):
            np.testing.assert_array_equal(a, b)
        with self.assertRaisesRegex(ValueError, r'^ufv_concatenate: frames\[0\]'):
            ufvo.ufv_concatenate([(D, U[..., :-1, :, :], L, R)])
        with self.assertRaisesRegex(ValueError, r'^ufv_concatenate_masks: pieces\[0\]'):
            ufvm.ufv_concatenate_masks([(down[:-1], up, left, right)])
        with self.assertRaisesRegex(ValueError, r'^ufv_concatenate_masks, at bond 3: '):       # a wide leg's slots, against one slot
            ufvm.ufv_concatenate_masks([f.masks.data, (down, up, np.ones_like(left), right)])



class TestAPointAtHigherRanks(unittest.TestCase):
    """The same tensor as a degenerate point of a larger manifold: the point's own frame in the leading slots, whatever its ranks."""
    SHAPE = (6, 7, 8, 5)

    def points(self, uniform):
        """(a point whose ranks are not minimal, target ranks some manifold has, at least the point's)."""
        rng, found = np.random.default_rng(0), 0
        for k in range(200):
            np.random.seed(k)
            n, r = tuple(int(v) for v in rng.integers(1, 4, 4)), (1,) + tuple(int(v) for v in rng.integers(1, 6, 3)) + (1,)
            low = compute_minimal_ranks(self.SHAPE, n, r)
            target = compute_minimal_ranks(self.SHAPE, tuple(a + 2 for a in n), (1,) + tuple(a + 2 for a in r[1:-1]) + (1,))
            if low != (n, r) and all(a >= b for a, b in zip(target[0] + target[1], n + r)):
                found += 1
                x = T3.randn(self.SHAPE, n, r)
                yield (UT3.from_t3(x, n=max(target[0]), r=max(target[1])) if uniform else x), target
            if found == 12:
                return

    def test_it_is_the_point_at_its_own_frame(self):
        for x, target in self.points(uniform=False):
            p, q = bvf.T3BasePoint.augmented(x, *target), M.base_point(x)
            with self.subTest(ranks=x.ranks, target=target):
                self.assertTrue(p.frame.is_orthogonal())
                self.assertEqual(p.to_t3().ranks, target)
                np.testing.assert_allclose(p.to_t3().to_dense(), x.to_dense(), atol=1e-10)
                for wide, own in zip(p.frame.data, q.frame.data):
                    for a, b in zip(wide, own):
                        np.testing.assert_array_equal(a[tuple(slice(k) for k in b.shape)], b)

    def test_a_step_given_the_points_own_ranks_is_right(self):
        """It was silently wrong where the point's ranks were not minimal: the point had been reduced on the way."""
        for uniform in (False, True):
            for x, target in self.points(uniform):
                hint = T3.randn(self.SHAPE, (3,) * 4, (1, 3, 3, 3, 1))
                if uniform:
                    p, split = ubv.UT3BasePoint.augmented(x, *target)
                    f, _ = M.project_ambient(p.frame, UT3.from_t3(hint, N=x.N)).align_augmented(split)
                else:
                    f, _ = M.project_ambient(bvf.T3BasePoint.augmented(x, *target).frame, hint).align_augmented(x.tucker_ranks, x.tt_ranks)
                with self.subTest(uniform=uniform, target=target):
                    self.assertTrue(f.is_orthogonal())
                    self.assertTrue(f.has_minimal_ranks())
                    np.testing.assert_allclose(M.project_ambient(f, x).to_dense(), x.to_dense(), atol=1e-9)

    def test_the_whole_alignment_takes_a_frame_of_any_ranks(self):
        for x, target in self.points(uniform=False):
            f, _ = bvf.fv_aligned_augmented_frame(M.base_point(x).frame, *target, T3.randn(self.SHAPE, (3,) * 4, (1, 3, 3, 3, 1)),
                                               M.project_ambient)
            with self.subTest(target=target):
                self.assertTrue(f.is_orthogonal() and f.has_minimal_ranks())
                np.testing.assert_allclose(M.project_ambient(f, x).to_dense(), x.to_dense(), atol=1e-9)

    def test_ranks_that_no_manifold_has_are_lowered_with_a_warning(self):
        x = T3.randn((3, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        asked, used = ((5, 5, 5), (1, 5, 5, 1)), ((3, 5, 5), (1, 3, 5, 1))
        says = r'no manifold .* TT ranks \(1, 5, 5, 1\); using \(3, 5, 5\) and \(1, 3, 5, 1\)'
        frame, hint = M.base_point(x).frame, T3.randn((3, 6, 7), (3, 3, 3), (1, 3, 3, 1))
        with self.assertWarnsRegex(RuntimeWarning, 'T3BasePoint.augmented: ' + says):
            self.assertEqual(bvf.T3BasePoint.augmented(x, *asked).to_t3().ranks, used)
        with self.assertWarnsRegex(RuntimeWarning, 'UT3BasePoint.augmented: ' + says):
            y = ubv.UT3BasePoint.augmented(UT3.from_t3(x), *asked, tucker_block=3, tt_block=3)[0].to_ut3()
        self.assertEqual((tuple(y.tucker_ranks), tuple(y.tt_ranks)), used)
        with self.assertWarnsRegex(RuntimeWarning, 'fv_aligned_augmented_frame: ' + says):
            f, _ = bvf.fv_aligned_augmented_frame(frame, *asked, hint, M.project_ambient)
        self.assertEqual((f.down_ranks, f.left_ranks), used)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            bvf.T3BasePoint.augmented(x, *used)

    def test_old_ranks_that_are_not_minimal_are_kept(self):
        """The last bond of ``x`` has rank 5 beside a mode of Tucker rank 3. Asked for 6 there, where 4 are minimal, a frame that holds that of ``x`` has 5."""
        x, asked = T3.randn((6, 7, 8), (3, 3, 3), (1, 3, 5, 1)), ((4, 4, 4), (1, 4, 6, 1))
        hint = np.random.default_rng(0).standard_normal((6, 7, 8))
        with self.assertWarnsRegex(RuntimeWarning, 'T3BasePoint.augmented'):
            p = bvf.T3BasePoint.augmented(x, *asked)
        np.testing.assert_allclose(p.to_t3().to_dense(), x.to_dense(), atol=1e-10)
        with self.assertWarnsRegex(RuntimeWarning, 'T3Tangent.align_augmented'):
            f, _ = M.project_ambient(p.frame, hint).align_augmented(x.tucker_ranks, x.tt_ranks, *asked)
        with self.assertWarnsRegex(RuntimeWarning, 'fv_aligned_augmented_frame'):
            g, _ = bvf.fv_aligned_augmented_frame(M.base_point(x).frame, *asked, hint, M.project_ambient)
        for frame in (p.frame, f, g):
            self.assertTrue(frame.is_orthogonal())
            self.assertEqual((frame.down_ranks, frame.left_ranks), ((4, 4, 4), (1, 4, 5, 1)))
            np.testing.assert_allclose(M.project_ambient(frame, x).to_dense(), x.to_dense(), atol=1e-10)

    def test_an_old_frame_that_is_not_orthonormal(self):
        """The result is orthonormal, and every tangent at the old frame is a tangent there: its projection is itself. The old point is there too."""
        x, target = T3.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1))
        hint = np.random.default_rng(1).standard_normal((6, 7, 8))
        scaled = lambda p: bvf.T3BasePoint(bvf.T3Frame(*(tuple(c * np.random.uniform(0.5, 2.0, c.shape) for c in cores) for cores in p.frame.data)), p.centers)
        p, wide = scaled(M.base_point(x)), scaled(bvf.T3BasePoint.augmented(x, *target))        # each number times another; the zeros of the augmented frame stay
        f, _ = bvf.fv_aligned_augmented_frame(p.frame, *target, hint, M.project_ambient)
        v = bvf.T3Tangent(wide.frame, tuple(tuple(np.random.randn(*c.shape) for c in cores) for cores in wide.centers))
        g, _ = v.align_augmented(x.tucker_ranks, x.tt_ranks)
        old_block = bvf.T3Frame(*(tuple(c[tuple(slice(k) for k in own.shape)] for c, own in zip(cores, own_cores))
                                  for cores, own_cores in zip(wide.frame.data, p.frame.data)))
        for new, old in ((f, p.frame), (g, old_block)):
            self.assertTrue(new.is_orthogonal())
            self.assertFalse(old.is_orthogonal())
            u = bvf.T3Tangent(old, tuple(tuple(np.random.randn(*c.shape) for c in cores) for cores in p.centers)).to_dense()
            np.testing.assert_allclose(M.project_ambient(new, u).to_dense(), u, atol=1e-9 * np.abs(u).max())
        q = p.orthonormalized()
        np.testing.assert_allclose(q.at_augmented_frame(f).to_t3().to_dense(), p.to_t3().to_dense(), atol=1e-9)

    def test_numbers_in_the_new_slots_of_the_end_cores(self):
        """They are not kept, whatever they are: with them the augmented frame is not orthonormal, and the result of a step is, and has the same space for all of them, with that of
        the old frame in it. Its chain of left cores is a unit tensor along that of the old frame, and so is the one of right cores. So it is with boundary legs of size 1, a limitation."""
        target = (3, 4, 3), (1, 3, 3, 1)
        for sharing in (None, (0, 1, 0)):
            A, B = np.random.randn(2, 6), np.random.randn(3, 7)
            x = T3((A, B, A), T3.randn((6, 7, 6), (2, 3, 2), (1, 2, 2, 1)).tt_cores)
            p = bvf.T3BasePoint.augmented(x, *target, sharing=sharing)
            D = p.frame.data[0]
            U, L, R = (tuple(c * np.random.uniform(0.5, 2.0, c.shape) for c in cores) for cores in p.frame.data[1:])      # the zeros of the augmented frame stay
            coordinates = tuple(tuple(np.random.randn(*c.shape) for c in cores) for cores in p.centers)
            old_ones = tuple(tuple(c * (z != 0.0) for c, z in zip(*families)) for families in zip(coordinates, p.centers))
            u = bvf.T3Tangent(bvf.T3Frame(D, U, L, R), old_ones).to_dense()                                               # a tangent at the old frame
            hint, seen = np.random.randn(6, 7, 6), []
            for size in (0.0, 1.0, 100.0):
                last, first = (size * np.random.randn(*c.shape) for c in (L[2], R[0]))
                last[:2, :2], first[:, :2, :2] = L[2][:2, :2], R[0][:, :2, :2]                                            # the old blocks
                given = bvf.T3Frame(D, U, L[:2] + (last,), (first,) + R[1:])
                new, _ = bvf.T3Tangent(given, coordinates).align_augmented(*x.ranks, sharing=sharing)
                with self.subTest(sharing=str(sharing), size=size):
                    self.assertTrue(new.is_orthogonal())
                    self.assertEqual((new.down_ranks, new.up_ranks, new.left_ranks, new.right_ranks), (target[0], target[0], target[1], target[1]))
                    np.testing.assert_allclose(M.project_ambient(new, u).to_dense(), u, atol=1e-9 * np.abs(u).max())
                    for cores, old_cores in ((new.data[2], L), (new.data[3], R)):
                        chain, old_chain = T3(new.data[0], cores).to_dense(), T3(D, old_cores).to_dense()
                        np.testing.assert_allclose(abs(np.sum(chain * old_chain)), np.linalg.norm(old_chain))            # chain is a unit vector: they are parallel
                    seen.append(M.project_ambient(new, hint).to_dense())
                    np.testing.assert_allclose(seen[-1], seen[0], atol=1e-9)

    def test_old_vectors_that_depend_on_each_other(self):
        """Old vectors of a core of mode 1 of the augmented frame are zero, or parallel. The result of a step is orthonormal, and has the space of the old block in it."""
        x, target = T3.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1))
        p, own = bvf.T3BasePoint.augmented(x, *target), M.base_point(x)
        for store, axis in zip(range(4), (-2, -2, -1, -3)):                                     # the vectors of D, U, L, R
            for change in ('the first zero', 'the second zero', 'both zero', 'parallel'):
                cores = [[c.copy() for c in family] for family in p.frame.data]
                vectors = np.moveaxis(cores[store][1], axis, 0)                                 # a view
                if change == 'parallel':
                    vectors[1] = 3.0 * vectors[0]
                else:
                    vectors[{'the first zero': slice(1), 'the second zero': slice(1, 2), 'both zero': slice(2)}[change]] = 0.0
                frame = bvf.T3Frame(*map(tuple, cores))
                old = bvf.T3Frame(*(tuple(c[tuple(slice(k) for k in o.shape)] for c, o in zip(*families)) for families in zip(cores, own.frame.data)))
                v, u = (bvf.T3Tangent(f, tuple(tuple(np.random.randn(*c.shape) for c in family) for family in centers))
                        for f, centers in ((frame, p.centers), (old, own.centers)))
                new, _ = v.align_augmented(x.tucker_ranks, x.tt_ranks)
                with self.subTest(store='DULR'[store], change=change):
                    self.assertTrue(new.is_orthogonal())
                    np.testing.assert_allclose(M.project_ambient(new, u.to_dense()).to_dense(), u.to_dense(), atol=1e-9)

    def test_an_old_frame_of_no_t3(self):
        """At an edge either of its two bases can be the larger. The loop and a step give an orthonormal frame of the target's ranks, with the old space in it."""
        shape, D, U, L, R = (6, 7, 8), (2, 1, 3), (1, 2, 1), (1, 2, 1, 1), (1, 1, 2, 1)
        randn = lambda *s: np.random.randn(*s)
        old = bvf.T3Frame(tuple(randn(D[i], shape[i]) for i in range(3)), tuple(randn(L[i], U[i], R[i + 1]) for i in range(3)),
                          tuple(randn(L[i], D[i], L[i + 1]) for i in range(3)), tuple(randn(R[i], D[i], R[i + 1]) for i in range(3)))
        u = bvf.T3Tangent(old, tuple(tuple(randn(*s) for s in family) for family in old.coordinate_shapes)).to_dense()
        new, _ = bvf.fv_aligned_augmented_frame(old, (3, 4, 4), (1, 3, 4, 1), randn(*shape), M.project_ambient)
        step, _ = M.project_ambient(new, randn(*shape)).align_augmented(D, L, old_up_ranks=U, old_right_ranks=R)
        for frame in (new, step):
            self.assertTrue(frame.is_orthogonal())
            self.assertEqual(frame.structure[1:5], ((3, 4, 4), (3, 4, 4), (1, 3, 4, 1), (1, 3, 4, 1)))
            np.testing.assert_allclose(M.project_ambient(frame, u).to_dense(), u, atol=1e-10 * np.abs(u).max())

    def test_sharing_asks_for_a_tied_frame(self):
        """In safe mode a frame with other factors at the modes of one label is refused."""
        x, target, sharing = T3.randn((6, 7, 6), (2, 2, 2), (1, 2, 2, 1)), ((3, 3, 3), (1, 3, 3, 1)), (0, 1, 0)
        frame, hint = M.base_point(x).frame, np.zeros((6, 7, 6))
        v = M.project_ambient(bvf.T3BasePoint.augmented(x, *target).frame, hint)
        for name, call in (('fv_aligned_augmented_frame', lambda: bvf.fv_aligned_augmented_frame(frame, *target, hint, M.project_ambient, sharing=sharing)),
                           ('align_augmented', lambda: v.align_augmented(*x.ranks, sharing=sharing))):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, name + '.* tied'):
                    call()
                with safety.unsafe():
                    call()

    def test_lower_ranks_are_refused(self):
        x = T3.randn((6, 7, 8), (2, 3, 2), (1, 2, 4, 1))                # more rank than its tensor needs: 4, where 2 do
        with self.assertRaisesRegex(ValueError, 'reduced with t3svd first'):
            bvf.T3BasePoint.augmented(x, (3, 3, 3), (1, 3, 3, 1))
        bvf.T3BasePoint.augmented(x.t3svd()[0], (3, 3, 3), (1, 3, 3, 1))


if __name__ == '__main__':
    unittest.main()
