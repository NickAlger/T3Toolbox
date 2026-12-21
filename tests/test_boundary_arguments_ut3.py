# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The boundary arguments of a uniform Tucker tensor train (``left_boundary=``, ``right_boundary=``;
docs/boundary_legs.md), and the two wrong answers the uniform layer gave when a boundary leg was above 1.

Expected values come from ``np.einsum`` on ragged cores, written out here: the real blocks of a uniform T3 are
gathered with its boolean masks (``_gather``, sharing no code with the library), the open dense tensor
``X[a, i0, ..., i(d-1), b]`` of that chain is one einsum, and it is then contracted with the closing vectors. Where a
dense check would be all a ragged one repeats (the truncation tools, the corewise gradient and Hessian), the ragged
layer is the reference. End masks with gaps come from ``+``, and from masks built by hand whose first real slot is not
slot 0 and whose padding holds junk; boundary lengths are above 1 and differ at the two ends; ``d = 1, 2, 3, 4``;
stacked cases, one with gaps in different places per element.
"""
import string
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization

UT3 = ut3.UniformTuckerTensorTrain

# (shape, tucker_ranks, tt_ranks, stack_shape) of each operand of the sum x + y
STRUCTURES = (
    ((5,), (3,), (2, 3), ()),
    ((5, 6), (3, 4), (2, 3, 2), ()),
    ((4, 5, 6, 7), (3, 2, 4, 3), (2, 3, 4, 3, 3), ()),
    ((5, 6), (3, 4), (2, 3, 2), (2,)),
)


def _open_dense(tucker, tt):
    """X[C, a, i0, ..., i(d-1), b] by one einsum: Tucker cores into the TT chain, bonds contracted."""
    d = len(tucker)
    letters = iter(string.ascii_letters[2:])        # 'a', 'b' are the boundary legs
    modes = [next(letters) for _ in range(d)]
    ranks = [next(letters) for _ in range(d)]
    bonds = ['a'] + [next(letters) for _ in range(d - 1)] + ['b']
    terms = ['...' + ranks[i] + modes[i] for i in range(d)]
    terms += ['...' + bonds[i] + ranks[i] + bonds[i + 1] for i in range(d)]
    return np.einsum(','.join(terms) + '->...a' + ''.join(modes) + 'b', *tucker, *tt, optimize=True)


def _close_dense(X, left, right, stack_ndim):
    """Close the open dense tensor X = C+(r0, modes..., rd): a vector ((r,) or C+(r,)) contracts its leg, None
    keeps it."""
    k = X.ndim - stack_ndim - 1
    if right is not None:
        X = (X * right.reshape(right.shape[:-1] + (1,) * k + right.shape[-1:])).sum(axis=-1)
        k -= 1
    if left is not None:
        X = (X * left.reshape(left.shape + (1,) * k)).sum(axis=stack_ndim)
    return X


def _gather(tk, tt, shape, tkm, ttm, c=()):
    """The real ragged cores of stack element ``c`` of uniform supercores, selected with the boolean masks."""
    el = lambda a: np.asarray(a)[(slice(None),) + c]
    tk, tt, tkm, ttm = el(tk), el(tt), el(tkm), el(ttm)
    tucker = tuple(tk[i][tkm[i]][:, :shape[i]] for i in range(len(shape)))
    cores = tuple(tt[i][ttm[i]][:, tkm[i]][:, :, ttm[i + 1]] for i in range(len(shape)))
    return tucker, cores


def _ragged(u, c=()):
    """Stack element ``c`` of a uniform T3 as a ragged TuckerTensorTrain, through ``_gather``."""
    return t3.TuckerTensorTrain(*_gather(u.tucker_supercore, u.tt_supercore, u.shape, *u.masks.data, c=c))


def _uniform_open_dense(u):
    """The open dense tensor of a uniform T3, from its real blocks."""
    out = [_open_dense(*_gather(u.tucker_supercore, u.tt_supercore, u.shape, *u.masks.data, c=c))
           for c in np.ndindex(*u.stack_shape)]
    return out[0] if not u.stack_shape else np.stack(out).reshape(u.stack_shape + out[0].shape)


def _kind(arg):
    return 'open' if arg is None else ('ones' if isinstance(arg, str) else 'vector')


def _reading(arg):
    """How a result of a closing step is read back: an open leg stays open, a closed one now has one slot."""
    return None if arg is None else 'ones'


class _Case(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)

    def randn_t3(self, shape, tucker_ranks, tt_ranks, stack_shape):
        tucker = tuple(self.rng.standard_normal(stack_shape + (n, N)) for n, N in zip(tucker_ranks, shape))
        tt = tuple(self.rng.standard_normal(stack_shape + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1]))
                   for i in range(len(shape)))
        return t3.TuckerTensorTrain(tucker, tt)

    def gappy_sum(self, shape, tucker_ranks, tt_ranks, stack_shape, extra=2):
        """x + y with x padded ``extra`` wider than its ranks, so both end masks of the sum have gaps."""
        x = self.randn_t3(shape, tucker_ranks, tt_ranks, stack_shape)
        y = self.randn_t3(shape, tucker_ranks, tuple(r + 1 for r in tt_ranks), stack_shape)
        tk, tt, shape, masks = ut3_linalg.ut3_add(UT3.from_t3(x, r=max(tt_ranks) + extra).data, UT3.from_t3(y).data)
        s = UT3(tk, tt, shape, ut3.UT3Masks(*masks))      # the backend sum: the frontend + once squashed it
        for end in (0, -1):
            mask = s.masks.tt_edge_mask[end]
            assert not np.array_equal(mask, np.sort(mask, axis=-1)[..., ::-1])   # not a prefix: a gap
        return s

    def hand_built(self, stack_shape=()):
        """A uniform T3 with masks built by hand: no end mask has slot 0 real, the interior masks have gaps, a
        stack puts the gaps in different places per element (the same real lengths at the ends), and every
        padded entry holds junk of size 1e3."""
        shape, N, n, r = (4, 5, 3), 6, 4, 5
        tkm = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0]], bool)
        ttm = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 1, 0], [0, 1, 1, 0, 1], [0, 0, 1, 1, 1]], bool)
        if stack_shape:
            ttm2 = np.array([[0, 0, 1, 0, 1], [0, 1, 1, 1, 0], [1, 0, 0, 1, 1], [0, 1, 1, 0, 1]], bool)
            ttm = np.stack([ttm, ttm2], axis=1)
            tkm = np.stack([tkm, tkm[:, ::-1]], axis=1)
        d = len(shape)
        tk = self.rng.standard_normal((d,) + stack_shape + (n, N))
        tt = self.rng.standard_normal((d,) + stack_shape + (r, n, r))
        mode = (np.arange(N) < np.array(shape)[:, None]).reshape((d,) + (1,) * len(stack_shape) + (N,))
        real_tk = tkm[..., :, None] & mode[..., None, :]
        real_tt = ttm[:-1][..., :, None, None] & tkm[..., None, :, None] & ttm[1:][..., None, None, :]
        u = UT3(np.where(real_tk, tk, 1e3), np.where(real_tt, tt, 1e3), shape, ut3.UT3Masks(tkm, ttm))
        assert not u.masks.tt_edge_mask[0][..., 0].any() and not u.masks.tt_edge_mask[-1][..., 0].any()
        return u

    def vectors(self, s):
        k0, kd = int(s.tt_ranks[0].flat[0]), int(s.tt_ranks[-1].flat[0])
        return self.rng.standard_normal(s.stack_shape + (k0,)), self.rng.standard_normal(s.stack_shape + (kd,))

    def boundary_choices(self, s):
        a, b = self.vectors(s)
        for left in ('ones', a, None):
            for right in ('ones', b, None):
                yield left, right

    @staticmethod
    def as_vector(arg, k, stack_shape):
        if isinstance(arg, str):
            return np.ones(stack_shape + (k,))
        return arg

    def expected(self, s, left, right):
        k0, kd = int(s.tt_ranks[0].flat[0]), int(s.tt_ranks[-1].flat[0])
        C = s.stack_shape
        return _close_dense(_uniform_open_dense(s), self.as_vector(left, k0, C), self.as_vector(right, kd, C), len(C))


class TestWrongAnswers(_Case):
    """Both of these were wrong before the boundary legs were taken as arguments on the uniform layer."""

    def test_norm_with_a_left_boundary_rank_above_one(self):
        x = UT3.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 2))
        np.testing.assert_allclose(x.norm(), np.linalg.norm(x.to_dense()), rtol=1e-12)

    def test_orthogonalization_keeps_end_masks_with_gaps(self):
        for shape, tk, tt, C in STRUCTURES:
            s = self.gappy_sum(shape, tk, tt, C)
            X = _uniform_open_dense(s)
            for name, orth in (('left', ut3_orthogonalization.ut3_left_orthogonalize_tt_cores),
                               ('right', ut3_orthogonalization.ut3_right_orthogonalize_tt_cores)):
                with self.subTest(shape=shape, C=C, sweep=name):
                    o = orth(s.data)
                    o_u = UT3(o[0], o[1], o[2], ut3.UT3Masks(*o[3]))
                    np.testing.assert_allclose(_uniform_open_dense(o_u), X, atol=1e-10)
                    np.testing.assert_array_equal(o[3][1][0], s.masks.tt_edge_mask[0])
                    np.testing.assert_array_equal(o[3][1][-1], s.masks.tt_edge_mask[-1])


class TestDenseAndSquash(_Case):
    def test_to_dense_closes_and_opens_each_leg(self):
        for shape, tk, tt, C in STRUCTURES:
            s = self.gappy_sum(shape, tk, tt, C)
            for left, right in self.boundary_choices(s):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    expected = self.expected(s, left, right)
                    result = s.to_dense(left, right)
                    self.assertEqual(expected.shape, result.shape)
                    np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_one_vector_for_the_whole_stack(self):
        s = self.gappy_sum((5, 6), (3, 4), (2, 3, 2), (2,))
        a, b = self.vectors(s)
        np.testing.assert_allclose(s.to_dense(a[0], b[0]), self.expected(s, np.stack([a[0]] * 2), np.stack([b[0]] * 2)),
                                   atol=1e-10)

    def test_squash_contracts_the_vectors_and_leaves_one_real_slot(self):
        for shape, tk, tt, C in STRUCTURES:
            s = self.gappy_sum(shape, tk, tt, C)
            for left, right in self.boundary_choices(s):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    q = s.squash_tails(left, right)
                    np.testing.assert_allclose(q.to_dense(_reading(left), _reading(right)),
                                               self.expected(s, left, right), atol=1e-10)
                    for arg, end in ((left, 0), (right, -1)):
                        mask = q.masks.tt_edge_mask[end]
                        if arg is None:
                            np.testing.assert_array_equal(mask, s.masks.tt_edge_mask[end])
                        else:
                            self.assertTrue(mask[..., 0].all() and not mask[..., 1:].any())

    def test_the_uniform_layer_keeps_wide_legs(self):
        x = self.randn_t3((4, 5, 6), (2, 3, 2), (2, 3, 3, 3), ())
        y = self.randn_t3((4, 5, 6), (2, 3, 2), (3, 2, 2, 1), ())
        ux, uy = UT3.from_t3(x), UT3.from_t3(y)
        self.assertEqual(ux.tt_ranks.tolist(), [2, 3, 3, 3])                      # from_t3 keeps the legs
        self.assertEqual((ux + uy).tt_ranks.tolist(), [5, 5, 5, 4])                # + is the direct sum
        self.assertEqual(UT3.stack([ux, ux]).sum_stack().tt_ranks.tolist(), [4, 6, 6, 6])
        np.testing.assert_allclose((ux + uy).to_dense(None, None), (x + y).to_dense(None, None), atol=1e-10)


class TestInnerAndNorm(_Case):
    def test_inner_and_norm_against_dense(self):
        for shape, tk, tt, C in STRUCTURES:
            s = self.gappy_sum(shape, tk, tt, C)
            w = self.gappy_sum(shape, tk, tt, C, extra=3)
            for left, right in self.boundary_choices(s):
                for orth in (True, False):
                    with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right), orth=orth):
                        S, Wd = self.expected(s, left, right), self.expected(w, left, right)
                        n_axes = tuple(range(len(C), S.ndim))
                        np.testing.assert_allclose(s.inner(w, orth, left, right), np.sum(S * Wd, axis=n_axes),
                                                   rtol=1e-9, atol=1e-9)
                        np.testing.assert_allclose(s.norm(orth, left, right),
                                                   np.sqrt(np.sum(S * S, axis=n_axes)), rtol=1e-10)

    def test_open_legs_pair_real_slots_across_different_layouts(self):
        x = self.randn_t3((4, 5, 6), (2, 3, 2), (2, 3, 3, 3), ())
        y = self.randn_t3((4, 5, 6), (3, 2, 2), (2, 2, 2, 3), ())
        u = UT3.from_t3(x) + UT3.from_t3(y)                                       # gaps in one place
        v = UT3.from_t3(y, r=7) + UT3.from_t3(x)                                  # in another, at another width
        expected = np.sum((x + y).to_dense(None, None) * (y + x).to_dense(None, None))
        for orth in (True, False):
            np.testing.assert_allclose(u.inner(v, orth, None, None), expected, rtol=1e-10)


class TestTruncation(_Case):
    def test_t3svd_and_rank_adjustment_keep_open_legs(self):
        for shape, tk, tt, C in STRUCTURES:
            s = self.gappy_sum(shape, tk, tt, C)
            for left, right in self.boundary_choices(s):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    expected = self.expected(s, left, right)
                    y, _, ss_tt = s.t3svd(left_boundary=left, right_boundary=right)
                    np.testing.assert_allclose(y.to_dense(_reading(left), _reading(right)), expected, atol=1e-9)
                    self.assertTrue(np.all(y.is_left_orthogonal()))
                    for arg, end in ((left, 0), (right, -1)):
                        self.assertTrue(np.all(y.tt_ranks[end] == (s.tt_ranks[end] if arg is None else 1)))
                    z = y.rank_adjustment_sweep('right_to_left', left_boundary=_reading(left),
                                                right_boundary=_reading(right))
                    np.testing.assert_allclose(z.to_dense(_reading(left), _reading(right)), expected, atol=1e-9)

    def test_ranks_match_the_ragged_layer(self):
        s = self.gappy_sum((4, 5, 6, 7), (3, 2, 4, 3), (2, 3, 4, 3, 3), ())
        r = _ragged(s)
        a, _ = self.vectors(s)
        for left, right in ((None, None), (a, None), ('ones', None), (None, 'ones')):
            for caps in (None, (9, 2, 3, 2, 9)):
                with self.subTest(left=_kind(left), right=_kind(right), caps=caps):
                    y = s.t3svd(max_tt_ranks=caps, left_boundary=left, right_boundary=right)[0]
                    yr = r.t3svd(max_tt_ranks=caps, left_boundary=left, right_boundary=right)[0]
                    self.assertEqual(tuple(y.tt_ranks.tolist()), yr.tt_ranks)
                    self.assertEqual(tuple(y.tucker_ranks.tolist()), yr.tucker_ranks)
                    self.assertEqual(
                        s.oversampled_ranks(1, left_boundary=left, right_boundary=right)[1].tolist(),
                        list(r.oversampled_ranks(1, left_boundary=left, right_boundary=right)[1]))

    def test_shared_factors_with_different_arguments_on_the_two_sides(self):
        def tied(tt_ranks):
            x = self.randn_t3((6, 6, 5), (3, 3, 2), tt_ranks, ())
            tk, tt = x.data
            return t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)
        x, y = tied((2, 3, 3, 2)), tied((3, 2, 2, 3))
        s = UT3.from_t3(x, r=5) + UT3.from_t3(y)                                  # gaps, and still tied
        a, _ = self.vectors(s)
        sharing = (0, 0, 1)
        self.assertTrue(bool(s.has_shared_tucker_factors(sharing)))
        expected = self.expected(s, a, None)
        y_u, ss_tucker, _ = s.t3svd(sharing=sharing, left_boundary=a, right_boundary=None)
        y_r, _, _ = (x + y).t3svd(sharing=sharing, left_boundary=a, right_boundary=None)
        np.testing.assert_allclose(y_u.to_dense('ones', None), expected, atol=1e-9)
        self.assertEqual(tuple(y_u.tt_ranks.tolist()), y_r.tt_ranks)
        self.assertTrue(bool(y_u.has_shared_tucker_factors(sharing)))
        z = y_u.rank_adjustment_sweep(sharing=sharing, left_boundary='ones', right_boundary=None)
        np.testing.assert_allclose(z.to_dense('ones', None), expected, atol=1e-9)
        W = ut3.UT3Weights.from_ut3svd(s, sharing=sharing, left_boundary=a, right_boundary=None)
        self.assertEqual(W.tt_ranks.tolist(), y_u.tt_ranks.tolist())


class TestCorewiseTransposeAndHessian(_Case):
    def test_against_the_ragged_layer(self):
        for shape, tk, tt, C in STRUCTURES:
            theta = self.gappy_sum(shape, tk, tt, C)
            z = self.gappy_sum(shape, tk, tt, C, extra=4)                       # z is wider than theta
            directions = (self.rng.standard_normal(theta.tucker_supercore.shape),
                          self.rng.standard_normal(theta.tt_supercore.shape))
            for left, right in self.boundary_choices(theta):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    g = ut3_linalg.ut3_inner_product_corewise_transpose(z.data, theta.data, left, right)
                    h = ut3_linalg.ut3_inner_product_corewise_hessian(z.data, theta.data, directions, left, right)
                    for c in np.ndindex(*C):
                        zc, tc = _ragged(z, c).data, _ragged(theta, c).data
                        dc = _gather(directions[0], directions[1], theta.shape, *theta.masks.data, c=c)
                        lc = left if isinstance(left, str) or left is None else left[c]
                        rc = right if isinstance(right, str) or right is None else right[c]
                        g_ref = t3_linalg.t3_inner_product_corewise_transpose(zc, tc, lc, rc)
                        h_ref = t3_linalg.t3_inner_product_corewise_hessian(zc, tc, dc, lc, rc)
                        for got, ref in ((g, g_ref), (h, h_ref)):
                            got_r = _gather(got[0], got[1], theta.shape, *theta.masks.data, c=c)
                            for A, B in zip(got_r[0] + got_r[1], ref[0] + ref[1]):
                                np.testing.assert_allclose(A, B, rtol=1e-9, atol=1e-8 * np.abs(B).max())


class TestHandBuiltMasks(_Case):
    """End masks whose first real slot is not slot 0, gaps that differ per stack element, junk in the padding."""

    def test_every_family_against_dense(self):
        for C in ((), (2,)):
            s, w = self.hand_built(C), self.hand_built(C)
            for left, right in self.boundary_choices(s):
                with self.subTest(C=C, left=_kind(left), right=_kind(right)):
                    expected = self.expected(s, left, right)
                    n_axes = tuple(range(len(C), expected.ndim))
                    np.testing.assert_allclose(s.to_dense(left, right), expected, atol=1e-10)
                    np.testing.assert_allclose(s.squash_tails(left, right).to_dense(_reading(left), _reading(right)),
                                               expected, atol=1e-10)
                    np.testing.assert_allclose(s.norm(True, left, right),
                                               np.sqrt(np.sum(expected ** 2, axis=n_axes)), rtol=1e-10)
                    np.testing.assert_allclose(s.inner(w, True, left, right),
                                               np.sum(expected * self.expected(w, left, right), axis=n_axes),
                                               rtol=1e-9, atol=1e-9)
                    y = s.t3svd(left_boundary=left, right_boundary=right)[0]
                    np.testing.assert_allclose(y.to_dense(_reading(left), _reading(right)), expected, atol=1e-9)

    def test_corewise_transpose_against_the_ragged_layer(self):
        z, theta = self.hand_built(), self.hand_built()
        for left, right in self.boundary_choices(theta):
            with self.subTest(left=_kind(left), right=_kind(right)):
                g = ut3_linalg.ut3_inner_product_corewise_transpose(z.data, theta.data, left, right)
                ref = t3_linalg.t3_inner_product_corewise_transpose(_ragged(z).data, _ragged(theta).data, left, right)
                got = _gather(g[0], g[1], theta.shape, *theta.masks.data)
                for A, B in zip(got[0] + got[1], ref[0] + ref[1]):
                    np.testing.assert_allclose(A, B, rtol=1e-9, atol=1e-9 * np.abs(B).max())


class TestOrthogonalityClaims(_Case):
    """Closing a leg wider than 1 contracts into the end core and voids an orthogonality claimed for it."""

    def right_orthogonal(self):
        x = self.randn_t3((4, 5, 6), (3, 4, 3), (1, 4, 4, 3), ())
        return x, UT3.from_t3(x).down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()

    def test_t3svd_assume_orthogonal_with_a_wide_closed_right_leg_raises(self):
        x, u = self.right_orthogonal()
        for name, t in (('uniform', u), ('ragged', _ragged(u))):
            with self.subTest(layer=name):
                with self.assertRaisesRegex(ValueError, 'right_boundary=None'):
                    t.t3svd(max_tt_ranks=2, assume_orthogonal=True)
                y = t.t3svd(max_tt_ranks=2, assume_orthogonal=True, right_boundary=None)[0]
                y0 = t.t3svd(max_tt_ranks=2, right_boundary=None)[0]
                np.testing.assert_allclose(y.to_dense(right_boundary=None), y0.to_dense(right_boundary=None),
                                           atol=1e-10)
        masked = u.apply_masks().supercores                                      # the raw sweep takes masked cores
        with self.assertRaisesRegex(ValueError, 'squash_tails_first=False'):
            ut3_svd.ut3svd_supercores(masked, u.masks.data, skip_orthogonalization=True)

    def test_uniform_rank_adjustment_with_a_wide_closed_leg_keeps_the_tensor(self):
        # Closing the leg voids the orthogonality at that end; the sweep is lossless without it.
        x = self.randn_t3((4, 5, 6), (3, 4, 3), (3, 4, 4, 1), ())
        u = UT3.from_t3(x).t3svd(left_boundary=None)[0]                         # left-orthogonal, left leg 3
        for direction in ('right_to_left', 'left_to_right'):
            y, ref = u.rank_adjustment_sweep(direction), _ragged(u).rank_adjustment_sweep(direction)
            np.testing.assert_allclose(y.to_dense(), x.to_dense(), atol=1e-10)
            self.assertEqual((tuple(y.tucker_ranks), tuple(y.tt_ranks)), ref.ranks)
        v = u.rank_adjustment_sweep('right_to_left', left_boundary=None)
        np.testing.assert_allclose(v.to_dense(left_boundary=None), x.to_dense(left_boundary=None), atol=1e-10)

    def test_orthogonal_representations_already_left_orthogonal_with_a_wide_left_leg_raises(self):
        x = self.randn_t3((4, 5, 6), (3, 4, 3), (3, 4, 4, 1), ())
        u = UT3.from_t3(x).down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
        with self.assertRaisesRegex(ValueError, 'left_boundary=None'):
            ufv_conversions.ut3_orthogonal_representations(u.data, already_left_orthogonal=True)
        with self.assertRaisesRegex(ValueError, 'left_boundary=None'):
            fv_conversions.t3_orthogonal_representations(_ragged(u).data, already_left_orthogonal=True)
        ufv_conversions.ut3_orthogonal_representations(u.data)                 # without the claim: fine


class TestSweepCarriesItsBoundary(_Case):
    def test_from_sweep_takes_the_ragged_signature_and_reads_the_sweeps_boundary(self):
        import inspect
        params = lambda f: list(inspect.signature(f).parameters)
        self.assertEqual(len(params(ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep)),
                         len(params(t3_linalg.t3_inner_product_corewise_hessian_from_sweep)))
        theta = self.gappy_sum((4, 5, 6), (2, 3, 2), (2, 3, 3, 2), ())
        z = self.gappy_sum((4, 5, 6), (2, 3, 2), (2, 3, 3, 2), (), extra=3)
        directions = (self.rng.standard_normal(theta.tucker_supercore.shape),
                      self.rng.standard_normal(theta.tt_supercore.shape))
        for left, right in self.boundary_choices(theta):
            with self.subTest(left=_kind(left), right=_kind(right)):
                sweep = ut3_linalg.ut3_precompute_inner_product_sweep(z.data, theta.data, left, right)
                h = ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep(z.data, theta.data, directions, sweep)
                ref = t3_linalg.t3_inner_product_corewise_hessian(
                    _ragged(z).data, _ragged(theta).data,
                    _gather(directions[0], directions[1], theta.shape, *theta.masks.data), left, right)
                got = _gather(h[0], h[1], theta.shape, *theta.masks.data)
                for A, B in zip(got[0] + got[1], ref[0] + ref[1]):
                    np.testing.assert_allclose(A, B, rtol=1e-9, atol=1e-8 * np.abs(B).max())


class TestSegments(_Case):
    def test_segment_then_concatenate_is_the_identity(self):
        for shape, tk, tt, C in STRUCTURES:
            s = self.gappy_sum(shape, tk, tt, C)
            X = s.to_dense(None, None)
            d = len(shape)
            for cut in range(1, d):
                with self.subTest(shape=shape, C=C, cut=cut):
                    pieces = [s.segment(0, cut), s.segment(cut, d)]
                    self.assertEqual(pieces[0].shape + pieces[1].shape, s.shape)
                    j = UT3.concatenate(pieces)
                    np.testing.assert_allclose(j.to_dense(None, None), X, atol=1e-10)
                    self.assertTrue(j.corewise_equal(s))

    def test_a_segment_is_the_ragged_segment(self):
        s = self.gappy_sum((4, 5, 6, 7), (3, 2, 4, 3), (2, 3, 4, 3, 3), ())
        r = _ragged(s)
        np.testing.assert_allclose(s.segment(1, 3).to_dense(None, None), r.segment(1, 3).to_dense(None, None),
                                   atol=1e-10)

    def test_a_join_of_pieces_of_different_padded_widths(self):
        x = self.randn_t3((4, 5, 6), (2, 3, 2), (1, 3, 2, 1), ())
        y = self.randn_t3((7, 3), (4, 2), (1, 2, 2), ())
        ux, uy = UT3.from_t3(x, N=9, r=5), UT3.from_t3(y, n=6)
        uy = UT3(uy.tucker_supercore, uy.tt_supercore, uy.shape, ut3.UT3Masks(
            uy.masks.tucker_edge_mask, np.concatenate([np.array([[True] + [False] * (uy.r - 1)]),
                                                       uy.masks.tt_edge_mask[1:]], axis=0)))
        j = UT3.concatenate([ux, uy])
        self.assertEqual((j.N, j.n, j.r), (9, 6, 5))
        expected = np.einsum('ijk,lm->ijklm', x.to_dense(), y.to_dense())
        np.testing.assert_allclose(j.to_dense(), expected, atol=1e-10)

    def test_the_raises(self):
        s = self.gappy_sum((5, 6, 4), (3, 4, 2), (2, 3, 2, 3), ())
        with self.assertRaisesRegex(ValueError, 'at least one site'):
            s.segment(2, 2)
        a, b = s.segment(0, 1), s.segment(1, 3)
        with self.assertRaisesRegex(ValueError, 'slot by slot'):
            UT3.concatenate([b, a])
        shifted = UT3(b.tucker_supercore, b.tt_supercore, b.shape, ut3.UT3Masks(
            b.masks.tucker_edge_mask, np.concatenate([np.roll(b.masks.tt_edge_mask[:1], 1, axis=-1),
                                                      b.masks.tt_edge_mask[1:]], axis=0)))
        self.assertEqual(int(shifted.tt_ranks[0]), int(a.tt_ranks[-1]))               # equal counts are not enough
        with self.assertRaisesRegex(ValueError, 'slot by slot'):
            UT3.concatenate([a, shifted])
        stacked = UT3.stack([b, b])
        with self.assertRaisesRegex(ValueError, 'stack'):
            UT3.concatenate([UT3.stack([a]), stacked])


class TestRaises(_Case):
    def test_structural_errors(self):
        s = self.gappy_sum((5, 6), (3, 4), (2, 3, 2), ())
        k0 = int(s.tt_ranks[0])
        with self.assertRaisesRegex(ValueError, 'real slots'):
            s.to_dense(left_boundary=np.ones(s.r))                                     # the padded width, not k0
        with self.assertRaisesRegex(ValueError, 'real slots'):
            s.squash_tails(np.ones(k0 + 1))
        with self.assertRaisesRegex(TypeError, 'left_boundary'):
            s.to_dense(left_boundary='zeros')
        other = UT3.from_t3(self.randn_t3((5, 6), (3, 4), (2, 3, 2), ()))
        with self.assertRaisesRegex(ValueError, 'real lengths must agree'):
            s.inner(other, left_boundary=None)
        x = UT3.stack([UT3.from_t3(self.randn_t3((5, 6), (3, 4), (2, 3, 2), ()), r=3),
                       UT3.from_t3(self.randn_t3((5, 6), (3, 4), (3, 3, 2), ()))])
        with self.assertRaisesRegex(ValueError, 'different real lengths across the stack'):
            x.to_dense(left_boundary=None)
        np.testing.assert_allclose(x.to_dense(), np.stack([u.to_dense() for u in x.unstack()]), atol=1e-10)


class TestSamplingOnGappyLegs(_Case):
    """The sampling engine closes with ones over the padded legs; that is right on a sum with gaps at its ends."""

    def test_entries_apply_probe(self):
        for shape, tk, tt, C in STRUCTURES[1:]:
            s = self.gappy_sum(shape, tk, tt, C)
            X = s.to_dense()
            d, W = len(shape), (3,)
            with self.subTest(shape=shape, C=C):
                index = np.stack([self.rng.integers(0, N, size=W) for N in shape])
                expected = np.moveaxis(X[(Ellipsis,) + tuple(index)], tuple(range(len(C))),
                                       tuple(range(len(W), len(W) + len(C))))
                np.testing.assert_allclose(s.entries(index), expected, atol=1e-10)
                ww = [self.rng.standard_normal(W + (N,)) for N in shape]
                letters = 'ijkl'[:d]
                expected = np.einsum('...' + letters + ',' + ','.join('w' + l for l in letters) + '->w...', X, *ww)
                np.testing.assert_allclose(s.apply(ut3.PackedVectors.pack(ww, N=s.N)), expected, atol=1e-9)
                probed = s.probe(ut3.PackedVectors.pack(ww, N=s.N)).unpack()
                for m in range(d):
                    rest = [i for i in range(d) if i != m]
                    expected = np.einsum('...' + letters + ',' + ','.join('w' + letters[i] for i in rest)
                                         + '->w...' + letters[m], X, *[ww[i] for i in rest])
                    np.testing.assert_allclose(probed[m], expected, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
