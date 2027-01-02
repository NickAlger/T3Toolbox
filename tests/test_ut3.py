# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``t3toolbox.uniform``: a uniform T3 as supercores and masks. Each operation is compared with the same one on dense tensors, which a plain loop over
the real slots builds here; every slot that is not real holds large junk, the masks have gaps, and the ranks vary over the stack."""
import inspect
import operator
import os
import re
import tempfile
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.uniform as ut3
from t3toolbox.backend.base import common

SHAPE = (4, 5, 6)
STACKS = ((), (2,), (2, 3))
JUNK = 1e3


def random_t3(rng, shape=SHAPE, stack=(), legs=(2, 1), n=4, r=5):
    """A uniform T3 with random masks, gaps included, junk at every slot that is not real, and one padded mode size more than needed."""
    d, N = len(shape), max(shape) + 1
    def mask(width, count):
        out = np.zeros(stack + (width,), dtype=bool)
        for index in np.ndindex(*stack):
            out[index][rng.choice(width, count if count else rng.integers(1, width), replace=False)] = True
        return out
    mn = np.stack([mask(n, 0) for _ in range(d)])
    mr = np.stack([mask(r, legs[0])] + [mask(r, 0) for _ in range(d - 1)] + [mask(r, legs[1])])
    in_shape = np.array([np.arange(N) < N_i for N_i in shape]).reshape((d,) + (1,) * len(stack) + (1, N))
    real_B = mn[..., :, None] & in_shape
    real_G = mr[:-1][..., :, None, None] & mn[..., None, :, None] & mr[1:][..., None, None, :]
    B, G = (np.where(real, rng.standard_normal(real.shape), JUNK * rng.standard_normal(real.shape)) for real in (real_B, real_G))
    return ut3.UT3Supercores(B, G, shape), ut3.UT3Masks(mn, mr)


def dense(x, masks, a=None, b=None):
    """The tensor, element by element of the stack, from the real slots. ``a``, ``b``: closing vectors, ones if not given."""
    a, b = (np.ones(x.r) if v is None else v for v in (a, b))
    out = np.zeros(x.stack_shape + x.shape)
    for c in np.ndindex(*x.stack_shape):
        mn, mr = (np.ones((x.d, x.n), bool), np.ones((x.d + 1, x.r), bool)) if masks is None else (
            m[(slice(None),) + c] for m in (masks.tucker_edge_mask, masks.tt_edge_mask))
        T = (a * mr[0])[:, None]                                                      # (r, entries so far)
        for i, N_i in enumerate(x.shape):
            B, G = x.tucker_supercore[(i,) + c][mn[i]][:, :N_i], x.tt_supercore[(i,) + c][:, mn[i]]
            T = np.einsum('ae,anb,no->beo', T[mr[i]], G[mr[i]], B).reshape(x.r, -1)
            T[~mr[i + 1]] = 0.0
        out[c] = np.einsum('be,b->e', T, b * mr[-1]).reshape(x.shape)
    return out


def norms(T):
    return np.sqrt((T ** 2).sum(axis=(-3, -2, -1)))


class TestAgainstDense(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def cases(self, **options):
        for stack in STACKS:
            with self.subTest(stack=stack):
                yield random_t3(self.rng, stack=stack, **options)

    def assert_dense(self, x, masks, T):
        np.testing.assert_allclose(dense(x, masks), T, atol=1e-9 * (1.0 + np.abs(T).max()))

    def test_values(self):
        for x, m in self.cases():
            T, a = dense(x, m), self.rng.standard_normal(x.r)
            np.testing.assert_allclose(ut3.to_dense(x, m), T, atol=1e-10)
            np.testing.assert_allclose(ut3.to_dense(x, m, a), dense(x, m, a), atol=1e-10)
            np.testing.assert_allclose(ut3.norm(x, m), norms(T), rtol=1e-10)
            np.testing.assert_allclose(ut3.norm(x, m, a), norms(dense(x, m, a)), rtol=1e-10)
            np.testing.assert_allclose(ut3.sum(x, m), T.sum(axis=(-3, -2, -1)), rtol=1e-9)
            y, y_m = random_t3(self.rng, stack=x.stack_shape, legs=(3, 2), n=3, r=6)
            np.testing.assert_allclose(ut3.inner(x, y, m, y_m), (T * dense(y, y_m)).sum(axis=(-3, -2, -1)), rtol=1e-8)
            masked = ut3.apply_masks(x, m)
            self.assertLess(max(np.abs(A).max() for A in masked.supercores), 100.0)
            np.testing.assert_allclose(ut3.norm(masked, None), norms(T), rtol=1e-10)         # masked: every slot may be read

    def test_none_reads_every_slot(self):
        for x, m in self.cases():
            np.testing.assert_allclose(ut3.norm(x, None), norms(dense(x, None)), rtol=1e-10)
            self.assertTrue(np.all(ut3.norm(x, None) > 100 * ut3.norm(x, m)))
            self.assertEqual(ut3.minimal_ranks(x, None)[0].tolist(), ut3.minimal_ranks(x, ut3.UT3Masks(*map(np.ones_like, m.data)))[0].tolist())

    def test_scaling(self):
        for x, m in self.cases():
            s, T = self.rng.standard_normal(x.stack_shape), dense(x, m)
            self.assert_dense(-2.5 * x / 5.0, m, -0.5 * T)
            self.assert_dense(-x, m, -T)
            self.assert_dense(s * x if s.shape else float(s) * x, m, s[..., None, None, None] * T)

    def test_the_methods_of_both(self):
        for x, m in self.cases():
            T = dense(x, m)
            y, y_m = random_t3(self.rng, stack=x.stack_shape, n=3, r=6)
            self.assert_dense(x.direct_sum(y), m.direct_sum(y_m), T + dense(y, y_m))
            k = len(x.stack_shape)
            self.assert_dense(x.reverse(), m.reverse(), T.transpose(tuple(range(k)) + (k + 2, k + 1, k)))
            self.assert_dense(x.widened(n=7, r=6), m.widened(n=7, r=6), T)
            self.assert_dense(ut3.UT3Supercores.concatenate([x.segment(0, 1), x.segment(1)]), ut3.UT3Masks.concatenate([m.segment(0, 1), m.segment(1)]), T)
            if k:
                self.assert_dense(x.direct_sum_stack(0), m.direct_sum_stack(0), T.sum(axis=0))
                self.assert_dense(ut3.UT3Supercores.stack(x.unstack()), ut3.UT3Masks.stack(m.unstack()), T)
                (x_1, m_1) = x.unstack()[1], m.unstack()[1]
                if k == 1:
                    self.assert_dense(x_1, m_1, T[1])

    def test_a_piece_has_its_legs_open(self):
        x, m = random_t3(self.rng)
        left, right = x.segment(0, 2), x.segment(2, 3)
        T = np.einsum('ijb,bk->ijk', ut3.to_dense(left, m.segment(0, 2), right_boundary='open'), ut3.to_dense(right, m.segment(2, 3), 'open'))
        np.testing.assert_allclose(T, dense(x, m), atol=1e-10)

    def test_functions_that_return_a_t3(self):
        for x, m in self.cases():
            T, a = dense(x, m), self.rng.standard_normal(x.r)
            y, y_m = ut3.squash_tails(x, m, a)
            self.assert_dense(y, y_m, dense(x, m, a))
            self.assertTrue(np.all(y_m.tt_ranks[[0, -1]] == 1))
            for step in (ut3.down_orthogonalize_tucker_cores, ut3.up_orthogonalize_tt_cores, ut3.left_orthogonalize_tt_cores, ut3.right_orthogonalize_tt_cores):
                self.assert_dense(*step(x, m), T)
            y, y_m, ss_tucker, ss_tt = ut3.t3svd(x, m)
            self.assert_dense(y, y_m, T)
            self.assertTrue(np.all(ut3.is_left_orthogonal(y, y_m)) and not np.any(ut3.is_left_orthogonal(x, m)))
            z, z_m = ut3.rank_adjustment_sweep(y, y_m)
            self.assert_dense(z, z_m, T)
            self.assertTrue(np.all(ut3.has_minimal_ranks(z, z_m)) and np.all(ut3.is_right_orthogonal(z, z_m)))
            self.assertEqual([r.tolist() for r in ut3.minimal_ranks(z, z_m)], [z_m.tucker_ranks.tolist(), z_m.tt_ranks.tolist()])

    def test_truncation_as_the_ragged_one(self):
        x, m = random_t3(self.rng)
        y, y_m, ss_tucker, ss_tt = ut3.t3svd(x, m, max_tucker_ranks=2, max_tt_ranks=2)
        ragged, s_tucker, s_tt = ut3.to_t3(x, m).t3svd(max_tucker_ranks=2, max_tt_ranks=2)
        self.assert_dense(y, y_m, ragged.to_dense())
        for i, s in enumerate(s_tt):
            np.testing.assert_allclose(ss_tt[i][y_m.tt_edge_mask[i]], np.asarray(s)[:y_m.tt_ranks[i]], rtol=1e-8)

    def test_allclose(self):
        for x, m in self.cases():
            y, y_m, _, _ = ut3.t3svd(x, m)                                           # another representation of the same tensor
            self.assertTrue(np.all(ut3.allclose(x, y, m, y_m)))
            self.assertFalse(np.any(ut3.allclose(x, 1.01 * y, m, y_m)))
            self.assertTrue(ut3.corewise_equal(x, ut3.apply_masks(x, m), m, m))      # junk is not compared
            self.assertFalse(ut3.corewise_equal(x, ut3.apply_masks(x, m), None, None))
            self.assertFalse(ut3.corewise_equal(x, y, m, y_m))

    def test_ragged_and_back(self):
        x, m = random_t3(self.rng)
        a = ut3.to_t3(x, m)
        np.testing.assert_allclose(a.to_dense(), dense(x, m), atol=1e-10)
        self.assertEqual((a.tucker_ranks, a.tt_ranks, a.data_size), (tuple(m.tucker_ranks), tuple(m.tt_ranks), ut3.data_size(x, m)))
        self.assert_dense(*ut3.from_t3(a, N=8, n=6, r=7), a.to_dense())
        x, m = random_t3(self.rng, stack=(2, 3))
        np.testing.assert_allclose([[a.to_dense() for a in row] for row in ut3.to_t3(x, m)], dense(x, m), atol=1e-10)

    def test_constructors_and_files(self):
        self.assert_dense(*ut3.zeros(SHAPE, (2, 3, 2), (1, 2, 2, 1), (2,)), np.zeros((2,) + SHAPE))
        self.assert_dense(*ut3.ones(SHAPE), np.ones(SHAPE))
        x, m = random_t3(self.rng, stack=(2,))
        with tempfile.TemporaryDirectory() as folder:
            ut3.save(os.path.join(folder, 'x.npz'), x, m)
            y, y_m = ut3.load(os.path.join(folder, 'x.npz'))
        self.assertTrue(ut3.corewise_equal(x, y, m, y_m))


def random_vector(rng, x, masks, K=()):
    """A vector of the core space at ``x`` with the stack ``K + C``, junk at the slots that are not real."""
    real = ut3.apply_masks(ut3.UT3Supercores(*map(np.ones_like, x.supercores), x.shape), masks).supercores
    over_K = lambda A: np.broadcast_to(A.reshape(A.shape[:1] + (1,) * len(K) + A.shape[1:]), A.shape[:1] + K + A.shape[1:])
    return ut3.UT3CorewiseTangentSupercores(tuple(np.where(over_K(m) != 0, rng.standard_normal(over_K(m).shape), JUNK * rng.standard_normal(over_K(m).shape))
                                                  for m in real), x.shape)


def dense_derivative(x, v, masks):
    """The derivative of the tensor along ``v``, ``K + C + shape``: each core in turn replaced by its direction."""
    K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
    out = np.zeros(K + x.stack_shape + x.shape)
    for k in np.ndindex(*K):
        for family in (0, 1):
            for i in range(x.d):
                cores = [np.array(A) for A in x.supercores]
                cores[family][i] = v.coordinates[family][(i,) + k]
                out[k] += dense(ut3.UT3Supercores(*cores, x.shape), masks)
    return out


class TestSampling(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(3)

    def cases(self, W=(2,)):
        """x, its masks, a vector stack, the samples (index, packed vectors), and the dense functions of them on a tensor with the stack in front."""
        for C, K in (((), ()), ((), (3,)), ((2,), (3,)), ((2, 3), (2, 2))):
            with self.subTest(C=C, K=K):
                x, m = random_t3(self.rng, stack=C)
                v = random_vector(self.rng, x, m, K)
                index = np.stack([self.rng.integers(-N, N, W) for N in SHAPE])
                ww = [self.rng.standard_normal(W + (N,)) for N in SHAPE]
                packed = ut3.PackedVectors.pack(ww, N=x.N)
                entries = lambda T: np.moveaxis(T[(...,) + tuple(index)], -1, 0)                      # W in front of the stack
                apply = lambda T: np.einsum('...ijk,wi,wj,wk->w...', T, *ww)
                probe = lambda T: [np.einsum(s, T, *(ww[j] for j in range(3) if j != i)) for i, s in enumerate(
                    ('...ijk,wj,wk->w...i', '...ijk,wi,wk->w...j', '...ijk,wi,wj->w...k'))]
                yield x, m, v, {'entries': (index, entries), 'apply': (packed, apply), 'probe': (packed, probe)}

    def assert_values(self, z, expected):
        z, expected = (z.unpack(), expected) if isinstance(z, ut3.PackedVectors) else ([z], [expected])
        for a, b in zip(z, expected):
            np.testing.assert_allclose(a, b, atol=1e-9 * (1.0 + np.abs(b).max()))

    def random_value(self, z):
        """Data of the shape of a value: a probe's packed, with junk past the real mode sizes."""
        if isinstance(z, ut3.PackedVectors):
            return ut3.PackedVectors.pack([self.rng.standard_normal(a.shape) for a in z.unpack()], N=z.N)
        return self.rng.standard_normal(z.shape)

    def dot(self, c, z, axes):
        """``<c, z>``, summed over the leading ``axes`` and, for a probe, the mode."""
        if isinstance(z, ut3.PackedVectors):
            return sum((a * b).sum(axis=tuple(range(axes)) + (-1,)) for a, b in zip(c.unpack(), z.unpack()))
        return (c * z).sum(axis=tuple(range(axes)))

    def test_values(self):
        for x, m, _, kinds in self.cases():
            T = dense(x, m)
            for kind, (sample, of) in kinds.items():
                self.assert_values(getattr(ut3, kind)(x, sample, m), of(T))
                self.assert_values(getattr(ut3, kind)(ut3.apply_masks(x, m), sample, None), of(T))

    def test_derivatives(self):
        for x, m, v, kinds in self.cases():
            J = dense_derivative(x, v, m)
            z, z_m = ut3.pushforward(x, v, m)
            np.testing.assert_allclose(ut3.to_dense(z, z_m, *ut3.pushforward_boundaries(x, v)), J, atol=1e-8 * np.abs(J).max())
            for kind, (sample, of) in kinds.items():
                self.assert_values(getattr(ut3, kind + '_corewise_tangent')(x, sample, v, m), of(J))

    def test_transposes(self):
        """``<J^T c, v> = <c, J v>``, one covector for all samples or one for each."""
        for x, m, v, kinds in self.cases():
            for kind, (sample, _) in kinds.items():
                Jv = getattr(ut3, kind + '_corewise_tangent')(x, sample, v, m)
                c, transpose = self.random_value(Jv), getattr(ut3, kind + '_corewise_transpose')
                np.testing.assert_allclose(ut3.pair(transpose(x, sample, c, m), v, m), self.dot(c, Jv, 1), rtol=1e-7)
                each = transpose(x, sample, c, m, sum_over_samples=False)
                over_W = ut3.UT3CorewiseTangentSupercores(tuple(np.stack([A] * 2, axis=1) for A in v.coordinates), x.shape)
                np.testing.assert_allclose(ut3.pair(each, over_W, m), self.dot(c, Jv, 0), rtol=1e-7)

    def test_hessians(self):
        """The derivative of the gradient of ``<c, z(x)>``, by a central difference."""
        for x, m, v, kinds in self.cases():
            if len(v.stack_shape) > len(x.stack_shape):
                v = ut3.UT3CorewiseTangentSupercores(tuple(A[(slice(None),) + (0,) * (len(v.stack_shape) - len(x.stack_shape))] for A in v.coordinates), x.shape)
            x, v = ut3.apply_masks(x, m), ut3.UT3CorewiseTangentSupercores(ut3.apply_masks(ut3.UT3Supercores(*v.coordinates, x.shape), m).supercores, x.shape)
            s = 1e-5
            moved = [ut3.UT3Supercores(*(A + t * dA for A, dA in zip(x.supercores, v.coordinates)), x.shape) for t in (s, -s)]
            for kind, (sample, _) in kinds.items():
                c = self.random_value(getattr(ut3, kind)(x, sample, m))
                plus, minus = (getattr(ut3, kind + '_corewise_transpose')(y, sample, c, m) for y in moved)
                H = getattr(ut3, kind + '_corewise_hessian')(x, sample, c, v, m)
                for a, b in zip(H.coordinates, ((plus - minus) / (2 * s)).coordinates):
                    np.testing.assert_allclose(a, b, atol=1e-6 * (1.0 + np.abs(b).max()))

    def test_jets_and_open_legs_as_the_ragged_layer(self):
        x, m = random_t3(self.rng, legs=(2, 2))
        a, order = ut3.to_t3(x, m), (2,)
        ww = [self.rng.standard_normal((3, 4, N)) for N in SHAPE]                       # a jet of three terms, W = (4,)
        packed = ut3.PackedVectors.pack(ww, N=x.N, order=order)
        np.testing.assert_allclose(ut3.apply(x, packed, m, order=order), a.apply(ww, order=order), rtol=1e-8)
        self.assert_values(ut3.probe(x, packed, m, order=order), a.probe(ww, order=order))
        z = ut3.apply(x, packed, m, order=order, incoming_left='open')
        np.testing.assert_allclose(z[..., m.tt_edge_mask[0]], a.apply(ww, order=order, incoming_left='open'), rtol=1e-8)
        self.assertTrue(np.all(z[..., ~m.tt_edge_mask[0]] == 0.0))

    def test_pushforward_boundaries(self):
        x, m = random_t3(self.rng, legs=(2, 3))
        v = random_vector(self.rng, x, m)
        a, b = self.rng.standard_normal((2, x.r))
        s = 1e-6
        moved = ut3.UT3Supercores(*(A + s * dA for A, dA in zip(x.supercores, v.coordinates)), x.shape)
        difference = (dense(moved, m, a, b) - dense(x, m, a, b)) / s
        np.testing.assert_allclose(ut3.to_dense(*ut3.pushforward(x, v, m), *ut3.pushforward_boundaries(x, v, a, b)), difference, atol=1e-3)

    def tangents(self, W=(2,)):
        for (x, _, _, kinds), (C, K) in zip(self.cases(W), (((), ()), ((), (3,)), ((2,), (3,)), ((2, 3), (2, 2)))):
            v, m = random_tangent(self.rng, C, K)
            T = dense_tangent(v, m, np.ones((1, W_FRAME['L'])), np.ones((W_FRAME['R'], 1))).reshape(v.stack_shape + SHAPE)
            yield v, m, T, kinds

    def test_values_of_a_tangent(self):
        for v, m, T, kinds in self.tangents():
            for kind, (sample, of) in kinds.items():
                self.assert_values(getattr(ut3, 'tangent_' + kind)(v, sample, m), of(T))
                self.assert_values(getattr(ut3, 'tangent_' + kind)(ut3.tangent_apply_masks(v, m), sample, None), of(T))

    def test_transposes_at_a_frame(self):
        """``<J^T c, v> = <c, J v>`` for every coordinate of ``v``, gauged or not, one covector for all samples or one for each."""
        for v, m, T, kinds in self.tangents():
            for kind, (sample, _) in kinds.items():
                Jv = getattr(ut3, 'tangent_' + kind)(v, sample, m)
                c, transpose = self.random_value(Jv), getattr(ut3, 'tangent_%s_transpose' % kind)
                np.testing.assert_allclose(ut3.cotangent_coordinate_dot(transpose(v.frame, sample, c, m), v, m), self.dot(c, Jv, 1), rtol=1e-7)
                each = transpose(v.frame, sample, c, m, sum_over_samples=False)
                over_W = ut3.UT3TangentSupercores(v.frame, tuple(np.stack([A] * 2, axis=1) for A in v.coordinates))
                np.testing.assert_allclose(ut3.cotangent_coordinate_dot(each, over_W, m), self.dot(c, Jv, 0), rtol=1e-7)

    def test_jets_and_open_legs_of_a_tangent(self):
        v, m = random_tangent(self.rng)
        u, order = ut3.to_t3tangent(v, m), (2,)
        ww = [self.rng.standard_normal((3, 4, N)) for N in SHAPE]                       # a jet of three terms, W = (4,)
        packed = ut3.PackedVectors.pack(ww, N=v.frame.N, order=order)
        self.assert_values(ut3.tangent_probe(v, packed, m, order=order), u.probe(ww, order=order))
        z = ut3.tangent_apply(v, packed, m, order=order, incoming_left='open')
        np.testing.assert_allclose(z[..., m.frame_left_mask[0]], u.apply(ww, order=order, incoming_left='open'), rtol=1e-7)
        self.assertTrue(np.all(z[..., ~m.frame_left_mask[0]] == 0.0))
        c = self.rng.standard_normal(z.shape)
        g = ut3.tangent_apply_transpose(v.frame, packed, c, m, order=order, incoming_left='open')
        np.testing.assert_allclose(ut3.cotangent_coordinate_dot(g, v, m), np.sum(c * z), rtol=1e-7)
        for call in (lambda: ut3.tangent_probe(v, packed, m, order=order, incoming_right='open'),
                     lambda: ut3.tangent_probe_transpose(v.frame, packed, ut3.tangent_probe(v, packed, m, order=order), m, order=order, incoming_right='open')):
            with self.assertRaisesRegex(TypeError, 'open right leg'):
                call()


W_FRAME = dict(D=4, U=3, L=5, R=6)                                      # the padded widths of the edges


def random_tangent(rng, C=(), K=(), shape=SHAPE):
    """A tangent vector at a frame with random masks, gaps included, the two bases of different ranks, and junk at every slot that is not real."""
    d, N = len(shape), max(shape) + 1
    masks = {}
    for edge, width in W_FRAME.items():
        m = masks[edge] = np.zeros((d + (edge in 'LR'),) + C + (width,), dtype=bool)
        for index in np.ndindex(*m.shape[:-1]):
            m[index][rng.choice(width, rng.integers(1, width), replace=False)] = True
    D, U, L, R = masks.values()
    modes = np.broadcast_to((np.arange(N) < np.array(shape)[:, None]).reshape((d,) + (1,) * len(C) + (N,)), (d,) + C + (N,))
    def array(legs, K=()):
        real = np.ones((d,) + C, dtype=bool)
        for leg in legs:
            real = real[..., None] & leg.reshape((d,) + C + (1,) * (real.ndim - 1 - len(C)) + leg.shape[-1:])
        real = np.broadcast_to(real.reshape((d,) + (1,) * len(K) + real.shape[1:]), (d,) + K + real.shape[1:])
        return np.where(real, 1.0, JUNK) * rng.standard_normal(real.shape)
    frame = ut3.UT3FrameSupercores(*map(array, ((D, modes), (L[:-1], U, R[1:]), (L[:-1], D, L[1:]), (R[:-1], D, R[1:]))), shape)
    return ut3.UT3TangentSupercores(frame, (array((U, modes), K), array((L[:-1], D, R[1:]), K))), ut3.UT3FrameMasks(D, U, L, R)


def orthonormal_tangent(rng, C=(), K=()):
    """:py:func:`random_tangent` at an orthonormal frame: each core made orthonormal by itself, on its real slots."""
    while True:                                                             # until the ranks allow it
        v, m = random_tangent(rng, C, K)
        D, U, L, R = (a.sum(axis=-1) for a in m.data)
        if np.all(U <= L[:-1] * R[1:]) and np.all(L[1:] <= L[:-1] * D) and np.all(R[:-1] <= D * R[1:]):
            break
    cores = [np.array(S) for S in v.frame.supercores]
    D, U, L, R = m.data
    for i in range(v.d):
        for c in np.ndindex(*C):
            at, after = (i,) + c, (i + 1,) + c
            modes = np.arange(v.frame.N) < v.shape[i]
            for S, legs, out in zip(cores, ((D[at], modes), (L[at], U[at], R[after]), (L[at], D[at], L[after]), (R[at], D[at], R[after])), (0, 1, 2, 0)):
                block = np.moveaxis(S[at][np.ix_(*legs)], out, -1)          # orthonormal over the other axes
                Q = np.linalg.qr(block.reshape(-1, block.shape[-1]))[0]
                S[at][np.ix_(*legs)] = np.moveaxis(Q.reshape(block.shape), -1, out)
    return ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, v.shape), v.coordinates), m


def dense_tangent(v, masks, A, B):
    """The sum of the 2d networks, element by element of the stack, from the real slots, the legs closed with the matrices ``A: (p, rL)`` and
    ``B: (rR, q)``: ``K + C + (p,) + shape + (q,)``."""
    f, C = v.frame, v.frame.stack_shape
    out = np.zeros(v.stack_shape + A.shape[:1] + v.shape + B.shape[1:])
    for s in np.ndindex(*v.stack_shape):
        c = s[len(s) - len(C):]
        mD, mU, mL, mR = (m[(slice(None),) + c] for m in masks.data)
        D, U, L, R = (S[(slice(None),) + c] for S in f.supercores)
        V, H = (S[(slice(None),) + s] for S in v.coordinates)
        for j in range(v.d):
            for varied in ((U, V, mU), (H, D, mD)):
                T = A[:, None, mL[0]]                                                     # (p, entries so far, bond)
                for i, N_i in enumerate(v.shape):
                    G, M, n = varied if i == j else ((L if i < j else R), D, mD)
                    a, b = (mL if i <= j else mR)[i], (mL if i < j else mR)[i + 1]
                    T = np.einsum('pea,anb,no->peob', T, G[i][np.ix_(a, n[i], b)], M[i][n[i], :N_i]).reshape(len(A), -1, b.sum())
                out[s] += np.einsum('peb,bq->peq', T, B[mR[-1]]).reshape(out[s].shape)
    return out


class TestTangents(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(6)

    def cases(self):
        for C, K in (((), ()), ((2,), ()), ((), (3,)), ((2,), (3, 2))):
            with self.subTest(C=C, K=K):
                yield random_tangent(self.rng, C, K)

    def assert_close(self, a, b):
        self.assertEqual(a.shape, b.shape)
        np.testing.assert_allclose(a, b, atol=1e-10 * np.abs(b).max())

    def test_to_dense(self):
        rL, rR = W_FRAME['L'], W_FRAME['R']
        for v, m in self.cases():
            a, b, n = self.rng.standard_normal(rL), self.rng.standard_normal(rR), len(v.stack_shape)
            one_frame = not v.frame.stack_shape
            real_L, real_R = (m.frame_left_mask[0], m.frame_right_mask[-1]) if one_frame else (slice(None), slice(None))
            for left, A in (('ones', np.ones((1, rL))), (a, a[None]), ('open', np.eye(rL)[real_L])):                   # open: an axis over the real slots
                for right, B in (('ones', np.ones((rR, 1))), (b, b[:, None]), ('open', np.eye(rR)[:, real_R])):
                    is_open = [isinstance(side, str) and side == 'open' for side in (left, right)]
                    if any(is_open) and not one_frame:                                  # the legs of the frames of a stack can differ in rank: refused
                        with self.assertRaisesRegex(ValueError, 'tangent_to_dense'):
                            ut3.tangent_to_dense(v, m, left, right)
                        continue
                    T = dense_tangent(v, m, A, B)
                    T = T if is_open[1] else T[..., 0]
                    T = T if is_open[0] else T.squeeze(n)
                    self.assert_close(ut3.tangent_to_dense(v, m, left, right), T)

    def test_a_closing_vector_per_frame(self):
        v, m = random_tangent(self.rng, (2,), (3,))
        a = self.rng.standard_normal((2, W_FRAME['L']))
        one = lambda c: dense_tangent(v, m, a[c][None], np.ones((W_FRAME['R'], 1)))[:, c, 0, ..., 0]
        self.assert_close(ut3.tangent_to_dense(v, m, a), np.stack([one(0), one(1)], axis=1))

    def test_none_reads_every_slot(self):
        for v, m in self.cases():
            full = ut3.UT3FrameMasks(*map(np.ones_like, m.data))
            T = dense_tangent(v, full, np.ones((1, W_FRAME['L'])), np.ones((W_FRAME['R'], 1)))
            self.assert_close(ut3.tangent_to_dense(v, None), T.reshape(v.stack_shape + v.shape))

    def test_orthogonal_representations(self):
        """Every core of the frame is orthonormal at the real slots, and each center, alone in its slot, gives the point, whatever closes its legs."""
        for C in STACKS:
            with self.subTest(C=C):
                x, x_m = random_t3(self.rng, stack=C)
                a, b = self.rng.standard_normal((2, x.r))
                for y, y_m, options in ((x, x_m, {}), (*ut3.t3svd(x, x_m)[:2], dict(already_left_orthogonal=True))):
                    p, m = ut3.orthogonal_representations(y, y_m, **options)
                    self.assertEqual((p.stack_shape, p.shape, p.frame.rL, p.frame.rR), (C, SHAPE, x.r, x.r))
                    np.testing.assert_array_equal(m.frame_left_mask[0], x_m.tt_edge_mask[0])
                    np.testing.assert_array_equal(m.frame_right_mask[-1], x_m.tt_edge_mask[-1])
                    self.assert_orthonormal(p.frame, m)
                    for family in (0, 1):
                        for i in range(p.d):
                            slots = [np.zeros_like(A) for A in p.centers]
                            slots[family][i] = p.centers[family][i]
                            T = dense_tangent(ut3.UT3TangentSupercores(p.frame, tuple(slots)), m, a[None], b[:, None])
                            self.assert_close(T.reshape(C + SHAPE), dense(x, x_m, a, b))

    def assert_orthonormal(self, frame, masks):
        D, U, L, R = masks.data
        for i in range(frame.d):
            for c in np.ndindex(*frame.stack_shape):
                at, after = (i,) + c, (i + 1,) + c
                modes = np.arange(frame.N) < frame.shape[i]
                for S, legs, out in zip(frame.supercores, ((D[at], modes), (L[at], U[at], R[after]), (L[at], D[at], L[after]), (R[at], D[at], R[after])), (0, 1, 2, 0)):
                    block = np.moveaxis(S[at][np.ix_(*legs)], out, 0).reshape(legs[out].sum(), -1)
                    np.testing.assert_allclose(block @ block.T, np.eye(len(block)), atol=1e-10)

    def test_orthogonal_representations_with_every_slot_in_use(self):
        x, m = random_t3(self.rng, stack=(2,))
        p, p_m = ut3.orthogonal_representations(ut3.apply_masks(x, m), None)
        slots = tuple(np.where(np.arange(p.d).reshape((-1,) + (1,) * (A.ndim - 1)) == 1, A, 0.0) for A in p.centers)
        half = ut3.UT3TangentSupercores(p.frame, slots)                                    # two centers: twice the point
        self.assert_close(ut3.tangent_to_dense(half, p_m), 2.0 * dense(x, m))

    def test_a_claim_of_orthogonality_is_checked(self):
        x, m = random_t3(self.rng, stack=(2,))
        with self.assertRaisesRegex(ValueError, 'orthogonal_representations.*left-orthogonal'):
            ut3.orthogonal_representations(x, m, already_left_orthogonal=True)
        y, y_m, _, _ = ut3.t3svd(x, m)
        with self.assertRaisesRegex(ValueError, 'orthogonal_representations.*left-orthogonal'):
            ut3.orthogonal_representations(y, m, already_left_orthogonal=True)             # the masks of x, not of y
        with safety.unsafe():
            ut3.orthogonal_representations(x, m, already_left_orthogonal=True)
        p, _ = ut3.orthogonal_representations(y, y_m)
        with self.assertRaisesRegex(TypeError, 'got a UT3Masks'):
            ut3.tangent_to_dense(ut3.UT3TangentSupercores(p.frame, p.centers), y_m)

    def test_linear_combinations(self):
        ends = np.ones((1, W_FRAME['L'])), np.ones((W_FRAME['R'], 1))
        for u, m in self.cases():
            v = ut3.UT3TangentSupercores(u.frame, tuple(self.rng.standard_normal(A.shape) for A in u.coordinates))
            w = ut3.tangent_add(-u / 4.0, np.float64(2.0) * v, m)
            self.assert_close(dense_tangent(w, m, *ends), 2.0 * dense_tangent(v, m, *ends) - 0.25 * dense_tangent(u, m, *ends))

    def ends(self):
        """Random closing vectors, as the matrices of :py:func:`dense_tangent`."""
        return self.rng.standard_normal((1, W_FRAME['L'])), self.rng.standard_normal((W_FRAME['R'], 1))

    def test_the_methods_that_move_slots(self):
        for v, m in self.cases():
            C, K, k = v.frame.stack_shape, v.tangent_stack_shape, len(v.stack_shape)
            A, B = self.ends()
            T = dense_tangent(v, m, A, B)
            w, w_m = v.reverse(), m.reverse()
            self.assertEqual((w.frame.rL, w.frame.rR, w.shape), (v.frame.rR, v.frame.rL, v.shape[::-1]))
            self.assert_close(dense_tangent(w, w_m, B.T, A.T), np.moveaxis(T, (k, k + 1, k + 2, k + 3, k + 4), (k + 4, k + 3, k + 2, k + 1, k)))
            pieces = [(v.segment(*s), m.segment(*s)) for s in ((0, 1), (1, None))]
            w, w_m = ut3.UT3TangentSupercores.concatenate([p for p, _ in pieces]), ut3.UT3FrameMasks.concatenate([p for _, p in pieces])
            self.assert_close(dense_tangent(w, w_m, A, B), T)
            self.assertEqual(w_m, m)
            if C:
                one, one_m = v.unstack()[1], m.unstack()[1]
                self.assertEqual(one.stack_shape, K)
                self.assert_close(dense_tangent(one, one_m, A, B), T.take(1, axis=len(K)))
                self.assert_close(dense_tangent(ut3.UT3TangentSupercores.stack(v.unstack()), ut3.UT3FrameMasks.stack(m.unstack()), A, B), T)
            if K:
                self.assert_close(dense_tangent(v.unstack_tangents()[1] if len(K) == 1 else v.unstack_tangents()[1][0], m, A, B), T[1] if len(K) == 1 else T[1, 0])
                self.assert_close(dense_tangent(ut3.stack_tangents(v.unstack_tangents(), m), m, A, B), T)
                self.assert_close(dense_tangent(v.sum_tangents(), m, A, B), T.sum(axis=tuple(range(len(K)))))
                self.assert_close(dense_tangent(v.sum_tangents(-1), m, A, B), T.sum(axis=len(K) - 1))
            self.assertFalse(np.any(dense_tangent(ut3.UT3TangentSupercores.zeros(v.frame, K), m, A, B)))

    def test_a_piece_fits_its_neighbour(self):
        """The left piece of a vector, and the frame's right cores beyond it: a piece is the same kind of object, its legs open."""
        v, m = random_tangent(self.rng)
        A, B = self.ends()
        left, left_m = v.segment(0, 2), m.segment(0, 2)
        beyond = np.zeros((W_FRAME['R'], 1, SHAPE[2], 1))                      # what stands to the right of the cut: R[2] D[2] b
        a, n, b = m.frame_right_mask[2], m.down_mask[2], m.frame_right_mask[3]
        beyond[a, 0, :, 0] = np.einsum('anb,no,b->ao', v.frame.right_tt_supercore[2][np.ix_(a, n, b)], v.frame.down_tucker_supercore[2][n, :SHAPE[2]], B[b, 0])
        T = np.einsum('pijb,bqkr->pijkr', dense_tangent(left, left_m, A, np.eye(W_FRAME['R'])), beyond)
        in_the_last = ut3.UT3TangentSupercores(v.frame, tuple(np.where(np.arange(3).reshape((-1,) + (1,) * (X.ndim - 1)) < 2, X, 0.0) for X in v.coordinates))
        self.assert_close(T, dense_tangent(in_the_last, m, A, B))

    def test_what_a_stack_and_a_join_refuse(self):
        v, m = random_tangent(self.rng, (2,), (3,))
        g = ut3.UT3CotangentSupercores(v.frame, v.coordinates)
        w, _ = random_tangent(self.rng, (2,), (3,))
        with self.assertRaisesRegex(ValueError, 'stack_tangents.*different frames'):
            ut3.stack_tangents((v, w), m)
        for call in (lambda: ut3.stack_tangents((v, g), m), lambda: ut3.UT3TangentSupercores.stack((v, g)), lambda: ut3.UT3TangentSupercores.concatenate((v, g))):
            with self.assertRaisesRegex(TypeError, 'takes UT3TangentSupercores, in a tuple or a list; got a UT3Cotangent'):
                call()
        with self.assertRaisesRegex(ValueError, 'one shape, one N'):
            ut3.UT3FrameSupercores.stack((v.frame, v.reverse().frame))
        first, last = m.segment(0, 1), m.segment(1)
        other = np.array(last.frame_right_mask)
        other[0] = ~other[0]
        with self.assertRaisesRegex(ValueError, 'right mask'):
            ut3.UT3FrameMasks.concatenate([first, ut3.UT3FrameMasks(*last.data[:3], other)])
        with self.assertRaisesRegex(TypeError, 'cotangent_add'):
            g + g
        self.assertTrue(all(np.array_equal(a, 3.0 * b) for a, b in zip(ut3.cotangent_add(g, 2.0 * g, m).coordinates, g.coordinates)))

    def test_points(self):
        x, x_m = random_t3(self.rng, stack=(2,))
        p, m = ut3.orthogonal_representations(x, x_m)
        a, b = self.rng.standard_normal((2, x.r))
        tensor = lambda q, q_m, a=a, b=b: dense_tangent(q.as_tangent(), q_m, a[None], b[:, None])[..., 0, :, :, :, 0]
        self.assert_close(tensor(p, m), dense(x, x_m, a, b))
        self.assert_close(tensor(p.reverse(), m.reverse(), b, a), dense(x, x_m, a, b).transpose(0, 3, 2, 1))
        self.assert_close(tensor(ut3.UT3BasePointSupercores.stack(p.unstack()), ut3.UT3FrameMasks.stack(m.unstack())), dense(x, x_m, a, b))
        self.assert_close(tensor(ut3.UT3BasePointSupercores.concatenate([p.segment(0, 2), p.segment(2)]), m), dense(x, x_m, a, b))
        self.assertEqual([r.tolist() for r in (m.down_ranks, m.up_ranks, m.left_ranks, m.right_ranks)], [M.sum(axis=-1).tolist() for M in m.data])

    def test_other_forms(self):
        """As a T3 and with the legs closed: the same tensor."""
        for v, m in self.cases():
            A, B = self.ends()
            T, k = dense_tangent(v, m, A, B), len(v.stack_shape)
            x, x_m = ut3.tangent_to_ut3(v, m)
            a, b = ut3.tangent_to_ut3_boundaries(v, A[0], B[:, 0])
            self.assert_close(ut3.to_dense(x, x_m, a, b), T.squeeze((k, k + 4)))
            self.assert_close(ut3.to_dense(x, x_m, *ut3.tangent_to_ut3_boundaries(v)), dense_tangent(v, m, np.ones_like(A), np.ones_like(B)).squeeze((k, k + 4)))
            w, w_m = ut3.tangent_squash_tails(v, m, A[0], B[:, 0])
            self.assertTrue(np.all(w_m.left_ranks[0] == 1) and np.all(w_m.right_ranks[-1] == 1))
            self.assert_close(dense_tangent(w, w_m, np.ones_like(A), np.ones_like(B)), T)
            w, w_m = ut3.tangent_squash_tails(v, m, 'open', B[:, 0])
            self.assert_close(dense_tangent(w, w_m, A, np.ones_like(B)), T)
            f, f_m = ut3.frame_squash_tails(v.frame, m, 'open', B[:, 0])
            self.assertEqual(f_m, w_m)
            self.assertTrue(np.all(ut3.frame_allclose(f, w.frame, w_m)))

    def test_a_sum_is_at_one_frame(self):
        """The frames are compared at the real slots, and there only."""
        u, m = random_tangent(self.rng, (2,), (3,))
        zeros = tuple(map(np.zeros_like, u.coordinates))
        real = ufv_masking.ufv_apply_frame_masks(tuple(map(np.ones_like, u.frame.supercores)), SHAPE, m.data)
        for k in range(4):
            for where, refused in ((real[k] != 0, True), (real[k] == 0, False)):
                cores = [np.array(S) for S in u.frame.supercores]
                cores[k][tuple(np.argwhere(where)[0])] += 1.0
                v = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, SHAPE), zeros)
                with self.subTest(store=k, refused=refused):
                    if refused:
                        with self.assertRaisesRegex(ValueError, 'tangent_add, the arguments u and v: .*different frames'):
                            ut3.tangent_add(u, v, m)
                        with safety.unsafe():
                            ut3.tangent_add(u, v, m)
                    else:
                        self.assertIs(ut3.tangent_add(u, v, m).frame, u.frame)
                        with self.assertRaisesRegex(ValueError, 'different frames'):
                            ut3.tangent_add(u, v, None)
        for call in (lambda: u + u, lambda: u - u, lambda: 1.0 + u):
            with self.assertRaisesRegex(TypeError, r'ut3\.tangent_add\(u, v, masks\)'):
                call()
        with self.assertRaisesRegex(TypeError, 'times a number'):
            u * np.ones(3)
        with self.assertRaisesRegex(ValueError, 'tangent_add: '):
            ut3.tangent_add(u, ut3.UT3TangentSupercores(u.frame, tuple(A[:, 0] for A in zeros)), m)      # another stack

    def test_gauged(self):
        """The same tensor, and the gauge conditions, on the real slots."""
        for C, K in (((), ()), ((2,), (3,))):
            with self.subTest(C=C, K=K):
                v, m = orthonormal_tangent(self.rng, C, K)
                g = ut3.gauged(v, m)
                ends = np.ones((1, W_FRAME['L'])), np.ones((W_FRAME['R'], 1))
                self.assert_close(dense_tangent(g, m, *ends), dense_tangent(v, m, *ends))
                self.assertIs(g.frame, v.frame)
                D, U, L, R = m.data
                for s in np.ndindex(*v.stack_shape):
                    c = s[len(K):]
                    for i, N_i in enumerate(v.shape):
                        at = (i,) + c
                        V, H = (S[(i,) + s] for S in g.coordinates)
                        d_core, l_core = v.frame.down_tucker_supercore[at][D[at], :N_i], v.frame.left_tt_supercore[at]
                        np.testing.assert_allclose(V[U[at]][:, :N_i] @ d_core.T, 0.0, atol=1e-9)
                        if i < v.d - 1:
                            a, n, b = L[at], D[at], R[(i + 1,) + c]
                            np.testing.assert_allclose(np.einsum('anb,anc->bc', l_core[np.ix_(a, n, L[(i + 1,) + c])], H[np.ix_(a, n, b)]), 0.0, atol=1e-9)

    def test_gauged_needs_an_orthonormal_frame(self):
        v, m = orthonormal_tangent(self.rng, (2,), (3,))
        D, U, L, R = m.data
        other = np.array(D)
        other[0, 0] = ~other[0, 0]
        w, w_m = random_tangent(self.rng)
        for tangent, masks in ((v, None), (v, ut3.UT3FrameMasks(other, U, L, R)), (w, w_m)):
            with self.assertRaisesRegex(ValueError, 'gauged requires an orthonormal frame'):
                ut3.gauged(tangent, masks)
            with safety.unsafe():
                ut3.gauged(tangent, masks)

    def test_refusals(self):
        v, m = random_tangent(self.rng, (2,), (3,))
        D, U, L, R = m.data
        with self.assertRaisesRegex(ValueError, 'tangent_to_dense: .*rL'):
            ut3.tangent_to_dense(v, ut3.UT3FrameMasks(D, U, R, L))                       # left and right exchanged
        with self.assertRaisesRegex(TypeError, 'got a UT3Masks'):
            ut3.tangent_to_dense(v, ut3.UT3Masks(D, L))
        with self.assertRaisesRegex(ValueError, 'UT3FrameSupercores: .*nD'):
            ut3.UT3FrameSupercores(v.frame.down_tucker_supercore[..., :-1, :], *v.frame.supercores[1:], SHAPE)
        with self.assertRaisesRegex(ValueError, 'UT3TangentSupercores: '):
            ut3.UT3TangentSupercores(v.frame, (v.coordinates[0][..., :-1], v.coordinates[1]))


class TestFramesAndPoints(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(8)
        self.a, self.b = self.rng.standard_normal(W_FRAME['L']), self.rng.standard_normal(W_FRAME['R'])
        self.ends = self.a[None], self.b[:, None]

    def assert_close(self, a, b):
        self.assertEqual(np.shape(a), np.shape(b))
        np.testing.assert_allclose(a, b, atol=1e-9 * (1.0 + np.abs(b).max()))

    def test_ragged_and_back(self):
        x = t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (2, 2, 3, 1), stack_shape=(2,))
        p = t3t.MANIFOLD.base_point(x)
        u = t3t.MANIFOLD.randn(p.frame, (3,), entrywise=True)
        g = t3t.T3Cotangent(p.frame, u.coordinates)
        v, m = ut3.from_t3tangent(u, N=8, rL=4)
        self.assert_close(ut3.tangent_to_dense(v, m), u.to_dense())
        q, q_m = ut3.from_t3basepoint(p)
        self.assert_close(ut3.to_dense(*ut3.base_point_to_ut3(q, q_m)), x.to_dense())
        f, f_m = ut3.from_t3frame(p.frame, N=8, rL=4)
        self.assertEqual(f_m, m)
        self.assertTrue(np.all(ut3.frame_allclose(f, v.frame, m)))
        self.assertIsInstance(ut3.from_t3cotangent(g)[0], ut3.UT3CotangentSupercores)
        with self.assertRaisesRegex(ValueError, 'rL'):
            ut3.from_t3tangent(u, rL=1)
        back = ut3.to_t3tangent(v, m)                                          # nested as K + C
        self.assertEqual((len(back), len(back[0])), (3, 2))
        self.assert_close([[w.to_dense() for w in row] for row in back], u.to_dense())
        self.assert_close([w.to_t3().to_dense() for w in ut3.to_t3basepoint(q, q_m)], x.to_dense())
        self.assertIsInstance(ut3.to_t3cotangent(*ut3.from_t3cotangent(g))[0][0], t3t.T3Cotangent)
        w, w_m = random_tangent(self.rng)                                      # gaps, and two bases of different ranks
        self.assert_close(ut3.to_t3tangent(w, w_m).to_dense(), dense_tangent(w, w_m, np.ones((1, 5)), np.ones((6, 1)))[0, ..., 0])
        self.assertEqual(ut3.to_t3frame(w.frame, w_m).up_ranks, tuple(w_m.up_ranks))

    def test_a_point(self):
        for C in STACKS:
            x, x_m = random_t3(self.rng, stack=C)
            p, m = ut3.orthogonal_representations(x, x_m)
            junk = lambda A, like: np.where(like != 0, A, JUNK)
            frame, centers = (ut3.frame_apply_masks(p.frame, m), p.centers)
            real = ut3.tangent_apply_masks(ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*map(np.ones_like, frame.supercores), SHAPE), tuple(map(np.ones_like, centers))), m)
            p = ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*map(junk, frame.supercores, real.frame.supercores), SHAPE), tuple(map(junk, centers, real.coordinates)))
            y, y_m = ut3.base_point_to_ut3(p, m)
            self.assert_close(dense(y, y_m, self.a, self.b[:x.r]), dense(x, x_m, self.a, self.b[:x.r]))
            self.assertTrue(np.all(ut3.base_point_is_consistent(p, m)) and np.all(ut3.frame_is_orthogonal(p.frame, m)))
            self.assertFalse(np.any(ut3.frame_is_orthogonal(p.frame, None)))
            q = ut3.UT3BasePointSupercores(p.frame, (1.5 * p.centers[0], p.centers[1]))
            np.testing.assert_allclose(ut3.base_point_consistency_residual(q, m), 0.5 * np.sqrt(sum(norms(dense(x, x_m, a, b)) ** 2 for a in np.eye(x.r) for b in np.eye(x.r))))
            for scale in (1e-10, 1e10):                                                     # the verdict is relative
                small = lambda w, s=scale: ut3.UT3BasePointSupercores(w.frame, tuple(s * c for c in w.centers))
                self.assertTrue(np.all(ut3.base_point_is_consistent(small(p), m)) and not np.any(ut3.base_point_is_consistent(small(q), m)))
                self.assertTrue(np.all(ut3.base_point_is_consistent(small(q), m, atol=1e20)))
            self.assertFalse(np.any(ut3.base_point_allclose(p, q, m)))
            self.assertTrue(np.all(ut3.base_point_allclose(p, ut3.UT3BasePointSupercores(frame, centers), m)))       # junk is not compared
            y, y_m = ut3.base_point_to_ut3(*ut3.base_point_squash_tails(p, m, self.a, self.b[:x.r]))
            self.assertTrue(np.all(y_m.tt_ranks[[0, -1]] == 1))
            self.assert_close(dense(y, y_m), dense(x, x_m, self.a, self.b[:x.r]))

    def test_the_point_of_a_truncation(self):
        x, x_m = random_t3(self.rng, stack=(2,))
        y, y_m, *ss = ut3.t3svd(x, x_m, max_tucker_ranks=2, max_tt_ranks=2)
        p, m, *ss_p = ut3.t3svd_orthogonal_representations(x, x_m, max_tucker_ranks=2, max_tt_ranks=2)
        self.assert_close(ut3.to_dense(*ut3.base_point_to_ut3(p, m)), dense(y, y_m))
        for a, b in zip(ss, ss_p):
            np.testing.assert_array_equal(a, b)
        f, m = ut3.random_orthogonal_frame(SHAPE, (2, 2, 2), (1, 2, 2, 1), (3,))
        self.assertTrue(np.all(ut3.frame_is_orthogonal(f, m)))
        self.assertEqual((f.stack_shape, m.down_ranks[:, 0].tolist()), ((3,), [2, 2, 2]))

    def test_frames_compared_at_the_slots_in_use(self):
        v, m = random_tangent(self.rng, (2,))
        f, clean = v.frame, ut3.frame_apply_masks(v.frame, m)
        self.assertTrue(np.all(ut3.frame_allclose(f, clean, m)))
        self.assertFalse(np.any(ut3.frame_allclose(f, clean, None)))
        self.assertLess(max(np.abs(A).max() for A in clean.supercores), 100.0)
        L = np.array(clean.left_tt_supercore)
        L[1, 1] *= 1.01                                                                    # one element of the stack
        self.assertEqual(ut3.frame_allclose(f, ut3.UT3FrameSupercores(*clean.supercores[:2], L, clean.right_tt_supercore, SHAPE), m).tolist(), [True, False])

    def test_ranks_as_the_ragged_frame(self):
        minimal = ut3.orthogonal_representations(*ut3.rank_adjustment_sweep(*ut3.t3svd(*random_t3(self.rng, stack=(3,), legs=(1, 1)))[:2]))
        for frame, m in ((minimal[0].frame, minimal[1]), *((v.frame, m) for v, m in (random_tangent(self.rng, (4,)) for _ in range(3)))):
            tucker, tt = ut3.frame_minimal_ranks(frame, m)
            dims, has = ut3.tangent_space_dimension(frame, m), ut3.frame_has_minimal_ranks(frame, m)
            for c, f in enumerate(ut3.to_t3frame(frame, m)):
                self.assertEqual((tuple(tucker[:, c]), tuple(tt[:, c])), f.minimal_ranks())
                self.assertEqual((dims[c], has[c]), (f.tangent_space_dimension(), f.has_minimal_ranks()))
        self.assertTrue(np.all(ut3.frame_has_minimal_ranks(minimal[0].frame, minimal[1])))


class TestMetric(unittest.TestCase):
    """At an orthonormal frame, against the tensors with their boundary legs open."""

    def setUp(self):
        self.rng = np.random.default_rng(9)
        self.v, self.m = orthonormal_tangent(self.rng, (2,), (3,))
        self.u = self.another()
        self.T_u, self.T_v = (self.tensor(w) for w in (self.u, self.v))

    def another(self):
        return ut3.UT3TangentSupercores(self.v.frame, tuple(self.rng.standard_normal(A.shape) for A in self.v.coordinates))

    def tensor(self, v):
        return dense_tangent(v, self.m, np.eye(W_FRAME['L']), np.eye(W_FRAME['R'])).reshape(v.stack_shape + (-1,))

    def test_gauge(self):
        g = ut3.gauged(self.v, self.m)
        self.assertTrue(np.all(ut3.is_gauged(g, self.m)) and not np.any(ut3.is_gauged(self.v, self.m)))
        self.assertTrue(np.all(ut3.gauge_residual(self.v, self.m) > 1e-3))

    def test_dots_and_norms(self):
        u, v, m = self.u, self.v, self.m
        g, h = ut3.gauged(u, m), ut3.gauged(v, m)
        inner = (self.T_u * self.T_v).sum(axis=-1)
        np.testing.assert_allclose(ut3.tangent_coordinate_dot(g, h, m), inner, atol=1e-8)
        np.testing.assert_allclose(ut3.tangent_coordinate_norm(g, m), np.linalg.norm(self.T_u, axis=-1))
        np.testing.assert_allclose(np.linalg.norm(self.tensor(ut3.normalized(v, m)), axis=-1), 1.0)
        c = ut3.UT3CotangentSupercores(v.frame, g.coordinates)                             # the covector <u, .>
        np.testing.assert_allclose(ut3.tangent_pair(c, v, m), inner, atol=1e-8)
        np.testing.assert_allclose(ut3.cotangent_coordinate_dot(c, h, m), inner, atol=1e-8)

    def test_closeness(self):
        u, v, m = self.u, self.v, self.m
        g = ut3.gauged(v, m)
        self.assertTrue(np.all(ut3.tangent_allclose(v, g, m)) and not np.any(ut3.tangent_allclose(v, 1.01 * g, m)))
        self.assertTrue(np.all(ut3.tangent_allclose(v, 1.01 * g, m, rtol=0.02)))
        c, d = (ut3.UT3CotangentSupercores(v.frame, w.coordinates) for w in (v, ut3.gauged(v, m)))
        along = np.einsum('dkcuD,dcDo->dkcuo', self.rng.standard_normal((3, 3, 2, W_FRAME['U'], W_FRAME['D'])), ut3.frame_apply_masks(v.frame, m).down_tucker_supercore)
        e = ut3.UT3CotangentSupercores(v.frame, (c.coordinates[0] + along, c.coordinates[1]))      # no gauged vector sees the difference
        self.assertTrue(np.all(ut3.cotangent_allclose(c, e, m)))
        self.assertFalse(np.any(ut3.cotangent_allclose(c, 1.01 * c, m)))
        np.testing.assert_allclose(ut3.tangent_pair(c, u, m), ut3.tangent_pair(e, u, m), atol=1e-8)

    def test_what_needs_an_orthonormal_frame_or_one_frame(self):
        w, m = random_tangent(self.rng, (2,), (3,))
        c = ut3.UT3CotangentSupercores(w.frame, w.coordinates)
        for call in (lambda: ut3.normalized(w, m), lambda: ut3.tangent_allclose(w, w, m), lambda: ut3.tangent_pair(c, w, m), lambda: ut3.cotangent_allclose(c, c, m)):
            with self.assertRaisesRegex(ValueError, 'requires an orthonormal frame'):
                call()
        moved = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*(1.1 * A for A in w.frame.supercores), SHAPE), w.coordinates)
        for call in (lambda: ut3.tangent_coordinate_dot(w, moved, m), lambda: ut3.cotangent_coordinate_dot(c, moved, m)):
            with self.assertRaisesRegex(ValueError, 'different frames'):
                call()

    def test_units(self):
        v, m = random_tangent(self.rng, (), (3,))
        for tt, i, shape in ((False, 1, (W_FRAME['U'], 7)), (True, 2, (W_FRAME['L'], W_FRAME['D'], W_FRAME['R']))):
            in_use = refused = 0
            for within in np.ndindex(*shape):
                try:
                    e = ut3.tangent_unit(v.frame, (tt, i, within), m)
                except ValueError as error:
                    self.assertRegex(str(error), 'tangent_unit: .*padding')
                    refused += 1
                    continue
                in_use += 1
                np.testing.assert_allclose(ut3.tangent_coordinate_dot(e, v.sum_tangents(), m), v.coordinates[tt][i][(slice(None),) + within].sum(axis=0))
            self.assertTrue(in_use > 0 and refused > 0)


class TestCorewiseVectors(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.x, self.m = random_t3(self.rng, stack=(2,))
        self.u, self.v = (random_vector(self.rng, self.x, self.m, (3,)) for _ in range(2))

    def test_the_vector_space(self):
        w = 2.0 * self.u - self.v / 4.0 + (-self.u)
        for a, b, c in zip(w.coordinates, self.u.coordinates, self.v.coordinates):
            np.testing.assert_allclose(a, b - 0.25 * c)
        self.assertTrue(all(np.all(A == 0) for A in ut3.UT3CorewiseTangentSupercores.zeros(self.x, (3,)).coordinates))
        self.assertEqual(ut3.UT3CorewiseTangentSupercores.zeros(self.x, (3,)).stack_shape, (3, 2))

    def test_the_metric(self):
        """The dot of the real entries, element by element of the stack."""
        real = ut3.apply_masks(ut3.UT3Supercores(*map(np.ones_like, self.x.supercores), self.x.shape), self.m).supercores
        expected = sum((a * b * r[:, None]).sum(axis=(0,) + tuple(range(3, a.ndim))) for a, b, r in zip(self.u.coordinates, self.v.coordinates, real))
        np.testing.assert_allclose(ut3.coordinate_dot(self.u, self.v, self.m), expected, rtol=1e-10)
        np.testing.assert_allclose(ut3.coordinate_norm(self.u, self.m) ** 2, ut3.coordinate_dot(self.u, self.u, self.m))
        real_modes = ut3.apply_masks(ut3.UT3Supercores(*map(np.ones_like, self.x.supercores), self.x.shape), None).supercores
        everything = sum((a * b * r[:, None]).sum(axis=(0,) + tuple(range(3, a.ndim))) for a, b, r in zip(self.u.coordinates, self.v.coordinates, real_modes))
        np.testing.assert_allclose(ut3.coordinate_dot(self.u, self.v, None), everything, rtol=1e-10)

    def test_apply_masks(self):
        """Zeros exactly at the slots that are not real, for a stack K at a stack of points of different ranks, and the real entries untouched."""
        v = self.v
        out = ut3.corewise_apply_masks(v, self.m)
        self.assertIsInstance(out, ut3.UT3CorewiseTangentSupercores)
        mn, mr = self.m.data
        for i, N in enumerate(self.x.shape):
            for k in range(3):
                for c in range(2):
                    modes = np.arange(self.x.N) < N
                    for A, B, legs in ((out.coordinates[0], v.coordinates[0], (mn[i, c], modes)), (out.coordinates[1], v.coordinates[1], (mr[i, c], mn[i, c], mr[i + 1, c]))):
                        used = np.zeros(A[i, k, c].shape, dtype=bool)
                        used[np.ix_(*legs)] = True
                        self.assertFalse(np.array_equal(A[i, k, c], B[i, k, c]))                 # there was junk
                        np.testing.assert_array_equal(A[i, k, c], np.where(used, B[i, k, c], 0.0))
        dB, dG = ut3.corewise_apply_masks(v, None).coordinates                                   # None: the ranks fill the widths; the modes do not
        np.testing.assert_array_equal(dG, v.coordinates[1])
        for i, N in enumerate(self.x.shape):
            np.testing.assert_array_equal(dB[i, ..., :N], v.coordinates[0][i, ..., :N])
            self.assertTrue(np.all(dB[i, ..., N:] == 0.0))
        with self.assertRaisesRegex(TypeError, 'UT3CorewiseTangentSupercores'):
            ut3.corewise_apply_masks(ut3.UT3CorewiseCotangentSupercores(v.coordinates, v.shape), self.m)
        with self.assertRaises(ValueError):
            ut3.corewise_apply_masks(v, self.m.widened(self.x.n + 1, self.x.r))

    def test_from_a_ragged_vector(self):
        a = t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
        v = t3t.COREWISE.randn(a)
        x, m = ut3.from_t3(a, n=4, r=3)
        w = ut3.from_t3corewisetangent(v, x, m)
        np.testing.assert_allclose(ut3.coordinate_norm(w, m), v.coordinate_norm())
        np.testing.assert_allclose(ut3.to_dense(*ut3.pushforward(x, w, m), *ut3.pushforward_boundaries(x, w)), a.pushforward_fixed_environment(v).to_dense(), atol=1e-10)

    def test_refusals(self):
        g = ut3.UT3CorewiseCotangentSupercores(self.u.coordinates, self.x.shape)
        with self.assertRaisesRegex(TypeError, 'two of one class'):
            self.u + g
        with self.assertRaisesRegex(TypeError, 'UT3CorewiseTangentSupercores'):
            ut3.pushforward(self.x, g, self.m)
        with self.assertRaisesRegex(TypeError, 'UT3CorewiseTangentSupercores'):
            ut3.pair(g, g, self.m)
        with self.assertRaisesRegex(ValueError, 'different layouts'):
            self.u + ut3.UT3CorewiseTangentSupercores.zeros(self.x)
        with self.assertRaises(TypeError):
            self.u * self.v
        with self.assertRaisesRegex(TypeError, 'PackedVectors'):
            ut3.apply(self.x, [np.ones(N) for N in SHAPE], self.m)
        with self.assertRaisesRegex(TypeError, "'masks'"):
            ut3.apply(self.x, ut3.PackedVectors.pack([np.ones(N) for N in SHAPE], N=self.x.N))
        with self.assertRaisesRegex(TypeError, 'open right leg'):
            ut3.probe(self.x, ut3.PackedVectors.pack([np.ones(N) for N in SHAPE], N=self.x.N), self.m, incoming_right='open')


def with_gaps(rng, x, masks, n=6, r=7):
    """The same T3 at larger widths, the slots of every edge in another order, and junk at those that are not real."""
    x, masks = x.widened(n=n, r=r), masks.widened(n=n, r=r)
    B, G, mn, mr = (np.array(A) for A in (*x.supercores, *masks.data))
    k = len(x.stack_shape)
    for i in range(x.d):
        p = rng.permutation(n)
        B[i], G[i], mn[i] = B[i].take(p, axis=k), G[i].take(p, axis=k + 1), mn[i][..., p]
    for i in range(x.d + 1):
        p = rng.permutation(r)
        mr[i] = mr[i][..., p]
        if i > 0:
            G[i - 1] = G[i - 1].take(p, axis=k + 2)
        if i < x.d:
            G[i] = G[i].take(p, axis=k)
    masks = ut3.UT3Masks(mn, mr)
    used = ut3.apply_masks(ut3.UT3Supercores(np.ones_like(B), np.ones_like(G), x.shape), masks).supercores
    return ut3.UT3Supercores(*(np.where(u != 0, A, JUNK) for A, u in zip((B, G), used)), x.shape), masks


class TestPropertiesKept(unittest.TestCase):
    """What a signature says of its result if the argument has a property, on arguments that have it."""

    def setUp(self):
        np.random.seed(5)
        self.rng = np.random.default_rng(14)

    def orthogonal(self, side, stack=(2,)):
        """Of minimal ranks and orthogonal, its slots in any order."""
        x, m, _, _ = ut3.t3svd(*random_t3(self.rng, stack=stack, legs=(2, 1)))
        x, m = ut3.rank_adjustment_sweep(x, m)                                             # right-orthogonal
        if side == 'left':
            x, m = ut3.rank_adjustment_sweep(x, m, 'left_to_right')
        x, m = with_gaps(self.rng, x, m)
        self.assertTrue(np.all(getattr(ut3, 'is_%s_orthogonal' % side)(x, m)) and np.all(ut3.has_minimal_ranks(x, m)))
        return x, m

    def test_minimal_ranks(self):
        x, m = self.orthogonal('left')
        p, p_m = ut3.MANIFOLD.base_point(x, m)
        v, w = ut3.MANIFOLD.randn(p.frame, p_m, (3,)), ut3.COREWISE.randn(x, m, (3,))
        results = [step(x, m) for step in (ut3.down_orthogonalize_tucker_cores, ut3.up_orthogonalize_tt_cores, ut3.left_orthogonalize_tt_cores,
                                           ut3.right_orthogonalize_tt_cores, ut3.COREWISE.base_point)]
        results += [ut3.base_point_to_ut3(p, p_m), ut3.MANIFOLD.retract(p, 0.1 * v, p_m), ut3.COREWISE.retract(x, w, m), ut3.ones(SHAPE), (x.reverse(), m.reverse()),
                    (x.widened(n=9), m.widened(n=9))]
        for k, (y, y_m) in enumerate(results):
            with self.subTest(result=k):
                self.assertTrue(np.all(ut3.has_minimal_ranks(y, y_m)))
        self.assertTrue(np.all(ut3.frame_has_minimal_ranks(p.frame, p_m)))
        tied, t_m = ut3.t3svd(*ut3.randn((5, 5, 6), (2, 2, 2), (1, 2, 2, 1)))[:2]
        geom = ut3.shared(ut3.MANIFOLD, (0, 0, 1))
        q, q_m = geom.base_point(tied, t_m)
        self.assertTrue(ut3.has_minimal_ranks(*geom.retract(q, 0.1 * geom.randn(q, q_m), q_m), sharing=(0, 0, 1)))
        a = t3t.TuckerTensorTrain.randn(SHAPE, (4, 5, 4), (1, 4, 4, 1)).t3svd()[0]
        self.assertEqual(bool(ut3.has_minimal_ranks(*ut3.from_t3(a))), a.has_minimal_ranks())

    def test_orthogonality(self):
        for side, kept in (('left', ut3.is_left_orthogonal), ('right', ut3.is_right_orthogonal)):
            other = ut3.is_right_orthogonal if side == 'left' else ut3.is_left_orthogonal
            x, m = self.orthogonal(side)
            wide, wide_m = x.widened(n=9, r=8), m.widened(n=9, r=8)
            for y, y_m in ((ut3.apply_masks(x, m), m), (wide, wide_m), (wide.narrowed(n=6, r=7), wide_m.narrowed(n=6, r=7)), (x.segment(1), m.segment(1)),
                           (x.segment(0, 2), m.segment(0, 2))):
                self.assertTrue(np.all(kept(y, y_m)))
            self.assertTrue(np.all(other(x.reverse(), m.reverse())))
            if side == 'left':                                                             # a number goes to the last core
                for y in (2.0 * x, x / 3.0, -x, np.array([2.0, 5.0]) * x):
                    self.assertTrue(np.all(kept(y, m)))

    def test_frames_and_vectors(self):
        v, m = orthonormal_tangent(self.rng, (2,), (3,))
        for w, w_m in ((v.reverse(), m.reverse()), (v.segment(1), m.segment(1))):
            self.assertTrue(np.all(ut3.frame_is_orthogonal(w.frame, w_m)))
            self.assertEqual((type(w), w.tangent_stack_shape), (type(v), (3,)))
        g = ut3.gauged(v, m)
        for w in (ut3.normalized(g, m), 2.0 * g, ut3.tangent_add(g, -3.0 * g, m), g.sum_tangents()):
            self.assertTrue(np.all(ut3.is_gauged(w, m)))
        p, p_m = ut3.MANIFOLD.base_point(*random_t3(self.rng, stack=(2,)))
        self.assertTrue(np.all(ut3.is_gauged(p.as_tangent(), p_m)) and np.all(ut3.frame_is_orthogonal(p.reverse().frame, p_m.reverse())))


class TestRefusals(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.x, self.m = random_t3(self.rng)

    def test_masks_left_out(self):
        """Every function that reads masks requires them."""
        found = 0
        for name in ut3.__all__:
            function = getattr(ut3, name)
            if inspect.isfunction(function):
                for p in inspect.signature(function).parameters.values():
                    if p.name in ('masks', 'x_masks', 'y_masks'):
                        found += 1
                        self.assertIs(p.default, inspect.Parameter.empty, name)
        self.assertGreater(found, 35)
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'masks'"):
            ut3.norm(self.x)

    def test_what_a_message_names_exists(self):
        """``==`` names the functions that compare two of the class; an index as a tuple and a file of a ragged T3 name the way out."""
        p, fm = ut3.orthogonal_representations(self.x, self.m)
        v = p.as_tangent()
        c = ut3.UT3CorewiseTangentSupercores(self.x.supercores, self.x.shape)
        for a in (self.x, p.frame, p, v, ut3.UT3CotangentSupercores(p.frame, v.coordinates), c, ut3.UT3CorewiseCotangentSupercores(c.coordinates, c.shape)):
            self.assertTrue(a == a)
            with self.subTest(type(a).__name__), self.assertRaisesRegex(TypeError, 'does not define ==') as caught:
                a == a.copy()
            names = re.findall(r'ut3\.([\w.]+)\(', str(caught.exception))
            self.assertTrue(names)
            for name in names:
                self.assertTrue(callable(operator.attrgetter(name)(ut3)), name)
        with self.assertRaisesRegex(TypeError, r'np\.stack\(index\)'):
            ut3.entries(self.x, (np.zeros(3, int),) * 3, self.m)
        with tempfile.TemporaryDirectory() as folder:
            file = os.path.join(folder, 'x.npz')
            t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)).save(file)
            with self.assertRaisesRegex(ValueError, r'TuckerTensorTrain\.load, then convert it with from_t3'):
                ut3.load(file)

    def test_printed_masks(self):
        a, b = (t3t.TuckerTensorTrain.randn(SHAPE, *ranks) for ranks in (((2, 3, 2), (1, 2, 2, 1)), ((2, 1, 2), (1, 2, 1, 1))))
        (x, m), (y, k) = (ut3.from_t3(c, n=3, r=2) for c in (a, b))
        self.assertEqual(repr(m), 'UT3Masks(tucker_ranks=[2 3 2], tt_ranks=[1 2 2 1], n=3, r=2, stack_shape=())')
        self.assertEqual(repr(ut3.UT3Masks.stack((m, k))), 'UT3Masks(tucker_ranks=[2 1-3 2], tt_ranks=[1 2 1-2 1], n=3, r=2, stack_shape=(2,))')
        self.assertEqual(repr(ut3.orthogonal_representations(x, m)[1]),
                         'UT3FrameMasks(down_ranks=[2 3 2], up_ranks=[2 3 2], left_ranks=[1 2 2 1], right_ranks=[1 2 2 1], nD=3, nU=3, rL=2, rR=2, stack_shape=())')

    def test_masks_check_themselves(self):
        """At once, and not at the first function that they are given to."""
        mn, mr = self.m.data
        ranks = np.array([2, 3, 2]), np.array([1, 2, 2, 1])
        for wrong in (ranks, (mn.astype(int), mr), (0.5 * mn, mr), (mn, mr[:-1]), (mr, mn), (np.stack([mn, mn], axis=1), mr), (None, None)):
            with self.assertRaisesRegex((TypeError, ValueError), 'UT3Masks: '):
                ut3.UT3Masks(*wrong)
        v, m = random_tangent(self.rng)
        D, U, L, R = m.data
        for wrong in ((D, U, L, R[:-1]), (D.astype(int), U, L, R), (L, U, D, R), (D, np.stack([U, U], axis=1), L, R), (None,) * 4):
            with self.assertRaisesRegex((TypeError, ValueError), 'UT3FrameMasks: '):
                ut3.UT3FrameMasks(*wrong)

    def test_joins_and_stacks_take_one_class_and_layout(self):
        """A bundled object among them would lose its masks."""
        import t3toolbox.uniform_tangent_vectors as bundled_frames
        a = t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
        bundled = t3t.UniformTuckerTensorTrain.from_t3(a)
        frame = bundled_frames.ut3_orthogonal_representations(bundled).frame
        v, v_m = random_tangent(self.rng, (), (3,))
        w, w_m = random_tangent(self.rng, (), (2,))
        for cls, good, bad in ((ut3.UT3Supercores, self.x, bundled), (ut3.UT3Supercores, self.x, a), (ut3.UT3Masks, self.m, self.x), (ut3.UT3FrameSupercores, v.frame, frame),
                               (ut3.UT3FrameMasks, v_m, self.m), (ut3.UT3TangentSupercores, v, v.frame)):
            for join in (cls.concatenate, cls.stack):
                for pieces in ((good, bad), (bad, bad), (None, good)):
                    with self.assertRaisesRegex(TypeError, r'%s\.(concatenate|stack) takes %s' % (cls.__name__, cls.__name__)):
                        join(pieces)
                with self.assertRaisesRegex(ValueError, 'at least one'):
                    join(())
        stacked, s_m = random_t3(self.rng, stack=(2,))
        for join, pieces in ((ut3.UT3Supercores.stack, (self.x, stacked)), (ut3.UT3Masks.stack, (self.m, s_m)), (ut3.UT3Masks.stack, (self.m, self.m.widened(n=9))),
                             (ut3.UT3FrameMasks.stack, (v_m, v_m.reverse())), (ut3.UT3TangentSupercores.stack, (v, w)), (ut3.UT3FrameSupercores.stack, (v.frame, v.reverse().frame))):
            with self.assertRaisesRegex(ValueError, 'stack: the elements must have one'):
                join(pieces)

    def test_stack_tangents_looks_at_the_masks(self):
        v, m = random_tangent(self.rng)
        for masks in (self.m, m.reverse(), ut3.UT3FrameMasks.stack((m, m)), m.segment(0, 2)):
            with self.assertRaisesRegex((TypeError, ValueError), 'stack_tangents'):
                ut3.stack_tangents((v, v), masks)
        with self.assertRaisesRegex(ValueError, 'stack_tangents'):
            ut3.stack_tangents((), m)

    def test_corewise_equal_of_what_does_not_fit(self):
        stacked, s_m = random_t3(self.rng, stack=(2,))
        with self.assertRaisesRegex(ValueError, 'corewise_equal'):
            ut3.corewise_equal(stacked, stacked, self.m, self.m)
        with self.assertRaisesRegex(TypeError, 'corewise_equal'):
            ut3.corewise_equal(self.x, ut3.to_t3(self.x, self.m), self.m, None)
        for y, y_m in ((stacked, s_m), (self.x.reverse(), self.m.reverse()), (self.x.segment(0, 2), self.m.segment(0, 2)), (self.x.widened(n=9), self.m.widened(n=9))):
            self.assertFalse(ut3.corewise_equal(self.x, y, self.m, y_m))

    def test_numbers_that_are_not_what_is_asked_for(self):
        for call in (lambda: self.x.narrowed(n=2.7), lambda: ut3.randn(SHAPE, (2.7, 2, 2), (1, 2, 2, 1)), lambda: ut3.zeros(SHAPE, (2, 2, 2), (1, 1.5, 1, 1))):
            with self.assertRaisesRegex((TypeError, ValueError), 'integer|int dtype'):
                call()
        with self.assertRaisesRegex(ValueError, 'at least 0'):
            ut3.randn(SHAPE, (2, -1, 2), (1, 2, 2, 1))
        for call in (lambda: self.x / 'a', lambda: self.x / self.x, lambda: ut3.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1), 3), lambda: ut3.zeros(SHAPE, stack_shape=None)):
            with self.assertRaisesRegex((TypeError, ValueError), 'truediv|randn|zeros'):
                call()

    def test_a_refusal_names_the_function_and_the_way_out(self):
        a = t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
        ww = ut3.PackedVectors.pack([np.ones(N) for N in SHAPE], N=self.x.N)
        for call, words in ((lambda: ut3.apply(a, ww, None), 'apply: x must be a UT3Supercores'), (lambda: ut3.tangent_apply(self.x, ww, None), 'tangent_apply: v must be'),
                            (lambda: ut3.tangent_apply_transpose(a, ww, 1.0, None), 'tangent_apply_transpose: frame must be'),
                            (lambda: ut3.UT3TangentSupercores.zeros(self.x), 'UT3TangentSupercores.zeros: frame must be'),
                            (lambda: ut3.UT3CorewiseTangentSupercores.zeros(a), 'UT3CorewiseTangentSupercores.zeros: x must be'),
                            (lambda: self.x.unscale_modes([np.ones(N) for N in SHAPE]), r'PackedVectors.pack\(scales'),
                            (lambda: self.m.direct_sum(self.x), 'UT3Masks.direct_sum: other must be')):
            with self.assertRaisesRegex(TypeError, words):
                call()
        scales = [np.ones(N) for N in SHAPE]
        np.testing.assert_allclose(self.x.unscale_modes(ut3.PackedVectors.pack(scales, N=self.x.N)).tt_supercore, self.x.tt_supercore)

    def test_masks_of_something_else(self):
        for masks in (self.m.widened(n=7), self.m.segment(0, 2)):
            with self.assertRaisesRegex(ValueError, 'norm: '):
                ut3.norm(self.x, masks)

    def test_operands_that_do_not_go_together(self):
        y, y_m = random_t3(self.rng, shape=(4, 5, 5))
        for call in (lambda: ut3.inner(self.x, y, self.m, y_m), lambda: self.x.direct_sum(y)):
            with self.assertRaisesRegex(ValueError, r'N\[2\]'):
                call()
        with self.assertRaisesRegex(TypeError, 'UT3Supercores'):
            ut3.norm(ut3.to_t3(self.x, self.m), self.m)
        with self.assertRaisesRegex(TypeError, 'direct_sum'):
            self.x + self.x
        with self.assertRaisesRegex(TypeError, 'elementwise_product'):
            self.x * self.x

    def test_slots_that_do_not_fit(self):
        a, b = self.m.segment(0, 2), self.m.segment(2, 3)
        other = np.array(b.tt_edge_mask)
        other[0] = ~other[0]
        with self.assertRaisesRegex(ValueError, 'at bond 2'):
            ut3.UT3Masks.concatenate([a, ut3.UT3Masks(b.tucker_edge_mask, other)])
        legs = np.array(self.m.tt_edge_mask)
        legs[0] = ~legs[0]
        with self.assertRaisesRegex(ValueError, 'ut3.inner'):
            ut3.inner(self.x, self.x, self.m, ut3.UT3Masks(self.m.tucker_edge_mask, legs), 'open')

    def test_narrowed(self):
        x, m = self.x.widened(n=9, r=9), self.m.widened(n=9, r=9)
        np.testing.assert_allclose(dense(x.narrowed(n=4, r=5), m.narrowed(n=4, r=5)), dense(self.x, self.m), atol=1e-10)
        with self.assertRaisesRegex(ValueError, 'drops real slots'):
            m.narrowed(r=1)
        with self.assertRaisesRegex(ValueError, 'narrowed'):
            m.narrowed(n=10)
        with self.assertRaisesRegex(ValueError, 'narrowed'):
            x.narrowed(n=10)

    def test_numerical_preconditions(self):
        with self.assertRaisesRegex(ValueError, 'right-orthogonal'):
            ut3.t3svd(self.x, self.m, assume_orthogonal=True)
        with safety.unsafe():
            ut3.t3svd(self.x, self.m, assume_orthogonal=True)
        x, m = ut3.randn((5, 5, 6), (2, 2, 3), (1, 2, 3, 1))
        with self.assertRaisesRegex(ValueError, 't3svd requires x tied'):
            ut3.t3svd(x, m, sharing=(0, 0, 1))
        B = np.array(x.tucker_supercore)
        B[1] = B[0]
        tied = ut3.UT3Supercores(B, x.tt_supercore, x.shape)
        y, y_m, _, _ = ut3.t3svd(tied, m, sharing=(0, 0, 1))
        self.assertTrue(ut3.has_shared_tucker_factors(y, y_m, (0, 0, 1)))


@unittest.skipUnless(common.jax_available, 'needs jax')
class TestJax(unittest.TestCase):

    def test_jit(self):
        """The supercores are traced; the shape is static, and the masks are closed over."""
        import jax
        x, m = random_t3(np.random.default_rng(2), stack=(2,))
        xj = x.to_jax()
        self.assertTrue(xj.contains_jax and not x.contains_jax)
        for f in (lambda z: ut3.norm(z, m), lambda z: ut3.to_dense(2.0 * z.direct_sum(z), m.direct_sum(m)), lambda z: ut3.norm(*ut3.t3svd(z, m, max_tt_ranks=2)[:2])):
            np.testing.assert_allclose(jax.jit(f)(xj), f(x), rtol=1e-3)
        self.assertIsInstance(jax.jit(lambda z: z.reverse())(xj), ut3.UT3Supercores)
        v = random_vector(np.random.default_rng(5), x, m)
        ww = ut3.PackedVectors.pack([np.ones((2, N)) for N in SHAPE], N=x.N)
        value = lambda z, w: ut3.pair(ut3.apply_corewise_transpose(z, ww, ut3.apply(z, ww, m), m), w, m)
        np.testing.assert_allclose(jax.jit(value)(xj, v.to_jax()), value(x, v), rtol=1e-3)

    def test_jit_of_a_tangent(self):
        import jax
        v, m = random_tangent(np.random.default_rng(7), (2,), (3,))
        v = jax.tree_util.tree_map(lambda A: A / JUNK, v)                    # smaller numbers for single precision
        f = lambda w: ut3.tangent_to_dense(w, m)
        vj = jax.tree_util.tree_map(common.to_jax, v)
        self.assertTrue(vj.contains_jax and not v.contains_jax)
        np.testing.assert_allclose(jax.jit(f)(vj), f(v), atol=1e-3 * np.abs(f(v)).max())
        x, x_m = ut3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
        p = jax.jit(lambda z: ut3.orthogonal_representations(z, x_m)[0])(x.to_jax())         # a point crosses the boundary of a jit
        self.assertIsInstance(p, ut3.UT3BasePointSupercores)
        _, p_m = ut3.orthogonal_representations(x, x_m)
        slots = tuple(A.at[1:].set(0.0) for A in p.centers)
        T = ut3.tangent_to_dense(ut3.UT3TangentSupercores(p.frame, slots), p_m) / 2.0
        np.testing.assert_allclose(T, ut3.to_dense(x, x_m), atol=1e-3)


if __name__ == '__main__':
    unittest.main()
