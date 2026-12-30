'''The core space: its vectors and covectors (``t3toolbox.corewise_vectors``), the tensor classes' ``pushforward`` and
corewise transposes, and the corewise geometry (``COREWISE``, ``shared(COREWISE, s)``), on both layers.

The expected values are dense and written here: a T3 with one core replaced, contracted by ``np.einsum`` with its legs
open; the samples taken from the dense tensor by ``np.einsum``; core-space arithmetic as plain array arithmetic. Mode
sizes and ranks differ from each other, the boundary legs are wider than 1, ``d`` is 1, 2 and 4, and the uniform points
are padded wider than their ranks with junk in the padding.
'''
import itertools
import unittest

import numpy as np

from _uniform_legs import at_slots

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.safety as safety
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
from t3toolbox.backend.sampling.packing import pack_index

C = t3m.COREWISE
STRUCTS = {                                     # (shape, tucker_ranks, tt_ranks): boundary legs 2 and 3
    1: ((5,), (3,), (2, 3)),
    2: ((5, 7), (3, 4), (2, 4, 3)),
    4: ((4, 6, 5, 7), (3, 2, 4, 5), (2, 3, 4, 2, 3)),
}
PAD = {1: dict(N=8, n=6, r=5), 2: dict(N=9, n=6, r=6), 4: dict(N=9, n=7, r=6)}


# ------------------------------------------------------------------ the dense ground truth
def dense_open(B, G):
    '''The dense tensor of cores ``(B, G)`` (one element, no stack) with both boundary legs open: (r0,) + shape + (rd,).'''
    T = np.einsum('anb,nN->aNb', G[0], B[0])
    for Bi, Gi in zip(B[1:], G[1:]):
        T = np.einsum('...a,anb,nN->...Nb', T, Gi, Bi)
    return T


def dense_switched_sum(B, G, dB, dG):
    '''Σ over the 2d cores of the tensor with that core replaced by its direction (legs open): the derivative.'''
    out = 0.0
    for i in range(len(B)):
        out = out + dense_open(B[:i] + (dB[i],) + B[i + 1:], G)
        out = out + dense_open(B, G[:i] + (dG[i],) + G[i + 1:])
    return out


def element(arrays, idx):
    '''Element ``idx`` of a stack, on a pair of core tuples.'''
    return tuple(tuple(a[idx] for a in fam) for fam in arrays)


def stack_indices(stack):
    return list(itertools.product(*(range(n) for n in stack)))


def junk_padding(sc, real, rng):
    '''``sc`` with its padding (``~real``) replaced by large junk.'''
    return np.where(real, sc, 1e3 * rng.standard_normal(sc.shape))


def uniform_with_junk(x, d, rng):
    '''``x`` packed wider than its ranks, with junk in the padding of both supercores.'''
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, **PAD[d])
    real = common._supercore_real_slots(lambda c: ut3_masking.ut3_apply_masks(c, ux.shape, ux.masks.data), ux.supercores)
    tk, tt = (junk_padding(sc, m, rng) for sc, m in zip(ux.supercores, real))
    return ut3.UniformTuckerTensorTrain(tk, tt, ux.shape, ux.masks)


def vector_with_junk(v, rng):
    '''A uniform corewise vector with junk in its padding.'''
    real = common._supercore_real_slots(
        lambda c: ufv_masking.ufv_apply_coordinates_masks(c, v.shape, v._coordinate_masks), v.coordinates)
    return type(v)(tuple(junk_padding(sc, m, rng) for sc, m in zip(v.coordinates, real)), v.shape, v.masks)


def real_entries(v, stack):
    '''The ragged arrays of the real entries of a uniform corewise vector, per stack element (index -> (dB, dG)).'''
    y = v.to_t3corewisetangent() if isinstance(v, cv.UT3CorewiseTangent) else v.to_t3corewisecotangent()
    out = {}
    for idx in stack_indices(stack):
        leaf = y
        for k in idx:
            leaf = leaf[k]
        out[idx] = leaf.coordinates
    return out


class TestPushforward(unittest.TestCase):
    '''``x.pushforward(v)`` is the derivative of the tensor along ``v``: the sum of the one-core-switched tensors, and
    the limit of the difference quotient. ``x``'s left leg is the first block of its left leg, and ``x``'s right leg the second
    block of its right one.'''

    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)

    def test_the_sum_of_switched_tensors_and_the_difference_quotient(self):
        for d, (stack, K) in itertools.product(STRUCTS, [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]):
            with self.subTest(d=d, C=stack, K=K):
                x = t3.TuckerTensorTrain.randn(*STRUCTS[d], stack_shape=stack)
                v = C.randn(x, K)
                Jv = x.pushforward(v)
                self.assertEqual(Jv.stack_shape, K + stack)
                r0, rd = x.tt_ranks[0], x.tt_ranks[-1]
                self.assertEqual((Jv.tt_ranks[0], Jv.tt_ranks[-1]), (2 * r0, 2 * rd))
                blocks = Jv.to_dense(left_boundary='open', right_boundary='open')      # a J v b + a' x b + a x b', as a matrix of blocks
                first, second = (np.take(blocks, np.arange(s, s + r0), axis=len(K + stack)) for s in (0, r0))
                got, X = first[..., rd:], x.to_dense(left_boundary='open', right_boundary='open')
                for block, want in ((first[..., :rd], X), (second[..., rd:], X), (second[..., :rd], 0.0 * X)):
                    np.testing.assert_allclose(block, np.broadcast_to(want, K + X.shape), rtol=1e-12, atol=1e-12)
                for kk in stack_indices(K):
                    for cc in stack_indices(stack):
                        B, G = element(x.data, cc)
                        dB, dG = element(v.coordinates, kk + cc)
                        want = dense_switched_sum(B, G, dB, dG)
                        np.testing.assert_allclose(got[kk + cc], want, rtol=1e-12, atol=1e-12)
                        h = 1e-5                                  # a central difference: exact to O(h^2)
                        fd = (dense_open(*element(C.retract(x, h * v).data, kk + cc))
                              - dense_open(*element(C.retract(x, -h * v).data, kk + cc))) / (2 * h)
                        np.testing.assert_allclose(want, fd, rtol=1e-6, atol=1e-6 * np.abs(want).max())
                np.testing.assert_allclose(Jv.to_dense(*x.pushforward_boundaries(v)), got.sum(axis=(len(K + stack), -1)),
                                           rtol=1e-12, atol=1e-12)

    def test_on_the_legs_of_the_point(self):
        # the same derivative with x's own legs: closed by a and b, the sum of the switched tensors closed by a and b
        for d, (stack, K) in itertools.product(STRUCTS, [((), ()), ((2,), (3,))]):
            with self.subTest(d=d, C=stack, K=K):
                x = t3.TuckerTensorTrain.randn(*STRUCTS[d], stack_shape=stack)
                v = C.randn(x, K)
                dX = x.pushforward_fixed_environment(v)
                self.assertEqual((dX.tt_ranks[0], dX.tt_ranks[-1]), (x.tt_ranks[0], x.tt_ranks[-1]))
                got = dX.to_dense(left_boundary='open', right_boundary='open')
                for kk in stack_indices(K):
                    for cc in stack_indices(stack):
                        want = dense_switched_sum(*element(x.data, cc), *element(v.coordinates, kk + cc))
                        np.testing.assert_allclose(got[kk + cc], want, rtol=1e-12, atol=1e-12)

    def test_uniform_with_junk_in_the_padding(self):
        for d, (stack, K) in itertools.product(STRUCTS, [((), ()), ((2,), (3,))]):
            with self.subTest(d=d, C=stack, K=K):
                x = t3.TuckerTensorTrain.randn(*STRUCTS[d], stack_shape=stack)
                ux = uniform_with_junk(x, d, self.rng)
                uv = vector_with_junk(C.randn(ux, K), self.rng)
                T = ux.pushforward(uv).to_dense('open', 'open')
                T = np.take(T, range(ux.r), axis=len(K + stack))[..., ux.r:]            # x's legs: the first block on the left, the second on the right
                left, right = ux.masks.tt_edge_mask[0], ux.masks.tt_edge_mask[-1]
                got = at_slots(at_slots(T, right, -1, len(K)), left, len(K + stack), len(K))
                directions = real_entries(uv, K + stack)
                for kk in stack_indices(K):
                    for cc in stack_indices(stack):
                        want = dense_switched_sum(*element(x.data, cc), *directions[kk + cc])
                        np.testing.assert_allclose(got[kk + cc], want, rtol=1e-12, atol=1e-10)

    def test_the_corewise_tangent_methods_are_its_samples(self):
        # x.apply_corewise_tangent(ww, v) == x.pushforward(v).apply(ww), closed as x is, and the same for probe and entries
        x = t3.TuckerTensorTrain.randn(*STRUCTS[4], stack_shape=(2,))
        v = C.randn(x, (3,))
        ww = [np.random.randn(5, N) for N in x.shape]
        index = tuple(np.random.randint(0, N, 5) for N in x.shape)
        Jv = x.pushforward(v).squash_tails(*x.pushforward_boundaries(v))
        np.testing.assert_allclose(x.apply_corewise_tangent(ww, v), Jv.apply(ww), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(x.entries_corewise_tangent(index, v), Jv.entries(index), rtol=1e-12, atol=1e-12)
        for a, b in zip(x.probe_corewise_tangent(ww, v), Jv.probe(ww)):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_a_covector_has_no_pushforward(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTS[2])
        g = x.apply_corewise_transpose([np.random.randn(3, N) for N in x.shape], np.ones(3))
        with self.assertRaisesRegex(TypeError, 'v must be a T3CorewiseTangent'):
            x.pushforward(g)
        with self.assertRaisesRegex(TypeError, 'v must be a T3CorewiseTangent'):
            x.pushforward(x.data)
        with self.assertRaisesRegex(ValueError, r'^TuckerTensorTrain.pushforward: v.coordinates'):
            x.pushforward(C.randn(t3.TuckerTensorTrain.randn((5, 7), (3, 4), (2, 3, 3))))


class TestTheTransposes(unittest.TestCase):
    '''Each corewise transpose ``g = Jᵀ c`` satisfies ``g.pair(v) == ⟨c, J v⟩``, with ``J v`` sampled densely from
    ``x.pushforward(v)``; both layers, a stack ``W`` on the samples.'''

    def setUp(self):
        self.rng = np.random.default_rng(1)
        np.random.seed(1)

    @staticmethod
    def _samples(T, ww, index):
        '''The dense samples of ``T`` (shape (N0, ..., N(d-1))): apply, probe (d arrays), entries; stack W first.'''
        d = T.ndim
        letters = 'abcdefgh'[:d]
        apply_ = np.einsum(','.join([letters] + ['w' + l for l in letters]) + '->w', T, *ww)
        W = len(ww[0])
        probe = [np.einsum(','.join([letters] + ['w' + l for j, l in enumerate(letters) if j != i])
                           + '->w' + letters[i], T, *[w for j, w in enumerate(ww) if j != i]) if d > 1
                 else np.broadcast_to(T, (W,) + T.shape) for i in range(d)]                # d = 1: nothing to contract
        entries = T[tuple(index)]
        return apply_, probe, entries

    def test_pair_is_the_sample_of_the_pushforward(self):
        for d in STRUCTS:
            with self.subTest(d=d):
                x = t3.TuckerTensorTrain.randn(*STRUCTS[d])
                v = C.randn(x)
                W = 6
                ww = [np.random.randn(W, N) for N in x.shape]
                index = tuple(np.random.randint(0, N, W) for N in x.shape)
                ca, ce = np.random.randn(W), np.random.randn(W)
                cp = [np.random.randn(W, N) for N in x.shape]
                za, zp, ze = self._samples(x.pushforward(v).to_dense(*x.pushforward_boundaries(v)), ww, index)
                ux = uniform_with_junk(x, d, self.rng)
                uv = vector_with_junk(C.randn(ux), self.rng)
                uza, uzp, uze = self._samples(ux.pushforward(uv).to_dense(*ux.pushforward_boundaries(uv)), ww, index)
                pw, pc = ut3.PackedVectors.pack(ww, N=ux.N), ut3.PackedVectors.pack(cp, N=ux.N)
                cases = [
                    ('apply', x.apply_corewise_transpose(ww, ca), v, np.sum(ca * za)),
                    ('probe', x.probe_corewise_transpose(ww, cp), v, sum(np.sum(c * z) for c, z in zip(cp, zp))),
                    ('entries', x.entries_corewise_transpose(index, ce), v, np.sum(ce * ze)),
                    ('uniform apply', ux.apply_corewise_transpose(pw, ca), uv, np.sum(ca * uza)),
                    ('uniform probe', ux.probe_corewise_transpose(pw, pc), uv,
                     sum(np.sum(c * z) for c, z in zip(cp, uzp))),
                    ('uniform entries', ux.entries_corewise_transpose(pack_index(index), ce), uv, np.sum(ce * uze)),
                ]
                for name, g, vec, want in cases:
                    with self.subTest(kind=name):
                        self.assertIsInstance(g, cv.UT3CorewiseCotangent if name.startswith('uniform')
                                              else cv.T3CorewiseCotangent)
                        np.testing.assert_allclose(float(g.pair(vec)), want, rtol=1e-10)

    def test_a_stack_of_samples(self):
        # sum_over_samples=False: one covector per sample, W leading, each the transpose of its own sample
        x = t3.TuckerTensorTrain.randn(*STRUCTS[2], stack_shape=(2,))
        ww = [np.random.randn(4, N) for N in x.shape]
        c = np.random.randn(4, 2)
        g = x.apply_corewise_transpose(ww, c, sum_over_samples=False)
        self.assertEqual(g.stack_shape, (4, 2))
        v = C.randn(x)
        z = x.pushforward(v).to_dense(*x.pushforward_boundaries(v))       # C + shape
        want = np.einsum('wc,cab,wa,wb->wc', c, z, *ww)
        vv = cv.T3CorewiseTangent(tuple(tuple(np.broadcast_to(a, (4,) + a.shape) for a in fam) for fam in v.coordinates))
        np.testing.assert_allclose(g.pair(vv), want, rtol=1e-10)


class TestTheGeometry(unittest.TestCase):
    '''COREWISE: the identity Riesz map (the group mean when shared, by hand), the coordinate dot, additive retraction,
    Gaussian randn (tied when shared).'''

    def setUp(self):
        self.rng = np.random.default_rng(2)
        np.random.seed(2)

    def test_riesz_inner_norm_retract(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTS[4], stack_shape=(2,))
        g = cv.T3CorewiseCotangent(C.randn(x, (3,)).coordinates)
        r = C.riesz(g)
        self.assertIsInstance(r, cv.T3CorewiseTangent)
        for a, b in zip(r.coordinates[0] + r.coordinates[1], g.coordinates[0] + g.coordinates[1]):
            self.assertIs(a, b)                                             # the identity
        u, v = C.randn(x, (3,)), C.randn(x, (3,))
        flat = lambda w: np.concatenate([a.reshape(6, -1) for a in w.coordinates[0] + w.coordinates[1]], axis=1)
        np.testing.assert_allclose(C.inner(u, v), np.sum(flat(u) * flat(v), axis=1).reshape(3, 2), rtol=1e-12)
        np.testing.assert_allclose(C.norm(u), np.linalg.norm(flat(u), axis=1).reshape(3, 2), rtol=1e-12)
        y = C.retract(x, v)
        self.assertEqual(y.stack_shape, (3, 2))
        for fam_y, fam_x, fam_v in zip(y.data, x.data, v.coordinates):
            for a, b, c in zip(fam_y, fam_x, fam_v):
                np.testing.assert_array_equal(a, b + c)

    def test_uniform_inner_and_norm_read_the_real_entries(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTS[4], stack_shape=(2,))
        ux = uniform_with_junk(x, 4, self.rng)
        u, v = (vector_with_junk(C.randn(ux, (3,)), self.rng) for _ in range(2))
        ru, rv = (real_entries(w, (3, 2)) for w in (u, v))
        ip, nu = C.inner(u, v), C.norm(u)
        for idx in stack_indices((3, 2)):
            dot = lambda a, b: sum(np.sum(p * q) for fp, fq in zip(a, b) for p, q in zip(fp, fq))
            np.testing.assert_allclose(ip[idx], dot(ru[idx], rv[idx]), rtol=1e-12)
            np.testing.assert_allclose(nu[idx], np.sqrt(dot(ru[idx], ru[idx])), rtol=1e-12)

    def test_shared_riesz_is_the_group_mean(self):
        x = t3.TuckerTensorTrain.randn((4, 6, 4, 6), (2, 3, 2, 3), (2, 3, 4, 2, 3))
        geom = t3m.shared(C, ('a', 'b', 'a', 'b'))
        g = cv.T3CorewiseCotangent(C.randn(x, (2,)).coordinates)
        r = geom.riesz(g)
        gB = g.tucker_coordinates
        for i, j in ((0, 2), (1, 3)):
            mean = 0.5 * (gB[i] + gB[j])
            np.testing.assert_allclose(r.tucker_coordinates[i], mean, rtol=1e-14)
            np.testing.assert_allclose(r.tucker_coordinates[j], mean, rtol=1e-14)
        for a, b in zip(r.tt_coordinates, g.tt_coordinates):
            np.testing.assert_array_equal(a, b)
        u = geom.randn(x, (2,))                                             # a tied vector
        np.testing.assert_allclose(geom.inner(r, u), g.pair(u), rtol=1e-12)
        ux = uniform_with_junk(x, 4, self.rng)
        ug = cv.UT3CorewiseCotangent(vector_with_junk(C.randn(ux, (2,)), self.rng).coordinates, ux.shape, ux.masks)
        ur = geom.riesz(ug)
        real = real_entries(ur, (2,))
        greal = real_entries(ug, (2,))
        for k in range(2):
            np.testing.assert_allclose(real[(k,)][0][0], 0.5 * (greal[(k,)][0][0] + greal[(k,)][0][2]), rtol=1e-12)

    def test_uniform_riesz_keeps_the_padding(self):
        ux = uniform_with_junk(t3.TuckerTensorTrain.randn(*STRUCTS[2]), 2, self.rng)
        g = cv.UT3CorewiseCotangent(vector_with_junk(C.randn(ux), self.rng).coordinates, ux.shape, ux.masks)
        r = C.riesz(g)
        for a, b in zip(r.coordinates, g.coordinates):
            np.testing.assert_array_equal(a, b)

    def test_randn(self):
        x = t3.TuckerTensorTrain.randn((4, 6, 4, 6), (2, 3, 2, 3), (2, 3, 4, 2, 3), stack_shape=(2,))
        np.random.seed(5)
        v = C.randn(x, (3,))
        np.random.seed(5)
        want = [np.random.randn(3, 2, *a.shape[1:]) for a in x.tucker_cores + x.tt_cores]
        for a, b in zip(v.coordinates[0] + v.coordinates[1], want):
            np.testing.assert_array_equal(a, b)
        tied = t3m.shared(C, ('a', 'b', 'a', 'b')).randn(x, (3,))
        np.testing.assert_array_equal(tied.tucker_coordinates[0], tied.tucker_coordinates[2])
        np.testing.assert_array_equal(tied.tucker_coordinates[1], tied.tucker_coordinates[3])
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=5)
        uv = t3m.shared(C, ('a', 'b', 'a', 'b')).randn(ux, (3,))
        self.assertEqual(uv.stack_shape, (3, 2))
        np.testing.assert_array_equal(uv.tucker_coordinates[0], uv.tucker_coordinates[2])

    def test_base_point(self):
        x = t3.TuckerTensorTrain.randn((4, 6, 4), (2, 3, 2), (1, 3, 2, 1))
        self.assertIs(C.base_point(x), x)
        geom = t3m.shared(C, (0, 1, 0))
        tied = geom.base_point(x)
        self.assertIs(tied.tucker_cores[0], tied.tucker_cores[2])
        np.testing.assert_allclose(tied.tucker_cores[0], 0.5 * (x.tucker_cores[0] + x.tucker_cores[2]), rtol=1e-14)
        np.testing.assert_array_equal(geom.base_point(tied).tucker_cores[0], tied.tucker_cores[0])   # a fixed point

    def test_the_tied_precondition(self):
        # shared: the point and the vector of retract must be tied (safe mode, ValueError); unsafe mode skips the
        # check and returns the tied point nearest x + v, the same on both layers
        geom = t3m.shared(C, (0, 1, 0))
        x = t3.TuckerTensorTrain.randn((4, 6, 4), (2, 3, 2), (1, 3, 2, 1))           # untied
        tied = geom.base_point(x)
        v_tied, v_raw = geom.randn(tied), C.randn(tied)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        uv_raw = cv.UT3CorewiseTangent(ut3.UniformTuckerTensorTrain.from_t3(
            t3.TuckerTensorTrain(*v_raw.coordinates)).supercores, ux.shape, ux.masks)
        for name, call in (('untied point', lambda: geom.retract(x, v_tied)),
                           ('untied vector', lambda: geom.retract(tied, v_raw)),
                           ('uniform untied point', lambda: geom.retract(ux, geom.randn(ux))),
                           ('uniform untied vector', lambda: geom.retract(geom.base_point(ux), uv_raw))):
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, 'tied within each sharing group'):
                call()
        with safety.unsafe():
            y = geom.retract(x, v_raw)
            uy = geom.retract(ux, uv_raw)
        s = tuple(tuple(a + b for a, b in zip(fa, fb)) for fa, fb in zip(x.data, v_raw.coordinates))
        mean = 0.5 * (s[0][0] + s[0][2])
        np.testing.assert_allclose(y.tucker_cores[0], mean, rtol=1e-14)
        np.testing.assert_allclose(y.tucker_cores[2], mean, rtol=1e-14)
        np.testing.assert_allclose(uy.to_dense(), y.to_dense(), rtol=1e-12)
        y_ok = geom.retract(tied, v_tied)                                  # tied in: exactly x + v
        np.testing.assert_allclose(y_ok.tucker_cores[1], tied.tucker_cores[1] + v_tied.tucker_coordinates[1])


class TestTheSharedStart(unittest.TestCase):
    '''An optimizer on ``shared(COREWISE, s)`` starts from ``x0``'s base point, its factors tied by the group mean, on
    both layers: an untied start gives one fit on the ragged and the uniform layer, tied.'''

    def test_an_untied_start_is_tied_on_both_layers(self):
        import t3toolbox.optimizers as topt
        import t3toolbox.fitting as fitting
        np.random.seed(6)
        geom = t3m.shared(C, (0, 1, 0))
        x0 = t3.TuckerTensorTrain.randn((4, 6, 4), (2, 3, 2), (1, 2, 2, 1))             # untied, minimal ranks
        ww = [np.random.randn(30, N) for N in x0.shape]
        batch = fitting.ApplyBatch((), ww, np.random.randn(30))
        y, st = topt.gradient_descent(geom, batch, x0, n_iter=3)
        uy, ust = topt.gradient_descent(geom, batch.pack(),
                                        ut3.UniformTuckerTensorTrain.from_t3(x0), n_iter=3)
        tied0 = geom.base_point(x0)
        np.testing.assert_allclose(st['losses'][0], 0.5 * np.sum((tied0.apply(ww) - batch.y) ** 2), rtol=1e-12)
        np.testing.assert_allclose(ust['losses'], st['losses'], rtol=1e-10)
        np.testing.assert_allclose(uy.to_dense(), y.to_dense(), rtol=1e-10, atol=1e-12)
        self.assertTrue(bool(np.all(y.has_shared_tucker_factors((0, 1, 0)))))


class TestTheTypes(unittest.TestCase):
    '''What each member takes, and the refusals: one layer per call, a vector where a vector is due.'''

    def setUp(self):
        np.random.seed(3)
        self.x = t3.TuckerTensorTrain.randn(*STRUCTS[2])
        self.ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        self.v, self.uv = C.randn(self.x), C.randn(self.ux)
        self.g = cv.T3CorewiseCotangent(self.v.coordinates)
        self.ug = cv.UT3CorewiseCotangent(self.uv.coordinates, self.ux.shape, self.ux.masks)

    def test_vectors_and_covectors(self):
        with self.assertRaisesRegex(TypeError, 'g must be a T3CorewiseCotangent'):
            C.riesz(self.v)                                                 # riesz refuses a vector
        with self.assertRaisesRegex(TypeError, 'u must be a T3CorewiseTangent'):
            C.inner(self.g, self.v)                                         # inner refuses a covector
        with self.assertRaisesRegex(TypeError, 'v must be a T3CorewiseTangent'):
            C.norm(self.g)
        with self.assertRaisesRegex(TypeError, 'v must be a T3CorewiseTangent'):
            C.retract(self.x, self.g)
        with self.assertRaises(TypeError):
            self.g.pair(self.g)                                             # pair takes a vector
        with self.assertRaises(TypeError):
            self.v + self.g

    def test_manifold_and_corewise_objects_are_not_mixed(self):
        p = t3m.MANIFOLD.base_point(self.x)
        w = t3m.MANIFOLD.randn(p.frame)
        for name, call in (('COREWISE.inner', lambda: C.inner(w, w)), ('COREWISE.retract', lambda: C.retract(self.x, w)),
                           ('COREWISE.riesz', lambda: C.riesz(p.frame.apply_transpose(
                               [np.ones((2, N)) for N in self.x.shape], np.ones(2)))),
                           ('MANIFOLD.inner', lambda: t3m.MANIFOLD.inner(self.v, self.v)),
                           ('MANIFOLD.riesz', lambda: t3m.MANIFOLD.riesz(self.g)),
                           ('MANIFOLD.retract', lambda: t3m.MANIFOLD.retract(p, self.v)),
                           ('pushforward', lambda: self.x.pushforward(w))):
            with self.subTest(call=name), self.assertRaises(TypeError):
                call()

    def test_one_layer_per_call(self):
        cases = {
            'inner': lambda: C.inner(self.v, self.uv),
            'inner (uniform first)': lambda: C.inner(self.uv, self.v),
            'retract': lambda: C.retract(self.x, self.uv),
            'retract (uniform point)': lambda: C.retract(self.ux, self.v),
            'randn zero_padding on ragged': lambda: C.randn(self.x, zero_padding=True),
            'pair': lambda: self.g.pair(self.uv),
            'uniform pair': lambda: self.ug.pair(self.v),
            'arithmetic': lambda: self.v + self.uv,
            'pushforward': lambda: self.x.pushforward(self.uv),
            'uniform pushforward': lambda: self.ux.pushforward(self.v),
        }
        C.riesz(self.ug), C.riesz(self.g), C.norm(self.v), C.norm(self.uv)   # one argument: each layer works
        for name, call in cases.items():
            with self.subTest(call=name), self.assertRaises(TypeError):
                call()
        with self.assertRaisesRegex(TypeError, 'one layer'):
            C.retract(self.x, self.uv)

    def test_a_vector_of_other_masks_is_refused(self):
        other = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 7), (2, 4), (2, 4, 3)),
                                                     n=self.ux.n, r=self.ux.r)
        with self.assertRaisesRegex(ValueError, r'disagree on the mask m[nr]\[\d\]'):
            C.retract(self.ux, C.randn(other))
        with self.assertRaisesRegex(ValueError, r'disagree on the mask m[nr]\[\d\]'):
            self.uv + C.randn(other)


class TestTheClasses(unittest.TestCase):
    '''Arithmetic, stacks, flattening, persistence: plain array arithmetic on the real entries.'''

    def setUp(self):
        np.random.seed(4)
        self.x = t3.TuckerTensorTrain.randn(*STRUCTS[4], stack_shape=(2,))

    def test_arithmetic_and_allclose(self):
        u, v = C.randn(self.x, (3,)), C.randn(self.x, (3,))
        w = 2.0 * u - v / 4.0 + (-u)
        for a, b, c in zip(w.coordinates[0] + w.coordinates[1], u.coordinates[0] + u.coordinates[1],
                           v.coordinates[0] + v.coordinates[1]):
            np.testing.assert_allclose(a, b - c / 4.0, rtol=1e-14, atol=1e-14)
        self.assertTrue(bool(np.all((u + v).allclose(v + u))))
        self.assertEqual((u + v).allclose(u).shape, (3, 2))
        self.assertFalse(bool(np.any((u + v).allclose(u))))
        with self.assertRaises(TypeError):
            u / np.ones(2)

    def test_a_tiny_divisor(self):
        """The quotient of two tiny numbers is an ordinary one: (1e-305 v) / 1e-310 is 1e5 v."""
        v = C.randn(self.x, (3,))
        np.testing.assert_allclose(((v * 1e-305) / 1e-310).to_vector(), 1e5 * v.to_vector(), rtol=1e-9)

    def test_sizes_whose_squares_are_out_of_range(self):
        """|s v| is |s| |v|, and v and 2 v are not close, also where the square of the norm overflows or underflows."""
        v = C.randn(self.x, (3,))
        norms = np.sqrt(sum(np.sum(A ** 2, axis=tuple(range(2, A.ndim))) for A in v.coordinates[0] + v.coordinates[1]))
        for s in (1e200, 1e-200):
            with self.subTest(s=s):
                np.testing.assert_allclose((s * v).coordinate_norm() / s, norms, rtol=1e-12)
                self.assertFalse(np.any((s * v).allclose(2 * s * v)))
                self.assertTrue(np.all((s * v).allclose((1 + 1e-12) * s * v)))

    def test_vector_round_trip_and_zeros(self):
        v = C.randn(self.x, (3,))
        flat = v.to_vector()
        self.assertEqual(flat.shape, (sum(a.size for a in v.coordinates[0] + v.coordinates[1]),))
        back = cv.T3CorewiseTangent.from_vector(flat, self.x, (3,))
        for a, b in zip(back.coordinates[0] + back.coordinates[1], v.coordinates[0] + v.coordinates[1]):
            np.testing.assert_array_equal(a, b)
        z = cv.T3CorewiseCotangent.zeros(self.x, (3,))
        self.assertEqual(z.stack_shape, (3, 2))
        self.assertEqual(float(np.abs(z.to_vector()).max()), 0.0)

    def test_stack_unstack(self):
        v = C.randn(self.x, (3,))
        tree = v.unstack()
        self.assertEqual((len(tree), len(tree[0])), (3, 2))
        np.testing.assert_array_equal(tree[1][0].tt_coordinates[2], v.tt_coordinates[2][1, 0])
        back = cv.T3CorewiseTangent.stack(tree)
        for a, b in zip(back.coordinates[0] + back.coordinates[1], v.coordinates[0] + v.coordinates[1]):
            np.testing.assert_array_equal(a, b)
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=8, n=6, r=5)
        uv = C.randn(ux, (3,))
        utree = uv.unstack()
        self.assertEqual(utree[2][1].stack_shape, ())
        self.assertTrue(np.array_equal(utree[2][1].masks.data[1], ux.masks.data[1][:, 1]))
        uback = cv.UT3CorewiseTangent.stack(utree)
        for a, b in zip(uback.coordinates, uv.coordinates):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(uback.coordinate_dot(uv), uv.coordinate_dot(uv), rtol=1e-14)

    def test_save_load(self):
        import tempfile, os
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=8, n=6, r=5)
        for obj in (C.randn(self.x, (3,)), cv.UT3CorewiseCotangent(C.randn(ux).coordinates, ux.shape, ux.masks)):
            with self.subTest(cls=type(obj).__name__), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, 'v.npz')
                obj.save(path)
                back = type(obj).load(path)
                self.assertIs(type(back), type(obj))
                self.assertTrue(bool(np.all(back.allclose(obj, rtol=0.0))))
                other = cv.UT3CorewiseTangent if isinstance(obj, cv.UT3CorewiseCotangent) else cv.T3CorewiseCotangent
                with self.assertRaises(ValueError):
                    other.load(path)

    def test_construction_is_checked(self):
        B, G = self.x.data
        with self.assertRaises(ValueError):
            cv.T3CorewiseTangent((B, G[:-1]))                              # d mismatch
        with self.assertRaises(ValueError):
            cv.T3CorewiseTangent((B, (G[0][..., :1],) + G[1:]))            # a TT rank that does not chain
        with self.assertRaises(TypeError):
            cv.T3CorewiseTangent(B)
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        with self.assertRaises(ValueError):
            cv.UT3CorewiseTangent((ux.supercores[0], ux.supercores[1][..., :-1]), ux.shape, ux.masks)
        with self.assertRaises(TypeError):
            cv.UT3CorewiseTangent(ux.supercores, ux.shape, ux.masks.data)


class TestBetweenTheLayers(unittest.TestCase):
    '''``UT3CorewiseTangent.from_t3corewisetangent(v, ux)`` places ``v`` in the real slots of ``ux`` (masks with gaps
    included) and ``to_t3corewisetangent`` reads them back; likewise for covectors.'''

    def setUp(self):
        self.rng = np.random.default_rng(3)
        np.random.seed(3)

    def gapped_point(self, d, stack):
        '''A uniform point whose masks have gaps (a padded sum) and junk in its padding, with its ragged twin.'''
        a, b = (t3.TuckerTensorTrain.randn(*STRUCTS[d], stack_shape=stack) for _ in range(2))
        ux = ut3.UniformTuckerTensorTrain.from_t3(a, **PAD[d]).direct_sum(ut3.UniformTuckerTensorTrain.from_t3(b, **PAD[d]))
        real = common._supercore_real_slots(lambda c: ut3_masking.ut3_apply_masks(c, ux.shape, ux.masks.data), ux.supercores)
        tk, tt = (junk_padding(sc, m, self.rng) for sc, m in zip(ux.supercores, real))
        ux = ut3.UniformTuckerTensorTrain(tk, tt, ux.shape, ux.masks)
        return ux, a.direct_sum(b)

    def test_the_round_trips_and_the_tensor(self):
        for d, (stack, K) in itertools.product(STRUCTS, [((), ()), ((2,), (3,))]):
            with self.subTest(d=d, C=stack, K=K):
                ux, x = self.gapped_point(d, stack)
                self.assertFalse(bool(np.all(ux.masks.tt_edge_mask == np.sort(ux.masks.tt_edge_mask)[..., ::-1])))
                v = C.randn(x, K)
                uv = cv.UT3CorewiseTangent.from_t3corewisetangent(v, ux)
                np.testing.assert_allclose(ux.pushforward(uv).to_dense(*ux.pushforward_boundaries(uv)),
                                           x.pushforward(v).to_dense(*x.pushforward_boundaries(v)),
                                           rtol=1e-10, atol=1e-10)
                back = uv.to_t3corewisetangent()
                ug = vector_with_junk(cv.UT3CorewiseCotangent(uv.coordinates, ux.shape, ux.masks), self.rng)
                gback = ug.to_t3corewisecotangent()
                for idx in stack_indices(K + stack):
                    leaf, gleaf = back, gback
                    for k in idx:
                        leaf, gleaf = leaf[k], gleaf[k]
                    self.assertIsInstance(leaf, cv.T3CorewiseTangent)
                    self.assertIsInstance(gleaf, cv.T3CorewiseCotangent)
                    for a, b, c in zip(leaf.coordinates[0] + leaf.coordinates[1],
                                       gleaf.coordinates[0] + gleaf.coordinates[1],
                                       element(v.coordinates, idx)[0] + element(v.coordinates, idx)[1]):
                        np.testing.assert_array_equal(a, c)
                        np.testing.assert_array_equal(b, c)
                g = cv.T3CorewiseCotangent(v.coordinates)
                ug2 = cv.UT3CorewiseCotangent.from_t3corewisecotangent(g, ux)
                np.testing.assert_allclose(ug2.pair(uv), g.pair(v), rtol=1e-12)

    def test_the_wrong_point_or_type_raises(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTS[2])
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, **PAD[2])
        v = C.randn(x)
        other = C.randn(t3.TuckerTensorTrain.randn((5, 7), (2, 4), (2, 4, 3)))
        with self.assertRaises(ValueError):
            cv.UT3CorewiseTangent.from_t3corewisetangent(other, ux)
        with self.assertRaises(TypeError):
            cv.UT3CorewiseTangent.from_t3corewisetangent(cv.T3CorewiseCotangent(v.coordinates), ux)
        with self.assertRaises(TypeError):
            cv.UT3CorewiseTangent.from_t3corewisetangent(v, x)
        with self.assertRaisesRegex(TypeError, 'from_t3corewisetangent'):
            C.retract(ux, v)                      # the mixed-layer message names the converter


class TestNotATensor(unittest.TestCase):
    '''A corewise vector is not a tensor: arithmetic between them raises ``TypeError`` naming the retraction.'''

    def test_both_layers_both_orders(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTS[2])
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, **PAD[2])
        for p in (x, ux):
            v = C.randn(p)
            g = cv.T3CorewiseCotangent(v.coordinates) if p is x else cv.UT3CorewiseCotangent(
                v.coordinates, ux.shape, ux.masks)
            for w in (v, g):
                for f in (lambda: p + w, lambda: p - w, lambda: 2 * p + w, lambda: w + p, lambda: w - p,
                          lambda: p * w, lambda: w * p):
                    with self.subTest(layer=type(p).__name__, w=type(w).__name__):
                        with self.assertRaisesRegex(TypeError, r'COREWISE\.retract\(x, v\)'):
                            f()


class TestGroupsWithUnequalTuckerRanks(unittest.TestCase):
    '''A sharing group whose modes have different Tucker ranks has no tied factor: every shared corewise member
    raises ``ValueError``, on both layers.'''

    def test_every_member_raises(self):
        x = t3.TuckerTensorTrain.randn((5, 5, 4), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        geom = t3m.shared(C, (0, 0, 1))
        for p in (x, ux):
            v = C.randn(p)
            g = (cv.T3CorewiseCotangent(v.coordinates) if p is x
                 else cv.UT3CorewiseCotangent(v.coordinates, ux.shape, ux.masks))
            for name, f in (('base_point', lambda: geom.base_point(p)), ('randn', lambda: geom.randn(p)),
                            ('riesz', lambda: geom.riesz(g)), ('retract', lambda: geom.retract(p, v)),
                            ('inner', lambda: geom.inner(v, v)), ('norm', lambda: geom.norm(v))):
                with self.subTest(layer=type(p).__name__, member=name), \
                        self.assertRaisesRegex(ValueError, 'Tucker rank'):
                    f()


class TestTheUniformClassesParseTheirParts(unittest.TestCase):
    """A uniform corewise vector whose parts do not fit together is refused when it is made, by name; one whose masks
    carry more of the stack than the point's is the same vector."""

    def setUp(self):
        np.random.seed(0)
        self.x = ut3.UniformTuckerTensorTrain.randn((5, 6, 7), np.array([[2, 3], [3, 2], [2, 2]]),
                                                    np.array([[1, 1], [2, 3], [2, 1], [1, 1]]), stack_shape=(2,))
        self.v = t3m.COREWISE.randn(self.x, (4,))

    def test_a_misfit_is_refused(self):
        x, (dB, dG) = self.x, self.v.coordinates
        make = cv.UT3CorewiseTangent
        for name, parts, refusal in (
                ('dB of another width', ((dB[..., :-1], dG), x.shape, x.masks), (ValueError, r'an axis of width 6, where N\[2\] = 7')),
                ('dG of another width', ((dB, dG[..., :-1, :]), x.shape, x.masks), (ValueError, 'disagree on the padded width n')),
                ('a stack that does not end in the masks\'', ((dB[:, :, :1], dG[:, :, :1]), x.shape, x.masks),
                 (ValueError, 'disagree on C')),
                ('one mode size short', ((dB, dG), x.shape[:-1], x.masks), (ValueError, 'disagree on d')),
                ('masks as a tuple', ((dB, dG), x.shape, x.masks.data), (TypeError, 'masks must be a UT3Masks')),
                ('lists of slices', ((list(dB), list(dG)), x.shape, x.masks), (TypeError, 'must be one array')),
                ('one supercore', ((dB,), x.shape, x.masks), (TypeError, 'coordinates'))):
            with self.subTest(name), self.assertRaisesRegex(*refusal):
                make(*parts)
        with self.assertRaisesRegex(TypeError, 'x must be a UniformTuckerTensorTrain'):
            make.zeros(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))

    def test_masks_over_more_of_the_stack(self):
        stacked = cv.UT3CorewiseTangent.stack(self.v.unstack())            # its masks have the whole stack (4, 2)
        self.assertEqual(stacked.masks.tucker_edge_mask.shape[1:-1], (4, 2))
        np.testing.assert_array_equal((stacked + self.v).coordinates[0], 2 * self.v.coordinates[0])
        np.testing.assert_array_equal(t3m.COREWISE.inner(self.v, stacked), self.v.coordinate_dot(self.v))
        np.testing.assert_array_equal(t3m.COREWISE.retract(self.x, stacked).tucker_supercore,
                                      t3m.COREWISE.retract(self.x, self.v).tucker_supercore)


if __name__ == '__main__':
    unittest.main()
