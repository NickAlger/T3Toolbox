# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
'''The uniform frontend's per-mode object and batch: ``PackedVectors``, the uniform methods given one, the frontend
``LeastSquaresBatch``, and the custom-loss walk. Every oracle is independent of what it tests: hand-padded arrays
(``np.zeros`` and slice assignment), the ragged layer on the unpacked operands, ``np.einsum`` on dense tensors, and the
norm tests and metrics written out. Packed operands carry finite junk (``1e3``) in their padding.'''
import dataclasses as dc
import pickle
import re
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.fitting as fitting
import t3toolbox.backend.fitting as fb
from t3toolbox import PackedVectors
from t3toolbox.backend.common import jax_available

JUNK = 1e3


def hand_pack(vectors, N, lead=None):
    '''The packed array written out: zeros of (d,)+lead+(N,), each mode's vector put in its real slots.'''
    lead = np.shape(vectors[0])[:-1] if lead is None else lead
    out = np.zeros((len(vectors),) + tuple(lead) + (N,))
    for i, v in enumerate(vectors):
        out[(i,) + tuple(slice(0, n) for n in np.shape(v)[:-1]) + (slice(0, np.shape(v)[-1]),)] = v
    return out


def junked(pv):
    '''The same PackedVectors with JUNK written into its padding.'''
    a = np.array(pv.array, copy=True)
    for i, n in enumerate(pv.mode_sizes):
        a[i, ..., n:] = JUNK
    return PackedVectors(a, pv.mode_sizes)


def padding_is_zero(pv):
    return all(not np.any(np.asarray(pv.array)[i, ..., n:]) for i, n in enumerate(pv.mode_sizes))


def jets(shape, W, order, rng):
    '''Input jets: probe stack W, and for order (1,) jet sizes that differ by mode (2 in mode 0, 1 elsewhere).'''
    if order == ():
        return [rng.standard_normal(W + (N,)) for N in shape]
    return [rng.standard_normal((2 if i == 0 else 1,) + W + (N,)) for i, N in enumerate(shape)]


def close(a, b):
    return bool(np.allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-10))


class TestPackedVectors(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.y = [self.rng.standard_normal((3, n)) for n in (4, 5, 6)]

    def test_pack_against_hand_padding(self):
        for N in (6, 9):
            with self.subTest(N=N):
                pv = PackedVectors.pack(self.y, N=N)
                self.assertEqual(pv.mode_sizes, (4, 5, 6))
                self.assertEqual((pv.d, pv.N), (3, N))
                self.assertTrue(np.array_equal(pv.array, hand_pack(self.y, N)))
                for a, b in zip(pv.unpack(), self.y):
                    self.assertTrue(np.array_equal(a, b))

    def test_pack_jets_whose_sizes_differ_by_mode(self):
        ww = jets((4, 5), (3,), (1,), self.rng)                    # jet sizes 2 and 1
        pv = PackedVectors.pack(ww, order=(1,))
        self.assertEqual(pv.array.shape, (2, 2, 3, 5))
        self.assertTrue(np.array_equal(pv.array, hand_pack(ww, 5, lead=(2, 3))))
        back = pv.unpack()
        self.assertTrue(np.array_equal(back[1][0], ww[1][0]))
        self.assertFalse(np.any(back[1][1]))                           # the zero coefficient written out

    def test_sizes_normalized_and_replace_keeps_them(self):
        pv = PackedVectors(hand_pack(self.y, 6), [np.int64(4), np.int32(5), 6])
        self.assertEqual(pv.mode_sizes, (4, 5, 6))
        self.assertTrue(all(type(n) is int for n in pv.mode_sizes))
        self.assertEqual(dc.replace(pv, array=2.0 * pv.array).mode_sizes, (4, 5, 6))

    def test_equality_refused_and_repr(self):
        pv = PackedVectors.pack(self.y)
        with self.assertRaises(TypeError):
            pv == PackedVectors.pack(self.y)
        with self.assertRaises(TypeError):
            hash(pv)
        self.assertEqual(repr(pv), 'PackedVectors(mode_sizes=(4, 5, 6), N=6, array of shape (3, 3, 6), float64)')

    def test_the_refusals(self):
        a = hand_pack(self.y, 6)
        rows = [
            ('P1', TypeError,
             re.escape('PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got a list (ragged)'),
             lambda: PackedVectors(list(a), (4, 5, 6))),
            ('P1i', TypeError,
             re.escape('PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got a int'),
             lambda: PackedVectors(1, (4, 5, 6))),
            ('P2', ValueError, re.escape('PackedVectors: array has shape (3,)'),
             lambda: PackedVectors(np.zeros(3), (1, 1, 1))),
            ('P3', ValueError, r'PackedVectors: array has shape \(0, 6\): no mode',
             lambda: PackedVectors(np.zeros((0, 6)), ())),
            ('P4', TypeError, 'PackedVectors: mode_sizes is a tuple or a list of integers',
             lambda: PackedVectors(a, np.array([4, 5, 6]))),
            ('P5', TypeError, 'PackedVectors: each entry of mode_sizes is an integer; got 4.0',
             lambda: PackedVectors(a, (4.0, 5, 6))),
            ('P5b', TypeError, 'PackedVectors: each entry of mode_sizes is an integer; got True',
             lambda: PackedVectors(a, (True, 5, 6))),
            ('P6', ValueError, 'PackedVectors: mode_sizes has 2 sizes, where the array has d = 3 modes',
             lambda: PackedVectors(a, (4, 5))),
            ('P7', ValueError, 'PackedVectors: mode size 2 is 7, outside', lambda: PackedVectors(a, (4, 5, 7))),
            ('K1', TypeError, r'PackedVectors.pack: vectors is the ragged form.*got a PackedVectors \(packed already\)',
             lambda: PackedVectors.pack(PackedVectors(a, (4, 5, 6)))),
            ('K2', TypeError, 'PackedVectors.pack: vectors is the ragged form.*got one array: wrap',
             lambda: PackedVectors.pack(a)),
            ('K3', TypeError, 'PackedVectors.pack: vectors is the ragged form.*got a dict',
             lambda: PackedVectors.pack({})),
            ('K4', TypeError, 'PackedVectors.pack: order is the jet shape',
             lambda: PackedVectors.pack(self.y, order=1)),
            ('K5', ValueError, r'PackedVectors.pack: N = 5 is below the width of vectors\[2\], 6',
             lambda: PackedVectors.pack(self.y, N=5)),
            ('P8', TypeError, r'PackedVectors.allclose: other is a PackedVectors; got a tuple \(ragged\)',
             lambda: PackedVectors(a, (4, 5, 6)).allclose(tuple(self.y))),
            ('P9', ValueError,
             r'PackedVectors.allclose: other has the mode sizes \(4, 5, 5\), where this has \(4, 5, 6\)',
             lambda: PackedVectors(a, (4, 5, 6)).allclose(PackedVectors(a, (4, 5, 5)))),
            ('P9b', ValueError, "PackedVectors.allclose: other's array has shape",
             lambda: PackedVectors(a, (4, 5, 6)).allclose(PackedVectors(a[:, :2], (4, 5, 6)))),
        ]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_every_pack_vectors_refusal_is_in_the_method_s_words(self):
        for bad, kw in (([], {}), ([np.ones(4), 'x'], {}), ([np.ones((2, 4)), np.ones((3, 5))], {}),
                        (self.y, {'N': 2.5}), (self.y, {'N': 4})):
            with self.subTest(case=repr(kw) + str(len(bad))):
                with self.assertRaises((TypeError, ValueError)) as cm:
                    PackedVectors.pack(bad, **kw)
                self.assertTrue(str(cm.exception).startswith('PackedVectors.pack: '), str(cm.exception))

    def test_allclose_is_the_norm_test_on_the_real_slots(self):
        p = PackedVectors.pack(self.y)
        q = junked(PackedVectors.pack([v + 1e-9 for v in self.y], N=8))
        diff = np.sqrt(sum(np.sum((u - v) ** 2) for u, v in zip(self.y, q.unpack())))
        ref = max(np.sqrt(sum(np.sum(u ** 2) for u in self.y)), np.sqrt(sum(np.sum(v ** 2) for v in q.unpack())))
        for rtol in (1e-12, 1e-6):
            with self.subTest(rtol=rtol):
                self.assertEqual(bool(p.allclose(q, rtol=rtol)), bool(diff <= rtol * ref))
                self.assertEqual(bool(junked(p).allclose(q, rtol=rtol)), bool(diff <= rtol * ref))   # junk in both
        self.assertEqual(np.shape(p.allclose(q)), ())
        self.assertTrue(p.corewise_equal(PackedVectors.pack(self.y)))
        self.assertFalse(p.corewise_equal(junked(PackedVectors.pack(self.y))))   # the padding differs
        self.assertFalse(p.corewise_equal(tuple(self.y)))

    def test_pickle(self):
        p = junked(PackedVectors.pack(self.y))
        q = pickle.loads(pickle.dumps(p))
        self.assertTrue(p.corewise_equal(q))

    @unittest.skipUnless(jax_available, 'jax')
    def test_jax(self):
        import jax
        p = PackedVectors.pack(self.y)
        f = jax.jit(lambda v: v)
        self.assertEqual(f(p).mode_sizes, (4, 5, 6))
        f(PackedVectors.pack([v + 1.0 for v in self.y]))
        self.assertEqual(f._cache_size(), 1)                           # the same sizes: one compilation key
        f(PackedVectors(p.array, (4, 5, 5)))
        self.assertEqual(f._cache_size(), 2)                           # other sizes: another
        self.assertTrue(bool(jax.jit(lambda u, v: u.allclose(v))(p, p)))
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        ww = PackedVectors.pack(jets(x.shape, (7,), (), self.rng))
        out = jax.eval_shape(lambda u, q: u.probe(q), ux, ww)
        self.assertEqual((out.mode_sizes, tuple(out.array.shape)), ((4, 5, 6), (3, 7, 6)))
        mapped = jax.vmap(lambda v: v.array.sum(), in_axes=1)(p)        # the whole object: the axis after the modes
        self.assertTrue(np.allclose(np.asarray(mapped), p.array.sum(axis=(0, 2)), rtol=1e-5))     # float32 under jax
        with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):
            jax.vmap(lambda v: v.array.sum(), in_axes=(PackedVectors(1, (4, 5, 6)),))(p)

    @unittest.skipUnless(jax_available, 'jax')
    def test_vmap_reads_the_structure_and_a_real_rebuild_is_checked(self):
        '''jax may rebuild a pytree with placeholder leaves to read its structure (on every ``vmap`` in older jax):
        both classes' ``vmap`` runs, what comes out is a checked object of real arrays, and a real rebuild of a wrong
        shape is still refused, as is a ``tree_map`` to anything that is not one of jax's placeholders.'''
        import jax
        p = PackedVectors.pack(self.y)
        batch = fitting.LeastSquaresBatch('probe', (), self.y, [2.0 * v for v in self.y]).pack()
        s = np.arange(4.0)
        for label, objects in (('PackedVectors', p), ('batch', batch)):
            with self.subTest(case=label, axes='(None, 0)'):                     # the object held, s mapped
                out = jax.vmap(lambda o, si: si * sum(a.sum() for a in jax.tree_util.tree_leaves(o)),
                               in_axes=(None, 0))(objects, s)
                total = sum(np.sum(a) for a in jax.tree_util.tree_leaves(objects))
                self.assertTrue(np.allclose(np.asarray(out), s * total, rtol=1e-5))
            with self.subTest(case=label, axes='1'):                             # the object mapped on W
                out = jax.vmap(lambda o: o, in_axes=1, out_axes=1)(objects)
                self.assertIs(type(out), type(objects))
                leaves = jax.tree_util.tree_leaves(out)
                self.assertTrue(leaves and all(hasattr(a, 'shape') for a in leaves))   # real arrays, not placeholders
                for a, b in zip(leaves, jax.tree_util.tree_leaves(objects)):
                    self.assertTrue(np.allclose(np.asarray(a), b, rtol=1e-6))
            with self.subTest(case=label, rebuild='a wrong shape'):              # a real rebuild is checked
                with self.assertRaisesRegex(ValueError, 'PackedVectors: mode size 0 is 4, outside'):
                    jax.tree_util.tree_map(lambda a: a[..., :2], objects)
            for rebuild, to in (('shapes', lambda a: a.shape), ('a list', lambda a: [1, 2]), ('None', lambda a: None)):
                with self.subTest(case=label, rebuild=rebuild):                  # not a placeholder: checked
                    with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):
                        jax.tree_util.tree_map(to, objects)
        with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):  # the per-leaf in_axes form
            PackedVectors(1, (4, 5, 6))

    @unittest.skipUnless(jax_available, 'jax')
    def test_an_in_axes_that_does_not_match_meets_jax_s_own_error(self):
        '''Current jax words the error from the object rebuilt with its own placeholder, ``PytreeLeaf``, which
        the rebuild lets through unchecked: the user reads jax's message, not the library's.'''
        import jax
        placeholder = []                                # what this jax rebuilds a tree from to word a bad in_axes
        Spy = type('Spy', (), {})
        jax.tree_util.register_pytree_node(Spy, lambda o: ((0.0,), None),
                                           lambda aux, leaves: placeholder.append(type(leaves[0]).__name__) or Spy())
        with self.assertRaises(ValueError):
            jax.vmap(lambda o: 0.0, in_axes=([0],))(Spy())
        if 'PytreeLeaf' not in placeholder:             # older jax (0.4.30) rebuilds from object() and formats it
            self.skipTest('this jax words a bad in_axes from object(), not from its PytreeLeaf')
        p = PackedVectors.pack(self.y)
        batch = fitting.LeastSquaresBatch('probe', (), self.y, [2.0 * v for v in self.y]).pack()
        for label, objects in (('PackedVectors', p), ('batch', batch)):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, 'specification must be a tree prefix of the corresponding'):
                    jax.vmap(lambda o: o, in_axes=([0],))(objects)


class TestEveryUniformMethod(unittest.TestCase):
    '''Each method given PackedVectors with junk in their padding, against the ragged layer on the unpacked operands.'''

    def cases(self):
        rng = np.random.default_rng(1)
        for order in ((), (1,)):
            for W in ((), (3,), (2, 3)):
                for C, N in (((), None), ((2,), None), ((), 8)):
                    x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
                    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N) if N else ut3.UniformTuckerTensorTrain.from_t3(x)
                    ww = jets(x.shape, W, order, rng)
                    yield (repr(order), repr(W), repr(C), repr(N)), x, ux, ww, order, rng

    def blocks_equal(self, uniform, ragged, x):
        '''The uniform gradient pair against the ragged one, block by block on the real slots.'''
        for i, (gB, gG) in enumerate(zip(ragged[0], ragged[1])):
            self.assertTrue(close(uniform[0][i][..., :gB.shape[-2], :gB.shape[-1]], gB))
            self.assertTrue(close(uniform[1][i][..., :gG.shape[-3], :gG.shape[-2], :gG.shape[-1]], gG))

    def test_ut3_methods(self):
        for label, x, ux, ww, order, rng in self.cases():
            pw = junked(PackedVectors.pack(ww, N=ux.N, order=order))
            F = tuple(n + 1 for n in order)
            with self.subTest(case=label, method='probe'):
                z = ux.probe(pw, order)
                self.assertEqual(z.mode_sizes, x.shape)
                self.assertTrue(padding_is_zero(z))
                for a, b in zip(z.unpack(), x.probe(ww, order)):
                    self.assertTrue(close(a, b))
                if order == () and x.stack_shape == ():
                    dense = x.to_dense()
                    self.assertTrue(close(z.unpack()[0], np.einsum('ijk,...j,...k->...i', dense, ww[1], ww[2])))
            with self.subTest(case=label, method='apply'):
                self.assertTrue(close(ux.apply(pw, order), x.apply(ww, order)))
            zr = x.probe(ww, order)
            c = [rng.standard_normal(np.shape(a)) for a in zr]
            pc = junked(PackedVectors.pack(c, N=ux.N))
            with self.subTest(case=label, method='probe_corewise_transpose'):
                self.blocks_equal(ux.probe_corewise_transpose(pw, pc, order),
                                  x.probe_corewise_transpose(ww, c, order), x)
            ca = rng.standard_normal(np.shape(x.apply(ww, order)))
            with self.subTest(case=label, method='apply_corewise_transpose'):
                self.blocks_equal(ux.apply_corewise_transpose(pw, ca, order),
                                  x.apply_corewise_transpose(ww, ca, order), x)
            dx = t3.TuckerTensorTrain.randn(x.shape, x.tucker_ranks, x.tt_ranks, stack_shape=x.stack_shape)
            ud = ut3.UniformTuckerTensorTrain.from_t3(dx, N=ux.N)
            dirs_u, dirs_r = (ud.data[0], ud.data[1]), dx.data
            with self.subTest(case=label, method='probe_corewise_tangent'):
                z = ux.probe_corewise_tangent(pw, dirs_u, order)
                self.assertTrue(padding_is_zero(z) and z.mode_sizes == x.shape)
                for a, b in zip(z.unpack(), x.probe_corewise_tangent(ww, dirs_r, order)):
                    self.assertTrue(close(a, b))
            with self.subTest(case=label, method='apply_corewise_tangent'):
                self.assertTrue(close(ux.apply_corewise_tangent(pw, dirs_u, order),
                                      x.apply_corewise_tangent(ww, dirs_r, order)))
            with self.subTest(case=label, method='probe_corewise_hessian'):
                self.blocks_equal(ux.probe_corewise_hessian(pw, pc, dirs_u, order),
                                  x.probe_corewise_hessian(ww, c, dirs_r, order), x)
            with self.subTest(case=label, method='apply_corewise_hessian'):
                self.blocks_equal(ux.apply_corewise_hessian(pw, ca, dirs_u, order),
                                  x.apply_corewise_hessian(ww, ca, dirs_r, order), x)

    def test_unscale_coordinates(self):
        rng = np.random.default_rng(2)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        scales = [10.0 ** rng.standard_normal(n) for n in x.shape]
        for N in (6, 8):
            with self.subTest(N=N):
                ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N)
                out = ux.unscale_coordinates(junked(PackedVectors.pack(scales, N=N)))
                self.assertTrue(close(out.to_dense(), x.unscale_coordinates(scales).to_dense()))

    def test_ut3tangent_methods(self):
        rng = np.random.default_rng(3)
        for order in ((), (1,)):
            for W in ((), (3,)):
                x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
                ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7)
                v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))
                vr = v.to_t3tangent()
                ww = jets(x.shape, W, order, rng)
                pw = junked(PackedVectors.pack(ww, N=7, order=order))
                label = (repr(order), repr(W))
                with self.subTest(case=label, method='probe'):
                    z = v.probe(pw, order)
                    self.assertTrue(padding_is_zero(z) and z.mode_sizes == x.shape)
                    for a, b in zip(z.unpack(), vr.probe(ww, order)):
                        self.assertTrue(close(a, b))
                with self.subTest(case=label, method='apply'):
                    self.assertTrue(close(v.apply(pw, order), vr.apply(ww, order)))
                c = [rng.standard_normal(np.shape(a)) for a in vr.probe(ww, order)]
                with self.subTest(case=label, method='probe_transpose'):
                    got = ut3m.UT3Tangent.probe_transpose(v.frame, pw, junked(PackedVectors.pack(c, N=7)), order)
                    want = t3m.T3Tangent.probe_transpose(vr.frame, ww, c, order)
                    self.assertTrue(close(got.to_dense(), want.to_dense()))
                ca = rng.standard_normal(np.shape(vr.apply(ww, order)))
                with self.subTest(case=label, method='apply_transpose'):
                    got = ut3m.UT3Tangent.apply_transpose(v.frame, pw, ca, order)
                    want = t3m.T3Tangent.apply_transpose(vr.frame, ww, ca, order)
                    self.assertTrue(close(got.to_dense(), want.to_dense()))

    def test_mode_sizes_and_width_compared(self):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))
        other = PackedVectors.pack([np.ones((3, n)) for n in (4, 5, 5)])
        wide = PackedVectors.pack([np.ones((3, n)) for n in (4, 5, 6)], N=8)
        rows = [('U4', ValueError,
                 r'UniformTuckerTensorTrain.probe: ww has the mode sizes \(4, 5, 5\), where this tensor '
                 r'has the shape \(4, 5, 6\)', lambda: ux.probe(other)),
                ('U5', ValueError,
                 'UniformTuckerTensorTrain.apply: ww is packed to N = 8, where this tensor is padded to '
                 'N = 6', lambda: ux.apply(wide)),
                ('U4t', ValueError, 'UT3Tangent.probe: ww has the mode sizes .* where this tangent has',
                 lambda: v.probe(other)),
                ('U5f', ValueError, 'UT3Tangent.apply_transpose: ww is packed to N = 8, where the frame is padded',
                 lambda: ut3m.UT3Tangent.apply_transpose(v.frame, wide, np.ones(3))),
                ('U6', ValueError, r'UniformTuckerTensorTrain.unscale_coordinates: scales has shape \(3, 2, 6\)',
                 lambda: ux.unscale_coordinates(PackedVectors(np.ones((3, 2, 6)), (4, 5, 6))))]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()


class TestTheFrontendBatch(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        self.ww = jets(self.x.shape, (10,), (), self.rng)
        self.y = self.x.probe(self.ww)
        self.full = [self.rng.uniform(1, 2, (10, n)) for n in self.x.shape]
        self.bw = self.rng.uniform(1, 2, 3)
        self.batch = fitting.LeastSquaresBatch('probe', (), self.ww, self.y, block_weight=self.bw,
                                               full_weight=self.full)

    def test_pack_against_hand_packing_and_unpack_round_trips(self):
        for N in (None, 9):
            with self.subTest(N=repr(N)):
                p = self.batch.pack(N=N)
                width = 6 if N is None else N
                for name, ragged in (('sample', self.ww), ('y', self.y), ('full_weight', self.full)):
                    member = getattr(p, name)
                    self.assertIsInstance(member, PackedVectors)
                    self.assertEqual(member.mode_sizes, (4, 5, 6))
                    self.assertTrue(np.array_equal(member.array, hand_pack(ragged, width)))
                self.assertIs(p.block_weight, self.bw)
                back = junked_batch(p).unpack()
                for name, ragged in (('sample', self.ww), ('y', self.y), ('full_weight', self.full)):
                    for a, b in zip(getattr(back, name), ragged):
                        self.assertTrue(np.array_equal(a, b))
                again = back.pack(N=N)
                self.assertTrue(again.y.corewise_equal(p.y))                  # zero padding where p's held junk

    def test_jets_of_sizes_differing_by_mode_and_y_only(self):
        ww = jets(self.x.shape, (4,), (1,), self.rng)
        y = self.x.probe(ww, (1,))
        p = fitting.LeastSquaresBatch('probe', (1,), ww, y).pack()
        back = p.unpack()
        self.assertTrue(np.array_equal(back.sample[1][0], ww[1][0]) and not np.any(back.sample[1][1]))
        for only in (dict(y=y), dict(full_weight=[np.ones((2, 1, n)) for n in self.x.shape])):
            with self.subTest(member=sorted(only)[0]):
                b = fitting.LeastSquaresBatch('probe', (1,), None, only.get('y'), full_weight=only.get('full_weight'))
                packed = b.pack()
                member = packed.y if 'y' in only else packed.full_weight
                self.assertEqual((member.mode_sizes, member.N), ((4, 5, 6), 6))
                ragged = packed.unpack()
                for a, c in zip(ragged.y if 'y' in only else ragged.full_weight, next(iter(only.values()))):
                    self.assertTrue(np.array_equal(a, c))

    def test_entries_index(self):
        index = tuple(self.rng.integers(0, n, 7) for n in self.x.shape)
        b = fitting.LeastSquaresBatch('entries', (), index, self.x.entries(index))
        p = b.pack()
        self.assertTrue(np.array_equal(p.sample, np.stack(index)))
        self.assertEqual(repr(p), "t3toolbox.fitting.LeastSquaresBatch(kind='entries', order=(), packed)")
        back = p.unpack()
        self.assertIsInstance(back.sample, tuple)
        self.assertTrue(all(np.array_equal(a, c) for a, c in zip(back.sample, index)))
        self.assertIs(back.y, p.y)

    def test_take_n_measurements_and_data_metric(self):
        p = junked_batch(self.batch.pack())
        idx = np.array([7, 2, 5])
        got = p.take(idx)
        self.assertEqual(p.n_measurements, 10)
        self.assertEqual(got.minibatch_scale, 10 / 3)
        self.assertTrue(np.array_equal(got.drawn_indices, idx))
        for a, c in zip(got.y.unpack(), self.y):
            self.assertTrue(np.array_equal(a, c[idx]))
        r = junked(PackedVectors.pack([self.rng.standard_normal((10, n)) for n in self.x.shape]))
        m = p.data_metric(r)
        self.assertTrue(padding_is_zero(m) and m.mode_sizes == (4, 5, 6))
        for i, (a, ri) in enumerate(zip(m.unpack(), r.unpack())):
            self.assertTrue(close(a, self.bw[i] ** 2 * self.full[i] ** 2 * ri))
        ragged_m = self.batch.data_metric(list(r.unpack()))
        for a, c in zip(m.unpack(), ragged_m):
            self.assertTrue(close(a, c))

    def test_check_gives_one_verdict_for_a_batch_and_its_packed_form(self):
        bad_y = [a[:9] for a in self.y]                                 # W of 9 against a sample of 10
        cases = [('good', self.batch), ('bad y', dc.replace(self.batch, y=bad_y)),
                 ('bad block', dc.replace(self.batch, block_weight=np.ones(4)))]
        for label, b in cases:
            with self.subTest(case=label):
                verdicts = []
                for batch in (b, b.pack()):
                    try:
                        batch.check(self.x.shape)
                        verdicts.append(None)
                    except (TypeError, ValueError) as e:
                        verdicts.append((type(e), str(e)))
                self.assertEqual(verdicts[0], verdicts[1])
        with self.assertRaisesRegex(ValueError, r't3toolbox.fitting.LeastSquaresBatch.check: the batch has the mode '
                                                r'sizes \(4, 5, 6\), where shape is \(4, 5, 7\)'):
            self.batch.pack().check((4, 5, 7))

    def test_the_refusals(self):
        W = 't3toolbox.fitting.LeastSquaresBatch'
        p = self.batch.pack()
        y_other = PackedVectors.pack([np.zeros((10, n)) for n in (4, 5, 5)])
        y_wide = PackedVectors.pack(self.y, N=8)
        rows = [
            ('B0', ValueError, W + ": unknown kind 'probes'", lambda: fitting.LeastSquaresBatch('probes', (), self.ww)),
            ('B1', TypeError,
             W + ': the sample of the probe kind is a tuple or a list of d arrays .*got one bare array',
             lambda: fitting.LeastSquaresBatch('probe', (), p.sample.array)),
            ('B2', TypeError, W + ': the index of the entries kind .*got a PackedVectors',
             lambda: fitting.LeastSquaresBatch('entries', (), p.sample)),
            ('B3', TypeError, W + r': the data y of the apply kind is one array .*got a tuple \(ragged\)',
             lambda: fitting.LeastSquaresBatch('apply', (), self.ww, (np.zeros(10),))),
            ('B4', TypeError,
             W + ': the per-mode members of a batch are in one form; got the sample ragged, the data y '
             'packed', lambda: fitting.LeastSquaresBatch('probe', (), self.ww, p.y)),
            ('B5', ValueError, W + r': the data y has the mode sizes \(4, 5, 5\), where the sample has \(4, 5, 6\)',
             lambda: fitting.LeastSquaresBatch('probe', (), p.sample, y_other)),
            ('B6', ValueError, W + ': the data y is packed to N = 8, where the sample is packed to N = 6',
             lambda: fitting.LeastSquaresBatch('probe', (), p.sample, y_wide)),
            ('B7', TypeError, W + '.pack: this batch is packed already', lambda: p.pack()),
            ('B7u', TypeError, W + '.unpack: this batch is ragged already', lambda: self.batch.unpack()),
            ('B7n', ValueError, W + r'.pack: this batch has no per-mode member \(no sample\): there is nothing to pack',
             lambda: fitting.LeastSquaresBatch('apply', (), None, np.zeros(3)).pack()),
            ('B7nu', ValueError, W + '.unpack: this batch has no per-mode member',
             lambda: fitting.LeastSquaresBatch('apply', (), None, np.zeros(3)).unpack()),
            ('B8', ValueError, W + r'.pack: y \(mode 1\) has the mode size 6, where the sample has 5',
             lambda: fitting.LeastSquaresBatch('probe', (), self.ww, [self.y[0], np.zeros((10, 6)), self.y[2]]).pack()),
            ('B9', TypeError, W + '.data_metric: r is a PackedVectors', lambda: p.data_metric(list(self.y))),
            ('B10', ValueError, W + r'.data_metric: r has the mode sizes \(4, 5, 5\), where the batch has',
             lambda: p.data_metric(y_other)),
            ('B11', TypeError,
             W + r'.data_metric: r is in the form of the batch \(ragged: a tuple or a list of d arrays\); '
             'got a PackedVectors', lambda: self.batch.data_metric(p.y)),
            ('B13', TypeError, W + ': == is not defined', lambda: p == p.take(np.arange(2))),
        ]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_where_it_enters_packed(self):
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        oracle = fitting.LeastSquaresOracle()
        p = self.batch.pack()
        model = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, p, ux)
        ragged = fitting.local_model(t3m.MANIFOLD, oracle, self.batch, self.x)
        self.assertTrue(close(model.objective_value, ragged.objective_value))
        rows = [('E3', ValueError,
                 r'local_model: the batch has the mode sizes \(4, 5, 6\), where the point has the shape',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, p,
                                             ut3.UniformTuckerTensorTrain.from_t3(
                                                 t3.TuckerTensorTrain.randn((4, 5, 7), (2, 3, 2), (1, 2, 2, 1))))),
                ('E4', ValueError, 'local_model: the batch is packed to N = 9, where the point is padded to N = 6',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, self.batch.pack(N=9), ux)),
                ('E5', TypeError, 'local_model: a TuckerTensorTrain takes a ragged batch; the batch is packed',
                 lambda: fitting.local_model(t3m.MANIFOLD, oracle, p, self.x)),
                ('checked at entry', ValueError,                                 # the batch's check, not the engine's
                 r'the data y of the probe kind \(mode 0\) has shape \(9, 4\); it is of the type of z',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle,
                                             dc.replace(self.batch, y=[a[:9] for a in self.y]).pack(), ux))]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_repr_and_data(self):
        self.assertEqual(repr(self.batch), "t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)")
        p = self.batch.pack()
        self.assertEqual(repr(p), "t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, "
                                  "mode_sizes=(4, 5, 6), N=6)")
        self.assertIs(type(p.data), fb.LeastSquaresBatch)
        self.assertEqual(repr(p.data), "t3toolbox.backend.fitting.LeastSquaresBatch(kind='probe', order=(), packed)")
        self.assertIs(p.data.sample, p.sample.array)

    @unittest.skipUnless(jax_available, 'jax')
    def test_pytree(self):
        import jax
        p = self.batch.pack()
        f = jax.jit(lambda b: b.data_metric(b.y))
        out = f(p)
        self.assertEqual(out.mode_sizes, (4, 5, 6))
        f(fitting.LeastSquaresBatch('probe', (), [w + 1.0 for w in self.ww], self.y, block_weight=self.bw,
                                    full_weight=self.full).pack())
        self.assertEqual(f._cache_size(), 1)
        back = jax.jit(lambda b: b.unpack())(p)
        self.assertTrue(all(np.allclose(np.asarray(a), c, rtol=1e-5) for a, c in zip(back.y, self.y)))   # float32
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        shape = jax.eval_shape(lambda u, b: fitting.local_model(ut3m.UNIFORM_COREWISE, fitting.LeastSquaresOracle(),
                                                                b, u).objective_value, ux, p)
        self.assertEqual(tuple(shape.shape), ())


def junked_batch(p):
    '''A packed frontend batch with JUNK in the padding of its PackedVectors members.'''
    return dc.replace(p, **{name: junked(getattr(p, name)) for name in ('sample', 'y', 'full_weight')
                            if isinstance(getattr(p, name), PackedVectors)})


class TestTheCustomLossWalk(unittest.TestCase):

    def test_the_walk(self):
        rng = np.random.default_rng(5)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        ww = jets(x.shape, (8,), (), rng)
        y = [a + 0.1 * rng.standard_normal(a.shape) for a in x.probe(ww)]

        def loss_gradient(z, y):                       # a relative misfit, kept finite in the padding (np.where)
            yy = np.where(y != 0, y, 1.0)
            return (z - y) / yy ** 2

        ww_p = PackedVectors.pack(ww)                          # once
        y_p = PackedVectors.pack(y)
        z = ux.probe(ww_p)                                     # PackedVectors; mode sizes checked against ux.shape
        c = dc.replace(z, array=loss_gradient(z.array, y_p.array))    # any array computation
        g = ux.probe_corewise_transpose(ww_p, c)               # the gradient blocks
        gr = x.probe_corewise_transpose(ww, list(c.unpack()))
        for i, (gB, gG) in enumerate(zip(*gr)):
            self.assertTrue(close(g[0][i][:gB.shape[0], :gB.shape[1]], gB))
            self.assertTrue(close(g[1][i][:gG.shape[0], :gG.shape[1], :gG.shape[2]], gG))


if __name__ == '__main__':
    unittest.main()
