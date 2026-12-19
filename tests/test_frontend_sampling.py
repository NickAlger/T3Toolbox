# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The frontend sampling methods (graded messages, P13a): the merged signatures on the four classes and the six new
corewise methods of the two tensor-train classes.

- **each method is its backend function** with ``self.data`` (or the frame's), at ``order = ()`` and ``(2,)``;
- **the frontend's checks:** ``packing.check_vectors`` / ``check_index`` through every method (the wrong number of
  modes, a mismatched ``W``, too few axes for the jet shape, an integer ``order``, a non-integer index); a packed sample
  on the uniform classes is the engine's; a direction is a pair of core sequences (or two supercores) and anything else
  raises a ``TypeError``; a nested-list index is converted;
- **the new corewise methods:** the Hessian is symmetric, and is the derivative of the corewise transpose along the
  direction, by a polynomial-exact quotient (``J^T c`` is a polynomial of degree at most ``2d - 1`` in the cores
  along a line, so a fit on ``2d`` points is exact to rounding); the uniform ones mirror the sample's form and read
  no padding;
- **the sum flag:** ``False`` keeps ``W``, and summed over it is the default;
- **a guard on the test design:** at ``d = 3`` the probe corewise and ambient transposes with ``ww`` and the residual
  swapped give different numbers, so no call-site test here rests on a symmetric problem.

numpy only (jax dispatch is ``tests/test_dispatch.py``'s).
"""
import inspect
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
from t3toolbox.backend.sampling import apply as bapply
from t3toolbox.backend.sampling import entries as bentries
from t3toolbox.backend.sampling import probing
import _corewise as _cwd

STRUCT = ((4, 5, 3), (2, 3, 2), (1, 2, 2, 1))
W = (3,)
KINDS = ('probe', 'apply', 'entries')
MODULES = {'probe': probing, 'apply': bapply, 'entries': bentries}
TO_DERIVATIVES = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}


def leaves(x):
    if isinstance(x, (tuple, list)):
        return [a for item in x for a in leaves(item)]
    return [np.asarray(x)]


def relerr(a, b):
    num = np.sqrt(sum(np.sum((p - q) ** 2) for p, q in zip(leaves(a), leaves(b))))
    return float(num / max(np.sqrt(sum(np.sum(q ** 2) for q in leaves(b))), 1e-300))


def dot(a, b):
    return float(sum(np.vdot(p, q) for p, q in zip(leaves(a), leaves(b))))


def sample_of(kind, rng, order=(), shape=STRUCT[0]):
    if kind == 'entries':
        return np.stack([rng.integers(0, N, size=W) for N in shape])
    ww = [rng.standard_normal(W + (N,)) for N in shape]
    return ww if order == () else list(jets.affine_jet(ww, [rng.standard_normal(W + (N,)) for N in shape]))


def residual_like(kind, rng, z):
    return [rng.standard_normal(np.shape(a)) for a in z] if kind == 'probe' else rng.standard_normal(np.shape(z))


def okw(kind, order):
    return {} if kind == 'entries' else {'order': order}


class Fixture(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(31)
        np.random.seed(31)
        self.x = t3.TuckerTensorTrain.randn(*STRUCT)
        self.y = t3.TuckerTensorTrain.randn(*STRUCT)                    # a direction of the cores' shapes
        self.frame = t3m.MANIFOLD.base_point(self.x).frame
        self.v = t3m.MANIFOLD.randn(self.frame, entrywise=True)
        self.xu = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=6, n=4, r=4)
        self.yu = ut3.UniformTuckerTensorTrain.from_t3(self.y, N=6, n=4, r=4)
        self.vu = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(self.xu).frame, entrywise=True)


class TestEachMethodIsItsBackendFunction(Fixture):

    def test_the_tensor_train(self):
        x, y = self.x, self.y
        for kind in KINDS:
            m = MODULES[kind]
            for order in ([(), (2,)] if kind != 'entries' else [()]):
                with self.subTest(kind=kind, order=order):
                    s, kw = tuple(sample_of(kind, self.rng, order)), okw(kind, order)
                    z = getattr(x, kind)(s, **kw)
                    self.assertEqual(relerr(z, getattr(m, 't3_%s' % kind)(x.data, s, **kw)), 0.0)
                    c = residual_like(kind, self.rng, z)
                    pairs = [
                        (getattr(x, '%s_corewise_tangent' % kind)(s, _cwd.direction(x, y.data), **kw),
                         getattr(m, 't3_%s_corewise_tangent' % kind)(x.data, s, y.data, **kw)),
                        (getattr(x, '%s_corewise_transpose' % kind)(s, c=c, **kw).coordinates,
                         getattr(m, 't3_%s_corewise_transpose' % kind)(x.data, s, c, **kw)),
                        (getattr(x, '%s_corewise_hessian' % kind)(s, c=c, core_directions=_cwd.direction(x, y.data), **kw).coordinates,
                         getattr(m, 't3_%s_corewise_hessian' % kind)(x.data, s, c, y.data, **kw)),
                    ]
                    for got, ref in pairs:
                        self.assertEqual(relerr(got, ref), 0.0)

    def test_the_tangent(self):
        v, fd = self.v, self.frame.data
        for kind in KINDS:
            m = MODULES[kind]
            for order in ([(), (2,)] if kind != 'entries' else [()]):
                with self.subTest(kind=kind, order=order):
                    s, kw = tuple(sample_of(kind, self.rng, order)), okw(kind, order)
                    Jp = getattr(v, kind)(s, **kw)
                    self.assertEqual(relerr(Jp, getattr(m, 'tv_%s' % kind)(fd, v.coordinates, s, **kw)), 0.0)
                    c = residual_like(kind, self.rng, Jp)
                    t = getattr(self.frame, '%s_transpose' % kind)(s, c=c, **kw)
                    self.assertIsInstance(t, bvf.T3Cotangent)
                    self.assertEqual(relerr(t.coordinates, getattr(m, 'tv_%s_transpose' % kind)(fd, s, c, **kw)), 0.0)

    def test_the_uniform_classes(self):
        """Against the ragged methods on the real parts: the packed sample as a ``PackedVectors`` (probe returns
        one); the ragged sample of probe and apply refused by the uniform methods (U1, naming the fix)."""
        xu, yu, x, y = self.xu, self.yu, self.x, self.y
        for kind in KINDS:
            for order in ([(), (2,)] if kind != 'entries' else [()]):
                s, kw = sample_of(kind, self.rng, order), okw(kind, order)
                forms = [('ragged', s)] + ([] if kind == 'entries' else
                                           [('packed', packing.pack_vectors(s, 6, len_P=len(order)))])
                for form, su in forms:
                    if form == 'packed':                     # the uniform frontend's form: a PackedVectors
                        su = ut3.PackedVectors(su, x.shape)
                    with self.subTest(kind=kind, order=order, sample=form):
                        for name, args in (('', ()), ('_corewise_tangent', (None,))):
                            ref = getattr(x, kind + name)(tuple(s), *([_cwd.direction(x, y.data)] if args else []), **kw)
                            call = lambda: getattr(xu, kind + name)(su, *([_cwd.direction(xu, yu.data[:2])] if args else []), **kw)
                            if kind != 'entries' and form == 'ragged':        # the old form: refused (U1)
                                with self.assertRaisesRegex(TypeError, r'^UniformTuckerTensorTrain\.%s: ww must be a '
                                                                       r'PackedVectors; got a (list|tuple) .*\n.*pack it '
                                                                       r'once with PackedVectors\.pack\(ww, N=6'
                                                                       % (kind + name)):
                                    call()
                                continue
                            got = call()
                            if kind == 'probe':
                                self.assertIsInstance(got, ut3.PackedVectors)
                                got = got.unpack()
                            self.assertLess(relerr(got, ref), 1e-12)


def qualified(label):
    """The method a label of ``TestTheChecks.methods`` names, as its refusals start: 'UT3.probe' is
    UniformTuckerTensorTrain.probe."""
    return label.replace('UT3.', 'UniformTuckerTensorTrain.', 1).replace('TT.', 'TuckerTensorTrain.', 1)


class TestTheChecks(Fixture):

    def methods(self, kind, order=()):
        """Every frontend method of the kind that takes a sample, as a function of the sample."""
        x, xu, v, vu, fr = self.x, self.xu, self.v, self.vu, self.frame
        kw = okw(kind, order)
        c = np.zeros(W) if kind != 'probe' else [np.zeros(W + (N,)) for N in STRUCT[0]]
        T = bvf.T3Frame
        out = {
            'TT.%s' % kind: lambda s: getattr(x, kind)(s, **kw),
            'TT.%s_corewise_tangent' % kind: lambda s: getattr(x, kind + '_corewise_tangent')(s, _cwd.direction(x, self.y.data), **kw),
            'TT.%s_corewise_transpose' % kind: lambda s: getattr(x, kind + '_corewise_transpose')(s, c=c, **kw),
            'TT.%s_corewise_hessian' % kind: lambda s: getattr(x, kind + '_corewise_hessian')(
                s, c=c, core_directions=_cwd.direction(x, self.y.data), **kw),
            'T3Tangent.%s' % kind: lambda s: getattr(v, kind)(s, **kw),
            'T3Frame.%s_transpose' % kind: lambda s: getattr(T, kind + '_transpose')(fr, s, c=c, **kw),
            'UT3.%s' % kind: lambda s: getattr(xu, kind)(s, **kw),
            'UT3Tangent.%s' % kind: lambda s: getattr(vu, kind)(s, **kw),
        }
        return out

    def test_a_malformed_sample_raises(self):
        """A malformed sample is refused by every method. The ragged methods refuse a malformed ragged sample with a
        ``ValueError``. The uniform methods take one form (a ``PackedVectors``; an index, one array), so a ragged
        sample meets its container first (a ``TypeError`` naming the fix), and a malformation that survives packing
        reaches the engine (its words)."""
        for kind in ('probe', 'apply'):
            good = sample_of(kind, self.rng)
            bad = {
                'd - 1 modes': good[:2],
                'a mismatched W': [good[0], good[1][:2], good[2]],
                'too few axes for the jet shape': good,           # with order (1, 1): two jet axes, W, the mode
            }
            for label, s in bad.items():
                order = (1, 1) if label.startswith('too few') else ()
                for name, call in self.methods(kind, order).items():
                    with self.subTest(case=label, method=name):
                        if name.startswith('UT3'):                  # the container first
                            with self.assertRaisesRegex(TypeError, r'^%s: ww must be a PackedVectors; got a (list|tuple) '
                                                                   r'.*\n.*: pack it once' % qualified(name)):
                                call(s)
                        else:
                            with self.assertRaises(ValueError):
                                call(s)
            packed = ut3.PackedVectors.pack(good, N=self.xu.N)       # survives packing: too few axes for (1, 1)
            for name, call in self.methods(kind, (1, 1)).items():
                if name.startswith('UT3'):
                    with self.subTest(case='packed, too few axes for the jet shape', method=name):
                        with self.assertRaisesRegex(ValueError, r'^%s: ww\.array has shape \(3, 3, 6\): 3 axes, where '
                                                                r'its pattern needs at least 4: F_in has 2 axes'
                                                                % qualified(name)):
                            call(packed)
        idx = sample_of('entries', self.rng)
        parse = {'d - 1 rows': r'^%s: index and self\.(frame\.down_)?tucker_supercore disagree on d\.',
                 'a float index': r'^%s: index must have an int dtype; got float64'}
        for label, s in {'d - 1 rows': idx[:2], 'a float index': idx.astype(float)}.items():
            for name, call in self.methods('entries').items():
                with self.subTest(case=label, method=name):
                    if name.startswith(('TT.', 'T3Tangent.', 'T3Frame.')):   # ragged: one array refused, then the row's rule
                        with self.assertRaises(TypeError):
                            call(s)
                        with self.assertRaises(ValueError):
                            call(tuple(s))
                    else:                                           # uniform: the tuple refused, then the array's rule
                        with self.assertRaisesRegex(TypeError, r'^%s: index must be one array whose first axis is the '
                                                               r'modes \(the uniform form\); got a tuple .*\n.*'
                                                               r'packing\.pack_index\(index\)' % qualified(name)):
                            call(tuple(s))
                        with self.assertRaisesRegex(ValueError, parse[label] % qualified(name)):
                            call(s)

    def test_an_integer_order_raises_a_type_error(self):
        ww = sample_of('probe', self.rng)
        for call in (lambda: self.x.probe(ww, 2), lambda: self.x.apply(ww, 2), lambda: self.v.probe(ww, 2),
                     lambda: self.xu.probe(ut3.PackedVectors.pack(ww, N=self.xu.N), 2)):
            with self.assertRaises(TypeError):
                call()

    def test_entries_takes_no_order_and_converts_a_nested_list(self):
        for owner in (t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, bvf.T3Tangent, ubv.UT3Tangent,
                      bvf.T3Frame, ubv.UT3Frame):
            for name in ('entries', 'entries_transpose', 'entries_corewise_transpose', 'entries_corewise_tangent',
                         'entries_corewise_hessian', 'entries_ambient_transpose'):
                if hasattr(owner, name):
                    with self.subTest(owner=owner.__name__, method=name):
                        self.assertNotIn('order', inspect.signature(getattr(owner, name)).parameters)
        idx = sample_of('entries', self.rng)
        as_list = idx.tolist()
        c = self.rng.standard_normal(W)
        uniform = {                                     # the uniform layer takes one array: a nested list is I1
            'UT3.entries': lambda i: self.xu.entries(i),
            'UT3Tangent.entries': lambda i: self.vu.entries(i),
            'UT3Tangent.entries_transpose': lambda i: self.vu.frame.entries_transpose(i, c=c),
            'UT3.entries_corewise_transpose': lambda i: self.xu.entries_corewise_transpose(i, c=c).coordinates,
            'UT3.entries_corewise_tangent': lambda i: self.xu.entries_corewise_tangent(i, _cwd.direction(self.xu, self.yu.data[:2])),
            'UT3.entries_corewise_hessian': lambda i: self.xu.entries_corewise_hessian(i, c, _cwd.direction(self.xu, self.yu.data[:2])).coordinates,
        }
        for name, call in uniform.items():
            with self.subTest(method=name, index='a nested list'):
                who = qualified(name).replace('UT3Tangent.entries_transpose', 'UT3Frame.entries_transpose')
                with self.assertRaisesRegex(TypeError, r'^%s: index must be one array whose first axis is the modes '
                                                       r'\(the uniform form\); got a list .*\n.*packing\.pack_index\(index\)'
                                                       % who):
                    call(as_list)
        pairs = [
            (self.x.entries(as_list), self.x.entries(tuple(idx))),
            (self.v.entries(as_list), self.v.entries(tuple(idx))),
            (self.x.entries_corewise_transpose(as_list, c=c).coordinates, self.x.entries_corewise_transpose(tuple(idx), c=c).coordinates),
            (self.x.entries_corewise_tangent(as_list, _cwd.direction(self.x, self.y.data)), self.x.entries_corewise_tangent(tuple(idx), _cwd.direction(self.x, self.y.data))),
            (t3.TuckerTensorTrain.entries_ambient_transpose(as_list, self.x.shape, c=c),
             t3.TuckerTensorTrain.entries_ambient_transpose(tuple(idx), self.x.shape, c=c)),
            (bvf.T3Frame.entries_transpose(self.frame, as_list, c=c).coordinates,
             bvf.T3Frame.entries_transpose(self.frame, tuple(idx), c=c).coordinates),
            (self.x.entries_corewise_hessian(as_list, c, _cwd.direction(self.x, self.y.data)).coordinates,
             self.x.entries_corewise_hessian(tuple(idx), c, _cwd.direction(self.x, self.y.data)).coordinates),
        ]
        for k, (a, b) in enumerate(pairs):
            with self.subTest(pair=k):
                self.assertEqual(relerr(a, b), 0.0)

    def test_a_direction_is_a_corewise_tangent_of_the_layer(self):
        """A direction in the cores is a corewise tangent of the receiver's layer, of its core shapes: anything else (a
        tensor, a manifold tangent, raw arrays, a covector, the other layer's vector) is a ``TypeError`` naming the class;
        a vector of other core shapes or masks a ``ValueError``."""
        ww = sample_of('probe', self.rng)
        c = [np.zeros(W + (N,)) for N in STRUCT[0]]
        g = self.x.probe_corewise_transpose(ww, c=c)                       # a covector
        dyu = _cwd.direction(self.xu, self.yu.data[:2])
        wrong = {'TuckerTensorTrain': self.y, 'UniformTuckerTensorTrain': self.yu, 'T3Tangent': self.v,
                 'raw core tuples': self.y.data, 'a covector': g, 'the uniform vector': dyu}
        for label, d in wrong.items():
            for name, call in (('tangent', lambda: self.x.probe_corewise_tangent(ww, d)),
                               ('hessian', lambda: self.x.probe_corewise_hessian(ww, c=c, core_directions=d)),
                               ('pushforward', lambda: self.x.pushforward(d))):
                with self.subTest(case=label, method=name):
                    with self.assertRaisesRegex(TypeError, r'(core_directions|v) must be a T3CorewiseTangent'):
                        call()
        uw = ut3.PackedVectors.pack(ww, N=self.xu.N)
        uwrong = {'UniformTuckerTensorTrain': self.yu, 'its supercores': self.yu.data[:2],
                  'the ragged vector': _cwd.direction(self.x, self.y.data),
                  'a covector': self.xu.probe_corewise_transpose(uw, ut3.PackedVectors.pack(c, N=self.xu.N))}
        for label, d in uwrong.items():
            with self.subTest(case=label, method='uniform tangent'):
                with self.assertRaisesRegex(TypeError, r'core_directions must be a UT3CorewiseTangent'):
                    self.xu.probe_corewise_tangent(uw, d)
        other = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))   # other core shapes
        with self.assertRaisesRegex(ValueError, r'^TuckerTensorTrain\.probe_corewise_tangent: core_directions\.coordinates'
                                                r'\.dB\[1\] and self\.tucker_cores\[1\] disagree on n\[1\]\.'):
            self.x.probe_corewise_tangent(ww, _cwd.direction(other, other.data))
        wider = ut3.UniformTuckerTensorTrain.from_t3(self.y, N=6, n=4, r=5)        # other padded widths
        with self.assertRaisesRegex(ValueError, 'padded cores'):
            self.xu.probe_corewise_tangent(uw, _cwd.direction(wider, wider.data[:2]))
        self.x.probe_corewise_tangent(ww, _cwd.direction(self.x, self.y.data))
        self.xu.probe_corewise_tangent(uw, dyu)


class TestTheCorewiseHessianMethods(Fixture):

    def test_symmetric(self):
        """``<y, H z> = <z, H y>``."""
        np.random.seed(32)
        z = t3.TuckerTensorTrain.randn(*STRUCT)
        for kind in KINDS:
            with self.subTest(kind=kind):
                s = tuple(sample_of(kind, self.rng))
                c = residual_like(kind, self.rng, getattr(self.x, kind)(s))
                H = lambda d: getattr(self.x, kind + '_corewise_hessian')(
                    s, c=c, core_directions=_cwd.direction(self.x, d)).coordinates
                self.assertLess(abs(dot(self.y.data, H(z.data)) - dot(z.data, H(self.y.data))),
                                1e-12 * max(abs(dot(self.y.data, H(z.data))), 1.0))

    def test_the_derivative_of_the_transpose_by_an_exact_polynomial_fit(self):
        """``g(t) = J^T c`` at ``x + t y`` is a polynomial of degree at most ``2d - 1`` in ``t``; a fit on ``2d``
        points is exact to rounding, and its slope at 0 is ``H y``."""
        d = len(STRUCT[0])
        ts = np.linspace(-0.5, 0.5, 2 * d)
        for kind in KINDS:
            for order in ([(), (2,)] if kind != 'entries' else [()]):
                with self.subTest(kind=kind, order=order):
                    s, kw = tuple(sample_of(kind, self.rng, order)), okw(kind, order)
                    c = residual_like(kind, self.rng, getattr(self.x, kind)(s, **kw))
                    at = lambda t: t3.TuckerTensorTrain(*[tuple(a + t * b for a, b in zip(p, q))
                                                         for p, q in zip(self.x.data, self.y.data)])
                    G = [leaves(getattr(at(t), kind + '_corewise_transpose')(s, c=c, **kw).coordinates) for t in ts]
                    slope = []
                    for j in range(len(G[0])):
                        stack = np.stack([g[j].ravel() for g in G])                    # (2d, size)
                        coef = np.polynomial.polynomial.polyfit(ts, stack, 2 * d - 1)  # (2d, size)
                        slope.append(coef[1].reshape(G[0][j].shape))
                    H = getattr(self.x, kind + '_corewise_hessian')(
                        s, c=c, core_directions=_cwd.direction(self.x, self.y.data), **kw).coordinates
                    self.assertLess(relerr(H, slope), 1e-9)


class TestTheSumFlag(Fixture):

    def test_unsummed_sums_to_the_default(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                s = sample_of(kind, self.rng)
                c = residual_like(kind, self.rng, getattr(self.x, kind)(tuple(s)))
                su = s if kind == 'entries' else ut3.PackedVectors.pack(s, N=self.xu.N)     # the uniform call's
                cu = ut3.PackedVectors.pack(c, N=self.xu.N) if kind == 'probe' else c
                calls = [          # (the call, the axis of W: 0 on core tuples, 1 on supercores, after d)
                    (lambda f: getattr(self.x, kind + '_corewise_transpose')(tuple(s), c=c,
                                                                            sum_over_samples=f).coordinates, 0),
                    (lambda f: getattr(self.x, kind + '_corewise_hessian')(
                        tuple(s), c=c, core_directions=_cwd.direction(self.x, self.y.data),
                        sum_over_samples=f).coordinates, 0),
                    (lambda f: getattr(bvf.T3Frame, kind + '_transpose')(self.frame, tuple(s), c=c,
                                                                           sum_over_samples=f).coordinates, 0),
                    (lambda f: getattr(self.xu, kind + '_corewise_transpose')(su, c=cu,
                                                                             sum_over_samples=f).coordinates, 1),
                ]
                for k, (call, axis) in enumerate(calls):
                    kept, summed = leaves(call(False)), leaves(call(True))
                    self.assertTrue(all(a.shape[axis:axis + len(W)] == W for a in kept), k)
                    self.assertLess(relerr([a.sum(axis) for a in kept], summed), 1e-13, k)


class TestTheDerivativeConversion(Fixture):
    """The derivative data the old ``*_derivatives`` methods returned, now made from the merged methods (P13b), pinned
    against a reference that uses neither ``affine_jet`` nor the ``*_taylor_to_derivatives`` converters and outlives
    P20: the ``t``-th derivative in ``s`` of ``x`` contracted with ``w_j + s p_j`` (every mode for apply; all but mode
    ``i`` for probe), by an exact polynomial fit in ``s`` (degree at most ``d``) on ``d + 1`` points, times ``t!``."""

    def reference(self, kind, T, ww, pp, n):
        d = T.ndim
        ss = np.linspace(-1.0, 1.0, d + 1)
        def contract(s):
            vv = [w + s * p for w, p in zip(ww, pp)]                         # W + (Ni,) each
            if kind == 'apply':
                return [np.einsum('abc,...a,...b,...c->...', T, *vv)]
            return [np.einsum('abc,...b,...c->...a', T, vv[1], vv[2]), np.einsum('abc,...a,...c->...b', T, vv[0], vv[2]),
                    np.einsum('abc,...a,...b->...c', T, vv[0], vv[1])]
        values = [contract(s) for s in ss]
        out = []
        for j in range(len(values[0])):
            stack = np.stack([v[j].ravel() for v in values])
            coef = np.polynomial.polynomial.polyfit(ss, stack, d)              # (d + 1, size), exact: degree <= d
            coef = np.concatenate([coef, np.zeros((max(n - d, 0),) + coef.shape[1:])])   # slots beyond d vanish
            fact = np.array([float(np.prod(np.arange(1, t + 1))) for t in range(n + 1)])
            out.append((coef[:n + 1] * fact[:, None]).reshape((n + 1,) + values[0][j].shape))
        return out[0] if kind == 'apply' else tuple(out)

    def test_against_an_exact_polynomial_derivative(self):
        T = self.x.to_dense()
        for kind in ('probe', 'apply'):
            for n in (1, 2, 3, 4):                                              # 4 > d: those slots vanish
                with self.subTest(kind=kind, order=n):
                    ww, pp = sample_of(kind, self.rng), sample_of(kind, self.rng)
                    ref = self.reference(kind, T, ww, pp, n)
                    got = TO_DERIVATIVES[kind]((n,), getattr(self.x, kind)(jets.affine_jet(ww, pp), (n,)))
                    self.assertLess(relerr(got, ref), 1e-10)
                    dense = (probing.dense_probe if kind == 'probe' else bapply.dense_apply)(T, jets.affine_jet(ww, pp), (n,))
                    self.assertLess(relerr(TO_DERIVATIVES[kind]((n,), dense), ref), 1e-10)


class TestNoSymmetricProblem(Fixture):

    def test_swapping_the_sample_and_the_residual_changes_the_result(self):
        """At ``d = 3`` the probe corewise and ambient transposes are not symmetric in ``ww`` and the residual: a
        call with the two swapped (an old positional call) gives different numbers."""
        ww, zt = sample_of('probe', self.rng), sample_of('probe', self.rng)
        right = self.x.probe_corewise_transpose(ww, c=zt).coordinates
        swapped = self.x.probe_corewise_transpose(zt, c=ww).coordinates
        self.assertGreater(relerr(swapped, right), 1e-2)
        right = t3.TuckerTensorTrain.probe_ambient_transpose(ww, c=zt, sum_over_samples=True)
        swapped = t3.TuckerTensorTrain.probe_ambient_transpose(zt, c=ww, sum_over_samples=True)
        dense = lambda f: t3.TuckerTensorTrain.from_canonical(f).to_dense()
        self.assertGreater(relerr(dense(swapped), dense(right)), 1e-2)


if __name__ == '__main__':
    unittest.main()
