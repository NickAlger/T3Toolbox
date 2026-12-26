"""The sampling engine reads the base point from its centers ``(Vc, Hc)``, never through the frame's two end cores.

The engine is given the frame and the centers; the rows that treat the base point as a T3 read its TT cores
``G = (L[0], ..., L[d-2], Hc[d-1])``, the apply kind's ``z`` steps through ``Hc[d-1]``, and the probe kind's ``z`` is
``eta[i] Vc[i]``. Three lines of evidence, on both layers:

- **Junk in the end cores** (:class:`TestJunkInTheEndCores`): with ``L[d-1]`` and ``R[0]`` overwritten and the true
  centers passed, every public variable of every kind is what it is on the untouched frame, but for the entries
  computed through those two cores themselves.
- **The dense reference** (:class:`TestAgainstTheDenseReference`), which shares no code with the engine, on frames
  with **genuine end cores**, as the library's orthogonal representation builds them with its legs open: ``L[d-1]``
  an orthonormal basis of the last center's left unfolding, ``R[0]`` of the first center's right unfolding. With wide
  boundary legs the two bases then differ in size at the end bonds (``rL[d] < rR[d]``). Mode
  sizes and ranks differ, ``d = 1, 2, 3, 4``, the point's norm is far from 1, and the uniform layer is padded above
  the ranks with junk in the padding. A stacked case (``C`` and ``K``) against its elements.
- **The uniform lift** (:class:`TestTheUniformLift`) on a genuine frame: against the ragged lift, and its derivative
  of the point's parametrization against the tangent's tensor.
"""
import itertools
import unittest

import numpy as np

from _masking_caller import masked_sampling_variables
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ufv_masking as ufm
import t3toolbox.backend.algebra.ufv_operations as ufo
import t3toolbox.backend.algebra.utv_operations as utvo
import t3toolbox.backend.algebra.ut3_conversions as ut3c
import t3toolbox.backend.reference.sampling_definitions as sdef
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.sampling_variables as sv

OPEN = dict(left_boundary='open', right_boundary='open')   # the lift's legs: open (a leg of size 1 reads the same)


#        shape             Tucker ranks    TT ranks           (genuine end cores: rL[d] < rR[d] at d = 3)
CASES = {'d=1':           ((7,),            (3,),           (2, 3)),
         'd=2':           ((5, 6),          (3, 4),         (1, 3, 2)),
         'd=3, wide ends': ((4, 5, 6),      (2, 3, 2),      (5, 2, 2, 5)),
         'd=3, wide right': ((4, 5, 6),     (2, 3, 2),      (1, 2, 2, 5)),
         'd=4':           ((5, 6, 7, 8),    (3, 4, 2, 3),   (1, 3, 4, 2, 2))}
SCALE = 37.0          # the point's norm is far from 1
KINDS = ('probe', 'apply', 'entries')


def _point(case, rng, stack=()):
    """``(x, frame, centers)``: a random T3 of norm far from 1, its orthogonal representation, its boundary legs
    kept."""
    shape, tucker, tt = CASES[case]
    np.random.seed(int(rng.integers(1 << 30)))
    x = t3.TuckerTensorTrain.randn(shape, tucker, tt, stack_shape=stack) * SCALE
    frame, centers = fvc.t3_orthogonal_representations(x.data)
    return x, tuple(tuple(s) for s in frame), tuple(tuple(c) for c in centers)


def _with_junk(frame, rng):
    """The frame with ``L[d-1]`` and ``R[0]`` replaced by junk of the same shapes."""
    D, U, L, R = frame
    junk = lambda A: 100.0 * rng.standard_normal(A.shape)
    return D, U, L[:-1] + (junk(L[-1]),), (junk(R[0]),) + R[1:]


def _widths(frame):
    """Padded widths above every real size, the same for the two bases."""
    r = max(max(A.shape[-3], A.shape[-1]) for store in frame[2:] for A in store) + 1
    return dict(N=max(A.shape[-1] for A in frame[0]) + 2, nD=max(A.shape[-2] for A in frame[0]) + 1,
                nU=max(A.shape[-2] for A in frame[1]) + 1, rL=r, rR=r)


def _junk_padding(packed, real, rng):
    """``packed`` with junk where ``real`` (the same packing of arrays of ones) is zero."""
    return np.where(real != 0, packed, 50.0 * rng.standard_normal(np.shape(packed)))


class _Problem:
    """A call of every kind on one frame: the sample, data and both forms of a direction (a stack ``K`` of 2), and
    their uniform packings with junk in the padding."""

    def __init__(self, frame, centers, rng, order=(1,), W=(3,), K=(2,)):
        D, U, L, R = frame
        Vc, Hc = centers
        self.frame, self.centers, self.order, d = frame, centers, order, len(D)
        self.shape = tuple(B.shape[-1] for B in D)
        C = D[0].shape[:-2]
        F = tuple(n + 1 for n in order)
        rn = rng.standard_normal
        G = L[:-1] + (Hc[-1],)
        self.ww = [rn((2,) + W + (n,)) for n in self.shape]                  # a line: F_in = (2,)
        self.index = tuple(rng.integers(0, n, size=W) for n in self.shape)
        self.y = {'probe': [rn(F + W + C + (n,)) for n in self.shape], 'apply': rn(F + W + C), 'entries': rn(W + C)}
        self.coordinates = (tuple(rn(K + V.shape) for V in Vc), tuple(rn(K + H.shape) for H in Hc))
        self.core_directions = (tuple(rn(K + B.shape) for B in D), tuple(rn(K + X.shape) for X in G))
        self.rng = rng

    def arguments(self, kind):
        return dict(order=() if kind == 'entries' else self.order, y=self.y[kind], centers=self.centers,
                    coordinates=self.coordinates, core_directions=self.core_directions)

    def sample(self, kind):
        return self.index if kind == 'entries' else self.ww

    def ragged(self, kind, names, frame=None):
        return dict(zip(names, sv.sampling_variables(kind, frame or self.frame, self.sample(kind), names,
                                                     **self.arguments(kind))))

    def uniform(self, kind, names, frame=None):
        """The uniform call, every input packed at padded widths with junk in the padding."""
        frame = frame or self.frame
        widths, rng = _widths(frame), self.rng
        ones = lambda tree: tuple(tuple(np.ones_like(A) for A in store) for store in tree)
        uframe, uones = ufc.t3frame_to_ut3frame(frame, **widths), ufc.t3frame_to_ut3frame(ones(frame), **widths)
        uframe = tuple(_junk_padding(a, b, rng) for a, b in zip(uframe[:4], uones[:4])) + uframe[4:]
        pack_x = lambda x: ufc.t3coordinates_to_ut3coordinates(x, **widths)
        junked = lambda x: tuple(_junk_padding(a, b, rng) for a, b in zip(pack_x(x), pack_x(ones(x))))
        rG = max(widths['rL'], widths['rR'])
        pack_c = lambda x: ut3c.t3_to_ut3(x, N=widths['N'], n=widths['nD'], r=rG)[:2]
        G_junked = tuple(_junk_padding(a, b, rng) for a, b in zip(pack_c(self.core_directions),
                                                                   pack_c(ones(self.core_directions))))
        o = () if kind == 'entries' else self.order
        args = dict(order=o, centers=junked(self.centers), coordinates=junked(self.coordinates),
                    core_directions=G_junked,
                    y=packing.pack_vectors(self.y[kind], N=widths['N']) if kind == 'probe' else self.y[kind])
        sample = (packing.pack_index(self.index) if kind == 'entries'
                  else packing.pack_vectors(self.ww, N=widths['N'], len_P=len(o)))
        return dict(zip(names, masked_sampling_variables(kind, uframe, sample, names, **args)))


def _names(kind):
    """Every public variable of the kind on a frame (the sample ``w`` aside)."""
    return tuple(name for name in sv._public(sv._GRAPHS[kind, '_manifold']) if name != 'w')


def _cut(value, like):
    """A uniform value cut to the ragged one's shapes (the packing is a prefix): an indexed variable entry by entry,
    a pair of blocks, or one array."""
    if isinstance(like, (tuple, list)):
        return tuple(_cut(v, l) for v, l in zip(value, like))
    return np.asarray(value)[tuple(slice(0, n) for n in np.shape(like))]


def _leaves(value):
    if isinstance(value, (tuple, list)):
        return [a for v in value for a in _leaves(v)]
    return [np.asarray(value)]


def _assert_close(test, got, expected, msg, rtol=1e-10):
    got, expected = _leaves(got), _leaves(expected)
    test.assertEqual(len(got), len(expected), msg)
    scale = max([np.abs(e).max() for e in expected if e.size] + [1.0])
    for a, b in zip(got, expected):
        test.assertEqual(a.shape, b.shape, msg)
        test.assertLessEqual(float(np.abs(a - b).max()) if a.size else 0.0, rtol * scale, msg)


class TestJunkInTheEndCores(unittest.TestCase):
    """With junk in ``L[d-1]`` and ``R[0]`` and the true centers passed, every public variable of every kind is the
    one on the untouched frame: values, ``Jp``, ``g``, ``JtJp``, ``Kp``, the seeds and every chain. The two
    cores are read by what the piece sends, ``outgoing_right`` and ``outgoing_left``, alone."""

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def compare(self, layer, case):
        _, frame, centers = _point(case, self.rng)
        P = _Problem(frame, centers, self.rng)
        junk = _with_junk(frame, self.rng)
        for kind in KINDS:
            names = _names(kind)
            run = getattr(P, layer)
            clean, dirty = run(kind, names), run(kind, names, frame=junk)
            for name in names:
                a, b = clean[name], dirty[name]
                with self.subTest(layer=layer, case=case, kind=kind, name=name):
                    _assert_close(self, b, a, name, rtol=1e-12)

    def test_ragged(self):
        for case in CASES:
            self.compare('ragged', case)

    def test_uniform(self):
        for case in CASES:
            self.compare('uniform', case)


class TestAgainstTheDenseReference(unittest.TestCase):
    """Every public variable of every kind, on frames with genuine end cores, against the dense reference; the
    uniform layer cut to the ragged shapes. And the values against the point's own dense tensor."""

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def reference(self, P, kind, name):
        """The reference's value: element ``k`` of the stack ``K`` for the variables that carry it."""
        out = []
        for k in range(2):
            args = P.arguments(kind)
            args['coordinates'] = tuple(tuple(A[k] for A in part) for part in args['coordinates'])
            args['core_directions'] = tuple(tuple(A[k] for A in part) for part in args['core_directions'])
            out.append(getattr(sdef, name)(kind, P.frame, P.sample(kind), **args))
        return out

    def element(self, value, name, kind, k):
        """Element ``k`` of the stack ``K`` of an engine value, or the value itself when it carries no ``K``: ``K`` is
        the first axis of a block and of ``Jp_norm_sq``, and follows ``F + W`` elsewhere (``W`` has one axis)."""
        if not any(rule.carries_K for rule in sv._GRAPHS[kind, '_manifold'] if rule.name == name):
            return value
        if name in ('JtJp', 'Kp'):
            return tuple(tuple(a[k] for a in part) for part in value)
        if sv._is_block(name, kind):
            return tuple(a[k] for a in value)
        if name == 'Jp_norm_sq':
            return value[k]
        axis = (0 if kind == 'entries' else len(P_ORDER)) + 1
        return tuple(np.take(a, k, axis=axis) for a in value) if isinstance(value, tuple) else np.take(value, k, axis)

    def check(self, layer, case):
        x, frame, centers = _point(case, self.rng)
        P = _Problem(frame, centers, self.rng)
        for kind in KINDS:
            names = _names(kind)
            got = getattr(P, layer)(kind, names)
            ragged = P.ragged(kind, names) if layer == 'uniform' else got
            for name in names:
                with self.subTest(layer=layer, case=case, kind=kind, name=name):
                    value = got[name] if layer == 'ragged' else _cut(got[name], ragged[name])
                    expected = self.reference(P, kind, name)
                    carries = any(rule.carries_K for rule in sv._GRAPHS[kind, '_manifold'] if rule.name == name)
                    for k in range(2 if carries else 1):
                        _assert_close(self, self.element(value, name, kind, k), expected[k], name, rtol=1e-9)
            # the values are the point's: z against its own dense tensor (the centers belong to the frame)
            if kind == 'probe':
                T = t3c.t3_to_dense(x.data)
                for a, b in zip(got['z'] if layer == 'ragged' else _cut(got['z'], ragged['z']),
                                probing.dense_probe(T, P.ww, P.order)):
                    with self.subTest(layer=layer, case=case, what='z is the point'):
                        _assert_close(self, a, b, 'z', rtol=1e-10)

    def test_z_is_the_dense_point(self):
        """The anchor outside the reference: on consistent centers and genuine end cores, the probe and apply ``z`` of
        both layers are the dense tensor of ``x`` (``t3_to_dense``) contracted with the inputs by hand."""
        rng = np.random.default_rng(6)
        x, frame, centers = _point('d=3, wide ends', rng)
        T = t3c.t3_to_dense(x.data)
        ww = [rng.standard_normal((4, n)) for n in x.shape]
        probe = [np.einsum('ijk,Wj,Wk->Wi', T, ww[1], ww[2]), np.einsum('ijk,Wi,Wk->Wj', T, ww[0], ww[2]),
                 np.einsum('ijk,Wi,Wj->Wk', T, ww[0], ww[1])]
        apply = np.einsum('ijk,Wi,Wj,Wk->W', T, *ww)
        widths = _widths(frame)
        uframe, ucenters = ufc.t3frame_to_ut3frame(frame, **widths), ufc.t3coordinates_to_ut3coordinates(centers,
                                                                                                         **widths)
        packed = packing.pack_vectors(ww, N=widths['N'])
        for layer, fr, cen, sample in (('ragged', frame, centers, ww), ('uniform', uframe, ucenters, packed)):
            (z,) = masked_sampling_variables('probe', fr, sample, ('z',), centers=cen)
            (z_apply,) = masked_sampling_variables('apply', fr, sample, ('z',), centers=cen)
            with self.subTest(layer=layer):
                _assert_close(self, [np.asarray(z[i])[..., :n] for i, n in enumerate(x.shape)], probe, 'probe z')
                _assert_close(self, z_apply, apply, 'apply z')

    def test_the_sizes_at_the_end_bonds_differ(self):
        """The case built for it: on the genuine frame the two bases differ at both end bonds, and the point's chains
        end in the right basis at bond ``d``."""
        _, frame, centers = _point('d=3, wide ends', self.rng)
        D, U, L, R = frame
        self.assertLess(L[-1].shape[-1], R[-1].shape[-1])           # rL[d] < rR[d]
        self.assertLess(R[0].shape[-3], L[0].shape[-3])             # rR[0] < rL[0]
        P = _Problem((D, U, L, R), centers, self.rng)
        got = P.ragged('probe', ('mu', 'nu_L', 'nu_L_dot', 'nu_L_tilde', 'nu_L_tilde_dot'))
        self.assertEqual(got['mu'][0].shape[-1], L[0].shape[-3])
        for name in ('nu_L', 'nu_L_dot', 'nu_L_tilde', 'nu_L_tilde_dot'):
            self.assertEqual(got[name][-1].shape[-1], R[-1].shape[-1], name)
        frame_only = sv.sampling_variables('probe', (D, U, L, R), P.ww, ('nu_L_dot',), order=P.order,
                                           coordinates=P.coordinates)[0]
        self.assertEqual(frame_only[-1].shape[-1], L[-1].shape[-1])  # the frame's form ends in L

    def test_ragged(self):
        for case in CASES:
            self.check('ragged', case)

    def test_uniform(self):
        for case in CASES:
            self.check('uniform', case)

    def test_a_stacked_frame_is_its_elements(self):
        """``C = (2,)`` and ``K = (2,)``: each element of the stack is the call on that element's frame and centers;
        ``r_block_norm_sq``, a sum over the stack, is the sum of the elements'."""
        x, frame, centers = _point('d=4', self.rng, stack=(2,))
        element = lambda tree, c: tuple(element(t, c) for t in tree) if isinstance(tree, tuple) else tree[c]
        for kind in KINDS:
            names = _names(kind)
            P = _Problem(frame, centers, self.rng)
            stacked, sums = P.ragged(kind, names), dict.fromkeys(('r_block_norm_sq', 'y_block_norm_sq'), 0.0)
            for c in range(2):
                Pc = _Problem(element(frame, c), element(centers, c), self.rng)
                Pc.ww, Pc.index = P.ww, P.index
                Pc.coordinates = tuple(tuple(A[:, c] for A in part) for part in P.coordinates)
                Pc.core_directions = tuple(tuple(A[:, c] for A in part) for part in P.core_directions)
                Pc.y = {k: (tuple(a[..., c, :] for a in v) if k == 'probe' else v[..., c]) for k, v in P.y.items()}
                single = Pc.ragged(kind, names)
                sums = {name: total + single[name] for name, total in sums.items()}
                for name in names:
                    if name in sums:
                        continue
                    with self.subTest(kind=kind, c=c, name=name):
                        _assert_close(self, _at_C(stacked[name], name, kind, c), single[name], name)
            for name, total in sums.items():
                _assert_close(self, stacked[name], total, name)


def _at_C(value, name, kind, c):
    """Element ``c`` of the stack ``C``, the innermost stack axis, of an engine value: before a block's core axes
    (two for a Tucker block, three for a TT block), before the last axis of a bond, site or mode variable, last on a
    variable of no index."""
    block = lambda a, core: a[(Ellipsis, c) + (slice(None),) * core]
    if name in ('g', 'JtJp', 'Kp'):
        return tuple(block(a, 2) for a in value[0]), tuple(block(a, 3) for a in value[1])
    if sv._is_block(name, kind):
        return tuple(block(a, 2 if name.startswith('V') else 3) for a in value)
    if name in ('f', 'Jp_norm_sq') or not isinstance(value, tuple):
        return value[..., c]
    return tuple(a[..., c, :] for a in value)


P_ORDER = (1,)


class TestTheUniformLift(unittest.TestCase):
    """The uniform lift on a genuine frame, where the two bases differ in size at bond ``d`` (it raised before): its
    last TT slot in the right basis, as the point's last core. Against the ragged lift, and its derivative of the
    point's parametrization ``(B, G) -> tensor`` against the tangent's tensor."""

    def test_on_a_genuine_frame(self):
        rng = np.random.default_rng(3)
        x, frame, centers = _point('d=3, wide ends', rng)
        v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame))
        ragged = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
        widths = _widths(frame)
        uframe, ucenters = ufc.t3frame_to_ut3frame(frame, **widths), ufc.t3coordinates_to_ut3coordinates(centers,
                                                                                                         **widths)
        uv = ufc.t3coordinates_to_ut3coordinates(v, **widths)
        lift_factors = ufo.ufv_lift_factors(uframe, ucenters, 0.0)
        dB, dG = utvo.utv_corewise_lift(uframe, uv, lift_factors)
        tucker_mask, tt_mask = ufm.ufv_point_cores_masks((uframe[4], *uframe[5]))[1:]
        np.testing.assert_array_equal(np.any(dG != 0, axis=(-3, -2)) <= tt_mask[1:], True)    # zero off its masks:
        np.testing.assert_array_equal(np.any(dG != 0, axis=(-2, -1)) <= tt_mask[:-1], True)   #   each leg of Gdot,
        np.testing.assert_array_equal(np.any(dG != 0, axis=(-3, -1)) <= tucker_mask, True)
        np.testing.assert_array_equal(np.any(dB != 0, axis=-1) <= tucker_mask, True)          #   and Bdot's rank leg
        uniform = (_cut(dB, ragged[0]), _cut(dG, ragged[1]))
        _assert_close(self, uniform, ragged, 'the uniform lift is the ragged one', rtol=1e-12)
        B, G = fvo.fv_point_cores(frame, centers)

        def network(tucker, tt):
            out = np.ones(tt[0].shape[0])
            for Bi, Gi in zip(tucker, tt):
                out = np.einsum('...a,anb,nN->...Nb', out, Gi, Bi)
            return out @ np.ones(out.shape[-1])
        D, U, L, R = frame
        Vs, Hs = v
        d = len(D)
        T = (sum(network(D[:i] + (Vs[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d))
             + sum(network(D, L[:i] + (Hs[i],) + R[i + 1:]) for i in range(d)))
        for layer, (dBl, dGl) in (('ragged', ragged), ('uniform', uniform)):
            derivative = (sum(network(B[:i] + (dBl[i],) + B[i + 1:], G) for i in range(d))
                          + sum(network(B, G[:i] + (dGl[i],) + G[i + 1:]) for i in range(d)))
            np.testing.assert_allclose(derivative, T, atol=1e-10 * np.abs(T).max(), err_msg=layer)

    def test_the_default_widths_hold_the_right_basis_at_bond_d(self):
        """TT ranks (1, 3, 2, 5) with genuine end cores (``rL[d] = 4 < rR[d] = 5``), packed at the converters' default
        widths, where the left width covers the right basis's 5 slots at bond ``d``, and by hand at the left width 4: every
        output of apply and probe matches the ragged call."""
        rng = np.random.default_rng(5)
        np.random.seed(5)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 3, 2, 5)) * SCALE
        frame, centers = fvc.t3_orthogonal_representations(x.data)
        frame, centers = tuple(tuple(s) for s in frame), tuple(tuple(c) for c in centers)
        self.assertEqual((frame[2][-1].shape[-1], frame[3][-1].shape[-1]), (4, 5))
        ww = [rng.standard_normal((3, n)) for n in x.shape]
        self.assertEqual(ufc.t3frame_to_ut3frame(frame)[2].shape[-1], 5)
        packed = packing.pack_vectors(ww, N=max(x.shape))
        y = [rng.standard_normal((3, n)) for n in x.shape]
        for kind, names, yy, uyy in (('probe', ('z', 'f', 'g', 'nu_L'), y, packing.pack_vectors(y, N=max(x.shape))),
                                     ('apply', ('z', 'f', 'g', 'nu_L'), y[0][:, 0], y[0][:, 0])):
            want = sv.sampling_variables(kind, frame, ww, names, y=yy, centers=centers)
            for widths in ({}, dict(rL=4)):
                uframe, ucenters = ufc.t3frame_to_ut3frame(frame, **widths), ufc.t3coordinates_to_ut3coordinates(centers, **widths)[:2]
                got = masked_sampling_variables(kind, uframe, packed, names, y=uyy, centers=ucenters)
                for name, a, b in zip(names, got, want):
                    with self.subTest(kind=kind, name=name, widths=str(widths)):
                        _assert_close(self, _cut(a, b), b, name)

    def test_a_right_width_larger_than_the_left(self):
        """The point's TT cores are ``max(rL, rR)`` wide, and the engine widens the left chains where they meet them: every variable of
        the call, with a stack ``C`` and one of directions, in the frame's form and in the lift's, is the ragged one, also where the right
        basis's 5 real slots at bond ``d`` do not fit in ``rL``."""
        rng = np.random.default_rng(4)
        for name, pairs in (('d=3, wide ends', ((6, 7), (5, 7))), ('d=3, wide right', ((4, 5), (4, 8)))):
            x, frame, centers = _point(name, rng, stack=(2,))
            shapes = lambda A: tuple((3,) + a.shape for a in A)                                                         # K = (3,)
            draw = lambda stores: tuple(tuple(rng.standard_normal(s) for s in shapes(A)) for A in stores)
            coordinates, core_directions = draw(centers), draw(fvo.fv_point_cores(frame, centers))
            C = frame[0][0].shape[:-2]
            ww, index = [rng.standard_normal((3, n)) for n in x.shape], tuple(rng.integers(0, n, 3) for n in x.shape)
            for (rL, rR), kind in itertools.product(pairs, ('probe', 'apply', 'entries')):
                widths = dict(_widths(frame), rL=rL, rR=rR)
                y = [rng.standard_normal((3,) + C + (n,)) for n in x.shape] if kind == 'probe' else rng.standard_normal((3,) + C)
                args = dict(centers=centers, coordinates=coordinates, core_directions=core_directions, y=y)
                names = tuple(n for n in sv._names(kind, '_manifold') if n != 'w')
                want = sv.sampling_variables(kind, frame, index if kind == 'entries' else ww, names, **args)
                pack = lambda v: ufc.t3coordinates_to_ut3coordinates(v, **widths)
                got = masked_sampling_variables(
                    kind, ufc.t3frame_to_ut3frame(frame, **widths),
                    packing.pack_index(index) if kind == 'entries' else packing.pack_vectors(ww, N=widths['N']), names,
                    centers=pack(centers), coordinates=pack(coordinates),
                    core_directions=ut3c.t3_to_ut3(core_directions, N=widths['N'], n=widths['nD'], r=max(rL, rR))[:2],
                    y=packing.pack_vectors(y, N=widths['N']) if kind == 'probe' else y)
                for name, a, b in zip(names, got, want):
                    with self.subTest(rL=rL, rR=rR, kind=kind, name=name):
                        _assert_close(self, _cut(a, b) if isinstance(b, tuple) else a, b, name)


if __name__ == '__main__':
    unittest.main()
