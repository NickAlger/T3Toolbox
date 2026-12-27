# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The uniform functions of the chain, ``cores = (tucker_supercore, tt_supercore, shape)``, against dense contractions on tensors of that
``shape``: random full arrays, stored ``N`` wide in every mode, so with junk past the mode sizes; no masks and no ragged layer. The sampling functions
among them take the two arrays alone, on the whole ``N``-box. Beside them the functions of the masks, ``masks = (tucker_edge_mask, tt_edge_mask)``.
A function that has both halves is also asked that masking and it commute."""
import itertools
import unittest

import numpy as np

import t3toolbox.backend.algebra.ufv_masking as fm
import t3toolbox.backend.algebra.ufv_operations as fo
import t3toolbox.backend.algebra.ut3_linalg as ul
import t3toolbox.backend.algebra.ut3_masking as um
import t3toolbox.backend.algebra.ut3_operations as uo
import t3toolbox.backend.algebra.utv_operations as uto
import t3toolbox.backend.base.common as common
import t3toolbox.backend.sampling.ut3_sampling as us
import t3toolbox.backend.sampling.utv_sampling as uvs
import t3toolbox.corewise_vectors as cv
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.sampling.data_preparation import ut3_unscale_modes
from t3toolbox.backend.sampling.sampling_variables import uniform_index

n, r, N = 4, 6, 5                                       # and d is at most 3
STACKS = ((), (2,), (2, 3))
SHAPE = (3, 5, 4)                                       # the mode sizes, at most N


def cores_of(rng, d, C=(), n=n, r=r, N=N, shape=None):
    return rng.standard_normal((d,) + C + (n, N)), rng.standard_normal((d,) + C + (r, n, r)), SHAPE[:d] if shape is None else shape


def masks_of(rng, d, C=(), n=n, r=r):
    """Gappy masks, the legs' too, unlike in each stack element."""
    return rng.random((d,) + C + (n,)) < 0.6, rng.random((d + 1,) + C + (r,)) < 0.6


def cut(cores):
    """The Tucker cores up to the mode sizes, ``N`` where no shape is given, and the TT cores."""
    B, G, *shape = cores
    return [Bi[..., :Ni] for Bi, Ni in zip(B, *shape)] if shape else list(B), list(G)


def with_shape(pair, x):
    """The T3 of the two arrays that a function at ``x`` returned, of the ``shape`` of ``x``."""
    tucker, tt = pair
    return tucker, tt, x[2]


def element(cores, at):
    """The T3 of the arrays at the index ``at``, whose first axis is the sites."""
    return cores[0][at], cores[1][at], cores[2]


def dense(cores):
    """The tensor with both legs as axes, ``C + (r,) + shape + (r,)``."""
    B, G = cut(cores)
    T = np.einsum('...anb,...no->...aob', G[0], B[0])
    for Bi, Gi in zip(B[1:], G[1:]):
        s = Bi.ndim - 2
        core = np.einsum('...anb,...no->...aob', Gi, Bi)
        T = np.einsum(T, list(range(s)) + list(range(s, T.ndim)), core, list(range(s)) + [T.ndim - 1, T.ndim, T.ndim + 1],
                      list(range(T.ndim - 1)) + [T.ndim, T.ndim + 1])
    return T


def masked(cores, masks):
    """The T3, zero at the slots of the Tucker and TT edges that are not real, by plain loops over the edges."""
    B, G, *shape = cores
    (B, G), (mn, mr) = map(np.array, (B, G)), masks
    for i in range(len(B)):
        B[i] *= mn[i][..., :, None]
        G[i] *= mr[i][..., :, None, None] * mn[i][..., None, :, None] * mr[i + 1][..., None, None, :]
    return (B, G, *shape)


def closed(T, d, *boundaries):
    """``T``, ``S + (r,) + (N,)*d + (r,)``, closed at the two legs by ones or a vector, ``(r,)`` or ``S + (r,)``: an axis of size 1. An open leg stays."""
    for b, axis in zip(boundaries, (-d - 2, -1)):
        if not (isinstance(b, str) and b == 'open'):
            b = np.ones(T.shape[axis]) if isinstance(b, str) else b
            b = b.reshape(b.shape[:-1] + ((-1,) + (1,) * (d + 1) if axis != -1 else (1,) * (d + 1) + (-1,)))
            T = (T * b).sum(axis=axis, keepdims=True)
    return T


def paired(X, Y, d, *boundaries):
    """The definition of the inner product: the dense tensors joined over the modes, and at each leg by the identity, by ones or by a matrix."""
    rx, ry, s = X.shape[-1], Y.shape[-1], X.ndim - d - 2
    A, B = (np.eye(rx, ry) if isinstance(b, str) and b == 'open' else np.ones((rx, ry)) if isinstance(b, str) else b for b in boundaries)
    S, N_ = list(range(s)), list(range(s, s + d))
    a, b, k, l = range(s + d, s + d + 4)
    return np.einsum(X, S + [a] + N_ + [k], np.broadcast_to(A, X.shape[:s] + (rx, ry)), S + [a, b], np.broadcast_to(B, X.shape[:s] + (rx, ry)), S + [k, l],
                     Y, S + [b] + N_ + [l], S)


def sizes(T, s):
    return np.sqrt(np.sum(T ** 2, axis=tuple(range(s, T.ndim))))


def summed_axes(C):
    """Each choice of ``axis`` for a stack ``C``, with the axes it names in ascending order."""
    m = len(C)
    return [(None, tuple(range(m))), ((), ())] + [(a, (a % m,)) for a in range(-m, m)] + [((1, 0), (0, 1))] * (m == 2)


def one_after_the_other(array, axes, m, legs):
    """``array``, ``C + own``, made block diagonal in the own axes ``legs`` over the stack axes ``axes``: one element after the other, by a loop."""
    first = np.moveaxis(array, axes, range(len(axes)))
    elements = [first[at] for at in np.ndindex(first.shape[:len(axes)])]
    kept = m - len(axes)
    out = np.zeros([len(elements) * k if i - kept in legs else k for i, k in enumerate(elements[0].shape)], dtype=array.dtype)
    for e, element in enumerate(elements):
        at = [slice(None)] * out.ndim
        for leg in legs:
            k = element.shape[kept + leg]
            at[kept + leg] = slice(e * k, (e + 1) * k)
        out[tuple(at)] = element
    return out


class Case(unittest.TestCase):

    def assert_close(self, a, b):
        self.assertEqual(np.shape(a), np.shape(b))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11 * (1.0 + np.max(np.abs(b), initial=0.0)))

    def assert_equal_arrays(self, got, want):
        self.assertEqual(len(got), len(want))
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a, b)

    def assert_same(self, got, want):
        """The same ``shape``, and the same arrays up to the mode sizes: past them nothing is asked."""
        self.assertEqual(got[2], want[2])
        self.assertEqual(got[0].shape, want[0].shape)
        for a, b in zip(cut(got), cut(want)):
            self.assert_equal_arrays(a, b)

    def assert_masks(self, got, tucker, tt):
        self.assertEqual(len(got), 2)
        for a, b in zip(got, (tucker, tt)):
            self.assertIs(type(a), np.ndarray)
            self.assertEqual(a.dtype, bool)
            np.testing.assert_array_equal(a, b)

    def cases(self, d_min=1):
        rng = np.random.default_rng(0)
        for d in range(d_min, 4):
            for C in STACKS:
                with self.subTest(d=d, C=C):
                    yield rng, d, C


class TestTheSupercores(Case):
    """Each function of the chain against the dense tensor."""

    def test_reverse(self):
        for rng, d, C in self.cases():
            x, s = cores_of(rng, d, C), len(C)
            backwards = tuple(range(s)) + tuple(reversed(range(s, s + d + 2)))
            self.assert_close(dense(uo.ut3_reverse(x)), dense(x).transpose(backwards))

    def test_segment(self):
        """The two pieces of a cut chain, contracted over the cut bond, are the chain; slices are Python's."""
        for rng, d, C in self.cases(d_min=2):
            x, s = cores_of(rng, d, C), len(C)
            for cut in range(1, d):
                first, second = uo.ut3_segment(x, None, cut), uo.ut3_segment(x, cut - d)
                self.assertEqual((len(first[0]), len(second[0])), (cut, d - cut))
                A, B = dense(first), dense(second)
                a = list(range(s + cut + 2))
                b = list(range(s)) + [a[-1]] + list(range(len(a), len(a) + d - cut + 1))
                self.assert_close(np.einsum(A, a, B, b, a[:-1] + b[s + 1:]), dense(x))
            with self.assertRaisesRegex(ValueError, 'at least one site'):
                uo.ut3_segment(x, 1, 1)

    def test_concatenate(self):
        for rng, d, C in self.cases():
            pieces, s = [cores_of(rng, k, C, shape=(2, N, 3)[-k:]) for k in (d, 1, 2)], len(C)
            want = dense(pieces[0])
            for p in pieces[1:]:
                P, a = dense(p), list(range(want.ndim))
                b = list(range(s)) + [a[-1]] + list(range(len(a), len(a) + P.ndim - s - 1))
                want = np.einsum(want, a, P, b, a[:-1] + b[s + 1:])
            self.assert_close(dense(uo.ut3_concatenate(pieces)), want)

    def test_concatenate_refuses(self):
        rng = np.random.default_rng(0)
        x = cores_of(rng, 2, (2,))
        for other in (dict(n=n + 1), dict(r=r + 1), dict(N=N + 1)):
            with self.subTest(other), self.assertRaisesRegex(ValueError, 'different widths'):
                uo.ut3_concatenate([x, cores_of(rng, 1, (2,), **other)])
        with self.assertRaisesRegex(ValueError, 'different stack shapes'):
            uo.ut3_concatenate([x, cores_of(rng, 1, (3,))])
        with self.assertRaisesRegex(ValueError, 'at least one piece'):
            uo.ut3_concatenate([])

    def test_widened(self):
        """The tensor with zero slots appended to its two legs."""
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            y = with_shape(uo.ut3_widened(x, n=n + 2, r=r + 3), x)
            self.assertEqual((y[0].shape, y[1].shape), ((d,) + C + (n + 2, N), (d,) + C + (r + 3, n + 2, r + 3)))
            self.assert_close(dense(y), np.pad(dense(x), [(0, 0)] * len(C) + [(0, 3)] + [(0, 0)] * d + [(0, 3)]))
            self.assert_close(dense(with_shape(uo.ut3_widened(x, n=n + 1), x)), dense(x))
            with self.assertRaisesRegex(ValueError, 'must be >= the present ones'):
                uo.ut3_widened(x, r=r - 1)

    def test_to_dense(self):
        """Every slot of a leg closed by ones, by a vector, by one for each element, or open."""
        for rng, d, C in self.cases():
            x, s = cores_of(rng, d, C), len(C)
            for left, right in itertools.product(('ones', 'open', rng.standard_normal(r), rng.standard_normal(C + (r,))), repeat=2):
                want = closed(dense(x), d, left, right)
                for b, axis in ((right, -1), (left, s)):                                    # a closed leg is an axis of size 1 there
                    if not (isinstance(b, str) and b == 'open'):
                        want = np.squeeze(want, axis=axis)
                self.assert_close(ut3_to_dense(x, left, right), want)

    def test_to_dense_refuses(self):
        B, G, _ = cores_of(np.random.default_rng(0), 2)
        with self.assertRaisesRegex(ValueError, r'shape=\(6, 2\) does not fit in the padded mode width N=5'):
            ut3_to_dense((B, G, (N + 1, 2)))
        with self.assertRaisesRegex(ValueError, 'disagree on d'):
            ut3_to_dense((B, G, (2, 2, 2)))
        with self.assertRaisesRegex(ValueError, 'the right boundary vector has shape'):
            ut3_to_dense((B, G, (2, 2)), right_boundary=np.ones(r - 1))

    def test_direct_sum(self):
        """Block diagonal in the two legs, at any two Tucker and TT widths; one mode width."""
        for rng, d, C in self.cases():
            x, y = cores_of(rng, d, C), cores_of(rng, d, C, n=n - 1, r=r + 1)
            X, Y, s = dense(x), dense(y), len(C)
            want = np.zeros(C + (2 * r + 1,) + SHAPE[:d] + (2 * r + 1,))
            lead = (slice(None),) * s
            want[lead + (slice(0, r), ..., slice(0, r))], want[lead + (slice(r, None), ..., slice(r, None))] = X, Y
            self.assert_close(dense(with_shape(ul.ut3_direct_sum(x, y), x)), want)
            with self.assertRaisesRegex(ValueError, 'disagree on the padded width N'):
                ul.ut3_direct_sum(x, cores_of(rng, d, C, N=N + 1))

    def test_direct_sum_stack(self):
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            for axis, axes in summed_axes(C):
                self.assert_close(dense(with_shape(ul.ut3_direct_sum_stack(x, axis), x)), one_after_the_other(dense(x), axes, len(C), (0, d + 1)))
            with self.assertRaisesRegex(ValueError, 'ut3_direct_sum_stack: axis .* out of range'):
                ul.ut3_direct_sum_stack(x, len(C))

    def test_corewise_add(self):
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            for K in ((), (d,), (3, 2)):
                p = cores_of(rng, d, K + C)
                got = with_shape(uo.ut3_corewise_add(x, p[:2]), x)
                for k in np.ndindex(K):
                    at = (slice(None),) + k
                    self.assert_close(dense(element(got, at)), dense((x[0] + p[0][at], x[1] + p[1][at], x[2])))

    def test_squash_tails(self):
        """A closed leg is slot 0 of it, and the other slots are zero."""
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            BOUNDARIES = 'ones', 'open', rng.standard_normal(r), rng.standard_normal(C + (r,))
            for legs in itertools.product(BOUNDARIES, repeat=2):
                want = closed(dense(x), d, *legs)
                pad = [(0, 0)] * want.ndim
                pad[len(C)], pad[-1] = (0, r - want.shape[len(C)]), (0, r - want.shape[-1])
                self.assert_close(dense(with_shape(uo.ut3_squash_tails(x, *legs), x)), np.pad(want, pad))
            for side in ('left', 'right'):
                with self.assertRaisesRegex(ValueError, 'the %s boundary vector has shape' % side):
                    uo.ut3_squash_tails(x, **{side + '_boundary': np.ones(r - 1)})

    def test_even_out_and_scale(self):
        for rng, d, C in self.cases():
            B, G, shape = x = cores_of(rng, d, C)
            self.assert_close(dense(with_shape(ul.ut3_even_out((1e5 * B, 1e-5 * G, shape)), x)), dense(x))
            scales = rng.standard_normal(C)
            self.assert_close(dense(with_shape(ul.ut3_scale(x, 2.5), x)), 2.5 * dense(x))
            self.assert_close(dense(with_shape(ul.ut3_scale(x, scales), x)), scales.reshape(C + (1,) * (d + 2)) * dense(x))

    def test_norm(self):
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            BOUNDARIES = 'ones', 'open', rng.standard_normal(r), rng.standard_normal(C + (r,))
            for legs in itertools.product(BOUNDARIES, repeat=2):
                for stable in (True, False):
                    self.assert_close(ul.ut3_norm(x, *legs, use_orthogonalization=stable), sizes(closed(dense(x), d, *legs), len(C)))
            self.assert_close(ul.ut3_norm_orthogonalized(with_shape(ul._ut3_left_orthogonalized(x), x)), sizes(dense(x), len(C)))

    def test_inner(self):
        """At one width and at two; a leg joined slot by slot, closed with ones, or with a matrix in between."""
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            for ry in (r, r - 1, r + 2):
                y = cores_of(rng, d, C, n=n - 1, r=ry)
                BOUNDARIES = 'ones', 'open', rng.standard_normal((r, ry)), rng.standard_normal(C + (r, ry))
                for legs in itertools.product(BOUNDARIES, repeat=2):
                    functions = [ul.ut3_inner_product, ul.ut3_inner, lambda *a: ul.ut3_inner(*a, use_orthogonalization=False)]
                    for f in functions:
                        if ry != r and 'open' in [b for b in legs if isinstance(b, str)]:
                            with self.assertRaisesRegex(ValueError, "is 'open' .* need one width; they are %d and %d slots wide" % (r, ry)):
                                f(x, y, *legs)
                        else:
                            self.assert_close(f(x, y, *legs), paired(dense(x), dense(y), d, *legs))
            with self.assertRaisesRegex(ValueError, 'disagree on the padded width N'):
                ul.ut3_inner(x, cores_of(rng, d, C, N=N + 1))
            with self.assertRaisesRegex(ValueError, 'left_boundary'):
                ul.ut3_inner(x, x, np.ones((r, r + 1)))

    def test_the_derivatives_of_the_inner_product(self):
        """Paired with a direction ``q``: the gradient gives ``<z, D Phi[q]>``, and the Hessian along ``p`` gives ``<z, D^2 Phi[p, q]>``."""
        pairing = lambda a, b, s: sum((x * y).sum(axis=tuple(range(s, y.ndim))) for cores in zip(cut(a), cut(b)) for x, y in zip(*cores))      # site by site
        for rng, d, C in self.cases():
            theta = cores_of(rng, d, C)
            for rz, K in ((r, ()), (r - 1, (3,)), (r + 2, (2, 3))):
                z, p, q, S = cores_of(rng, d, C, n=n + 1, r=rz), cores_of(rng, d, K + C), cores_of(rng, d, K + C), K + C
                Z = np.broadcast_to(dense(z), S + dense(z).shape[len(C):])
                for legs in itertools.product(('ones', 'open', rng.standard_normal((rz, r)), rng.standard_normal(C + (rz, r))), repeat=2):
                    if rz != r and 'open' in [b for b in legs if isinstance(b, str)]:
                        for name, args in (('transpose', ()), ('hessian', (p[:2],))):
                            with self.assertRaisesRegex(ValueError, "is 'open' .* need one width; they are %d and %d slots wide" % (rz, r)):
                                getattr(ul, 'ut3_inner_product_corewise_' + name)(z, theta, *args, *legs)
                        continue
                    gradient = ul.ut3_inner_product_corewise_transpose(z, theta, *legs)
                    self.assert_close(pairing(with_shape(gradient, theta), q, len(S)), paired(Z, derivative(theta, q, S), d, *legs))
                    Kp = with_shape(ul.ut3_inner_product_corewise_hessian(z, theta, p[:2], *legs), theta)
                    self.assert_close(pairing(Kp, q, len(S)), paired(Z, second_derivative(theta, p, q, S), d, *legs))
                    sweep = ul.ut3_precompute_inner_product_sweep(z, theta, *legs)
                    self.assert_same(with_shape(ul.ut3_inner_product_corewise_hessian_from_sweep(z, theta, p[:2], sweep), theta), Kp)

    def test_the_norm_of_a_difference(self):
        for rng, d, C in self.cases():
            x, y = cores_of(rng, d, C), cores_of(rng, d, C, n=n + 1)
            self.assert_close(ul._ut3_difference_norm(x, y), sizes(dense(x) - dense(y), len(C)))
            self.assertLess(np.max(ul._ut3_difference_norm(x, with_shape(ul.ut3_scale(x, 1.0), x)) / ul.ut3_norm(x, 'open', 'open')), 1e-13)
            with self.assertRaisesRegex(ValueError, 'disagree on the padded width r'):
                ul._ut3_difference_norm(x, cores_of(rng, d, C, r=r + 1))

    def test_unstack_and_stack(self):
        """Element ``c`` of the tree has the tensor ``T[c]``."""
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)
            tree, T = uo.ut3_unstack(x), dense(x)
            for c in np.ndindex(C):
                leaf = tree
                for k in c:
                    leaf = leaf[k]
                self.assert_close(dense(with_shape(leaf, x)), T[c])
            whole = lambda node, levels: tuple(whole(k, levels - 1) for k in node) if levels else with_shape(node, x)
            self.assert_same(with_shape(uo.ut3_stack(whole(tree, len(C))), x), x)


class TestTheShape(Case):
    """``shape`` is the tensor's: what each function does to it, operands of two shapes refused in every mode, and what is stored past the mode
    sizes read by nothing."""

    def test_what_is_returned(self):
        """The two arrays and the shape where the function makes a shape, and the two arrays alone where the shape is the one it was given."""
        rng = np.random.default_rng(0)
        x, y, p = cores_of(rng, 3), cores_of(rng, 3, n=n + 1), cores_of(rng, 3, (2,))
        a, b, c = SHAPE
        for name, got, want in (
                ('reverse', uo.ut3_reverse(x), (c, b, a)), ('segment', uo.ut3_segment(x, 1), (b, c)), ('segment', uo.ut3_segment(x, 0, -1), (a, b)),
                ('concatenate', uo.ut3_concatenate([x, uo.ut3_segment(x, 1, 2)]), (a, b, c, b))):
            with self.subTest(name):
                self.assertEqual(len(got), 3)
                self.assertIs(type(got[2]), tuple)
                self.assertEqual(got[2], want)
        sweep = ul.ut3_precompute_inner_product_sweep(y, x)
        for name, got in (
                ('widened', uo.ut3_widened(x, n=n + 1)), ('widened, to the same width', uo.ut3_widened(x)), ('squash_tails', uo.ut3_squash_tails(x)),
                ('corewise_add', uo.ut3_corewise_add(x, p[:2])), ('even_out', ul.ut3_even_out(x)), ('scale', ul.ut3_scale(x, 2.0)),
                ('direct_sum', ul.ut3_direct_sum(x, y)), ('direct_sum_stack', ul.ut3_direct_sum_stack(p)), ('stack', uo.ut3_stack((x, x))),
                ('unstack', uo.ut3_unstack(p)[1]), ('apply_masks', um.ut3_apply_masks(x, masks_of(rng, 3))),
                ('left_orthogonalized', ul._ut3_left_orthogonalized(x)), ('transpose', ul.ut3_inner_product_corewise_transpose(y, x)),
                ('hessian', ul.ut3_inner_product_corewise_hessian(y, x, p[:2])),
                ('hessian_from_sweep', ul.ut3_inner_product_corewise_hessian_from_sweep(y, x, p[:2], sweep))):
            with self.subTest(name):
                self.assertIs(type(got), tuple)
                self.assertEqual([type(array) for array in got], [np.ndarray, np.ndarray])
        self.assertEqual(ut3_to_dense(x).shape, SHAPE)

    # each function of two operands, at x and y of one shape
    OF_TWO = {
        'ut3_inner_product': ul.ut3_inner_product, 'ut3_inner': ul.ut3_inner, '_ut3_difference_norm': ul._ut3_difference_norm, 'ut3_direct_sum': ul.ut3_direct_sum,
        'ut3_stack': lambda x, y: uo.ut3_stack((x, y)),
        'ut3_inner_product_corewise_transpose': ul.ut3_inner_product_corewise_transpose,
        'ut3_precompute_inner_product_sweep': ul.ut3_precompute_inner_product_sweep,
        'ut3_inner_product_corewise_hessian': lambda x, y: ul.ut3_inner_product_corewise_hessian(x, y, x[:2]),
        'ut3_inner_product_corewise_hessian_from_sweep': lambda x, y: ul.ut3_inner_product_corewise_hessian_from_sweep(
            x, y, x[:2], ul.ut3_precompute_inner_product_sweep(x, x))}

    def test_two_shapes_are_refused(self):
        x, y = (cores_of(np.random.default_rng(0), 3) for _ in range(2))
        other = (3, 5, 2)
        for name, f in self.OF_TWO.items():
            calls = {'eager': lambda x, y, shape: f(x, (*y[:2], shape))}
            if common.jax_available:
                import jax
                calls['jit'] = lambda x, y, shape: jax.jit(lambda a, b: [c for c in jax.tree_util.tree_leaves(f((*a, x[2]), (*b, shape)))
                                                                         if not isinstance(c, int)])(x[:2], y[:2])
            for mode, call in calls.items():
                with self.subTest(name, mode=mode):
                    call(x, y, SHAPE)
                    with self.assertRaises(ValueError) as refused:
                        call(x, y, other)
                    for words in (name, str(SHAPE), str(other)):
                        self.assertIn(words, str(refused.exception))

    def test_a_direction_whose_arrays_do_not_fit_is_refused(self):
        rng = np.random.default_rng(0)
        x = cores_of(rng, 3)
        for other in (dict(n=n + 1), dict(r=r + 1), dict(N=N + 1)):
            p = cores_of(rng, 3, (2,), **other)[:2]
            for f in (uo.ut3_corewise_add, lambda x, p: ul.ut3_inner_product_corewise_hessian(x, x, p)):
                with self.subTest(other), self.assertRaisesRegex(ValueError, 'dB|dG'):
                    f(x, p)

    def test_junk_past_the_mode_sizes_changes_nothing(self):
        for rng, d, C in self.cases():
            x, y, p = cores_of(rng, d, C), cores_of(rng, d, C, n=n + 1), cores_of(rng, d, (2,) + C)
            real = np.arange(N) < np.array(SHAPE[:d])[(slice(None),) + (None,) * (len(C) + 2)]                   # (d,)+C+(1, N)
            others = [tuple((np.where(m, B, junk), G, shape) for (B, G, shape), m in ((x, real), (y, real), (p, real[:, None])))
                      for junk in (0.0, 1e3)]
            numbers = {'to_dense': lambda x, y, p: ut3_to_dense(x), 'norm': lambda x, y, p: ul.ut3_norm(x),
                       'norm, the zipper': lambda x, y, p: ul.ut3_norm(x, use_orthogonalization=False), 'inner': lambda x, y, p: ul.ut3_inner(x, y),
                       'inner_product': lambda x, y, p: ul.ut3_inner_product(x, y), 'difference': lambda x, y, p: ul._ut3_difference_norm(x, y)}
            pairs = {'even_out': lambda x, y, p: ul.ut3_even_out(x), 'transpose': lambda x, y, p: ul.ut3_inner_product_corewise_transpose(y, x),
                     'hessian': lambda x, y, p: ul.ut3_inner_product_corewise_hessian(y, x, p[:2])}
            for name, f in numbers.items():
                with self.subTest(name):
                    np.testing.assert_array_equal(f(*others[1]), f(*others[0]))
            for name, f in pairs.items():
                with self.subTest(name):
                    self.assert_same(*(with_shape(f(*other), x) for other in reversed(others)))

    def test_a_shape_past_the_width_is_refused(self):
        B, G, _ = cores_of(np.random.default_rng(0), 2)
        x = B, G, (2, N + 1)
        for f in (ut3_to_dense, ul.ut3_norm, ul.ut3_even_out, lambda x: ul.ut3_inner_product(x, x)):
            with self.assertRaises(ValueError):
                f(x)


class TestNormAndInnerOfAMaskedChain(Case):
    """A masked chain has zero rows and columns, so the blocks that the norm orthogonalizes are rank deficient: the values are right, and the
    derivatives, which do not pass through the factorizations, are those of the dense formula, at the slots that are not real too."""
    LEGS = ('ones', 'ones'), ('open', 'open'), ('ones', 'open')

    def masked_cases(self):
        for rng, d, C in self.cases():
            (mn, mr), n_y = masks_of(rng, d, C), n - 1
            mn[..., 1], mr[..., 2] = True, True                                                        # no edge without a real slot
            yield (d, C, masked(cores_of(rng, d, C), (mn, mr)),
                   masked(cores_of(rng, d, C, n=n_y), (mn[..., :n_y], np.concatenate([mr[:1], np.roll(mr[1:-1], 1), mr[-1:]]))))

    def test_values(self):
        for d, C, x, y in self.masked_cases():
            for legs in self.LEGS:
                X, Y = closed(dense(x), d, *legs), closed(dense(y), d, *legs)
                for dtype, rtol in ((np.float64, 1e-13), (np.float32, 1e-5)):
                    xt, yt = ((z[0].astype(dtype), z[1].astype(dtype), z[2]) for z in (x, y))
                    got = ul.ut3_norm(xt, *legs), ul.ut3_inner(xt, yt, *legs)
                    self.assertTrue(all(g.dtype == dtype for g in got))
                    np.testing.assert_allclose(got[0], sizes(X, len(C)), rtol=rtol)
                    self.assertLess(np.max(np.abs(got[1] - np.sum(X * Y, axis=tuple(range(len(C), X.ndim)))) / (sizes(X, len(C)) * sizes(Y, len(C)))), rtol)

    def test_a_zero_tensor(self):
        for C in STACKS:
            zero = np.zeros((3,) + C + (n, N)), np.zeros((3,) + C + (r, n, r)), SHAPE
            for legs in self.LEGS:
                self.assert_close(ul.ut3_norm(zero, *legs), np.zeros(C))
                self.assert_close(ul.ut3_inner(zero, zero, *legs), np.zeros(C))

    @unittest.skipUnless(common.jax_available, 'jax is not installed')
    def test_gradients(self):
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_enable_x64', True)

        def tensor(cores, d, legs):
            """The dense tensor by einsums that jax differentiates, a closed leg summed."""
            B, G = cut((*cores, SHAPE[:d]))
            sites = [jnp.einsum('...anb,...no->...aob', G[i], B[i]) for i in range(d)]
            if legs[0] == 'ones':
                sites[0] = sites[0].sum(axis=-3, keepdims=True)
            if legs[1] == 'ones':
                sites[-1] = sites[-1].sum(axis=-1, keepdims=True)
            letters = 'uvwxyz'
            return jnp.einsum(','.join('...%s%s%s' % (letters[i], 'ijk'[i], letters[i + 1]) for i in range(d))
                              + '->...%s%s%s' % (letters[0], 'ijk'[:d], letters[d]), *sites)
        for d, C, x, y in self.masked_cases():
            x, y = (tuple(jnp.asarray(c) for c in z[:2]) for z in (x, y))
            whole = lambda pair: (*pair, SHAPE[:d])
            axes = tuple(range(len(C), len(C) + d + 2))
            for legs in self.LEGS:
                for name, f, by_hand in (
                        ('norm', lambda x, y: ul.ut3_norm(whole(x), *legs).sum(), lambda x, y: jnp.sqrt(jnp.sum(tensor(x, d, legs) ** 2, axis=axes)).sum()),
                        ('inner', lambda x, y: ul.ut3_inner(whole(x), whole(y), *legs).sum(), lambda x, y: jnp.sum(tensor(x, d, legs) * tensor(y, d, legs)))):
                    leaves = lambda pairs: [a for pair in pairs for cores in cut(whole(pair)) for a in cores]
                    want = leaves(jax.grad(by_hand, (0, 1))(x, y))
                    gradient = jax.grad(f, (0, 1))
                    for g in (gradient, jax.jit(gradient)) if legs == ('open', 'open') else (gradient,):
                        with self.subTest(name, legs=legs):
                            for a, b in zip(leaves(g(x, y)), want):
                                self.assert_close(a, b)


# ---------------------------------------------------------------- the sampling functions
W = (2,)
nD, nU, rL, rR = 3, 4, 6, 7                             # the widths of a frame


def frame_of(rng, d, C=()):
    return tuple(rng.standard_normal((d,) + C + core) for core in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR)))


def coordinates_of(rng, d, S=()):
    return rng.standard_normal((d,) + S + (nU, N)), rng.standard_normal((d,) + S + (rL, nD, rR))


def chain(B, G, S):
    """The tensor of ``d`` Tucker cores and ``d`` TT cores, each repeated over the stack ``S``."""
    return dense(tuple([np.broadcast_to(c, S + c.shape[-k:]) for c in cores] for cores, k in ((B, 2), (G, 3))))


def derivative(x, p, S):
    """The derivative of the tensor of ``x`` along ``p``: one core at a time replaced by its direction."""
    (B, G), (dB, dG), d = cut(x), cut(p), len(x[0])
    return sum(chain(B[:i] + [dB[i]] + B[i + 1:], G, S) + chain(B, G[:i] + [dG[i]] + G[i + 1:], S) for i in range(d))


def second_derivative(x, p, q, S):
    """Along ``p`` and ``q``: the derivative along ``p``, a sum over the core that is replaced, differentiated along ``q`` in the others."""
    x, p, q, d, total = cut(x), cut(p), cut(q), len(x[0]), 0.0
    zero = [[np.zeros_like(c) for c in cores] for cores in q]
    for which in (0, 1):
        for i in range(d):
            y, others = [list(c) for c in x], [list(c) for c in q]
            y[which][i], others[which][i] = p[which][i], zero[which][i]
            total = total + derivative(y, others, S)
    return total


def tangent(frame, v, S):
    """``sum_i L .. L (H[i] over D[i], and U[i] over V[i]) R .. R``."""
    (D, U, L, R), (V, H), d = map(list, frame), map(list, v), len(v[0])
    return sum(chain(D, L[:i] + [H[i]] + R[i + 1:], S) + chain(D[:i] + [V[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:], S) for i in range(d))


def sampled(kind, T, sample, d, left, right):
    """The dense tensor ``T``, ``S + (r,) + (N,)*d + (r,)``, closed (or left open) at its legs and sampled: the definitions."""
    is_open = [isinstance(b, str) and b == 'open' for b in (left, right)]
    T = np.moveaxis(T, -1, -1 - d)                                  # S + (r, r) + (N,)*d
    for b, axis in ((right, -1 - d), (left, -1 - d - is_open[1])):
        if not (isinstance(b, str) and b == 'open'):
            T = np.moveaxis(T, axis, -1) @ (np.ones(T.shape[axis]) if isinstance(b, str) else b)
    if kind == 'entries':
        return np.moveaxis(T[(...,) + tuple(sample)], -1, 0)
    out = []
    for i in range(d) if kind == 'probe' else (None,):              # the mode that is left
        zz = []
        for k in range(W[0]):
            z = T if i is None else np.moveaxis(T, i - d, T.ndim - d)
            for j in reversed([j for j in range(d) if j != i]):
                z = z @ sample[j, k]
            zz.append(z)
        out.append(np.stack(zz))
    if kind == 'apply':
        return out[0]
    return np.moveaxis(np.stack(out), -2, -1) if is_open[1] else np.stack(out)      # the right leg follows the mode


class TestThePointOfAFrame(Case):
    """``ufv_point_cores`` and ``ufv_point_cores_masks``: ``D`` with ``L[0], ..., L[d-2], Hc[d-1]``, whichever basis is the wider."""

    def test_the_two_halves(self):
        for rng, d, C in self.cases():
            for a, b in ((rL, rR), (rL, rL), (rL, rL + 2)):         # the widths of the left basis and the right
                w = max(a, b)
                D, U, L, R = (rng.standard_normal((d,) + C + core) for core in ((nD, N), (a, nU, b), (a, nD, a), (b, nD, b)))
                centers = rng.standard_normal((d,) + C + (nU, N)), rng.standard_normal((d,) + C + (a, nD, b))
                T = chain(list(D), list(L[:-1]) + [centers[1][-1]], C)
                point = fo.ufv_point_cores((D, U, L, R), centers)
                self.assertEqual((point[0].shape, point[1].shape), (D.shape, (d,) + C + (w, nD, w)))
                self.assert_close(dense(point), np.pad(T, [(0, 0)] * len(C) + [(0, w - a)] + [(0, 0)] * d + [(0, w - b)]))
                shape, down, up = (N,) * d, rng.random((d,) + C + (nD,)) < 0.6, rng.random((d,) + C + (nU,)) < 0.6
                left, right = (rng.random((d + 1,) + C + (k,)) < 0.6 for k in (a, b))
                masks = fm.ufv_point_cores_masks((down, up, left, right))
                wide = lambda m: np.concatenate([m, np.zeros(m.shape[:-1] + (w - m.shape[-1],), dtype=bool)], axis=-1)
                self.assert_masks(masks, down, np.concatenate([wide(left[:-1]), wide(right[-1:])]))
                clean = fm.ufv_apply_frame_masks((D, U, L, R, shape, (down, up, left, right)))
                Hc = centers[1] * left[:-1][..., None, None] * down[..., None, :, None] * right[1:][..., None, None, :]
                self.assert_equal_arrays(fo.ufv_point_cores(clean, (centers[0], Hc)), masked(point, masks))


class TestTheClosingVectorsOfATangentsChain(Case):
    """Every slot real: the two-block chain closed by the vectors that the function gives is the derivative closed by the point's own."""

    def closing_cases(self):
        for rng, d, C in self.cases():
            for K in ((), (3,), (3, 2)):
                for stack in ((), C):
                    yield rng, d, C, K, lambda k: ('ones', rng.standard_normal(stack + (k,)))

    def all_real(self, d, C, *widths):
        return tuple(np.ones((d + e,) + C + (k,), dtype=bool) for e, k in widths)

    def test_pushforward(self):
        for rng, d, C, K, choices in self.closing_cases():
            x, p = cores_of(rng, d, C), cores_of(rng, d, K + C)
            z = uo.ut3_pushforward((*x, self.all_real(d, C, (0, n), (1, r))), p[:2])
            for a, b in itertools.product(choices(r), repeat=2):
                left, right = uo.ut3_pushforward_boundaries(x, p[:2], a, b)
                self.assertEqual((left.shape, right.shape), (K + C + (2 * r,),) * 2)
                self.assert_close(closed(dense(z[:3]), d, left, right), closed(derivative(x, p, K + C), d, a, b))

    def test_the_t3_of_a_tangent(self):
        for rng, d, C, K, choices in self.closing_cases():
            frame, v, shape = frame_of(rng, d, C), coordinates_of(rng, d, K + C), (N,) * d
            z = uto.utv_to_ut3((*frame, shape, self.all_real(d, C, (0, nD), (0, nU), (1, rL), (1, rR))), v)
            for a, b in itertools.product(choices(rL), choices(rR)):
                left, right = uto.utv_to_ut3_boundaries((*frame, shape), v, a, b)
                self.assertEqual((left.shape, right.shape), (K + C + (rL + rR,),) * 2)
                self.assert_close(closed(dense(z[:3]), d, left, right), closed(tangent(frame, v, K + C), d, a, b))

    def test_a_vector_of_another_length_is_refused(self):
        rng = np.random.default_rng(0)
        x, p, frame, v = cores_of(rng, 2), cores_of(rng, 2), frame_of(rng, 2), coordinates_of(rng, 2)
        for side, k in (('left', rL), ('right', rR)):
            with self.assertRaisesRegex(ValueError, 'the %s boundary vector has shape' % side):
                uo.ut3_pushforward_boundaries(x, p[:2], **{side + '_boundary': np.ones(r - 1)})
            with self.assertRaisesRegex(ValueError, 'the %s boundary vector has shape' % side):
                uto.utv_to_ut3_boundaries((*frame, (N, N)), v, **{side + '_boundary': np.ones(k - 1)})


class TestTheSamplingFunctions(Case):
    """The value and the forward derivative of each kind against the dense tensor sampled by its definition; a transpose against the
    derivative, ``<c, J p> = <J^T c, p>`` sample by sample; a Hessian against the dense second derivative, ``<c, D^2 z[p, q]> = <K p, q>``."""

    def sampling_cases(self):
        rng = np.random.default_rng(0)
        for d in range(1, 4):
            for C, K in (((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))):
                for ends in ('ones', 'given', 'open'):
                    for kind in ('probe', 'apply', 'entries'):
                        with self.subTest(d=d, C=C, K=K, ends=ends, kind=kind):
                            sample = rng.integers(-N, N, (d,) + W) if kind == 'entries' else rng.standard_normal((d,) + W + (N,))
                            legs = lambda *sizes: tuple(rng.standard_normal(k) if ends == 'given' else ends for k in sizes)
                            yield rng, d, C, K, kind, sample, legs

    def assert_pairs(self, lhs, blocks, q):
        """``lhs`` a number per sample, and the pairing of ``blocks``, which keep the samples ``W`` after the sites."""
        self.assert_close(sum((b * p[:, None]).sum(axis=(0,) + tuple(range(2, b.ndim))) for b, p in zip(blocks, q)), lhs)

    def test_at_a_point(self):
        for rng, d, C, K, kind, sample, legs in self.sampling_cases():
            (x, p, q), S = (cores_of(rng, d, stack)[:2] for stack in (C, K + C, K + C)), K + C
            left, right = legs(r, r)
            kw, of = dict(incoming_left=left, incoming_right=right), lambda T: sampled(kind, T, sample, d, left, right)
            f = lambda name: getattr(us, 'ut3_%s%s' % (kind, name))
            z = of(dense(x))
            self.assert_close(f('')(x, sample, **kw), z)
            Jp = of(derivative(x, p, S))
            self.assert_close(f('_corewise_tangent')(x, sample, p, **kw), Jp)
            samples_first = lambda a: (np.moveaxis(a, 1, 0) if kind == 'probe' else a).reshape(W + (-1,)).sum(axis=1)
            c = rng.standard_normal(Jp.shape)
            kept = f('_corewise_transpose')(x, sample, c, sum_over_samples=False, **kw)
            self.assert_pairs(samples_first(c * Jp), kept, p)
            for a, b in zip(f('_corewise_transpose')(x, sample, c, **kw), kept):
                self.assert_close(a, b.sum(axis=1))
            c = rng.standard_normal(z.shape)
            over_K = np.expand_dims(c, 1 + (kind == 'probe')) if K else c
            kept = f('_corewise_hessian')(x, sample, c, p, sum_over_samples=False, **kw)
            self.assert_pairs(samples_first(over_K * of(second_derivative(x, p, q, S))), kept, q)
            for a, b in zip(f('_corewise_hessian')(x, sample, c, p, **kw), kept):
                self.assert_close(a, b.sum(axis=1))

    def test_at_a_frame(self):
        for rng, d, C, K, kind, sample, legs in self.sampling_cases():
            frame, v = frame_of(rng, d, C), coordinates_of(rng, d, K + C)
            left, right = legs(rL, rR)
            kw = dict(incoming_left=left, incoming_right=right)
            Jv = sampled(kind, tangent(frame, v, K + C), sample, d, left, right)
            self.assert_close(getattr(uvs, 'utv_%s' % kind)(frame, v, sample, **kw), Jv)
            c, f = rng.standard_normal(Jv.shape), getattr(uvs, 'utv_%s_transpose' % kind)
            kept = f(frame, sample, c, sum_over_samples=False, **kw)
            pairs = c * Jv
            self.assert_pairs((np.moveaxis(pairs, 1, 0) if kind == 'probe' else pairs).reshape(W + (-1,)).sum(axis=1), kept, v)
            for a, b in zip(f(frame, sample, c, **kw), kept):
                self.assert_close(a, b.sum(axis=1))

    def test_full_sum(self):
        for rng, d, C in self.cases():
            x = cores_of(rng, d, C)[:2]
            self.assert_close(us.ut3_full_sum(x), dense(x).sum(axis=tuple(range(len(C), len(C) + d + 2))))

    def test_unscale_modes(self):
        for rng, d, C in self.cases():
            x, scales = cores_of(rng, d, C)[:2], rng.standard_normal((d, N))
            want = np.moveaxis(dense(x), len(C), -1)                # the modes, then the two legs, last
            for i in range(d):
                want = want * scales[i].reshape((N,) + (1,) * (d - 1 - i + 2))
            self.assert_close(np.moveaxis(dense(ut3_unscale_modes(x, scales)), len(C), -1), want)

    def test_an_entries_index_is_read_by_the_width(self):
        """``-1`` is slot ``N - 1``; ``uniform_index`` counts it from the real mode sizes, and refuses one outside them."""
        rng = np.random.default_rng(0)
        x, index = cores_of(rng, 3)[:2], np.array([-1, 0, -2])
        self.assert_close(us.ut3_entries(x, index), us.ut3_entries(x, np.array([N - 1, 0, N - 2])))
        with self.assertRaisesRegex(IndexError, 'index 5 is out of range for mode 1 of size 5'):
            us.ut3_entries(x, np.array([0, N, 0]))
        np.testing.assert_array_equal(uniform_index(index, (3, 4, 5)), [2, 0, 3])
        for bad, mode in (([3, 0, 0], 0), ([0, -5, 0], 1)):
            with self.assertRaisesRegex(IndexError, 'out of range for mode %d' % mode):
                uniform_index(np.array(bad), (3, 4, 5))


class TestTheMethodsMask(Case):
    """The frontend's sampling methods at gappy masks, the legs' too: what the arrays hold outside the masks changes no
    real entry of a result."""

    def junk(self, arrays, clean):
        return tuple(np.where(c == 0.0, 1e3, a) for a, c in zip(arrays, clean))

    def assert_the_same(self, clean, dirty, real=None):
        """The result at masked arrays, and at the same with junk outside the masks; ``real``: how a covector is read through the masks."""
        clean, dirty = (z.coordinates if hasattr(z, 'coordinates') else (getattr(z, 'array', z),) for z in (clean, dirty))
        if real is not None:
            clean, dirty = real(clean), real(dirty)
            self.assertTrue(all(np.any(a) for a in clean))
        self.assert_equal_arrays(dirty, clean)

    def test_at_a_point(self):
        for rng, d, C in self.cases():
            shape, edges = SHAPE[:d], masks_of(rng, d, C)
            for mask in edges:
                mask[..., 1] = True
            K, holder = (3,), ut3.UT3Masks(*edges)
            zero_out = lambda arrays: um.ut3_apply_masks((*arrays, shape), edges)
            x, p = cores_of(rng, d, C)[:2], cores_of(rng, d, K + C)[:2]
            x0, x1 = (ut3.UniformTuckerTensorTrain(*a, shape, holder) for a in (zero_out(x), self.junk(x, zero_out(x))))
            p0, p1 = (cv.UT3CorewiseTangent(a, shape, holder) for a in (zero_out(p), self.junk(p, zero_out(p))))
            pack = lambda S: ut3.PackedVectors(rng.standard_normal((d,) + S + (N,)), shape)
            index = np.stack([rng.integers(-k, k, W) for k in shape])
            for kind, s, c, cK in (('probe', pack(W), pack(W + C), pack(W + K + C)),
                                   ('apply', pack(W), rng.standard_normal(W + C), rng.standard_normal(W + K + C)),
                                   ('entries', index, rng.standard_normal(W + C), rng.standard_normal(W + K + C))):
                with self.subTest(kind):
                    f = lambda y, name, *args: getattr(y, kind + name)(s, *args)
                    self.assert_the_same(f(x0, ''), f(x1, ''))
                    self.assert_the_same(f(x0, '_corewise_tangent', p0), f(x1, '_corewise_tangent', p1))
                    self.assert_the_same(f(x0, '_corewise_transpose', cK), f(x1, '_corewise_transpose', cK), zero_out)
                    self.assert_the_same(f(x0, '_corewise_hessian', c, p0), f(x1, '_corewise_hessian', c, p1), zero_out)
            self.assert_the_same(x0.sum(), x1.sum())
            scales = ut3.PackedVectors(rng.standard_normal((d, N)), shape)
            self.assert_equal_arrays(*(zero_out(x.unscale_modes(scales).supercores) for x in (x1, x0)))
            T = x0.to_dense()                                       # a negative index counts from the real mode size
            self.assert_close(x1.entries(index), np.moveaxis(T[(...,) + tuple(index)], -1, 0))

    def test_at_a_frame(self):
        for rng, d, C in self.cases():
            shape, K = tuple(int(k) for k in rng.integers(2, N + 1, d)), (3,)
            edges = tuple(rng.random((d + e,) + C + (k,)) < 0.6 for e, k in ((0, nD), (0, nU), (1, rL), (1, rR)))
            for mask in edges:
                mask[..., 1] = True
            stores, v = frame_of(rng, d, C), coordinates_of(rng, d, K + C)
            over_K = fm.ufv_coordinate_masks_over_stack(edges, C, K + C)
            zero_out = lambda arrays: fm.ufv_apply_coordinates_masks(arrays, shape, over_K)
            clean = fm.ufv_apply_frame_masks((*stores, shape, edges))
            f0, f1 = (ubv.UT3Frame(*arrays, shape, ubv.UT3FrameMasks(*edges)) for arrays in (clean, self.junk(stores, clean)))
            v0, v1 = ubv.UT3Tangent(f0, zero_out(v)), ubv.UT3Tangent(f1, self.junk(v, zero_out(v)))
            pack = lambda S: ut3.PackedVectors(rng.standard_normal((d,) + S + (N,)), shape)
            index = np.stack([rng.integers(-k, k, W) for k in shape])
            for kind, s, c in (('probe', pack(W), pack(W + K + C)), ('apply', pack(W), rng.standard_normal(W + K + C)),
                               ('entries', index, rng.standard_normal(W + K + C))):
                with self.subTest(kind):
                    self.assert_the_same(getattr(v0, kind)(s), getattr(v1, kind)(s))
                    self.assert_the_same(getattr(f0, kind + '_transpose')(s, c), getattr(f1, kind + '_transpose')(s, c), zero_out)
            self.assert_close(v1.entries(index), np.moveaxis(v0.to_dense()[(...,) + tuple(index)], -1, 0))

    def test_concatenate_a_generator(self):
        """The frontend reads its pieces twice, their widths and then their arrays: a generator gives what a list gives."""
        rng = np.random.default_rng(0)
        x = ut3.UniformTuckerTensorTrain(*cores_of(rng, 3), ut3.UT3Masks(*masks_of(rng, 3)))
        pieces = [x.segment(0, 1), x.segment(1, 3).widened(n=n + 1, r=r + 1)]
        got, want = (ut3.UniformTuckerTensorTrain.concatenate(xx) for xx in ((y for y in pieces), pieces))
        self.assertEqual(len(want.shape), 3)
        self.assertTrue(got.corewise_equal(want))


class TestTheMasks(Case):
    """The exact masks that each function of the masks returns: host boolean arrays."""

    def test_reverse(self):
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            self.assert_masks(um.ut3_reverse_masks(m), [mn[d - 1 - i] for i in range(d)],
                              [mr[d - i] for i in range(d + 1)])

    def test_segment(self):
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            for a in range(d):
                for b in range(a + 1, d + 1):
                    self.assert_masks(um.ut3_segment_masks(m, a, b), [mn[i] for i in range(a, b)],
                                      [mr[i] for i in range(a, b + 1)])
            with self.assertRaisesRegex(ValueError, 'at least one site'):
                um.ut3_segment_masks(m, d)

    def test_concatenate(self):
        """The pieces of a cut chain join into the chain's masks."""
        for rng, d, C in self.cases(d_min=2):
            m = masks_of(rng, d, C)
            for cut in range(1, d):
                self.assert_masks(um.ut3_concatenate_masks([um.ut3_segment_masks(m, 0, cut), um.ut3_segment_masks(m, cut)]), *m)

    def test_a_seam_that_does_not_fit(self):
        """One slot moved, in one element of a stack: as many real slots, at other places."""
        rng = np.random.default_rng(0)
        for C in STACKS:
            with self.subTest(C=C):
                (n1, r1), (n2, r2) = masks_of(rng, 2, C), masks_of(rng, 1, C)
                r1[-1] = r2[0] = [True, False, True, False, False, True]
                um.ut3_concatenate_masks([(n1, r1), (n2, r2)])
                r2[(0,) + (0,) * len(C)] = [True, True, False, False, False, True]
                with self.assertRaisesRegex(ValueError, r'at bond 2: the right leg of piece 0 and the left leg of piece 1 do not fit: '
                                                        r'their real slots differ at slots \[1, 2\]'):
                    um.ut3_concatenate_masks([(n1, r1), (n2, r2)])

    def test_concatenate_refuses(self):
        rng = np.random.default_rng(0)
        m = masks_of(rng, 2, (2,))
        for other in (dict(n=n + 1), dict(r=r + 1)):
            with self.subTest(other), self.assertRaisesRegex(ValueError, 'different widths'):
                um.ut3_concatenate_masks([m, masks_of(rng, 1, (2,), **other)])
        with self.assertRaisesRegex(ValueError, 'different stack shapes'):
            um.ut3_concatenate_masks([m, masks_of(rng, 1, (3,))])
        with self.assertRaisesRegex(ValueError, 'at least one piece'):
            um.ut3_concatenate_masks([])

    def test_widened(self):
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            wide = lambda mask, k: np.concatenate([mask, np.zeros(mask.shape[:-1] + (k,), dtype=bool)], axis=-1)
            self.assert_masks(um.ut3_widened_masks(m, n=n + 2, r=r + 3), wide(mn, 2), wide(mr, 3))
            self.assert_masks(um.ut3_widened_masks(m, r=r + 1), mn, wide(mr, 1))
            with self.assertRaisesRegex(ValueError, 'must be >= the present ones'):
                um.ut3_widened_masks(m, n=n - 1)

    def test_direct_sum(self):
        for rng, d, C in self.cases():
            x, y = masks_of(rng, d, C), masks_of(rng, d, C, n=n - 1, r=r + 1)
            self.assert_masks(um.ut3_direct_sum_masks(x, y), *(np.concatenate(pair, axis=-1) for pair in zip(x, y)))

    def test_direct_sum_stack(self):
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            for axis, axes in summed_axes(C):
                self.assert_masks(um.ut3_direct_sum_stack_masks(m, axis),
                                  *([one_after_the_other(edge, axes, len(C), (0,)) for edge in mask] for mask in (mn, mr)))

    def test_corewise_add(self):
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            for K in ((), (d,), (3, 2)):
                self.assert_masks(um.ut3_corewise_add_masks(m, K), *([np.broadcast_to(edge, K + edge.shape) for edge in mask] for mask in (mn, mr)))

    def test_squash_tails(self):
        """A closed leg has slot 0 real and no other; whether it was closed by ones or a vector does not matter."""
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            slot_0 = np.broadcast_to(np.arange(r) == 0, C + (r,))
            for left, right in itertools.product(('ones', 'open', np.zeros(r), np.zeros(C + (r,))), repeat=2):
                ends = [mr[end] if isinstance(b, str) and b == 'open' else slot_0 for end, b in ((0, left), (-1, right))]
                self.assert_masks(um.ut3_squash_tails_masks(m, left, right), mn, np.stack([ends[0], *mr[1:-1], ends[1]]))

    def test_unstack_and_stack(self):
        for rng, d, C in self.cases():
            mn, mr = m = masks_of(rng, d, C)
            tree = um.ut3_unstack_masks(m)
            for c in np.ndindex(C):
                leaf = tree
                for k in c:
                    leaf = leaf[k]
                self.assert_masks(leaf, [mn[i][c] for i in range(d)], [mr[i][c] for i in range(d + 1)])
            self.assert_masks(um.ut3_stack_masks(tree), *m)


class TestTheTwoHalves(Case):
    """``masked(f(cores), f_masks(masks)) = f(masked(cores, masks))``, exactly, on gappy masks and legs, up to the mode sizes."""

    def test_masking_commutes(self):
        PAIRS = {'reverse': (uo.ut3_reverse, um.ut3_reverse_masks, ()),
                 'segment': (uo.ut3_segment, um.ut3_segment_masks, (0, -1)),
                 'widened': (lambda x, *args: with_shape(uo.ut3_widened(x, *args), x), um.ut3_widened_masks, (n + 1, r + 2))}
        for rng, d, C in self.cases(d_min=2):
            x, m = cores_of(rng, d, C), masks_of(rng, d, C)
            for name, (on_cores, on_masks, args) in PAIRS.items():
                with self.subTest(name):
                    self.assert_same(masked(on_cores(x, *args), on_masks(m, *args)), on_cores(masked(x, m), *args))

    def test_concatenate(self):
        for rng, d, C in self.cases(d_min=2):
            m = masks_of(rng, d, C)
            xx = [cores_of(rng, 1, C), cores_of(rng, d - 1, C)]
            mm = [um.ut3_segment_masks(m, 0, 1), um.ut3_segment_masks(m, 1)]
            self.assert_same(masked(uo.ut3_concatenate(xx), um.ut3_concatenate_masks(mm)),
                                     uo.ut3_concatenate([masked(p, q) for p, q in zip(xx, mm)]))

    def test_sums(self):
        for rng, d, C in self.cases():
            x, m, y, m_y = cores_of(rng, d, C), masks_of(rng, d, C), cores_of(rng, d, C, n=n - 1, r=r + 1), masks_of(rng, d, C, n=n - 1, r=r + 1)
            on = lambda f, *args: with_shape(f(*args), x)
            self.assert_same(masked(on(ul.ut3_direct_sum, x, y), um.ut3_direct_sum_masks(m, m_y)), on(ul.ut3_direct_sum, masked(x, m), masked(y, m_y)))
            for axis, _ in summed_axes(C):
                self.assert_same(masked(on(ul.ut3_direct_sum_stack, x, axis), um.ut3_direct_sum_stack_masks(m, axis)),
                                 on(ul.ut3_direct_sum_stack, masked(x, m), axis))
            K = (3,)
            p, over_K = cores_of(rng, d, K + C), um.ut3_corewise_add_masks(m, K)
            self.assert_same(masked(on(uo.ut3_corewise_add, x, p[:2]), over_K), on(uo.ut3_corewise_add, masked(x, m), masked(p, over_K)[:2]))

    def test_squash_tails(self):
        """The supercores are masked before the leg is summed: junk in its padding is not removed afterwards."""
        for rng, d, C in self.cases():
            x, m = cores_of(rng, d, C), masks_of(rng, d, C)
            for legs in itertools.product(('ones', 'open', rng.standard_normal(r)), repeat=2):
                squashed, legs_masks = with_shape(uo.ut3_squash_tails(masked(x, m), *legs), x), um.ut3_squash_tails_masks(m, *legs)
                self.assert_same(masked(squashed, legs_masks), squashed)
                self.assert_close(closed(dense(squashed), d, 'ones', 'ones'),
                                  closed(dense(masked(x, m)), d, *('ones' if isinstance(b, str) else b for b in legs)))

    def test_what_keeps_the_masks(self):
        for rng, d, C in self.cases():
            x, m = cores_of(rng, d, C), masks_of(rng, d, C)
            self.assert_same(masked(with_shape(ul.ut3_scale(x, 2.5), x), m), with_shape(ul.ut3_scale(masked(x, m), 2.5), x))
            even = with_shape(ul.ut3_even_out(masked(x, m)), x)
            self.assert_same(masked(even, m), even)

    def test_unstack(self):
        rng = np.random.default_rng(0)
        x, m = cores_of(rng, 3, (2,)), masks_of(rng, 3, (2,))
        for cores, masks, want in zip(uo.ut3_unstack(x), um.ut3_unstack_masks(m), uo.ut3_unstack(masked(x, m))):
            self.assert_same(masked(with_shape(cores, x), masks), with_shape(want, x))


if __name__ == '__main__':
    unittest.main()
