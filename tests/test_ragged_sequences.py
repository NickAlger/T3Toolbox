"""The ragged layer takes sequences only: an entries index is ``d`` integer arrays of one shape ``W`` (numpy's
multi-index), a sample or a probe object of the type of ``z`` is ``d`` arrays, one per mode.

Every index path is checked against numpy's own indexing of the dense tensor and an index loop written here (the
transposes by their adjoint identities against dense tensors built here, never against the engine), eagerly and under
``jax.jit`` with traced members, arrays and lists; every refusal by a written-out table of (call, exception, the
words before the message's first ``;``), with rows whose answer would differ if the order of the checks (the
container, the count, the members) were another; the 18 ragged sampling functions refuse a uniform object, naming the
uniform twin their ``See Also`` names; the batch reads a ragged and a packed index; the released call form of the
optimizers gives the numbers of its array form for the other forms of the index it now takes.
"""
import inspect
import itertools
import math
import re
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.frame_variations_format as bvf
import t3toolbox.optimizers as topt
import t3toolbox.fitting as fitting
import t3toolbox.backend.entries as entries
import t3toolbox.backend.probing as probing
import t3toolbox.backend.apply as apply
import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.sampling_definitions as sdef
import t3toolbox.backend.ut3_sampling as ut3_sampling
import t3toolbox.backend.utv_sampling as utv_sampling
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle
from t3toolbox.backend.uniform_fitting import pack_batch
from t3toolbox.backend.common import jax_available

if jax_available:
    import jax
    import jax.numpy as jnp

SHAPE = (4, 5, 6)
d = len(SHAPE)


def _point(seed=0):
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    frame, variations = bvf.t3_orthogonal_representations(x)
    return x, frame, variations


def _index(W, seed=1):
    rng = np.random.default_rng(seed)
    return tuple(rng.integers(0, N, W) for N in SHAPE)


def _loop(T, idx):
    '''T at the index, by a loop over the samples: T[i0[w], i1[w], i2[w]] for each w in W.'''
    W = np.shape(idx[0])
    out = np.zeros(W + np.shape(T)[d:])
    for w in np.ndindex(*W):
        out[w] = T[tuple(int(m[w]) for m in idx)]
    return out


def _flat(cores):
    return list(cores[0]) + list(cores[1])


def _dense(x, replace):
    '''The dense tensor of ``x`` with the cores ``replace`` ({flat position: core}) put in place of its own.'''
    flat = _flat(x.data)
    for k, core in replace.items():
        flat[k] = core
    return t3.TuckerTensorTrain(tuple(flat[:d]), tuple(flat[d:])).to_dense()


def _inner(a, b):
    return float(sum(np.sum(np.asarray(p) * np.asarray(q)) for p, q in zip(_flat(a), _flat(b))))


class _Setting:
    '''A point, its frame and a tangent, an index of samples ``W``, a weight ``c`` per sample and two directions in
    the cores; the dense tensors the oracles read.'''

    def __init__(self, W):
        self.x, self.frame, self.variations = _point()
        self.v = t3m.T3Tangent(self.frame, self.variations)
        self.X, self.V = self.x.to_dense(), self.v.to_dense()
        self.idx = _index(W)
        rng = np.random.default_rng(2)
        self.c = rng.standard_normal(W)
        self.dx = tuple(tuple(rng.standard_normal(np.shape(a)) for a in s) for s in self.x.data)
        self.dy = tuple(tuple(rng.standard_normal(np.shape(a)) for a in s) for s in self.x.data)
        n = 2 * d
        self.T_dx = sum(_dense(self.x, {k: _flat(self.dx)[k]}) for k in range(n))       # the cores' derivative at dx
        self.S = sum(_dense(self.x, {k: _flat(self.dx)[k], l: _flat(self.dy)[l]})       # the second, at (dx, dy)
                     for k in range(n) for l in range(n) if k != l)
        scatter = np.zeros(SHAPE)
        np.add.at(scatter, self.idx, self.c)                                           # sum_w c_w e_idx(w)
        self.scatter = scatter

    def paths(self):
        '''(name, call on an index, the score of its output, the score's value at self.idx by the oracle).'''
        x, fr, var, v, idx, c, dx, dy = (self.x, self.frame, self.variations, self.v, self.idx, self.c, self.dx,
                                          self.dy)
        same = lambda out: np.asarray(out)
        at_c = lambda T: float(np.sum(c * _loop(T, idx)))
        dense_back = lambda F: np.einsum('wi,wj,wk->ijk', *[np.asarray(f).reshape(-1, f.shape[-1]) for f in F])
        return [
            ('t3_entries', lambda i: entries.t3_entries(x.data, i), same, _loop(self.X, idx)),
            ('dense_entries', lambda i: entries.dense_entries(self.X, i), same, _loop(self.X, idx)),
            ('TuckerTensorTrain.entries', lambda i: x.entries(i), same, _loop(self.X, idx)),
            ('the dense reference', lambda i: sdef.z('entries', fr.data, i), same, _loop(self.X, idx)),
            ('tv_entries', lambda i: entries.tv_entries(fr.data, var.data, i), same, _loop(self.V, idx)),
            ('T3Tangent.entries', lambda i: v.entries(i), same, _loop(self.V, idx)),
            ('t3_entries_corewise_tangent', lambda i: entries.t3_entries_corewise_tangent(x.data, i, dx), same,
             _loop(self.T_dx, idx)),
            ('TuckerTensorTrain.entries_corewise_tangent', lambda i: x.entries_corewise_tangent(i, dx), same,
             _loop(self.T_dx, idx)),
            ('t3_entries_corewise_transpose', lambda i: entries.t3_entries_corewise_transpose(x.data, i, c),
             lambda out: _inner(dx, out), at_c(self.T_dx)),
            ('TuckerTensorTrain.entries_corewise_transpose', lambda i: x.entries_corewise_transpose(i, c),
             lambda out: _inner(dx, out), at_c(self.T_dx)),
            ('t3_entries_corewise_hessian', lambda i: entries.t3_entries_corewise_hessian(x.data, i, c, dx),
             lambda out: _inner(dy, out), at_c(self.S)),
            ('TuckerTensorTrain.entries_corewise_hessian', lambda i: x.entries_corewise_hessian(i, c, dx),
             lambda out: _inner(dy, out), at_c(self.S)),
            ('tv_entries_transpose', lambda i: entries.tv_entries_transpose(fr.data, i, c),
             lambda out: _inner(var.data, out), at_c(self.V)),
            ('T3Tangent.entries_transpose', lambda i: t3m.T3Tangent.entries_transpose(fr, i, c),
             lambda out: _inner(var.data, out.variations.data), at_c(self.V)),
            ('t3_entries_ambient_transpose',
             lambda i: entries.t3_entries_ambient_transpose(i, SHAPE, c, sum_over_samples=True), dense_back,
             self.scatter),
            ('TuckerTensorTrain.entries_ambient_transpose',
             lambda i: t3.TuckerTensorTrain.entries_ambient_transpose(i, SHAPE, c, sum_over_samples=True),
             dense_back, self.scatter),
            ('index_to_one_hot', lambda i: jets.index_to_one_hot(i, SHAPE),
             lambda out: [np.asarray(e) for e in out], [np.eye(N)[m] for N, m in zip(SHAPE, idx)]),
            ('the engine w', lambda i: sv.sampling_variables('entries', x.data, i, ('w',))[0],
             lambda out: [np.asarray(e) for e in out], [np.eye(N)[m] for N, m in zip(SHAPE, idx)]),
            ('pack_index', lambda i: packing.pack_index(i), same, np.stack(idx)),
        ]


def _close(got, want, rtol):
    if isinstance(want, list):
        return len(got) == len(want) and all(_close(g, w, rtol) for g, w in zip(got, want))
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    return got.shape == want.shape and np.allclose(got, want, rtol=rtol, atol=rtol * (1 + np.max(np.abs(want))))


def _forms(idx):
    '''The forms of the same index: its members as arrays (int64, int32), as lists, in a list, as Python ints.'''
    forms = {'arrays': idx, 'int32 arrays': tuple(m.astype(np.int32) for m in idx),
             'lists': tuple(m.tolist() for m in idx), 'a list of lists': [m.tolist() for m in idx]}
    if np.ndim(idx[0]) == 0:
        forms['Python ints'] = tuple(int(m) for m in idx)
    if jax_available:
        forms['jax arrays'] = tuple(jnp.asarray(m) for m in idx)
    return forms


class TestEveryIndexPath(unittest.TestCase):
    '''Every function that reads a ragged index, at W = (), (5,) and (2, 3), each form of the members: the value of
    numpy's own indexing and of an index loop (the transposes: their adjoint identities against dense tensors).'''

    def test_numpy_s_indexing_is_the_loop(self):        # the oracles agree with each other
        s = _Setting((2, 3))
        np.testing.assert_allclose(s.X[s.idx], _loop(s.X, s.idx), rtol=1e-14)

    def test_eagerly(self):
        for W in ((), (5,), (2, 3)):
            s = _Setting(W)
            for name, call, score, want in s.paths():
                for form, index in _forms(s.idx).items():
                    with self.subTest(W=W, path=name, form=form):
                        self.assertTrue(_close(score(call(index)), want, 1e-9 if 'jax' not in form else 1e-4))

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_under_jit_with_traced_members(self):
        '''The members traced, as arrays and as (nested) lists of traced scalars: the reader reads each member with
        the array module of its leaves.'''
        def lists(m):
            return m if m.ndim == 0 else [lists(m[k]) for k in range(m.shape[0])]
        for W in ((), (2, 3)):
            s = _Setting(W)
            traced = tuple(jnp.asarray(m) for m in s.idx)
            for name, call, score, want in s.paths():
                for form, prep in (('traced arrays', lambda *m: tuple(m)),
                                   ('lists of traced scalars', lambda *m: tuple(lists(a) for a in m)),
                                   ('a list of traced arrays', lambda *m: list(m))):
                    with self.subTest(W=W, path=name, form=form):
                        out = jax.jit(lambda *m: call(prep(*m)))(*traced)
                        self.assertTrue(_close(score(out), want, 1e-4))


def _refusal_rows():
    '''(row, label, call, exception, the words before the first ';'): prose's table of refusals, written out.'''
    x, fr, var = _point()
    v = t3m.T3Tangent(fr, var)
    X = x.to_dense()
    idx = _index((7,))
    c = np.ones(7)
    good = idx
    i0, i1, i2 = idx
    # numpy before 1.24 reads an uneven nested list as an object array (from 1.24 it raises): the member is then
    # refused by its dtype ('got dtype object': R1, D2 in the reference), not as unreadable (R3, D2b)
    uneven_is_object = np.lib.NumpyVersion(np.__version__) < '1.24.0'
    rows = []
    # the index paths, each with its words: (prefix of the member rules, the container's, the count's)
    engine = ('sampling_variables: ',
              "sampling_variables: on a ragged frame the entries index is a tuple or a list of 3 integer arrays, each "
              "of shape W (numpy's multi-index)",
              'sampling_variables: the entries index has one member per mode, d = 3')
    frontend = ('',
                "index must be a tuple or a list of 3 integer arrays, one per mode, each of shape W (numpy's "
                "multi-index)",
                'index must have one integer array per mode: expected 3, got %d')

    def a1(f):
        return (f + ': ', f + ": the index is a tuple or a list of d integer arrays, each of shape W (numpy's "
                "multi-index)")
    paths = {
        't3_entries': (lambda i: entries.t3_entries(x.data, i),) + engine,
        'tv_entries': (lambda i: entries.tv_entries(fr.data, var.data, i),) + engine,
        'tv_entries_transpose': (lambda i: entries.tv_entries_transpose(fr.data, i, c),) + engine,
        't3_entries_corewise_tangent': (lambda i: entries.t3_entries_corewise_tangent(x.data, i, x.data),) + engine,
        't3_entries_corewise_transpose': (lambda i: entries.t3_entries_corewise_transpose(x.data, i, c),) + engine,
        't3_entries_corewise_hessian':
            (lambda i: entries.t3_entries_corewise_hessian(x.data, i, c, x.data),) + engine,
        'dense_entries': (lambda i: entries.dense_entries(X, i),) + a1('dense_entries')
        + ('dense_entries: the index has one member per mode, 1 <= d <= T.ndim = 3',),
        't3_entries_ambient_transpose': (lambda i: entries.t3_entries_ambient_transpose(i, SHAPE, c),)
        + a1('t3_entries_ambient_transpose')
        + ('t3_entries_ambient_transpose: the index has one member per mode, len(shape) = 3',),
        'index_to_one_hot': (lambda i: jets.index_to_one_hot(i, SHAPE),) + a1('index_to_one_hot')
        + ('index_to_one_hot: the index has one member per mode, len(shape) = 3',),
        'check_index': (lambda i: packing.check_index(i, SHAPE),) + frontend,
        'TuckerTensorTrain.entries': (lambda i: x.entries(i),) + frontend,
        'TuckerTensorTrain.entries_corewise_transpose': (lambda i: x.entries_corewise_transpose(i, c),) + frontend,
        'TuckerTensorTrain.entries_corewise_tangent': (lambda i: x.entries_corewise_tangent(i, x.data),) + frontend,
        'TuckerTensorTrain.entries_corewise_hessian':
            (lambda i: x.entries_corewise_hessian(i, c, x.data),) + frontend,
        'TuckerTensorTrain.entries_ambient_transpose':
            (lambda i: t3.TuckerTensorTrain.entries_ambient_transpose(i, SHAPE, c),) + frontend,
        'T3Tangent.entries': (lambda i: v.entries(i),) + frontend,
        'T3Tangent.entries_transpose': (lambda i: t3m.T3Tangent.entries_transpose(fr, i, c),) + frontend,
        'the batch, check': (lambda i: LeastSquaresBatch('entries', (), i, None).check(SHAPE),) + frontend,
    }
    packed = np.stack(idx)
    for name, (call, prefix, container, count) in paths.items():
        n_words = (lambda n: count % n) if '%d' in count else (lambda n: count)
        cases = [
            # the container, before the count: one array of d + 1 rows is refused for its form
            ('one array (d,)+W', packed, TypeError, container),
            ('one array of d + 1 rows', np.stack(idx + idx[:1]), TypeError, container),
            ('a 0-d array', np.array(3), TypeError, container),
            ('a generator', (m for m in idx), TypeError, container),
            ('None', None, TypeError, container),
            # the count, before the members: d + 1 members, one of them a float, are refused for their count
            ('()', (), ValueError, n_words(0)),
            ('[]', [], ValueError, n_words(0)),
            ('d + 1 members', idx + idx[:1], ValueError, n_words(4)),
            ('d + 1 members, one a float', (i0, i1.astype(float), i2, i0), ValueError, n_words(4)),
            # the members: the dtype, then the shape
            ('a float member', (i0, i1.astype(float), i2), ValueError,
             prefix + 'index[1] must be an integer array'),
            ('a bool member', (i0, i1 > 2, i2), ValueError, prefix + 'index[1] must be an integer array'),
            ('a Python bool', (True, 0, 1), ValueError, prefix + 'index[0] must be an integer array'),
            ('members (7,), (1,), (7,)', (i0, i1[:1], i2), ValueError,
             prefix + 'index[1] has shape (1,), where index[0] has (7,): the d arrays of an index have one shape W, '
             'exactly (they are not broadcast)'),
            ('members (1,), (7,), (7,)', (i0[:1], i1, i2), ValueError,
             prefix + 'index[1] has shape (7,), where index[0] has (1,): the d arrays of an index have one shape W, '
             'exactly (they are not broadcast)'),
            ('a float member of another shape', (i0, i1[:1].astype(float), i2), ValueError,
             prefix + 'index[1] must be an integer array'),
            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             prefix + 'index[0] must be an integer array' if uneven_is_object else
             prefix + 'index[0] is neither an integer array nor an integer or a (nested) list of integers of one '
             'shape: numpy cannot read it as one array'),
        ]
        if jax_available:
            cases.append(('one jax array', jnp.asarray(packed), TypeError, container))
        if name != 'dense_entries':                 # fewer members than T's axes: the leading ones are its stack
            cases.append(('d - 1 members', idx[:2], ValueError, n_words(2)))
        for label, index, exc, words in cases:
            rows.append((name, label, lambda call=call, index=index: call(index), exc, words))
    # the dense reference states the rule in its own lines
    ref = lambda i: sdef.z('entries', fr.data, i)
    for label, index, exc, words in [
            ('one array (d,)+W', packed, TypeError,
             "the dense reference: the index is a tuple or a list of d integer arrays, each of shape W (numpy's "
             "multi-index)"),
            ('()', (), ValueError, 'the dense reference: the index has one member per mode, d = 3'),
            ('d - 1 members', idx[:2], ValueError, 'the dense reference: the index has one member per mode, d = 3'),
            ('d + 1 members, one a float', (i0, i1.astype(float), i2, i0), ValueError,
             'the dense reference: the index has one member per mode, d = 3'),
            ('a float member', (i0, i1.astype(float), i2), ValueError,
             'the dense reference: index[1] is an integer array (not bool)'),
            ('a bool member', (i0, i1 > 2, i2), ValueError,
             'the dense reference: index[1] is an integer array (not bool)'),
            ('a Python bool', (True, 0, 1), ValueError, 'the dense reference: index[0] is an integer array (not bool)'),
            ('members (7,), (1,), (7,)', (i0, i1[:1], i2), ValueError,
             'the dense reference: index[1] has shape (1,), where index[0] has (7,): one shape W, not broadcast'),
            ('members (1,), (7,), (7,)', (i0[:1], i1, i2), ValueError,
             'the dense reference: index[1] has shape (7,), where index[0] has (1,): one shape W, not broadcast'),
            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             'the dense reference: index[0] is an integer array (not bool)' if uneven_is_object else
             'the dense reference: index[0] is not one array of integers (numpy cannot read it)')]:
        rows.append(('the dense reference', label, lambda index=index: ref(index), exc, words))
    stacked = tuple(tuple(np.stack([a, a]) for a in s) for s in fr.data)
    rows.append(('the dense reference', 'a stacked frame', lambda: sdef.z('entries', stacked, good), ValueError,
                 'the dense reference has no stack C (D[0] has shape (2, 2, 4)): apply it to each element of the '
                 'stack'))
    # the batch's readers, which do not know d: the reader's own guard (R0), a sample of neither form (B0)
    for label, sample, exc, words in [
            ('()', (), ValueError, 'LeastSquaresBatch: the index has no member: one integer array per mode, d >= 1'),
            ('None', None, TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one '
                                      'array whose first axis is the mode (packed)'),
            ('a generator', (m for m in idx), TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d '
                                                         'arrays (ragged) or one array whose first axis is the mode '
                                                         '(packed)'),
            ('a dict', {0: i0}, TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) '
                                           'or one array whose first axis is the mode (packed)'),
            ('a float member', (i0, i1.astype(float), i2), ValueError,
             'LeastSquaresBatch: index[1] must be an integer array'),
            ('members (7,), (1,), (7,)', (i0, i1[:1], i2), ValueError,
             'LeastSquaresBatch: index[1] has shape (1,), where index[0] has (7,): the d arrays of an index have one '
             'shape W, exactly (they are not broadcast)'),
            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             'LeastSquaresBatch: index[0] must be an integer array' if uneven_is_object else
             'LeastSquaresBatch: index[0] is neither an integer array nor an integer or a (nested) list of integers of '
             'one shape: numpy cannot read it as one array')]:
        rows.append(('the batch, n_measurements', label,
                     lambda s=sample: LeastSquaresBatch('entries', (), s, None).n_measurements, exc, words))
        rows.append(('the batch, take', label,
                     lambda s=sample: LeastSquaresBatch('entries', (), s, None).take(np.array([0])), exc, words))
    # the sample and the objects of the type of z of the probe and apply kinds
    ww = [np.ones((2, N)) for N in SHAPE]
    packed_ww = np.ones((3, 2, 6))
    unpack = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'
    jets_words = 'sampling_variables: on a ragged frame the input jets are a tuple or a list of 3 arrays, one per mode'
    vectors = ('vectors must be a tuple or a list of 3 arrays, one per mode, the i-th of shape W+(Ni,) (the ragged '
               'form: check before packing, since a packed array has lost the widths N_i)')
    rows += [
        ('t3_probe', 'one packed array', lambda: probing.t3_probe(x.data, packed_ww), TypeError, jets_words),
        ('t3_apply', 'one packed array', lambda: apply.t3_apply(x.data, packed_ww), TypeError, jets_words),
        ('TuckerTensorTrain.probe', 'one packed array', lambda: x.probe(packed_ww), TypeError, vectors),
        ('TuckerTensorTrain.apply', 'one packed array', lambda: x.apply(packed_ww), TypeError, vectors),
        ('T3Tangent.probe', 'one packed array', lambda: v.probe(packed_ww), TypeError, vectors),
        ('the engine, probe y', 'one array', lambda: sv.sampling_variables('probe', fr.data, ww, ('r',),
                                                                           y=np.zeros((3, 2, 6))),
         TypeError, 'sampling_variables: on a ragged frame y of the probe kind is a tuple or a list of d '
                    'arrays, one per mode'),
        ('the engine, probe full weight', 'one array',
         lambda: sv.sampling_variables('probe', fr.data, ww, ('r',), y=[np.zeros((2, N)) for N in SHAPE],
                                       full_weight=np.ones((3, 1, 6))),
         TypeError, 'sampling_variables: on a ragged frame the full weight of the probe kind is a tuple or a list of '
                    'd arrays, one per mode'),
        ('the engine, apply y', 'a tuple', lambda: sv.sampling_variables('apply', fr.data, ww, ('r',),
                                                                         y=[np.zeros(2)]),
         TypeError, 'sampling_variables: y of the apply kind is one array, of the type of z'),
        ('the engine, entries y', 'a list', lambda: sv.sampling_variables('entries', fr.data, idx, ('r',),
                                                                          y=[np.zeros(7)]),
         TypeError, 'sampling_variables: y of the entries kind is one array, of the type of z'),
        ('check_probe_data', 'one packed array',
         lambda: packing.check_probe_data(np.ones((3, 2, 6)), ww, (), ()), TypeError,
         'the data y of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: check before '
         'packing, since a packed array has lost the widths N_i)'),
        ('check_probe_full_weight', 'one packed array',
         lambda: packing.check_probe_full_weight(np.ones((3, 2, 6)), ww, (), ()), TypeError,
         'the full weight of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: check '
         'before packing, since a packed array has lost the widths N_i)'),
        ('the batch, check', 'a packed probe y',
         lambda: LeastSquaresBatch('probe', (), ww, np.ones((3, 2, 6))).check(SHAPE), TypeError,
         'the data y of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: check before '
         'packing, since a packed array has lost the widths N_i)'),
        ('_check_against_z', 'a probe object as one array',
         lambda: packing._check_against_z('probe', np.ones((3, 2, 4)), ((2, 4), (2, 5), (2, 6)), (0,), ('W',),
                                          'the full weight', ''), TypeError,
         'the full weight of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form)'),
        ('_check_against_z', 'an apply object as a list',
         lambda: packing._check_against_z('apply', [np.ones(2)], (2,), (0,), ('W',), 'the full weight', ''),
         TypeError, 'the full weight of the apply kind is one array, of the type of z'),
        ('t3_probe_ambient_transpose', 'ww one packed array',
         lambda: probing.t3_probe_ambient_transpose(packed_ww, [np.ones((2, 4))] * 3), TypeError,
         't3_probe_ambient_transpose: the input jets ww are a tuple or a list of d arrays, one per mode'),
        ('t3_probe_ambient_transpose', 'c one packed array',
         lambda: probing.t3_probe_ambient_transpose(ww, np.ones((3, 2, 6))), TypeError,
         't3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode'),
        ('t3_apply_ambient_transpose', 'ww one packed array',
         lambda: apply.t3_apply_ambient_transpose(packed_ww, np.ones(2)), TypeError,
         't3_apply_ambient_transpose: the input jets ww are a tuple or a list of d arrays, one per mode'),
        ('dense_probe', 'ww one packed array', lambda: probing.dense_probe(X, packed_ww), TypeError,
         'dense_probe: the input jets ww are a tuple or a list of d arrays, one per mode'),
        ('dense_apply', 'ww one packed array', lambda: apply.dense_apply(X, packed_ww), TypeError,
         'dense_apply: the input jets ww are a tuple or a list of d arrays, one per mode'),
        ('the dense reference', 'ww one packed array', lambda: sdef.z('probe', fr.data, packed_ww), TypeError,
         'the dense reference: the input jets ww are a tuple or a list of d arrays, one per mode'),
        ('the dense reference', 'a probe y as one array',
         lambda: sdef.f('probe', fr.data, ww, y=np.ones((3, 2, 4))), TypeError,
         'the dense reference: the data y of the probe kind is a tuple or a list of d arrays, one per mode'),
        ('the dense reference', 'an apply y as a tuple',
         lambda: sdef.f('apply', fr.data, ww, y=(np.ones(2),)), TypeError,
         'the dense reference: the data y of the apply kind is one array, got a tuple'),
    ]
    # a held indexed variable given as one array on a ragged frame: its count, and what its tuple runs over
    mu, xi, z = sv.sampling_variables('probe', fr.data, ww, ('mu', 'xi', 'z'))
    g, = sv.sampling_variables('probe', fr.data, ww, ('g',), y=[np.zeros((2, N)) for N in SHAPE])
    held = lambda **kw: sv.sampling_variables('probe', fr.data, ww, ('w',), held=sv.HeldVariables(**kw))
    rows += [
        ('t3_probe_corewise_transpose', 'c one packed array',
         lambda: probing.t3_probe_corewise_transpose(x.data, ww, np.zeros((3, 2, 6))), TypeError,
         'sampling_variables: on a ragged frame the held Jp (the c of a transpose, the r of a Hessian) is a tuple or a '
         'list of 3 arrays, one per mode'),
        ('the engine, held', 'z one array', lambda: held(z=np.stack([np.zeros((2, 6))] * 3)), TypeError,
         'sampling_variables: on a ragged frame the held z (the c of a transpose, the r of a Hessian) is a tuple or a '
         'list of 3 arrays, one per mode'),
        ('the engine, held', 'mu one array', lambda: held(mu=mu[0]), TypeError,
         'sampling_variables: on a ragged frame the held mu is a tuple or a list of 4 arrays, one per bond (the two '
         'ends included)'),
        ('the engine, held', 'xi one array', lambda: held(xi=xi[0]), TypeError,
         'sampling_variables: on a ragged frame the held xi is a tuple or a list of 3 arrays, one per core'),
        ('the engine, held', 'g one array', lambda: held(g=np.zeros(3)), TypeError,
         'sampling_variables: on a ragged frame the held g is a tuple or a list of 2 tuples (the blocks of the '
         'Tucker cores, those of the TT cores)'),
        ('the engine, held', 'g[1] one array', lambda: held(g=(g[0], np.zeros(3))), TypeError,
         'sampling_variables: on a ragged frame the held g[1] is a tuple or a list of 3 arrays, one per core'),
    ]
    for _, _, _, _, words in rows:
        assert ';' not in words, words
    rows = [r + (unpack,) if r[4].startswith(('sampling_variables: on a ragged frame the input',
                                               'sampling_variables: on a ragged frame y of the probe',
                                               'sampling_variables: on a ragged frame the full weight of the probe'))
            else r + ('; got dtype object',) if uneven_is_object and r[1] == 'an uneven nested list'
            else r + (None,) for r in rows]
    return rows


class TestTheRefusals(unittest.TestCase):
    '''Every refusal of the rule, by a written-out table: the exception's type and the words before the message's
    first ``;``. The rows of two faults show the order: the container, then the count, then the members (each
    member's dtype, then the shapes).'''

    def test_the_table(self):
        for function, label, call, exc, words, clause in _refusal_rows():
            with self.subTest(function=function, case=label):
                with self.assertRaises(Exception) as caught:
                    call()
                self.assertIs(type(caught.exception), exc, str(caught.exception))
                message = str(caught.exception)
                self.assertEqual(message.split(';')[0], words)
                if clause is not None:
                    self.assertIn(clause, message)

    def test_the_fix_is_named(self):
        '''One array where an index goes names ``tuple(index)``; one packed array where vectors go,
        ``unpack_vectors``.'''
        x, fr, var = _point()
        packed = np.stack(_index((7,)))
        for name, call in (('t3_entries', lambda: entries.t3_entries(x.data, packed)),
                           ('TuckerTensorTrain.entries', lambda: x.entries(packed)),
                           ('dense_entries', lambda: entries.dense_entries(x.to_dense(), packed)),
                           ('index_to_one_hot', lambda: jets.index_to_one_hot(packed, SHAPE))):
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, r'pass tuple\(index\); got one array \(packed\)$'):
                    call()
        for name, call in (('t3_probe', lambda: probing.t3_probe(x.data, np.ones((3, 2, 6)))),
                           ('TuckerTensorTrain.probe', lambda: x.probe(np.ones((3, 2, 6))))):
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, r'for one packed array use packing\.unpack_vectors\(packed, '
                                                       r'mode_sizes\); got one array \(packed\)$'):
                    call()

    def test_the_ambient_transposes_read_the_form_first(self):
        '''The frontend ambient transposes read the mode sizes off ``ww``; given one array or no sequence, the form is
        refused, with ``unpack_vectors`` named, before the sizes are read, and with no count (``d``, the letter: the
        count of what is not a sequence is not known).'''
        for name, call in (('probe_ambient_transpose', t3.TuckerTensorTrain.probe_ambient_transpose),
                           ('apply_ambient_transpose', t3.TuckerTensorTrain.apply_ambient_transpose)):
            for label, ww, given in (('one packed array', np.ones((3, 2, 6)), 'one array (packed)'),
                                     ('a generator', (w for w in ()), 'a generator'), ('None', None, 'a NoneType')):
                with self.subTest(function=name, case=label):
                    with self.assertRaises(TypeError) as caught:
                        call(ww, np.ones(2))
                    self.assertEqual(str(caught.exception),
                                     'vectors must be a tuple or a list of d arrays, one per mode, the i-th of shape '
                                     'W+(Ni,) (the ragged form: check before packing, since a packed array has lost '
                                     'the widths N_i); for one packed array use packing.unpack_vectors(packed, '
                                     'mode_sizes); got ' + given)


class TestRaggedFacesRefuseAUniformObject(unittest.TestCase):
    '''Each of the 18 ragged sampling functions given a uniform point or frame refuses it, naming its uniform twin
    (``'u' + name``, found in ``ut3_sampling`` or ``utv_sampling``), which its ``See Also`` names too.'''

    FACES = {probing: ('t3_probe', 'tv_probe', 'tv_probe_transpose', 't3_probe_corewise_tangent',
                       't3_probe_corewise_transpose', 't3_probe_corewise_hessian'),
             apply: ('t3_apply', 'tv_apply', 'tv_apply_transpose', 't3_apply_corewise_tangent',
                     't3_apply_corewise_transpose', 't3_apply_corewise_hessian'),
             entries: ('t3_entries', 'tv_entries', 'tv_entries_transpose', 't3_entries_corewise_tangent',
                       't3_entries_corewise_transpose', 't3_entries_corewise_hessian')}

    @staticmethod
    def _twin(face):
        for module in (ut3_sampling, utv_sampling):
            if 'u' + face in module.__all__:
                return module.__name__.split('.')[-1] + '.u' + face
        return None

    def test_the_faces_are_the_functions_of_the_three_modules_that_have_a_twin(self):
        for module, faces in self.FACES.items():
            with self.subTest(module=module.__name__):
                with_twin = tuple(f for f in module.__all__ if self._twin(f) is not None)
                self.assertEqual(with_twin, faces)
        self.assertEqual(sum(map(len, self.FACES.values())), 18)

    def test_each_refuses_a_uniform_object_naming_its_twin(self):
        x, fr, _ = _point()
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        uframe = ut3m.UNIFORM_MANIFOLD.frame(ux).data
        for module, faces in self.FACES.items():
            for face in faces:
                function = getattr(module, face)
                first = list(inspect.signature(function).parameters)[0]
                obj = ux.data if first == 'x' else uframe
                rest = [None] * (sum(p.default is inspect.Parameter.empty
                                     for p in inspect.signature(function).parameters.values()) - 1)
                with self.subTest(face=face, given=first):
                    with self.assertRaises(TypeError) as caught:
                        function(obj, *rest)
                    self.assertEqual(
                        str(caught.exception),
                        "%s is the ragged layer's function: its point or frame is tuples of cores (a "
                        "TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform object "
                        "call %s" % (face, self._twin(face)))

    def test_each_see_also_names_its_twin(self):
        for module, faces in self.FACES.items():
            for face in faces:
                with self.subTest(face=face):
                    doc = inspect.getdoc(getattr(module, face))
                    section = re.search(r'\nSee Also\n-+\n(.*?)(\n\n|\Z)', doc, re.S)
                    self.assertIsNotNone(section)
                    names = re.findall(r'^(\S+) :', section.group(1), re.M)
                    self.assertIn('t3toolbox.backend.' + self._twin(face), names)

    def test_the_twin_takes_the_same_arguments(self):
        for module, faces in self.FACES.items():
            for face in faces:
                with self.subTest(face=face):
                    twin_module, twin = self._twin(face).split('.')
                    twin_function = getattr({'ut3_sampling': ut3_sampling, 'utv_sampling': utv_sampling}[twin_module],
                                            twin)
                    self.assertEqual(list(inspect.signature(twin_function).parameters),
                                     list(inspect.signature(getattr(module, face)).parameters))


class TestTheBatchReadsAnIndexInItsForm(unittest.TestCase):
    '''``n_measurements`` and ``take`` of an entries batch on a ragged index (its members arrays, lists, ints) and on
    the packed index ``pack_batch`` makes of it: the samples drawn member by member, ``take`` returning a tuple.'''

    def test_ragged_and_packed(self):
        rng = np.random.default_rng(3)
        for W in ((), (4,), (2, 3)):
            idx = _index(W)
            n = math.prod(W)
            draw = rng.permutation(n)[:min(n, 2)]
            y = np.arange(float(n)).reshape(W)
            for form, index in _forms(idx).items():
                if form == 'jax arrays':
                    continue
                with self.subTest(W=W, form=form):
                    batch = LeastSquaresBatch('entries', (), index, y)
                    self.assertEqual(batch.n_measurements, n)
                    sub = batch.take(draw)
                    self.assertIsInstance(sub.sample, tuple)
                    for got, m in zip(sub.sample, idx):
                        np.testing.assert_array_equal(got, np.ravel(m)[draw])
                    np.testing.assert_array_equal(sub.y, np.ravel(y)[draw])
                    packed = pack_batch(batch)
                    self.assertIsInstance(packed.sample, np.ndarray)
                    np.testing.assert_array_equal(packed.sample, np.stack(idx))
                    self.assertEqual(packed.n_measurements, n)
                    np.testing.assert_array_equal(packed.take(draw).sample, np.stack([np.ravel(m)[draw] for m in idx]))
                    self.assertIs(pack_batch(packed).sample, packed.sample)          # a packed index is kept

    def test_a_packed_index_is_read_along_its_samples(self):
        '''d = 3 modes, W = (7,), a draw of b = 2 <= d: a packed index read the ragged way would gather modes (rows),
        not samples, with no error.'''
        idx = _index((7,))
        batch = pack_batch(LeastSquaresBatch('entries', (), idx, np.zeros(7)))
        draw = np.array([2, 0])
        np.testing.assert_array_equal(batch.take(draw).sample, np.stack(idx)[:, [2, 0]])
        self.assertEqual(batch.n_measurements, 7)

    def test_the_oracle_s_own_sums_read_the_sample_by_the_engine_s_rule(self):
        '''On a ragged frame ``y_block_sumsq`` alone (computed without the engine) refuses what ``f`` (the engine)
        refuses, with the same exception and the same message: an entries index as one array, input jets as one packed
        array, an index of ``d - 1`` members; and both take the ragged index.'''
        x, fr, _ = _point()
        idx = _index((7,))
        ww = [np.ones((7, N)) for N in SHAPE]
        cases = (('entries', 'one array (packed)', np.stack(idx), np.ones(7), TypeError,
                  "sampling_variables: on a ragged frame the entries index is a tuple or a list of 3 integer arrays, "
                  "each of shape W (numpy's multi-index)"),
                 ('probe', 'one packed array', np.ones((3, 7, 6)), ww, TypeError,
                  'sampling_variables: on a ragged frame the input jets are a tuple or a list of 3 arrays, one per '
                  'mode'),
                 ('entries', 'd - 1 members', idx[:2], np.ones(7), ValueError,
                  'sampling_variables: the entries index has one member per mode, d = 3'))
        for kind, label, sample, y, exc, words in cases:
            batch = LeastSquaresBatch(kind, (), sample, y)
            messages = []
            for want in (('y_block_sumsq',), ('f',)):
                with self.subTest(kind=kind, case=label, want=want[0]):
                    with self.assertRaises(exc) as caught:
                        LeastSquaresOracle().query(fr.data, batch, want)
                    self.assertEqual(str(caught.exception).split(';')[0], words)
                    messages.append(str(caught.exception))
            with self.subTest(kind=kind, case=label, want='both'):
                self.assertEqual(len(messages), 2)
                self.assertEqual(messages[0], messages[1])
        batch = LeastSquaresBatch('entries', (), idx, np.arange(7.0))
        (sums,), _ = LeastSquaresOracle().query(fr.data, batch, ('y_block_sumsq',))
        self.assertTrue(np.isclose(float(sums), float(np.sum(np.arange(7.0) ** 2))))

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_take_under_jit(self):
        idx = _index((7,))
        draw = np.array([2, 0, 5])
        for form, index in (('arrays', idx), ('lists', tuple(m.tolist() for m in idx))):
            with self.subTest(form=form):
                batch = LeastSquaresBatch('entries', (), index, np.zeros(7))
                drawn = jax.jit(lambda b, i: b.take(i).sample)(batch, jnp.asarray(draw))
                self.assertIsInstance(drawn, tuple)
                for got, m in zip(drawn, idx):
                    np.testing.assert_array_equal(np.asarray(got), m[draw])
                self.assertEqual(int(jax.jit(lambda b: jnp.asarray(b.n_measurements))(batch)), 7)

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_pack_index_under_jit_with_list_members(self):
        idx = _index((2, 3))
        lists = tuple(m.tolist() for m in idx)
        np.testing.assert_array_equal(np.asarray(jax.jit(lambda: packing.pack_index(lists))()), np.stack(idx))
        traced = jax.jit(lambda *m: packing.pack_index(tuple([a[k] for k in range(a.shape[0])] for a in m)))(
            *[jnp.asarray(m) for m in idx])
        np.testing.assert_array_equal(np.asarray(traced), np.stack(idx))


class TestAFitOfAnIndexWithListMembers(unittest.TestCase):
    '''A ragged entries batch whose members are lists runs as the one whose members are arrays, eagerly and with
    ``use_jit=True`` (which moves the batch onto jax: a list of Python ints becomes a jax array).'''

    def test_newton_cg(self):
        index, data = _old_entries_problem()
        x0 = TestTheReleasedCallForm._x0(False)
        for use_jit in ((False, True) if jax_available else (False,)):
            fits = {}
            for form, sample in (('arrays', tuple(index)), ('lists', tuple(m.tolist() for m in index))):
                with warnings_ignored():
                    fits[form] = topt.newton_cg(t3m.MANIFOLD, LeastSquaresOracle(),
                                                fitting.LeastSquaresBatch('entries', (), sample, data), x0,
                                                use_jit=use_jit, max_newton=3)
            with self.subTest(use_jit=use_jit):
                (xa, sa), (xl, sl) = fits['arrays'], fits['lists']
                self.assertEqual(len(sa['losses']), len(sl['losses']))
                np.testing.assert_allclose(np.asarray(xl.to_dense()), np.asarray(xa.to_dense()),
                                           rtol=1e-5 if use_jit else 1e-12, atol=1e-6 if use_jit else 1e-12)


class TestTheUniformLayer(unittest.TestCase):
    '''The uniform frontend takes the index packed, one array; the uniform engine reads it as one array and refuses a
    dtype that is not an integer one (a bool included), eagerly and under jit; a uniform entries fit refuses it where
    its packed batch enters, before any work.'''

    def setUp(self):
        self.x, _, _ = _point()
        self.ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        self.idx = _index((7,))
        self.X = self.x.to_dense()

    def test_the_frontend_takes_one_array(self):
        np.testing.assert_allclose(self.ux.entries(np.stack(self.idx)), self.X[self.idx], rtol=1e-10)
        head = (r"^UniformTuckerTensorTrain\.entries: index is one integer array of shape \(d,\)\+W on the uniform "
                r"layer; got ")
        for form, index, given in (('a tuple', self.idx, 'a tuple'), ('a list of lists', [m.tolist() for m in self.idx],
                                                                       'a list'), ('()', (), 'a tuple')):
            with self.subTest(form=form):
                with self.assertRaisesRegex(TypeError, head + given + r" \(ragged\); pack numpy's multi-index"):
                    self.ux.entries(index)
        with self.assertRaisesRegex(ValueError, "^sampling_variables: the entries kind's index has one row per mode"):
            self.ux.entries(np.array(3))

    def test_a_dtype_that_is_not_an_integer_one_is_refused(self):
        words = r'^sampling_variables: the entries index must be an integer array; got dtype '
        packed = np.stack(self.idx)
        frame = ut3m.UNIFORM_MANIFOLD.frame(self.ux).data
        for label, index in (('bool', packed > 2), ('float', packed.astype(float))):
            with self.subTest(dtype=label, path='ut3_entries'):
                with self.assertRaisesRegex(ValueError, words):
                    ut3_sampling.ut3_entries(self.ux.data, index)
            with self.subTest(dtype=label, path='utv_entries_transpose'):
                with self.assertRaisesRegex(ValueError, words):
                    utv_sampling.utv_entries_transpose(frame, index, np.ones(7))
            batch = LeastSquaresBatch('entries', (), index, np.zeros(7))
            with self.subTest(dtype=label, path='the oracle, a packed batch'):
                with self.assertRaisesRegex(ValueError, words):
                    LeastSquaresOracle().query(frame, batch, ('f',))
            with self.subTest(dtype=label, path='newton_cg, a packed batch (checked where it enters)'):
                with self.assertRaisesRegex(ValueError, '^unpack_index: index must be an integer array; got dtype'):
                    topt.newton_cg(ut3m.UNIFORM_MANIFOLD, LeastSquaresOracle(),
                                   fitting.LeastSquaresBatch('entries', (), index, np.zeros(7)), self.ux, max_newton=1)
            if jax_available:
                with self.subTest(dtype=label, path='ut3_entries under jit'):
                    with self.assertRaisesRegex(ValueError, words):
                        jax.jit(lambda i: ut3_sampling.ut3_entries(self.ux.data, i))(jnp.asarray(index))


def _old_entries_problem(seed=0, W=40):
    '''An old-form plain entries fit: a (d,)+W index and noisy entries of a fixed target.'''
    rng = np.random.default_rng(200 + seed)
    np.random.seed(300 + seed)
    target = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1)).to_dense()
    index = np.stack([rng.integers(0, N, W) for N in SHAPE])
    return index, target[tuple(index)] + 0.01 * rng.standard_normal(W)


class TestTheReleasedCallForm(unittest.TestCase):
    '''The optimizers' call form of 2026.5.0, ``(geometry, kind, sample, data, x0, ...)``, kind ``'entries'`` or
    ``'entries_derivatives'``: the index given as one ``(d,)+W`` array (the released form, which the translation
    turns into its rows), or as a nested list, a tuple of arrays, or a list of ``d`` integers (one sample), gives the
    numbers of the array form, on a ragged and a uniform ``x0``. Compared at the tolerance of the translation's own
    test (the last loss and the norm of the result, to 1e-8).'''

    @staticmethod
    def _x0(uniform):
        np.random.seed(5)
        x = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
        x = t3.TuckerTensorTrain(tuple(0.3 * b for b in x.data[0]), x.data[1])
        return ut3.UniformTuckerTensorTrain.from_t3(x) if uniform else x

    def _same(self, a, b, label):
        (xa, sa), (xb, sb) = a, b
        self.assertLess(abs(sa['losses'][-1] - sb['losses'][-1]), 1e-8 * abs(sb['losses'][-1]), label)
        na, nb = (float(np.linalg.norm(np.asarray(x.to_dense()))) for x in (xa, xb))
        self.assertLess(abs(na - nb), 1e-8 * nb, label)

    def test_entries(self):
        index, data = _old_entries_problem()
        for uniform in (False, True):
            geometry = ut3m.UNIFORM_MANIFOLD if uniform else t3m.MANIFOLD
            fit = lambda s, y: topt.newton_cg(geometry, 'entries', s, y, self._x0(uniform), max_newton=4)
            with warnings_ignored():
                want = fit(index, data)
                for form, sample in (('a nested list', index.tolist()), ('a tuple', tuple(index)),
                                     ('a list of arrays', list(index))):
                    with self.subTest(uniform=uniform, form=form):
                        self._same(fit(sample, data), want, form)
                with self.subTest(uniform=uniform, form='a list of d integers'):
                    one = index[:, 0]
                    self._same(fit(one.tolist(), data[:1][0]), fit(one, data[:1][0]), 'one sample')

    def test_entries_derivatives(self):
        index, _ = _old_entries_problem(W=30)
        rng = np.random.default_rng(9)
        pp = [rng.standard_normal((30, N)) for N in SHAPE]
        x_t = self._x0(False)
        one_hot = [np.eye(N)[m] for N, m in zip(SHAPE, index)]
        data = np.stack([np.asarray(x_t.apply(one_hot)), np.asarray(x_t.apply_corewise_tangent(one_hot, x_t.data))])
        data = data + 0.01 * rng.standard_normal(data.shape)
        for uniform in (False, True):
            geometry = ut3m.UNIFORM_MANIFOLD if uniform else t3m.MANIFOLD
            fit = lambda s: topt.newton_cg(geometry, 'entries_derivatives', (s, pp), data, self._x0(uniform), order=1,
                                           max_newton=4)
            with warnings_ignored():
                want = fit(index)
                for form, sample in (('a nested list', index.tolist()), ('a tuple', tuple(index))):
                    with self.subTest(uniform=uniform, form=form):
                        self._same(fit(sample), want, form)


class warnings_ignored:
    def __enter__(self):
        import warnings
        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter('ignore')

    def __exit__(self, *exc):
        return self._catch.__exit__(*exc)


if __name__ == '__main__':
    unittest.main()
