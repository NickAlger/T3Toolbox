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
import dataclasses as dc
import inspect
import itertools
import math
import re
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tangent_vectors as ufv
import t3toolbox.tangent_vectors as bvf
import t3toolbox.optimizers as topt
import t3toolbox.fitting as fitting
import t3toolbox.backend.sampling.entries as entries
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.apply as apply
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.reference.sampling_definitions as sdef
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
from t3toolbox.backend.optimization.fitting import LeastSquaresBatch, LeastSquaresOracle
from t3toolbox.backend.optimization.uniform_fitting import pack_batch
from t3toolbox.backend.base.common import jax_available
import _corewise as _cwd

if jax_available:
    import jax
    import jax.numpy as jnp

SHAPE = (4, 5, 6)
d = len(SHAPE)


def _point(seed=0):
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    _p = bvf.t3_orthogonal_representations(x)
    frame, coordinates = _p.frame, _p.centers
    return x, frame, coordinates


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


def _leaves(value):
    '''The arrays of a nested tuple or list of arrays, in order.'''
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _leaves(item)]
    return [np.asarray(value)]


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
        self.x, self.frame, self.coordinates = _point()
        self.v = bvf.T3Tangent(self.frame, self.coordinates)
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
        x, fr, var, v, idx, c, dx, dy = (self.x, self.frame, self.coordinates, self.v, self.idx, self.c, self.dx,
                                          self.dy)
        same = lambda out: np.asarray(out)
        at_c = lambda T: float(np.sum(c * _loop(T, idx)))
        dense_back = lambda F: np.einsum('wi,wj,wk->ijk', *[np.asarray(f).reshape(-1, f.shape[-1]) for f in F])
        return [
            ('t3_entries', lambda i: entries.t3_entries(x.data, i), same, _loop(self.X, idx)),
            ('dense_entries', lambda i: entries.dense_entries(self.X, i), same, _loop(self.X, idx)),
            ('TuckerTensorTrain.entries', lambda i: x.entries(i), same, _loop(self.X, idx)),
            ('the dense reference', lambda i: sdef.z('entries', fr.data, i, centers=var), same,
             _loop(self.X, idx)),
            ('tv_entries', lambda i: entries.tv_entries(fr.data, var, i), same, _loop(self.V, idx)),
            ('T3Tangent.entries', lambda i: v.entries(i), same, _loop(self.V, idx)),
            ('t3_entries_corewise_tangent', lambda i: entries.t3_entries_corewise_tangent(x.data, i, dx), same,
             _loop(self.T_dx, idx)),
            ('TuckerTensorTrain.entries_corewise_tangent', lambda i: x.entries_corewise_tangent(i, _cwd.direction(x, dx)), same,
             _loop(self.T_dx, idx)),
            ('t3_entries_corewise_transpose', lambda i: entries.t3_entries_corewise_transpose(x.data, i, c),
             lambda out: _inner(dx, out), at_c(self.T_dx)),
            ('TuckerTensorTrain.entries_corewise_transpose', lambda i: x.entries_corewise_transpose(i, c).coordinates,
             lambda out: _inner(dx, out), at_c(self.T_dx)),
            ('t3_entries_corewise_hessian', lambda i: entries.t3_entries_corewise_hessian(x.data, i, c, dx),
             lambda out: _inner(dy, out), at_c(self.S)),
            ('TuckerTensorTrain.entries_corewise_hessian', lambda i: x.entries_corewise_hessian(i, c, _cwd.direction(x, dx)).coordinates,
             lambda out: _inner(dy, out), at_c(self.S)),
            ('tv_entries_transpose', lambda i: entries.tv_entries_transpose(fr.data, i, c),
             lambda out: _inner(var, out), at_c(self.V)),
            ('T3Frame.entries_transpose', lambda i: bvf.T3Frame.entries_transpose(fr, i, c),
             lambda out: _inner(var, out.coordinates), at_c(self.V)),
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


_COUNT = {                    # a parse's refusal of an index of the wrong count, by the function: the reference it meets
    'x': 'index and x.tucker_cores disagree on d.', 'frame': 'index and frame.down disagree on d.',
    'self': 'index and self.tucker_cores disagree on d.', 'shape': 'shape and index disagree on d.',
    'T3Tangent.entries': 'index and self.frame.down_tucker_cores disagree on d.',
    'T3Frame.entries_transpose': 'index and self.down_tucker_cores disagree on d.',
}


def _parsed_index(function, reference='shape'):
    '''The start of a parse's refusal of an index, by the case: the container, the members' dtype, then the counts
    (the index against ``reference``, its key in ``_COUNT``).'''
    container = '%s: index must be a tuple or a list (one member per mode)' % function
    count = '%s: %s' % (function, _COUNT[reference])
    dtype = '%s: index[%%d] must have an int dtype' % function
    words = {'one array (d,)+W': container, 'one array of d + 1 rows': container, 'a 0-d array': container,
             'a generator': container, 'None': container, 'one jax array': container,
             '()': count, '[]': count, 'd + 1 members': count, 'd - 1 members': count,
             'd + 1 members, one a float': dtype % 1, 'a float member': dtype % 1, 'a bool member': dtype % 1,
             'a Python bool': dtype % 0, 'a float member of another shape': dtype % 1,
             'members (7,), (1,), (7,)': '%s: index[1] and index[0] disagree on W.' % function,
             'members (1,), (7,), (7,)': '%s: index[1] and index[0] disagree on W.' % function,
             'an uneven nested list': '%s: index[0] is a nested list that numpy reads as no array of one shape'
                                      % function}
    if function == 'dense_entries':      # d is the index's: T has the modes after its stack
        words.update({'()': 'dense_entries: index has no mode', '[]': 'dense_entries: index has no mode',
                      'd + 1 members': 'dense_entries: T has shape (4, 5, 6): 3 axes, where its pattern needs at '
                                       'least 4'})
    return words


def _parsed_vectors(function, name='ww'):
    '''The start of a parse's refusal of per-mode vectors given as one packed array.'''
    return '%s: %s must be a tuple or a list (one member per mode); got one array of shape (3, 2, 6).' % (function, name)


def _is_parse(words):
    '''A row's words are the start of a parse's message (read whole), not a reader's words up to its first ';'.'''
    return not words.startswith(('sampling_variables', 'the dense reference', 'LeastSquaresBatch', 'the data y',
                                 'the full weight', 'check_probe'))


def _refusal_rows():
    '''(row, label, call, exception, the words before the first ';'): prose's table of refusals, written out.'''
    x, fr, var = _point()
    v = bvf.T3Tangent(fr, var)
    X = x.to_dense()
    idx = _index((7,))
    c = np.ones(7)
    good = idx
    i0, i1, i2 = idx
    # numpy before 1.24 reads an uneven nested list as an object array (from 1.24 it raises): the member is then
    # refused by its dtype ('got dtype object': R1, D2 in the reference), not as unreadable (R3, D2b)
    uneven_is_object = np.lib.NumpyVersion(np.__version__) < '1.24.0'
    rows = []
    # the index paths, each with its words: each parses, under its own name ('PARSED', the reference of its count),
    # or the batch's check, under check_index's
    parsed = lambda reference: ('PARSED', reference, None)
    paths = {
        't3_entries': (lambda i: entries.t3_entries(x.data, i),) + parsed('x'),
        'tv_entries': (lambda i: entries.tv_entries(fr.data, var, i),) + parsed('frame'),
        'tv_entries_transpose': (lambda i: entries.tv_entries_transpose(fr.data, i, c),) + parsed('frame'),
        't3_entries_corewise_tangent': (lambda i: entries.t3_entries_corewise_tangent(x.data, i, x.data),)
        + parsed('x'),
        't3_entries_corewise_transpose': (lambda i: entries.t3_entries_corewise_transpose(x.data, i, c),)
        + parsed('x'),
        't3_entries_corewise_hessian':
            (lambda i: entries.t3_entries_corewise_hessian(x.data, i, c, x.data),) + parsed('x'),
        'dense_entries': (lambda i: entries.dense_entries(X, i),) + parsed('shape'),
        't3_entries_ambient_transpose': (lambda i: entries.t3_entries_ambient_transpose(i, SHAPE, c),)
        + parsed('shape'),
        'index_to_one_hot': (lambda i: jets.index_to_one_hot(i, SHAPE),) + parsed('shape'),
        'check_index': (lambda i: packing.check_index(i, SHAPE),) + parsed('shape'),
        'TuckerTensorTrain.entries': (lambda i: x.entries(i),) + parsed('self'),
        'TuckerTensorTrain.entries_corewise_transpose': (lambda i: x.entries_corewise_transpose(i, c).coordinates,)
        + parsed('self'),
        'TuckerTensorTrain.entries_corewise_tangent': (lambda i: x.entries_corewise_tangent(i, _cwd.direction(x, x.data)),)
        + parsed('self'),
        'TuckerTensorTrain.entries_corewise_hessian':
            (lambda i: x.entries_corewise_hessian(i, c, _cwd.direction(x, x.data)).coordinates,) + parsed('self'),
        'TuckerTensorTrain.entries_ambient_transpose':
            (lambda i: t3.TuckerTensorTrain.entries_ambient_transpose(i, SHAPE, c),) + parsed('shape'),
        'T3Tangent.entries': (lambda i: v.entries(i),) + parsed('T3Tangent.entries'),
        'T3Frame.entries_transpose': (lambda i: bvf.T3Frame.entries_transpose(fr, i, c),)
        + parsed('T3Frame.entries_transpose'),
        'the batch, check': (lambda i: LeastSquaresBatch('entries', (), i, None).check(SHAPE),) + ('PARSED', 'shape',
                                                                                                     'check_index'),
    }
    packed = np.stack(idx)
    for name, (call, prefix, reference, who) in paths.items():
        container = count = ''
        n_words = lambda n: count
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
        # a parse: the start of its message, by the case
        cases = [(label, index, exc, _parsed_index(who or name, reference)[label]) for label, index, exc, _ in cases]
        for label, index, exc, words in cases:
            rows.append((name, label, lambda call=call, index=index: call(index), exc, words))
    # the dense reference states the rule in its own lines
    ref = lambda i: sdef.z('entries', fr.data, i, centers=var)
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
                                      'array whose first axis is the mode (uniform)'),
            ('a generator', (m for m in idx), TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d '
                                                         'arrays (ragged) or one array whose first axis is the mode '
                                                         '(uniform)'),
            ('a dict', {0: i0}, TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) '
                                           'or one array whose first axis is the mode (uniform)'),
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
    rows += [
        ('t3_probe', 'one packed array', lambda: probing.t3_probe(x.data, packed_ww), TypeError,
         _parsed_vectors('t3_probe')),
        ('t3_apply', 'one packed array', lambda: apply.t3_apply(x.data, packed_ww), TypeError,
         _parsed_vectors('t3_apply')),
        ('TuckerTensorTrain.probe', 'one packed array', lambda: x.probe(packed_ww), TypeError,
         _parsed_vectors('TuckerTensorTrain.probe')),
        ('TuckerTensorTrain.apply', 'one packed array', lambda: x.apply(packed_ww), TypeError,
         _parsed_vectors('TuckerTensorTrain.apply')),
        ('T3Tangent.probe', 'one packed array', lambda: v.probe(packed_ww), TypeError,
         _parsed_vectors('T3Tangent.probe')),
        ('the engine, probe y', 'one array', lambda: sv.sampling_variables('probe', fr.data, ww, ('r',),
                                                                           y=np.zeros((3, 2, 6)),
                                                                           centers=var),
         TypeError, 'sampling_variables: on a ragged frame y of the probe kind is a tuple or a list of d '
                    'arrays, one per mode'),
        ('the engine, probe full weight', 'one array',
         lambda: sv.sampling_variables('probe', fr.data, ww, ('r',), y=[np.zeros((2, N)) for N in SHAPE],
                                       full_weight=np.ones((3, 1, 6)), centers=var),
         TypeError, 'sampling_variables: on a ragged frame the full weight of the probe kind is a tuple or a list of '
                    'd arrays, one per mode'),
        ('the engine, apply y', 'a tuple', lambda: sv.sampling_variables('apply', fr.data, ww, ('r',),
                                                                         y=[np.zeros(2)], centers=var),
         TypeError, 'the data y of the apply kind is one array, of the type of z'),
        ('the engine, entries y', 'a list', lambda: sv.sampling_variables('entries', fr.data, idx, ('r',),
                                                                          y=[np.zeros(7)],
                                                                          centers=var),
         TypeError, 'the data y of the entries kind is one array, of the type of z'),
        ('check_probe_data', 'one packed array',
         lambda: packing.check_probe_data(np.ones((3, 2, 6)), ww, (), ()), TypeError,
         'check_probe_data: y must be a tuple or a list (one member per mode)'),
        ('check_probe_full_weight', 'one packed array',
         lambda: packing.check_probe_full_weight(np.ones((3, 2, 6)), ww, (), ()), TypeError,
         'check_probe_full_weight: full_weight must be a tuple or a list (one member per mode)'),
        ('the batch, check', 'a packed probe y',
         lambda: LeastSquaresBatch('probe', (), ww, np.ones((3, 2, 6))).check(SHAPE), TypeError,
         'check_probe_data: y must be a tuple or a list (one member per mode)'),
        ('_check_against_z', 'a probe object as one array',
         lambda: packing._check_against_z('probe', np.ones((3, 2, 4)), ((2, 4), (2, 5), (2, 6)), (0,), ('W',),
                                          'the full weight', ''), TypeError,
         'the full weight of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form)'),
        ('_check_against_z', 'an apply object as a list',
         lambda: packing._check_against_z('apply', [np.ones(2)], (2,), (0,), ('W',), 'the full weight', ''),
         TypeError, 'the full weight of the apply kind is one array, of the type of z'),
        ('t3_probe_ambient_transpose', 'ww one packed array',
         lambda: probing.t3_probe_ambient_transpose(packed_ww, [np.ones((2, 4))] * 3), TypeError,
         _parsed_vectors('t3_probe_ambient_transpose')),
        ('t3_probe_ambient_transpose', 'c one packed array',
         lambda: probing.t3_probe_ambient_transpose(ww, np.ones((3, 2, 6))), TypeError,
         _parsed_vectors('t3_probe_ambient_transpose', 'c')),
        ('t3_apply_ambient_transpose', 'ww one packed array',
         lambda: apply.t3_apply_ambient_transpose(packed_ww, np.ones(2)), TypeError,
         _parsed_vectors('t3_apply_ambient_transpose')),
        ('dense_probe', 'ww one packed array', lambda: probing.dense_probe(X, packed_ww), TypeError,
         _parsed_vectors('dense_probe')),
        ('dense_apply', 'ww one packed array', lambda: apply.dense_apply(X, packed_ww), TypeError,
         _parsed_vectors('dense_apply')),
        ('the dense reference', 'ww one packed array', lambda: sdef.z('probe', fr.data, packed_ww,
                                                                      centers=var), TypeError,
         'the dense reference: the input jets ww are a tuple or a list of d arrays, one per mode'),
        ('the dense reference', 'a probe y as one array',
         lambda: sdef.f('probe', fr.data, ww, y=np.ones((3, 2, 4)), centers=var), TypeError,
         'the dense reference: the data y of the probe kind is a tuple or a list of d arrays, one per mode'),
        ('the dense reference', 'an apply y as a tuple',
         lambda: sdef.f('apply', fr.data, ww, y=(np.ones(2),), centers=var), TypeError,
         'the dense reference: the data y of the apply kind is one array, got a tuple'),
    ]
    # a held indexed variable given as one array on a ragged frame: its count, and what its tuple runs over
    mu, xi, z = sv.sampling_variables('probe', fr.data, ww, ('mu', 'xi', 'z'), centers=var)
    g, = sv.sampling_variables('probe', fr.data, ww, ('g',), y=[np.zeros((2, N)) for N in SHAPE],
                               centers=var)
    held = lambda **kw: sv.sampling_variables('probe', fr.data, ww, ('w',), held=sv.HeldVariables(**kw),
                                              centers=var)
    rows += [
        ('t3_probe_corewise_transpose', 'c one packed array',
         lambda: probing.t3_probe_corewise_transpose(x.data, ww, np.zeros((3, 2, 6))), TypeError,
         _parsed_vectors('t3_probe_corewise_transpose', 'c')),
        ('the engine, held', 'z one array', lambda: held(z=np.stack([np.zeros((2, 6))] * 3)), TypeError,
         'sampling_variables: on a ragged frame the held z is a tuple or a list of 3 arrays, one per mode'),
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
        assert ';' not in words or _is_parse(words), words      # a parse's start is read whole
    rows = [r + (unpack,) if r[4].startswith(('sampling_variables: on a ragged frame the input',
                                               'sampling_variables: on a ragged frame y of the probe',
                                               'sampling_variables: on a ragged frame the full weight of the probe'))
            else r + ('; got dtype object',) if uneven_is_object and r[1] == 'an uneven nested list' and not _is_parse(r[4])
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
                if _is_parse(words):
                    self.assertTrue(message.startswith(words), message)      # a parse's message: its start
                else:
                    self.assertEqual(message.split(';')[0], words)
                if clause is not None:
                    self.assertIn(clause, message)

    def test_the_fix_is_named(self):
        '''One array where an index goes names ``tuple(index)``; one packed array where vectors go,
        ``unpack_vectors``.'''
        x, fr, var = _point()
        packed = np.stack(_index((7,)))
        for name, call in (('TuckerTensorTrain.entries', lambda: x.entries(packed)),      # a parse, and its note
                           ('index_to_one_hot', lambda: jets.index_to_one_hot(packed, SHAPE))):
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, r'For one array of shape \(d,\)\+W, pass tuple\(index\)\.$'):
                    call()
        for name, call in (('t3_entries', lambda: entries.t3_entries(x.data, packed)),          # a parse, its note
                           ('dense_entries', lambda: entries.dense_entries(x.to_dense(), packed))):
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, r'^%s: .*\n.*For one array of shape \(d,\)\+W, pass '
                                                       r'tuple\(index\)\.$' % name):
                    call()
        for name, call in (('t3_probe', lambda: probing.t3_probe(x.data, np.ones((3, 2, 6)))),
                           ('TuckerTensorTrain.probe', lambda: x.probe(np.ones((3, 2, 6))))):
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, r'^%s: .*\n.*for one packed array use packing\.unpack_vectors'
                                                       r'\(packed, mode_sizes\)\.$' % name):
                    call()

    def test_the_ambient_transposes_read_the_form_first(self):
        '''The frontend ambient transposes read the mode sizes off ``ww``; given one array or no sequence, the form is
        refused, with ``unpack_vectors`` named, before the sizes are read, and with no count (``d``, the letter: the
        count of what is not a sequence is not known).'''
        for name, call in (('probe_ambient_transpose', t3.TuckerTensorTrain.probe_ambient_transpose),
                           ('apply_ambient_transpose', t3.TuckerTensorTrain.apply_ambient_transpose)):
            for label, ww, given in (('one packed array', np.ones((3, 2, 6)), 'one array (uniform)'),
                                     ('a generator', (w for w in ()), 'a generator'), ('None', None, 'a NoneType')):
                with self.subTest(function=name, case=label):
                    with self.assertRaises(TypeError) as caught:
                        call(ww, np.ones(2))
                    message = str(caught.exception)                     # the method's parse, before any size
                    self.assertTrue(message.startswith('TuckerTensorTrain.%s: ww must be a tuple or a list (one member '
                                                       'per mode); got ' % name), message)
                    self.assertEqual('packing.unpack_vectors(packed, mode_sizes)' in message, ww is not None
                                     and not isinstance(ww, type(w for w in ())), message)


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
        uframe = ufv.ut3_orthogonal_representations(ux).frame.data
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
                    parts = '(tucker_cores, tt_cores); got a tuple of 4' if first == 'x' else \
                        '(down, up, left, right); got a tuple of 6'
                    converter = 'ut3_conversions.ut3_to_t3' if first == 'x' else 'ufv_conversions.ut3frame_to_t3frame'
                    kind = 'point' if first == 'x' else 'frame'
                    self.assertEqual(        # the parse, and its note: the twin and the converter
                        str(caught.exception),
                        "%s: %s must be a tuple %s\n    A ragged %s's stores are tuples or lists of d cores: for d cores "
                        "of one shape pass tuple(...) of the store; a uniform %s (supercores) is the uniform layer's: "
                        "call %s, or convert it whole with %s."
                        % (face, first, parts, kind, kind, self._twin(face), converter))

    def test_each_see_also_names_its_twin(self):
        for module, faces in self.FACES.items():
            for face in faces:
                with self.subTest(face=face):
                    doc = inspect.getdoc(getattr(module, face))
                    section = re.search(r'\nSee Also\n-+\n(.*?)(\n\n|\Z)', doc, re.S)
                    self.assertIsNotNone(section)
                    names = re.findall(r'^(\S+) :', section.group(1), re.M)
                    self.assertIn('t3toolbox.backend.sampling.' + self._twin(face), names)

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
                    with self.assertRaisesRegex(TypeError, 'pack_batch: packs a ragged batch, once'):
                        pack_batch(packed)                                      # a packed index: packed once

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
        x, fr, var = _point()
        idx = _index((7,))
        ww = [np.ones((7, N)) for N in SHAPE]
        cases = (('entries', 'one array (uniform)', np.stack(idx), np.ones(7), TypeError,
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
                        LeastSquaresOracle().query(fr.data, batch, want, centers=var)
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
        x0 = TestAnEntriesFitInEveryFormOfIndex._x0(False)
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
        head = (r"^UniformTuckerTensorTrain\.entries: index must be one array whose first axis is the modes \(the "
                r"uniform form\); got ")
        for form, index, given in (('a tuple', self.idx, 'a tuple of 3'),
                                   ('a list of lists', [m.tolist() for m in self.idx], 'a list of 3'),
                                   ('()', (), 'a tuple of 0'), ('a 0-d array', np.array(3), r'one array of shape \(\)')):
            with self.subTest(form=form):
                with self.assertRaisesRegex(TypeError, head + given + r"  \[.*\](\n.*pack_index\(index\)\.)?$"):
                    self.ux.entries(index)

    def test_a_dtype_that_is_not_an_integer_one_is_refused(self):
        words = r'^sampling_variables: the entries index must be an integer array; got dtype '
        parsed = r'^%s: index must have an int dtype; got '          # the typed entries' parse
        packed = np.stack(self.idx)
        frame, (Vc_sc, Hc_sc) = ufv_conversions.ut3_orthogonal_representations(self.ux.data)
        for label, index in (('bool', packed > 2), ('float', packed.astype(float))):
            with self.subTest(dtype=label, path='ut3_entries'):
                with self.assertRaisesRegex(ValueError, parsed % 'ut3_entries'):
                    ut3_sampling.ut3_entries(self.ux.data, index)
            with self.subTest(dtype=label, path='utv_entries_transpose'):
                with self.assertRaisesRegex(ValueError, parsed % 'utv_entries_transpose'):
                    utv_sampling.utv_entries_transpose(frame, index, np.ones(7))
            batch = LeastSquaresBatch('entries', (), index, np.zeros(7))
            with self.subTest(dtype=label, path='the oracle, a packed batch'):
                with self.assertRaisesRegex(ValueError, words):
                    LeastSquaresOracle().query(frame, batch, ('f',), centers=(Vc_sc, Hc_sc))
            with self.subTest(dtype=label, path='newton_cg, a packed batch (checked where it enters)'):
                with self.assertRaisesRegex(ValueError, '^unpack_index: index must have an int dtype; got'):
                    topt.newton_cg(t3m.MANIFOLD, LeastSquaresOracle(),
                                   fitting.LeastSquaresBatch('entries', (), index, np.zeros(7)), self.ux, max_newton=1)
            if jax_available:
                with self.subTest(dtype=label, path='ut3_entries under jit'):
                    with self.assertRaisesRegex(ValueError, parsed % 'ut3_entries'):
                        jax.jit(lambda i: ut3_sampling.ut3_entries(self.ux.data, i))(jnp.asarray(index))


def _old_entries_problem(seed=0, W=40):
    '''An old-form plain entries fit: a (d,)+W index and noisy entries of a fixed target.'''
    rng = np.random.default_rng(200 + seed)
    np.random.seed(300 + seed)
    target = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1)).to_dense()
    index = np.stack([rng.integers(0, N, W) for N in SHAPE])
    return index, target[tuple(index)] + 0.01 * rng.standard_normal(W)


class TestAnEntriesFitInEveryFormOfIndex(unittest.TestCase):
    '''An entries fit whose index is given as a nested list, as a list of arrays, or as a list of ``d`` integers
    (one sample) gives the numbers of the tuple of arrays, on a ragged and a uniform ``x0`` (the batch packed once).
    Compared at the last loss and the norm of the result, to 1e-8.'''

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
            geometry = t3m.MANIFOLD
            def fit(s, y):
                batch = fitting.LeastSquaresBatch('entries', (), s, y)
                return topt.newton_cg(geometry, LeastSquaresOracle(), batch.pack() if uniform else batch,
                                      self._x0(uniform), max_newton=4)
            with warnings_ignored():
                want = fit(tuple(index), data)
                for form, sample in (('a nested list', index.tolist()), ('a list of arrays', list(index))):
                    with self.subTest(uniform=uniform, form=form):
                        self._same(fit(sample, data), want, form)
                with self.subTest(uniform=uniform, form='a list of d integers'):
                    one = index[:, 0]
                    self._same(fit(one.tolist(), data[:1][0]), fit(tuple(one), data[:1][0]), 'one sample')


class warnings_ignored:
    def __enter__(self):
        import warnings
        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter('ignore')

    def __exit__(self, *exc):
        return self._catch.__exit__(*exc)


class TestTheUniformBackend(unittest.TestCase):
    """The uniform backend takes the packed form only: every refusal of its table with its exception and the words
    before the first ``;`` exactly, the fix it names run (the packer with the width it names turns the refused call
    into the ragged layer's answer, computed on the ragged objects), each argument good in every respect but the one;
    a ``PackedVectors`` where an array is due told its ``.array``; each of the 19 twins given a ragged point or frame,
    and a ragged sample; ``ut3_unscale_modes``, ``pack_batch``, the oracle's own sums, the backend batch's ``W``,
    ``frame_padded_width``; and what a caller of 2026.5.0 meets: the same numbers for packed input, a ``TypeError``
    naming the packer for ragged input, the deleted names gone."""

    SHAPE, N, W = (4, 5, 3), 7, (2,)            # N above every mode size: the width a fix names is the frame's

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)
        self.x = t3.TuckerTensorTrain.randn(self.SHAPE, (2, 3, 2), (1, 2, 2, 1))
        self.u = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=self.N)
        base = t3m.MANIFOLD.base_point(self.x)
        self.rf, self.rc = base.frame, base.centers
        self.uf = ufv.UT3Frame.from_t3frame(self.rf, N=self.N)
        self.uc = ufv_conversions.t3coordinates_to_ut3coordinates(self.rc, N=self.N)
        self.rv = t3m.MANIFOLD.randn(self.rf, tangent_stack_shape=(2,), entrywise=True).coordinates                # K = (2,)
        self.uv = ufv.UT3Tangent.from_t3tangent(bvf.T3Tangent(self.rf, self.rv), N=self.N)
        self.ww = [self.rng.standard_normal(self.W + (n,)) for n in self.SHAPE]
        self.jets = [self.rng.standard_normal((2,) + self.W + (n,)) for n in self.SHAPE]   # order (1,): F_in = (2,)
        self.y = [self.rng.standard_normal(self.W + (n,)) for n in self.SHAPE]
        self.index = tuple(self.rng.integers(0, n, size=6) for n in self.SHAPE)            # W = (6,) for entries
        self.direction = t3.TuckerTensorTrain.randn(self.SHAPE, (2, 3, 2), (1, 2, 2, 1))
        self.ud = ut3.UniformTuckerTensorTrain.from_t3(self.direction, N=self.N, n=self.u.data[0].shape[-2],
                                                       r=self.u.data[1].shape[-1])

    def refused(self, exception, words, fix, call):
        """``call`` raises ``exception``, its message's words before the first ``;`` exactly ``words``, and its
        message ending with ``fix`` exactly (None: no fix asserted): a name that extends the right one fails."""
        with self.assertRaises(exception) as caught:
            call()
        message = str(caught.exception)
        self.assertEqual(message.split(';')[0], words, message)
        if fix is not None:
            self.assertTrue(message.endswith(fix), (fix, message))

    def parsed(self, exception, start, end, call):
        """``call`` raises ``exception`` from a parse: its message starts with ``start`` and ends with ``end`` (its
        note, the way out) exactly."""
        with self.assertRaises(exception) as caught:
            call()
        message = str(caught.exception)
        self.assertTrue(message.startswith(start), (start, message))
        self.assertTrue(message.endswith(end), (end, message))

    def packed_vectors(self, array):
        return ut3.PackedVectors(np.asarray(array), self.SHAPE)

    def assert_probe_close(self, packed, ragged):
        for a, b in zip(packing.unpack_vectors(packed, self.SHAPE), ragged):
            self.assertLess(_rel(a, b), 1e-12)

    # ------------------------------------------------------------------------------------------- the engine: E1 to E14
    def test_E1_the_input_jets(self):
        for kind, order, ww in (('probe', (), self.ww), ('probe', (1,), self.jets), ('apply', (), self.ww),
                                ('apply', (1,), self.jets)):
            fix = 'pack them once with packing.pack_vectors(ww, N=7%s)' % (', len_P=1' if order else '')
            with self.subTest(kind=kind, order=order):
                for given, words in ((list(ww), 'got a list (ragged)'), (tuple(ww), 'got a tuple (ragged)')):
                    self.refused(TypeError, 'sampling_variables: on a uniform frame the input jets are one packed '
                                            'array, (d,)+F_in+W+(N,)', words + '; ' + fix,
                                 lambda: sv.sampling_variables(kind, self.u.data, given, ('z',), order=order))
                (z,) = sv.sampling_variables(kind, self.u.data, packing.pack_vectors(ww, N=7, len_P=len(order)),
                                             ('z',), order=order)                                   # the fix, run
                (want,) = sv.sampling_variables(kind, self.x.data, ww, ('z',), order=order)
                if kind == 'probe':
                    self.assert_probe_close(z, want)
                else:
                    self.assertLess(_rel(z, want), 1e-12)
                pv = ut3.PackedVectors.pack(ww, N=7, order=order)
                self.refused(TypeError, 'sampling_variables: on a uniform frame the input jets are one packed array, '
                                        '(d,)+F_in+W+(N,)', 'got a PackedVectors (its .array is the packed array)',
                             lambda: sv.sampling_variables(kind, self.u.data, pv, ('z',), order=order))
                (z_pv,) = sv.sampling_variables(kind, self.u.data, pv.array, ('z',), order=order)
                self.assertTrue(np.array_equal(z_pv, z))
        # y given (f wanted): the sample is refused all the same, also a ragged one of the padded width
        y, at_N = packing.pack_vectors(self.y, N=7), [self.rng.standard_normal(self.W + (7,)) for _ in self.SHAPE]
        for widths, ww in (("the modes'", self.ww), ('the padded', at_N)):
            with self.subTest(y='given', widths=widths):
                self.refused(TypeError, 'sampling_variables: on a uniform frame the input jets are one packed array, '
                                        '(d,)+F_in+W+(N,)',
                             'got a list (ragged); pack them once with packing.pack_vectors(ww, N=7)',
                             lambda: sv.sampling_variables('probe', self.u.data, list(ww), ('f',), y=y))

    def test_E2_the_entries_index(self):
        words = 'sampling_variables: on a uniform frame the entries index is one integer array, (d,)+W'
        fix = "pack numpy's multi-index with packing.pack_index(index)"
        (want,) = sv.sampling_variables('entries', self.x.data, self.index, ('z',))
        for label, given in (('a tuple', self.index), ('a list', list(self.index)),
                             ('a nested list', [m.tolist() for m in self.index]),
                             ('a bool beside integers', (True, 0, 1))):
            with self.subTest(given=label):
                self.refused(TypeError, words, fix,
                             lambda: sv.sampling_variables('entries', self.u.data, given, ('z',)))
        (z,) = sv.sampling_variables('entries', self.u.data, packing.pack_index(self.index), ('z',))
        self.assertLess(_rel(z, want), 1e-12)
        pv = ut3.PackedVectors(np.stack(self.index), self.SHAPE)                    # W = 6 >= every mode size
        self.refused(TypeError, words, 'got a PackedVectors (its .array is the packed array)',
                     lambda: sv.sampling_variables('entries', self.u.data, pv, ('z',)))
        self.assertLess(_rel(sv.sampling_variables('entries', self.u.data, pv.array, ('z',))[0], want), 1e-12)

    def test_E3_E4_the_data_and_the_full_weight(self):
        packed_ww = packing.pack_vectors(self.ww, N=7)
        full = [0.5 + self.rng.random(self.W + (n,)) for n in self.SHAPE]
        (want,) = sv.sampling_variables('probe', self.x.data, self.ww, ('f',), y=self.y, full_weight=full)
        packed = dict(y=packing.pack_vectors(self.y, N=7), full_weight=packing.pack_vectors(full, N=7))
        for name, what, ragged in (('y', 'y', self.y), ('full_weight', 'the full weight', full)):
            words = ('sampling_variables: on a uniform frame %s of the probe kind is one packed array, '
                     '(d,)+F+W+C+(N,)' % what)
            for given, end in ((list(ragged), 'got a list (ragged); pack it with packing.pack_vectors(%s, N=7)' % name),
                               (self.packed_vectors(packed[name]),
                                'got a PackedVectors (its .array is the packed array)')):
                with self.subTest(argument=name, given=type(given).__name__):
                    self.refused(TypeError, words, end, lambda: sv.sampling_variables(
                        'probe', self.u.data, packed_ww, ('f',), **dict(packed, **{name: given})))
        (f,) = sv.sampling_variables('probe', self.u.data, packed_ww, ('f',), **packed)            # the fix, run
        self.assertLess(_rel(f, want), 1e-12)

    def test_E5_a_held_variable_of_the_type_of_z(self):
        packed_ww = packing.pack_vectors(self.ww, N=7)
        c = [self.rng.standard_normal(self.W + (n,)) for n in self.SHAPE]
        want = probing.t3_probe_corewise_transpose(self.x.data, self.ww, c)
        z = sv.sampling_variables('probe', self.x.data, self.ww, ('z',))[0]
        rows = (('JtJp_seed', 'JtJp', c, 'pack it with packing.pack_vectors(c, N=7)'),
                ('w_tilde', 'Kp', c, 'pack it with packing.pack_vectors(c, N=7)'),
                ('z', 'r', z, 'pack it with packing.pack_vectors(z, N=7)'))
        for name, wanted, ragged, fix in rows:
            words = ('sampling_variables: on a uniform frame the held %s is one packed array, (d,)+F+W+[K]+C+(N,)'
                     % name)
            extra = {'Kp': dict(core_directions=self.ud.data[:2]), 'r': dict(y=packing.pack_vectors(self.y, N=7))}.get(
                wanted, {})
            for given, end in ((list(ragged), 'got a list (ragged); ' + fix),
                               (self.packed_vectors(packing.pack_vectors(ragged, N=7)),
                                'got a PackedVectors (its .array is the packed array)')):
                with self.subTest(held=name, given=type(given).__name__):
                    self.refused(TypeError, words, end, lambda: sv.sampling_variables(
                        'probe', self.u.data, packed_ww, (wanted,), held=sv.HeldVariables(**{name: given}), **extra))
        got = ut3_sampling.ut3_probe_corewise_transpose(self.u.data, packed_ww, packing.pack_vectors(c, N=7))
        for G, ref in zip(got[1], want[1]):                                          # the fix, run: the TT blocks
            self.assertLess(_rel(G[:ref.shape[0], :ref.shape[1], :ref.shape[2]], ref), 1e-12)

    def test_E6_E7_a_held_variable_due_as_one_array(self):
        packed_ww = packing.pack_vectors(self.ww, N=7)
        f, xi = sv.sampling_variables('probe', self.u.data, packed_ww, ('f', 'xi'), y=packing.pack_vectors(self.y, N=7))
        (f_ragged,) = sv.sampling_variables('probe', self.x.data, self.ww, ('f',), y=self.y)
        for layout, point, ww, f_ in (('uniform', self.u.data, packed_ww, f),
                                      ('ragged', self.x.data, self.ww, f_ragged)):
            with self.subTest(layout=layout):
                self.refused(TypeError, 'sampling_variables: the held f is one array of shape ()',
                             'got a tuple of length 1',
                             lambda: sv.sampling_variables('probe', point, ww, ('w',), held=sv.HeldVariables(f=(f_,))))
                self.refused(TypeError, 'sampling_variables: the held f is one array of shape ()',
                             'got a PackedVectors (the held f has no mode axis; a PackedVectors holds a per-mode '
                             'object)',
                             lambda: sv.sampling_variables('probe', point, ww, ('w',), held=sv.HeldVariables(
                                 f=self.packed_vectors(np.zeros((3, 7))))))
                (got,) = sv.sampling_variables('probe', point, ww, ('f',), held=sv.HeldVariables(f=f_))   # the fix
                self.assertEqual(float(got), float(f_))
        self.refused(TypeError, 'sampling_variables: the held xi is one array of shape %s' % (tuple(np.shape(xi)),),
                     'got a PackedVectors (its .array is the packed array)',
                     lambda: sv.sampling_variables('probe', self.u.data, packed_ww, ('z',),
                                                   held=sv.HeldVariables(xi=self.packed_vectors(np.zeros((3, 7))))))
        c = self.rng.standard_normal(self.W)                                         # an apply c: one array, W
        self.parsed(TypeError, 'ut3_apply_corewise_transpose: c must be one array; got a PackedVectors',
                    'c has no mode axis: it is one array; a PackedVectors holds a per-mode object.',
                    lambda: ut3_sampling.ut3_apply_corewise_transpose(self.u.data, packed_ww, self.packed_vectors(
                        np.zeros((3, 7)))))
        ut3_sampling.ut3_apply_corewise_transpose(self.u.data, packed_ww, c)                     # one array: runs

    def test_E8_E9_E10_the_directions_and_Vc(self):
        packed_ww = packing.pack_vectors(self.ww, N=7)
        V, H = self.uv.coordinates
        rV, rH = self.rv
        D_dot, L_dot = self.ud.data[:2]
        widest = lambda store, axis: max(np.shape(core)[axis] for core in store)    # the default widths
        nD, nU = widest(self.rf.data[0], -2), widest(self.rf.data[1], -2)
        rL, rR = widest(self.rf.data[2], -3), widest(self.rf.data[3], -3)
        fix8 = ("a UT3Tangent's .coordinates is (V, H), and ufv_conversions.t3coordinates_to_ut3coordinates("
                "coordinates, N=7, nD=%d, nU=%d, rL=%d, rR=%d) converts ragged coordinates at this frame's widths"
                % (nD, nU, rL, rR))
        n, r = widest(self.x.data[0], -2), max(widest(self.x.data[1], -3), widest(self.x.data[1], -1))
        fix9 = ("a uniform tensor's .data[:2] is (D_dot, G_dot), and ut3_conversions.t3_to_ut3(direction, N=7, "
                "n=%d, r=%d) converts a ragged one at this frame's widths" % (n, r))
        rows = (('V', '(nU,N)', 'coordinates', (tuple(rV), H), (tuple(V), H), fix8),
                ('H', '(rL,nD,rR)', 'coordinates', (V, tuple(rH)), (V, tuple(H)), fix8),
                ('D_dot', '(nD,N)', 'core_directions', (tuple(self.direction.data[0]), L_dot), (tuple(D_dot), L_dot),
                 fix9),
                ('G_dot', '(rG,nD,rG)', 'core_directions', (D_dot, tuple(self.direction.data[1])),
                 (D_dot, tuple(L_dot)), fix9))
        for name, core, argument, at_ragged_sizes, at_padded_sizes, fix in rows:
            frame, wanted = (self.uf.data, 'Jp') if argument == 'coordinates' else (self.u.data, 'Jp')
            words = ('sampling_variables: on a uniform frame the direction %s is one supercore, (d,)+K+C+%s'
                     % (name, core))
            for label, given in (('ragged sizes', at_ragged_sizes), ('padded sizes', at_padded_sizes)):
                with self.subTest(direction=name, sizes=label):
                    self.refused(TypeError, words, 'got a tuple (ragged); ' + fix, lambda: sv.sampling_variables(
                        'probe', frame, packed_ww, (wanted,), **{argument: given}))
            pv = (self.packed_vectors(V), H) if argument == 'coordinates' else (self.packed_vectors(D_dot), L_dot)
            if name in ('V', 'D_dot'):
                self.refused(TypeError, words, 'got a PackedVectors (its .array is the packed array)',
                             lambda: sv.sampling_variables('probe', frame, packed_ww, (wanted,), **{argument: pv}))
        (Jp,) = sv.sampling_variables('probe', self.uf.data, packed_ww, ('Jp',), coordinates=(V, H))    # the fix, run
        self.assert_probe_close(Jp, probing.tv_probe(self.rf.data, self.rv, self.ww))
        (Jp,) = sv.sampling_variables('probe', self.u.data, packed_ww, ('Jp',), core_directions=(D_dot, L_dot))
        self.assert_probe_close(Jp, probing.t3_probe_corewise_tangent(self.x.data, self.ww, self.direction.data))
        words = 'sampling_variables: on a uniform frame the center Vc is one supercore, (d,)+C+(nU,N)'
        Vc_u, Hc_u = self.uc
        self.refused(TypeError, words, "converts ragged centers at this frame's widths", lambda: sv.sampling_variables(
            'probe', self.uf.data, packed_ww, ('z',), centers=(tuple(Vc_u), Hc_u)))
        self.refused(TypeError, words, 'got a PackedVectors (its .array is the packed array)',
                     lambda: sv.sampling_variables('probe', self.uf.data, packed_ww, ('z',),
                                                   centers=(self.packed_vectors(Vc_u), Hc_u)))

    def test_E8_E9_the_fix_names_the_frame_s_widths(self):
        """K7 (decision 157): on a frame padded wider than its default widths the fixes of E8 and E9 name the widths,
        read off the frame, and the conversion they name, run as written, gives the ragged call's values per element
        (at the default widths it meets the shape check, E12). A frame padded unequally, every width its own
        (``N=7, nD=4, nU=5, rL=3, rR=5``: a swapped pair would not convert); a point padded wider
        (``N=7, n=4, r=4``)."""
        packed_ww = packing.pack_vectors(self.ww, N=7)
        frame = ufv_conversions.t3frame_to_ut3frame(self.rf.data, N=7, nD=4, nU=5, rL=3, rR=5)
        centers = ufv_conversions.t3coordinates_to_ut3coordinates(self.rc, N=7, nD=4, nU=5, rL=3, rR=5)
        point = ut3_conversions.t3_to_ut3(self.x.data, N=7, n=4, r=4)
        rv = tuple(tuple(cores) for cores in self.rv)
        rd = tuple(tuple(cores) for cores in self.direction.data)
        rows = (   # (label, frame or point, its centers, argument, the ragged direction, the words' end, the fix as named, ragged)
            ('E8 V on the unequal frame', frame, centers, 'coordinates', rv,
             "got a tuple (ragged); a UT3Tangent's .coordinates is (V, H), and ufv_conversions."
             't3coordinates_to_ut3coordinates(coordinates, N=7, nD=4, nU=5, rL=3, rR=5) converts ragged coordinates at '
             "this frame's widths",
             lambda: ufv_conversions.t3coordinates_to_ut3coordinates(self.rv, N=7, nD=4, nU=5, rL=3, rR=5),
             lambda: ufv_conversions.t3coordinates_to_ut3coordinates(self.rv, N=7),
             lambda: probing.tv_probe(self.rf.data, self.rv, self.ww)),
            ('E9 D_dot on the unequal frame', frame, centers, 'core_directions', rd,
             "got a tuple (ragged); a uniform tensor's .data[:2] is (D_dot, G_dot), and ut3_conversions.t3_to_ut3("
             "direction, N=7, n=4, r=3) converts a ragged one at this frame's widths",
             lambda: ut3_conversions.t3_to_ut3(self.direction.data, N=7, n=4, r=3)[:2],
             lambda: ut3_conversions.t3_to_ut3(self.direction.data)[:2],
             lambda: sv.sampling_variables('probe', self.rf.data, self.ww, ('Jp',),
                                           core_directions=self.direction.data, centers=self.rc)[0]),
            ('E9 D_dot on the wider point', point, None, 'core_directions', rd,
             "got a tuple (ragged); a uniform tensor's .data[:2] is (D_dot, G_dot), and ut3_conversions.t3_to_ut3("
             "direction, N=7, n=4, r=4) converts a ragged one at this frame's widths",
             lambda: ut3_conversions.t3_to_ut3(self.direction.data, N=7, n=4, r=4)[:2],
             lambda: ut3_conversions.t3_to_ut3(self.direction.data)[:2],
             lambda: probing.t3_probe_corewise_tangent(self.x.data, self.ww, self.direction.data)),
        )
        for label, fr, cen, argument, ragged, end, fix, default, reference in rows:
            name = 'V' if argument == 'coordinates' else 'D_dot'
            with self.subTest(row=label):
                with self.assertRaises(TypeError) as caught:
                    sv.sampling_variables('probe', fr, packed_ww, ('Jp',), centers=cen,
                                          **{argument: ragged})
                core = {'V': '(nU,N)', 'D_dot': '(nD,N)'}[name]
                self.assertEqual(str(caught.exception), 'sampling_variables: on a uniform frame the direction %s is '
                                 'one supercore, (d,)+K+C+%s; %s' % (name, core, end))
                (Jp,) = sv.sampling_variables('probe', fr, packed_ww, ('Jp',), centers=cen,
                                              **{argument: fix()})                                  # the fix, run
                self.assert_probe_close(Jp, reference())
                with self.assertRaises(ValueError):                                 # at the default widths: E12
                    sv.sampling_variables('probe', fr, packed_ww, ('Jp',), centers=cen,
                                          **{argument: default()})

    def test_E11_E12_E13_the_supercores_whole(self):
        packed_ww = packing.pack_vectors(self.ww, N=7)
        D, U, L, R, shape, masks = self.uf.data
        V, H = self.uv.coordinates
        rows = (
            ('a size-1 C on U', (D, U[:, None][:, :1], L, R, shape, masks), {},
             "sampling_variables: every supercore must have the frame's d and its stack C, read off D: U has shape "
             "%s, where d = 3 and C = (), so (d,) + C + (the 3 axes of the core) is expected"
             % ((U.shape[0], 1) + U.shape[1:],)),
            ('L of another d', (D, U, L[:2], R, shape, masks), {},
             "sampling_variables: every supercore must have the frame's d and its stack C, read off D: L has shape "
             "%s, where d = 3 and C = (), so (d,) + C + (the 3 axes of the core) is expected" % (L[:2].shape,)),
            ('V of another core size', self.uf.data, dict(coordinates=(V[..., :1, :], H)),
             "sampling_variables: every direction must have the frame's d and its core sizes: V has shape %s, where "
             "d = 3 and the stores give the core axes %s" % (V[..., :1, :].shape, V.shape[-2:])),
            ('V of another d', self.uf.data, dict(coordinates=(V[:2], H)),
             "sampling_variables: every direction must have the frame's d and its core sizes: V has shape %s, where "
             "d = 3 and the stores give the core axes %s" % (V[:2].shape, V.shape[-2:])),
            ('H of another K', self.uf.data, dict(coordinates=(V, H[:, :1])),
             "sampling_variables: the directions must share one stack of directions K and the frame's stack C: H has "
             "shape %s, where V gives K = (2,) and the frame C = (), so (d,) + K + C + (the 3 axes of the core) is "
             "expected" % (H[:, :1].shape,)),
        )
        for label, frame, extra, words in rows:
            with self.subTest(case=label):
                self.refused(ValueError, words, None, lambda: sv.sampling_variables(
                    'probe', frame, packed_ww, ('Jp' if extra else 'xi',), **extra))

    def test_E14_a_packed_sample_of_too_few_axes(self):
        self.refused(ValueError, 'sampling_variables: the packed sample must have the mode axis, the 2 jet axes of '
                                 'the jet shape and the edge: it has shape (3, 2, 7), so (d,) + F_in + W + (N,) with '
                                 'at least 4 axes is expected', None,
                     lambda: sv.sampling_variables('probe', self.u.data, packing.pack_vectors(self.ww, N=7), ('z',),
                                                   order=(1, 1)))

    # ---------------------------------------------------------------------------------------------- the twins: T1, E1
    def twin_calls(self):
        """Each of the 19 twins, called on (its point or frame, its sample), every other argument good and packed."""
        c_probe = packing.pack_vectors([self.rng.standard_normal(self.W + (n,)) for n in self.SHAPE], N=7)
        c_apply, c_entries = self.rng.standard_normal(self.W), self.rng.standard_normal((6,))
        cd = self.ud.data[:2]
        c_probe_K = packing.pack_vectors([self.rng.standard_normal(self.W + (2, n)) for n in self.SHAPE], N=7)
        c_apply_K, c_entries_K = self.rng.standard_normal(self.W + (2,)), self.rng.standard_normal((6, 2))
        uv = self.uv.coordinates
        return {
            'ut3_probe': ('probing.t3_probe', 'point', lambda p, s: ut3_sampling.ut3_probe(p, s)),
            'ut3_apply': ('apply.t3_apply', 'point', lambda p, s: ut3_sampling.ut3_apply(p, s)),
            'ut3_entries': ('entries.t3_entries', 'point', lambda p, s: ut3_sampling.ut3_entries(p, s)),
            'ut3_full_sum': ('t3_operations.t3_sum', 'point', lambda p, s: ut3_sampling.ut3_full_sum(p)),
            'ut3_probe_corewise_tangent': ('probing.t3_probe_corewise_tangent', 'point',
                                           lambda p, s: ut3_sampling.ut3_probe_corewise_tangent(p, s, cd)),
            'ut3_apply_corewise_tangent': ('apply.t3_apply_corewise_tangent', 'point',
                                           lambda p, s: ut3_sampling.ut3_apply_corewise_tangent(p, s, cd)),
            'ut3_entries_corewise_tangent': ('entries.t3_entries_corewise_tangent', 'point',
                                             lambda p, s: ut3_sampling.ut3_entries_corewise_tangent(p, s, cd)),
            'ut3_probe_corewise_transpose': ('probing.t3_probe_corewise_transpose', 'point',
                                             lambda p, s: ut3_sampling.ut3_probe_corewise_transpose(p, s, c_probe)),
            'ut3_apply_corewise_transpose': ('apply.t3_apply_corewise_transpose', 'point',
                                             lambda p, s: ut3_sampling.ut3_apply_corewise_transpose(p, s, c_apply)),
            'ut3_entries_corewise_transpose': ('entries.t3_entries_corewise_transpose', 'point',
                                               lambda p, s: ut3_sampling.ut3_entries_corewise_transpose(p, s,
                                                                                                        c_entries)),
            'ut3_probe_corewise_hessian': ('probing.t3_probe_corewise_hessian', 'point',
                                           lambda p, s: ut3_sampling.ut3_probe_corewise_hessian(p, s, c_probe, cd)),
            'ut3_apply_corewise_hessian': ('apply.t3_apply_corewise_hessian', 'point',
                                           lambda p, s: ut3_sampling.ut3_apply_corewise_hessian(p, s, c_apply, cd)),
            'ut3_entries_corewise_hessian': ('entries.t3_entries_corewise_hessian', 'point',
                                             lambda p, s: ut3_sampling.ut3_entries_corewise_hessian(p, s, c_entries,
                                                                                                      cd)),
            'utv_probe': ('probing.tv_probe', 'frame', lambda f, s: utv_sampling.utv_probe(f, uv, s)),
            'utv_apply': ('apply.tv_apply', 'frame', lambda f, s: utv_sampling.utv_apply(f, uv, s)),
            'utv_entries': ('entries.tv_entries', 'frame', lambda f, s: utv_sampling.utv_entries(f, uv, s)),
            'utv_probe_transpose': ('probing.tv_probe_transpose', 'frame',
                                    lambda f, s: utv_sampling.utv_probe_transpose(f, s, c_probe_K)),
            'utv_apply_transpose': ('apply.tv_apply_transpose', 'frame',
                                    lambda f, s: utv_sampling.utv_apply_transpose(f, s, c_apply_K)),
            'utv_entries_transpose': ('entries.tv_entries_transpose', 'frame',
                                      lambda f, s: utv_sampling.utv_entries_transpose(f, s, c_entries_K)),
        }

    def test_T1_each_twin_refuses_a_ragged_point_or_frame(self):
        import t3toolbox.backend.algebra.t3_operations as t3_operations
        modules = dict(probing=probing, apply=apply, entries=entries, t3_operations=t3_operations)
        calls = self.twin_calls()
        self.assertEqual(sorted(calls), sorted(ut3_sampling.__all__ + utv_sampling.__all__))      # all 19
        for name, (twin, on, call) in calls.items():
            entries_kind = 'entries' in name
            packed = packing.pack_index(self.index) if entries_kind else packing.pack_vectors(self.ww, N=7)
            uniform, ragged = (self.u.data, self.x.data) if on == 'point' else (self.uf.data, self.rf.data)
            with self.subTest(twin=name):
                given = 'data' if name == 'ut3_full_sum' else 'x' if on == 'point' else 'frame'
                self.parsed(TypeError, '%s: %s must be a tuple (' % (name, given),
                            "is the ragged layer's: call %s, or convert it whole with %s."
                            % (twin, 'ut3_conversions.t3_to_ut3' if on == 'point' else
                               'ufv_conversions.t3frame_to_ut3frame'), lambda: call(ragged, packed))
                module, function = twin.split('.')
                self.assertTrue(callable(getattr(modules[module], function)))       # the twin it names exists
                call(uniform, packed)                                                # the uniform object runs

    def test_E1_E2_each_twin_refuses_a_ragged_sample(self):
        for name, (twin, on, call) in self.twin_calls().items():
            if name == 'ut3_full_sum':                                                 # no sample
                continue
            uniform = self.u.data if on == 'point' else self.uf.data
            with self.subTest(twin=name):
                if 'entries' in name:
                    self.parsed(TypeError, '%s: index must be one array whose first axis is the modes (the uniform '
                                           'form); got a tuple of 3' % name, 'packing.pack_index(index).',
                                lambda: call(uniform, self.index))
                else:
                    self.parsed(TypeError, '%s: ww must be one array; got a list of 3' % name,
                                'packing.pack_vectors(ww, N=7).', lambda: call(uniform, list(self.ww)))

    def test_the_twins_give_the_ragged_values_on_packed_input(self):
        """What a 2026.5.0 caller meets with packed input: the numbers of the ragged twin (probe packed out)."""
        packed = packing.pack_vectors(self.ww, N=7)
        self.assert_probe_close(ut3_sampling.ut3_probe(self.u.data, packed), probing.t3_probe(self.x.data, self.ww))
        self.assertLess(_rel(ut3_sampling.ut3_apply(self.u.data, packed), apply.t3_apply(self.x.data, self.ww)), 1e-12)
        self.assertLess(_rel(ut3_sampling.ut3_entries(self.u.data, packing.pack_index(self.index)),
                             entries.t3_entries(self.x.data, self.index)), 1e-12)
        self.assert_probe_close(utv_sampling.utv_probe(self.uf.data, self.uv.coordinates, packed),
                                probing.tv_probe(self.rf.data, self.rv, self.ww))
        self.assertLess(_rel(ut3_sampling.ut3_full_sum(self.u.data), np.sum(self.x.to_dense())), 1e-12)

    # ------------------------------------------------------------------------------ ut3_unscale_modes: S1 to S3
    def test_S1_S2_S3_ut3_unscale_modes(self):
        import t3toolbox.backend.sampling.data_preparation as prep
        scales = [1.0 + self.rng.random(n) for n in self.SHAPE]
        packed = packing.pack_vectors(scales, N=7)
        layer = ("ut3_unscale_modes is the uniform layer's function: x is a UniformTuckerTensorTrain's .data "
                 "(supercores); for a ragged tensor's .data call t3_unscale_modes.")
        self.refused(TypeError, 'ut3_unscale_modes: x must be a tuple (tucker_supercore, tt_supercore, shape, masks)',
                     layer, lambda: prep.ut3_unscale_modes(self.x.data, packed))
        self.refused(TypeError, 'ut3_unscale_modes: scales must be one array', 'pack them with '
                     'packing.pack_vectors(scales, N=N).', lambda: prep.ut3_unscale_modes(self.u.data, list(scales)))
        self.refused(TypeError, 'ut3_unscale_modes: scales must be one array',
                     'A PackedVectors holds the packed array as its .array (and unpacks itself: .unpack()).',
                     lambda: prep.ut3_unscale_modes(self.u.data, self.packed_vectors(packed)))
        self.refused(ValueError, 'ut3_unscale_modes: scales has shape (3, 6)', 'packed: (d, N) = (3, 7)',
                     lambda: prep.ut3_unscale_modes(self.u.data, packing.pack_vectors(scales, N=6)))
        for d in (1, 2):                                        # another d: (1, N) would broadcast, never allowed
            with self.assertRaisesRegex(ValueError, r'^ut3_unscale_modes: scales and x.tucker_supercore disagree on '
                                                    r'd\.'):
                prep.ut3_unscale_modes(self.u.data, packed[:d])
        import t3toolbox.backend.algebra.t3_conversions as t3_conversions
        import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
        got = prep.ut3_unscale_modes(self.u.data, packed)                                     # the fix, run
        want = prep.t3_unscale_modes(self.x.data, scales)
        self.assertLess(_rel(ut3_conversions.ut3_to_dense(got), t3_conversions.t3_to_dense(want)), 1e-12)

    def test_S4_S5_the_parts_of_x(self):
        """``ut3_unscale_modes`` reads the parts of ``x`` against the shapes its Tucker supercore gives before
        anything is selected: each part alone wrong, every other part good, a ``TypeError`` for a TT supercore that is
        not one array and a ``ValueError`` naming the part, the shape found and the shape due (numpy's broadcast error
        from the selection before)."""
        import t3toolbox.backend.sampling.data_preparation as prep
        packed = packing.pack_vectors([1.0 + self.rng.random(n) for n in self.SHAPE], N=7)
        B, G, shape, (down, left) = self.u.data                 # (3, 3, 7), (3, 2, 3, 2): d = 3, n = 3, N = 7, r = 2
        rows = (                                                # the parse names the part that does not fit
            (TypeError, 'x.tt_supercore', (B, tuple(G), shape, (down, left))),
            (ValueError, 'x.tucker_supercore', (B[:, 0], G, shape, (down, left))),
            (ValueError, 'x.tt_supercore', (B, G[..., 0], shape, (down, left))),
            (ValueError, 'x.tt_supercore', (B, G[..., :1], shape, (down, left))),
            (ValueError, 'x.shape', (B, G, shape[:2], (down, left))),
            (ValueError, 'x.masks.tucker_edge_mask', (B, G, shape, (down[:, :1], left))),
            (ValueError, 'x.masks.tt_edge_mask', (B, G, shape, (down, left[:3]))),
        )
        for error, part, x in rows:
            with self.subTest(part=part, shapes=repr([np.shape(a) for a in x[:2]])):
                with self.assertRaises(error) as caught:
                    prep.ut3_unscale_modes(x, packed)
                self.assertTrue(str(caught.exception).startswith('ut3_unscale_modes: '), str(caught.exception))
                self.assertIn(part, str(caught.exception).split('\n')[0] + str(caught.exception))
        prep.ut3_unscale_modes((B, G, shape, (down, left)), packed)                      # the good parts: run

    def test_E1_E5_a_PackedVectors_through_the_twins(self):
        """A frontend ``PackedVectors`` handed to a twin as its sample, or as the ``c`` a transpose flips, is told its
        ``.array`` (before, the engine's ``ValueError`` on a 0-d shape, and Python's ``TypeError`` before that); its
        ``.array`` passed gives the ragged twin's values."""
        ww = ut3.PackedVectors.pack(self.ww, N=7)
        c_ragged = [self.rng.standard_normal(self.W + (n,)) for n in self.SHAPE]
        c = ut3.PackedVectors.pack(c_ragged, N=7)
        end = 'A PackedVectors holds the packed array as its .array (and unpacks itself: .unpack()).'
        self.parsed(TypeError, 'ut3_probe: ww must be one array; got a PackedVectors', end,
                    lambda: ut3_sampling.ut3_probe(self.u.data, ww))
        self.parsed(TypeError, 'ut3_probe_corewise_transpose: c must be one array; got a PackedVectors', end,
                    lambda: ut3_sampling.ut3_probe_corewise_transpose(self.u.data, ww.array, c))
        self.assert_probe_close(ut3_sampling.ut3_probe(self.u.data, ww.array), probing.t3_probe(self.x.data, self.ww))
        got = ut3_sampling.ut3_probe_corewise_transpose(self.u.data, ww.array, c.array)
        want = probing.t3_probe_corewise_transpose(self.x.data, self.ww, c_ragged)
        for G, ref in zip(got[1], want[1]):                                          # the TT blocks, the real slots
            self.assertLess(_rel(G[:ref.shape[0], :ref.shape[1], :ref.shape[2]], ref), 1e-12)

    def test_a_number_as_the_sample_or_a_held_Jp(self):
        """A number where a packed array is due: a 0-d array is one array of the wrong shape, a ``ValueError`` in the
        engine's words (Python's ``TypeError`` or numpy's ``IndexError`` before the shapes were read whole); a Python
        float is not an array, the reader's ``TypeError``, as for anything else that is not one array."""
        for kind in ('probe', 'apply'):
            with self.subTest(kind=kind):
                self.refused(ValueError, 'sampling_variables: the packed sample must have the mode axis, the 0 jet '
                                         'axes of the jet shape and the edge: it has shape (), so (d,) + F_in + W + '
                                         '(N,) with at least 2 axes is expected', None,
                             lambda: sv.sampling_variables(kind, self.u.data, np.array(1.0), ('z',)))
                self.refused(TypeError, 'sampling_variables: on a uniform frame the input jets are one packed array, '
                                        '(d,)+F_in+W+(N,)',
                             'got a float; pack them once with packing.pack_vectors(ww, N=7)',
                             lambda: sv.sampling_variables(kind, self.u.data, 1.0, ('z',)))
        self.refused(ValueError, "sampling_variables: the entries kind's index has one row per mode, shape (d,) + W "
                                 'with d = 3', 'got shape ()',
                     lambda: sv.sampling_variables('entries', self.u.data, np.array(1), ('z',)))
        self.refused(TypeError, 'sampling_variables: on a uniform frame the entries index is one integer array, '
                                '(d,)+W', "got a float; pack numpy's multi-index with packing.pack_index(index)",
                     lambda: sv.sampling_variables('entries', self.u.data, 1.0, ('z',)))
        packed_ww = packing.pack_vectors(self.ww, N=7)
        self.refused(ValueError, 'sampling_variables: the held Jp has shape ()', 'expected (3, 2, 7)',
                     lambda: sv.sampling_variables('probe', self.u.data, packed_ww, ('JtJp',),
                                                   held=sv.HeldVariables(Jp=np.array(1.0))))
        self.refused(TypeError, 'sampling_variables: on a uniform frame the held Jp is one packed array, '
                                '(d,)+F+W+[K]+C+(N,)', 'got a float; pack it with packing.pack_vectors(Jp, N=7)',
                     lambda: sv.sampling_variables('probe', self.u.data, packed_ww, ('JtJp',),
                                                   held=sv.HeldVariables(Jp=1.0)))

    # ------------------------------------------------------------------ a store in the other layout's form: F1 to F4
    F_UNIFORM = ("sampling_variables: a uniform {whose} are supercores, one array each (its layout is read off the "
                 'first, {first}); got {S} as {given}; stack padded slices with np.stack({S}), and convert a ragged '
                 '{what} whole with {converter}')
    F_RAGGED = ('sampling_variables: a ragged {whose} are tuples or lists of d cores (its layout is read off the '
                'first, {first}); got {S} as {given}; for d cores of one shape pass tuple({S}), and convert a uniform '
                '{what} whole with {converter}')

    def store_readers(self, frame, centers, uniform):
        """The readers of a frame or a point that reach ``frame_form``: the engine, the twin of its module, the oracle
        and the public reader ``frame_stack_shape``."""
        ww = packing.pack_vectors(self.ww, N=7) if uniform else self.ww
        batch = LeastSquaresBatch('probe', (), list(self.ww), list(self.y))
        batch = pack_batch(batch, 7) if uniform else batch
        twin = {(True, 6): lambda: utv_sampling.utv_probe(frame, self.uv.coordinates, ww),
                (True, 4): lambda: ut3_sampling.ut3_probe(frame, ww),
                (False, 4): lambda: probing.tv_probe(frame, self.rv, ww),
                (False, 2): lambda: probing.t3_probe(frame, ww)}[uniform, len(frame)]
        return (('the engine', lambda: sv.sampling_variables('probe', frame, ww, ('z',))),
                ('the twin', twin),
                ('the oracle', lambda: LeastSquaresOracle().query(frame, batch, ('f',), centers=centers)),
                ('frame_stack_shape', lambda: sv.frame_stack_shape(frame)))

    def test_F1_to_F4_a_store_in_the_other_layout_s_form(self):
        """K7 (decisions 154 to 156, ruled O2): ``frame_form`` reads each store's container after the first's, so every
        reader of a frame refuses a mixed frame or point in the library's words before any shape is read (the engine,
        the twin of its module, the oracle, ``frame_stack_shape``): a ``TypeError``, its whole message. Each named fix
        run to its end: ``np.stack`` of padded slices and ``tuple(...)`` of one array of equal cores, bitwise the call
        with the store in its form; a frame or point converted whole, the other layer's values. (Until K7 a list of
        padded slices ran, a list of ragged cores met numpy's error, and a ragged store given as one array ran in some
        readers.)"""
        tight_x = t3.TuckerTensorTrain.randn((4, 4, 4), (2, 2, 2), (1, 1, 1, 1))   # every U, L, R core of one shape
        tight_base = t3m.MANIFOLD.base_point(tight_x)
        tight, tight_centers = tight_base.frame.data, tight_base.centers
        D, U, L, R = self.uf.data[:4]
        rest, urest = tuple(self.uf.data[4:]), tuple(self.u.data[2:])
        B, G = self.u.data[:2]
        uframe = dict(whose="frame's stores", first='D', what='frame', converter='ufv_conversions.t3frame_to_ut3frame')
        upoint = dict(whose="point's cores", first='B', what='point', converter='ut3_conversions.t3_to_ut3')
        rframe = dict(whose="frame's stores", first='D', what='frame', converter='ufv_conversions.ut3frame_to_t3frame')
        rpoint = dict(whose="point's cores", first='B', what='point', converter='ut3_conversions.ut3_to_t3')
        to_uniform_frame = lambda fr: ufv_conversions.t3frame_to_ut3frame(fr, N=7)
        uc7 = ufv_conversions.t3coordinates_to_ut3coordinates(self.rc, N=7)
        rows = (   # (label, the mixed frame or point, its centers, uniform, words,
                   #  (the fix, its centers, its reference, their centers, bitwise))
            ('F1 U a list of padded slices', (D, list(U), L, R) + rest, self.uc, True, self.F_UNIFORM.format(
                S='U', given='a list (ragged)', **uframe),
             ((D, np.stack(list(U)), L, R) + rest, self.uc, self.uf.data, self.uc, True)),
            ('F1 R a tuple of padded slices', (D, U, L, tuple(R)) + rest, self.uc, True, self.F_UNIFORM.format(
                S='R', given='a tuple (ragged)', **uframe),
             ((D, U, L, np.stack(tuple(R))) + rest, self.uc, self.uf.data, self.uc, True)),
            ('F1 L a list of ragged cores', (D, U, list(self.rf.data[2]), R) + rest, self.uc, True,
             self.F_UNIFORM.format(S='L', given='a list (ragged)', **uframe),
             (to_uniform_frame(self.rf.data), uc7, self.rf.data, self.rc, False)),
            ('F1 U a PackedVectors', (D, ut3.PackedVectors(np.zeros((3, 7)), self.SHAPE), L, R) + rest, self.uc,
             True, self.F_UNIFORM.format(S='U', given='a PackedVectors', **uframe), None),
            ('F2 G a tuple of padded slices', (B, tuple(G)) + urest, None, True, self.F_UNIFORM.format(
                S='G', given='a tuple (ragged)', **upoint),
             ((B, np.stack(tuple(G))) + urest, None, self.u.data, None, True)),
            ('F2 G a list of ragged cores', (B, list(self.x.data[1])) + urest, None, True,
             self.F_UNIFORM.format(S='G', given='a list (ragged)', **upoint),
             (ut3_conversions.t3_to_ut3(self.x.data, N=7), None, self.x.data, None, False)),
            ('F3 U a padded supercore', (self.rf.data[0], U) + tuple(self.rf.data[2:]), self.rc, False,
             self.F_RAGGED.format(S='U', given='one array (uniform)', **rframe),
             (ufv_conversions.ut3frame_to_t3frame(self.uf.data), self.rc, self.uf.data, self.uc, False)),
            ('F3 R a padded supercore', tuple(self.rf.data[:3]) + (R,), self.rc, False,
             self.F_RAGGED.format(S='R', given='one array (uniform)', **rframe), None),
            ('F3 L one array of d cores of one shape', (tight[0], tight[1], np.stack(tight[2]), tight[3]), tight_centers, False,
             self.F_RAGGED.format(S='L', given='one array (uniform)', **rframe),
             ((tight[0], tight[1], tuple(np.stack(tight[2])), tight[3]), tight_centers, tight, tight_centers, True)),
            ('F4 G a padded supercore', (self.x.data[0], G), None, False, self.F_RAGGED.format(
                S='G', given='one array (uniform)', **rpoint),
             (ut3_conversions.ut3_to_t3(self.u.data), None, self.u.data, None, False)),
            ('F4 G one array of d cores of one shape', (tight_x.data[0], np.stack(tight_x.data[1])), None, False,
             self.F_RAGGED.format(S='G', given='one array (uniform)', **rpoint),
             ((tight_x.data[0], tuple(np.stack(tight_x.data[1]))), None, tight_x.data, None, True)),
        )
        for label, frame, centers, uniform, words, fix in rows:
            for reader, call in self.store_readers(frame, centers, uniform):
                with self.subTest(row=label, reader=reader):
                    if reader == 'the twin':           # its parse: the store named, the converter in its note
                        twin = {(True, 6): 'utv_probe', (True, 4): 'ut3_probe', (False, 4): 'tv_probe',
                                (False, 2): 't3_probe'}[uniform, len(frame)]
                        self.parsed(TypeError, '%s: %s.' % (twin, 'frame' if len(frame) in (4, 6) and not (
                            uniform and len(frame) == 4) else 'x'),
                                    'convert it whole with %s.' % words.rsplit(' ', 1)[1], call)
                        continue
                    with self.assertRaises(TypeError) as caught:
                        call()
                    self.assertEqual(str(caught.exception), words)
            if fix is None:
                continue
            fixed, fixed_centers, reference, reference_centers, bitwise = fix
            with self.subTest(row=label, fix='run'):
                tight_ww = [self.rng.standard_normal(self.W + (4,)) for _ in range(3)]
                ww = tight_ww if fixed[0] is tight[0] or fixed[0] is tight_x.data[0] else self.ww
                sample = lambda fr: packing.pack_vectors(ww, N=7) if packing._form(fr[0]) == 'uniform' else ww
                y = [self.rng.standard_normal(self.W + (np.shape(w)[-1],)) for w in ww]
                data = lambda fr: packing.pack_vectors(y, N=7) if packing._form(fr[0]) == 'uniform' else y
                got = sv.sampling_variables('probe', fixed, sample(fixed), ('z', 'g'), y=data(fixed),
                                            centers=fixed_centers)
                want = sv.sampling_variables('probe', reference, sample(reference), ('z', 'g'), y=data(reference),
                                             centers=reference_centers)
                if bitwise:
                    self.assertTrue(all(np.array_equal(a, b) for a, b in zip(_leaves(got), _leaves(want))))
                else:                                           # the other layer: z's real slots, mode by mode
                    zu, zr = (got[0], want[0]) if packing._form(fixed[0]) == 'uniform' else (want[0], got[0])
                    self.assert_probe_close(zu, zr)

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_F1_a_jax_array_or_a_tracer_as_a_store_is_one_array(self):
        """A jax array as a store reads as one array (``is_ndarray`` takes ``jnp.ndarray``), and so does a tracer: the
        engine under ``jax.jit`` with the four stores traced runs, as does ``frame_stack_shape``."""
        stores = tuple(jnp.asarray(a) for a in self.uf.data[:4])
        rest = tuple(self.uf.data[4:])
        self.assertEqual(sv.frame_form(stores + rest), ('uniform', 'manifold'))
        self.assertEqual(sv.frame_stack_shape(stores + rest), ())
        ww = jnp.asarray(packing.pack_vectors(self.ww, N=7))
        seen = []

        def z(D, U, L, R):
            seen.append(sv.frame_stack_shape((D, U, L, R) + rest))
            return sv.sampling_variables('probe', (D, U, L, R) + rest, ww, ('z',), centers=centers)[0]
        centers = self.uc
        out = jax.jit(z)(*stores)
        (want,) = sv.sampling_variables('probe', self.uf.data, packing.pack_vectors(self.ww, N=7), ('z',),
                                        centers=centers)
        self.assertEqual(seen, [()])
        self.assertTrue(np.allclose(np.asarray(out), want, rtol=1e-5, atol=1e-5))     # float32 under jax

    def test_each_twin_refuses_each_of_its_per_mode_arguments(self):
        """Through each twin, every argument it hands the engine besides its point or frame (``T1``) and its
        sample (``E1``, ``E2``), given in the ragged form, each alone: a probe ``c`` (flipped and held as
        ``JtJp_seed`` by a transpose, as ``w_tilde`` by the Hessian: ``E5``), an apply or entries ``c`` as a tuple
        (``E6``), the core directions (``E9``) and the coordinates (``E8``): the engine's ``TypeError``, its words before
        the first ``;`` exactly. With
        ``T1`` and ``E1``/``E2`` (``test_T1_...``, ``test_E1_E2_...``) every refusable argument of the 19 twins is
        covered."""
        ww, index = packing.pack_vectors(self.ww, N=7), packing.pack_index(self.index)
        c_probe = [self.rng.standard_normal(self.W + (n,)) for n in self.SHAPE]
        c_probe_K = [self.rng.standard_normal(self.W + (2, n)) for n in self.SHAPE]
        c_apply, c_entries = self.rng.standard_normal(self.W), self.rng.standard_normal((6,))
        c_apply_K, c_entries_K = self.rng.standard_normal(self.W + (2,)), self.rng.standard_normal((6, 2))
        cd, rcd = self.ud.data[:2], tuple(tuple(cores) for cores in self.direction.data)
        u, uf, uv, rv = self.u.data, self.uf.data, self.uv.coordinates, tuple(tuple(cores) for cores in self.rv)
        E5 = ('%s: c must be one array; got a list of 3', 'pack it once with packing.pack_vectors(c, N=7).')
        E6 = ('%s: c must be one array; got a tuple of 1  [shape=', ']')       # no way out: the pattern ends it
        E8 = ('%s: coordinates.V must be one array; got a tuple of 3', "converts ragged coordinates at this frame's "
                                                                          'widths.')
        E9 = ('%s: core_directions.dB must be one array; got a tuple of 3', "converts a ragged one at this point's "
                                                                              'widths.')
        rows = (   # twin, argument, the call, the start and the end of the parse's refusal
            ('ut3_probe_corewise_transpose', 'c', lambda: ut3_sampling.ut3_probe_corewise_transpose(u, ww, c_probe),
             E5),
            ('ut3_probe_corewise_hessian', 'c', lambda: ut3_sampling.ut3_probe_corewise_hessian(
                u, ww, c_probe, cd), E5),
            ('ut3_probe_corewise_hessian', 'core_directions', lambda: ut3_sampling.ut3_probe_corewise_hessian(
                u, ww, packing.pack_vectors(c_probe, N=7), rcd), E9),
            ('ut3_probe_corewise_tangent', 'core_directions',
             lambda: ut3_sampling.ut3_probe_corewise_tangent(u, ww, rcd), E9),
            ('ut3_apply_corewise_tangent', 'core_directions',
             lambda: ut3_sampling.ut3_apply_corewise_tangent(u, ww, rcd), E9),
            ('ut3_entries_corewise_tangent', 'core_directions',
             lambda: ut3_sampling.ut3_entries_corewise_tangent(u, index, rcd), E9),
            ('ut3_apply_corewise_transpose', 'c',
             lambda: ut3_sampling.ut3_apply_corewise_transpose(u, ww, (c_apply,)), E6),
            ('ut3_entries_corewise_transpose', 'c',
             lambda: ut3_sampling.ut3_entries_corewise_transpose(u, index, (c_entries,)), E6),
            ('ut3_apply_corewise_hessian', 'c',
             lambda: ut3_sampling.ut3_apply_corewise_hessian(u, ww, (c_apply,), cd), E6),
            ('ut3_apply_corewise_hessian', 'core_directions',
             lambda: ut3_sampling.ut3_apply_corewise_hessian(u, ww, c_apply, rcd), E9),
            ('ut3_entries_corewise_hessian', 'c',
             lambda: ut3_sampling.ut3_entries_corewise_hessian(u, index, (c_entries,), cd), E6),
            ('ut3_entries_corewise_hessian', 'core_directions',
             lambda: ut3_sampling.ut3_entries_corewise_hessian(u, index, c_entries, rcd), E9),
            ('utv_probe', 'coordinates', lambda: utv_sampling.utv_probe(uf, rv, ww), E8),
            ('utv_apply', 'coordinates', lambda: utv_sampling.utv_apply(uf, rv, ww), E8),
            ('utv_entries', 'coordinates', lambda: utv_sampling.utv_entries(uf, rv, index), E8),
            ('utv_probe_transpose', 'c', lambda: utv_sampling.utv_probe_transpose(uf, ww, c_probe_K), E5),
            ('utv_apply_transpose', 'c', lambda: utv_sampling.utv_apply_transpose(uf, ww, (c_apply_K,)), E6),
            ('utv_entries_transpose', 'c',
             lambda: utv_sampling.utv_entries_transpose(uf, index, (c_entries_K,)), E6),
        )
        for twin, argument, call, (start, end) in rows:
            with self.subTest(twin=twin, argument=argument):
                self.parsed(TypeError, start % twin, end, call)
        # the packed forms, run: the probe Hessian's c and directions, the coordinates of a tangent
        ut3_sampling.ut3_probe_corewise_hessian(u, ww, packing.pack_vectors(c_probe, N=7), cd)
        utv_sampling.utv_probe(uf, uv, ww)

    # -------------------------------------------------------------------- pack_batch, the oracle, the batch: B, O, W
    def test_B1_B2_pack_batch(self):
        y, full = list(self.y), [0.5 + self.rng.random(self.W + (n,)) for n in self.SHAPE]
        good = dict(sample=list(self.ww), y=y, full_weight=full)
        for member, name in (('sample', 'the sample'), ('y', 'y'), ('full_weight', 'the full weight')):
            arguments = dict(good, **{member: packing.pack_vectors(good[member], N=7)})
            batch = LeastSquaresBatch('probe', (), arguments['sample'], arguments['y'],
                                      full_weight=arguments['full_weight'])
            with self.subTest(member=member):
                self.refused(TypeError, 'pack_batch: packs a ragged batch, once: each per-mode member a tuple or a '
                                        'list of d arrays', '%s is one array (packed already)' % name,
                             lambda: pack_batch(batch, 7))
        self.refused(TypeError, 'pack_batch: packs a ragged batch, once: each per-mode member a tuple or a list of d '
                                'arrays', 'the sample is one array (packed already)',
                     lambda: pack_batch(LeastSquaresBatch('entries', (), packing.pack_index(self.index), np.zeros(6))))
        for kind, what in (('probe', 'no sample, no y and no full weight'), ('apply', 'no sample')):
            with self.subTest(kind=kind):
                self.refused(ValueError, 'pack_batch: this batch has no per-mode member (%s): there is nothing to pack'
                             % what, None, lambda: pack_batch(LeastSquaresBatch(kind, (), None, None)))
        packed = pack_batch(LeastSquaresBatch('probe', (), good['sample'], y, full_weight=full), 7)     # ragged: runs
        self.assertEqual(packed.y.shape, (3,) + self.W + (7,))

    def test_O1_O2_W1_the_oracle_and_the_batch(self):
        oracle = LeastSquaresOracle()
        packed = pack_batch(LeastSquaresBatch('probe', (), list(self.ww), list(self.y)), 7)
        ragged = LeastSquaresBatch('probe', (), list(self.ww), list(self.y))
        want = oracle.query(self.x.data, ragged, ('y_block_sumsq',))[0][0]
        for member, what in (('y', 'the data y'), ('full_weight', 'the full weight')):
            value = list(self.y) if member == 'y' else [np.ones(self.W + (n,)) for n in self.SHAPE]
            batch = dc.replace(packed, **{member: value})
            with self.subTest(member=member):
                self.refused(TypeError, 'LeastSquaresOracle.query: on a uniform frame %s of the probe kind is one '
                                        'packed array, (d,)+F+W+C+(N,)' % what,
                             'got a list (ragged); pack the batch once with uniform_fitting.pack_batch(batch, N=7)',
                             lambda: oracle.query(self.u.data, batch, ('y_block_sumsq',)))
        got = oracle.query(self.u.data, pack_batch(ragged, 7), ('y_block_sumsq',))[0][0]           # the fix, run
        self.assertLess(_rel(got, want), 1e-12)
        self.refused(TypeError, 'sampling_variables: on a uniform frame the input jets are one packed array, '
                                '(d,)+F_in+W+(N,)', 'packing.pack_vectors(ww, N=7)',
                     lambda: oracle.query(self.u.data, dc.replace(packed, sample=list(self.ww)), ('y_block_sumsq',)))
        entries_batch = LeastSquaresBatch('entries', (), self.index, np.zeros(6))
        self.refused(TypeError, 'sampling_variables: on a uniform frame the entries index is one integer array, (d,)+W',
                     'packing.pack_index(index)', lambda: oracle.query(self.u.data, entries_batch, ('y_block_sumsq',)))
        pv = LeastSquaresBatch('probe', (), ut3.PackedVectors.pack(self.ww, N=7), None)
        self.refused(TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                                'whose first axis is the mode (uniform)',
                     'got a PackedVectors (its .unpack() is the ragged form, its .array the packed one)', pv._W)

    # ------------------------------------------------------------------------------- frame_padded_width; the names
    def test_F1_frame_padded_width(self):
        self.assertEqual(sv.frame_padded_width(self.u.data), 7)
        self.assertEqual(sv.frame_padded_width(self.uf.data), 7)
        for label, frame in (('a ragged point', self.x.data), ('a ragged frame', self.rf.data)):
            with self.subTest(frame=label):
                self.refused(TypeError, 'frame_padded_width: a ragged frame or point has no padded width (its per-mode '
                                        'objects are tuples or lists of d arrays, never packed)',
                             'got a ragged one (tuples of cores)', lambda: sv.frame_padded_width(frame))
        with self.assertRaises(ValueError):                                         # not a frame: frame_form's
            sv.frame_padded_width((np.ones((3, 2, 7)),))

    def test_the_deleted_names_are_gone(self):
        """What a caller of 2026.5.0 meets for the names that moved or went: an ``AttributeError`` (Python's)."""
        import t3toolbox.backend.algebra.ut3_operations as ut3_operations
        import t3toolbox.backend.optimization.uniform_fitting as uniform_fitting
        for module, name in ((ut3_operations, 'pack_vectors'), (ut3_operations, 'unpack_vectors'),
                             (ut3_operations, 'is_packed'), (ut3_operations, 'pack_if_ragged'),
                             (uniform_fitting, 'pack_sample')):
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    getattr(module, name)


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


if __name__ == '__main__':
    unittest.main()


class TestASampleMemberThatIsNotAnArray(unittest.TestCase):
    """K7 (G-4, F6; decisions 179, 180): a member of a ragged probe or apply sample that is not an array (``None``, a
    string, a list, a tuple, a dict) is refused on entry by ``_require_ragged_engine_sample``, which the engine calls
    and the oracle's own sums call without the engine: one ``TypeError`` whatever is asked, ``f`` or ``y_block_sumsq``
    (until K7 a list or a tuple crashed deep in a contraction with an ``AttributeError``, the others met the shape's
    ``ValueError``, and the oracle's own sums ran on all five). The fix, the member as an array, gives the call on
    arrays. A number (or a 0-d array) keeps the engine's ``ValueError`` and words, now on the oracle's own sums too
    (decision 182; they ran on it), while members of one axis at ``W = ()`` still run; the entries index's members may
    still be lists (K3); a traced sample runs under ``jax.jit``."""

    SHAPE = (4, 5, 3)
    PARSING = ('t3_probe', 't3_apply', 'tv_probe')     # the typed entries parse their arguments first

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)
        self.x = t3.TuckerTensorTrain.randn(self.SHAPE, (2, 3, 2), (1, 2, 2, 1))
        self.frame = t3m.MANIFOLD.base_point(self.x).frame
        self.coordinates = t3m.MANIFOLD.randn(self.frame).coordinates
        self.ww = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        self.y = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        self.members = (('None', None), ('a str', 'abc'), ('a list', self.ww[1].tolist()),
                        ('a tuple', tuple(map(tuple, self.ww[1].tolist()))), ('a dict', {'a': 1}))

    def calls(self):
        '''(label, the call on a sample): the engine for both kinds, the ragged sampling functions, the oracle on f and
        on its own sums alone.'''
        oracle = LeastSquaresOracle()
        batch = lambda s: LeastSquaresBatch('probe', (), tuple(s), tuple(self.y))
        return (
            ('the engine, probe', lambda s: sv.sampling_variables('probe', self.x.data, s, ('z',))[0]),
            ('the engine, apply', lambda s: sv.sampling_variables('apply', self.x.data, s, ('z',))[0]),
            ('t3_probe', lambda s: probing.t3_probe(self.x.data, s)),
            ('t3_apply', lambda s: apply.t3_apply(self.x.data, s)),
            ('tv_probe', lambda s: probing.tv_probe(self.frame.data, self.coordinates, s)),
            ('the oracle, f', lambda s: oracle.query(self.x.data, batch(s), ('f',))[0]),
            ('the oracle, its own sums alone', lambda s: oracle.query(self.x.data, batch(s), ('y_block_sumsq',))[0]),
        )

    def test_each_reader_refuses_it_and_the_fix_runs(self):
        for label, call in self.calls():
            want = call(self.ww)
            for kind, member in self.members:
                sample = [self.ww[0], member, self.ww[2]]
                with self.subTest(call=label, member=kind):
                    with self.assertRaises(TypeError) as caught:
                        call(sample)
                    if label in self.PARSING:       # the function's parse, before the engine
                        self.assertTrue(str(caught.exception).startswith('%s: ww[1] must be one array; got ' % label),
                                        str(caught.exception))
                    else:
                        self.assertEqual(str(caught.exception), 'sampling_variables: every input is one array (numpy '
                                         'or jax); w[1] is a %s' % type(sample[1]).__name__)
                    if kind in ('a list', 'a tuple'):                     # the fix: the member as an array
                        got = call([sample[0], np.asarray(sample[1]), sample[2]])
                        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(_leaves(got), _leaves(want))))

    def test_a_number_keeps_the_engine_s_value_error_on_every_query(self):
        words = ('sampling_variables: every input must have the sample stack W, read off w[0]: w[%d] has shape (), '
                 'where W = %s, so %d jet axes, W and the mode edge are expected')
        for label, call in self.calls():
            for given, sample, expected in (('a number in mode 1', [self.ww[0], 3.0, self.ww[2]], words % (1, (6,), 0)),
                                            ('a 0-d array in mode 1', [self.ww[0], np.array(3.0), self.ww[2]],
                                             words % (1, (6,), 0)),
                                            ('a number in mode 0', [3.0, self.ww[1], self.ww[2]], words % (0, (), 0))):
                with self.subTest(call=label, member=given):
                    with self.assertRaises(ValueError) as caught:
                        call(sample)
                    if label in self.PARSING:       # the function's parse: the member's number of axes
                        mode = 0 if given.endswith('mode 0') else 1
                        self.assertTrue(str(caught.exception).startswith('%s: ww[%d] has shape (): 0 axes, where its '
                                                                         'pattern needs ' % (label, mode)),
                                        str(caught.exception))
                    else:
                        self.assertEqual(str(caught.exception), expected)
        jets_ = [self.rng.standard_normal((2, 6, n)) for n in self.SHAPE]           # a jet shape (1,): F_in = (2,)
        y = [self.rng.standard_normal((2, 6, n)) for n in self.SHAPE]
        batch = LeastSquaresBatch('probe', (1,), (jets_[0], 3.0, jets_[2]), tuple(y))
        for want in (('f',), ('y_block_sumsq',)):
            with self.subTest(order=(1,), want=want):
                with self.assertRaises(ValueError) as caught:
                    LeastSquaresOracle().query(self.x.data, batch, want)
                self.assertEqual(str(caught.exception), words % (1, (6,), 1))

    def test_members_of_one_axis_at_W_empty_still_run(self):
        '''W = (): each member one axis, its mode edge (not a number): every query runs, as before.'''
        ww = [self.rng.standard_normal((n,)) for n in self.SHAPE]
        y = tuple(self.rng.standard_normal((n,)) for n in self.SHAPE)
        (sums, f), _ = LeastSquaresOracle().query(self.x.data, LeastSquaresBatch('probe', (), tuple(ww), y),
                                                  ('y_block_sumsq', 'f'))
        self.assertEqual((np.shape(sums), np.shape(f)), ((3,), ()))
        self.assertEqual([np.shape(z) for z in probing.t3_probe(self.x.data, ww)], [(n,) for n in self.SHAPE])

    def test_an_entries_index_member_may_still_be_a_list(self):
        index = tuple(self.rng.integers(0, n, size=6) for n in self.SHAPE)
        (want,) = sv.sampling_variables('entries', self.x.data, index, ('z',))
        (got,) = sv.sampling_variables('entries', self.x.data, (index[0], index[1].tolist(), index[2]), ('z',))
        self.assertTrue(np.array_equal(got, want))

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_a_traced_sample_runs_under_jit(self):
        f = jax.jit(lambda ww: sv.sampling_variables('probe', self.x.data, ww, ('z',))[0])
        got = f([jnp.asarray(w) for w in self.ww])
        want = sv.sampling_variables('probe', self.x.data, self.ww, ('z',))[0]
        for a, b in zip(got, want):
            self.assertTrue(np.allclose(np.asarray(a), b, rtol=1e-5, atol=1e-5))         # float32 under jax
