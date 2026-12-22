"""Step 4's light check on a built tree (PYTHONPATH = the tree): every index path eagerly and under ``jax.jit`` with
list members (a list of traced scalars) and with tuple-of-array members, against numpy's own indexing of the dense
tensor; then prose §0's refusal rows, the exception type and the words before the first ';'.

    PYTHONPATH=TREE python -B check4.py
"""
import re

import numpy as np
import jax
import jax.numpy as jnp

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.entries as entries
import t3toolbox.backend.probing as probing
import t3toolbox.backend.apply as apply
import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.sampling_definitions as sdef
import t3toolbox.backend.fitting as bfit
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
X = x.to_dense()
frame, variations = t3_orthogonal_representations(x.data)
idx = (np.array([0, 3, 1]), np.array([4, 0, 2]), np.array([5, 1, 0]))
lists = tuple(m.tolist() for m in idx)
truth = X[idx]
fails = []


def check(label, got, want):
    ok = np.allclose(np.asarray(got), np.asarray(want), atol=1e-5)
    print('%-58s %s' % (label, 'ok' if ok else 'DIFFERS'))
    if not ok:
        fails.append(label)


# ---- eager, three forms of member
for form, index in (('arrays', idx), ('lists', lists), ('list of lists', list(lists))):
    check('t3_entries eager, %s' % form, entries.t3_entries(x.data, index), truth)
    check('dense_entries eager, %s' % form, entries.dense_entries(X, index), truth)
    check('x.entries eager, %s' % form, x.entries(index), truth)
    check('index_to_one_hot eager, %s' % form, [e.argmax(-1) for e in jets.index_to_one_hot(index, SHAPE)], idx)
    check('sdef.z eager, %s' % form, sdef.z('entries', frame, index), sdef.z('entries', frame, idx))
c = np.array([2.0, -1.0, 0.5])
F_ = entries.t3_entries_ambient_transpose(idx, SHAPE, c, sum_over_samples=True)
dense_back = np.einsum('ri,rj,rk->ijk', *F_)
check('ambient transpose eager, scatter', dense_back[idx], c)


# ---- under jit: the members traced, as arrays and as lists of traced scalars
def as_traced_lists(i0, i1, i2):
    return tuple([m[k] for k in range(3)] for m in (i0, i1, i2))      # a list of traced scalars per member


jidx = tuple(jnp.asarray(m) for m in idx)
for form, prep in (('traced arrays', lambda *m: tuple(m)), ('lists of traced scalars', as_traced_lists)):
    check('t3_entries jit, %s' % form, jax.jit(lambda *m: entries.t3_entries(x.data, prep(*m)))(*jidx), truth)
    check('tv_entries jit, %s' % form,
          jax.jit(lambda *m: entries.tv_entries(frame, variations, prep(*m)))(*jidx),
          entries.tv_entries(frame, variations, idx))
    check('tv_entries_transpose jit, %s' % form,
          jax.jit(lambda *m: entries.tv_entries_transpose(frame, prep(*m), jnp.ones(3))[0][0])(*jidx),
          entries.tv_entries_transpose(frame, idx, np.ones(3))[0][0])
    check('corewise_transpose jit, %s' % form,
          jax.jit(lambda *m: entries.t3_entries_corewise_transpose(x.data, prep(*m), jnp.ones(3))[1][1])(*jidx),
          entries.t3_entries_corewise_transpose(x.data, idx, np.ones(3))[1][1])
    check('corewise_hessian jit, %s' % form,
          jax.jit(lambda *m: entries.t3_entries_corewise_hessian(x.data, prep(*m), jnp.ones(3), x.data)[0][2])(*jidx),
          entries.t3_entries_corewise_hessian(x.data, idx, np.ones(3), x.data)[0][2])
    check('dense_entries jit, %s' % form, jax.jit(lambda *m: entries.dense_entries(X, prep(*m)))(*jidx), truth)
    check('index_to_one_hot jit, %s' % form,
          [e.argmax(-1) for e in jax.jit(lambda *m: jets.index_to_one_hot(prep(*m), SHAPE))(*jidx)], idx)
    check('ambient transpose jit, %s' % form,
          np.einsum('ri,rj,rk->ijk', *jax.jit(lambda *m: entries.t3_entries_ambient_transpose(
              prep(*m), SHAPE, jnp.asarray(c), sum_over_samples=True))(*jidx))[idx], c)
    check('engine w (w_one_hot_step) jit, %s' % form,
          [e.argmax(-1) for e in jax.jit(lambda *m: sv.sampling_variables('entries', x.data, prep(*m), ('w',))[0])(*jidx)],
          idx)
    check('x.entries jit, %s' % form, jax.jit(lambda *m: x.entries(prep(*m)))(*jidx), truth)
    check('sdef.z jit, %s' % form, jax.jit(lambda *m: sdef.z('entries', frame, prep(*m)))(*jidx), truth)
    check('pack_index jit, %s' % form, jax.jit(lambda *m: packing.pack_index(prep(*m)))(*jidx), np.stack(idx))
for form, members in (('arrays', jidx), ('lists', lists)):    # the batch is a pytree: its members traced
    b = bfit.LeastSquaresBatch('entries', (), members, truth)
    check('batch take jit, %s' % form, jax.jit(lambda b, i: b.take(i).sample)(b, jnp.array([2, 0]))[1],
          idx[1][[2, 0]])
    check('batch n_measurements jit, %s' % form, jax.jit(lambda b: jnp.asarray(b.n_measurements))(b), 3)

# ---- uniform: R1u, the dtype only
import t3toolbox.backend.ut3_sampling as us
uni = ut3.UniformTuckerTensorTrain.from_t3(x)
check('ux.entries eager, tuple (D6)', uni.entries(idx), truth)
check('ux.entries eager, (d,)+W array', uni.entries(np.stack(idx)), truth)
if uni is not None:
    check('ut3_entries eager, int array', us.ut3_entries(uni.data, np.stack(idx)), truth)
    check('ut3_entries jit, int array', jax.jit(lambda i: us.ut3_entries(uni.data, i))(jnp.stack(jidx)), truth)

# ---- the refusal rows (type, words before the first ';')
d = 3
uframe = uni.data if uni is not None else None
ROWS = [
    ('E1', lambda: entries.t3_entries(x.data, np.stack(idx)), TypeError,
     'sampling_variables: on a ragged frame the entries index is a tuple or a list of 3 integer arrays, each of shape W '
     "(numpy's multi-index)"),
    ('E2', lambda: probing.t3_probe(x.data, np.ones((3, 2, 4))), TypeError,
     'sampling_variables: on a ragged frame the input jets are a tuple or a list of 3 arrays, one per mode'),
    ('E3 ()', lambda: entries.t3_entries(x.data, ()), ValueError,
     'sampling_variables: the entries index has one member per mode, d = 3'),
    ('E3 d-1', lambda: entries.tv_entries_transpose(frame, idx[:2], np.ones(3)), ValueError,
     'sampling_variables: the entries index has one member per mode, d = 3'),
    ('E3 d+1', lambda: entries.t3_entries_corewise_transpose(x.data, idx + idx[:1], np.ones(3)), ValueError,
     'sampling_variables: the entries index has one member per mode, d = 3'),
    ('E4', lambda: sv.sampling_variables('probe', frame, [np.ones((2, n)) for n in SHAPE], ('r',),
                                         y=np.zeros((3, 2, 4))), TypeError,
     'sampling_variables: on a ragged frame y of the probe kind is a tuple or a list of d arrays, one per mode'),
    ('E4b', lambda: sv.sampling_variables('apply', frame, [np.ones((2, n)) for n in SHAPE], ('r',),
                                          y=[np.zeros(2)]), TypeError,
     'sampling_variables: y of the apply kind is one array, of the type of z'),
    ('E5', lambda: probing.t3_probe_corewise_transpose(x.data, [np.ones((2, n)) for n in SHAPE],
                                                       np.zeros((3, 2, 6))), TypeError,
     'sampling_variables: on a ragged frame the held Jp (the c of a transpose, the r of a Hessian) is a tuple or a '
     'list of 3 arrays, one per mode'),
    ('R1 bool', lambda: entries.t3_entries(x.data, (np.array([True]), [0], [1])), ValueError,
     'sampling_variables: index[0] must be an integer array'),
    ('R1 (True, 0, 1)', lambda: entries.t3_entries(x.data, (True, 0, 1)), ValueError,
     'sampling_variables: index[0] must be an integer array'),
    ('R2', lambda: entries.t3_entries(x.data, ([0, 1], [1], [0, 1])), ValueError,
     'sampling_variables: index[1] has shape (1,), where index[0] has (2,)'),
    ('R3', lambda: entries.t3_entries(x.data, ([[1, 2], [3]], [0], [0])), ValueError,
     'sampling_variables: index[0] is neither an integer array nor an integer or a (nested) list of integers of one '
     'shape'),
    ('R3 dense', lambda: entries.dense_entries(X, ([[1, 2], [3]], [0], [0])), ValueError,
     'dense_entries: index[0] is neither'),
    ('R3 one_hot', lambda: jets.index_to_one_hot(([[1, 2], [3]], [0], [0]), SHAPE), ValueError,
     'index_to_one_hot: index[0] is neither'),
    ('R3 ambient', lambda: entries.t3_entries_ambient_transpose(([[1, 2], [3]], [0], [0]), SHAPE, c), ValueError,
     't3_entries_ambient_transpose: index[0] is neither'),
    ('L1', lambda: entries.t3_entries(uframe, idx), TypeError,
     "t3_entries is the ragged layer's function: its point or frame is tuples of cores (a TuckerTensorTrain's .data, "
     "a T3Frame's)"),
    ('A1 one_hot', lambda: jets.index_to_one_hot(np.stack(idx), SHAPE), TypeError,
     "index_to_one_hot: the index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index)"),
    ('A1 dense', lambda: entries.dense_entries(X, np.stack(idx)), TypeError,
     "dense_entries: the index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index)"),
    ('A1 ambient', lambda: entries.t3_entries_ambient_transpose(np.stack(idx), SHAPE, c), TypeError,
     "t3_entries_ambient_transpose: the index is a tuple or a list of d integer arrays, each of shape W"),
    ('A1 reference', lambda: sdef.z('entries', frame, np.stack(idx)), TypeError,
     "the dense reference: the index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index)"),
    ('A2 probe ambient', lambda: probing.t3_probe_ambient_transpose(np.ones((3, 2, 4)), [np.ones((2, 4))] * 3),
     TypeError, 't3_probe_ambient_transpose: the input jets ww are a tuple or a list of d arrays, one per mode'),
    ('A2 apply ambient', lambda: apply.t3_apply_ambient_transpose(np.ones((3, 2, 4)), np.ones(2)), TypeError,
     't3_apply_ambient_transpose: the input jets ww are a tuple or a list of d arrays, one per mode'),
    ('A2 dense_probe', lambda: probing.dense_probe(X, np.ones((3, 2, 4))), TypeError,
     'dense_probe: the input jets ww are a tuple or a list of d arrays, one per mode'),
    ('A2 dense_apply', lambda: apply.dense_apply(X, np.ones((3, 2, 4))), TypeError,
     'dense_apply: the input jets ww are a tuple or a list of d arrays, one per mode'),
    ('A2 reference', lambda: sdef.z('probe', frame, np.ones((3, 2, 4))), TypeError,
     'the dense reference: the input jets ww are a tuple or a list of d arrays, one per mode'),
    ('A3', lambda: probing.t3_probe_ambient_transpose([np.ones((2, n)) for n in SHAPE], np.ones((3, 2, 4))),
     TypeError, 't3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode'),
    ('A4 ()', lambda: jets.index_to_one_hot((), SHAPE), ValueError,
     'index_to_one_hot: the index has one member per mode, len(shape) = 3'),
    ('A5 ()', lambda: entries.dense_entries(X, ()), ValueError,
     'dense_entries: the index has one member per mode, 1 <= d <= T.ndim = 3'),
    ('A5 d+1', lambda: entries.dense_entries(X, idx + idx[:1]), ValueError,
     'dense_entries: the index has one member per mode, 1 <= d <= T.ndim = 3'),
    ('A6 d+1', lambda: entries.t3_entries_ambient_transpose(idx + idx[:1], SHAPE, c), ValueError,
     't3_entries_ambient_transpose: the index has one member per mode, len(shape) = 3'),
    ('A6 d-1', lambda: entries.t3_entries_ambient_transpose(idx[:2], SHAPE, c), ValueError,
     't3_entries_ambient_transpose: the index has one member per mode, len(shape) = 3'),
    ('A7', lambda: sdef.f('probe', frame, [np.ones((2, n)) for n in SHAPE], y=np.ones((3, 2, 4))), TypeError,
     'the dense reference: the data y of the probe kind is a tuple or a list of d arrays, one per mode'),
    ('A8', lambda: sdef.f('apply', frame, [np.ones((2, n)) for n in SHAPE], y=(np.ones(2),)), TypeError,
     'the dense reference: the data y of the apply kind is one array, got a tuple'),
    ('D1', lambda: sdef.z('entries', tuple(tuple(np.stack([a, a]) for a in s) for s in frame), idx), ValueError,
     'the dense reference has no stack C (D[0] has shape (2, 2, 4)): apply it to each element of the stack'),
    ('D2 bool', lambda: sdef.z('entries', frame, (np.array([True]), [0], [1])), ValueError,
     'the dense reference: index[0] is an integer array (not bool)'),
    ('D2 float', lambda: sdef.z('entries', frame, ([0.0], [0], [1])), ValueError,
     'the dense reference: index[0] is an integer array (not bool)'),
    ('D2 shapes', lambda: sdef.z('entries', frame, ([0, 1], [0], [1, 2])), ValueError,
     'the dense reference: index[1] has shape (1,), where index[0] has (2,)'),
    ('D2b', lambda: sdef.z('entries', frame, ([[1, 2], [3]], [0], [0])), ValueError,
     'the dense reference: index[0] is not one array of integers (numpy cannot read it)'),
    ('D3', lambda: sdef.z('entries', frame, idx[:2]), ValueError,
     'the dense reference: the index has one member per mode, d = 3'),
    ('K1', lambda: packing._check_against_z('probe', np.ones((3, 2, 4)), ((2, 4), (2, 5), (2, 6)), (0,), ('W',),
                                            'the full weight', ''), TypeError,
     'the full weight of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form)'),
    ('K2', lambda: packing._check_against_z('apply', [np.ones(2)], (2,), (0,), ('W',), 'the full weight', ''),
     TypeError, 'the full weight of the apply kind is one array, of the type of z'),
    ('R1u bool', lambda: us.ut3_entries(uni.data, np.stack(idx) > 0), ValueError,
     'sampling_variables: the entries index must be an integer array'),
    ('R1u float', lambda: us.ut3_entries(uni.data, np.stack(idx).astype(float)), ValueError,
     'sampling_variables: the entries index must be an integer array'),
    ('R1u bool jit', lambda: jax.jit(lambda i: us.ut3_entries(uni.data, i))(jnp.stack(jidx) > 0), ValueError,
     'sampling_variables: the entries index must be an integer array'),
]
for row, call, exc, words in ROWS:
    try:
        call()
    except Exception as e:                                      # noqa: BLE001 -- the row's type is compared below
        head = str(e).split(';')[0]
        ok = type(e) is exc and head.startswith(words)
        print('%-20s %s' % (row, 'ok' if ok else 'WRONG: %s: %s' % (type(e).__name__, str(e)[:200])))
        if not ok:
            fails.append(row)
    else:
        print('%-20s WRONG: no exception' % row)
        fails.append(row)
print('FAILED:', fails if fails else 'none')
