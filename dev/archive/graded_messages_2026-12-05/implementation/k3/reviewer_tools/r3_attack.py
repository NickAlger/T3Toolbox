"""K3, third reviewer: an attack on part A's texts (the docstrings' claims) and cases the inherited tools lack: x.entries against to_dense()[idx] for a tuple, a list, a namedtuple, W = (0,), numpy and jax scalar members, mixed numpy/jax; a stacked x; nine containers on six index paths; eight member cases on five paths (an uneven nested list: R3 or numpy's own message?); the order of faults; a tuple index on the uniform engine; the probe and apply Raises; T3Tangent; the batch's readers, a sample of neither form (B0), pack_batch of a packed index. Prints one line per call: RAN with the shape, or the exception and the head of its message. Not a pass/fail tool: read it against prose §0.
PYTHONPATH=<tree> python -B r3_attack.py"""
import collections
import numpy as np
import jax, jax.numpy as jnp
import t3toolbox as t3
from t3toolbox.backend import entries, jets, packing, probing, apply as tapply
from t3toolbox.backend import sampling_definitions as sdef, sampling_variables as sv
from t3toolbox.backend.fitting import LeastSquaresBatch
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
frame, var = t3_orthogonal_representations(x.data)


def run(label, f):
    try:
        out = f()
        s = getattr(out, 'shape', None)
        print('%-60s RAN %s %s' % (label, s if s is not None else type(out).__name__, type(out).__module__.split('.')[0]))
        return out
    except Exception as e:
        print('%-60s %s: %s' % (label, type(e).__name__, str(e)[:170]))


print('--- x.entries(idx) against x.to_dense()[idx], the docstring claim')
NT = collections.namedtuple('NT', 'a b c')
for lab, idx in (('tuple ints', (3, 1, 2)), ('list ints', [3, 1, 2]), ('tuple arrays W=(2,)', (np.array([3, 0]), np.array([1, 4]), np.array([2, 5]))),
                 ('list of lists W=(2,)', [[3, 0], [1, 4], [2, 5]]), ('nonzero', np.nonzero(T > 2.0)), ('namedtuple', NT(3, 1, 2)),
                 ('W=(0,)', (np.zeros(0, int),) * 3), ('np.int64 members', (np.int64(3), np.int32(1), np.uint8(2))),
                 ('0-d arrays', (np.array(3), np.array(1), np.array(2))), ('jax members', (jnp.array([3, 0]), jnp.array([1, 4]), jnp.array([2, 5]))),
                 ('mixed np/jax', (np.array([3, 0]), jnp.array([1, 4]), [2, 5])), ('negative', (-1, -2, -3))):
    z = run('x.entries %s' % lab, lambda: x.entries(idx))
    try:
        ref = T[idx]
        print('    T[idx] shape %s; equal: %s' % (np.shape(ref), z is not None and np.shape(z) == np.shape(ref) and bool(np.allclose(np.asarray(z), ref))))
    except Exception as e:
        print('    T[idx] %s: %s' % (type(e).__name__, str(e)[:100]))

print('--- stacked x: x.entries(idx) vs x.to_dense()[idx] (the docstring says unstacked only)')
xs = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
idx = ([3, 0], [1, 4], [2, 5])
zs = xs.entries(idx); Ts = xs.to_dense()
print('    entries', zs.shape, 'dense', Ts.shape, 'dense_entries == entries:', bool(np.allclose(entries.dense_entries(Ts, idx), zs)))

print('--- containers (C3 at the frontend, E1 at the engine, A1 at the dense functions)')
for lab, idx in (('str', 'abc'), ('set', {1, 2, 3}), ('dict', {0: 1, 1: 2, 2: 3}), ('int', 5), ('None', None), ('gen', None),
                 ('jax array', jnp.array([[3], [1], [2]])), ('np 0-d', np.array(3)), ('range', range(3))):
    for pname, p in (('x.entries', lambda b: x.entries(b)), ('t3_entries', lambda b: entries.t3_entries(x.data, b)),
                     ('dense_entries', lambda b: entries.dense_entries(T, b)), ('index_to_one_hot', lambda b: jets.index_to_one_hot(b, x.shape)),
                     ('sdef.z', lambda b: sdef.z('entries', frame, b)), ('ambient', lambda b: entries.t3_entries_ambient_transpose(b, x.shape, 1.0))):
        b = (i for i in [3, 1, 2]) if lab == 'gen' else idx
        run('%s | %s' % (lab, pname), lambda: p(b))

print('--- members')
for lab, idx in (('shape () beside (1,)', (3, [1], 2)), ('(1,) beside (2,)', ([3], [1, 2], [2, 0])), ('object None', (None, 1, 2)),
                 ('string member', ('a', 1, 2)), ('uneven nested', ([[1, 2], [3]], [0, 0], [0, 0])), ('complex', (1j, 1, 2)),
                 ('np.bool_ array', (np.array([True]), [1], [2])), ('out of range', (9, 1, 2))):
    for pname, p in (('x.entries', lambda b: x.entries(b)), ('t3_entries', lambda b: entries.t3_entries(x.data, b)),
                     ('dense_entries', lambda b: entries.dense_entries(T, b)), ('sdef.z', lambda b: sdef.z('entries', frame, b)),
                     ('tv_entries', lambda b: entries.tv_entries(frame, var, b))):
        run('%s | %s' % (lab, pname), lambda: p(idx))

print('--- order of faults: one array of the wrong count; a list of d+1 bools; empty list with bad shape')
run('x.entries one array (4,)+W', lambda: x.entries(np.zeros((4, 2), int)))
run('t3_entries list of d+1 bools', lambda: entries.t3_entries(x.data, [True] * 4))
run('index_to_one_hot list of d+1 floats', lambda: jets.index_to_one_hot([0.5] * 4, x.shape))
run('check_index bad shape and one array', lambda: packing.check_index(np.zeros((3, 2), int), (4, 5)))

print('--- uniform engine given a tuple index (until K5: is a tuple accepted on uniform?)')
ux = t3.UniformTuckerTensorTrain.from_t3(x)
from t3toolbox.backend import ut3_sampling
run('ut3_entries tuple', lambda: ut3_sampling.ut3_entries(ux.data, ([3, 0], [1, 4], [2, 5])))
run('ut3_entries array', lambda: ut3_sampling.ut3_entries(ux.data, np.array([[3, 0], [1, 4], [2, 5]])))
run('ux.entries tuple', lambda: ux.entries(([3, 0], [1, 4], [2, 5])))

print('--- probe/apply frontend Raises claims')
ww = [np.random.randn(2, N) for N in x.shape]
run('x.probe packed', lambda: x.probe(np.random.randn(3, 2, 6)))
run('x.probe tuple wrong width', lambda: x.probe([np.random.randn(2, 9)] * 3))
run('x.apply packed', lambda: x.apply(np.random.randn(3, 2, 6)))
run('x.probe_ambient_transpose packed c', lambda: x.probe_ambient_transpose(ww, np.random.randn(3, 2, 6)))
run('probing.t3_probe_ambient_transpose packed c', lambda: probing.t3_probe_ambient_transpose(ww, np.random.randn(3, 2, 6)))
run('x.probe_corewise_transpose packed c', lambda: x.probe_corewise_transpose(ww, np.random.randn(3, 2, 6)))
run('dense_probe packed', lambda: probing.dense_probe(T, np.random.randn(3, 2, 6), ()))
run('dense_apply packed', lambda: tapply.dense_apply(T, np.random.randn(3, 2, 6), ()))
run('dense_probe list ok', lambda: probing.dense_probe(T, ww, ()))
c = [np.random.randn(2, N) for N in x.shape]
run('x.probe_ambient_transpose ok', lambda: x.probe_ambient_transpose(ww, c))

print('--- T3Tangent')
from t3toolbox.frame_variations_format import T3Frame, T3Variations
from t3toolbox.manifold import T3Tangent
v = T3Tangent(T3Frame(*frame), T3Variations(*var))
run('v.entries tuple', lambda: v.entries(([3, 0], [1, 4], [2, 5])))
run('v.entries array', lambda: v.entries(np.array([[3, 0], [1, 4], [2, 5]])))
run('v.probe packed', lambda: v.probe(np.random.randn(3, 2, 6)))
run('T3Tangent.entries_transpose array', lambda: T3Tangent.entries_transpose(T3Frame(*frame), np.array([[3], [1], [2]]), np.ones(1)))

print('--- batch')
b = LeastSquaresBatch('entries', (), ([3, 0], [1, 4], [2, 5]), np.zeros(2))
run('n_measurements', lambda: b.n_measurements)
run('take tuple', lambda: b.take(np.array([1])).sample)
run('check ok', lambda: b.check(x.shape))
bl = LeastSquaresBatch('entries', (), [np.array([3, 0]), np.array([1, 4]), np.array([2, 5])], np.zeros(2))
print('    take of a list index returns', type(bl.take(np.array([1])).sample).__name__)
bp = LeastSquaresBatch('probe', (), list(ww), list(c))
print('    take of a list probe sample returns', type(bp.take(np.array([1])).sample).__name__)
run('batch sample None n_measurements', lambda: LeastSquaresBatch('entries', (), None, None).n_measurements)
run('batch probe sample None n_measurements', lambda: LeastSquaresBatch('probe', (), None, None).n_measurements)
run('batch apply sample dict', lambda: LeastSquaresBatch('apply', (), {'a': 1}, None).n_measurements)
from t3toolbox.backend.uniform_fitting import pack_batch
pk = np.array([[3, 0], [1, 4], [2, 5]])
bb = LeastSquaresBatch('entries', (), pk, np.zeros(2))
print('    pack_batch keeps a packed index (is):', pack_batch(bb).sample is pk)
