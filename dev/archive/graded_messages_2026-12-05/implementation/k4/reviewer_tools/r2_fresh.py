#!/usr/bin/env python3
"""K4 second reviewer: what round 1 did not look at, on a tree with K4's classes (the prototype or the build).

    PYTHONPATH=<tree> python -B r2_fresh.py [-v]

Each row prints `ok`, `FAIL` (a property the design states or the plan needs does not hold) or `INFO` (a behaviour
the design should state; no verdict). Sections:
  A  PackedVectors as a value: numpy-integer mode sizes (normalized? one jit key with Python ints?), pickle, copy,
     deepcopy, repr (no values), no __len__ / __iter__ / __array__, what numpy makes of one
  B  jax: grad with respect to the sample, vmap over the sample axis W (in_axes on the leaf), vmap over the mode
     axis, eval_shape of every kind's method and of a batch of each kind through local_model
  C  numpy / jax mixed: a numpy PackedVectors on a jax-backed point and the reverse (the output's array module, the
     value against the all-numpy call)
  D  the result type of every uniform frontend method, by kind (PackedVectors exactly where there is an edge?)
  E  the frontend batch's unpack() (decision 120): its round-trip laws on every kind (probe with jets of differing
     jet sizes and a W-broadcast full weight, apply, entries), on a drawn batch (minibatch_scale, drawn_indices), on a
     ragged batch, on a batch with no per-mode member, under jit; pack() and unpack() on the same inputs
  F  LocalModel.batch / residual on a uniform point, and model.batch.unpack() at a ragged point's local model
"""
import copy
import dataclasses as dc
import pickle
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')
import jax
import jax.numpy as jnp

import t3toolbox as t3t
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.fitting as fit

PV = ut3.PackedVectors
FB = fit.LeastSquaresBatch
VERB = '-v' in sys.argv
n_fail = 0


def row(tag, name, detail=''):
    global n_fail
    n_fail += tag == 'FAIL'
    print('%-5s %-74s %s' % (tag, name, str(detail)[:150]))


def check(name, f, expect=True):
    try:
        got = f()
        row('ok' if got == expect else 'FAIL', name, '' if got == expect else 'got %r' % (got,))
    except Exception as e:
        row('FAIL', name, '%s: %s' % (type(e).__name__, str(e)[:120]))


def info(name, f):
    try:
        row('INFO', name, f())
    except Exception as e:
        row('INFO', name, 'raises %s: %s' % (type(e).__name__, str(e)[:110]))


def real_close(a, b):
    return all(np.allclose(np.asarray(u), np.asarray(v)) for u, v in zip(a, b))


np.random.seed(0)
shape = (4, 5, 6)
d = len(shape)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
W = 3
ww = [np.random.randn(W, N) for N in shape]
pw = PV.pack(ww)

# ---------------------------------------------------------------- A
print('A. PackedVectors as a value')
pv_np = PV(pw.array, tuple(np.int64(s) for s in shape))
check('numpy-integer mode sizes normalized to Python ints', lambda: all(type(s) is int for s in pv_np.mode_sizes))
check('ux.shape is a tuple of Python ints', lambda: all(type(s) is int for s in ux.shape))
traces = []


@jax.jit
def f_probe(u, v):
    traces.append(1)
    return u.probe(v).array


f_probe(ux, pw)
f_probe(ux, pv_np)
check('numpy-int and Python-int mode sizes: one jit trace', lambda: len(traces), 1)
check('pickle round trip keeps mode sizes and array',
      lambda: (lambda q: q.mode_sizes == pw.mode_sizes and np.array_equal(q.array, pw.array))(
          pickle.loads(pickle.dumps(pw))))
check('copy / deepcopy keep the object', lambda: copy.copy(pw).mode_sizes == copy.deepcopy(pw).mode_sizes == shape)
info('pickle of a structurally invalid state is not re-validated (setstate bypasses __post_init__)',
     lambda: (lambda q: 'unpickled: mode_sizes %s with array %s' % (q.mode_sizes, q.array.shape))(
         pickle.loads(pickle.dumps(pw).replace(b'K\x04', b'K\x09', 1))))
check('repr shows structure, not values', lambda: '0.' not in repr(pw) and 'mode_sizes' in repr(pw))
info('repr', lambda: repr(pw))
check('no __len__, __iter__, __array__, shape attribute',
      lambda: [hasattr(pw, a) for a in ('__len__', '__iter__', '__array__', 'shape')], [False] * 4)
info('np.asarray(pv) and np.shape(pv)', lambda: (np.asarray(pv_np).dtype, np.shape(pw)))
info('bool(pv) (truthiness)', lambda: bool(pw))

# ---------------------------------------------------------------- B
print('B. jax')
pwj = PV(jnp.asarray(pw.array), pw.mode_sizes)
uxj = ux.to_jax()
g = jax.grad(lambda v: jnp.sum(uxj.probe(v).array ** 2))(pwj)
check('grad w.r.t. a PackedVectors: a PackedVectors of the same mode sizes',
      lambda: isinstance(g, PV) and g.mode_sizes == shape)
check('... its padding gradient is zero', lambda: all(float(jnp.abs(g.array[i, :, n:]).sum()) == 0
                                                       for i, n in enumerate(shape)))
check('vmap over W (in_axes=1 on the leaf): equals the unmapped call',
      lambda: bool(np.allclose(np.asarray(jax.vmap(lambda v: uxj.probe(v).array, in_axes=(PV(1, shape),),
                                                   out_axes=1)(pwj)), np.asarray(uxj.probe(pwj).array))))
check('vmap over W with in_axes=1 (an int prefix): equals the unmapped call',
      lambda: bool(np.allclose(np.asarray(jax.vmap(lambda v: uxj.probe(v).array, in_axes=1, out_axes=1)(pwj)),
                               np.asarray(uxj.probe(pwj).array))))
info("vmap over the mode axis (in_axes=0), W == d = 3 here: the coincidence", lambda: jax.vmap(lambda v: uxj.probe(v).array)(pwj).shape)
for kind, arg in (('probe', pw), ('apply', pw), ('entries', np.stack([np.zeros(W, int)] * d))):
    meth = getattr(ux, kind)
    info('eval_shape ux.%s' % kind,
         lambda meth=meth, arg=arg: jax.eval_shape(lambda u, a: (lambda z: z.array if isinstance(z, PV) else z)(
             getattr(u, kind)(a)), ux, arg))
oracle = t3t.LeastSquaresOracle()
Ad = x.to_dense()
yp = [np.einsum('ijk,wj,wk->wi', Ad, ww[1], ww[2]), np.einsum('ijk,wi,wk->wj', Ad, ww[0], ww[2]),
      np.einsum('ijk,wi,wj->wk', Ad, ww[0], ww[1])]
ya = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
idx = tuple(np.random.randint(0, N, size=W) for N in shape)
ye = Ad[idx]
batches = {'probe': FB('probe', (), ww, yp), 'apply': FB('apply', (), ww, ya), 'entries': FB('entries', (), idx, ye)}
for kind, b in batches.items():
    info('eval_shape local_model(UNIFORM_MANIFOLD).objective_value, packed %s batch' % kind,
         lambda b=b: jax.eval_shape(lambda u, bb: fit.local_model(t3t.UNIFORM_MANIFOLD, oracle, bb, u).objective_value,
                                    uxj, b.pack()))

# ---------------------------------------------------------------- C
print('C. numpy / jax mixed')
ref = ux.probe(pw)
for lab, u, v in (('numpy point, jax PackedVectors', ux, pwj), ('jax point, numpy PackedVectors', uxj, pw)):
    info(lab + ': output array module',
         lambda u=u, v=v: type(u.probe(v).array).__module__)
    check(lab + ': value equals the numpy call',
          lambda u=u, v=v: bool(np.allclose(np.asarray(u.probe(v).array), ref.array, atol=1e-5)))

# ---------------------------------------------------------------- D
print('D. result types')
c_probe = ux.probe(pw)
c_apply = ux.apply(pw)
idx_arr = np.stack(idx)
for name, f in (('probe', lambda: ux.probe(pw)), ('apply', lambda: ux.apply(pw)), ('entries', lambda: ux.entries(idx_arr)),
                ('probe_corewise_transpose', lambda: ux.probe_corewise_transpose(pw, c_probe)),
                ('apply_corewise_transpose', lambda: ux.apply_corewise_transpose(pw, c_apply)),
                ('probe_corewise_tangent (directions = the cores)',
                 lambda: ux.probe_corewise_tangent(pw, ux.supercores)),
                ('apply_corewise_tangent', lambda: ux.apply_corewise_tangent(pw, ux.supercores))):
    info(name, lambda f=f: (lambda r: type(r).__name__ + ('' if not isinstance(r, tuple) else
                                                           '(%s)' % ', '.join(type(e).__name__ for e in r)))(f()))

# ---------------------------------------------------------------- E
print('E. the frontend batch: unpack() (decision 120)')


def members_equal(b1, b2):
    out = []
    for name in ('sample', 'y', 'full_weight', 'block_weight', 'minibatch_scale', 'drawn_indices'):
        a, b = getattr(b1, name), getattr(b2, name)
        if a is None or b is None:
            out.append(a is None and b is None)
        elif isinstance(a, (tuple, list)):
            out.append(isinstance(b, (tuple, list)) and len(a) == len(b) and real_close(a, b)
                       and all(np.shape(u) == np.shape(v) for u, v in zip(a, b)))
        elif isinstance(a, PV):
            out.append(isinstance(b, PV) and a.mode_sizes == b.mode_sizes and np.array_equal(a.array, b.array))
        else:
            out.append(np.array_equal(np.asarray(a), np.asarray(b)))
    return all(out)


if not hasattr(FB, 'unpack'):
    row('INFO', 'no unpack() on the frontend batch: section E skipped')
else:
    pj = [np.random.randn(W, N) for N in shape]
    jets = [np.stack([w, p]) for w, p in zip(ww, pj)]                    # F_in = (2,), order (1,)
    yj = [np.stack([a, a]) for a in yp]
    fwb = [np.full((2, 1, N), 2.0) for N in shape]                       # F + (1,) + (Ni,): size 1 on W
    cases = dict(batches)
    cases['probe jets, full weight W=1'] = FB('probe', (1,), jets, yj, full_weight=fwb, block_weight=np.ones(d))
    cases['probe, N=9'] = FB('probe', (), ww, yp)
    for name, b in cases.items():
        N = 9 if 'N=9' in name else None
        p = b.pack(N=N)
        check('%s: pack().unpack() equals the ragged batch' % name, lambda b=b, p=p: members_equal(p.unpack(), b))
        check('%s: unpack().pack(N) equals the packed batch' % name,
              lambda p=p, N=N: members_equal(p.unpack().pack(N=N), p))
        sub = p.take(np.array([0, 2]))
        check('%s: take then unpack keeps minibatch_scale and drawn_indices' % name,
              lambda sub=sub: (lambda u: u.minibatch_scale == sub.minibatch_scale and
                               np.array_equal(u.drawn_indices, sub.drawn_indices))(sub.unpack()))
        check('%s: unpack().take == take().unpack()' % name,
              lambda p=p: members_equal(p.unpack().take(np.array([0, 2])), p.take(np.array([0, 2])).unpack()))
    junk = FB('probe', (), PV(pw.array.copy(), shape), PV.pack(yp))
    junk.sample.array[0, :, 4:] = 1e3
    check('unpack of junk-padded members drops the junk (real slots only)',
          lambda: real_close(junk.unpack().sample, ww))
    info('unpack() on a ragged batch', lambda: FB('probe', (), ww, yp).unpack())
    info('unpack() on a batch with no per-mode member (apply, sample None)',
         lambda: FB('apply', (), None, ya).unpack())
    info('pack() on a batch with no per-mode member (apply, sample None)', lambda: FB('apply', (), None, ya).pack())
    check('unpack() under jit (a packed probe batch): the ragged members',
          lambda: real_close(jax.jit(lambda b: b.unpack().sample)(batches['probe'].pack()), ww))
    pe = batches['entries'].pack()
    info('packed entries batch: repr / unpack().sample type',
         lambda: (repr(pe), type(pe.unpack().sample).__name__))

# ---------------------------------------------------------------- F
print('F. LocalModel')
m = fit.local_model(t3t.UNIFORM_MANIFOLD, oracle, batches['probe'].pack(), ux)
check('uniform local model: residual is a PackedVectors of ux.shape',
      lambda: isinstance(m.residual, PV) and m.residual.mode_sizes == shape)
check('model.batch is the frontend batch, its sample a PackedVectors',
      lambda: isinstance(m.batch, FB) and isinstance(m.batch.sample, PV))
if hasattr(FB, 'unpack'):
    check('model.batch.unpack() feeds a ragged local model at the same point: same objective',
          lambda: bool(np.allclose(
              fit.local_model(t3t.MANIFOLD, oracle, m.batch.unpack(), x).objective_value, m.objective_value)))
check('batch.data_metric(model.residual) is canonical (padding zero)',
      lambda: all(float(np.abs(np.asarray(batches['probe'].pack().data_metric(m.residual).array)[i, :, n:]).sum()) == 0
                  for i, n in enumerate(shape)))
print('FAIL rows: %d' % n_fail)
