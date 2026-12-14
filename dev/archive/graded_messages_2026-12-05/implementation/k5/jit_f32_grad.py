"""Part S under jax: jit, float32 and jax.grad, hostile junk (+inf, -inf, nan) in the padding of every input, against the
same call with zero padding (two UniformCases of one seed differ only in their padding).

    cd TREE && PYTHONPATH=$PWD python -B jit_f32_grad.py

For each kind x call: (1) the engine under jax.jit on float32 jax arrays, every output finite and bitwise the zero-padded
call's; (2) jax.grad of f with respect to every floating input that has padding, finite, exactly zero in the padding
(by the input's own entry selection: compared with the zero-padded call bitwise)."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), 'tests'))
import test_sampling_uniform as tsu                     # noqa: E402
import t3toolbox.backend.sampling_variables as sv       # noqa: E402

f32 = lambda a: None if a is None else jnp.asarray(np.asarray(a, dtype=np.float32))


def split(case):
    arrays = dict(stores=tuple(f32(a) for a in case.frame[:-2]), sample=f32(case.sample))
    args = case.arguments()
    order = args.pop('order')
    for key, value in args.items():
        arrays[key] = tuple(f32(a) for a in value) if isinstance(value, tuple) else f32(value)
    return arrays, order, tuple(case.frame[-2:])


bad = 0
for kind in ('probe', 'apply', 'entries'):
    for call in ('_manifold', '_corewise'):
        order, F_in = ((), None) if kind == 'entries' else ((2,), (2,))
        spec = (kind, (2,), (2,), True, False, order, F_in, call)
        cases = {junk: tsu.UniformCase(*spec, seed=51, junk=junk) for junk in ('hostile', 0.0)}
        names = cases[0.0].names()
        out, grads = {}, {}
        for junk, case in cases.items():
            arrays, order_, statics = split(case)
            if kind == 'entries':
                arrays['sample'] = jnp.asarray(case.sample)         # the integer index, as given

            def engine(a, want=names):
                rest = {k: v for k, v in a.items() if k not in ('stores', 'sample')}
                return sv.sampling_variables(kind, a['stores'] + statics, a['sample'], want, order=order_, **rest)
            out[junk] = jax.jit(engine)(arrays)
            floating = {k: v for k, v in arrays.items() if k != 'sample' or kind != 'entries'}
            if kind != 'probe':                                     # apply's and entries' data have no padding
                floating = {k: v for k, v in floating.items() if k not in ('y', 'full_weight', 'block_weight')}

            def f(fl, a=arrays):
                return jnp.sum(engine(dict(a, **fl), ('f',))[0])
            grads[junk] = jax.grad(f)(floating)
        flat_h = jax.tree_util.tree_leaves(out['hostile'])
        flat_c = jax.tree_util.tree_leaves(out[0.0])
        ok_out = all(np.isfinite(np.asarray(h)).all() and np.asarray(h).tobytes() == np.asarray(c).tobytes()
                     and np.asarray(h).dtype == np.asarray(c).dtype for h, c in zip(flat_h, flat_c))
        dtypes = sorted({str(np.asarray(h).dtype) for h in flat_h})
        gh, gc = jax.tree_util.tree_leaves(grads['hostile']), jax.tree_util.tree_leaves(grads[0.0])
        ok_grad = all(np.isfinite(np.asarray(h)).all() and np.asarray(h).tobytes() == np.asarray(c).tobytes()
                      for h, c in zip(gh, gc))
        bad += (not ok_out) + (not ok_grad)
        print('%-8s %-10s jit: %d outputs %s finite and bitwise the zero-padded call: %s; grad of f: %d leaves, finite '
              'and bitwise: %s' % (kind, call, len(flat_h), dtypes, ok_out, len(gh), ok_grad))
print('cases not finite or not bitwise:', bad)
