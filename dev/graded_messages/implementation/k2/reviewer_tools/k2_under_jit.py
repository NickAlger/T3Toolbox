#!/usr/bin/env python3
"""K2 reviewer: every public function of packing traced under jax.jit, its arguments tracers (the shapes are static, so
each must work at trace time: no np.shape / np.asarray of a container or of a tracer, no host conversion), and
eagerly on jax arrays (no copy to the host: the result is a jax array where an array is returned).

    PYTHONPATH=<tree> python -B k2_under_jit.py

Uses the plan's §3.1 signatures. Exit 1 on a failure.
"""
import sys

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    print('jax absent: nothing to run')
    sys.exit(0)
import t3toolbox.backend.packing as P

SHAPE = (4, 5, 6)
rng = np.random.default_rng(0)
ww = [jnp.asarray(rng.standard_normal((2, 3) + (n,))) for n in SHAPE]          # order (1,): jet axis 2, W = (3,)
y = [jnp.asarray(rng.standard_normal((2, 3, 2) + (n,))) for n in SHAPE]        # F + W + C + (N_i,), C = (2,)
idx = [jnp.asarray(rng.integers(0, n, size=(3,))) for n in SHAPE]
fails = []


def attempt(label, fn, *args):
    try:
        out = fn(*args)
        print('ok  ', label)
        return out
    except Exception as exc:
        fails.append(label)
        print('FAIL', label, type(exc).__name__, str(exc)[:150])


def traced(fn):
    def wrapper(*args):
        holder = {}

        def body(*a):
            holder['out'] = fn(*a)
            return jnp.zeros(())
        jax.jit(body)(*args)
        return holder.get('out')
    return wrapper


attempt('form_of under jit', traced(lambda a, b, c: P.form_of((a, b, c))), *ww)
attempt('check_vectors under jit', traced(lambda a, b, c: P.check_vectors((a, b, c), (1,), SHAPE)), *ww)
attempt('check_index under jit', traced(lambda a, b, c: P.check_index((a, b, c), SHAPE)), *idx)
attempt('check_probe_data under jit', traced(lambda a, b, c, d, e, f: P.check_probe_data((a, b, c), (d, e, f), (1,),
                                                                                         stack_shape=(2,))), *(y + ww))
attempt('check_apply_data under jit', traced(lambda v, a, b, c: P.check_apply_data(v, (a, b, c), (1,))),
        jnp.zeros((2, 3)), *ww)
attempt('check_entries_data under jit', traced(lambda v, a, b, c: P.check_entries_data(v, (a, b, c))),
        jnp.zeros((3,)), *idx)
attempt('pack_vectors under jit', jax.jit(lambda a, b, c: P.pack_vectors((a, b, c), 7, 1)), *ww)
attempt('unpack_vectors under jit', jax.jit(lambda p: P.unpack_vectors(p, SHAPE)), jnp.zeros((3, 2, 3, 6)))
attempt('pack_index under jit', jax.jit(lambda a, b, c: P.pack_index((a, b, c))), *idx)
attempt('unpack_index under jit', jax.jit(lambda p: P.unpack_index(p)), jnp.zeros((3, 4), dtype=jnp.int32))
out = attempt('pack_vectors eager on jax', lambda: P.pack_vectors(ww, None, 1))
if out is not None and not isinstance(out, jax.Array):
    fails.append('pack_vectors eager: not a jax array'); print('FAIL pack_vectors eager: not a jax array')
out = attempt('pack_index eager on jax', lambda: P.pack_index(tuple(idx)))
if out is not None and not isinstance(out, jax.Array):
    fails.append('pack_index eager: not a jax array'); print('FAIL pack_index eager: not a jax array')
print('RESULT:', 'PASS' if not fails else 'FAIL (%d)' % len(fails))
sys.exit(0 if not fails else 1)
