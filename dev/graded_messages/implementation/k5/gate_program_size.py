#!/usr/bin/env python3
"""K5's program-size gate (the plan's section 8; the critic's E2c is the model): the instruction count of the OPTIMIZED
program, `jax.jit(f).lower(*args).compile().as_text()` on CPU, at d = 3 and d = 5, for the uniform engine and the
oracle's query, over a fixed list of wanted names that covers every row of the plan's section 6 (and controls with
no data-space step). d = 1 and 2 are not test points (XLA simplifies a loop of one trip away).

    PYTHONPATH=TREE python -B gate_program_size.py [--d 3 5 8]

Prints one line per case: the counts at each d, and SAME or GROWS. The bar (K5): SAME for every case.
"""
import argparse
import re

import numpy as np
import jax
import jax.numpy as jnp

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle

parser = argparse.ArgumentParser()
parser.add_argument('--d', type=int, nargs='+', default=[3, 5])
parser.add_argument('--jaxpr', action='store_true', help='count the traced jaxpr equations instead (the shape reads)')
ARGS = parser.parse_args()

N = 7


def n_eqns(jaxpr):
    '''The equations of a jaxpr, recursively through every sub-jaxpr (scan, cond, pjit, custom rules).'''
    total = 0
    for eqn in jaxpr.eqns:
        total += 1
        for value in eqn.params.values():
            for v in (value if isinstance(value, (tuple, list)) else (value,)):
                inner = getattr(v, 'jaxpr', v)
                if hasattr(inner, 'eqns'):
                    total += n_eqns(inner)
    return total


def n_instr(txt):
    return sum(1 for line in txt.splitlines() if re.match(r'\s+(ROOT\s+)?%?[\w.\-]+ = ', line))


def setup(d, kind):
    rng = np.random.default_rng(0)
    np.random.seed(0)
    shape = tuple(4 + (i % 3) for i in range(d))
    x = t3.TuckerTensorTrain.randn(shape, (2,) * d, (1,) + (2,) * (d - 1) + (1,))
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N)
    frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
    tangent = ut3m.UNIFORM_MANIFOLD.randn(frame)
    fr = frame.data
    V, H = tangent.variations.data[0], tangent.variations.data[1]
    if kind == 'entries':
        sample = np.stack([rng.integers(0, n, size=(3,)) for n in shape])
        y = rng.standard_normal((3,))
        block = None
        order = ()
    else:
        order = (1,)
        sample = packing.pack_vectors([rng.standard_normal((2, 3, n)) for n in shape], N, len_P=1)
        y = (packing.pack_vectors([rng.standard_normal((2, 3, n)) for n in shape], N) if kind == 'probe'
             else rng.standard_normal((2, 3)))
        block = rng.standard_normal((d, 2) if kind == 'probe' else (2,))
    full = (packing.pack_vectors([rng.standard_normal((2, 1, n)) for n in shape], N) if kind == 'probe' else None)
    return fr, V, H, sample, y, block, full, order


CASES = [   # (kind, want, extra): extra in {None, 'variations', 'heldJp', 'oracle'}
    ('probe', ('xi',), None), ('probe', ('z',), None),                        # controls: no data-space step
    ('probe', ('f',), None), ('probe', ('f', 'g'), None), ('probe', ('r_block_sumsq',), None),
    ('probe', ('w_tilde',), None), ('probe', ('Jp_norm_sq',), 'variations'), ('probe', ('JtJp',), 'variations'),
    ('probe', ('JtJp',), 'heldJp'), ('probe', ('w',), None),
    ('apply', ('f', 'g'), None), ('apply', ('Jp_norm_sq', 'JtJp'), 'variations'),
    ('entries', ('w',), None), ('entries', ('f', 'g'), None),
    ('probe', ('f', 'g', 'y_block_sumsq', 'f_resolution'), 'oracle'),
    ('apply', ('f', 'y_block_sumsq'), 'oracle'),
]


def count(kind, want, extra, d):
    fr, V, H, sample, y, block, full, order = setup(d, kind)
    statics = fr[4], fr[5]
    if extra == 'oracle':
        def f(D, U, L, R, w, yy, bw, fw):
            batch = LeastSquaresBatch(kind, order, w, yy, block_weight=bw, full_weight=fw)
            vals, _ = LeastSquaresOracle().query((D, U, L, R) + statics, batch, want)
            return vals
        args = [jnp.asarray(a) for a in fr[:4]] + [jnp.asarray(sample), jnp.asarray(y),
                                                  None if block is None else jnp.asarray(block),
                                                  None if full is None else jnp.asarray(full)]
    else:
        def f(D, U, L, R, w, yy, bw, fw, VV, HH):
            kw = dict(order=order, y=yy, block_weight=bw, full_weight=fw)
            if extra == 'variations':
                kw['variations'] = (VV, HH)
            if extra == 'heldJp':
                kw['held'] = sv.HeldVariables(Jp=yy)
                kw['y'] = None
            return sv.sampling_variables(kind, (D, U, L, R) + statics, w, want, **kw)
        args = [jnp.asarray(a) for a in fr[:4]] + [jnp.asarray(sample), jnp.asarray(y),
                                                  None if block is None else jnp.asarray(block),
                                                  None if full is None else jnp.asarray(full),
                                                  jnp.asarray(V), jnp.asarray(H)]
    if ARGS.jaxpr:
        return n_eqns(jax.make_jaxpr(f)(*args).jaxpr)
    return n_instr(jax.jit(f).lower(*args).compile().as_text())


bad = 0
for kind, want, extra in CASES:
    counts = [count(kind, want, extra, d) for d in ARGS.d]
    verdict = 'SAME' if len(set(counts)) == 1 else 'GROWS'
    bad += verdict != 'SAME'
    print('%-8s %-48s %-10s %s  %s' % (kind, ','.join(want), extra or '', counts, verdict))
print('cases growing with d: %d of %d' % (bad, len(CASES)))
