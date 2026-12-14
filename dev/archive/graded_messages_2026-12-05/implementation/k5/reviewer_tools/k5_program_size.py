# K5 reviewer (Claude), 2026-12-03: the program-size gate (the plan's section 6), my own measurement.
#
#   PYTHONPATH=<tree> python -B k5_program_size.py [--ds 3,5] [--Ws 3,7]
#
# The instruction count of the OPTIMIZED program, jax.jit(f).lower(*args).compile().as_text() on CPU (every
# computation, fused ones included; the critic's E2c regex), for the uniform engine on a list of wanted names that
# covers every row of the plan's section 6 (the data-space steps: f, r_block_sumsq, w_tilde through g, Jp_norm_sq,
# the seed of JtJp; the entries kind's one-hot w; the shape reads, on every path), both call types, and for
# LeastSquaresOracle.query (y_block_sumsq, f_resolution: the oracle's own sums).  At d = 3 and 5 (never 1 or 2: XLA
# simplifies a loop of one trip away) and, at d = 3, at W = (3,) and (7,): a Python loop over the modes grows the
# count with d, one over the samples with W.  The bar: EQUAL counts across d and across W, path by path.
# The frame and the data are traced arguments; shape and masks are closed over (static), as under the frontend.
import argparse
import re
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import k5_common as kc

import jax
import jax.numpy as jnp
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.sampling_variables as sv
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle


def n_instr(txt):
    return sum(1 for line in txt.splitlines() if re.match(r'\s+(ROOT\s+)?%?[\w.\-]+ = ', line))


NP = 7


def case(d, Wn, seed=0):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    shape = tuple(4 + (i % 3) for i in range(d))
    x = t3.TuckerTensorTrain.randn(shape, (2,) * d, (1,) + (2,) * (d - 1) + (1,))
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=NP, n=3, r=3)
    fr = ut3m.UNIFORM_MANIFOLD.frame(ux).data
    W = (Wn,)
    ww = kc.pad_stack([rng.standard_normal((2,) + W + (n,)) for n in shape], (NP,))
    y_p = kc.pad_stack([rng.standard_normal((2,) + W + (n,)) for n in shape], (NP,))
    fw_p = kc.pad_stack([np.abs(rng.standard_normal((2,) + W + (n,))) + .5 for n in shape], (NP,))
    bw_p = np.abs(rng.standard_normal((d, 2))) + .5
    y_a = rng.standard_normal((2,) + W)
    idx = np.stack([rng.integers(0, n, size=W) for n in shape])
    y_e = rng.standard_normal(W)
    V = rng.standard_normal(fr[1].shape[:1] + (fr[1].shape[-2], NP))
    H = rng.standard_normal(fr[2].shape[:1] + (fr[2].shape[-3], fr[0].shape[-2], fr[3].shape[-1]))
    Dd, Ld = rng.standard_normal(fr[0].shape), rng.standard_normal(fr[2].shape)
    Bd, Gd = rng.standard_normal(ux.data[0].shape), rng.standard_normal(ux.data[1].shape)
    return dict(fr=fr, ux=ux.data, ww=ww, y_p=y_p, fw_p=fw_p, bw_p=bw_p, y_a=y_a, idx=idx, y_e=y_e, VH=(V, H),
                DL=(Dd, Ld), BG=(Bd, Gd))


PATHS = [
    # (label, kind, call, want, extras): extras among 'y', 'fw', 'bw', 'vh', 'dl'
    ('probe/man/xi', 'probe', 'manifold', ('xi',), ()),
    ('probe/man/z', 'probe', 'manifold', ('z',), ()),
    ('probe/man/f', 'probe', 'manifold', ('f',), ('y',)),
    ('probe/man/f+fw+bw', 'probe', 'manifold', ('f',), ('y', 'fw', 'bw')),
    ('probe/man/r_block_sumsq', 'probe', 'manifold', ('r_block_sumsq',), ('y', 'fw', 'bw')),
    ('probe/man/f,g', 'probe', 'manifold', ('f', 'g'), ('y', 'fw', 'bw')),
    ('probe/man/Jp,Jp_norm_sq', 'probe', 'manifold', ('Jp', 'Jp_norm_sq'), ('fw', 'bw', 'vh')),
    ('probe/man/JtJp', 'probe', 'manifold', ('JtJp',), ('fw', 'bw', 'vh')),
    ('probe/man/Kp', 'probe', 'manifold', ('Kp',), ('y', 'fw', 'bw', 'dl')),
    ('probe/man/w', 'probe', 'manifold', ('w', 'z'), ()),
    ('probe/cw/f,g', 'probe', 'corewise', ('f', 'g'), ('y', 'fw', 'bw')),
    ('apply/man/f,g', 'apply', 'manifold', ('f', 'g'), ('y',)),
    ('apply/man/JtJp', 'apply', 'manifold', ('JtJp', 'Jp_norm_sq'), ('vh',)),
    ('entries/man/f,g', 'entries', 'manifold', ('f', 'g'), ('y',)),
    ('entries/man/w', 'entries', 'manifold', ('w',), ()),
    ('entries/cw/f,g', 'entries', 'corewise', ('f', 'g'), ('y',)),
]


def engine_count(c, label, kind, call, want, extras):
    fr = c['fr'] if call == 'manifold' else c['ux']
    nst = 4 if call == 'manifold' else 2
    static = fr[nst:]
    sample = c['idx'] if kind == 'entries' else c['ww']
    y = {'probe': c['y_p'], 'apply': c['y_a'], 'entries': c['y_e']}[kind]
    keys = ['stores', 'sample']
    vals = [tuple(fr[:nst]), sample]
    for e in extras:
        keys.append(e)
        vals.append({'y': y, 'fw': c['fw_p'] if kind == 'probe' else None, 'bw': c['bw_p'] if kind == 'probe' else None,
                     'vh': c['VH'], 'dl': c['DL'] if call == 'manifold' else c['BG']}[e])
    order = (1,) if kind != 'entries' else ()

    def f(*args):
        a = dict(zip(keys, args))
        kw = {}
        if 'y' in a: kw['y'] = a['y']
        if 'fw' in a and a['fw'] is not None: kw['full_weight'] = a['fw']
        if 'bw' in a and a['bw'] is not None: kw['block_weight'] = a['bw']
        if 'vh' in a: kw['variations'] = a['vh']
        if 'dl' in a: kw['core_directions'] = a['dl']
        return sv.sampling_variables(kind, tuple(a['stores']) + tuple(static), a['sample'], want, order=order, **kw)
    args = [jax.tree_util.tree_map(lambda v: jnp.asarray(v) if v is not None else None, v) for v in vals]
    return n_instr(jax.jit(f).lower(*args).compile().as_text())


def oracle_count(c, kind):
    fr = c['fr']
    static = fr[4:]
    sample = c['idx'] if kind == 'entries' else c['ww']
    y = {'probe': c['y_p'], 'apply': c['y_a'], 'entries': c['y_e']}[kind]
    order = (1,) if kind != 'entries' else ()
    want = ('f', 'g', 'y_block_sumsq', 'f_resolution', 'r_block_sumsq')

    def f(stores, sample, y, fw, bw):
        b = LeastSquaresBatch(kind, order, sample, y, block_weight=bw, full_weight=fw)
        vals, _ = LeastSquaresOracle().query(tuple(stores) + tuple(static), b, want)
        return vals
    fw = c['fw_p'] if kind == 'probe' else None
    bw = c['bw_p'] if kind == 'probe' else None
    args = [tuple(jnp.asarray(v) for v in fr[:4]), jnp.asarray(sample), jnp.asarray(y),
            None if fw is None else jnp.asarray(fw), None if bw is None else jnp.asarray(bw)]
    return n_instr(jax.jit(f).lower(*args).compile().as_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', default='3,5')
    ap.add_argument('--Ws', default='3,7')
    a = ap.parse_args()
    ds = [int(s) for s in a.ds.split(',')]
    Ws = [int(s) for s in a.Ws.split(',')]
    cases = {(d, Ws[0]): case(d, Ws[0]) for d in ds}
    for Wn in Ws[1:]:
        cases[(ds[0], Wn)] = case(ds[0], Wn)
    cols = [(d, Ws[0]) for d in ds] + [(ds[0], Wn) for Wn in Ws[1:]]
    print('%-28s ' % 'path' + ' '.join('d=%d,W=%d' % k for k in cols) + '   verdict')
    bad = 0
    rows = [(label, lambda c, p=p: engine_count(c, *p)) for label, *p in [(p[0],) + p for p in PATHS]]
    rows += [('query/' + k, lambda c, k=k: oracle_count(c, k)) for k in ('probe', 'apply', 'entries')]
    for label, fn in rows:
        counts = []
        for k in cols:
            try:
                counts.append(fn(cases[k]))
            except Exception as e:                               # noqa
                counts.append('ERR:%s' % type(e).__name__)
        ok = len(set(counts)) == 1
        bad += not ok
        print('%-28s ' % label + ' '.join('%9s' % n for n in counts) + '   ' + ('EQUAL' if ok else 'GROWS'))
    print('paths that grow: %d of %d' % (bad, len(rows)))


if __name__ == '__main__':
    main()
