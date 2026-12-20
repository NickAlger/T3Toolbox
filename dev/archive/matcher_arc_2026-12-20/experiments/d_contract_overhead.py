"""Yardstick for the per-call cost a validator may add: the Python overhead of the library's own
structural machinery on tiny arrays, eager numpy (no jit).

Measures (min over repeats of the mean per call, microseconds):
  - a bare np.einsum, two operands and three operands (with the pairwise path contract forces);
  - contractions.contract on the same arrays with grouped strings (C, W groups), its parse cached;
  - contractions.jet_contract at order () (its GroupLengths rank check + one contract call);
  - a hand-written structural check of three operands (tuple(shape) comparisons), the cost a
    simple validator call would have;
  - safety.checks_active on the same operands (the gate of the numerical preconditions: with jax
    installed it runs one eager jax add per call, the trace probe);
  - packing.check_vectors on a ragged d=3 sample, a public checker of today;
  - one sampling engine call ('probe', want=('z',)) on a tiny d=3 frame, for scale.

Run:  PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python \
          dev/validator/experiments/d_contract_overhead.py
Tiny arrays only; a few seconds. The machine may be shared: read ratios, not absolutes.
"""
import timeit

import numpy as np

import t3toolbox as t3
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.backend.contractions as contractions
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv


def best_us(stmt, number=2000, repeat=7):
    times = timeit.repeat(stmt, number=number, repeat=repeat, globals=globals())
    return 1e6 * min(times) / number


rng = np.random.default_rng(0)
A = rng.standard_normal((2, 3))
B = rng.standard_normal((3, 4))
Cc = rng.standard_normal((4, 2))
AC = rng.standard_normal((5, 2, 3))         # C = (5,)
BC = rng.standard_normal((5, 3, 4))
x_W = rng.standard_normal((7, 5, 3))        # W = (7,), C = (5,)
lens0 = contractions.GroupLengths(P=0, W=1, K=0, C=1)

expected = ((5, 2, 3), (5, 3, 4), (7, 5, 3))


def hand_check(a, b, x):
    for arr, shape in zip((a, b, x), expected):
        if tuple(arr.shape) != shape:
            raise ValueError('bad shape')


def hand_check_symbolic(a, b, x):
    # a validator that solves the groups C, W and the axes a, i, b from the shapes and checks agreement:
    # roughly what 'C+ai, C+ib, W+C+a' would cost if parsed once and cached
    C = a.shape[:-2]
    i, o = a.shape[-2:]
    if b.shape[:-2] != C or b.shape[-2] != o:
        raise ValueError('bad shape')
    if x.shape[-len(C) - 1:-1] != C or x.shape[-1] != o:
        raise ValueError('bad shape')


np.random.seed(0)
xt = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
frame = t3m.MANIFOLD.frame(xt).data
ww = [np.random.randn(3, N) for N in xt.shape]

rows = [
    ('np.einsum 2 operands ab,bc->ac', 'np.einsum("ab,bc->ac", A, B)'),
    ('np.einsum 3 operands, optimize=pairwise path',
     'np.einsum("ab,bc,cd->ad", A, B, Cc, optimize=["einsum_path", (0, 1), (0, 1)])'),
    ('contract 2 operands Cab,Cbc->Cac (C=(5,))', 'contractions.contract("Cab,Cbc->Cac", AC, BC)'),
    ('np.einsum same, expanded by hand', 'np.einsum("zab,zbc->zac", AC, BC)'),
    ('contract 3 operands Cab,Cbc,WCa->WCc', 'contractions.contract("Cab,Cbc,WCa->WCc", AC, BC, x_W[..., :2])'),
    ('np.einsum same 3, expanded, pairwise path',
     'np.einsum("zab,zbc,wza->wzc", AC, BC, x_W[..., :2], optimize=["einsum_path", (0, 1), (0, 1)])'),
    ('jet_contract order () Cab,Cbc->Cac (lens check)',
     'contractions.jet_contract("PWCab,Cbc->PWCac", AC[None], BC, lens=lens0, order=(), over_orders="loop")'),
    ('hand structural check, 3 operands (exact tuples)', 'hand_check(AC, BC, x_W)'),
    ('hand structural check, 3 operands (groups solved)', 'hand_check_symbolic(AC, BC, x_W)'),
    ('safety.checks_active(3 operands)', 'safety.checks_active(AC, BC, x_W)'),
    ('packing.check_vectors(ww d=3, (), shape)', 'packing.check_vectors(ww, (), (4, 5, 6))'),
]
engine = ('sampling_variables probe z, d=3 (one engine call)',
          'sv.sampling_variables("probe", frame, ww, ("z",))')

if __name__ == '__main__':
    import jax
    print('numpy', np.__version__, 'jax', jax.__version__)
    for label, stmt in rows:
        print('%-55s %8.2f us' % (label, best_us(stmt)))
    print('%-55s %8.2f us' % (engine[0], best_us(engine[1], number=200, repeat=5)))
    # where an engine call's time goes: the share of its structural checks
    import cProfile, pstats, io
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(300):
        sv.sampling_variables("probe", frame, ww, ("z",))
    pr.disable()
    s = io.StringIO()
    st = pstats.Stats(pr, stream=s)
    total = st.total_tt
    wanted = ('_check_stacks', '_closure_facts', '_read_setting', '_require_ragged_engine_sample',
              '_read_K', 'frame_form', '_expanded_subscripts', 'contract', 'jet_contract', 'einsum',
              'sampling_variables')
    print('engine profile, 300 calls, total %.3f s (profiler inflates; shares only):' % total)
    for (fn_file, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
        if name in wanted:
            print('   %-32s cumulative %5.1f%%   calls/engine-call %6.1f' % (name, 100 * ct / total, nc / 300))
