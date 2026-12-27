"""Today's library: compiles and wall time of a uniform Newton-CG fit as the ranks change at FIXED padded sizes, and what
uniform_minimal does to the padded sizes. Nothing here is a prototype: it measures the library as it is.

Run: PYTHONPATH=<repo root> <env python> e4_fit_compiles_today.py
"""
import logging, time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_log_compiles', True)

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers


class Count(logging.Handler):
    def __init__(self):
        super().__init__(); self.names = []
    def emit(self, record):
        msg = record.getMessage()
        if 'Finished XLA compilation' in msg or 'Compiling' in msg and 'for with global shapes' in msg:
            self.names.append(msg.split()[1] if msg.startswith('Compiling') else msg)
counter = Count()
for name in ('jax',):
    logging.getLogger(name).addHandler(counter)
logging.getLogger('jax').setLevel(logging.WARNING)
logging.getLogger('jax').propagate = False

SHAPE, PAD_N, PAD_R = (12, 12, 12, 12), 8, 8          # the padded rank widths stay at 8 throughout
rng = np.random.default_rng(0)
grids = np.meshgrid(*[np.arange(N) for N in SHAPE], indexing='ij')
A = 1.0 / (1.0 + sum(grids))                           # a Hilbert tensor
ww = [rng.standard_normal((600, N)) for N in SHAPE]
ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]
b = np.einsum('ijkl,wi,wj,wk,wl->w', A, *ww)
ubatch = fitting.ApplyBatch((), ww, b).pack()

def level(k):
    return tuple(min(k, N) for N in SHAPE), (1,) + (k,) * (len(SHAPE) - 1) + (1,)

last_programs = {}
X = t3.TuckerTensorTrain.zeros(SHAPE, *level(1))
print('%-8s %-34s %9s %9s %8s' % ('ranks', 'padded (N, n, r) in -> out', 'compiles', 'wall s', 'newton'))
for k in (1, 2, 3, 4, 4):
    X0 = X.resize(SHAPE, *level(k))
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(X0, n=PAD_N, r=PAD_R).to_jax()
    counter.names.clear()
    t0 = time.perf_counter()
    ux, stats = optimizers.newton_cg(t3m.MANIFOLD, ubatch, ux0, max_newton=8, use_jit=True)
    jax.block_until_ready(ux.tt_supercore)
    wall = time.perf_counter() - t0
    done = [s.split('compilation of ')[1].split(' ')[0] for s in counter.names if 'Finished XLA' in s]
    compiles = len(done)
    named = sorted(set(done) - {'jit(broadcast_in_dim)', 'jit(gather)', 'jit(add)', 'jit(select_n)', 'jit(_broadcast_arrays)', 'jit(convert_element_type)', 'jit(unstack)'})
    print('%-8d %-34s %9d %9.1f %8d' % (k, '%s -> %s' % ((ux0.N, ux0.n, ux0.r), (ux.N, ux.n, ux.r)), compiles, wall,
                                        stats['newton_steps']))
    X = ux.to_t3()
    programs = {s: done.count(s) for s in named}
    last_programs = programs or last_programs

# uniform_minimal and the padded sizes
import t3toolbox.backend.optimization.fitting as bfit
x = ut3.UniformTuckerTensorTrain.randn((3, 6, 8), (3, 6, 8), (1, 7, 6, 1)).data     # not minimal: r[1] = 7 > r[0] n[0] = 3
tk, tt, shape, masks = x
y = bfit.uniform_minimal(x, None)
print('\nuniform_minimal: padded (n, r) %s -> %s' % ((tk.shape[-2], tt.shape[-1]), (y[0].shape[-2], y[1].shape[-1])))
print('programs compiled in the last level that compiled:', programs if programs else last_programs)
