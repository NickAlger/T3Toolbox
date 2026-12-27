"""Riemannian gradient descent over a ladder of ranks: fit a 12^4 Hilbert tensor from 600 applies, widths n = r = 8.

Run: PYTHONPATH=<repo root> <env python> demo_riemannian.py
"""
import logging
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_log_compiles', True)

import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m

from uniform import UniformT3, Masks
import frames as F


class Count(logging.Handler):
    def __init__(self):
        super().__init__()
        self.names = []

    def emit(self, record):
        message = record.getMessage()
        if 'Finished XLA compilation' in message:
            self.names.append(message.split('compilation of ')[1].split(' ')[0])


counter = Count()
logging.getLogger('jax').addHandler(counter)
logging.getLogger('jax').setLevel(logging.WARNING)
logging.getLogger('jax').propagate = False

SHAPE, d, N, n, r, W = (12, 12, 12, 12), 4, 12, 8, 8, 600
STEPS, HALVINGS, ARMIJO = 30, 30, 1e-4

rng = np.random.default_rng(0)
grids = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing='ij')
A = 1.0 / (1.0 + sum(grids))                                      # a Hilbert tensor
vectors = [rng.standard_normal((W, s)) for s in SHAPE]
vectors = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in vectors]
b = jnp.asarray(np.einsum('ijkl,wi,wj,wk,wl->w', A, *vectors))
ww = jnp.asarray(np.stack(vectors))                                # (d, W, N)


def objective(u, m):
    return 0.5 * jnp.sum((u.masked(m).apply(ww) - b) ** 2)


@jax.jit
def step(u, m, alpha0, halvings):
    """One gradient step: alpha0 is halved until Armijo holds, at most `halvings` times (0: alpha0 as it is).

    -> (u_new, m_new, f_new, f at u, alpha)."""
    frame, centers, fm = F.frame_at(u, m)
    g, f = F.riemannian_gradient(frame, centers, fm, ww, b)
    gg = F.inner(g, g, fm)

    def trial(alpha):
        u_new, m_new = F.retract(frame, centers, tuple(-alpha * c for c in g), fm, n, r)
        return u_new, m_new, objective(u_new, m_new)

    def too_long(carry):
        k, alpha, (_, _, f_new) = carry
        return (k < halvings) & ~(f_new <= f - ARMIJO * alpha * gg)

    def halve(carry):
        k, alpha, _ = carry
        return k + 1, alpha / 2, trial(alpha / 2)

    _, alpha, (u_new, m_new, f_new) = jax.lax.while_loop(too_long, halve, (0, alpha0, trial(alpha0)))
    return u_new, m_new, f_new, f, alpha


def descend(u, m, alpha):
    """STEPS steps; the first trial of each is twice the last accepted length."""
    first = None
    for _ in range(STEPS):
        u, m, f_new, f, alpha = step(u, m, 2 * alpha, HALVINGS)
        alpha = float(alpha)
        first = float(f) if first is None else first
    return u, m, alpha, first, float(f_new)


def ranks_all(k):
    return (k,) * d, (1,) + (k,) * (d - 1) + (1,)


SCHEDULE_A = [ranks_all(k) for k in (1, 2, 3, 4)]
SCHEDULE_B = [ranks_all(2)]
for kind, i in [('n', 0), ('r', 1), ('n', 1), ('r', 2), ('n', 2), ('r', 3), ('n', 3), ('r', 1), ('n', 0), ('r', 2)]:
    tucker, tt = map(list, SCHEDULE_B[-1])
    (tucker if kind == 'n' else tt)[i] += 1
    SCHEDULE_B.append((tuple(tucker), tuple(tt)))


def random_chain(seed):
    gen = np.random.default_rng(seed)
    return UniformT3(jnp.asarray(gen.standard_normal((d, n, N)) / np.sqrt(N)),
                     jnp.asarray(gen.standard_normal((d, r, n, r)) / np.sqrt(r)))


def ints(a):
    return ''.join(str(int(x)) for x in a)


def run(title, schedule):
    print('\n%s' % title)
    print('%-5s %-17s %-17s %8s %7s %7s %10s %10s %9s'
          % ('level', 'asked n / r', 'after n / r', 'compiles', 'of step', 'wall s', 'f start', 'f end', 'alpha'))
    u, alpha, total_compiles, total_time = random_chain(1), 1.0, 0, 0.0
    for level, (tucker, tt) in enumerate(schedule):
        counter.names.clear()
        t0 = time.perf_counter()
        m = Masks.prefix(SHAPE, tucker, tt, n, r)          # a rank increase: the same u, wider masks
        u = u.masked(m)
        u, m, alpha, f_start, f_end = descend(u, m, alpha)
        wall = time.perf_counter() - t0
        compiles, of_step = len(counter.names), counter.names.count('jit(step)')     # before the printing compiles
        total_compiles += compiles
        total_time += wall
        print('%-5d %-17s %-17s %8d %7d %7.2f %10.3e %10.3e %9.2e'
              % (level + 1, '%s / %s' % (ints(tucker), ints(tt)),
                 '%s / %s' % (ints(m.tucker_ranks()), ints(m.tt_ranks())), compiles,
                 of_step, wall, f_start, f_end, alpha))
    print('total: %d compilations, %.1f s' % (total_compiles, total_time))


print('f = 0.5 sum((x.apply(ww) - b)**2); f at x = 0 is %.3e. %d steps per level, widths n = r = %d.'
      % (0.5 * float(jnp.sum(b ** 2)), STEPS, n))
run('Schedule (a): all ranks 1..4', SCHEDULE_A)
run('Schedule (b): from ranks 2, one edge raised by one, ten times (the same step function)', SCHEDULE_B)

# ---------------------------------------------------------------- against the library's frontend, a fixed step length
m = Masks.prefix(SHAPE, *ranks_all(3), n, r)
u = random_chain(2).masked(m)
alpha = float(step(u, m, 1.0, HALVINGS)[4])                  # one Armijo search gives the length both will use
x = ut3.UniformTuckerTensorTrain(u.tucker_supercore, u.tt_supercore, SHAPE,
                                 ut3.UT3Masks(np.asarray(m.tucker_edge_mask), np.asarray(m.tt_edge_mask)))
packed = ut3.PackedVectors(ww, SHAPE)
print('\nRanks 3 from a full-rank random start, 5 steps of the fixed length %.3e' % alpha)
print('%-5s %22s %22s %10s' % ('step', 'f, prototype', 'f, library frontend', 'relative'))
for k in range(6):
    mine = float(objective(u, m))
    theirs = 0.5 * float(jnp.sum((x.apply(packed) - b) ** 2))
    print('%-5d %22.15e %22.15e %10.1e' % (k, mine, theirs, abs(mine - theirs) / theirs))
    if k < 5:
        u, m, _, _, _ = step(u, m, alpha, 0)
        p = t3m.MANIFOLD.base_point(x)
        gradient = t3m.MANIFOLD.riesz(p.frame.apply_transpose(packed, x.apply(packed) - b))
        x = t3m.MANIFOLD.retract(p, -alpha * gradient)
