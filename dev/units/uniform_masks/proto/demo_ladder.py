"""A rank ladder by plain autodiff: fit a 12^4 Hilbert tensor from 600 applies, widths fixed at n = r = 8.

Run: PYTHONPATH=<repo root> <env python> demo_ladder.py
"""
import logging
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_log_compiles', True)

import t3toolbox.uniform_tucker_tensor_train as ut3

from uniform import UniformT3, Masks
import functions as F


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
STEPS, LR = 200, 0.02

rng = np.random.default_rng(0)
grids = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing='ij')
A = 1.0 / (1.0 + sum(grids))                                      # a Hilbert tensor
vectors = [rng.standard_normal((W, s)) for s in SHAPE]
vectors = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in vectors]
b = jnp.asarray(np.einsum('ijkl,wi,wj,wk,wl->w', A, *vectors))
ww = jnp.asarray(np.stack(vectors))                                # (d, W, N)

opt = optax.adam(LR)


def ranks_all(k):
    return (k,) * d, (1,) + (k,) * (d - 1) + (1,)


SCHEDULE_A = [ranks_all(k) for k in (1, 2, 3, 4, 5)]

SCHEDULE_B = [ranks_all(2)]
for kind, i in [('n', 0), ('r', 1), ('n', 1), ('r', 2), ('n', 2), ('r', 3),
                ('n', 3), ('r', 1), ('n', 0), ('r', 2), ('n', 1), ('r', 3)]:
    tucker, tt = map(list, SCHEDULE_B[-1])
    (tucker if kind == 'n' else tt)[i] += 1
    SCHEDULE_B.append((tuple(tucker), tuple(tt)))


# ---------------------------------------------------------------- the two loss functions and their steps
def loss(u, m):
    return jnp.mean((u.masked(m).apply(ww) - b) ** 2)


@jax.jit
def step(u, opt_state, m):
    value, g = jax.value_and_grad(loss)(u, m)
    updates, opt_state = opt.update(g, opt_state, u)
    return optax.apply_updates(u, updates), opt_state, value


packed = ut3.PackedVectors(ww, SHAPE)


def loss_today(x):
    return jnp.mean((x.apply(packed) - b) ** 2)


@jax.jit
def step_today(x, opt_state):
    value, g = jax.value_and_grad(loss_today)(x)
    updates, opt_state = opt.update(g, opt_state, x)
    return optax.apply_updates(x, updates), opt_state, value


# ---------------------------------------------------------------- the ladder
def run(title, schedule, today):
    gen = np.random.default_rng(1)

    def random_chain():
        return UniformT3(jnp.asarray(gen.standard_normal((d, n, N))), jnp.asarray(gen.standard_normal((d, r, n, r))))

    start = random_chain()
    start = UniformT3(start.tucker_supercore / np.sqrt(N), start.tt_supercore)
    m, u = None, None
    step_name = 'jit(step_today)' if today else 'jit(step)'
    print('\n%s' % title)
    print('%-5s %-34s %9s %8s %8s %11s' % ('level', 'ranks (Tucker) (TT)', 'compiles', 'of step', 'wall s', 'final loss'))
    total_compiles, total_time = 0, 0.0
    for level, (tucker, tt) in enumerate(schedule):
        counter.names.clear()
        t0 = time.perf_counter()
        new_m = Masks.prefix(SHAPE, tucker, tt, n, r)
        if m is None:
            u = start.masked(new_m)
        else:                                                   # keep the tensor; fill the newly marked slots
            u = u.masked(m)
            noise = random_chain().masked(new_m)
            seen = noise.masked(m)
            u = UniformT3(u.tucker_supercore + 1e-3 * (noise.tucker_supercore - seen.tucker_supercore),
                          u.tt_supercore + 1e-3 * (noise.tt_supercore - seen.tt_supercore))
        m = new_m
        if today:
            x = ut3.UniformTuckerTensorTrain(u.tucker_supercore, u.tt_supercore, SHAPE,
                                             ut3.UT3Masks(m.tucker_edge_mask, m.tt_edge_mask))
            state = opt.init(x)
            for _ in range(STEPS):
                x, state, value = step_today(x, state)
            u = UniformT3(x.tucker_supercore, x.tt_supercore)
        else:
            state = opt.init(u)
            for _ in range(STEPS):
                u, state, value = step(u, state, m)
        value = float(value)
        wall = time.perf_counter() - t0
        total_compiles += len(counter.names)
        total_time += wall
        print('%-5d %-34s %9d %8d %8.2f %11.3e' % (level + 1, '%s %s' % (tucker, tt), len(counter.names),
                                                  counter.names.count(step_name), wall, value))
    print('total: %d compilations, %.1f s' % (total_compiles, total_time))


print('relative scale: mean(b**2) = %.3e' % float(jnp.mean(b ** 2)))
run('NEW: masks as an argument. Schedule (a), all ranks 1..5', SCHEDULE_A, today=False)
run('NEW: masks as an argument. Schedule (b), one edge at a time (the same step function, already compiled)',
    SCHEDULE_B, today=False)
run('TODAY: masks static inside UniformTuckerTensorTrain. Schedule (a)', SCHEDULE_A, today=True)
