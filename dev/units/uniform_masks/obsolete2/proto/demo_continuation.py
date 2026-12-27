"""A whole rank continuation on the uniform layer, driven by the condition numbers of the edges, at widths 4 and then 8,
and the same continuation on the ragged layer. A 12^4 Hilbert tensor from 600 applies (experiments/e4).

Run: PYTHONPATH=<repo root> <env python> demo_continuation.py
"""
import inspect
import logging
import textwrap
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_log_compiles', True)

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.ranks as ranks

from uniform import UniformT3, Masks
import functions as fn
import frames as F
from continuation import continuation_ranks, cut_spectra, widened, widened_masks, with_ranks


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

# ------------------------------------------------------------------------------------------------ the problem
SHAPE, d, N, W = (12, 12, 12, 12), 4, 12, 600
STEPS, HALVINGS, ARMIJO = 40, 30, 1e-4
MAX_LEVELS, RUNG, TOP_RANK = 14, 4, 6

rng = np.random.default_rng(0)
grids = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing='ij')
A = 1.0 / (1.0 + sum(grids))
vectors = [rng.standard_normal((W, s)) for s in SHAPE]
vectors = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in vectors]
b_np = np.einsum('ijkl,wi,wj,wk,wl->w', A, *vectors)
b, ww = jnp.asarray(b_np), jnp.asarray(np.stack(vectors))


def relative_error(T):
    return float(np.linalg.norm(np.asarray(T) - A) / np.linalg.norm(A))


def ints(a):
    return ''.join(str(int(x)) for x in a)


def chosen_edges(old_n, old_r, new_n, new_r):
    names = ['n%d' % i for i, (p, q) in enumerate(zip(old_n, new_n)) if p != q]
    names += ['r%d' % i for i, (p, q) in enumerate(zip(old_r, new_r)) if p != q]
    return ','.join(names) if 0 < len(names) <= 2 else ('none' if not names else '%d edges' % len(names))


def kappas(ss_tucker, ss_tt):
    k_n, k_r = ranks.edge_condition_numbers(ss_tucker, ss_tt)
    return '%s | %s' % (' '.join('%7.1e' % k for k in k_n), ' '.join('%7.1e' % k for k in k_r[1:-1]))


# ------------------------------------------------------------------------------------------------ the fit
@jax.jit
def step(u, m, alpha0):
    """demo_riemannian.py's descent step, at the widths of u: Armijo from alpha0."""
    frame, centers, fm = F.frame_at(u, m)
    g, f = F.riemannian_gradient(frame, centers, fm, ww, b)
    gg = F.inner(g, g, fm)

    def trial(alpha):
        u_new, m_new = F.retract(frame, centers, tuple(-alpha * c for c in g), fm, u.n, u.r)
        return u_new, m_new, 0.5 * jnp.sum((u_new.masked(m_new).apply(ww) - b) ** 2)

    def too_long(carry):
        k, alpha, (_, _, f_new) = carry
        return (k < HALVINGS) & ~(f_new <= f - ARMIJO * alpha * gg)

    def halve(carry):
        k, alpha, _ = carry
        return k + 1, alpha / 2, trial(alpha / 2)

    _, alpha, (u_new, m_new, f_new) = jax.lax.while_loop(too_long, halve, (0, alpha0, trial(alpha0)))
    return u_new, m_new, f_new, alpha


state = {'alpha': 1.0, 'f': None}


def fit(u, m):
    for _ in range(STEPS):
        u, m, f, alpha = step(u, m, 2 * state['alpha'])
        state['alpha'], state['f'] = float(alpha), float(f)
    return u, m


# ------------------------------------------------------------------------------------------------ the loop a user writes
def continuation(u, m, fit, report, rule):
    for level in range(MAX_LEVELS):
        asked = m
        u, m = fit(u, m)
        tucker, tt = continuation_ranks(u, m, **rule)                 # the library's rule on the edge spectra
        report(level, asked, u, m, tucker, tt)
        u = u.masked(m)                                               # outside m is junk; zero it before m grows
        width = RUNG * int(np.ceil(max(*tucker, *tt) / RUNG))         # the ladder: 4, 8, ...
        if width > u.n:
            u, m = widened(u, n=width, r=width), widened_masks(m, n=width, r=width)
        new_m = with_ranks(m, tucker, tt)
        if np.array_equal(new_m.tucker_ranks(), m.tucker_ranks()) and np.array_equal(new_m.tt_ranks(), m.tt_ranks()):
            break                                                     # nothing to grow
        if u.n == 8 and min(*m.tucker_ranks(), *m.tt_ranks()[1:-1]) >= TOP_RANK:
            break
        m = new_m
    return u, m


clock = {'t': 0.0, 'total_compiles': 0, 'total_time': 0.0, 'x': None}
HEADER = ('%-3s %-12s %-6s %-8s %-6s %5s %7s %6s %10s %9s   %s'
          % ('lvl', 'n / r', 'widths', 'chosen', '', 'comp', 'of step', 'wall s', 'f end', 'rel err',
             'condition numbers: Tucker n0..n3 | TT r1..r3'))


def print_row(level, asked_n, asked_r, now_n, now_r, width, chosen, compiles, of_step, wall, f, err, kappa):
    lowered = '' if (ints(asked_n), ints(asked_r)) == (ints(now_n), ints(now_r)) else 'LOWER'
    print('%-3d %-12s %-6s %-8s %-6s %5d %7d %6.2f %10.3e %9.3e   %s'
          % (level + 1, '%s/%s' % (ints(now_n), ints(now_r[1:-1])), width, chosen, lowered, compiles, of_step, wall, f,
             err, kappa), flush=True)
    clock['total_compiles'] += compiles
    clock['total_time'] += wall


def report(level, asked, u, m, tucker, tt):
    wall, names = time.perf_counter() - clock['t'], list(counter.names)
    now_n, now_r = m.tucker_ranks(), m.tt_ranks()
    print_row(level, asked.tucker_ranks(), asked.tt_ranks(), now_n, now_r, '%d' % u.n,
              chosen_edges(now_n, now_r, tucker, tt), len(names), names.count('jit(step)'), wall, state['f'],
              relative_error(fn.to_dense(u, m)), kappas(*cut_spectra(u, m)))
    if names:
        clock['compiled'].append((level + 1, ', '.join(names)))
    counter.names.clear()                                             # the report's own programs are not counted
    clock['t'] = time.perf_counter()


def start():
    gen = np.random.default_rng(1)
    u = UniformT3(jnp.asarray(gen.standard_normal((d, RUNG, N)) / np.sqrt(N)),
                  jnp.asarray(gen.standard_normal((d, RUNG, RUNG, RUNG)) / np.sqrt(RUNG)))
    m = Masks.prefix(SHAPE, (1,) * d, (1,) * (d + 1), RUNG, RUNG)
    return u.masked(m), m


def run_uniform(rule):
    print('\nUNIFORM (prototype), masks traced, rule %s; %d descent steps per level' % (rule, STEPS))
    print(HEADER)
    state['alpha'] = 1.0
    clock.update(total_compiles=0, total_time=0.0, compiled=[])
    u0, m0 = start()
    counter.names.clear()
    clock['t'] = time.perf_counter()
    u, m = continuation(u0, m0, fit, report, rule)
    print('total: %d compilations, %.1f s' % (clock['total_compiles'], clock['total_time']))
    for item in clock['compiled']:
        print('  compiled at level %d: %s' % item)


# ------------------------------------------------------------------------------------------------ the ragged layer
def ragged_step(x, alpha0, vv, data, under_jit):
    """The same step, written with the library's frontend."""
    p = t3m.MANIFOLD.base_point(x)
    g = t3m.MANIFOLD.riesz(p.frame.apply_transpose(vv, x.apply(vv) - data))
    f = 0.5 * ((x.apply(vv) - data) ** 2).sum()
    gg = g.coordinate_dot(g)

    def trial(alpha):
        x_new = t3m.MANIFOLD.retract(p, -alpha * g)
        return x_new.data, 0.5 * ((x_new.apply(vv) - data) ** 2).sum()

    def too_long(carry):
        k, alpha, (_, f_new) = carry
        return (k < HALVINGS) & ~(f_new <= f - ARMIJO * alpha * gg)

    def halve(carry):
        k, alpha, _ = carry
        return k + 1, alpha / 2, trial(alpha / 2)

    carry = (0, alpha0, trial(alpha0))
    if under_jit:
        carry = jax.lax.while_loop(too_long, halve, carry)
    else:
        while too_long(carry):
            carry = halve(carry)
    _, alpha, (new_data, f_new) = carry
    return new_data, f_new, alpha


def run_ragged(under_jit):
    print('\nRAGGED (today\'s library), %s; the same start, rule and %d steps per level'
          % ('frontend step under jax.jit' if under_jit else 'frontend on numpy, no jit', STEPS))
    print(HEADER)
    vv = [jnp.asarray(v) for v in vectors] if under_jit else vectors
    data = b if under_jit else b_np
    if under_jit:
        @jax.jit
        def step_r(cores, alpha0):
            return ragged_step(t3.TuckerTensorTrain(*cores), alpha0, vv, data, True)
    else:
        def step_r(cores, alpha0):
            return ragged_step(t3.TuckerTensorTrain(*cores), alpha0, vv, data, False)

    x = fn.to_t3(*start())
    alpha = 1.0
    clock.update(total_compiles=0, total_time=0.0)
    counter.names.clear()
    t0 = time.perf_counter()
    for level in range(MAX_LEVELS):
        asked = (x.tucker_ranks, x.tt_ranks)
        cores = x.data
        if under_jit:
            cores = jax.tree.map(jnp.asarray, cores)
        for _ in range(STEPS):
            cores, f, alpha_new = step_r(cores, 2 * alpha)
            alpha = float(alpha_new)
        x = t3.TuckerTensorTrain(*jax.tree.map(np.asarray, cores))
        new_n, new_r = x.continuation_ranks(tau=1.0, max_grow=1)
        wall, names = time.perf_counter() - t0, list(counter.names)
        _, ss_n, ss_r = x.t3svd()
        print_row(level, *asked, x.tucker_ranks, x.tt_ranks, 'ranks', chosen_edges(x.tucker_ranks, x.tt_ranks, new_n, new_r),
                  len(names), names.count('jit(step_r)'), wall, float(f), relative_error(x.to_dense()), kappas(ss_n, ss_r))
        counter.names.clear()
        t0 = time.perf_counter()
        if (new_n, new_r) == (x.tucker_ranks, x.tt_ranks):
            break
        if min(*x.tucker_ranks, *x.tt_ranks[1:-1]) >= TOP_RANK:
            break
        x = x.resize(SHAPE, new_n, new_r)
    print('total: %d compilations, %.1f s' % (clock['total_compiles'], clock['total_time']))


print('The loop a user writes (continuation in demo_continuation.py):\n')
print(textwrap.indent(inspect.getsource(continuation), '    '))
print('f = 0.5 sum((x.apply(ww) - b)**2); f at x = 0 is %.3e.' % (0.5 * float(np.sum(b_np ** 2))))
print("Columns: n / r = Tucker ranks / interior TT ranks after the level's fit; chosen = the edge the rule then raises;")
print('LOWER = the fit returned lower ranks than asked; comp = XLA compilations in the level.')
run_uniform(dict(tau=1.0, max_grow=1))
run_ragged(under_jit=False)
run_ragged(under_jit=True)
run_uniform(dict(tau=3.0))                     # max_grow=None: every eligible edge at once; compiled programs reused
