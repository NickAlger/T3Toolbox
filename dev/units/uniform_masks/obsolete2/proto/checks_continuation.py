"""Checks of continuation.py against the library's ragged layer and dense tensors.

Run: PYTHONPATH=<repo root> <env python> checks_continuation.py
"""
import time

import numpy as np
import jax
import jax.numpy as jnp

from uniform import UniformT3, Masks
import functions as fn
import continuation as C

T0 = time.perf_counter()
SHAPE, d, N, n, r = (9, 7, 8, 9), 4, 9, 6, 6
failures = []


def check(name, case, value, tol):
    print('  %-52s %-14s %9.1e' % (name, case, value))
    if not value <= tol:
        failures.append('%s [%s]: %.1e' % (name, case, value))


def masks(tucker, tt, slots=None):
    """Prefix masks; slots = {TT edge: indices} or {('n', mode): indices} overrides an edge with a gappy one."""
    m = Masks.prefix(SHAPE, tucker, tt, n, r)
    for key, idx in (slots or {}).items():
        mask = m.tucker_edge_mask[key[1]] if isinstance(key, tuple) else m.tt_edge_mask[key]
        mask[:] = False
        mask[list(idx)] = True
    return m


CASES = {
    'plain':       masks((3, 3, 3, 3), (1, 3, 3, 3, 1)),
    'uneven':      masks((2, 4, 3, 4), (1, 2, 5, 4, 1)),
    'rank 1':      masks((1, 1, 1, 1), (1, 1, 1, 1, 1)),
    'non-minimal': masks((5, 2, 5, 3), (1, 2, 6, 2, 1)),
    'full':        masks((6, 6, 6, 6), (1, 6, 6, 6, 1)),
    'gappy':       masks((3, 3, 2, 3), (1, 3, 3, 3, 1), {0: [2], 4: [4], 2: [1, 3, 5], ('n', 1): [0, 2, 5]}),
    'wide legs':   masks((3, 3, 3, 3), (2, 3, 4, 3, 3)),
}


def chain(seed, decay=0.5, case=None):
    """Arrays at the widths, junk everywhere, slot j of the Tucker edges damped by decay**j (spread spectra)."""
    gen = np.random.default_rng(seed)
    tk = gen.standard_normal((d, n, N)) * decay ** (np.arange(n) * gen.uniform(0.2, 2.0, (d, 1)))[:, :, None]
    return UniformT3(jnp.asarray(tk), jnp.asarray(gen.standard_normal((d, r, n, r)) / np.sqrt(r)))


SETTINGS = {
    'defaults':       {},
    'tau 1, grow 1':  dict(tau=1.0, max_grow=1),
    'tau 3, chunk 2': dict(tau=3.0, n_chunk=2),
    'tau 1, all':     dict(tau=1.0),
    'guard 1: stop':  dict(kappa_guard=1.0),
}

print('a. continuation_ranks against TuckerTensorTrain.continuation_ranks (count of settings that differ)')
stops = 0
for i, (case, m) in enumerate(CASES.items()):
    for seed in (i, i + 10):
        u = chain(seed)
        x = fn.to_t3(u, m)
        differ = []
        for name, kw in SETTINGS.items():
            mine = C.continuation_ranks(u, m, **kw)
            theirs = x.continuation_ranks(**kw)
            stops += theirs == (x.tucker_ranks, x.tt_ranks)
            if mine != theirs:
                differ.append((name, mine, theirs))
        check('continuation_ranks, seed %d' % seed, case, len(differ), 0)
        for item in differ:
            print('      ', item)
check('cases where the library said stop (at least one)', '', 0 if stops else 1, 0)
print('     (the library returned the ranks unchanged %d times)' % stops)

print('\nb. edge_singular_values against the library t3svd (worst relative error; values past the ranks are exact 0)')
for i, (case, m) in enumerate(CASES.items()):
    u = chain(i)
    ss_tucker, ss_tt = (np.asarray(a) for a in C.edge_singular_values(u, m))
    _, lib_tucker, lib_tt = fn.to_t3(u, m).t3svd()
    err, outside = 0.0, 0.0
    for mine, theirs in list(zip(ss_tucker, lib_tucker)) + list(zip(ss_tt, lib_tt)):
        k = len(theirs)
        err = max(err, float(np.max(np.abs(mine[:k] - theirs)) / theirs[0]))
        outside = max(outside, float(np.max(np.abs(mine[k:]), initial=0.0)))
    check('edge_singular_values', case, err, 1e-12)
    check('  zero past the library ranks', case, outside, 0.0)

print('\nc. widened and with_ranks')
for i, (case, m) in enumerate(CASES.items()):
    u = chain(i)
    T = np.asarray(fn.to_dense(u, m, 'open', 'open'))
    um = u.masked(m)
    target_n = [min(int(k) + 2, n) for k in m.tucker_ranks()]
    target_r = [min(int(k) + 2, r) for k in m.tt_ranks()]
    new_m = C.with_ranks(m, target_n, target_r)
    check('with_ranks: tensor kept', case, float(np.max(np.abs(np.asarray(fn.to_dense(um, new_m, 'open', 'open')) - T))), 0.0)
    check('with_ranks: end masks changed', case,
          int(np.sum(new_m.left_end() != m.left_end()) + np.sum(new_m.right_end() != m.right_end())), 0)
    got = list(new_m.tucker_ranks()) + list(new_m.tt_ranks()[1:-1])
    check('with_ranks: counts not the target', case, int(np.sum(np.asarray(got) != target_n + target_r[1:-1])), 0)
    check('with_ranks: old slot lost', case,
          int(np.sum(m.tucker_edge_mask & ~new_m.tucker_edge_mask) + np.sum(m.tt_edge_mask & ~new_m.tt_edge_mask)), 0)
    down = C.with_ranks(m, [1] * d, [1] * (d + 1))
    check('with_ranks: asked lower, changed', case,
          int(np.sum(down.tucker_edge_mask != m.tucker_edge_mask) + np.sum(down.tt_edge_mask != m.tt_edge_mask)), 0)

    w, wm = C.widened(um, n=8, r=10), C.widened_masks(new_m, n=8, r=10)
    Tw = np.asarray(fn.to_dense(w, wm, 'open', 'open'))
    cut = Tw[:r][..., :r]
    check('widened: tensor kept (new leg slots 0)', case,
          max(float(np.max(np.abs(cut - T))), float(np.sum(np.abs(Tw)) - np.sum(np.abs(cut)))) / np.abs(T).max(), 1e-13)
    check('widened then cut = identity', case, int(
        not (np.array_equal(np.asarray(w.tucker_supercore[:, :n]), np.asarray(um.tucker_supercore))
             and np.array_equal(np.asarray(w.tt_supercore[:, :r, :n, :r]), np.asarray(um.tt_supercore))
             and np.array_equal(wm.tucker_edge_mask[:, :n], new_m.tucker_edge_mask)
             and np.array_equal(wm.tt_edge_mask[:, :r], new_m.tt_edge_mask))), 0)

try:
    C.with_ranks(CASES['plain'], [7, 3, 3, 3], [1, 3, 3, 3, 1])
    check('rank above its width raises', 'plain', 1, 0)
except ValueError as e:
    check('rank above its width raises, naming widened', 'plain', int('widened' not in str(e)), 0)

print('\nd. traces over the rank patterns at two widths (one trace per input width is expected)')
traces = {}


def counted(name, f):
    def g(*args):
        traces[name] = traces.get(name, 0) + 1
        return f(*args)
    return jax.jit(g)


spectra_j = counted('edge_singular_values', C.edge_singular_values)
ranks_j = counted('with_ranks', C.with_ranks)
widen_j = counted('widened + widened_masks', lambda u, m: (C.widened(u, n=8, r=8), C.widened_masks(m, n=8, r=8)))
for width in (0, 1):
    for i, (case, m) in enumerate(CASES.items()):
        u = chain(i)
        if width:
            u, m = widen_j(u, m)
        widen_j(u, m)                                  # an input width of its own at each pass
        a, b = spectra_j(u, m)
        a2, b2 = C.edge_singular_values(u, m)
        jm = ranks_j(m, jnp.asarray([4] * d), jnp.asarray([1, 4, 4, 4, 1]))
        hm = C.with_ranks(Masks(m.shape, np.asarray(m.tucker_edge_mask), np.asarray(m.tt_edge_mask)),
                          [4] * d, [1, 4, 4, 4, 1])
        if not (np.allclose(a, a2) and np.allclose(b, b2)
                and np.array_equal(jm.tucker_edge_mask, hm.tucker_edge_mask)
                and np.array_equal(jm.tt_edge_mask, hm.tt_edge_mask)):
            failures.append('d: traced and concrete differ [%s]' % case)
for name, want in (('edge_singular_values', 2), ('with_ranks', 2), ('widened + widened_masks', 2)):
    check('traces of %s' % name, '', abs(traces[name] - want), 0)
    print('     %s: %d traces over %d rank patterns at each of 2 widths' % (name, traces[name], len(CASES)))

print('\nwall time %.0f s' % (time.perf_counter() - T0))
print('\nALL CHECKS PASSED' if not failures else '\nFAILURES:\n' + '\n'.join(failures))
