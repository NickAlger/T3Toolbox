"""The engine copy under jax: close_ends_first on against off for a fit's queries, through fit_variables (so with masks),
under jax.jit, with samples in chunks and with the sites at once; one compiled program for two rank patterns; and whole
Newton runs with the setting on and off."""
import itertools
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import t3toolbox.backend.algebra.ufv_operations as ufvo
import t3toolbox.backend.algebra.ut3_constructors as ut3c
import t3toolbox.backend.algebra.ut3_conversions as ut3v
import t3toolbox.backend.algebra.ut3_masking as ut3m
import t3toolbox.backend.algebra.ut3_operations as ut3o
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.sampling.ut3_sampling as ut3s

assert 'close_ends_first' in bfit.Plan.__dataclass_fields__, 'this is not the engine copy'
rng = np.random.default_rng(0)
np.random.seed(0)
to_jax = lambda tree: jax.tree_util.tree_map(jax.device_put, tree)


def rel(a, b):
    a, b = (jax.tree_util.tree_leaves(x) for x in (a, b))
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y))) / max(float(np.max(np.abs(np.asarray(y)))), 1e-300)) for x, y in zip(a, b))


shape, width, W = (7, 8, 7, 6, 8), 6, 12
d, N = len(shape), max(shape)
geom = bgeo.UT3ManifoldGeometryOps(shape)
real = (np.arange(N) < np.array(shape)[:, None]).astype(float)
compiled_programs = {}
worst = 0.0
for kind, order in (('apply', ()), ('probe', ()), ('entries', ()), ('probe', (1,))):
    F = tuple(n + 1 for n in order)
    if kind == 'entries':
        batch = bfit.EntriesBatch(np.stack([rng.integers(0, Ni, size=W) for Ni in shape]), rng.standard_normal(W))
    elif kind == 'apply':
        batch = bfit.ApplyBatch(order, rng.standard_normal((d,) + F + (W, N)) * real[:, None, :], rng.standard_normal(F + (W,)))
    else:
        pad = real.reshape((d,) + (1,) * (len(F) + 1) + (N,))
        batch = bfit.ProbeBatch(order, rng.standard_normal((d,) + F + (W, N)) * pad, rng.standard_normal((d,) + F + (W, N)) * pad)
    batch = to_jax(batch)

    def queries(plan, stores, frame_masks, centers, p, theta, batch):
        frame = (*stores, shape, frame_masks)
        (f, g), held = bfit.fit_variables(frame, batch, ('f', 'g'), plan, centers=centers, later=('JtJp', 'Kp'))
        keep = bfit._keeping_nothing(plan)
        (H, K), _ = bfit.fit_variables(frame, batch, ('JtJp', 'Kp'), keep, centers=centers, coordinates=p, core_directions=theta, held=held)
        (q,), _ = bfit.fit_variables(frame, batch, ('Jp_norm_sq',), keep, centers=centers, coordinates=p, held=held)
        return f, g, H, K, q

    program = jax.jit(queries, static_argnums=0)
    for k, (nn, rr) in enumerate((((3, 4, 4, 3, 2), (1, 3, 4, 3, 2, 1)), ((2, 5, 3, 2, 4), (1, 2, 3, 2, 3, 1)))):
        cores, masks = ut3c.ut3_corewise_randn(shape, nn, rr)
        x = (ut3o.ut3_widened((cores[0] / 3, cores[1] / 3), n=width, r=width), ut3m.ut3_widened_masks(masks, n=width, r=width))
        frame, centers = geom.base_point(x)
        p = tuple(rng.standard_normal(c.shape) for c in centers)
        theta = tuple(rng.standard_normal(c.shape) for c in ufvo.ufv_point_cores(frame[:4], centers))
        on_jax = to_jax((frame[:4], frame[5], centers, p, theta))
        off = program(bfit.Plan(close_ends_first=False), *on_jax, batch)
        for label, plan, b in (('on', bfit.Plan(), batch), ('on, sites at once', bfit.Plan(sites_at_once=True), batch),
                               ('on, in chunks', bfit.Plan(chunk_ndim=1), batch.chunked(4))):
            e = rel(program(plan, *on_jax, b), off)
            worst = max(worst, e)
            if e > 1e-10:
                print('   MISMATCH', kind, order, label, 'ranks', k, '%.1e' % e)
    compiled_programs[kind, order] = program._cache_size()
print('fit_variables on jax, the setting on against off (plain, sites at once, in chunks; two rank patterns): largest relative difference %.1e' % worst)
print('compiled programs per kind (4 plans, 2 rank patterns each; 4 if a rank change compiles nothing):', compiled_programs)

# ---- whole Newton runs, numpy: the same run with the setting on and off
shape, nn, rr = (8, 9, 10, 9), (3, 4, 4, 3), (1, 3, 4, 3, 1)
d, N, W = len(shape), max(shape), 300
geom = bgeo.UT3ManifoldGeometryOps(shape)
real = (np.arange(N) < np.array(shape)[:, None]).astype(float)
ww = rng.standard_normal((d, W, N)) * real[:, None, :]
(Bt, Gt), masks = ut3c.ut3_corewise_randn(shape, nn, rr)
target = ut3m.ut3_apply_masks((Bt / 2, Gt / 2), shape, masks)
start = ut3c.ut3_corewise_randn(shape, nn, rr)
x0 = ((start[0][0] / 2, start[0][1] / 2), start[1])
dense = lambda x: ut3v.ut3_to_dense(ut3m.ut3_apply_masks(x[0], shape, x[1]), shape)
for kind, hessian in itertools.product(('apply', 'probe'), ('gauss_newton', 'exact')):
    batch = bfit.ApplyBatch((), ww, ut3s.ut3_apply(target, ww)) if kind == 'apply' else bfit.ProbeBatch((), ww, ut3s.ut3_probe(target, ww))
    xa, sa = bopt.newton_cg(geom, batch, x0, hessian=hessian, max_newton=8, plan=bfit.Plan(close_ends_first=False))
    xb, sb = bopt.newton_cg(geom, batch, x0, hessian=hessian, max_newton=8, plan=bfit.Plan())
    cg = lambda s: [row.get('cg_iters') for row in s['history']]
    print('newton_cg %-6s %-12s CG iterations equal: %s   final losses %.6e / %.6e   tensors differ by %.1e'
          % (kind, hessian, cg(sa) == cg(sb), sa['losses'][-1], sb['losses'][-1], np.linalg.norm(dense(xa) - dense(xb)) / np.linalg.norm(dense(xa))))
