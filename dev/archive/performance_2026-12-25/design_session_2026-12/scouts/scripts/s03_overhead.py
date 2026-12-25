"""Scout script (read-only): where the per-call Python time goes at tiny sizes (array work ~ 0)."""
import sys, time, cProfile, pstats, io
import numpy as np
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.algebra.ufv_conversions as ufvc

rng = np.random.default_rng(0)
d, N, nD, nU, rL, rR = 4, (4, 5, 6, 5), (2, 3, 2, 2), (3, 2, 3, 2), (1, 2, 3, 2, 1), (1, 3, 2, 2, 1)
C, W, K, order = (), (3,), (), ()
r = lambda *s: rng.standard_normal(s)
D = [r(*C, nD[i], N[i]) for i in range(d)]
U = [r(*C, rL[i], nU[i], rR[i + 1]) for i in range(d)]
L = [r(*C, rL[i], nD[i], rL[i + 1]) for i in range(d)]
R = [r(*C, rR[i], nD[i], rR[i + 1]) for i in range(d)]
frame = (D, U, L, R)
cen = ([r(*C, nU[i], N[i]) for i in range(d)], [r(*C, rL[i], nD[i], rR[i + 1]) for i in range(d)])
p = ([r(*K, *C, nU[i], N[i]) for i in range(d)], [r(*K, *C, rL[i], nD[i], rR[i + 1]) for i in range(d)])
ww = [r(*W, N[i]) for i in range(d)]
y = [r(*W, *C, N[i]) for i in range(d)]
mode = sys.argv[1] if len(sys.argv) > 1 else 'numpy_ragged'
if 'uniform' in mode:
    uframe = ufvc.t3frame_to_ut3frame(frame)
    Nw = sv.frame_padded_width(uframe)
    widths = dict(N=Nw, nD=uframe[0].shape[-2], nU=uframe[1].shape[-2], rL=uframe[2].shape[-1], rR=uframe[3].shape[-1])
    ww, y = packing.pack_vectors(ww, N=Nw), packing.pack_vectors(y, N=Nw)
    cen = ufvc.t3coordinates_to_ut3coordinates(cen, **widths); p = ufvc.t3coordinates_to_ut3coordinates(p, **widths)
    frame = uframe
if 'jax' in mode:
    import jax; jax.config.update('jax_enable_x64', True); import jax.numpy as jnp
    J = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    frame = (tuple(J(a) for a in frame[:4]) + tuple(frame[4:])) if 'uniform' in mode else J(frame)
    ww, y, cen, p = J(ww), J(y), J(cen), J(p)

def fg():
    return sv.sampling_variables('probe', frame, ww, ('f', 'g', 'xi', 'mu', 'nu', 'eta', 'r'), order=order, y=y, centers=cen)
f, g, xi, mu, nu, eta, rr = fg()
held = sv.HeldVariables(xi=xi, mu=mu, nu=nu, eta=eta, r=rr)
def gn():
    return sv.sampling_variables('probe', frame, ww, ('JtJp',), order=order, y=y, centers=cen, coordinates=p, held=held)
gn(); fg(); gn()
for name, fn in (('f,g (+hold list)', fg), ('GN product JtJp (held)', gn)):
    n = 30
    t = time.perf_counter()
    for _ in range(n): fn()
    per = (time.perf_counter() - t) / n
    pr = cProfile.Profile(); pr.enable()
    for _ in range(n): fn()
    pr.disable()
    st = pstats.Stats(pr)
    tot = {}
    for (fname, line, func), (cc, nc, tt, ct, callers) in st.stats.items():
        tot[func] = tot.get(func, 0) + ct
    keys = ('sampling_variables', '_closure_facts', '_parse_arguments', 'match_types', '_match', '_run', 'jet_contract', 'contract',
            'einsum', '_checked_subscripts', '_check_jet_sizes', '_masked', '_mask_variable', '_cast', '_check_held', 'scan',
            '_families', '_read_setting', 'tree_contains_jax', 'get_backend', 'asarray')
    print('\n[%s] %s: %.2f ms per call; profile cumulative ms per call (profiler-inflated):' % (mode, name, per * 1e3))
    print('   ' + ', '.join('%s=%.2f' % (k, tot[k] / n * 1e3) for k in keys if k in tot))
    if 'jax' in mode and 'uniform' in mode:
        import jax
        jf = jax.jit(lambda fr4, ww, y, cen: sv.sampling_variables('probe', fr4 + tuple(frame[4:]), ww, ('f', 'g'), order=order, y=y, centers=cen))
        jf(tuple(frame[:4]), ww, y, cen)
        t = time.perf_counter()
        for _ in range(200): jax.block_until_ready(jf(tuple(frame[:4]), ww, y, cen))
        print('   whole call under jax.jit: %.3f ms per call' % ((time.perf_counter() - t) / 200 * 1e3))
print('match_types cache size', len(__import__('t3toolbox.backend.base.type_patterns', fromlist=['x'])._CACHE))
