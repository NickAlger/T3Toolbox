"""Scout script (read-only): how one engine call executes on the four modes; shapes; retracing."""
import sys, time, collections
import numpy as np
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.algebra.ufv_conversions as ufvc

counts = collections.Counter()
def counted(mod, name):
    f = getattr(mod, name)
    def g(*a, **k):
        counts[name] += 1
        return f(*a, **k)
    setattr(mod, name, g)
for name in ('ragged_map', 'ragged_scan', 'numpy_map', 'numpy_scan', 'jax_map', 'jax_scan'):
    counted(common, name)
counted(contractions, 'jet_contract')
counted(contractions, 'contract')

rng = np.random.default_rng(0)
d, N, nD, nU, rL, rR = 3, (4, 5, 6), (2, 3, 2), (3, 2, 3), (1, 2, 3, 1), (1, 3, 2, 1)
C, W, K, order, F_in = (2,), (3, 2), (2,), (2,), (2,)
F = tuple(n + 1 for n in order)
r = lambda *s: rng.standard_normal(s)
D = [r(*C, nD[i], N[i]) for i in range(d)]
U = [r(*C, rL[i], nU[i], rR[i + 1]) for i in range(d)]
L = [r(*C, rL[i], nD[i], rL[i + 1]) for i in range(d)]
R = [r(*C, rR[i], nD[i], rR[i + 1]) for i in range(d)]
frame = (D, U, L, R)
Vc = [r(*C, nU[i], N[i]) for i in range(d)]
Hc = [r(*C, rL[i], nD[i], rR[i + 1]) for i in range(d)]
V = [r(*K, *C, nU[i], N[i]) for i in range(d)]
H = [r(*K, *C, rL[i], nD[i], rR[i + 1]) for i in range(d)]
rG = rL[:-1] + rR[-1:]
D_dot = [r(*K, *C, nD[i], N[i]) for i in range(d)]
G_dot = [r(*K, *C, rG[i], nD[i], rG[i + 1]) for i in range(d)]
ww = [r(*F_in, *W, N[i]) for i in range(d)]
y = [r(*F, *W, *C, N[i]) for i in range(d)]

def shp(v):
    if isinstance(v, (tuple, list)):
        return '(' + ', '.join(shp(a) for a in v) + ')'
    return str(tuple(np.shape(v)))

want1 = ('xi', 'mu', 'nu', 'nu_L', 'eta', 'eta_D', 'z', 'r', 'f', 'r_block_norm_sq', 'y_norm_sq', 'w_tilde', 'xi_tilde',
         'mu_tilde', 'nu_tilde', 'eta_tilde', 'V_tilde', 'H_tilde', 'g', 'xi_U_dot', 'mu_R_dot', 'nu_L_dot', 'eta_D_dot',
         'Jp', 'Jp_norm_sq', 'JtJp_seed', 'JtJp')
want2 = ('xi_dot', 'mu_dot', 'nu_L_dot', 'eta_D_dot', 'xi_tilde_dot', 'mu_tilde_dot', 'nu_L_tilde_dot', 'eta_D_tilde_dot',
         'V_tilde_dot', 'H_tilde_dot', 'Kp')

def run(label, frame, ww, y, centers, coords, cdirs, show=True):
    counts.clear()
    t = time.perf_counter()
    out1 = sv.sampling_variables('probe', frame, ww, want1, order=order, y=y, centers=centers, coordinates=coords)
    t1 = time.perf_counter() - t
    c1 = dict(counts); counts.clear()
    t = time.perf_counter()
    out1b = sv.sampling_variables('probe', frame, ww, want1, order=order, y=y, centers=centers, coordinates=coords)
    t1b = time.perf_counter() - t
    c1b = dict(counts); counts.clear()
    out2 = sv.sampling_variables('probe', frame, ww, want2, order=order, y=y, centers=centers, core_directions=cdirs)
    print('\n#### %s' % label)
    print('first call  %.3fs counts %s' % (t1, c1))
    print('second call %.3fs counts %s' % (t1b, c1b))
    if show:
        for n, v in list(zip(want1, out1)) + list(zip(want2, out2)):
            print('   %-18s %s  %s' % (n, type(v[0] if isinstance(v, tuple) else v).__module__.split('.')[0], shp(v)))
    return out1

mode = sys.argv[1] if len(sys.argv) > 1 else 'numpy'
if mode == 'numpy':
    o_r = run('ragged numpy', frame, ww, y, (Vc, Hc), (V, H), (D_dot, G_dot))
    uframe = ufvc.t3frame_to_ut3frame(frame)
    Nw = sv.frame_padded_width(uframe)
    print('uniform padded widths: D', uframe[0].shape, 'U', uframe[1].shape, 'L', uframe[2].shape, 'R', uframe[3].shape)
    uww = packing.pack_vectors(ww, N=Nw, len_P=len(order)); uy = packing.pack_vectors(y, N=Nw)
    widths = dict(N=Nw, nD=uframe[0].shape[-2], nU=uframe[1].shape[-2], rL=uframe[2].shape[-1], rR=uframe[3].shape[-1])
    ucen = ufvc.t3coordinates_to_ut3coordinates((Vc, Hc), **widths)
    ucoord = ufvc.t3coordinates_to_ut3coordinates((V, H), **widths)
    import t3toolbox.backend.algebra.ut3_conversions as ut3c
    try:
        ucd = ut3c.t3_to_ut3((D_dot, G_dot), N=Nw, n=widths['nD'], r=max(widths['rL'], widths['rR']))[:2]
    except Exception as e:
        print('t3_to_ut3 for core_directions failed:', repr(e)[:200]); ucd = None
    if ucd is not None:
        o_u = run('uniform numpy', uframe, uww, uy, ucen, ucoord, ucd)
else:
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    J = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    if mode == 'jax_ragged':
        run('ragged jax (eager)', J(frame), J(ww), J(y), J((Vc, Hc)), J((V, H)), J((D_dot, G_dot)), show=False)
    else:
        uframe = ufvc.t3frame_to_ut3frame(frame)
        Nw = sv.frame_padded_width(uframe)
        uww = packing.pack_vectors(ww, N=Nw, len_P=len(order)); uy = packing.pack_vectors(y, N=Nw)
        widths = dict(N=Nw, nD=uframe[0].shape[-2], nU=uframe[1].shape[-2], rL=uframe[2].shape[-1], rR=uframe[3].shape[-1])
        ucen = ufvc.t3coordinates_to_ut3coordinates((Vc, Hc), **widths)
        ucoord = ufvc.t3coordinates_to_ut3coordinates((V, H), **widths)
        import t3toolbox.backend.algebra.ut3_conversions as ut3c
        ucd = ut3c.t3_to_ut3((D_dot, G_dot), N=Nw, n=widths['nD'], r=max(widths['rL'], widths['rR']))[:2]
        jframe = tuple(jnp.asarray(a) for a in uframe[:4]) + tuple(uframe[4:])
        run('uniform jax (eager)', jframe, jnp.asarray(uww), jnp.asarray(uy), J(ucen), J(ucoord), J(ucd), show=False)
        print('site body cache', sv._site_body.cache_info(), 'sweep body cache', sv._sweep_body.cache_info())
        print('jet scan body cache', contractions._jet_scan_body.cache_info())
