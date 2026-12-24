"""Scout script (read-only): eager uniform jax -- do the compiled scan bodies get re-traced when only the masks
(ranks at fixed padded widths) change, or when W changes? Counts jet_contract calls (a trace calls it; a cache hit does not)."""
import collections, time
import numpy as np
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.algebra.ufv_conversions as ufvc

n_calls = [0]
orig = contractions.jet_contract
def spy(*a, **k):
    n_calls[0] += 1
    return orig(*a, **k)
contractions.jet_contract = spy

def make(rL, rR, W, pad):
    rng = np.random.default_rng(0)
    d, N, nD, nU = 4, (5, 6, 5, 6), (2, 3, 2, 2), (3, 2, 3, 2)
    r = lambda *s: rng.standard_normal(s)
    frame = ([r(nD[i], N[i]) for i in range(d)], [r(rL[i], nU[i], rR[i + 1]) for i in range(d)],
             [r(rL[i], nD[i], rL[i + 1]) for i in range(d)], [r(rR[i], nD[i], rR[i + 1]) for i in range(d)])
    cen = ([r(nU[i], N[i]) for i in range(d)], [r(rL[i], nD[i], rR[i + 1]) for i in range(d)])
    ww = [r(W, N[i]) for i in range(d)]; y = [r(W, N[i]) for i in range(d)]
    uframe = ufvc.t3frame_to_ut3frame(frame, **pad)
    ww, y = packing.pack_vectors(ww, N=pad['N']), packing.pack_vectors(y, N=pad['N'])
    cen = ufvc.t3coordinates_to_ut3coordinates(cen, **pad)
    J = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    return tuple(J(a) for a in uframe[:4]) + tuple(uframe[4:]), J(ww), J(y), J(cen)

pad = dict(N=6, nD=3, nU=3, rL=4, rR=4)
def call(label, rL, rR, W):
    frame, ww, y, cen = make(rL, rR, W, pad)
    n_calls[0] = 0; t = time.perf_counter()
    out = sv.sampling_variables('probe', frame, ww, ('f', 'g'), y=y, centers=cen)
    jax.block_until_ready(out)
    print('%-52s jet_contract calls (traces) = %3d   %.2fs' % (label, n_calls[0], time.perf_counter() - t))
call('first call, ranks (1,2,3,2,1), W=5', (1, 2, 3, 2, 1), (1, 3, 2, 2, 1), 5)
call('same again', (1, 2, 3, 2, 1), (1, 3, 2, 2, 1), 5)
call('ranks changed (1,3,4,3,1), same padded widths, W=5', (1, 3, 4, 3, 1), (1, 4, 4, 2, 1), 5)
call('W changed to 7', (1, 3, 4, 3, 1), (1, 4, 4, 2, 1), 7)
