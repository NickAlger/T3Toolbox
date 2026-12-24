"""Scout script (read-only): the size of the traced program of one engine call (f, g), ragged vs uniform, by d and order.
Hardware-independent: counts jaxpr equations (scan bodies counted once, recursively) and einsum-like primitives."""
import time, collections
import numpy as np
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.algebra.ufv_conversions as ufvc

def count(jaxpr, c):
    for eqn in jaxpr.eqns:
        c[eqn.primitive.name] += 1
        for v in eqn.params.values():
            for sub in (v if isinstance(v, (tuple, list)) else (v,)):
                inner = getattr(sub, 'jaxpr', sub)
                if hasattr(inner, 'eqns'):
                    count(inner, c)
    return c

def case(d, order, W=5):
    rng = np.random.default_rng(0)
    N, nD, nU = (6,) * d, (3,) * d, (3,) * d
    rL = (1,) + (3,) * (d - 1) + (1,); rR = rL
    F = tuple(n + 1 for n in order); F_in = tuple(min(2, f) for f in F)
    r = lambda *s: rng.standard_normal(s)
    D = [r(nD[i], N[i]) for i in range(d)]
    U = [r(rL[i], nU[i], rR[i + 1]) for i in range(d)]
    L = [r(rL[i], nD[i], rL[i + 1]) for i in range(d)]
    R = [r(rR[i], nD[i], rR[i + 1]) for i in range(d)]
    frame = (D, U, L, R)
    cen = ([r(nU[i], N[i]) for i in range(d)], [r(rL[i], nD[i], rR[i + 1]) for i in range(d)])
    p = ([r(nU[i], N[i]) for i in range(d)], [r(rL[i], nD[i], rR[i + 1]) for i in range(d)])
    ww = [r(*F_in, W, N[i]) for i in range(d)]
    y = [r(*F, W, N[i]) for i in range(d)]
    out = {}
    for want, coords in ((('f', 'g'), False), (('JtJp',), True)):
        fr = lambda frame, ww, y, cen, p: sv.sampling_variables('probe', frame, ww, want, order=order, y=y, centers=cen,
                                                                coordinates=p if coords else None)
        t = time.perf_counter()
        jp = jax.make_jaxpr(fr)(frame, ww, y, cen, p)
        c = count(jp.jaxpr, collections.Counter())
        out['ragged', want] = (sum(c.values()), c['dot_general'], c['scan'], time.perf_counter() - t)
        uframe = ufvc.t3frame_to_ut3frame(frame)
        Nw = sv.frame_padded_width(uframe)
        widths = dict(N=Nw, nD=uframe[0].shape[-2], nU=uframe[1].shape[-2], rL=uframe[2].shape[-1], rR=uframe[3].shape[-1])
        uww, uy = packing.pack_vectors(ww, N=Nw, len_P=len(order)), packing.pack_vectors(y, N=Nw)
        ucen = ufvc.t3coordinates_to_ut3coordinates(cen, **widths); up = ufvc.t3coordinates_to_ut3coordinates(p, **widths)
        fu = lambda fr4, ww, y, cen, p: sv.sampling_variables('probe', tuple(fr4) + tuple(uframe[4:]), ww, want, order=order, y=y,
                                                              centers=cen, coordinates=p if coords else None)
        t = time.perf_counter()
        jp = jax.make_jaxpr(fu)(tuple(uframe[:4]), uww, uy, ucen, up)
        c = count(jp.jaxpr, collections.Counter())
        out['uniform', want] = (sum(c.values()), c['dot_general'], c['scan'], time.perf_counter() - t)
    return out

print('columns: total jaxpr equations (scan bodies once) / dot_general count / scan count / trace seconds')
for d in (3, 6, 12):
    for order in ((), (2,), (4,), (1, 1)):
        if d == 12 and order in ((4,), (1, 1)):
            continue
        res = case(d, order)
        print('d=%-2d order=%-6s ' % (d, order) + '  '.join('%s %s: %d/%d/%d/%.1fs' % (k[0], '+'.join(k[1]), *v) for k, v in res.items()))
