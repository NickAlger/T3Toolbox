"""The 'standalone chain' reading, tried on the library as it is.

A uniform chain read on its own is emulated with today's classes by giving it FULL masks: every slot real, shape (N,)*d.
P(u, m) = apply_masks. The questions:
  1. For multilinear operations, is  op_padded(u, m) == op_chain(P(u, m)) ?           (norm, inner, apply, to_dense)
  2. Where is it NOT so?                                                                (orthogonalization)
  3. Is the sum of two chains a chain?                                                  (+ against direct_sum)
  4. At a clean chain, where is the gradient of a chain function nonzero in the padding?

Run: PYTHONPATH=<repo root> <env python> e5_standalone_chain.py
"""
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.uniform_tucker_tensor_train import UniformTuckerTensorTrain as UT3, UT3Masks, PackedVectors

rng = np.random.default_rng(0)
d, N, n, r = 4, 7, 5, 6
shape = (7, 5, 6, 7)
tkm = np.arange(n) < np.array([3, 2, 4, 3])[:, None]
ttm = np.arange(r) < np.array([1, 3, 4, 2, 1])[:, None]
full = lambda: UT3Masks(np.ones((d, n), bool), np.ones((d + 1, r), bool))

def padded(seed):                                       # junk everywhere outside the masks
    g = np.random.default_rng(seed)
    return UT3(g.standard_normal((d, n, N)), g.standard_normal((d, r, n, r)), shape, UT3Masks(tkm, ttm))

def chain(x):                                           # the same arrays read as a T3 in their own right
    return UT3(x.tucker_supercore, x.tt_supercore, (N,) * d, full())

x, y = padded(1), padded(2)
cx, cy = chain(x.apply_masks()), chain(y.apply_masks())      # P(u, m), then read as a chain
ww = [rng.standard_normal((3, Ni)) for Ni in shape]
pw = PackedVectors.pack(ww, N=N)
pw_chain = PackedVectors(pw.array, (N,) * d)

print('1. multilinear operations: padded op against chain op after masking')
print('   norm     %.1e' % abs(x.norm() - cx.norm()))
print('   inner    %.1e' % abs(x.inner(y) - cx.inner(cy)))
print('   apply    %.1e' % np.abs(x.apply(pw) - cx.apply(pw_chain)).max())
box = cx.to_dense()
corner = box[tuple(slice(0, Ni) for Ni in shape)]
print('   to_dense %.1e in the corner block; outside it the box holds %.1e' % (np.abs(x.to_dense() - corner).max(),
                                                                          np.abs(box).sum() - np.abs(corner).sum()))
print('   without masking first: norm differs by %.1e' % abs(x.norm() - chain(x).norm()))

print('2. orthogonalization is not of that form')
lo, lc = x.left_orthogonalize_tt_cores(), cx.left_orthogonalize_tt_cores()
G = lambda z, i: np.einsum('aib,aic->bc', z.apply_masks().tt_supercore[i], z.apply_masks().tt_supercore[i])
print('   padded: Gram of core 0 has %d ones on its diagonal (the bond has %d real slots)' % (round(np.trace(G(lo, 0))), ttm[1].sum()))
print('   chain : Gram of core 0 has %d ones on its diagonal (all %d slots, whatever the masks said)' % (round(np.trace(G(lc, 0))), r))
print('   both represent the same tensor: %.1e' % np.abs(lo.to_dense() - lc.to_dense()[tuple(slice(0, Ni) for Ni in shape)]).max())

print('3. the sum of two chains')
s, ds = cx + cy, cx.direct_sum(cy)
print('   x + y         : widths n=%d r=%d; real slots of its left leg: %s' % (s.n, s.r, s.masks.tt_edge_mask[0].astype(int).tolist()))
print('   x.direct_sum(y): widths n=%d r=%d; real slots of its left leg: %s' % (ds.n, ds.r, ds.masks.tt_edge_mask[0].astype(int).tolist()))
print('   closed with ones they are the same tensor: %.1e' % np.abs(s.to_dense() - ds.to_dense()).max())
a = rng.standard_normal(r)
print('   in an environment a they differ: x+y takes a of length %d, direct_sum of length %d'
      % (s.masks.tt_edge_mask[0].sum(), ds.masks.tt_edge_mask[0].sum()))

print('4. gradient of a chain function at a clean chain, by slot')
target = jnp.asarray(rng.standard_normal(3))
def loss(tk, tt):
    u = UT3(tk, tt, (N,) * d, full())
    return jnp.sum((u.apply(PackedVectors(jnp.asarray(pw.array), (N,) * d)) - target) ** 2)
gtk, gtt = jax.grad(loss, argnums=(0, 1))(jnp.asarray(cx.tucker_supercore), jnp.asarray(cx.tt_supercore))
gtk, gtt = np.asarray(gtk), np.asarray(gtt)
shape_mask = np.arange(N) < np.array(shape)[:, None]
real_tk = tkm[:, :, None] & shape_mask[:, None, :]
real_tt = ttm[:-1][:, :, None, None] & tkm[:, None, :, None] & ttm[1:][:, None, None, :]
print('   Tucker cores: |grad| on real slots %.2e, on padding %.2e' % (np.abs(gtk[real_tk]).max(), np.abs(gtk[~real_tk]).max()))
for i in range(d):
    pad = ~real_tt[i]
    leg = np.zeros_like(pad)
    if i == 0:
        leg |= (~ttm[0])[:, None, None] & tkm[0][None, :, None] & ttm[1][None, None, :]
    if i == d - 1:
        leg |= ttm[d - 1][:, None, None] & tkm[d - 1][None, :, None] & (~ttm[d])[None, None, :]
    print('   TT core %d: real %.2e | padding on a boundary leg %.2e | other padding %.2e'
          % (i, np.abs(gtt[i][real_tt[i]]).max(), np.abs(gtt[i][leg]).max() if leg.any() else 0.0, np.abs(gtt[i][pad & ~leg]).max()))
