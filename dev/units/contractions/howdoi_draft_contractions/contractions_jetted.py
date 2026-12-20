"""How do I compute grouped and jetted contractions?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/contractions.html
(source: docs/howdoi/contractions.md). GENERATED from that page; edit the page, not this file.
"""

# --- Jetted contractions ---

import numpy as np
from t3toolbox.backend.contractions import GroupLengths, jet_contract

np.random.seed(0)
lens = GroupLengths(P=1, W=1, K=0, C=0)  # one jet variable s, one sample axis
a = np.random.randn(4, 5, 3)             # P = (4,): coefficients of 1, s, s^2, s^3; W = (5,); axis i
b = np.random.randn(4, 5, 3)

ab = jet_contract('PWi,PWi->PW', a, b, lens=lens, order=(3,), over_orders='loop')
by_hand = [sum(np.einsum('wi,wi->w', a[k], b[t - k]) for k in range(t + 1)) for t in range(4)]
print(ab.shape, np.allclose(ab, by_hand))

# --- Read one coefficient ---

top = jet_contract('PWi,PWi->W', a, b, lens=lens, order=(3,), over_orders='loop')
print(top.shape, np.allclose(top, ab[3]))

# --- Jets of different sizes ---

line = np.random.randn(2, 5, 3)          # w + s p: P = (2,)
M = np.random.randn(3, 3)                # a constant
out = jet_contract('PWi,ij,PWj->PW', a, M, line, lens=lens, order=(3,), over_orders='loop')
by_hand = [np.einsum('wi,ij,wj->w', a[t], M, line[0])
           + (np.einsum('wi,ij,wj->w', a[t - 1], M, line[1]) if t > 0 else 0) for t in range(4)]
print(out.shape, np.allclose(out, by_hand))

# --- Truncation is up to you ---

geometric = np.ones((4,))                # 1 + s + s^2 + s^3: 1 / (1 - s) to order 3
lens0 = GroupLengths(P=1, W=0, K=0, C=0) # no sample axes: W is a group of zero axes
square = jet_contract('PW,PW->PW', geometric, geometric, lens=lens0, order=(5,), over_orders='loop')
print(square.tolist())                   # right to order 3, wrong past it

# --- The jet of a T3 along a line ---

import t3toolbox as t3t
from t3toolbox.backend.jets import affine_jet

x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ww = [np.random.randn(4, N) for N in (10, 11, 12)]  # W = (4,)
pp = [np.random.randn(4, N) for N in (10, 11, 12)]


def apply_jet(x, input_jets, order):
    lens = GroupLengths(P=len(order), W=1, K=0, C=0)
    mu = np.ones((1,) * len(order) + (1, 1))         # the constant 1: P, W and the first TT rank
    for B, G, w in zip(*x.data, input_jets):
        xi = jet_contract('PWo,Cio->PWCi', w, B, lens=lens, order=order, over_orders='loop')
        mu = jet_contract('PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=order, over_orders='loop')
    return mu[..., 0]


z = apply_jet(x, affine_jet(ww, pp), (3,))
print(z.shape)                                       # P + W
print(all(np.allclose(sum(z[k] * s**k for k in range(4)),
                      np.einsum('ijk,wi,wj,wk->w', X, *[w + s * p for w, p in zip(ww, pp)]))
          for s in (-1.0, 0.0, 0.5, 2.0)))
print(np.allclose(z, x.apply(affine_jet(ww, pp), order=(3,))))  # the library does the same

import itertools

qq = [np.random.randn(4, N) for N in (10, 11, 12)]
z2 = apply_jet(x, affine_jet(ww, pp, qq), (1, 1))
mixed = sum(np.einsum('ijk,wi,wj,wk->w', X, *[pp[m] if m == i else qq[m] if m == j else ww[m] for m in range(3)])
            for i, j in itertools.permutations(range(3), 2))
print(z2.shape, np.allclose(z2[1, 1], mixed))

# --- No jets ---

z0 = apply_jet(x, ww, ())
print(z0.shape, np.allclose(z0, np.einsum('ijk,wi,wj,wk->w', X, *ww)))

# --- What raises in jet_contract ---

calls = {
    'order=3': lambda: jet_contract('PWi,PWi->PW', a, b, lens=lens, order=3, over_orders='loop'),
    'the group X': lambda: jet_contract('PXi,PXi->PX', a, b, lens=lens, order=(3,), over_orders='loop'),
    'lens as a dict': lambda: jet_contract('PWi,PWi->PW', a, b, lens=dict(P=1, W=1, K=0, C=0),
                                           order=(3,), over_orders='loop'),
    'no P': lambda: jet_contract('Wi,Wi->W', a[0], b[0], lens=lens, order=(3,), over_orders='loop'),
}
for what, call in calls.items():
    try:
        call()
    except (TypeError, ValueError) as e:
        print(what, 'raises', type(e).__name__)
