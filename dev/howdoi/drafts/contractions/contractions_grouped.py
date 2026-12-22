"""How do I compute grouped and jetted contractions?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/contractions.html
(source: docs/howdoi/contractions.md). GENERATED from that page; edit the page, not this file.
"""

# --- Grouped contractions ---

import numpy as np
from t3toolbox.backend.contractions import contract

np.random.seed(0)
A = np.random.randn(2, 4, 3)     # C = (2,), axes i, o
x = np.random.randn(5, 2, 3)     # W = (5,), C = (2,), axis o

y = contract('Cio,WCo->WCi', A, x)
print(y.shape)                                         # W + C + (i,)
print(np.allclose(y, np.einsum('cio,wco->wci', A, x)))

print(contract('Cio,WCo->WCi', np.ones((4, 3)), np.ones(3)).shape)                      # W = (), C = ()
print(contract('Cio,WCo->WCi', np.ones((2, 2, 4, 3)), np.ones((7, 5, 2, 2, 3))).shape)  # W = (7, 5), C = (2, 2)

# --- Sum a group away ---

v = np.random.randn(6, 3, 4)     # W = (6,), C = (3,), axis a
s = contract('WCa->Ca', v, len_W=1)
print(s.shape, np.allclose(s, v.sum(axis=0)))

# --- When the shapes cannot pin a split ---

zo, za = np.ones((5, 2, 3)), np.ones((5, 2, 6))  # W = (5,), C = (2,)
try:
    contract('WCo,WCa->Cao', zo, za)
except ValueError:
    print('ValueError: pass len_W or len_C')
print(contract('WCo,WCa->Cao', zo, za, len_W=1).shape)

print(contract('Cio,WCo->WCi', A, x, len_C=1).shape)
try:
    contract('Cio,WCo->WCi', A, x, len_C=2)
except ValueError:
    print('a wrong len_C raises ValueError')

# --- Contract a stacked T3 with a batch of vectors ---

import t3toolbox as t3t

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
ww = [np.random.randn(4, N) for N in (10, 11, 12)]     # W = (4,)

mu = np.ones((1, 1, 1))                                # W, C and the first TT rank, all of size 1
for B, G, w in zip(*xs.data, ww):
    xi = contract('Cio,Wo->WCi', B, w)                 # the vector through the Tucker core
    mu = contract('WCa,Caib,WCi->WCb', mu, G, xi)      # one step along the train
z = mu[..., 0]

print(z.shape)                                         # W + C
print(np.allclose(z, np.einsum('cijk,wi,wj,wk->wc', xs.to_dense(), *ww)))
print(np.allclose(z, xs.apply(ww)))                    # the library does the same

# --- What raises ---

calls = {
    "'...' in the string": lambda: contract('...a->a', np.ones((3, 4))),
    'no output term': lambda: contract('Wa', np.ones((3, 4))),
    'len_C for a string without C': lambda: contract('Wa->a', np.ones((3, 4)), len_C=1),
    'C = (2, 3) on one operand, (3, 2) on the other':
        lambda: contract('Cio,WCo->WCi', np.ones((2, 3, 4, 3)), np.ones((5, 3, 2, 3)), len_W=1),
}
for what, call in calls.items():
    try:
        call()
    except ValueError:
        print(what, 'raises ValueError')
