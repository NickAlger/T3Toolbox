"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Turn the checks off and on ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)  # a tangent vector at x
v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(y).frame)  # a tangent vector at y
U, V = u.to_dense(), v.to_dense()

print(t3t.safety.current_safety())  # safe mode: the two tolerances
try:
    u + v
except ValueError as e:
    print('ValueError:', e)

with t3t.unsafe():
    print(t3t.safety.current_safety())  # unsafe mode
    w = u + v
print(np.allclose(w.to_dense(), U + V))

v_at_x = t3t.MANIFOLD.transport(v, u.frame)
w = u + v_at_x
print(np.allclose(w.to_dense(), U + v_at_x.to_dense()))

# --- Nesting and the code inside a block ---

def add(a, b):  # knows nothing about the mode
    return a + b

with t3t.unsafe():
    add(u, v)                       # not checked
    with t3t.safe():
        try:
            add(u, v)               # checked again
        except ValueError:
            print('raises inside safe()')
    add(u, v)                       # not checked
print('unsafe after the block:', t3t.safety.current_safety() is None)

import threading

modes = []
with t3t.unsafe():
    thread = threading.Thread(target=lambda: modes.append(t3t.safety.current_safety() is None))
    thread.start()
    thread.join()
print('unsafe in the thread:', modes[0])

# --- For a whole script ---

t3t.safety.set_default_safety(None, None)  # unsafe from here on
print(t3t.safety.current_safety())
t3t.safety.set_default_safety()            # safe again
print(t3t.safety.current_safety())

# --- Structural problems always raise ---

z = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
u_other_ranks = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(z).frame)
with t3t.unsafe():
    try:
        u + u_other_ranks
    except ValueError:
        print('different ranks: ValueError')
    try:
        x + t3t.TuckerTensorTrain.randn((10, 11, 13), (3, 5, 2), (1, 3, 2, 1))
    except ValueError:
        print('different shapes: ValueError')
