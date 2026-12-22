"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Jax arrays and jit ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()
frame = t3t.MANIFOLD.base_point(x).frame
print(t3t.safety.effective_rtol(frame.data))
print(1e-9 < float(frame.orthogonality_residual) < 1e-5)
u = t3t.MANIFOLD.randn(frame)  # checked, and accepted

with t3t.safe(rtol_single=1e-9):
    try:
        t3t.MANIFOLD.randn(frame)
    except ValueError:
        print('rtol_single 1e-9: ValueError')

print('eager:', t3t.safety.checks_active(frame.data))

@jax.jit
def f(a):
    print('under jit:', t3t.safety.checks_active(a), t3t.safety.is_tracing(a))
    return 2 * a

f(frame.data[0][0])
