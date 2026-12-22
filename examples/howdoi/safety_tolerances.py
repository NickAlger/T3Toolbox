"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tolerances ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame

print(t3t.safety.DEFAULT_RTOL_DOUBLE, t3t.safety.DEFAULT_RTOL_SINGLE)
print(t3t.safety.effective_rtol(frame.data))

D, U, L, R = frame.data
noisy = t3t.T3Frame(tuple(c + 1e-7 * np.random.randn(*c.shape) for c in D), U, L, R)
print(1e-9 < noisy.orthogonality_residual < 1e-6)

try:
    t3t.MANIFOLD.randn(noisy)
except ValueError:
    print('rtol 1e-9: ValueError')
with t3t.safe(rtol_double=1e-6):
    u = t3t.MANIFOLD.randn(noisy)
    print('rtol 1e-6: accepted')

with t3t.safe(rtol_double=1e-6):
    print(t3t.safety.comparison_rtol(frame.data))
    print(noisy.is_orthogonal(), noisy.is_orthogonal(atol=t3t.safety.effective_rtol(noisy.data)))
    with t3t.safe():
        print(t3t.safety.effective_rtol(frame.data))

try:
    t3t.safety.set_default_safety(1e-6, None)
except ValueError:
    print('one None: ValueError')
