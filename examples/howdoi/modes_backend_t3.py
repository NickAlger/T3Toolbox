"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
from t3toolbox.backend.algebra import t3_constructors, t3_operations, tt_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3_constructors.t3_corewise_randn((13, 14), (4, 2), (1, 3, 1))
X, Y = t3_to_dense(x), t3_to_dense(y)

s = t3_operations.t3_segment(x, 1, None)  # modes 1 and 2
print([G.shape for G in s[1]])
print(np.allclose(t3_to_dense(t3_operations.t3_concatenate([x, y])), np.multiply.outer(X, Y)))
w = t3_operations.t3_concatenate([t3_operations.t3_segment(x, 0, 1), s])
print(np.allclose(t3_to_dense(w), X))

r = (x[0][::-1], tt_operations.tt_reverse(x[1]))
print(np.allclose(t3_to_dense(r), X.transpose(2, 1, 0)))
s1 = t3_operations.t3_squash_tails(s)
print([G.shape for G in s1[1]], np.allclose(t3_to_dense(s1), t3_to_dense(s)))
