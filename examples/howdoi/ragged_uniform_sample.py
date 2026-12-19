"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Sample vectors and indices ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ww = [np.random.randn(7, N) for N in x.shape]  # 7 samples, one array per mode

pw = t3t.PackedVectors.pack(ww)
print(pw)
z = ux.probe(pw)  # a PackedVectors too
print([zi.shape for zi in z.unpack()])
print(all(np.allclose(a, b) for a, b in zip(z.unpack(), x.probe(ww))))
print(np.allclose(ux.apply(pw), x.apply(ww)))

from t3toolbox.backend.sampling.packing import form_of, pack_index, pack_vectors, unpack_index, unpack_vectors

packed = pack_vectors(ww)
print(packed.shape, form_of(ww), form_of(packed))
print([w.shape for w in unpack_vectors(packed, x.shape)])

index = (np.array([3, 0, 2]), np.array([1, 4, 4]), np.array([2, 5, 0]))  # 3 entries, numpy's multi-index
packed_index = pack_index(index)
print(packed_index.shape, np.allclose(ux.entries(packed_index), x.entries(index)))
print(all(np.array_equal(a, b) for a, b in zip(unpack_index(packed_index), index)))
