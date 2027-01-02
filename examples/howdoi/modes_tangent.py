"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)
frame = p.frame
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()

ur = u.reverse()
print(ur.frame.is_orthogonal(), p.reverse().to_t3().allclose(x.reverse()))  # at the frame of p.reverse()
print(np.allclose(ur.to_dense(), U.transpose(2, 1, 0)))

print(ur.is_gauged())
print(np.isclose(t3t.MANIFOLD.norm(ur), np.linalg.norm(U)), np.isclose(ur.coordinate_norm(), np.linalg.norm(U)))
print(np.allclose(t3t.MANIFOLD.riesz(t3t.T3Cotangent(ur.frame, ur.coordinates)).to_dense(), U.transpose(2, 1, 0)))

ug = ur.gauged()
print(ug.is_gauged(), np.allclose(ug.to_dense(), U.transpose(2, 1, 0)))
print(np.isclose(t3t.MANIFOLD.norm(ug), np.linalg.norm(U)))

import t3toolbox.uniform as ut3

up, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uu = ut3.MANIFOLD.randn(up.frame, masks)
uur, masks_r = uu.reverse(), masks.reverse()
print(np.allclose(ut3.tangent_to_dense(uur, masks_r), ut3.tangent_to_dense(uu, masks).transpose(2, 1, 0)), ut3.is_gauged(uur, masks_r))
uug = ut3.gauged(uur, masks_r)
print(ut3.is_gauged(uug, masks_r), ut3.tangent_allclose(uug, uur, masks_r))

first, second = u.segment(0, 1), u.segment(1, 3)
print(first.shape, second.shape, t3t.T3Tangent.concatenate([first, second]).allclose(u))

uu_again = ut3.UT3TangentSupercores.concatenate([uu.segment(0, 1), uu.segment(1, 3)])
masks_again = ut3.UT3FrameMasks.concatenate([masks.segment(0, 1), masks.segment(1, 3)])
print(np.allclose(ut3.tangent_to_dense(uu_again, masks_again), ut3.tangent_to_dense(uu, masks)))
