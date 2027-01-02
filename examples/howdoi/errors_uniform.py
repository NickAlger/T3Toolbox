"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged and uniform together ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux, masks = ut3.from_t3(x)

def attempt(**calls):  # what each call raises, the first line of it
    for name, call in calls.items():
        try:
            call()
        except (TypeError, ValueError, AttributeError) as e:
            print(f'{name}: {type(e).__name__}: {str(e).splitlines()[0]}')

attempt(ragged_with_uniform=lambda: x + ux,
        a_ragged_T3_in_ut3=lambda: ut3.norm(x, masks),
        the_ragged_geometry=lambda: t3t.MANIFOLD.base_point(ux))

us, s_masks = ux.direct_sum(ux), masks.direct_sum(masks)
print(np.allclose(ut3.to_dense(us, s_masks), 2 * x.to_dense()))
print(np.allclose((x + ut3.to_t3(ux, masks)).to_dense(), 2 * x.to_dense()))

# --- Uniform arrays and their masks ---

y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
uy, y_masks = ut3.from_t3(y)
p, p_masks = ut3.MANIFOLD.base_point(ux, masks)
u = ut3.MANIFOLD.randn(p.frame, p_masks)

attempt(masks_left_out=lambda: ut3.norm(ux),
        the_pair_as_one=lambda: ut3.norm((ux, masks), None),
        not_unpacked=lambda: ut3.to_dense(ut3.t3svd(ux, masks), masks),
        masks_of_y=lambda: ut3.norm(ux, y_masks),
        only_the_masks_widened=lambda: ut3.norm(ux, masks.widened(n=8)),
        a_method=lambda: ux.norm())

z, z_masks, _, _ = ut3.t3svd(ux, masks, max_tucker_ranks=2)
print(ut3.to_dense(z, z_masks).shape, ut3.norm(ux.widened(n=8), masks.widened(n=8)) > 0)
print(ut3.MANIFOLD.norm(u, p_masks) > 0)  # not masks, those of ux

# --- Wrong masks without an error ---

uw, w_masks = ut3.from_t3(y, n=ux.n, r=ux.r)  # y, padded like x
print(np.isclose(ut3.norm(ux, masks), x.norm()))
print(np.isclose(ut3.norm(ux, w_masks), x.norm()))  # the masks of y: wrong, and nothing raises

# --- Different padded sizes ---

uz, uz_masks = ut3.from_t3(y, N=16)
print(ux, uy, uz, sep='\n')
print(ux.direct_sum(uz))  # any two paddings add

attempt(stack=lambda: ut3.UT3Supercores.stack((ux, uy)))

uy, y_masks = uy.widened(n=ux.n, r=ux.r), y_masks.widened(n=ux.n, r=ux.r)
print(ut3.UT3Supercores.stack((ux, uy)), ut3.UT3Masks.stack((masks, y_masks)).tucker_ranks.tolist())

attempt(too_small=lambda: ut3.from_t3(x, n=3))  # x has a Tucker rank 5
