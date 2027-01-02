"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- The real slots ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

def show(name, masks):  # Tucker edge 0, bond 1, and the left boundary leg
    edges = masks.tucker_edge_mask[0], masks.tt_edge_mask[1], masks.tt_edge_mask[0]
    print('   '.join([name.ljust(12)] + [''.join('*' if real else '.' for real in edge).ljust(9) for edge in edges]).rstrip())

np.random.seed(0)
x, x_masks = ut3.randn((6, 7, 5), (2, 3, 2), (1, 2, 3, 1))
y, y_masks = ut3.randn((6, 7, 5), (2, 2, 3), (1, 2, 3, 1))
print(' ' * 15 + 'Tucker      bond        leg')
show('x', x_masks)
show('y', y_masks)

show('widened', x_masks.widened(n=5, r=4))                          # with x.widened(n=5, r=4)
show('narrowed', x_masks.widened(n=5, r=4).narrowed(n=3, r=3))

s, s_masks = x.direct_sum(y), x_masks.direct_sum(y_masks)
show('direct sum', s_masks)

k, k_masks = x.elementwise_product(y), x_masks.kronecker(y_masks)
show('product', k_masks)
X, Y = ut3.to_dense(x, x_masks), ut3.to_dense(y, y_masks)
print(np.allclose(ut3.to_dense(s, s_masks), X + Y), np.allclose(ut3.to_dense(k, k_masks), X * Y))

s, s_masks = ut3.squash_tails(s, s_masks)
show('squashed', s_masks)

c, c_masks = ut3.compact(s, s_masks)
show('compacted', c_masks)
print(ut3.allclose(c, s, c_masks, s_masks))
n, r = int(c_masks.tucker_ranks.max()), int(c_masks.tt_ranks.max())
c, c_masks = c.narrowed(n=n, r=r), c_masks.narrowed(n=n, r=r)
print(c)

t, t_masks, _, _ = ut3.t3svd(s, s_masks, max_tucker_ranks=3, max_tt_ranks=2)
show('t3svd', t_masks)

g_masks = t_masks.augmented((4, 4, 4), (1, 4, 3, 1))
show('augmented', g_masks)
print(np.allclose(ut3.to_dense(ut3.apply_masks(t, t_masks), g_masks), ut3.to_dense(t, t_masks)))

tt_edge_mask = x_masks.tt_edge_mask.copy()
tt_edge_mask[0] = [False, True, False]  # the left leg has its one real slot second
z_masks = ut3.UT3Masks(x_masks.tucker_edge_mask, tt_edge_mask)
show('leg moved', z_masks)
show('compacted', ut3.compact(x, z_masks)[1])
