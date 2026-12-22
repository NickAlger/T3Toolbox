# M3 uniform checks: boundary masks, the design's slot masks, the shift, the lift's pass-through.
import numpy as np
import t3toolbox.backend.algebra.t3_constructors as t3c
import t3toolbox.backend.algebra.t3_conversions as t3conv
import t3toolbox.backend.algebra.ut3_conversions as ut3conv
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ufv_masking as ufm
import t3toolbox.backend.algebra.ufv_operations as ufo
import t3toolbox.backend.algebra.utv_operations as utvo
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.tv_operations as tvo
from t3toolbox.backend.base.common import prefix_mask

np.random.seed(2)
shape, tk, tt = (5, 6, 7, 8), (3, 4, 2, 5), (2, 3, 4, 3, 2)
x = t3c.t3_corewise_randn(shape, tk, tt)
ux = ut3conv.t3_to_ut3(x, squash_tails=False)
fr, (Vc, Hc, _, vmasks) = ufc.ut3_orthogonal_representations(ux)
D, U, L, R, shp, (dm, um, lm, rm) = fr
d = len(shape)
print('[U1] frame left mask boundary rows (bond 0, bond d):', lm[0].astype(int), lm[-1].astype(int),
      ' right (bond 0, bond d):', rm[0].astype(int), rm[-1].astype(int))
r = U.shape[-3]
bnd = prefix_mask(np.ones((1,), dtype=int), r)        # one real slot, the first
lm_i, rm_i = lm[1:-1], rm[1:-1]                        # the design's stored masks, d-1 each
slot_left = np.concatenate([bnd, lm_i]); slot_right = np.concatenate([rm_i, bnd])
print('[U2] design slot masks == today variation masks:', np.array_equal(slot_left, vmasks[2]), np.array_equal(slot_right, vmasks[3]))
print('     Hc_sc[-1] == L_sc[-1], Hc_sc[0] == R_sc[0]:', np.array_equal(Hc[-1], L[-1]), np.array_equal(Hc[0], R[0]))
# the shift: utv_to_ut3(include_shift=True) vs the coordinates with Hc[d-1] added in the last slot
v = (np.random.randn(*Vc.shape), np.random.randn(*Hc.shape), shp, vmasks)
a = utvo.utv_to_ut3(fr, v, include_shift=True)
ttv_shift = np.concatenate([v[1][:-1], v[1][-1:] + Hc[-1:]])
b = utvo.utv_to_ut3(fr, (v[0], ttv_shift, shp, vmasks))
print('[U3] shift as include_shift vs as a coordinate add (dense):',
      np.abs(ut3conv.ut3_to_dense(a) - ut3conv.ut3_to_dense(b)).max())
# the lift pass-through: the real block of the last slot is 1x1 at (0,0) when the boundary has one real slot
lf = ufo.ufv_lift_factors(fr, 0.0)
print('[U4] last bond_pinvs slot (real block):', lf.bond_pinvs[-1][:1, :1].tolist(), ' boundary real slots:', int(rm[-1].sum()), int(lm[-1].sum()))
# a case with tails NOT squashed (today's squash_tails=False): the boundary has 2 real slots -> the two recorded wrong answers
fr2, (Vc2, Hc2, _, vm2) = ufc.ut3_orthogonal_representations(ux, squash_tails=False)
print('[U5] squash_tails=False boundary real slots, left bond d:', int(fr2[5][2][-1].sum()), ' right bond 0:', int(fr2[5][3][0].sum()))
