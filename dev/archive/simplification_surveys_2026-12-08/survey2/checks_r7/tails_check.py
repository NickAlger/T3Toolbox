import numpy as np
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.ut3_conversions as uc
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.utv_operations as utvo
np.random.seed(0)
shape = (4, 5, 6)
x = t3k.t3_corewise_randn(shape, (2, 3, 2), (2, 2, 2, 3))        # tails: r0 = 2, r3 = 3
frame, _ = fvc.t3_orthogonal_representations(x, squash_tails=False)
print('ragged frame right boundary of the left chain:', frame[2][-1].shape)
v = fvo.fv_variations_randn(fvo.fv_variation_shapes(frame), ())
for shift in (False, True):
    rag = t3c.t3_to_dense(tvo.tv_to_t3(frame, v, include_shift=shift))
    kw = dict(N=6, nD=3, nU=3, rL=4, rR=4); uf = ufc.t3frame_to_ut3frame(frame, **kw); uv = ufc.t3variations_to_ut3variations(v, **kw)
    uni = uc.ut3_to_dense(utvo.utv_to_ut3(uf, uv, include_shift=shift))
    print('include_shift=%s: ragged vs uniform dense max diff %.2e (scale %.1e)' % (shift, np.max(np.abs(rag - uni)), np.max(np.abs(rag))))
