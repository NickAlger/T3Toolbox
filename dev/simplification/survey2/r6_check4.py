import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ufvf
import t3toolbox.frame_variations_format as fvf
np.random.seed(0)
x = t3.TuckerTensorTrain.randn((5,6,7), (2,3,2), (2,2,3,2))
for sq in (True, False):
    fr, var = fvf.t3_orthogonal_representations(x, squash_tails=sq)
    print('ragged', sq, [L.shape for L in fr.data[2]])
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, squash_tails=False)
    try:
        ufr, uvar = ufvf.ut3_orthogonal_representations(ux, squash_tails=sq)
        print("uniform", sq, np.allclose(ufr.to_t3frame().to_dense(), x.to_dense()), np.allclose(fr.to_dense(), x.to_dense()) if hasattr(fr,"to_dense") else "")
    except Exception as e:
        print('uniform', sq, 'raised', type(e).__name__, str(e)[:200])
ufr, _ = ufvf.ut3_orthogonal_representations(ux, squash_tails=False)
print([f for f in vars(ufr.masks)])
lm = [v for k,v in vars(ufr.masks).items() if 'left' in k][0]
print('left mask ranks', lm.sum(axis=-1))
lc=ufr.data[2]; print('L0 norms by left slot', [float(np.linalg.norm(lc[0][k])) for k in range(lc.shape[1])])
