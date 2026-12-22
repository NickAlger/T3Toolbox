"""Record, per adam step on the ragged MANIFOLD (eager numpy), the point, its frame, the gradient's coordinates, the
gradient as a DENSE tangent tensor, the Adam update as a dense tangent tensor, and the singular values the frame's
sweep sees at the point. Usage:
    PYTHONPATH=<tree> python -B trace_gauge.py <out.npz> [perturb]
'perturb' adds a relative 1e-14 to y (a fixed random direction). Compare two records with compare_gauge.py."""
import sys, warnings; warnings.simplefilter('ignore')
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as man, t3toolbox.optimizers as opt
import t3toolbox.backend.optimizers as bopt
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.tv_operations import tv_to_dense
from t3toolbox.backend.t3_conversions import t3_to_dense
np.random.seed(7); shape = (4, 5, 6)
A = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)); Ad = A.to_dense()
x0 = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
n = 40; ww = [np.random.randn(n, N) / np.sqrt(N) for N in shape]
y = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
if 'perturb' in sys.argv:
    dy = np.random.default_rng(1).standard_normal(n); y = y + 1e-14 * np.linalg.norm(y) * dy / np.linalg.norm(dy)
STEPS = 4
def tmap(f, *ts):
    return f(*ts) if isinstance(ts[0], np.ndarray) else type(ts[0])(tmap(f, *z) for z in zip(*ts))
def flat(t):
    return [t] if isinstance(t, np.ndarray) else [a for s in t for a in flat(s)]
orig, rec = bopt._adam_step, {}
def wrapped(*a):
    new_api = not hasattr(a[0], 'local_model')
    cores, m, v = (a[3], a[4], a[5]) if new_api else (a[1], a[2], a[3])
    t, b1, b2, eps = a[-4:]
    lr_t = a[-5]
    out = orig(*a)
    k = len([key for key in rec if key.startswith('pointdense_')])
    g = tmap(lambda mo, mi: (mo - b1 * mi) / (1 - b1), out[1], m)
    u = tmap(lambda mo, vo: -lr_t * (mo / (1 - b1 ** t)) / (np.sqrt(vo / (1 - b2 ** t)) + eps), out[1], out[2])
    frame, _ = t3_orthogonal_representations(cores)
    rec['pointdense_%d' % k] = t3_to_dense(cores)
    rec['gdense_%d' % k] = tv_to_dense(frame, g)
    rec['udense_%d' % k] = tv_to_dense(frame, u)          # the step Adam takes, as a tangent tensor
    for j, arr in enumerate(flat(frame)): rec['frame_%d_%d' % (k, j)] = arr
    for j, arr in enumerate(flat(g)): rec['g_%d_%d' % (k, j)] = arr
    for j, arr in enumerate(flat(out[1])): rec['m_%d_%d' % (k, j)] = arr
    for j, B in enumerate(cores[0]): rec['svB_%d_%d' % (k, j)] = np.linalg.svd(B, compute_uv=False)
    for j, G in enumerate(cores[1]):
        rec['svGl_%d_%d' % (k, j)] = np.linalg.svd(G.reshape(-1, G.shape[-1]), compute_uv=False)
        rec['svGr_%d_%d' % (k, j)] = np.linalg.svd(G.reshape(G.shape[0], -1), compute_uv=False)
    return out
bopt._adam_step = wrapped
x, _ = opt.adam(man.MANIFOLD, 'apply', ww, y, x0, np.random.default_rng(0), 16, max_iter=STEPS)
rec['final'] = x.to_dense()
np.savez(sys.argv[1], **rec)
