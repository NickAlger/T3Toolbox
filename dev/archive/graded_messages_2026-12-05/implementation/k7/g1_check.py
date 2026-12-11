# K7 revision 1 (G-1, m2): the frontend LocalModel's same-frame guard on a uniform frame, today and with the fix
# (proto_lib.py G1): (a) the model's frame with junk written into its padding (a copy): accepted after the fix, the
# values of the same tangent at the model's own frame object; (b) a frame different on one real slot: refused;
# (c) a valid tangent at a frame of other rank masks (one down rank less): refused structurally in both modes (m2;
# today safe mode refuses it numerically and unsafe mode ACCEPTS it); (d) the same three under safety.unsafe().
# Run: PYTHONPATH=<tree> python -B k7/g1_check.py
import dataclasses

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as um
import t3toolbox.uniform_frame_variations_format as ufvf
import t3toolbox.fitting as fitting
import t3toolbox.safety as safety
from t3toolbox.backend.fitting import LeastSquaresOracle

np.random.seed(0)
shape = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
rng = np.random.default_rng(0)
ww = [rng.standard_normal((6, n)) for n in shape]
y = [rng.standard_normal((6, n)) for n in shape]
batch = fitting.LeastSquaresBatch('probe', (), ut3.PackedVectors.pack(ww, N=7), ut3.PackedVectors.pack(y, N=7))
model = fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), batch, ux)
F = model.frame
t = um.UNIFORM_MANIFOLD.randn(F)
t = um.UT3Tangent(F, t.variations)                                          # at the model's own frame object
want = model.gn_hessian(t)


def with_frame(frame):
    if frame.masks != F.masks:              # a tangent at that frame, its own variation masks: built under unsafe()
        with safety.unsafe():               # (m2), so that the guard, not randn's orthogonality check, is what refuses
            return um.UT3Tangent(frame, um.UNIFORM_MANIFOLD.randn(frame).variations)
    return um.UT3Tangent(frame, t.variations)


def junk_padding(a, real):
    return np.where(real, a, 1e3)


masks = F.masks
fam = dict(down=np.asarray(masks.data[0]), up=np.asarray(masks.data[1]), left=np.asarray(masks.data[2]),
           right=np.asarray(masks.data[3]))
D = F.down_tucker_supercore
realD = (fam['down'][:, :, None] & (np.arange(D.shape[-1]) < np.asarray(shape)[:, None])[:, None, :])
junk_frame = dataclasses.replace(F, down_tucker_supercore=junk_padding(D, realD))
moved = D.copy()
moved[(0,) + tuple(np.argwhere(realD[0])[0])] += 1.0
real_frame = dataclasses.replace(F, down_tucker_supercore=moved)
shrunk = [np.array(m, copy=True) for m in masks.data]
k = int(shrunk[0][1].sum()) - 1                                              # mode 1's down rank one less
shrunk[0][1, k] = False
mask_frame = dataclasses.replace(F, masks=ufvf.UT3FrameMasks(*shrunk),
                                 down_tucker_supercore=np.where(np.arange(D.shape[1])[None, :, None] == k,
                                                                np.where(np.arange(3)[:, None, None] == 1, 0.0, D), D))
# (mode 1's row k zeroed, so that the masked supercores under the two mask sets coincide)


def verdict(frame, label):
    try:
        got = model.gn_hessian(with_frame(frame))
    except ValueError as e:
        return '%-46s refused: %s' % (label, str(e)[:110])
    same = all(np.array_equal(a, b) for a, b in zip(got.variations.data[:2], want.variations.data[:2]))
    if frame.masks != F.masks:
        return '%-46s ACCEPTED: a tangent of another tangent space' % label
    return '%-46s accepted; the values of the model\'s own frame, bitwise: %s' % (label, same)


for mode, ctx in (('safe', None), ('unsafe', safety.unsafe)):
    print('== %s mode' % mode)
    for frame, label in ((junk_frame, '(a) junk in the padding'), (real_frame, '(b) one real slot moved'),
                         (mask_frame, '(c) other rank masks (a valid tangent there)')):
        if ctx is None:
            print('  ', verdict(frame, label))
        else:
            with ctx():
                print('  ', verdict(frame, label))

print('== under jax.jit (the frame a traced leaf; the masks aux)')
try:
    import jax
    for frame, label in ((junk_frame, '(a) junk in the padding'), (mask_frame, '(c) other rank masks')):
        p = with_frame(frame)
        try:
            jax.jit(lambda m, q: m.gn_hessian(q).variations.data[0])(model, p)
            print('   %-46s %s' % (label, 'ACCEPTED' + (': a tangent of another tangent space'
                                                          if frame.masks != F.masks else '')))
        except ValueError as e:
            print('   %-46s refused: %s' % (label, str(e)[:110]))
except ImportError:
    print('   jax absent')
