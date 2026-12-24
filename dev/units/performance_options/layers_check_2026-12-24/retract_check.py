"""Is the retraction (doubled embedding of x + p, then T3-SVD truncation) a stable function of its inputs at the sizes of the fit?
Retract the same (x, p) twice, the second time with the inputs perturbed by 1e-13 relative, and compare the two tensors."""
import sys
import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as tv

d, N, n, r, step = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
scale = float(sys.argv[6]) if len(sys.argv) > 6 else None
shape, ranks = (N,) * d, ((n,) * d, (1,) + (r,) * (d - 1) + (1,))
np.random.seed(77)
x = t3.TuckerTensorTrain.randn(shape, *ranks)
if scale is not None:
    x = x * (scale / float(x.norm()))
frame, centers = fvc.t3_orthogonal_representations(x.data)
base = tv.T3BasePoint(tv.T3Frame(*frame), centers) if hasattr(tv, 'T3BasePoint') else None

def random_tangent(seed):
    rng = np.random.default_rng(seed)
    raw = (tuple(rng.standard_normal(a.shape) for a in centers[0]), tuple(rng.standard_normal(a.shape) for a in centers[1]))
    return tvo.tv_orthogonal_gauge_projection(frame, raw) if hasattr(tvo, 'tv_orthogonal_gauge_projection') else raw

def as_t3(data):
    return t3.TuckerTensorTrain(tuple(data[0]), tuple(data[1]))

p = random_tangent(1)
xn = float(x.norm())
pn = float(as_t3(tvo.tv_to_t3(frame, p)).norm())
p = (tuple(step * xn / pn * a for a in p[0]), tuple(step * xn / pn * a for a in p[1]))
doubled = as_t3(tvo.tv_to_t3(frame, tvo._add_point_coordinates(centers, p)))
R0 = as_t3(tvo.tv_retract(frame, centers, p))
rng = np.random.default_rng(5)
jig = lambda a: a * (1.0 + 1e-13 * rng.standard_normal(a.shape))
frame2 = tuple(tuple(jig(a) for a in part) for part in frame)
R1 = as_t3(tvo.tv_retract(frame2, (tuple(jig(a) for a in centers[0]), tuple(jig(a) for a in centers[1])), (tuple(jig(a) for a in p[0]), tuple(jig(a) for a in p[1]))))
_, s_tucker, s_tt = doubled.t3svd()
print('|x| = %.1e  ' % xn, end='')
print('d %d N %d n %d r %d step %.2f:  |R(x,p) - R(x~,p~)| / |R| = %.2e   |x+p - R| / |x+p| = %.2e' % (
    d, N, n, r, step, float((R0 - R1).norm()) / float(R0.norm()), float((doubled - R0).norm()) / float(doubled.norm())))
for name, ss, keep in (('tucker', s_tucker, n), ('tt', s_tt[1:-1], r)):
    for i, s in enumerate(ss):
        s = np.asarray(s)
        if i in (0, 1, len(ss) // 2, len(ss) - 1) and len(s) > keep:
            print('   %s %d: %d values; sigma[keep-1]/sigma[0] %.2e  gap (s[k-1]-s[k])/s[k-1] %.2e  min/max %.1e' % (name, i, len(s), s[keep-1]/s[0], (s[keep-1]-s[keep])/s[keep-1], s[-1]/s[0]))
