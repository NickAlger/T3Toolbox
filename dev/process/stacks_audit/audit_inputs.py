"""Which stacks do the general (user-made) inputs of the sampling layer accept? Probe and apply kinds, ragged layer.
C = (2,) base points, W = (5,) samples, K = (3,) tangents."""
import numpy as np
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.apply as apply_
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations

rng = np.random.default_rng(0); np.random.seed(0)
Ns = (4, 5, 6); C = (2,); W = (5,); K = (3,)
x = t3_corewise_randn(Ns, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
frame, v0 = t3_orthogonal_representations(x)
vK = tuple(tuple(rng.standard_normal(K + a.shape) for a in part) for part in v0)
dK = tuple(tuple(rng.standard_normal(K + a.shape) for a in part) for part in x)
ww = [rng.standard_normal(W + (N,)) for N in Ns]
per_mode = lambda lead: [rng.standard_normal(lead + (N,)) for N in Ns]
one = lambda lead: rng.standard_normal(lead)

def attempt(label, f):
    try:
        out = f()
        print('  %-58s accepted -> %s' % (label, out))
    except Exception as e:
        print('  %-58s REFUSED  %s: %s' % (label, type(e).__name__, str(e)[:110]))

shape0 = lambda blocks: tuple(blocks[0][0].shape)
print('probe transpose tv_probe_transpose(frame, ww, c): c of shape lead + (N_i,)')
for name, lead in [('W+C', W + C), ('W+K+C', W + K + C), ('W+(1,) [C axis 1]', W + (1,)), ('W [no C]', W), ('W+K+(1,)', W + K + (1,))]:
    attempt('c: ' + name, lambda: 'V[0] ' + str(shape0(probing.tv_probe_transpose(frame, ww, per_mode(lead)))))
print('probe corewise transpose t3_probe_corewise_transpose(x, ww, c)')
for name, lead in [('W+C', W + C), ('W+K+C', W + K + C), ('W+(1,)', W + (1,))]:
    attempt('c: ' + name, lambda: 'B[0] ' + str(shape0(probing.t3_probe_corewise_transpose(x, ww, per_mode(lead)))))
print('probe two-hole t3_probe_corewise_hessian(x, ww, c, directions with K)')
for name, lead in [('W+C', W + C), ('W+K+C', W + K + C), ('W+(1,)', W + (1,))]:
    attempt('c: ' + name, lambda: 'B[0] ' + str(shape0(probing.t3_probe_corewise_hessian(x, ww, per_mode(lead), dK))))
print('probe ambient transpose t3_probe_ambient_transpose(ww, c)')
for name, lead in [('W', W), ('W+C', W + C), ('W+K+C', W + K + C)]:
    attempt('c: ' + name, lambda: 'factor[0] ' + str(tuple(probing.t3_probe_ambient_transpose(ww, per_mode(lead))[0].shape)))
print('apply transpose tv_apply_transpose(frame, ww, c): c of shape lead')
for name, lead in [('W+C', W + C), ('W+K+C', W + K + C), ('W+(1,)', W + (1,)), ('W', W)]:
    attempt('c: ' + name, lambda: 'V[0] ' + str(shape0(apply_.tv_apply_transpose(frame, ww, one(lead)))))
print('engine, probe kind: the data y and the full weight (wanting r, or f)')
for name, lead in [('W+C', W + C), ('W+(1,) [C axis 1]', W + (1,)), ('W [no C]', W), ('W+K+C', W + K + C), ('(1,)+C [W axis 1]', (1,) + C)]:
    attempt('y: ' + name, lambda: 'r[0] ' + str(tuple(sv.sampling_variables('probe', frame, ww, ('r',), y=tuple(per_mode(lead)))[0][0].shape)))
yy = tuple(per_mode(W + C))
for name, lead in [('W+C', W + C), ('W+(1,)', W + (1,)), ('(1,)+C', (1,) + C), ('W', W), ('W+K+C', W + K + C)]:
    attempt('full_weight: ' + name, lambda: 'f ' + str(tuple(np.shape(sv.sampling_variables('probe', frame, ww, ('f',), y=yy, full_weight=tuple(np.abs(a) for a in per_mode(lead)))[0]))))
print('engine, probe kind: the direction (wanting Jp)')
v1 = tuple(tuple(rng.standard_normal(K + (1,) + a.shape[1:]) for a in part) for part in v0)
attempt('variations: K+C', lambda: 'Jp[0] ' + str(tuple(sv.sampling_variables('probe', frame, ww, ('Jp',), variations=vK)[0][0].shape)))
attempt('variations: K+(1,) [C axis 1]', lambda: 'Jp[0] ' + str(tuple(sv.sampling_variables('probe', frame, ww, ('Jp',), variations=v1)[0][0].shape)))
print('engine, held derived variables: strict?')
(mu, g) = sv.sampling_variables('probe', frame, ww, ('mu', 'g'), y=yy)
attempt('held mu, as made', lambda: 'ok ' + str(len(sv.sampling_variables('probe', frame, ww, ('z',), held=sv.HeldVariables(mu=mu)))))
attempt('held mu with an extra K axis', lambda: 'ok ' + str(len(sv.sampling_variables('probe', frame, ww, ('z',), held=sv.HeldVariables(mu=tuple(np.stack([m] * 3, axis=len(W)) for m in mu))))))
(wt,) = sv.sampling_variables('probe', frame, ww, ('w_tilde',), y=yy)
attempt('held w_tilde with an extra K axis, wanting g', lambda: 'ok ' + str(len(sv.sampling_variables('probe', frame, ww, ('g',), held=sv.HeldVariables(w_tilde=tuple(np.stack([m] * 3, axis=len(W)) for m in wt))))))
