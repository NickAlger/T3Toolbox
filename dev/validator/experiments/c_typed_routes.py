"""Can a transpose and a two-hole be computed by handing the engine a value of type Y in a slot of type Y?

Today the public functions hold c (type Y) in the slots Jp and r (type Y*). The engine has one slot of type Y: the
seed w_tilde, stored turned (every jet axis flipped), with no stack K. This tries it."""
import numpy as np
import t3toolbox.backend.probing as probing
import t3toolbox.backend.sampling_variables as sv
from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

rng = np.random.default_rng(0); np.random.seed(0)
x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
frame, v0 = t3_orthogonal_representations(x)
rel = lambda a, b: sum(float(np.linalg.norm(u - v)) for u, v in zip(a, b)) / sum(float(np.linalg.norm(v)) for v in b)
turn = lambda c, m: [ci[(slice(None, None, -1),) * m] for ci in c]

def attempt(label, f):
    try:
        print('%-66s %s' % (label, f()))
    except Exception as e:
        print('%-66s %s: %s' % (label, type(e).__name__, str(e)[:230]))

for order in ((), (2,)):
    m = len(order)
    ww = [rng.standard_normal((2,) * m + (7, N)) for N in (4, 5, 6)]
    F = tuple(n + 1 for n in order)
    c = [rng.standard_normal(F + (7, N)) for N in (4, 5, 6)]
    print('--- order = %s' % (order,))
    Vb, Hb = probing.tv_probe_transpose(frame, ww, c, order)                      # today: c held as Jp
    def via_seed():
        ((V2, H2),) = sv.sampling_variables('probe', frame, ww, ('g',), order=order,
                                            held=sv.HeldVariables(w_tilde=tuple(turn(c, m))))
        return 'runs; equals tv_probe_transpose to %.1e' % rel(list(V2) + list(H2), list(Vb) + list(Hb))
    attempt('tangent transpose: want g, the seed held (c turned)', via_seed)

    dirs = tuple([rng.standard_normal(a.shape) for a in part] for part in x)
    Tb, Gb = probing.t3_probe_corewise_hessian(x, ww, c, dirs, order)             # today: c held as r
    def hess_via_seed():
        (blocks,) = sv.sampling_variables('probe', x, ww, ('Kp',), order=order, core_directions=dirs,
                                          held=sv.HeldVariables(w_tilde=tuple(turn(c, m))))
        return 'runs; equals t3_probe_corewise_hessian to %.1e' % rel(list(blocks[0]) + list(blocks[1]), list(Tb) + list(Gb))
    attempt('two-hole: want Kp, the seed held (c turned)', hess_via_seed)

    cK = [rng.standard_normal(F + (7, 3, N)) for N in (4, 5, 6)]                  # a stack K = (3,) of c's
    VbK, HbK = probing.tv_probe_transpose(frame, ww, cK, order)
    def via_seed_K():
        ((V2, H2),) = sv.sampling_variables('probe', frame, ww, ('g',), order=order,
                                            held=sv.HeldVariables(w_tilde=tuple(turn(cK, m))))
        return 'runs; equals to %.1e' % rel(list(V2) + list(H2), list(VbK) + list(HbK))
    attempt('tangent transpose with a stack K of c: the seed held', via_seed_K)

print('--- and what the Jp slot does when weights ARE given with a held c (the hazard)')
ww = [rng.standard_normal((7, N)) for N in (4, 5, 6)]
c = [rng.standard_normal((7, N)) for N in (4, 5, 6)]
full = [np.full((7, N), 2.0) for N in (4, 5, 6)]
def with_weight():
    ((V2, H2),) = sv.sampling_variables('probe', frame, ww, ('JtJp',), held=sv.HeldVariables(Jp=tuple(c)), full_weight=tuple(full))
    Vb, Hb = probing.tv_probe_transpose(frame, ww, c)
    return 'runs; J^T M c = %.3f x J^T c' % (float(np.linalg.norm(V2[0])) / float(np.linalg.norm(Vb[0])))
attempt('want JtJp, c held as Jp, full_weight = 2', with_weight)
