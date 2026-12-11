"""Follow-ups: verify whether the SILENT results of exp_mistakes.py are numerically wrong, and probe more broadcast traps.
Run: PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python dev/validator/experiments/exp_followups.py"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import run, dump
import t3toolbox.backend.probing as probing, t3toolbox.backend.apply as apply
import t3toolbox.backend.t3_linalg as la, t3toolbox.backend.t3_conversions as conv
import t3toolbox.backend.tv_operations as tv, t3toolbox.backend.ut3_sampling as uts, t3toolbox.backend.ut3_conversions as utc
import t3toolbox.backend.t3_operations as ops
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.t3_constructors import t3_corewise_randn
def X(shape=(4, 5, 6), ur=(2, 3, 2), tr=(1, 2, 2, 1), C=(), seed=0):
    np.random.seed(seed); return t3_corewise_randn(shape, ur, tr, C)
x = X(); np.random.seed(1); w = [np.random.randn(3, n) for n in (4, 5, 6)]

# 1. t3_add with d=3 and d=2
x2 = X(shape=(4, 5), ur=(2, 3), tr=(1, 2, 1), seed=5)
def f():
    s = la.t3_add(x, x2); return s
r = run('t3_add d mismatch', 'result vs dense', f, 'x',
        oracle=lambda s: 'returned a T3 with %d tucker cores and %d tt cores (inputs had 3 and 2): d is silently truncated by zip' % (len(s[0]), len(s[1])))
# 2. tv_to_dense broadcast over frame stack
frC, _ = t3_orthogonal_representations(X(C=(3,), seed=2)); _, var = t3_orthogonal_representations(x)
_, vC1 = t3_orthogonal_representations(X(C=(1,), seed=2))
def per_c(var_for_c):
    def oracle(res):
        err = 0
        for c in range(3):
            fr_c = tuple(tuple(core[c] for core in store) for store in frC)
            ref = tv.tv_to_dense(fr_c, var_for_c(c))
            err = max(err, np.linalg.norm(res[c] - ref))
        return None if err < 1e-10 else 'differs from per-base-point reference by %.2e' % err
    return oracle
run('tv_to_dense', 'frame C=(3,), variations unstacked: result vs per-c reference', lambda: tv.tv_to_dense(frC, var), 'x', oracle=per_c(lambda c: var))
run('tv_to_dense', 'frame C=(3,), variations C=(1,): result vs per-c reference', lambda: tv.tv_to_dense(frC, vC1), 'x',
    oracle=per_c(lambda c: tuple(tuple(core[0] for core in store) for store in vC1)))
# 3. t3_inner_product / t3_mult / t3_scale stack broadcast
xc1, xc3 = X(C=(1,), seed=4), X(C=(3,), seed=6)
run('t3_inner_product', 'C=(1,) vs C=(3,)', lambda: la.t3_inner_product(xc1, xc3), 'stack',
    oracle=lambda o: None if np.allclose(o, np.sum(conv.t3_to_dense(xc1) * conv.t3_to_dense(xc3), axis=(1, 2, 3))) else 'differs from broadcast reference')
run('t3_inner_product', 'C=(2,) vs C=(3,)', lambda: la.t3_inner_product(X(C=(2,), seed=4), xc3), 'stack')
run('t3_inner_product', 'd=3 vs d=2', lambda: la.t3_inner_product(x, x2), r'\bd\b|length|x\b|y\b',
    oracle=lambda o: 'returned a value of shape %s for tensors of orders 3 and 2' % (np.asarray(o).shape,))
run('t3_mult', 'C=(1,) vs C=(3,)', lambda: la.t3_mult(xc1, xc3), 'stack')
# 4. t3_to_dense: wrong tuple lengths
run('t3_to_dense', 'tucker_cores has 2 cores, tt_cores 3', lambda: conv.t3_to_dense((x[0][:2], x[1])), r'cores|length|d\b',
    oracle=lambda o: 'returned shape %s: the extra TT core is silently dropped' % (o.shape,))
# 5. tv_probe stack traps
import t3toolbox.backend.probing as P
frame, vr = t3_orthogonal_representations(x)
run('tv_probe', 'baseline', lambda: P.tv_probe(frame, vr, w), 'x')
frC, vC = t3_orthogonal_representations(X(C=(3,), seed=2))
run('tv_probe', 'frame C=(3,), variations C=(1,)', lambda: P.tv_probe(frC, vC1, w), r'stack|variations')
run('tv_probe', 'frame C=(3,), variations unstacked', lambda: P.tv_probe(frC, vr, w), r'stack|variations')
run('tv_probe', 'frame, variations swapped', lambda: P.tv_probe(vr, frame, w), r'frame|variations')
# 6. uniform: ragged point into ut3_apply; masks
ux = utc.t3_to_ut3(x)
ref = apply.t3_apply(x, w)
run('ut3_apply', 'ragged point (tucker_cores, tt_cores) passed as UT3Data: result vs t3_apply', lambda: uts.ut3_apply(x, w), 'x',
    oracle=lambda o: None if np.allclose(o, ref) else 'DIFFERS from t3_apply by %.2e' % np.abs(o - ref).max())
# garbage-padded supercore + float all-ones mask: phantom rank
ux_g = (np.where(ux[0] == 0, 7.0, ux[0]), np.where(ux[1] == 0, 7.0, ux[1]), ux[2], ux[3])   # garbage ONLY in the zero padding (randn real entries are never exactly 0)
run('ut3_apply', 'garbage in the padding, correct masks (should be masked out)', lambda: uts.ut3_apply(ux_g, w), 'mask',
    oracle=lambda o: None if np.allclose(o, ref) else 'garbage padding leaks: differs by %.2e' % np.abs(o - ref).max())
ones_masks = (np.ones_like(ux[3][0]), np.ones_like(ux[3][1]))
run('ut3_apply', 'garbage in the padding + all-True masks (phantom rank)', lambda: uts.ut3_apply((ux_g[0], ux_g[1], ux[2], ones_masks), w), 'mask',
    oracle=lambda o: None if np.allclose(o, ref) else 'wrong: differs from t3_apply by %.2e (masks claim padding is real)' % np.abs(o - ref).max())
run('ut3_apply', 'masks of wrong shape (d-1 rows)', lambda: uts.ut3_apply((ux[0], ux[1], ux[2], (ux[3][0][:2], ux[3][1])), w), r'mask')
# 7. d-1 tt cores in t3_apply
run('t3_apply', 'tt_cores has 2 cores, tucker_cores 3: result vs correct t3_apply', lambda: apply.t3_apply((x[0], x[1][:2]), w), r'tt_cores|cores|length',
    oracle=lambda o: None if np.allclose(o, ref) else 'WRONG: differs from correct t3_apply by %.2e' % np.abs(o - ref).max())
bad_masks = (ux[0], ux[1], ux[2], (np.ones_like(ux[3][0], dtype=float), ux[3][1]))
run('ut3_apply', 'float all-ones tucker mask (not bool) on clean padding: result vs baseline', lambda: uts.ut3_apply(bad_masks, w), 'mask',
    oracle=lambda o: None if np.allclose(o, ref) else 'differs by %.2e' % np.abs(o - ref).max())
import jax.numpy as jnp
jm = (ux[0], ux[1], ux[2], (jnp.asarray(ux[3][0]), jnp.asarray(ux[3][1])))
run('ut3_apply', 'jax-array masks (documented HOST-only), eager call: result vs baseline', lambda: uts.ut3_apply(jm, w), 'mask',
    oracle=lambda o: None if np.allclose(o, ref, atol=1e-4) else 'differs by %.2e' % np.abs(np.asarray(o) - ref).max())
if __name__ == '__main__': dump()
