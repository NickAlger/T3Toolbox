"""Run: PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python dev/validator/experiments/exp_mistakes.py
Feeds plausible mistakes to backend functions on raw .data tuples. Prints a record per mistake."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import run, dump, RESULTS
import t3toolbox.backend.probing as probing, t3toolbox.backend.apply as apply, t3toolbox.backend.entries as entries
import t3toolbox.backend.t3_linalg as la, t3toolbox.backend.t3_conversions as conv
import t3toolbox.backend.tv_operations as tv, t3toolbox.backend.fv_conversions as fvc
import t3toolbox.backend.t3_operations as ops, t3toolbox.backend.ut3_sampling as uts, t3toolbox.backend.ut3_conversions as utc
from t3toolbox.backend.t3_constructors import t3_corewise_randn

def X(shape=(4, 5, 6), ur=(2, 3, 2), tr=(1, 2, 2, 1), C=(), seed=0):
    np.random.seed(seed); return t3_corewise_randn(shape, ur, tr, C)
def ww(Ns=(4, 5, 6), W=(3,), seed=1):
    np.random.seed(seed); return [np.random.randn(*W, n) for n in Ns]
x = X(); w = ww()

# ---------------- t3_probe (probing.py) ----------------
G = 't3_probe'
run(G, 'baseline (correct call)', lambda: probing.t3_probe(x, w), 'x')
run(G, 'ww has d-1=2 vectors (wrong tuple length)', lambda: probing.t3_probe(x, w[:2]), r'\bww\b|input jets')
run(G, 'ww[1] has width 7, mode size is 5', lambda: probing.t3_probe(x, [w[0], ww((7,), (3,))[0], w[2]]), r'\bww\b|ww\[1\]|input jets')
run(G, 'ww[1] has W=(4,), others W=(3,)', lambda: probing.t3_probe(x, [w[0], ww((5,), (4,))[0], w[2]]), r'\bww\b|ww\[1\]|input jets')
run(G, 'ww[1] has W=(1,), others W=(3,) (size-1 would broadcast)', lambda: probing.t3_probe(x, [w[0], ww((5,), (1,))[0], w[2]]), r'\bww\b|ww\[1\]|input jets')
run(G, 'x = (tt_cores, tucker_cores) swapped', lambda: probing.t3_probe((x[1], x[0]), w), r'\bx\b|tucker|point')
xb = list(x[1]); xb[1] = np.random.RandomState(0).randn(5, 3, 2)  # leading rank 5, should be 2
run(G, 'tt_cores[1] leading rank 5 != 2 (bond mismatch)', lambda: probing.t3_probe((x[0], tuple(xb[:1] + [xb[1]] + xb[2:])), w), r'rank|bond|tt_cores|\bx\b|\bR\b|\bL\b')
xs = X(C=(2,)); 
r = run(G, 'x stacked C=(2,); ww given C+W=(2,3) instead of W=(3,): read as W=(2,3)', lambda: probing.t3_probe(xs, [np.random.RandomState(2).randn(2, 3, n) for n in (4, 5, 6)]), r'stack')
xs3 = X(C=(3,)); w3 = ww(W=(3,))
run(G, 'C=(3,) and W=(3,): user passes W+C vs C+W (equal sizes, order is undetectable)', lambda: probing.t3_probe(xs3, w3), 'stack', oracle=lambda o: None)
# oracle for a correct stacked probe: z_i[w,c,:]
def oracle_probe_stack(o):
    z = o; x3 = xs3; # compare mode-0 vector at (w,c) with dense
    d = conv.t3_to_dense(x3)   # (3,4,5,6) = C+shape
    w_ = w3
    ref = np.einsum('cabc_->', d) if False else None
    zz = np.einsum('cijk,wj,wk->wci', d, w_[1], w_[2])
    return None if np.allclose(z[0], zz) else 'z[0] != dense reference'
run(G, 'baseline stacked C=(3,), W=(3,): output order W+C (reference check)', lambda: probing.t3_probe(xs3, w3), 'x', oracle=oracle_probe_stack)

# ---------------- t3_apply / t3_entries ----------------
G = 't3_apply'
run(G, 'ww mode-1 width 7 != 5', lambda: apply.t3_apply(x, [w[0], ww((7,), (3,))[0], w[2]]), r'\bww\b|ww\[1\]|input jets')
run(G, 'ww has 4 vectors for d=3', lambda: apply.t3_apply(x, w + [w[0]]), r'\bww\b|input jets')
G = 't3_entries'
run(G, 'index has 2 members for d=3', lambda: entries.t3_entries(x, (np.array([0, 1]), np.array([1, 2]))), r'index')
run(G, 'index out of range (mode 0 has size 4; value 9)', lambda: entries.t3_entries(x, (np.array([9, 1]), np.array([1, 2]), np.array([0, 0]))), r'index|range|bound',
    oracle=lambda o: 'silently returned a value for an invalid entry' )
run(G, 'index members of different W: (2,) vs (3,)', lambda: entries.t3_entries(x, (np.array([0, 1]), np.array([1, 2, 3]), np.array([0, 0]))), r'index')
run(G, 'index members W=(1,) vs (2,) (broadcastable)', lambda: entries.t3_entries(x, (np.array([0]), np.array([1, 2]), np.array([0, 0]))), r'index')

# ---------------- t3_linalg: t3_add / t3_inner_product, t3_conversions: to_dense ----------------
G = 't3_add'
y = X(seed=5)
run(G, 'mode sizes differ: (4,5,6) + (4,5,7)', lambda: la.t3_add(x, X(shape=(4, 5, 7), seed=5)), r'shape|mode|\bx\b|\by\b')
run(G, 'different d: 3 modes + 2 modes', lambda: la.t3_add(x, X(shape=(4, 5), ur=(2, 3), tr=(1, 2, 1), seed=5)), r'length|\bd\b|\bx\b|\by\b')
def add_oracle(o):
    ref = conv.t3_to_dense(x) + conv.t3_to_dense(X(C=(3,), seed=6))
    return None if np.allclose(conv.t3_to_dense(o), ref) else 'sum != dense x+y with y broadcast over stack'
run(G, 'x unstacked + y stacked C=(3,)', lambda: la.t3_add(x, X(C=(3,), seed=6)), r'stack', oracle=add_oracle)
run(G, 'x stacked C=(1,) + y stacked C=(3,) (size-1 broadcast)', lambda: la.t3_add(X(C=(1,), seed=4), X(C=(3,), seed=6)), r'stack',
    oracle=lambda o: None if np.allclose(conv.t3_to_dense(o), conv.t3_to_dense(X(C=(1,), seed=4)) + conv.t3_to_dense(X(C=(3,), seed=6))) else 'sum != dense broadcast')
run(G, 'x stacked C=(2,) + y stacked C=(3,)', lambda: la.t3_add(X(C=(2,), seed=4), X(C=(3,), seed=6)), r'stack')
run(G, 'y = (tt_cores, tucker_cores) swapped', lambda: la.t3_add(x, (y[1], y[0])), r'\by\b|tucker|swap')
G = 't3_inner_product'
run(G, 'mode sizes differ (4,5,6) vs (4,5,7)', lambda: la.t3_inner_product(x, X(shape=(4, 5, 7), seed=5)), r'shape|mode|\bx\b|\by\b')
run(G, 'baseline vs dense', lambda: la.t3_inner_product(x, y), 'x', oracle=lambda o: None if np.allclose(o, np.sum(conv.t3_to_dense(x) * conv.t3_to_dense(y))) else 'wrong inner product')
G = 't3_to_dense'
xr = (x[0], (x[1][0], np.random.RandomState(0).randn(3, 3, 2), x[1][2]))   # leading rank 3 != 2
run(G, 'tt_cores[1] leading rank 3 != 2', lambda: conv.t3_to_dense(xr), r'rank|tt_cores|bond')
run(G, 'tucker_cores[1] has n=4, tt_cores[1] has n=3 (Tucker rank mismatch)', lambda: conv.t3_to_dense(((x[0][0], np.ones((4, 5)), x[0][2]), x[1])), r'rank|tucker|n_|bond')

# ---------------- tv_operations / fv_conversions ----------------
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations
frame, var = t3_orthogonal_representations(x)
G = 'tv_to_dense'
run(G, 'baseline', lambda: tv.tv_to_dense(frame, var), 'frame')
run(G, 'frame and variations swapped', lambda: tv.tv_to_dense(var, frame), r'frame|variations')
run(G, 'frame has 3 stores (D,U,L) not 4 (wrong tuple length)', lambda: tv.tv_to_dense(frame[:3], var), r'frame|stores|unpack')
y2 = X(shape=(4, 5, 6), ur=(2, 2, 2), tr=(1, 3, 3, 1), seed=9)
fr2, var2 = t3_orthogonal_representations(y2)
run(G, 'variations from a different base point (other ranks)', lambda: tv.tv_to_dense(frame, var2), r'frame|variations|rank')
def two_stack(): 
    return t3_orthogonal_representations(X(C=(3,), seed=2))
frC, vC = two_stack()
run(G, 'frame C=(3,), variations unstacked (K+C=() vs C=(3,))', lambda: tv.tv_to_dense(frC, var), r'stack|frame|variations')
frC1, vC1 = t3_orthogonal_representations(X(C=(1,), seed=2))
run(G, 'frame C=(3,), variations C=(1,) (size-1 broadcast)', lambda: tv.tv_to_dense(frC, vC1), r'stack|frame|variations')
G = 'tv_retract'
run(G, 'frame and variations swapped', lambda: tv.tv_retract(var, frame), r'frame|variations')
run(G, 'variations from other base point', lambda: tv.tv_retract(frame, var2), r'frame|variations|rank')
G = 'fv_to_t3'
run(G, 'index=(True, 7) out of range (d=3)', lambda: fvc.fv_to_t3((True, 7), frame, var), r'index')
run(G, 'frame/variations swapped', lambda: fvc.fv_to_t3((True, 0), var, frame), r'frame|variations')
run(G, 'index as bare int 0 (not a (bool,int) pair)', lambda: fvc.fv_to_t3(0, frame, var), r'index')

# ---------------- t3_operations ----------------
G = 't3_absorb_weights'
tw = tuple(np.ones(r) for r in (2, 3, 2)); ttw = tuple(np.ones(r) for r in (1, 2, 2, 1))
run(G, 'baseline', lambda: ops.t3_absorb_weights(x, (tw, ttw)), 'weights')
run(G, 'tt_weights len d (3) instead of d+1 (4)', lambda: ops.t3_absorb_weights(x, (tw, ttw[:3])), r'weights|len')
run(G, 'tucker_weights[1] has length 4, edge is 3', lambda: ops.t3_absorb_weights(x, ((tw[0], np.ones(4), tw[2]), ttw)), r'weights|len')
run(G, 'weights swapped (tt, tucker)', lambda: ops.t3_absorb_weights(x, (ttw, tw)), r'weights')
G = 't3_concatenate'
run(G, 'seam rank mismatch', lambda: ops.t3_concatenate([x, X(shape=(4,), ur=(2,), tr=(2, 1), seed=3)]), r'rank|seam|concat')

# ---------------- uniform: ut3_probe / ut3_apply ----------------
ux = utc.t3_to_ut3(x)
G = 'ut3_probe/apply'
run(G, 'baseline ut3_apply ragged ww', lambda: uts.ut3_apply(ux, w), 'x')
run(G, 'ww[1] width 7 != 5', lambda: uts.ut3_apply(ux, [w[0], ww((7,), (3,))[0], w[2]]), r'\bww\b|ww\[1\]|input jets|sample')
run(G, 'ww has 2 vectors for d=3', lambda: uts.ut3_apply(ux, w[:2]), r'\bww\b|input jets|sample')
run(G, 'packed ww with wrong N (7, supercore N=6)', lambda: uts.ut3_apply(ux, np.zeros((3, 3, 7))), r'\bww\b|input jets|sample|packed')
run(G, 'packed ww with leading axis 2 != d=3', lambda: uts.ut3_apply(ux, np.zeros((2, 3, 6))), r'\bww\b|input jets|sample|packed')
bad_masks = (ux[0], ux[1], ux[2], (np.ones_like(ux[3][0], dtype=float), ux[3][1]))
run(G, 'masks given as float array not bool', lambda: uts.ut3_apply(bad_masks, w), r'mask')
import jax.numpy as jnp
jm = (ux[0], ux[1], ux[2], (jnp.asarray(ux[3][0]), jnp.asarray(ux[3][1])))
run(G, 'masks are jax arrays (must be host numpy)', lambda: uts.ut3_apply(jm, w), r'mask|host')
run(G, 'uniform point passed to ragged t3_apply', lambda: apply.t3_apply(ux, w), r'uniform|ragged|ut3')
run(G, 'ragged point passed to uniform ut3_apply', lambda: uts.ut3_apply(x, w), r'uniform|ragged|ragged|point')
if __name__ == '__main__': dump()
