"""PROTOTYPE replay: every plausible mistake of dev/validator/experiments/exp_mistakes.py and exp_followups.py, checked
against the shape contracts (contracts.py) with `shapespec.match_shapes`. The library function is NOT called with the bad
input: only the contract is. Inputs are rebuilt as in the experiments (same seeds).

Run: PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python \
         dev/validator/prototype/replay_mistakes.py > dev/validator/prototype/replay_mistakes.out.txt
Also writes dev/validator/prototype/replay_rows.json (the rows E_mistake_replay.md is built from).
"""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shapespec import match_shapes, Struct
import contracts as K_
from contracts import (T3, T3_Y, FRAME, VARIATIONS, VARIATIONS_BCAST, WW, WW_PACKED, INDEX, WEIGHTS, FV_INDEX, UT3,
                       UT3_NO_TAGS)
from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations
import t3toolbox.backend.ut3_conversions as utc

# ---------------------------------------------------------------- inputs, as in the experiments
def X(shape=(4, 5, 6), ur=(2, 3, 2), tr=(1, 2, 2, 1), C=(), seed=0):
    np.random.seed(seed); return t3_corewise_randn(shape, ur, tr, C)

def ww(Ns=(4, 5, 6), W=(3,), seed=1):
    np.random.seed(seed); return [np.random.randn(*W, n) for n in Ns]

x = X(); w = ww(); y = X(seed=5)
x2 = X(shape=(4, 5), ur=(2, 3), tr=(1, 2, 1), seed=5)
xc1, xc2, xc3 = X(C=(1,), seed=4), X(C=(2,), seed=4), X(C=(3,), seed=6)
frame, var = t3_orthogonal_representations(x)
y2 = X(shape=(4, 5, 6), ur=(2, 2, 2), tr=(1, 3, 3, 1), seed=9)
fr2, var2 = t3_orthogonal_representations(y2)
frC, vC = t3_orthogonal_representations(X(C=(3,), seed=2))
frC1, vC1 = t3_orthogonal_representations(X(C=(1,), seed=2))
tw = tuple(np.ones(r) for r in (2, 3, 2)); ttw = tuple(np.ones(r) for r in (1, 2, 2, 1))
ux = utc.t3_to_ut3(x)
ux_g = (np.where(ux[0] == 0, 7.0, ux[0]), np.where(ux[1] == 0, 7.0, ux[1]), ux[2], ux[3])
ones_masks = (np.ones_like(ux[3][0]), np.ones_like(ux[3][1]))
xb = list(x[1]); xb[1] = np.random.RandomState(0).randn(5, 3, 2)
xr = (x[0], (x[1][0], np.random.RandomState(0).randn(3, 3, 2), x[1][2]))
LEN0 = {'len_F_in': 0}

# ---------------------------------------------------------------- the calls (one per function)
def probe(x_, ww_): return match_shapes('t3_probe', x=(x_, T3), ww=(ww_, WW), given=LEN0)
def apply_(x_, ww_): return match_shapes('t3_apply', x=(x_, T3), ww=(ww_, WW), given=LEN0)
def entries(x_, ix): return match_shapes('t3_entries', x=(x_, T3), index=(ix, INDEX))
def binary(name, x_, y_): return match_shapes(name, x=(x_, T3), y=(y_, T3_Y))
def todense(x_): return match_shapes('t3_to_dense', x=(x_, T3))
def tvdense(f, v, contract=VARIATIONS): return match_shapes('tv_to_dense', frame=(f, FRAME), variations=(v, contract))
def tvretract(f, v, contract=VARIATIONS): return match_shapes('tv_retract', frame=(f, FRAME), variations=(v, contract))
def fvt3(i, f, v): return match_shapes('fv_to_t3', index=(i, FV_INDEX), frame=(f, FRAME), variations=(v, VARIATIONS))
def tvprobe(f, v, w_): return match_shapes('tv_probe', frame=(f, FRAME), variations=(v, VARIATIONS), ww=(w_, WW), given=LEN0)
def absorb(x_, wt): return match_shapes('t3_absorb_weights', x0=(x_, T3), weights=(wt, WEIGHTS))
def ut3apply(p, w_, ctr=UT3):
    ragged = isinstance(w_, (list, tuple))
    kw = dict(ww=(w_, WW if ragged else WW_PACKED), given=dict(LEN0))
    if ragged and isinstance(p, tuple) and len(p) == 4:
        kw['given']['N_i'] = tuple(p[2])        # the static `shape` of the uniform point is the N_i: host-side glue
    return match_shapes('ut3_apply', x=(p, ctr), **kw)

# ---------------------------------------------------------------- the cases
# (id, function, mistake, today-class, today-message (trimmed), arg regex, element regex or None, call)
# today-class: SW silent-wrong, SR silent-right (accepted), OP opaque/deep error, GE good error, CT control (correct input)
CASES = []
def case(fn, mistake, today, msg, arg, elm, call, control=False):
    CASES.append(dict(id=len(CASES) + 1, fn=fn, mistake=mistake, today=today, msg=msg, arg=arg, elm=elm, call=call,
                      control=control))

case('t3_probe', 'correct call', 'CT', '', None, None, lambda: probe(x, w), True)
case('t3_probe', 'ww has d-1 = 2 vectors', 'OP', 'IndexError: tuple index out of range (depth 6)', 'ww', None, lambda: probe(x, w[:2]))
case('t3_probe', 'x = (tt_cores, tucker_cores) swapped', 'OP', 'IndexError: tuple index out of range (depth 6)', 'x', r'tucker_cores|tt_cores', lambda: probe((x[1], x[0]), w))
case('t3_probe', 'tt_cores[1] leading rank 5, should be 2', 'OP', "ValueError: Size of label 'a' for operand 1 (2) does not match previous terms (5) (depth 11, numpy)", 'x', r'tt_cores\[1\]', lambda: probe((x[0], (xb[0], xb[1], xb[2])), w))
case('t3_probe', 'ww[1] has width 7, mode size 5', 'GE', 'ValueError: sampling_variables: every input must have its mode size N_i, read off D[1]: w[1] has shape (3, 7), where N_1 = 5', 'ww', r'ww\[1\]', lambda: probe(x, [w[0], ww((7,), (3,))[0], w[2]]))
case('t3_probe', 'ww[1] has W=(4,), others W=(3,)', 'GE', 'ValueError: ... must have the sample stack W, read off w[0]: w[1] has shape (4, 5), where W = (3,) ...', 'ww', r'ww\[1\]', lambda: probe(x, [w[0], ww((5,), (4,))[0], w[2]]))
case('t3_probe', 'ww[1] has W=(1,), others W=(3,) (size 1: would broadcast)', 'GE', 'ValueError: same message (engine requires equal W)', 'ww', r'ww\[1\]', lambda: probe(x, [w[0], ww((5,), (1,))[0], w[2]]))
case('t3_probe', 'C=(2,); ww given as C+W = (2,3) instead of W = (3,)', 'SR', 'silent: read as W=(2,3); output (2,3,2,N)', 'ww', None, lambda: probe(X(C=(2,)), [np.random.RandomState(2).randn(2, 3, n) for n in (4, 5, 6)]))
case('t3_probe', 'C=(3,), W=(3,): W/C order (equal sizes)', 'SR', 'silent: output (3,3,N), indistinguishable', 'ww', None, lambda: probe(X(C=(3,)), ww(W=(3,))))
case('t3_probe', 'correct stacked call C=(3,), W=(3,)', 'CT', '', None, None, lambda: probe(X(C=(3,)), ww(W=(3,))), True)
case('t3_apply', 'correct call', 'CT', '', None, None, lambda: apply_(x, w), True)
case('t3_apply', 'ww[1] has width 7, mode size 5', 'GE', 'ValueError: ... mode size N_i, read off D[1]: w[1] has shape (3, 7), where N_1 = 5', 'ww', r'ww\[1\]', lambda: apply_(x, [w[0], ww((7,), (3,))[0], w[2]]))
case('t3_apply', 'ww has 4 vectors for d=3', 'OP', 'IndexError: tuple index out of range (depth 4)', 'ww', None, lambda: apply_(x, w + [w[0]]))
case('t3_apply', 'tt_cores has 2 cores, tucker_cores 3', 'SW', 'silent, WRONG: z differs from the correct value by 1.0e2', 'x', r'tt_cores', lambda: apply_((x[0], x[1][:2]), w))
case('t3_entries', 'correct call', 'CT', '', None, None, lambda: entries(x, (np.array([0, 1]), np.array([1, 2]), np.array([0, 0]))), True)
case('t3_entries', 'index has 2 members, d=3', 'GE', 'ValueError: sampling_variables: the entries index has one member per mode, d = 3; got 2', 'index', None, lambda: entries(x, (np.array([0, 1]), np.array([1, 2]))))
case('t3_entries', 'index value 9, mode size 4', 'OP', 'IndexError: index 9 is out of bounds for axis 1 with size 4 (numpy; jax would clip)', 'index', None, lambda: entries(x, (np.array([9, 1]), np.array([1, 2]), np.array([0, 0]))))
case('t3_entries', 'index members W=(2,) vs (3,)', 'GE', 'ValueError: index[1] has shape (3,), where index[0] has (2,): ... one shape W, exactly', 'index', r'index\[1\]', lambda: entries(x, (np.array([0, 1]), np.array([1, 2, 3]), np.array([0, 0]))))
case('t3_entries', 'index members W=(1,) vs (2,)', 'GE', 'ValueError: same message (not broadcast)', 'index', r'index\[1\]', lambda: entries(x, (np.array([0]), np.array([1, 2]), np.array([0, 0]))))
case('t3_add', 'correct call', 'CT', '', None, None, lambda: binary('t3_add', x, y), True)
case('t3_add', 'mode sizes (4,5,6) + (4,5,7)', 'OP', 'ValueError: all the input array dimensions except for the concatenation axis must match exactly ... (depth 3, numpy)', 'y', r'tucker_cores\[2\]|tt_cores', lambda: binary('t3_add', x, X(shape=(4, 5, 7), seed=5)))
case('t3_add', 'd = 3 + d = 2', 'SW', 'silent, WRONG: returns a T3 with 2 Tucker and 2 TT cores (zip truncation)', 'y', None, lambda: binary('t3_add', x, x2))
case('t3_add', 'x unstacked + y stacked C=(3,)', 'GE?', 'ValueError: stack_shape mismatch: () vs (3,) (names neither function nor argument)', 'y', None, lambda: binary('t3_add', x, xc3))
case('t3_add', 'x stacked C=(1,) + y stacked C=(3,)', 'GE?', 'ValueError: stack_shape mismatch: (1,) vs (3,)', 'y', None, lambda: binary('t3_add', xc1, xc3))
case('t3_add', 'x stacked C=(2,) + y stacked C=(3,)', 'GE?', 'ValueError: stack_shape mismatch: (2,) vs (3,)', 'y', None, lambda: binary('t3_add', xc2, xc3))
case('t3_add', 'y = (tt_cores, tucker_cores) swapped', 'OP', 'ValueError: stack_shape mismatch: () vs (1,) (misleading)', 'y', r'tucker_cores|tt_cores', lambda: binary('t3_add', x, (y[1], y[0])))
case('t3_inner_product', 'correct call', 'CT', '', None, None, lambda: binary('t3_inner_product', x, y), True)
case('t3_inner_product', 'mode sizes (4,5,6) vs (4,5,7)', 'OP', 'ValueError: operands could not be broadcast together with remapped shapes ... (numpy einsum)', 'y', r'tucker_cores\[2\]|tt_cores', lambda: binary('t3_inner_product', x, X(shape=(4, 5, 7), seed=5)))
case('t3_inner_product', 'd = 3 vs d = 2', 'SW', 'silent, WRONG: returns a scalar for tensors of orders 3 and 2', 'y', None, lambda: binary('t3_inner_product', x, x2))
case('t3_inner_product', 'stacks C=(1,) vs (3,)', 'GE?', 'ValueError: stack_shape mismatch: (1,) vs (3,)', 'y', None, lambda: binary('t3_inner_product', xc1, xc3))
case('t3_inner_product', 'stacks C=(2,) vs (3,)', 'GE?', 'ValueError: stack_shape mismatch: (2,) vs (3,)', 'y', None, lambda: binary('t3_inner_product', xc2, xc3))
case('t3_mult', 'stacks C=(1,) vs (3,)', 'GE?', 'ValueError: stack_shape mismatch: (1,) vs (3,)', 'y', None, lambda: binary('t3_mult', xc1, xc3))
case('t3_to_dense', 'correct call', 'CT', '', None, None, lambda: todense(x), True)
case('t3_to_dense', 'tt_cores[1] leading rank 3, should be 2', 'OP', 'ValueError: cannot reshape array of size 30 into shape (2,10) (depth 3)', 'x', r'tt_cores\[1\]', lambda: todense(xr))
case('t3_to_dense', 'tucker n=4 (tucker_cores[1]) vs tt n=3', 'OP', 'ValueError: operands could not be broadcast together with remapped shapes ... (numpy einsum, depth 6)', 'x', r'tucker_cores\[1\]|tt_cores\[1\]', lambda: todense(((x[0][0], np.ones((4, 5)), x[0][2]), x[1])))
case('t3_to_dense', 'tucker_cores 2, tt_cores 3', 'SW', 'silent, WRONG: shape (4,5), the last TT core dropped', 'x', r'tt_cores|tucker_cores', lambda: todense((x[0][:2], x[1])))
case('tv_to_dense', 'correct call', 'CT', '', None, None, lambda: tvdense(frame, var), True)
case('tv_to_dense', 'frame and variations swapped', 'OP', 'ValueError: not enough values to unpack (expected 4, got 2)', 'frame', r'frame', lambda: tvdense(var, frame))
case('tv_to_dense', 'frame has 3 stores', 'OP', 'ValueError: not enough values to unpack (expected 4, got 3)', 'frame', r'frame', lambda: tvdense(frame[:3], var))
case('tv_to_dense', 'variations from another base point (ranks)', 'OP', 'ValueError: operands could not be broadcast together ... (numpy einsum, depth 7)', 'variations', r'V\[|H\[', lambda: tvdense(frame, var2))
case('tv_to_dense', 'frame C=(3,), variations unstacked', 'SR', 'silent, correct: tangent broadcast over C', 'variations', None, lambda: tvdense(frC, var))
case('tv_to_dense', 'frame C=(3,), variations C=(1,)', 'SR', 'silent, correct: tangent broadcast over C', 'variations', None, lambda: tvdense(frC, vC1))
case('tv_to_dense', 'FOR THE FALSE POSITIVE: frame C=(3,), variations unstacked, `broadcast` contract', 'SR', 'silent, correct', 'variations', None, lambda: tvdense(frC, var, VARIATIONS_BCAST), True)
case('tv_to_dense', 'FOR THE FALSE POSITIVE: frame C=(3,), variations C=(1,), `broadcast` contract', 'SR', 'silent, correct', 'variations', None, lambda: tvdense(frC, vC1, VARIATIONS_BCAST), True)
case('tv_to_dense', 'FOR THE FALSE POSITIVE: swapped, `broadcast` contract (still caught?)', 'OP', 'not enough values to unpack', 'frame', r'frame', lambda: tvdense(var, frame, VARIATIONS_BCAST))
case('tv_retract', 'correct call', 'CT', '', None, None, lambda: tvretract(frame, var), True)
case('tv_retract', 'frame and variations swapped', 'OP', 'ValueError: not enough values to unpack (expected 4, got 2)', 'frame', r'frame', lambda: tvretract(var, frame))
case('tv_retract', 'variations from another base point', 'OP', 'ValueError: numpy concatenate error from tv_to_t3 (depth 3)', 'variations', r'V\[|H\[', lambda: tvretract(frame, var2))
case('fv_to_t3', 'correct call', 'CT', '', None, None, lambda: fvt3((True, 1), frame, var), True)
case('fv_to_t3', 'index = (True, 7), d=3', 'OP', 'IndexError: tuple index out of range (depth 2)', 'index', None, lambda: fvt3((True, 7), frame, var))
case('fv_to_t3', 'frame/variations swapped', 'OP', 'ValueError: not enough values to unpack (expected 4, got 2)', 'frame', r'frame', lambda: fvt3((True, 0), var, frame))
case('fv_to_t3', 'index as a bare int 0', 'OP', 'TypeError: cannot unpack non-iterable int object', 'index', None, lambda: fvt3(0, frame, var))
case('tv_probe', 'correct call, K=()', 'CT', '', None, None, lambda: tvprobe(frame, var, w), True)
case('tv_probe', 'frame C=(3,), variations C=(1,)', 'GE', 'ValueError: sampling_variables: the directions must share one stack of directions K and the frame\'s stack C: V[0] has shape (1, 2, 4) ...', 'variations', r'V\[0\]', lambda: tvprobe(frC, vC1, w))
case('tv_probe', 'frame C=(3,), variations unstacked', 'GE', 'ValueError: same message, V[0] has shape (2, 4)', 'variations', r'V\[0\]', lambda: tvprobe(frC, var, w))
case('tv_probe', 'frame, variations swapped', 'GE', 'ValueError: a corewise point has one form of a direction, the raw one: pass it as core_directions, not variations', 'frame', r'frame', lambda: tvprobe(var, frame, w))
case('t3_absorb_weights', 'correct call', 'CT', '', None, None, lambda: absorb(x, (tw, ttw)), True)
case('t3_absorb_weights', 'tt_weights len d = 3, not d+1 = 4', 'OP', 'IndexError: tuple index out of range (depth 2)', 'weights', r'tt_weights', lambda: absorb(x, (tw, ttw[:3])))
case('t3_absorb_weights', 'tucker_weights[1] length 4, edge is 3', 'OP', 'ValueError: operands could not be broadcast together ... (numpy einsum, depth 4)', 'weights', r'tucker_weights\[1\]', lambda: absorb(x, ((tw[0], np.ones(4), tw[2]), ttw)))
case('t3_absorb_weights', 'weights swapped (tt, tucker)', 'OP', 'ValueError: operands could not be broadcast together ... (numpy einsum)', 'weights', r'tucker_weights|tt_weights', lambda: absorb(x, (ttw, tw)))

def concat():
    # seam: x0's last TT rank (r_d = 1) must equal x1's first (2). A cross-family equality: the grammar has no way to say it.
    x1 = X(shape=(4,), ur=(2,), tr=(2, 1), seed=3)
    return match_shapes('t3_concatenate', x0=(x, T3), x1=(x1, t3_contract('b')), given={})
case('t3_concatenate', 'seam rank mismatch (x0 ends at rank 1, x1 starts at 2)', 'GE', 'ValueError: First and last TT-ranks inconsistent for concatenation. | 1 = x.tt_ranks[-1] != y.tt_ranks[0] = 2', 'x', None, concat)
# note for concat: x0 and x1 have different d, so the call above uses `d` for both and fails for the WRONG reason; replaced below
CASES.pop()
def concat2():
    t3a = Struct(tucker_cores='len=da, elm_shape=C+(na_i,Na_i)', tt_cores='len=da, elm_shape=C+(ra_i,na_i,ra_(i+1))')
    t3b = Struct(tucker_cores='len=db, elm_shape=C+(nb_i,Nb_i)', tt_cores='len=db, elm_shape=C+(rb_i,nb_i,rb_(i+1))')
    x1 = X(shape=(4,), ur=(2,), tr=(2, 1), seed=3)
    return match_shapes('t3_concatenate', x0=(x, t3a), x1=(x1, t3b))
case('t3_concatenate', 'seam rank mismatch (x0 ends at rank 1, x1 starts at 2)', 'GE', 'ValueError: First and last TT-ranks inconsistent for concatenation. | 1 = x.tt_ranks[-1] != y.tt_ranks[0] = 2', 'x', None, concat2)
def concat_ok():
    t3a = Struct(tucker_cores='len=da, elm_shape=C+(na_i,Na_i)', tt_cores='len=da, elm_shape=C+(ra_i,na_i,ra_(i+1))')
    t3b = Struct(tucker_cores='len=db, elm_shape=C+(nb_i,Nb_i)', tt_cores='len=db, elm_shape=C+(rb_i,nb_i,rb_(i+1))')
    return match_shapes('t3_concatenate', x0=(x, t3a), x1=(X(shape=(4,), ur=(2,), tr=(1, 1), seed=3), t3b))
case('t3_concatenate', 'correct call (seam ranks 1 and 1), contract WITHOUT the seam', 'CT', '', None, None, concat_ok, True)

case('ut3_apply', 'correct call, ragged ww', 'CT', '', None, None, lambda: ut3apply(ux, w), True)
case('ut3_apply', 'ww[1] has width 7, mode size 5', 'OP', 'ValueError: pack_vectors: N = 6 is below the width of vectors[1], 7 (depth 5)', 'ww', r'ww\[1\]', lambda: ut3apply(ux, [w[0], ww((7,), (3,))[0], w[2]]))
case('ut3_apply', 'ww has 2 vectors for d=3', 'GE', 'ValueError: the packed sample must have the frame\'s d and N: it has shape (2, 3, 6), where d = 3 and N = 6', 'ww', None, lambda: ut3apply(ux, w[:2]))
case('ut3_apply', 'packed ww, N = 7 but supercore N = 6', 'GE', 'ValueError: the packed sample must have the frame\'s d and N: it has shape (3, 3, 7), where d = 3 and N = 6', 'ww', None, lambda: ut3apply(ux, np.zeros((3, 3, 7))))
case('ut3_apply', 'packed ww, leading axis 2, d = 3', 'GE', 'ValueError: same message, shape (2, 3, 6)', 'ww', None, lambda: ut3apply(ux, np.zeros((2, 3, 6))))
case('ut3_apply', 'packed ww, correct (3,3,6), control', 'CT', '', None, None, lambda: ut3apply(ux, np.zeros((3, 3, 6))), True)
case('ut3_apply', 'masks of wrong shape (d-1 rows)', 'OP', 'ValueError: operands could not be broadcast together with shapes (2,3,1) (3,1,6) (depth 4)', 'x', r'tucker_mask|masks', lambda: ut3apply((ux[0], ux[1], ux[2], (ux[3][0][:2], ux[3][1])), w))
case('ut3_apply', 'float (non-bool) tucker mask on clean padding', 'SR', 'silent, correct on clean padding (HOST/bool enforced only under a jit trace)', 'x', r'tucker_mask', lambda: ut3apply((ux[0], ux[1], ux[2], (np.ones_like(ux[3][0], dtype=float), ux[3][1])), w))
import jax.numpy as jnp
case('ut3_apply', 'masks are jax arrays (must be host numpy), eager', 'SR', 'silent, correct (float32); enforced only under a jit trace', 'x', r'tucker_mask', lambda: ut3apply((ux[0], ux[1], ux[2], (jnp.asarray(ux[3][0]), jnp.asarray(ux[3][1]))), w))
case('ut3_apply', 'garbage in padding, correct masks', 'SR', 'silent, correct (the masks hide the garbage)', 'x', None, lambda: ut3apply(ux_g, w), True)
case('ut3_apply', 'garbage in padding + all-True masks (phantom rank)', 'SW', 'silent, WRONG: differs from t3_apply by 3.4e4', 'x', None, lambda: ut3apply((ux_g[0], ux_g[1], ux[2], ones_masks), w))
case('ut3_apply', 'ragged point (tucker_cores, tt_cores) passed as UT3Data', 'SR', 'silent, correct: the layer is inferred from the point', 'x', r'x', lambda: ut3apply(x, w))
case('t3_apply', 'uniform point passed to the ragged t3_apply', 'GE', "TypeError: t3_apply is the ragged layer's function: ... for a uniform object call ut3_sampling.ut3_apply", 'x', None, lambda: apply_(ux, w))


# ---------------------------------------------------------------- run
def trim(s, n=260):
    s = s.replace('\n', ' | ')
    return s if len(s) <= n else s[:n - 3] + '...'

rows = []
for c in CASES:
    try:
        b = c['call']()
        res = dict(caught=False, exc='', message='', bindings=repr(b)[:140])
    except Exception as e:
        res = dict(caught=True, exc=type(e).__name__, message=str(e), bindings='')
    msg = res['message']
    res['names_arg'] = bool(c['arg'] and re.search(r'\b%s\b' % c['arg'], msg)) if res['caught'] else None
    res['names_elm'] = (bool(re.search(c['elm'], msg)) if c['elm'] else None) if res['caught'] else None
    row = dict(id=c['id'], fn=c['fn'], mistake=c['mistake'], today=c['today'], today_msg=c['msg'], control=c['control'], **res)
    rows.append(row)
    status = ('CONTROL ' + ('PASSES' if not res['caught'] else 'REFUSED (false positive)')) if c['control'] else \
             ('CAUGHT' if res['caught'] else 'NOT CAUGHT')
    print('[%2d] %s | %s\n     %s%s' % (c['id'], c['fn'], c['mistake'], status,
          '' if not res['caught'] else '  %s  names-arg=%s names-element=%s\n     %s' % (
              res['exc'], res['names_arg'], res['names_elm'], trim(msg, 400))))
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'replay_rows.json'), 'w'), indent=1)
