"""PROTOTYPE: extra probes behind E_mistake_replay.md (false positives, grammar gaps, awkward messages).
Run: PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python dev/validator/prototype/replay_extras.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shapespec import match_shapes, Struct
from contracts import *
from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

def X(shape=(4, 5, 6), ur=(2, 3, 2), tr=(1, 2, 2, 1), C=(), seed=0):
    np.random.seed(seed); return t3_corewise_randn(shape, ur, tr, C)
def show(label, f):
    try:
        print('%-62s -> OK %r' % (label, f()))
    except Exception as e:
        print('%-62s -> %s: %s' % (label, type(e).__name__, str(e)[:330]))
x = X(); w = [np.random.RandomState(1).randn(3, n) for n in (4, 5, 6)]
frame, var = t3_orthogonal_representations(x)
frC, vC = t3_orthogonal_representations(X(C=(3,), seed=2))
frC2, vC2 = t3_orthogonal_representations(X(C=(2,), seed=2))
Kst = lambda v, k: tuple(tuple(np.stack([c] * k) for c in cs) for cs in v)

print('--- the broadcast contract for the variations (what tv_to_dense really accepts)')
show('frame C=(3,), variations C=(2,) (wrong), broadcast', lambda: match_shapes('tv_to_dense', frame=(frC, FRAME), variations=(vC2, VARIATIONS_BCAST)))
show('frame C=(3,), variations C=(3,) (right), broadcast', lambda: match_shapes('tv_to_dense', frame=(frC, FRAME), variations=(vC, VARIATIONS_BCAST)))
show('variations of another base point (nU 2->3?), broadcast', lambda: match_shapes('tv_to_dense', frame=(frame, FRAME), variations=(t3_orthogonal_representations(X(ur=(2, 2, 2), tr=(1, 3, 3, 1), seed=9))[1], VARIATIONS_BCAST)))
show('tangent stack K=(4,) on frame C=(), broadcast contract', lambda: match_shapes('tv_probe', frame=(frame, FRAME), variations=(Kst(var, 4), VARIATIONS_BCAST), ww=(w, WW), given={'len_F_in': 0}))
show('tangent stack K=(4,) on frame C=(), strict contract', lambda: match_shapes('tv_probe', frame=(frame, FRAME), variations=(Kst(var, 4), VARIATIONS), ww=(w, WW), given={'len_F_in': 0}))
show('K=(4,), frame C=(3,), strict (right)', lambda: match_shapes('tv_probe', frame=(frC, FRAME), variations=(Kst(vC, 4), VARIATIONS), ww=(w, WW), given={'len_F_in': 0}))

print('--- the entries index: what the signature accepts (arrays, integers, nested lists)')
INDEXC = INDEX
show('index = 3 integer arrays W=(2,)', lambda: match_shapes('t3_entries', x=(x, T3), index=((np.array([0, 1]),) * 3, INDEXC)))
show('index = 3 python ints (W=())', lambda: match_shapes('t3_entries', x=(x, T3), index=((0, 1, 2), INDEXC)))
show('index = 3 nested lists [[0,1],[1,0]] (W=(2,2))', lambda: match_shapes('t3_entries', x=(x, T3), index=(([[0, 1], [1, 0]],) * 3, INDEXC)))
show('index = 3 float arrays', lambda: match_shapes('t3_entries', x=(x, T3), index=((np.array([0., 1.]),) * 3, INDEXC)))
show('index = 3 bool arrays', lambda: match_shapes('t3_entries', x=(x, T3), index=((np.array([True, False]),) * 3, INDEXC)))
show('index = one (3,2) array instead of 3 members', lambda: match_shapes('t3_entries', x=(x, T3), index=(np.zeros((3, 2), int), INDEXC)))

print('--- stores of one frame with different stacks')
frmix = (tuple(c[0] for c in frC[0]),) + tuple(frC[1:])
show('frame: D unstacked, U/L/R stacked C=(3,)', lambda: match_shapes('f', frame=(frmix, FRAME)))
frbad = (frC[0], frC[1], tuple(c[..., :1, :] for c in frC[2]), frC[3])
frL = (frame[0], frame[1], (frame[2][0][:, :1, :],) + tuple(frame[2][1:]), frame[3])
show('frame: L[0] has nD = 1 where D[0] says 2', lambda: match_shapes('f', frame=(frL, FRAME)))

print('--- jax and list inputs')
import jax.numpy as jnp
show('T3 of jax arrays', lambda: match_shapes('f', x=((tuple(jnp.asarray(c) for c in x[0]), tuple(jnp.asarray(c) for c in x[1])), T3)))
show('T3 with lists of cores', lambda: match_shapes('f', x=((list(x[0]), list(x[1])), T3)))
show('T3 passed as a dataclass-like object (not a tuple)', lambda: match_shapes('f', x=(type('O', (), {'data': x})(), T3)))
UTOK = (np.ones((3, 2, 6)), np.ones((3, 2, 2, 2)), (np.int64(4), 5, 6), (np.ones((3, 2), bool), np.ones((4, 2), bool)))
show('uniform point, shape tuple with numpy ints', lambda: match_shapes('f', x=(UTOK, UT3)))

print('--- awkward messages')
show('len=d+1 too short (tt_weights len d)', lambda: match_shapes('f', x0=(x, T3), weights=(((np.ones(2), np.ones(3), np.ones(2)), (np.ones(1), np.ones(2), np.ones(2))), WEIGHTS)))
show('swapped T3 with C=(2,)', lambda: match_shapes('f', x=((X(C=(2,))[1], X(C=(2,))[0]), T3)))
show('uniform point with N=6 < max(shape)=9 (not expressible)', lambda: match_shapes('f', x=((UTOK[0], UTOK[1], (4, 5, 9), UTOK[3]), UT3)))
show('uniform point with a mask of a different rank width than the supercore', lambda: match_shapes('f', x=((UTOK[0], UTOK[1], UTOK[2], (np.ones((3, 3), bool), UTOK[3][1])), UT3)))
show('uniform point with n inconsistent between the two supercores', lambda: match_shapes('f', x=((UTOK[0], np.ones((3, 2, 2, 5)), UTOK[2], UTOK[3]), UT3)))
show('two args with the same d symbol but different d', lambda: match_shapes('f', a=(x, T3), b=(X(shape=(4, 5), ur=(2, 3), tr=(1, 2, 1)), T3)))
show('negative control: wrong mode order (4,6,5) for y', lambda: match_shapes('t3_add', x=(x, T3), y=(X(shape=(4, 6, 5), seed=3), T3_Y)))
show('equal mode sizes in the wrong ORDER (5,5,5) vs (5,5,5)? n/a: nominal swap of modes 1<->2 of a (5,5,5)', lambda: match_shapes('t3_add', x=(X(shape=(5, 5, 5)), T3), y=(X(shape=(5, 5, 5), seed=3), T3_Y)))
