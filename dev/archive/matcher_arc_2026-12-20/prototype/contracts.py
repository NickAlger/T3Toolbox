"""PROTOTYPE (dev/validator; not library code). The named shape contracts of the library's standard objects,
written for `shapespec.match_shapes`. Every contract cites the signature comment / docstring it was read from.

Naming of the variables (as in the signature comments): d = number of modes; C = the frame/core stack; W = the sample
stack; K = the tangent stack; F_in_i = the jet axes of the i-th input; N_i = mode size; n_i = Tucker rank (a T3's);
nD_i / nU_i = the down / up store's Tucker rank; r_i = TT rank; rL_i / rR_i = left / right TT ranks.
A second T3 in the same call (t3_add, ...) gets a renamed copy (`t3_contract('y')`): its ranks are its own, its d, C and
N_i are shared.
"""
import typing as typ
from shapespec import Struct

# --------------------------------------------------------------------------------------------------------------
# the point of the ragged layer: X = (tucker_cores, tt_cores)
#   backend/probing.py:54-55   x: the point: X, (tucker_cores, tt_cores), elm_shapes C+(nDi,Ni), C+(ri,nDi,r(i+1))
#   backend/t3_constructors.py:72-73  tucker_cores len=d, elm_shape=stack_shape+(ni,Ni);
#                                     tt_cores len=d, elm_shape=stack_shape+(rLi,ni,rR(i+1))
#   backend/t3_operations.py:329-331  weighted cores len=d, elm_shape=stack_shape+(ni, Ni) / +(ri, ni, r(i+1))
# --------------------------------------------------------------------------------------------------------------
T3 = Struct(tucker_cores='len=d, elm_shape=C+(n_i,N_i)',
            tt_cores='len=d, elm_shape=C+(r_i,n_i,r_(i+1))')


def t3_contract(tag: str, share: typ.Sequence[str] = ('d', 'C', 'N_i')) -> Struct:
    """A second T3 argument: own ranks (`n`->`n<tag>`, `r`->`r<tag>`), shared d, C and N_i.
    t3_add / t3_inner_product / t3_mult (backend/t3_linalg.py:52-55, 185-188, 251-254: two T3 data tuples; the stack
    check at t3_linalg.py:~60 requires equal stack shapes, see E_mistake_replay.md)."""
    return Struct(tucker_cores='len=d, elm_shape=C+(n%s_i,N_i)' % tag,
                  tt_cores='len=d, elm_shape=C+(r%s_i,n%s_i,r%s_(i+1))' % (tag, tag, tag))


T3_Y = t3_contract('y')

# --------------------------------------------------------------------------------------------------------------
# the frame: (down, up, left, right) = (D, U, L, R)
#   t3toolbox/frame_variations_format.py:72-75 (docstring) and :157-160 (field comments):
#     D  elm_shape=stack_shape+(nDi, Ni);  U  (rLi, nUi, rR(i+1));  L  (rLi, nDi, rL(i+1));  R  (rRi, nDi, rR(i+1))
#   docs/frame_variations.md:69-99 "Four rank stores"; order (down, up, left, right) at :98-99
#   backend/tv_operations.py:51-60 (tv_to_dense signature: down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores)
# --------------------------------------------------------------------------------------------------------------
FRAME = Struct(D='len=d, elm_shape=C+(nD_i,N_i)',
               U='len=d, elm_shape=C+(rL_i,nU_i,rR_(i+1))',
               L='len=d, elm_shape=C+(rL_i,nD_i,rL_(i+1))',
               R='len=d, elm_shape=C+(rR_i,nD_i,rR_(i+1))')

# variations (tucker_variations V, tt_variations H); frame_variations_format.py:78-79, :826-827 (stack_shape = K+C),
# backend/probing.py:93-94 (tv_probe: variations, elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1)))
VARIATIONS = Struct(V='len=d, elm_shape=K+C+(nU_i,N_i)',
                    H='len=d, elm_shape=K+C+(rL_i,nD_i,rR_(i+1))')

# What tv_to_dense / tv_retract really accept for the variations (E_mistake_replay.md, "false positives"): a stack that
# BROADCASTS over the frame's C (C=(3,) frame with unstacked or C=(1,) variations: numerically right, tangent shared).
# The nearest the grammar has is the `broadcast` tag, which needs every group determined by the OTHER arguments:
VARIATIONS_BCAST = Struct(V='len=d, elm_shape=C+(nU_i,N_i), broadcast',
                          H='len=d, elm_shape=C+(rL_i,nD_i,rR_(i+1)), broadcast')

# --------------------------------------------------------------------------------------------------------------
# input jets: one array per mode.   backend/probing.py:56-57, apply.py:41-42
#   ww: input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)       (call with given={'len_F_in': len(order)})
# the packed form (ut3_sampling.py:56-58): (d,)+F_in+W+(N,)
# --------------------------------------------------------------------------------------------------------------
WW = 'len=d, elm_shape=F_in_i+W+(N_i,)'
WW_PACKED = 'shape=(d,)+F_in+W+(N,)'

# entries index, backend/entries.py:49-52: index^d, len=d, elm_shape=W, an integer dtype (not bool), one W exactly
INDEX = 'len=d, elm_shape=W, int'

# T3 weights, backend/t3_operations.py:327,330-333 and tucker_tensor_train.py:4950-4951:
#   tucker_weights len=d, elm_shape=stack_shape+(ni,);  tt_weights len=d+1, elm_shape=stack_shape+(ri,)
WEIGHTS = Struct(tucker_weights='len=d, elm_shape=C+(n_i,)',
                 tt_weights='len=d+1, elm_shape=C+(r_i,)')

# frame weights (frame_variations_format.py:1495-1498): down len=d (nDi,), up (nUi,), left (rLi,), right (rR(i+1),)
FRAME_WEIGHTS = Struct(down='len=d, elm_shape=C+(nD_i,)', up='len=d, elm_shape=C+(nU_i,)',
                       left='len=d, elm_shape=C+(rL_i,)', right='len=d, elm_shape=C+(rR_(i+1),)')

# the (is_tt, i) coordinate of fv_to_t3 (backend/fv_conversions.py:45-48: bool, int)
FV_INDEX = Struct(is_tt='shape=(), bool', i='shape=(), int')

# --------------------------------------------------------------------------------------------------------------
# the uniform point  UT3Data = (tucker_supercore, tt_supercore, shape, masks)
#   backend/ut3_sampling.py:40 (UT3Data), :55 ("X, its .data (B, G, shape, masks), stack C")
#   backend/ut3_conversions.py:41-43: tucker_supercore shape=(d,)+stack_shape+(n,N); tt_supercore (d,)+stack_shape+(r,n,r);
#     shape = (N0,...,N(d-1)), static int tuple
#   masks, measured on t3_to_ut3 (docs/uniform_masks_vs_ranks.md): tucker mask (d,)+C+(n,), tt mask (d+1,)+C+(r,),
#     HOST numpy bool (the HOST bool tag: CLAUDE.md "uniform masks are ALWAYS numpy")
#   NOT expressible: N >= max(shape) (padding never cuts a mode), and the masks being a deterministic prefix of
#   each rank (value-dependent). The static `shape` is a tuple of ints: its contract is only its length d.
# --------------------------------------------------------------------------------------------------------------
UT3 = Struct(tucker_supercore='shape=(d,)+C+(n,N)',
             tt_supercore='shape=(d,)+C+(r,n,r)',
             shape='len=d, elm_shape=(), int',
             masks=Struct(tucker_mask='HOST bool, shape=(d,)+C+(n,)',
                          tt_mask='HOST bool, shape=(d+1,)+C+(r,)'))

# the same masks without the HOST/bool tags: what the engine really enforces eagerly (nothing; only under a jit trace)
UT3_NO_TAGS = Struct(tucker_supercore='shape=(d,)+C+(n,N)',
                     tt_supercore='shape=(d,)+C+(r,n,r)',
                     shape='len=d, elm_shape=(), int',
                     masks=Struct(tucker_mask='shape=(d,)+C+(n,)', tt_mask='shape=(d+1,)+C+(r,)'))
