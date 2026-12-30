# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Edge weights on raw data: the backend of :py:mod:`t3toolbox.experimental.weights`, whose docstring says what they are.

Functions on ``.data`` tuples, ragged and uniform. A uniform function takes the masks as they are given and keeps the padding out of
its result; weighting and masking are kept apart (``docs/contributor/weighted_internals.md``).
"""
import numpy as np
from types import ModuleType
from typing import Annotated, Any, Callable, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_pads_cover
from t3toolbox.backend.base.type_patterns import Spec, match_types, tuple_pattern, type_pattern

__all__ = [
    'T3_WEIGHTS',
    'FRAME_WEIGHTS',
    'UNIFORM_T3_WEIGHTS',
    'UNIFORM_FRAME_WEIGHTS',
    't3_absorb_weights',
    't3_concatenate_weights',
    't3_kronecker_weights',
    't3_weighted_norm',
    't3_weighted_inner',
    'fv_absorb_weights',
    'fv_concatenate_weights',
    'fv_kronecker_weights',
    't3weights_to_t3frameweights',
    'fv_weighted_norm',
    'fv_weighted_inner',
    'ut3_absorb_weights',
    'ut3_reciprocal_weights',
    'ut3_sqrt_weights',
    'ut3_concatenate_weights',
    'ut3_kronecker_weights',
    'ut3_weighted_norm',
    'ut3_weighted_inner',
    't3weights_to_ut3weights',
    'ut3weights_to_t3weights',
    'ufv_absorb_weights',
    'ufv_weights_from_ut3_weights',
    'ufv_reciprocal_weights',
    'ufv_sqrt_weights',
    'ufv_concatenate_weights',
    'ufv_kronecker_weights',
    'ufv_weighted_norm',
    'ufv_weighted_inner',
    't3frameweights_to_ut3frameweights',
    'ut3frameweights_to_t3frameweights',
    't3_tucker_weights_sharing_residual',
    't3_tucker_weights_shared',
    'ut3_tucker_weights_sharing_residual',
    'ut3_tucker_weights_shared',
]

# T3Weights.data: a weight per Tucker edge and per bond. T3FrameWeights.data: a weight per leg of each slot.
T3_WEIGHTS = type_pattern('(tucker_weights, tt_weights), lens d, d+1, elm_shapes C+(n[i],), C+(r[i],)')
FRAME_WEIGHTS = type_pattern('(down_weights, up_weights, left_weights, right_weights), each len=d, '
                             'elm_shapes C+(nD[i],), C+(nU[i],), C+(rL[i],), C+(rR[i+1],)')

# UT3Weights.data and UT3FrameWeights.data: the weight supercores, then the masks of the object they weigh.
UNIFORM_T3_WEIGHTS = tuple_pattern(
    tucker_weight_supercore='shape=(d,)+C+(n,), real=(mn[i],)',
    tt_weight_supercore='shape=(d+1,)+C+(r,), real=(mr[i],)',
    masks=tuple_pattern(tucker_edge_mask='bool, shape=(d,)+C+(n,), value=mn',
                        tt_edge_mask='bool, shape=(d+1,)+C+(r,), value=mr'),
)
UNIFORM_FRAME_WEIGHTS = tuple_pattern(
    down_weight_supercore='shape=(d,)+C+(nD,), real=(mnD[i],)',
    up_weight_supercore='shape=(d,)+C+(nU,), real=(mnU[i],)',
    left_weight_supercore='shape=(d,)+C+(rL,), real=(mrL[i],)',
    right_weight_supercore='shape=(d,)+C+(rR,), real=(mrR[i+1],)',
    masks=tuple_pattern(down_mask='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                        up_mask='HOST bool, shape=(d,)+C+(nU,), value=mnU',
                        left_mask='HOST bool, shape=(d,)+C+(rL,), value=mrL',
                        right_mask='HOST bool, shape=(d,)+C+(rR,), value=mrR[i+1]'),
)

_ONE_FOR_A_STACK = ('One set of weights for a whole stack of T3s has axes of size 1 there: T3Weights.stack((w,)) for a stack of one '
                    'axis.')


############################################################
########    Weights of a T3, ragged
############################################################


def t3_absorb_weights(
        x0: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='~C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='~C+(r[i],)')],
        ],  # an axis of size 1: one set of weights for that axis of the stack
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ],
    Spec(properties='squashed if x0, minimal ranks if x0')
]:
    """Contract diagonal edge weights into a Tucker tensor train's cores (shape-preserving).

    ``weights = (tucker_weights, tt_weights)`` with ``tucker_weights`` len=d, elm_shape
    ``~C+(n[i],)`` and ``tt_weights`` len=d+1, elm_shape ``~C+(r[i],)`` -- one diagonal
    (stored as its vector) per internal edge. The weights have the T3's stack ``C``, one set of
    weights per T3; an axis of size 1 there is one set for that whole axis. The result is a plain ``(tucker_cores, tt_cores)``
    whose dense value is the fully-weighted network. Side-convention (library-decided):

    - **Tucker weights → the Tucker cores** (the rank leg): ``'...i,...io->...io'``.
    - **TT bond weights leftward**: bond ``r(k+1)`` into its left-neighbour core ``G_k``'s right leg;
      the leftmost boundary bond ``r0`` (no left neighbour) is absorbed **rightward** into ``G_0``'s left
      leg. Each of the d+1 bonds is absorbed exactly once.

    jax-ness is inferred.
    """
    match_types(t3_absorb_weights, locals(), notes={'weights': _ONE_FOR_A_STACK})
    xnp, _, _ = get_backend(False, tree_contains_jax((x0, weights)))
    tucker_cores0, tt_cores0 = x0
    tucker_weights, tt_weights = weights

    tucker_cores = tuple(xnp.einsum('...i,...io->...io', w, B)
                         for w, B in zip(tucker_weights, tucker_cores0))

    tt_cores = []
    for k, G in enumerate(tt_cores0):
        Gk = xnp.einsum('...iaj,...j->...iaj', G, tt_weights[k + 1])   # bond r(k+1) leftward into G_k's right leg
        if k == 0:
            Gk = xnp.einsum('...i,...iaj->...iaj', tt_weights[0], Gk)  # boundary r0 rightward into G_0's left leg
        tt_cores.append(Gk)

    return tucker_cores, tuple(tt_cores)


def t3_concatenate_weights(
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(nA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rA[i],)')],
        ],
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(nB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rB[i],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_weights', len='d', elm_shape='C+(nA[i]+nB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rA[i]+rB[i],)')],
]:
    """Per-edge concatenation of two weight tuples (the ``+`` / direct-sum combine: ranks add). Last-axis
    ``concatenate``; the shared ``C`` stack rides along."""
    match_types(t3_concatenate_weights, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))
    (twA, ttA), (twB, ttB) = weights_A, weights_B
    tucker = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(twA, twB))
    tt = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(ttA, ttB))
    return tucker, tt


def t3_kronecker_weights(
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(nA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rA[i],)')],
        ],
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(nB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rB[i],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_weights', len='d', elm_shape='C+(nA[i]*nB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rA[i]*rB[i],)')],
]:
    """Per-edge Kronecker product of two weight tuples (the Hadamard ``*`` combine: ranks multiply). The
    weights of ``A ⊙ B`` (elementwise product of the represented tensors) are the Kronecker products of the
    edge weights (verified). This is a **last-axis outer product over the stack ``C``** --
    ``(wA ⊗ wB)[..., a*rB + b] = wA[..., a]·wB[..., b]`` (A-major) -- **not** ``np.kron`` (which would
    Kronecker the stack axes too). The A-major order must match the Hadamard core-combine's."""
    s = match_types(t3_kronecker_weights, locals())

    def kron_vec(a, b):  # C+(rA,), C+(rB,) -> C+(rA*rB,), A-major
        return (a[..., :, None] * b[..., None, :]).reshape(s['C'] + (a.shape[-1] * b.shape[-1],))

    (twA, ttA), (twB, ttB) = weights_A, weights_B
    tucker = tuple(kron_vec(a, b) for a, b in zip(twA, twB))
    tt = tuple(kron_vec(a, b) for a, b in zip(ttA, ttB))
    return tucker, tt


def t3_weighted_norm(
        x0: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='~C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='~C+(r[i],)')],
        ],  # an axis of size 1: one set of weights for that axis of the stack
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt norm of a Tucker tensor train: ``t3_norm(absorb(x0, weights))`` -- the norm
    of the fully-weighted network, as a tensor over its modes: a wide boundary leg is read against ones. The plain norm
    squares the inserted diagonals (so ``diag(1/sigma)`` penalises by ``1/sigma^2``)."""
    match_types(t3_weighted_norm, locals(), notes={'weights': _ONE_FOR_A_STACK})
    return t3_linalg.t3_norm(t3_absorb_weights(x0, weights), use_orthogonalization=use_orthogonalization)


def t3_weighted_inner(
        x0_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nA[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rA[i], nA[i], rA[i+1])')],
        ],
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='~C+(nA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='~C+(rA[i],)')],
        ],  # an axis of size 1: one set of weights for that axis of the stack
        x0_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nB[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rB[i], nB[i], rB[i+1])')],
        ],
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='~C+(nB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='~C+(rB[i],)')],
        ],  # an axis of size 1: one set of weights for that axis of the stack
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt inner product ``<absorb(A), absorb(B)>`` of two weighted Tucker tensor
    trains. A and B must share physical shape (same ambient space); ranks/weights may differ. A wide boundary leg is read against ones."""
    match_types(t3_weighted_inner, locals(), notes={'weights_A': _ONE_FOR_A_STACK, 'weights_B': _ONE_FOR_A_STACK})
    return t3_linalg.t3_inner_product(t3_absorb_weights(x0_A, weights_A),
                            t3_absorb_weights(x0_B, weights_B),
                            use_orthogonalization=use_orthogonalization)


############################################################
########    Weights of a tangent, ragged
############################################################


def fv_absorb_weights(
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nD[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nU[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rL[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='weighted V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='weighted H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:
    """Absorb the four-family metric weights into the COORDINATE cores (the tangent metric on coordinates,
    i.e. on the coordinates): ``up`` -> V's ``nU`` leg; ``down``/``left``/``right`` -> H's
    ``nD``/``rL``/``rR`` legs. The frame is left orthonormal and untouched. ``corewise_stack_norm`` of the
    result is the weighted (Grasedyck-Kramer) tangent norm. All families are len=d (one per coordinate core).

    **The weight is frame-like (stack ``C``) while the coordinates carry ``K + C``, and the broadcast is
    free**: the single leading ``'...'`` right-aligns, so one metric per base point lifts over the ``K``
    tangent vectors at that point. That works *only because* ``C`` is innermost -- the library-wide
    frame-inner convention (``docs/batching_and_stacking.md``). Do not read the weight as carrying
    ``K+C``: it does not, and conflating the two was a real bug once
    (``docs/contributor/weighted_internals.md``). So the weights' stack is the trailing part of the coordinates'
    stack (``()`` included: one metric for every tangent); any other is refused (``ValueError``)."""
    match_types(fv_absorb_weights, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((coordinates, weights)))
    V_cores, H_cores = coordinates
    down, up, left, right = weights
    wV = tuple(xnp.einsum('...i,...io->...io', w, V) for w, V in zip(up, V_cores))
    wH = tuple(xnp.einsum('...aib,...a,...i,...b->...aib', H, lf, w, rt)
               for H, lf, w, rt in zip(H_cores, left, down, right))
    return wV, wH


def fv_concatenate_weights(
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nDA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nUA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rLA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rRA[i+1],)')],
        ],
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nDB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nUB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rLB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rRB[i+1],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down_weights',  len='d', elm_shape='C+(nDA[i]+nDB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='up_weights',    len='d', elm_shape='C+(nUA[i]+nUB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='left_weights',  len='d', elm_shape='C+(rLA[i]+rLB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='right_weights', len='d', elm_shape='C+(rRA[i+1]+rRB[i+1],)')],
]:
    """Per-edge concatenation of two frame-weight 4-tuples (the '+' combine; ranks add). Last-axis ``concatenate``;
    the shared ``C`` stack rides along."""
    match_types(fv_concatenate_weights, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))
    return tuple(tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(fA, fB))
                 for fA, fB in zip(weights_A, weights_B))


def fv_kronecker_weights(
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nDA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nUA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rLA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rRA[i+1],)')],
        ],
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nDB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nUB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rLB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rRB[i+1],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down_weights',  len='d', elm_shape='C+(nDA[i]*nDB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='up_weights',    len='d', elm_shape='C+(nUA[i]*nUB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='left_weights',  len='d', elm_shape='C+(rLA[i]*rLB[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='right_weights', len='d', elm_shape='C+(rRA[i+1]*rRB[i+1],)')],
]:
    """Per-edge Kronecker product of two frame-weight 4-tuples (the Hadamard combine; ranks multiply).
    Last-axis outer product over the stack (A-major); NOT np.kron."""
    match_types(fv_kronecker_weights, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))

    def kv(a, b):
        ss = xnp.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        return (a[..., :, None] * b[..., None, :]).reshape(ss + (a.shape[-1] * b.shape[-1],))

    return tuple(tuple(kv(a, b) for a, b in zip(fA, fB)) for fA, fB in zip(weights_A, weights_B))


def t3weights_to_t3frameweights(
        t3_weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down_weights',  len='d', elm_shape='C+(n[i],)')],    # tucker_weights
    Annotated[Tuple[NDArray, ...], Spec(name='up_weights',    len='d', elm_shape='C+(n[i],)')],    # tucker_weights
    Annotated[Tuple[NDArray, ...], Spec(name='left_weights',  len='d', elm_shape='C+(r[i],)')],    # tt_weights[:-1]
    Annotated[Tuple[NDArray, ...], Spec(name='right_weights', len='d', elm_shape='C+(r[i+1],)')],  # tt_weights[1:]
]:
    """Build frame weights (a tangent metric) from base-point edge weights ``(tucker_weights, tt_weights)``.

    ``down = up = tucker_weights``; ``left = tt_weights[:-1]``, ``right = tt_weights[1:]``. The TT slicing
    encodes the convention that ``H_i``'s left bond is TT bond ``i`` and its right bond is bond ``i+1`` --
    non-obvious, hence a named function. The result is a valid ``T3FrameWeights``; it pairs with a
    **minimal-rank** tangent (where the up/complement rank ``nU`` equals the Tucker rank ``nD``, e.g. from
    ``t3svd``). A non-minimal tangent has ``nU < nD`` and would mismatch the up family at use."""
    match_types(t3weights_to_t3frameweights, locals())
    tucker_weights, tt_weights = t3_weights
    down = tuple(tucker_weights)
    up = tuple(tucker_weights)
    left = tuple(tt_weights[:-1])
    right = tuple(tt_weights[1:])
    return down, up, left, right


def fv_weighted_norm(
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nD[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nU[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rL[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1],)')],
        ],
        n_stack: int,  # how many leading stack axes are kept
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of K+C
    """Weighted (Grasedyck-Kramer) coordinate norm of a tangent's coordinates: the corewise stack-norm of
    the weight-absorbed coordinates. The frame (orthonormal) is not needed. Backend twin of
    ``T3Tangent.weighted_norm``."""
    match_types(fv_weighted_norm, locals())
    return corewise.corewise_stack_norm(fv_absorb_weights(coordinates, weights), n_stack)


def fv_weighted_inner(
        coordinates_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        coordinates_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nD[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nU[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rL[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1],)')],
        ],
        n_stack: int,  # how many leading stack axes are kept
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of K+C
    """Weighted coordinate inner product ``<absorb(W,A), absorb(W,B)>`` w.r.t. one metric ``weights`` --
    the corewise stack-dot of the two weight-absorbed coordinates. The caller checks same-frame. Backend
    twin of ``T3Tangent.weighted_inner``."""
    match_types(fv_weighted_inner, locals())
    return corewise.corewise_stack_dot(fv_absorb_weights(coordinates_A, weights),
                                       fv_absorb_weights(coordinates_B, weights), n_stack)


############################################################
########    Weights of a T3, uniform
############################################################


def ut3_absorb_weights(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x's
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if x, minimal ranks if x, prefix masks if x')
]:  # the weighted train: x's shape and masks
    """Contract diagonal edge weights into a uniform Tucker tensor train's supercores (shape-preserving).

    The uniform twin of ``t3_absorb_weights``, with the same side-convention, but vectorized over the
    leading ``(d,)`` instead of looping the cores:

    - **Tucker weights -> the Tucker supercore** (its rank leg ``n``).
    - **TT bond weights leftward**: bond ``r(k+1)`` into core ``k``'s right leg; the leftmost boundary
      bond ``r0`` (which has no left neighbour) goes **rightward** into core ``0``'s left leg instead. So
      each of the ``d+1`` bonds is absorbed exactly once.

    **No entry masking, deliberately -- absorb is garbage-transparent.** It is a *pointwise scale along
    each edge axis*, not a reduction: real slot ``i`` of the output depends only on slot ``i`` of the core
    and slot ``i`` of the weight, so garbage can never mix into a real slot. Garbage padding in gives
    garbage padding out, which the equivalence contract declares don't-care
    (``docs/uniform_equivalence_contract.md``). Do not add a defensive entry-mask: it would be dead work,
    and masking is a separate concern from weighting (``docs/contributor/weighted_internals.md``, "Masking and weighting are kept apart").

    **The weights' masks equal ``x``'s** (with ``S = ()``, those of every stack element), and a misfit raises
    ``ValueError``. A weight's edges are the tensor's edges. Ragged sees a rank mismatch in the shapes, but uniform
    pads both to the common ``(n, r)``, so only the masks show it: a weight whose mask calls slot ``i`` padding
    carries a canonical zero there, and absorbing it would zero a *real* slot of ``x``.
    """
    match_types(ut3_absorb_weights, locals(),
                    notes={'weights': "The weights' edges are the edges of x, so their padding and masks are the same."})
    xnp, _, _ = get_backend(True, tree_contains_jax((x[:2], weights[:2])))
    tucker_supercore, tt_supercore, shape, masks = x
    tucker_weight_supercore, tt_weight_supercore, _ = weights

    weighted_tucker = xnp.einsum('d...n,d...nN->d...nN', tucker_weight_supercore, tucker_supercore)

    # Bond r(k+1) leftward into core k's right leg -- every core at once (tt weights 1..d).
    weighted_tt = xnp.einsum('d...lnr,d...r->d...lnr', tt_supercore, tt_weight_supercore[1:])
    # The boundary bond r0 has no left neighbour -> rightward into core 0's left leg. Slice-and-rejoin on
    # the d axis (the ut3_scale idiom) keeps the rest untouched; the [:1] slices keep d in the einsum.
    G0 = xnp.einsum('d...lnr,d...l->d...lnr', weighted_tt[:1], tt_weight_supercore[:1])
    weighted_tt = xnp.concatenate([G0, weighted_tt[1:]], axis=0)

    return weighted_tucker, weighted_tt, shape, masks


def _ut3_map_real_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        fn: Callable[[Any, NDArray], NDArray],  # (xnp, w) -> w, applied elementwise to the REAL slots only
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:  # fn on the real slots; padding forced to a canonical, finite 0
    """Apply ``fn`` to the real slots of both weight supercores, forcing the padding to a finite ``0``.

    The padding is **neutralized to 1 before ``fn`` runs**, then overwritten with ``0`` -- the standard
    double-``where``. Both halves earn their keep: ``fn`` may be undefined (``1/0``) or
    non-differentiable (``sqrt`` at ``0``) at the padding's canonical zero, and a single outer ``where``
    would not save you -- ``nan`` from the dead branch still propagates through the **gradient**. It also
    neutralizes large-finite *garbage* padding, so no separate entry-masking is needed.

    Why the padding must end finite at all: masking downstream works by multiplication, and
    ``0 * inf = nan`` would poison every masked reduction (``docs/uniform_equivalence_contract.md``).
    """
    xnp, _, _ = get_backend(True, tree_contains_jax(weights[:2]))
    tucker_weight_supercore, tt_weight_supercore, (tucker_edge_mask, tt_edge_mask) = weights

    def go(w, m):
        neutral = xnp.where(m, w, 1.0)         # padding (canonical 0 OR garbage) -> 1: fn safe, grad finite
        return xnp.where(m, fn(xnp, neutral), 0.0)   # real slots: fn(w). padding: the canonical finite 0

    return (go(tucker_weight_supercore, tucker_edge_mask),
            go(tt_weight_supercore, tt_edge_mask),
            (tucker_edge_mask, tt_edge_mask))


def ut3_reciprocal_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:  # 1/w on the real slots; padding a canonical, finite 0; masks unchanged
    """Elementwise ``1/w`` on the real slots (masks unchanged) -- e.g. to form inverse-singular-value
    weights.

    **Not just ``1/w``**, because a canonical weight's padding is zero and ``1/0 = inf``, which then
    poisons every masked reduction downstream (``0 * inf = nan``). That is the headline path, not a corner
    case: the Grasedyck-Kramer metric *is* ``from_ut3svd(x).reciprocal()``. The real slots are left alone
    (see :py:func:`_ut3_map_real_weights` for how the padding is handled).

    **The real slots are deliberately unprotected**: a genuinely zero singular value gives ``inf`` here,
    exactly as in the ragged layer. It is a real weight, not a padding artifact, so it is the caller's to
    avoid -- silently clamping it would hide a rank-deficient point.
    """
    match_types(ut3_reciprocal_weights, locals())
    return _ut3_map_real_weights(weights, lambda xnp, w: 1.0 / w)


def ut3_sqrt_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:  # sqrt(w) on the real slots; padding a canonical, finite 0; masks unchanged
    """Elementwise ``sqrt`` on the real slots (masks unchanged). The padding is neutralized rather than
    square-rooted: ``sqrt`` is fine at the canonical ``0`` but not differentiable there (an ``inf``
    gradient), and garbage padding can be negative (``nan``). See :py:func:`_ut3_map_real_weights`."""
    match_types(ut3_sqrt_weights, locals())
    return _ut3_map_real_weights(weights, lambda xnp, w: xnp.sqrt(w))


def ut3_concatenate_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA,)',   real='(mnA[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA,)', real='(mrA[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nB,)',   real='(mnB[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rB,)', real='(mrB[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA+nB,)',   real='(mnA[i]⊕mnB[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA+rB,)', real='(mrA[i]⊕mrB[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA+nB,)',   value='mnA⊕mnB')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA+rB,)', value='mrA⊕mrB')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge concatenation of two uniform weights -- the ``+`` / direct-sum combine, where ranks add.
    Uniform twin of ``t3_concatenate_weights``, and the weight-side partner of ``ut3_direct_sum`` (which
    concatenates the *object's* rank masks in exactly the same way).

    Both the padded supercores and the masks concatenate on the last axis, so the output's padded width
    is ``nA + nB`` and its real rank is ``rank_A + rank_B``.

    **The output mask can go gappy, and that is correct** (``docs/uniform_masks_vs_ranks.md``): if ``A``'s
    mask has slack (real rank below its padded width), the concatenation leaves a hole between ``A``'s
    real slots and ``B``'s block. The data stays put -- no compaction -- and ``ut3weights_to_t3weights``
    gathers through the holes. Re-canonicalize with the SVD if a prefix form is wanted.

    Neither operand's real slots move, so no masking is needed: the supercores are copied, not reduced,
    and each output slot comes from exactly one input slot (garbage padding stays in the padding).
    """
    match_types(ut3_concatenate_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:2], weights_B[:2])))
    (tkA, ttA, (tkmA, ttmA)), (tkB, ttB, (tkmB, ttmB)) = weights_A, weights_B
    tucker = xnp.concatenate([tkA, tkB], axis=-1)
    tt     = xnp.concatenate([ttA, ttB], axis=-1)
    # np (host): masks are static structure -- concatenation IS the closure of the mask algebra under +.
    masks = (np.concatenate([tkmA, tkmB], axis=-1), np.concatenate([ttmA, ttmB], axis=-1))
    return tucker, tt, masks


def ut3_kronecker_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA,)',   real='(mnA[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA,)', real='(mrA[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nB,)',   real='(mnB[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rB,)', real='(mrB[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA*nB,)',   real='(mnA[i]⊗mnB[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA*rB,)', real='(mrA[i]⊗mrB[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA*nB,)',   value='mnA⊗mnB')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA*rB,)', value='mrA⊗mrB')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge Kronecker product of two uniform weights -- the Hadamard (``⊙``) combine, where ranks
    multiply. Uniform twin of ``t3_kronecker_weights``.

    **Kronecker the weights, Kronecker the masks -- that is the whole operation.** Treat the mask as just
    another weight that happens to hold 0s and 1s: what we need is
    ``weight_AB * mask_AB == kron(weight_A * mask_A, weight_B * mask_B)``, and it is satisfied by
    ``weight_AB = kron(weight_A, weight_B)`` and ``mask_AB = kron(mask_A, mask_B)``, because elementwise
    multiply **commutes** with the Kronecker product: ``kron(a∘p, b∘q) = kron(a,b) ∘ kron(p,q)`` (the
    mixed-product property, for any vectors -- nothing here is special to booleans). So there is no mask
    cleverness: the same ``kron_last`` runs on both operands.

    Each edge is a **last-axis outer product, then reshape**: ``(wA ⊗ wB)[..., a*nB + b] = wA[..., a] ·
    wB[..., b]`` -- **A-major**, over the PADDED widths, with the shared ``(d,)+stack`` prefix broadcast.
    **This is the one real trap**: not ``np.kron``, which would Kronecker the mode/stack axes too (the
    ragged build hit exactly that). A-major must also agree with whatever core-combine pairs with it.

    The resulting mask is **not an interval** -- the real set is ``{a*nB + b : mask_A[a] and mask_B[b]}``,
    strided over the *padded* width ``nB``, so even two prefix inputs give holes (``{0,1}`` of 3 times
    ``{0}`` of 2 gives ``{0, 2}``; ``docs/uniform_masks_vs_ranks.md``). That is a description of the
    output, not a difficulty: it costs nothing here, and only obliges *consumers* to read the mask rather
    than slice a prefix. It cannot be flattened to a prefix of rank ``rA*rB``: slot ``a*nB + b`` with
    ``b >= rank_B`` holds ``wA[a] * <padding>``, so a prefix mask would claim padding as real data
    (phantom rank).

    Note there is currently **no uniform Hadamard** (``ut3_direct_sum`` exists; ``ut3_mult`` does not), so this
    op ships verified against the ragged oracle but without a uniform core-combine partner -- see
    ``docs/contributor/weighted_internals.md``, "concatenate and kronecker".
    """
    match_types(ut3_kronecker_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:2], weights_B[:2])))
    (tkA, ttA, (tkmA, ttmA)), (tkB, ttB, (tkmB, ttmB)) = weights_A, weights_B

    def kron_last(a, b, np_module):  # (...,pA),(...,pB) -> (...,pA*pB), A-major, shared prefix broadcast
        prefix = np_module.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        return (a[..., :, None] * b[..., None, :]).reshape(prefix + (a.shape[-1] * b.shape[-1],))

    tucker = kron_last(tkA, tkB, xnp)
    tt     = kron_last(ttA, ttB, xnp)
    # np (host): masks are static structure. The SAME outer-product-then-reshape, on booleans -- the
    # closure of the mask algebra under x. `*` on bools is `and`.
    masks = (kron_last(tkmA, tkmB, np), kron_last(ttmA, ttmB, np))
    return tucker, tt, masks


def ut3_weighted_norm(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x's
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt norm of a uniform Tucker tensor train -- the norm of the fully-weighted
    network, ``norm(absorb(x, weights))``, a wide boundary leg read against ones. Uniform twin of ``t3_weighted_norm``.

    The plain norm **squares** the inserted diagonals, so ``weights = 1/sigma`` penalises by
    ``1/sigma^2``. Absorbing breaks any orthogonality ``x`` had (that is what the weights do), so the
    orthogonalization here runs on the *weighted* train, as in ragged.

    Weighting does not mask, and nor does the plain uniform norm, which takes every slot as real: the weighted train is
    masked in between, so the garbage padding ``absorb`` passes through never reaches the reduction (``docs/contributor/weighted_internals.md``, "Masking and weighting are kept apart").

    ``weights``' masks equal ``x``'s (a ``ValueError`` otherwise, from
    :py:func:`~t3toolbox.backend.algebra.ut3_absorb_weights`).
    """
    match_types(ut3_weighted_norm, locals(),
                notes={'weights': "The weights' edges are the edges of x, so their padding and masks are the same."})
    weighted = ut3_absorb_weights(x, weights)
    *cores, shape, masks = weighted
    return ut3_linalg.ut3_norm(ut3_masking.ut3_apply_masks(tuple(cores), shape, masks), shape, use_orthogonalization=use_orthogonalization)


def ut3_weighted_inner(
        x_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nA, N)',      real='(mnA[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rA, nA, rA)', real='(mrA[i], mnA[i], mrA[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(nA,)',   real='(mnA[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(rA,)', real='(mrA[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x_A's
        x_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nB, NB)',     real='(mnB[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rB, nB, rB)', real='(mrB[i], mnB[i], mrB[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(nB,)',   real='(mnB[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(rB,)', real='(mrB[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x_B's
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt inner product ``<absorb(A, weights_A), absorb(B, weights_B)>`` of two
    weighted uniform Tucker tensor trains, a wide boundary leg read against ones. Uniform twin of ``t3_weighted_inner``.

    A and B must share physical ``shape`` (the same ambient space); their ranks, masks and weights may
    differ from each other. Each operand's weights have *its own* object's masks (a ``ValueError`` otherwise, from
    :py:func:`~t3toolbox.backend.algebra.ut3_absorb_weights`).
    """
    match_types(ut3_weighted_inner, locals())
    weighted_A = ut3_absorb_weights(x_A, weights_A)
    weighted_B = ut3_absorb_weights(x_B, weights_B)
    cores_A, cores_B, *_ = ut3_linalg._masked_to_meet(weighted_A, weighted_B, 'ones', 'ones', 'ut3_weighted_inner')
    return ut3_linalg.ut3_inner(cores_A, cores_B, x_A[2], use_orthogonalization=use_orthogonalization)


############################################################
########    Between the layers
############################################################


def t3weights_to_ut3weights(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
        ],
        n:  Optional[int] = None,  # padded Tucker rank (default max(n[i])); pass to force a larger pad
        r:  Optional[int] = None,  # padded TT rank     (default max(r[i]))
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:
    """Pack a ragged ``T3Weights`` core pair into uniform weight supercores + masks (the ``.data`` layout).

    The weight twin of :py:func:`t3_to_ut3`, and much simpler: a weight is one vector per edge, so there
    is nothing to pad but the last axis and no physical ``shape`` at all (weights live only on internal
    edges). Each vector is zero-padded to the common width and the real extent recorded as a prefix mask.

    The **zero** pad matters and is not a free choice: masking downstream works by multiplication, so the
    fill must stay finite (``docs/uniform_equivalence_contract.md``), and zero is the layer's canonical
    clean padding. It is emphatically *not* an identity for weighting -- absorbing a zero-padded weight
    zeroes the padding of the object it weights, which is exactly right (that padding is don't-care), but
    it is why ``ut3_reciprocal_weights`` cannot naively divide (``1/0 = inf``).

    Pass ``n``/``r`` to match the padding of the object these weights will pair with; the defaults pad
    tightly to the weights' own max rank. ``use_jax`` is inferred for the SUPERCORES; the masks are always
    numpy (host) structure.
    """
    s = match_types(t3weights_to_ut3weights, locals())
    use_jax = tree_contains_jax(weights)
    xnp, _, _ = get_backend(False, use_jax)

    tucker_weights, tt_weights = weights
    ones_stack = np.ones(s['C'], dtype=int)  # np: ranks are (host) structure, not supercore data

    tucker_ranks = np.stack([ni * ones_stack for ni in s['n']])  # (d,)   + C
    tt_ranks     = np.stack([ri * ones_stack for ri in s['r']])  # (d+1,) + C

    n = int(np.max(tucker_ranks)) if n is None else n
    r = int(np.max(tt_ranks))     if r is None else r
    require_pads_cover([('n', n, int(np.max(tucker_ranks))), ('r', r, int(np.max(tt_ranks)))])

    def pad_to(ws, width):
        out = []
        for w in ws:
            pad = ((0, 0),) * len(s['C']) + ((0, width - w.shape[-1]),)
            out.append(xnp.pad(w, pad))
        return xnp.stack(out)

    tucker_weight_supercore = pad_to(tucker_weights, n)
    tt_weight_supercore     = pad_to(tt_weights, r)

    # prefix_mask, not the masking layer: weighting and masking each call the shared primitive.
    masks = (prefix_mask(tucker_ranks, n), prefix_mask(tt_ranks, r))
    return tucker_weight_supercore, tt_weight_supercore, masks


def ut3weights_to_t3weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Union[
    Tuple[Tuple[NDArray, ...], Tuple[NDArray, ...]],  # (tucker_weights, tt_weights), if C = ()
    Tuple,                                            # else a nested tree (shaped like C) of those
]:
    """Convert uniform weight supercores + masks back to ragged ``T3Weights`` core pairs.

    The weight twin of :py:func:`ut3_to_t3`. Two things to know: an edge mask may be **gappy** after
    concat/Kronecker (``docs/uniform_masks_vs_ranks.md``), so the real slots are selected *through the
    mask* rather than by slicing a prefix -- boolean indexing does exactly that, in ascending order; and a
    **stacked** weight returns a *tree* of ragged weights rather than one stacked weight, since a
    varying-rank stack has no single ragged representation (``docs/uniform_ranks_and_varieties.md``).
    """
    match_types(ut3weights_to_t3weights, locals())
    tucker_weight_supercore, tt_weight_supercore, (tucker_mask, tt_mask) = weights

    stack_shape = tucker_weight_supercore.shape[1:-1]

    if not stack_shape:  # unstacked -> one ragged weight pair
        # Index straight with the boolean mask: it selects the real slots in ascending order, which is
        # what a gappy mask needs and what the ragged twin's ordering expects. (numpy and jax both accept
        # a CONCRETE host bool index -- and the masks always are, by construction.)
        tucker_out = tuple(w[m] for m, w in zip(list(tucker_mask), list(tucker_weight_supercore)))
        tt_out = tuple(w[m] for m, w in zip(list(tt_mask), list(tt_weight_supercore)))
        return tucker_out, tt_out

    return tuple(
        ut3weights_to_t3weights((
            tucker_weight_supercore[:, ii],
            tt_weight_supercore[:, ii],
            (tucker_mask[:, ii], tt_mask[:, ii]),
        ))
        for ii in range(tucker_weight_supercore.shape[1])
    )


############################################################
########    Weights of a tangent, uniform
############################################################


# Uniform frame weights are (down, up, left, right, (4 coordinate edge masks)): NO `shape` (weights have no
# physical legs) and NO K: a frame weight is FRAME-LIKE -- one metric per base point, carrying the frame
# stack C, broadcast over the coordinates' K+C at absorb (docs/contributor/weighted_internals.md).
def ufv_absorb_weights(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='weighted V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='weighted H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:
    """Absorb the four-family metric weights into the COORDINATE supercores -- the uniform twin of
    ``fv_absorb_weights`` (the tangent metric on coordinates: ``up`` -> V's ``nU`` leg;
    ``down``/``left``/``right`` -> H's ``nD``/``rL``/``rR`` legs). The frame is left orthonormal and
    untouched, so this is O(ranks) and does not disturb the tangent space.

    **The weight is frame-like (stack ``C``) and the coordinates are ``K + C``, and the broadcast is
    free**: the ellipsis in ``'d...i,d...io->d...io'`` right-aligns, so a ``C``-stacked weight lifts over
    the tangent stack ``K`` at no cost. That works *only because* ``C`` is innermost -- the library-wide
    frame-inner convention (``docs/batching_and_stacking.md``). One metric, shared by the ``K`` tangent
    vectors at that frame.

    **No entry masking**, for the same reason as ``ut3_absorb_weights``: this is a pointwise scale along
    each edge axis, not a reduction, so garbage never mixes into a real slot (garbage-transparent). The
    reduction that follows (``ufv_weighted_norm``/``_inner``) masks its own input.

    **The weight's masks, the same for every tangent in ``K``, equal ``masks``**, those the coordinates are read
    through, and a misfit raises ``ValueError``. Ragged sees a rank mismatch in the shapes, but uniform pads both to
    the common widths, so only the masks show it: a weight whose mask calls slot ``i`` padding carries a canonical
    zero there, and absorbing it would zero a real coordinate slot.
    """
    match_types(ufv_absorb_weights, locals(),
                notes={'weights': "The weights' edges are the frame's, so their padding and masks are the same."})
    xnp, _, _ = get_backend(True, tree_contains_jax((tuple(coordinates), weights[:4])))
    tucker_coordinates, tt_coordinates = coordinates
    down, up, left, right, _ = weights

    weighted_tucker = xnp.einsum('d...i,d...io->d...io', up, tucker_coordinates)
    weighted_tt = xnp.einsum('d...aib,d...a,d...i,d...b->d...aib', tt_coordinates, left, down, right)
    return weighted_tucker, weighted_tt


def ufv_weights_from_ut3_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(n,)', real='(mn[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(n,)', real='(mn[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(r,)', real='(mr[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(r,)', real='(mr[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(n,)', value='mn')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(n,)', value='mn')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(r,)', value='mr')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(r,)', value='mr[i+1]')],
        ],
        Spec(name='masks')
    ],
]:  # a tangent metric: down = up = tucker, left = tt[:-1], right = tt[1:]
    """Build uniform frame weights (a tangent metric) from uniform base-point edge weights -- the twin of
    ``t3weights_to_t3frameweights``, and the same slicing, applied to supercores **and** masks:

    ``down = up = tucker``; ``left = tt[:-1]``, ``right = tt[1:]``. The TT slicing encodes the ``H_i`` bond
    convention (``H_i``'s left bond is TT bond ``i``, its right bond is bond ``i+1``), which turns the
    ``d+1`` bond supercore into the two ``d``-length families -- non-obvious, hence a named function.

    The result pairs with a **minimal-rank** tangent (where the complement rank ``nU`` equals the Tucker
    rank ``nD``, as for ``ut3svd`` output). A non-minimal tangent has ``nU < nD`` and would mismatch the
    ``up`` family at use, which :py:func:`ufv_absorb_weights` refuses.
    """
    match_types(ufv_weights_from_ut3_weights, locals())
    tucker_weight_supercore, tt_weight_supercore, (tucker_mask, tt_mask) = weights
    down = up = tucker_weight_supercore
    left, right = tt_weight_supercore[:-1], tt_weight_supercore[1:]
    masks = (tucker_mask, tucker_mask, tt_mask[:-1], tt_mask[1:])   # np: host structure, sliced not rebuilt
    return down, up, left, right, masks


def _ufv_map_real_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        fn: Callable,  # (xnp, w) -> w, applied elementwise to the REAL slots only
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:  # fn on the real slots; padding forced to a canonical, finite 0
    """Apply ``fn`` to the real slots of all four families, forcing the padding to a finite ``0``. The
    frame-weight twin of ``_ut3_map_real_weights``; see it for why the double-``where`` is required (``fn``
    may be undefined or non-differentiable at the padding's canonical zero, and a ``nan`` from a dead
    branch still propagates through the gradient)."""
    match_types(_ufv_map_real_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(weights[:4]))
    masks = weights[4]

    def go(w, m):
        neutral = xnp.where(m, w, 1.0)              # padding (canonical 0 OR garbage) -> 1: fn safe, grad finite
        return xnp.where(m, fn(xnp, neutral), 0.0)  # real slots: fn(w). padding: the canonical finite 0

    return tuple(go(w, m) for w, m in zip(weights[:4], masks)) + (masks,)


def ufv_reciprocal_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Elementwise ``1/w`` on the real slots of all four families (masks unchanged); the padding stays a
    canonical, **finite** zero rather than becoming ``inf``. See ``ut3_reciprocal_weights`` -- this is the
    Grasedyck-Kramer path (``from_ut3weights(from_ut3svd(x)).reciprocal()``), so the guard is on the
    headline route. Real-slot zeros are deliberately NOT guarded."""
    match_types(ufv_reciprocal_weights, locals())
    return _ufv_map_real_weights(weights, lambda xnp, w: 1.0 / w)


def ufv_sqrt_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Elementwise ``sqrt`` on the real slots of all four families; the padding stays a canonical, finite
    zero (masks unchanged)."""
    match_types(ufv_sqrt_weights, locals())
    return _ufv_map_real_weights(weights, lambda xnp, w: xnp.sqrt(w))


def ufv_concatenate_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA,)', real='(mnDA[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA,)', real='(mnUA[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA,)', real='(mrLA[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA,)', real='(mrRA[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA,)', value='mnDA')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA,)', value='mnUA')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA,)', value='mrLA')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA,)', value='mrRA[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDB,)', real='(mnDB[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUB,)', real='(mnUB[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLB,)', real='(mrLB[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRB,)', real='(mrRB[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDB,)', value='mnDB')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUB,)', value='mnUB')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLB,)', value='mrLB')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRB,)', value='mrRB[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA+nDB,)', real='(mnDA[i]⊕mnDB[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA+nUB,)', real='(mnUA[i]⊕mnUB[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA+rLB,)', real='(mrLA[i]⊕mrLB[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA+rRB,)', real='(mrRA[i+1]⊕mrRB[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA+nDB,)', value='mnDA⊕mnDB')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA+nUB,)', value='mnUA⊕mnUB')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA+rLB,)', value='mrLA⊕mrLB')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA+rRB,)', value='mrRA[i+1]⊕mrRB[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge concatenation of two frame-weight 4-tuples (the ``+`` combine; ranks add). Supercores and
    masks concatenate on the last axis -- the same operation applied twice, because concatenation commutes
    with elementwise multiply. Output masks may go **gappy** (expected; ``docs/uniform_masks_vs_ranks.md``)."""
    match_types(ufv_concatenate_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:4], weights_B[:4])))
    families = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(weights_A[:4], weights_B[:4]))
    # np (host): masks are static structure.
    masks = tuple(np.concatenate([a, b], axis=-1) for a, b in zip(weights_A[4], weights_B[4]))
    return families + (masks,)


def ufv_kronecker_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA,)', real='(mnDA[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA,)', real='(mnUA[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA,)', real='(mrLA[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA,)', real='(mrRA[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA,)', value='mnDA')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA,)', value='mnUA')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA,)', value='mrLA')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA,)', value='mrRA[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDB,)', real='(mnDB[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUB,)', real='(mnUB[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLB,)', real='(mrLB[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRB,)', real='(mrRB[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDB,)', value='mnDB')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUB,)', value='mnUB')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLB,)', value='mrLB')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRB,)', value='mrRB[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA*nDB,)', real='(mnDA[i]⊗mnDB[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA*nUB,)', real='(mnUA[i]⊗mnUB[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA*rLB,)', real='(mrLA[i]⊗mrLB[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA*rRB,)', real='(mrRA[i+1]⊗mrRB[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA*nDB,)', value='mnDA⊗mnDB')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA*nUB,)', value='mnUA⊗mnUB')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA*rLB,)', value='mrLA⊗mrLB')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA*rRB,)', value='mrRA[i+1]⊗mrRB[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge Kronecker product of two frame-weight 4-tuples (the Hadamard combine; ranks multiply).

    Kronecker the weights, Kronecker the masks -- one operation applied twice, since the Kronecker product
    commutes with elementwise multiply (see ``ut3_kronecker_weights`` for the argument). A **last-axis
    outer product broadcasting the shared prefix**, A-major -- NOT ``np.kron``. Output masks are strided
    (gappy), which is correct."""
    match_types(ufv_kronecker_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:4], weights_B[:4])))

    def kron_last(a, b, np_module):  # (...,pA),(...,pB) -> (...,pA*pB), A-major, shared prefix broadcast
        prefix = np_module.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        return (a[..., :, None] * b[..., None, :]).reshape(prefix + (a.shape[-1] * b.shape[-1],))

    families = tuple(kron_last(a, b, xnp) for a, b in zip(weights_A[:4], weights_B[:4]))
    masks = tuple(kron_last(a, b, np) for a, b in zip(weights_A[4], weights_B[4]))
    return families + (masks,)


def ufv_weighted_norm(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        n_stack: int,  # how many leading stack axes are kept; 0: a scalar
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of K+C
    """Weighted (Grasedyck-Kramer) coordinate norm of a uniform tangent's coordinates: absorb the metric
    into the coordinate supercores, then take the corewise stack-norm. Uniform twin of ``fv_weighted_norm``.

    The frame (orthonormal) is not needed and not touched, so this is O(ranks). The inserted diagonal is
    **squared** by the norm, so ``weights = 1/sigma`` penalises by ``1/sigma^2``. Like ``corewise_norm``
    this is the coordinate metric (= Hilbert-Schmidt only on an orthonormal, gauged frame) -- and note that
    absorbing weights **breaks the gauge**, so the HS reading does not survive the weighting.

    Weighting does not mask; the reduction does (``utv_corewise_inner`` masks its own input), so garbage
    padding is zeroed where the sum happens. The weight's masks equal ``masks`` (a ``ValueError`` otherwise, from
    :py:func:`~t3toolbox.backend.algebra.ufv_absorb_weights`).

    **Named for its operand, placed for its imports.** The prefix is ``ufv_`` because the operands are
    coordinates + weights with no frame (the ``fv`` family), matching the ragged twin ``fv_weighted_norm``
    so the pair is findable by name. It nonetheless *lives* in ``utv_operations`` beside its siblings,
    because the corewise reduction it needs is ``utv_corewise_inner`` and ``utv_operations`` already
    imports ``ufv_operations`` -- the other placement would be a circular import. A module hosting more
    than one family is not unusual here (``backend/algebra/sharing.py`` hosts four); the prefix tracks the data,
    not the file. (Ragged has no such constraint: its ``fv_weighted_norm`` reaches a standalone
    ``corewise`` module.)
    """
    match_types(ufv_weighted_norm, locals())
    weighted = ufv_absorb_weights(coordinates, masks, weights)
    xnp, _, _ = get_backend(True, tree_contains_jax(weighted))
    return xnp.sqrt(xnp.abs(utv_operations.utv_corewise_inner(weighted, weighted, shape, masks, n_stack)))


def ufv_weighted_inner(
        coordinates_a: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        coordinates_b: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        n_stack: int,  # how many leading stack axes are kept; 0: a scalar
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of K+C
    """Weighted coordinate inner product ``<absorb(W, A), absorb(W, B)>`` w.r.t. **one** metric -- absorb
    into both tangents' coordinates and dot. Uniform twin of ``fv_weighted_inner``. The caller checks
    same-frame."""
    match_types(ufv_weighted_inner, locals())
    weighted_a = ufv_absorb_weights(coordinates_a, masks, weights)
    weighted_b = ufv_absorb_weights(coordinates_b, masks, weights)
    return utv_operations.utv_corewise_inner(weighted_a, weighted_b, shape, masks, n_stack)


def t3frameweights_to_ut3frameweights(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nD[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nU[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rL[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1],)')],
        ],
        nD:  Optional[int] = None,  # padded down rank  (default max); pass to match the tangent's pad
        nU:  Optional[int] = None,  # padded up rank    (default max)
        rL:  Optional[int] = None,  # padded left rank  (default max)
        rR:  Optional[int] = None,  # padded right rank (default max)
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:  # at the padded widths nD, nU, rL, rR
    """Pack a ragged ``T3FrameWeights`` into uniform frame-weight supercores + masks (the ``.data`` layout).

    The frame-weight twin of :py:func:`t3frame_to_ut3frame`, and simpler: each family is one vector per
    edge, so only the last axis is padded, and there is no physical ``shape`` (weights live on internal
    edges only). The ``C`` stack is carried through untouched -- a frame weight is **frame-like**, so it
    never grows a ``K`` axis (``docs/contributor/weighted_internals.md``, "A weight batches with the frame").

    Pass ``nD``/``nU``/``rL``/``rR`` to match the padding of the tangent these weights will pair with
    (e.g. from ``frame.uniform_structure``); the defaults pad tightly to the weights' own max ranks.
    """
    s = match_types(t3frameweights_to_ut3frameweights, locals())
    use_jax = tree_contains_jax(weights)
    stack_shape = s['C']

    sizes = []
    for fam, override in zip(weights, (nD, nU, rL, rR)):
        sizes.append(max(w.shape[-1] for w in fam) if override is None else override)
    require_pads_cover([(name, size, max(w.shape[-1] for w in fam))
                        for name, size, fam in zip(('nD', 'nU', 'rL', 'rR'), sizes, weights)])

    supercores = tuple(ufv_conversions._pad_stack(fam, (size,), use_jax) for fam, size in zip(weights, sizes))
    # prefix_mask, not the masking layer: weighting and masking each call the shared neutral primitive.
    masks = tuple(prefix_mask(ufv_conversions._broadcast_ranks_over_stack([w.shape[-1] for w in fam], stack_shape), size)
                  for fam, size in zip(weights, sizes))
    return supercores + (masks,)


def ut3frameweights_to_t3frameweights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Union[
    Tuple[Tuple[NDArray, ...], ...],  # (down, up, left, right) ragged families, if unstacked
    Tuple,                            # else a nested tree (shaped like C) of those
]:
    """Convert uniform frame-weight supercores + masks back to ragged ``T3FrameWeights`` families.

    The frame-weight twin of :py:func:`ut3frame_to_t3frame`. As there, a **stacked** weight returns a
    *tree* of ragged weights (a varying-rank stack has no single ragged representation), and the real slots
    are selected *through the masks* rather than by slicing a prefix, since a mask may be gappy after
    ``+``/``x`` (``docs/uniform_masks_vs_ranks.md``).
    """
    match_types(ut3frameweights_to_t3frameweights, locals())
    supercores, masks = weights[:4], weights[4]

    stack_shape = supercores[0].shape[1:-1]   # C

    if not stack_shape:  # unstacked -> one ragged 4-tuple of families
        return tuple(tuple(w[m] for m, w in zip(list(mask), list(sc)))
                     for sc, mask in zip(supercores, masks))

    return tuple(
        ut3frameweights_to_t3frameweights(
            tuple(sc[:, ii] for sc in supercores) + (tuple(m[:, ii] for m in masks),))
        for ii in range(supercores[0].shape[1])
    )


############################################################
########    Sharing groups
############################################################


def _weights_deviation(
        vectors:   Annotated[RaggedOrUniform, Spec(len='d', elm_shape='stack+(n[i],)')],
        groups:    Tuple[Tuple[int, ...], ...],  # static; canonical, equal n[i] within a group
        xnp:       ModuleType,                   # numpy or jax.numpy
        stack_of:  Annotated[Tuple[int, ...], Spec(value='stack')],
) -> Annotated[NDArray, Spec(shape='stack')]:  # the largest relative deviation, 0 when equal
    '''Max relative deviation of per-mode weight VECTORS within each group (the shared core of the
    two weight checkers): ``||w_i - w_ref|| / ||w_ref||`` per stack element, branch-free zero guard
    (zero reference + nonzero other -> inf); all-singleton -> 0.'''
    devs = []
    for group in groups:
        if len(group) < 2:
            continue
        w_ref = vectors[group[0]]
        denom = xnp.sqrt(xnp.sum(w_ref * w_ref, axis=-1))
        for ii in group[1:]:
            diff = vectors[ii] - w_ref
            num = xnp.sqrt(xnp.sum(diff * diff, axis=-1))
            zero = denom == 0.0                                   # branch-free zero guard; a nan is not zero
            devs.append(xnp.where(zero & (num > 0.0), xnp.inf, num / xnp.where(zero, 1.0, denom)))
    if not devs:
        return xnp.zeros(stack_of)
    return xnp.max(xnp.stack(devs), axis=0)


def t3_tucker_weights_sharing_residual(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
        ],
        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal n[i]
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest relative deviation, 0 when equal
    '''Non-enforcing check that edge weights are COMPATIBLE with a sharing partition, per stack
    element: the max over groups and group modes of ``||w_i - w_ref|| / ||w_ref||`` on the TUCKER
    weight vectors. TT-bond weights are unconstrained (they are absorbed into the TT cores and
    never touch the factors -- only equal group Tucker weights keep ``absorb_weights`` on a tied
    T3 tied). Weights carry no mode sizes, so the size check of :py:func:`validate_sharing` does
    not apply; unequal weight LENGTHS within a group (unequal Tucker ranks) raise (structural).
    ``T3Weights.from_t3svd(x, sharing=...)`` produces group-equal weights by construction (the
    group spectrum at every group mode), and ``concatenate``/``kronecker``/``reciprocal``/``sqrt``
    all preserve group-equality.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.experimental.weights_backend as weights_backend
    >>> import t3toolbox.experimental.weights as t3w
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 3, 2, 1))
    >>> tk, tt = x.data
    >>> xs = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)          # a tied point
    >>> W = t3w.T3Weights.from_t3svd(xs, sharing=(0, 0, 1))            # grouped svals: group-equal
    >>> print(float(weights_backend.t3_tucker_weights_sharing_residual(W.data, (0, 0, 1))))
    0.0
    >>> W2 = t3w.T3Weights.from_t3svd(xs)                              # per-mode svals: NOT group-equal
    >>> print(bool(weights_backend.t3_tucker_weights_sharing_residual(W2.data, (0, 0, 1)) > 1e-3))
    True
    '''
    s = match_types(t3_tucker_weights_sharing_residual, locals())
    sharing = tuple(sharing)
    tucker_weights, _tt_weights = weights
    groups = sharing_module._groups_from_labels(sharing, s['d'])
    for group in groups:
        lengths = tuple(s['n'][ii] for ii in group)
        if len(set(lengths)) > 1:
            raise ValueError(
                't3_tucker_weights_sharing_residual: Tucker weights in a sharing group must have equal lengths (one '
                'shared rank per group); group %r has lengths %r' % (group, lengths))
    use_jax = tree_contains_jax(weights)
    xnp, _, _ = get_backend(False, use_jax)
    return _weights_deviation(tucker_weights, groups, xnp, s['C'])


def t3_tucker_weights_shared(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
        ],
        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal n[i]
        rtol:     float = 1e-9,                        # relative tolerance on the Tucker-weight deviation
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True (per stack element) where the Tucker weights are equal within every sharing group --
    the boolean form of :py:func:`t3_tucker_weights_sharing_residual`. A non-enforcing checker:
    absorbing group-UNEQUAL weights into a tied T3 is legitimate (it just unties the result --
    repair with :py:func:`tucker_tie_factors` or re-enter with ``share`` if wanted).'''
    match_types(t3_tucker_weights_shared, locals())
    sharing = tuple(sharing)
    return t3_tucker_weights_sharing_residual(weights, sharing) <= rtol


def ut3_tucker_weights_sharing_residual(
        weights_data: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],

        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal mn[i]
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest relative deviation of the masked Tucker weights, 0 when equal
    '''The uniform twin of :py:func:`t3_tucker_weights_sharing_residual`: the comparison runs on the
    MASKED Tucker weight vectors (padding is don't-care), and unequal group rank masks raise
    (structural -- unequal ranks cannot carry one shared weight).'''
    s = match_types(ut3_tucker_weights_sharing_residual, locals())
    tucker_w_sc, _tt_w_sc, (tucker_mask, _tt_mask) = weights_data
    groups = sharing_module._groups_from_labels(sharing, s['d'])
    sharing_module._validate_group_tucker_rank_masks(tucker_mask, groups)
    use_jax = tree_contains_jax(weights_data[:2])
    xnp, _, _ = get_backend(True, use_jax)
    masked = tucker_w_sc * tucker_mask
    return _weights_deviation(masked, groups, xnp, masked.shape[1:-1])


def ut3_tucker_weights_shared(
        weights_data: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],

        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal mn[i]
        rtol:     float = 1e-9,                        # relative tolerance on the Tucker-weight deviation
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True (per stack element) where the MASKED Tucker weights are equal within every sharing
    group -- the boolean form of :py:func:`ut3_tucker_weights_sharing_residual` (non-enforcing).'''
    match_types(ut3_tucker_weights_shared, locals())
    return ut3_tucker_weights_sharing_residual(weights_data, sharing) <= rtol
