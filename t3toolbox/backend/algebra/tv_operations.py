# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Tangent-coordinates operations on raw (frame, coordinates) data.

``tv_to_t3`` (the tangent SUM over coordinate terms -- vs ``fv_conversions.fv_to_t3``'s single
term), ``tv_to_dense``, the orthogonal/oblique gauge projections, the tangent-space projections
of t3/dense operands, ``tv_retract``, ``tv_gauge_residual``, the lift of frame coordinates to raw
core variations and its transpose (``tv_corewise_lift[_transpose]``, the exact Hessian's), and the
tangent/frame stack converters.
"""
from __future__ import annotations

import math
import typing as typ
import numpy as np

import t3toolbox.backend.algebra.t3_conversions as t3_conversions
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.t3_operations as ragged_operations
import t3toolbox.backend.algebra.ut3_operations as uniform_operations
import t3toolbox.backend.algebra.t3_svd as ragged_t3svd
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.stacking as stacking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.tt_operations import tt_reverse, tt_zipper_left_to_right, tt_zipper_right_to_left

__all__ = [
    'tv_to_dense',
    'tv_to_t3',
    'tv_orthogonal_gauge_projection',
    'tv_oblique_gauge_projection',
    'tv_project_t3_onto_tangent_space',
    'tv_project_dense_onto_tangent_space',
    'tv_corewise_lift',
    'tv_corewise_lift_transpose',
    'tv_unstack_tangent_stack',
    'tv_stack_tangent_stack',
    'tv_unstack_frame_stack',
    'tv_stack_frame_stack',
    'tv_gauge_residual',
    'tv_retract',
    'tv_squash_tails',
    'tv_segment',
    'tv_concatenate',
]


def tv_to_dense(
        frame:      typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates
            typ.Sequence[NDArray],  # tt_coordinates
        ],
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rL0,), C+(rL0,) or K+C+(rL0,)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rRd,), C+(rRd,) or K+C+(rRd,)
) -> NDArray:  # dense tangent vector. shape=K+C+[rL0]+(N0,...,N(d-1))+[rRd]
    """Form the dense tensor represented by a frame-coordinates tangent vector.

    The tangent vector is the sum of the 2d single-core-replacement terms (one per Tucker hole
    and one per TT hole). This is stack-aware: leading stack axes ride along through ``fv_to_t3``
    and ``to_dense``. For the point plus the tangent, add ``Hc[d-1]`` to the last TT coordinate first.
    Every term has the boundary legs ``rL[0]`` and ``rR[d]``; the boundary arguments close or keep them as for a
    T3 (:doc:`/boundary_legs`). A closing vector per frame (``C + (r,)``) is shared by the stack ``K``.
    """
    tucker_coordinates, tt_coordinates = coordinates
    left_boundary, right_boundary = (_over_stack(b, tucker_coordinates[0].shape[:-2])
                                     for b in (left_boundary, right_boundary))

    num_cores = len(tucker_coordinates)

    terms = [fv_conversions.fv_to_t3((False, ii), frame, coordinates) for ii in range(num_cores)]
    terms += [fv_conversions.fv_to_t3((True, ii), frame, coordinates) for ii in range(num_cores)]

    V = t3_conversions.t3_to_dense(terms[0], left_boundary, right_boundary)
    for term in terms[1:]:
        V = V + t3_conversions.t3_to_dense(term, left_boundary, right_boundary)
    return V


def _over_stack(
        boundary:  typ.Union[NDArray, None, typ.Literal['ones']],   # a boundary argument; an array (r,) or a trailing part of stack+(r,)
        stack:     typ.Tuple[int, ...],                             # the coordinates' stack K + C
) -> typ.Union[NDArray, None, typ.Literal['ones']]:                 # an array broadcast to stack + (r,); the rest as given
    """A closing vector given per frame (``C + (r,)``) broadcast over the tangent stack ``K``."""
    if boundary is None or isinstance(boundary, str) or np.ndim(boundary) <= 1:
        return boundary
    xnp, _, _ = get_backend(False, is_jax_ndarray(boundary))
    return xnp.broadcast_to(boundary, tuple(stack) + boundary.shape[-1:])


def tv_orthogonal_gauge_projection(
        frame:      typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates
            typ.Sequence[NDArray],  # tt_coordinates
        ],
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied post-pass (SF-T3)
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # gauged_tucker_coordinates
    typ.Tuple[NDArray, ...],  # gauged_tt_coordinates
]:
    """Project the coordinates onto the gauge-satisfying subspace (orthogonal projection).

    Each boundary leg must be open (``None``) or of size 1 (``'ones'``); otherwise ``ValueError``
    (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_require_legs_open_or_size_one`).

    Changes the represented tangent vector. The result satisfies, for an orthogonal frame,
    ``D_i V_i^T = 0`` (all i) and ``einsum('...abi,...abj->...ij', L_i, H_i) = 0`` (i = 0..d-2).
    Stack-aware. Uniform twin: :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection`.

    With ``shared_data`` (the frame's SF-T3 companion,
    :py:func:`~t3toolbox.backend.algebra.sharing.fv_shared_frame_data`), the gauge projection is
    followed by the tied post-pass
    (:py:func:`~t3toolbox.backend.algebra.sharing.fv_share_tucker_coordinates`) -- the composition is
    the orthogonal projection onto the TIED gauged tangent subspace, since the tied subspace is
    contained in the gauged one. Default ``None``: unchanged behavior.
    """
    fv_operations.fv_require_legs_open_or_size_one(frame, left_boundary, right_boundary,
                                                   who or 'tv_orthogonal_gauge_projection')
    return _orthogonal_gauge_projection(frame, coordinates, shared_data)


def _orthogonal_gauge_projection(frame, coordinates, shared_data):
    """:py:func:`tv_orthogonal_gauge_projection` after its check of the boundary legs."""
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates

    use_jax = tree_contains_jax((frame, coordinates))
    xnp, _, _ = get_backend(False, use_jax)

    # TT coordinates: remove the component parallel to the left cores (all but the last)
    new_tt_coordinates = []
    for H, L in zip(tt_coordinates[:-1], left_tt_cores[:-1]):
        parallel = xnp.einsum('...iaj,...jk->...iak', L, xnp.einsum('...iaj,...iak->...jk', L, H))
        new_tt_coordinates.append(H - parallel)
    new_tt_coordinates.append(tt_coordinates[-1])

    # Tucker coordinates: remove the component parallel to the down cores
    new_tucker_coordinates = []
    for V, D in zip(tucker_coordinates, down_tucker_cores):
        parallel = xnp.einsum('...jk,...ko->...jo', xnp.einsum('...jo,...ko->...jk', V, D), D)
        new_tucker_coordinates.append(V - parallel)

    gauged = (tuple(new_tucker_coordinates), tuple(new_tt_coordinates))
    if shared_data is not None:
        gauged = sharing_module.fv_share_tucker_coordinates(gauged, shared_data)
    return gauged


def tv_oblique_gauge_projection(
        frame:      typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates
            typ.Sequence[NDArray],  # tt_coordinates
        ],
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # gauged_tucker_coordinates
    typ.Tuple[NDArray, ...],  # gauged_tt_coordinates
]:
    """Project the coordinates onto the gauge-satisfying subspace while preserving the tangent vector.

    Each boundary leg must be open (``None``) or of size 1 (``'ones'``); otherwise ``ValueError``
    (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_require_legs_open_or_size_one`).

    Generalizes Holtz, Rohwedder & Schneider (2012), "On manifolds of tensors of fixed TT-rank".
    The Tucker perturbation is made perpendicular to D (compensating through the up cores),
    then the TT coordinates are made left-perpendicular (compensating through the right cores).
    Stack-aware. Uniform twin: :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection`.

    Enforces the gauge conditions.
    """
    fv_operations.fv_require_legs_open_or_size_one(frame, left_boundary, right_boundary,
                                                   who or 'tv_oblique_gauge_projection')
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates

    use_jax = tree_contains_jax((frame, coordinates))
    xnp, _, _ = get_backend(False, use_jax)

    num_cores = len(tucker_coordinates)
    tucker_vars = list(tucker_coordinates)
    tt_vars = list(tt_coordinates)

    # Make Tucker coordinates perpendicular to D; compensate through the up cores.
    for ii in range(num_cores):
        D = down_tucker_cores[ii]
        V = tucker_vars[ii]
        U = up_tt_cores[ii]
        H = tt_vars[ii]

        X_ji = xnp.einsum('...jo,...io->...ji', V, D)
        V_parallel = xnp.einsum('...ji,...io->...jo', X_ji, D)
        tucker_vars[ii] = V - V_parallel
        tt_vars[ii] = H + xnp.einsum('...aib,...ij->...ajb', U, X_ji)

    # Make TT coordinates left-perpendicular; compensate through the right cores.
    for ii in range(num_cores - 1):
        L = left_tt_cores[ii]
        R = right_tt_cores[ii + 1]
        H1 = tt_vars[ii]
        X = xnp.einsum('...iaj,...iak->...jk', L, H1)
        tt_vars[ii] = H1 - xnp.einsum('...iaj,...jk->...iak', L, X)
        tt_vars[ii + 1] = tt_vars[ii + 1] + xnp.einsum('...jk,...kbl->...jbl', X, R)

    return tuple(tucker_vars), tuple(tt_vars)


def tv_to_t3(
        frame:      typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates
            typ.Sequence[NDArray],  # tt_coordinates
        ],
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied embedding (SF-T3)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores (doubled Tucker ranks)
    typ.Tuple[NDArray, ...],  # tt_cores     (doubled TT ranks)
]:
    """Doubled-rank Tucker tensor train representing a frame-coordinates tangent vector.

    The Tucker cores become ``[D_i; V_i]`` (stacked along the Tucker-rank axis); the TT cores form
    the standard block-bidiagonal embedding. Stack-aware. For the point plus the tangent, add ``Hc[d-1]`` to the
    last TT coordinate first.

    With ``shared_data`` (the frame's SF-T3 companion), the embedding is built TIED: per
    nontrivial group, the common gauged ambient direction ``Ddot`` is recovered from the (tied)
    coordinates (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_ambient_directions`) and takes the
    ``V_i`` slot at every group mode -- ONE array per group, so the doubled factors
    ``[D_g; Ddot]`` are exactly equal across the group -- while the paired core block becomes
    the companion's center core ``H_i`` (the identity ``S_i``-absorbed-``U_i == H_i`` makes this
    an exact rewrite of each Tucker term). The naive ``[D_g; V_i]`` embedding is NOT tied (the
    ``V_i = S_i^T Ddot`` differ across a group in value, and in shape when the ``nU_i``
    differ). Cf. the SF-ETT tangent representation, Molozhavenko & Rakhuba (2026) Sec. 5.2.
    """
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates

    if shared_data is not None and sharing_module.nontrivial_groups(shared_data.groups):
        ddots = sharing_module.fv_tied_ambient_directions(coordinates, shared_data)
        tucker_coordinates = list(tucker_coordinates)
        up_tt_cores = list(up_tt_cores)
        for gi, group in enumerate(sharing_module.nontrivial_groups(shared_data.groups)):
            for jj, ii in enumerate(group):
                tucker_coordinates[ii] = ddots[gi]                   # ONE array per group
                up_tt_cores[ii] = shared_data.centers[gi][jj]        # H_i replaces U_i (exact)
        tucker_coordinates = tuple(tucker_coordinates)
        up_tt_cores = tuple(up_tt_cores)

    use_jax = tree_contains_jax((frame, coordinates))
    xnp, _, _ = get_backend(False, use_jax)

    # The output is a single uniformly-stacked doubled-rank T3 (one per (v, g) pair). Its full stack
    # K+C comes from the coordinates; the frame cores carry only C (the shared base point), so broadcast
    # every frame-derived core up to K+C -- replicating the base point over the tangent stack K -- so
    # each concatenated doubled-rank core is uniformly stacked. No-op when V=() (the plain G-stack).
    ss = tucker_coordinates[0].shape[:-2] # stack_shape = K + C
    bcast2 = lambda C: xnp.broadcast_to(C, ss + C.shape[-2:])  # tucker-shaped frame core (..., n, N)
    bcast3 = lambda C: xnp.broadcast_to(C, ss + C.shape[-3:])  # tt-shaped frame core (..., rL, n, rR)
    down_tucker_cores = [bcast2(D) for D in down_tucker_cores]
    up_tt_cores       = [bcast3(U) for U in up_tt_cores]
    left_tt_cores     = [bcast3(L) for L in left_tt_cores]
    right_tt_cores    = [bcast3(R) for R in right_tt_cores]

    num_cores = len(down_tucker_cores)

    # Tucker cores: [D_i ; V_i] stacked along the Tucker-rank axis.
    x_tucker_cores = [xnp.concatenate([D, V], axis=-2) for D, V in zip(down_tucker_cores, tucker_coordinates)]
    if shared_data is not None:
        # the group inputs are identical objects, so the concatenations are value-equal;
        # assign ONE array per group (structural tie, never floating-point agreement)
        for group in sharing_module.nontrivial_groups(shared_data.groups):
            for ii in group[1:]:
                x_tucker_cores[ii] = x_tucker_cores[group[0]]

    if num_cores == 1:
        H = tt_coordinates[0]
        U = up_tt_cores[0]
        G = xnp.concatenate([H, U], axis=-2)
        return (x_tucker_cores[0],), (G,)

    x_tt_cores = []

    # First TT core.
    H = tt_coordinates[0]
    U = up_tt_cores[0]
    L = left_tt_cores[0]
    Z = xnp.zeros(ss + (U.shape[-3], U.shape[-2], L.shape[-1]))
    G_top = xnp.concatenate([H, L], axis=-1)
    G_bot = xnp.concatenate([U, Z], axis=-1)
    G = xnp.concatenate([G_top, G_bot], axis=-2)
    x_tt_cores.append(G)

    # Middle TT cores.
    for ii in range(1, num_cores - 1):
        L = left_tt_cores[ii]
        R = right_tt_cores[ii]
        U = up_tt_cores[ii]
        H = tt_coordinates[ii]
        Z001 = xnp.zeros(ss + (R.shape[-3], H.shape[-2], L.shape[-1]))
        Z100 = xnp.zeros(ss + (R.shape[-3], U.shape[-2], R.shape[-1]))
        Z101 = xnp.zeros(ss + (R.shape[-3], U.shape[-2], L.shape[-1]))
        Z111 = xnp.zeros(ss + (L.shape[-3], U.shape[-2], L.shape[-1]))
        G_top = xnp.concatenate([
            xnp.concatenate([R, Z001], axis=-1),
            xnp.concatenate([H, L], axis=-1),
        ], axis=-3)
        G_bot = xnp.concatenate([
            xnp.concatenate([Z100, Z101], axis=-1),
            xnp.concatenate([U, Z111], axis=-1),
        ], axis=-3)
        G = xnp.concatenate([G_top, G_bot], axis=-2)
        x_tt_cores.append(G)

    # Last TT core.
    H = tt_coordinates[-1]
    R = right_tt_cores[-1]
    U = up_tt_cores[-1]
    Z = xnp.zeros(ss + (R.shape[-3], U.shape[-2], R.shape[-1]))
    G_top = xnp.concatenate([R, H], axis=-3)
    G_bot = xnp.concatenate([Z, U], axis=-3)
    G = xnp.concatenate([G_top, G_bot], axis=-2)
    x_tt_cores.append(G)

    return tuple(x_tucker_cores), tuple(x_tt_cores)


def tv_project_t3_onto_tangent_space(
        frame:      typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        x:          typ.Tuple[
            typ.Sequence[NDArray],  # tucker_cores
            typ.Sequence[NDArray],  # tt_cores
        ],
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied post-pass (SF-T3)
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # gauged tucker_coordinates
    typ.Tuple[NDArray, ...],  # gauged tt_coordinates
]:
    """Orthogonal projection of a Tucker tensor train onto the tangent space at an orthogonal frame.

    Each boundary leg of the frame must be open (``None``) or of size 1 (``'ones'``). With ``'ones'`` the leg of
    ``x`` is closed with ones, whatever its size; with ``None`` it is contracted with the frame's open leg, and the
    two sizes must agree (``ValueError`` otherwise).

    Returns gauged coordinates representing the orthogonal projection of ``x`` *directly* onto the
    tangent space (a linear subspace); it does not subtract the base point. The frame must be an
    orthogonal representation (minimal rank is *not* required). Stack-aware. Uniform twin:
    :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space`.

    The ungauged core -- the inner product of ``x`` with every frame term -- is the frame transpose of
    the inner product (``t3_linalg``); at the corewise frame the same kernel is the core gradient
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_transpose`.
    """
    fv_operations.fv_require_legs_open_or_size_one(frame, left_boundary, right_boundary,
                                                   who or 'tv_project_t3_onto_tangent_space')
    return _orthogonal_gauge_projection(
        frame, t3_linalg._inner_product_frame_transpose(frame, x, left_boundary, right_boundary), shared_data)


def tv_project_dense_onto_tangent_space(
        frame:  typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        Z:      NDArray,  # dense ambient tensor. shape = stack_shape + [rL0] + (N0, ..., N(d-1)) + [rRd]
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied post-pass (SF-T3)
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # gauged tucker_coordinates
    typ.Tuple[NDArray, ...],  # gauged tt_coordinates
]:
    """Orthogonal projection of a *dense* tensor onto the tangent space at an orthogonal frame.

    Contraction-only: contracts ``Z`` directly against the frame's orthonormal frames -- no SVD and no
    large intermediate Tucker tensor train (unlike densifying ``Z`` with the T3-SVD first). Returns
    gauged coordinates representing the orthogonal projection of ``Z`` *directly* onto the tangent space
    (a linear subspace); it does not subtract the base point. Stack-aware (leading axes beyond the
    ``d`` tensor modes are a stack). Ragged path only (uniform deferred).

    Requires an **orthogonal** frame: the canonical conditions (D row-orthonormal, L/R left/right-
    canonical, U outer-orthonormal) make each surrounding frame an isometry -- so a bare contraction
    yields the orthogonal-projection coefficient -- and make the gauged single-core directions mutually
    orthogonal. A *minimal-rank* frame is **not** required.

    Each boundary leg of the frame must be open (``None``) or of size 1 (``'ones'``). An open leg is an axis of
    ``Z``, of the frame's size: the left leg before the modes, the right leg after them, as ``to_dense`` returns them
    (``ValueError`` on another size).

    Algorithm. For each mode ``i``, reduce ``Z`` over every *other* mode against the frame chains -- the
    left interface ``(D, L)`` over modes ``< i`` and the right interface ``(D, R)`` over modes ``> i``
    -- leaving the single mode ``x_i`` open, giving the shared environment ``core_env_i`` of shape
    ``(r_i, N_i, r_{i+1})``. Both coordinates at ``i`` read off it: ``H_i = <D_i, core_env_i>`` (the TT
    coordinate) and ``V_i = <U_i, core_env_i>`` (the Tucker coordinate; ``U`` = the up cores). A
    single left sweep builds the left-reduced environments; each slot finishes with a right reduction.
    Finally :py:func:`tv_orthogonal_gauge_projection` orthogonalizes the ``2d`` directions so the sum of
    their per-direction projections equals the projection onto the tangent space.
    """
    fv_operations.fv_require_legs_open_or_size_one(frame, left_boundary, right_boundary,
                                                   who or 'tv_project_dense_onto_tangent_space')
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    d = len(down_tucker_cores)

    use_jax = tree_contains_jax((frame, Z))
    xnp, _, _ = get_backend(False, use_jax)

    left_open = tt_operations.tt_boundary_is_open(left_boundary)
    right_open = tt_operations.tt_boundary_is_open(right_boundary)
    r0 = left_tt_cores[0].shape[-3] if left_open else 1     # the leg axes of Z (1: a closed leg of size 1)
    rd = right_tt_cores[-1].shape[-1] if right_open else 1
    Ns = tuple(D.shape[-1] for D in down_tucker_cores)      # mode dimensions N_i
    legs_and_modes = (((r0,) if left_open else ()) + Ns + ((rd,) if right_open else ()))
    ns = Z.ndim - len(legs_and_modes)                       # number of leading stack axes
    if ns < 0 or tuple(Z.shape[ns:]) != legs_and_modes:
        raise ValueError('tv_project_dense_onto_tangent_space: Z has shape %s; it must end in %s (the open legs '
                         'first and last, the modes between)' % (tuple(Z.shape), legs_and_modes))
    stack = tuple(Z.shape[:ns])                             # stack_shape

    # Left sweep: EL[i] is Z with modes 0..i-1 absorbed into the left bond r_i (modes i..d-1 still
    # open), shape stack + (r_i, N_i, N_{i+1}, ..., N_{d-1}, rd).
    EL = [Z.reshape(stack + (r0,) + Ns + (rd,))]
    for ii in range(d - 1):
        cur = EL[ii]
        r_i = cur.shape[ns]
        cur = cur.reshape(stack + (r_i, Ns[ii], math.prod(Ns[ii + 1:]) * rd))
        cur = xnp.einsum('...axm,...nx->...anm', cur, down_tucker_cores[ii])  # absorb N_i into the Tucker rank
        cur = xnp.einsum('...anm,...anb->...bm', cur, left_tt_cores[ii])      # ... then into the left bond
        EL.append(cur.reshape(stack + (left_tt_cores[ii].shape[-1],) + Ns[ii + 1:] + (rd,)))

    # Each slot: right-reduce EL[i]'s remaining modes (i+1..d-1) into the right bond r_{i+1}, giving the
    # shared core_env_i, then read off both coordinates.
    ungauged_tucker_coordinates, ungauged_tt_coordinates = [], []
    for ii in range(d):
        cur = EL[ii]
        r_i, N_i = cur.shape[ns], cur.shape[ns + 1]
        keep = r_i * N_i
        cur = cur.reshape(stack + (keep,) + Ns[ii + 1:] + (rd,))  # trailing: the right boundary bond r_d
        for jj in range(d - 1, ii, -1):
            lead = math.prod(cur.shape[ns:-2])
            N_j, b = cur.shape[-2], cur.shape[-1]
            cur = cur.reshape(stack + (lead, N_j, b))
            cur = xnp.einsum('...mxb,...nx->...mnb', cur, down_tucker_cores[jj])  # absorb N_j into the Tucker rank
            cur = xnp.einsum('...mnb,...anb->...ma', cur, right_tt_cores[jj])     # ... then into the right bond
            cur = cur.reshape(stack + (keep,) + Ns[ii + 1:jj] + (right_tt_cores[jj].shape[-3],))
        core_env = cur.reshape(stack + (r_i, N_i, cur.shape[-1]))  # (r_i, N_i, r_{i+1})
        ungauged_tt_coordinates.append(xnp.einsum('...axb,...nx->...anb', core_env, down_tucker_cores[ii]))
        ungauged_tucker_coordinates.append(xnp.einsum('...axb,...anb->...nx', core_env, up_tt_cores[ii]))

    return _orthogonal_gauge_projection(
        frame, (tuple(ungauged_tucker_coordinates), tuple(ungauged_tt_coordinates)), shared_data)


def _check_lift_lengths(
        frame,                                  # (D, U, L, R), len=d each
        coordinates,                            # (tucker, tt) coordinates, len=d each
        lift_factors:   fv_operations.LiftFactors,
        caller:         str,
) -> int:                                       # d
    """Structural guard of the lift pair: one factor per mode (d Tucker, d-1 bond) and d coordinates."""
    d = len(frame[0])
    if not (len(coordinates[0]) == len(coordinates[1]) == len(lift_factors.tucker_pinvs) == d
            and len(lift_factors.bond_pinvs) == d - 1):
        raise ValueError('%s: the frame (d=%d), the coordinates (%d Tucker, %d TT) and the lift factors '
                         '(%d Tucker, %d bond; expected d and d-1) disagree on the number of modes'
                         % (caller, d, len(coordinates[0]), len(coordinates[1]),
                            len(lift_factors.tucker_pinvs), len(lift_factors.bond_pinvs)))
    return d


def _tied_lift_groups(
        lift_factors:   fv_operations.LiftFactors,
) -> typ.Tuple[typ.Tuple[int, ...], ...]:      # the nontrivial sharing groups the lift ties; () unshared
    """The groups whose Tucker slots the lift ties (one per tied filter), checked against the filters."""
    if lift_factors.shared_data is None:
        return ()
    groups = sharing_module.nontrivial_groups(lift_factors.shared_data.groups)
    if len(groups) != len(lift_factors.tied_filters):
        raise ValueError('the lift factors carry %d tied filters for %d nontrivial sharing groups -- build them '
                         'with sharing.fv_tied_lift_factors' % (len(lift_factors.tied_filters), len(groups)))
    return groups


def tv_corewise_lift(
        frame:          typ.Tuple[
            typ.Sequence[NDArray],              # down_tucker_cores. len=d, elm_shape=C+(nDi, Ni)
            typ.Sequence[NDArray],              # up_tt_cores.       len=d, elm_shape=C+(rLi, nUi, rR(i+1))
            typ.Sequence[NDArray],              # left_tt_cores.     len=d, elm_shape=C+(rLi, nDi, rL(i+1))
            typ.Sequence[NDArray],              # right_tt_cores.    len=d, elm_shape=C+(rRi, nDi, rR(i+1))
        ],
        coordinates:    typ.Tuple[
            typ.Sequence[NDArray],              # tucker_coordinates. len=d, elm_shape=K+C+(nUi, Ni)
            typ.Sequence[NDArray],              # tt_coordinates.    len=d, elm_shape=K+C+(rLi, nDi, rR(i+1))
        ],
        lift_factors:   fv_operations.LiftFactors,  # the frame's, fv_operations.fv_lift_factors; stack C
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],                    # Bdot. len=d, elm_shape=K+C+(nDi, Ni)
    typ.Tuple[NDArray, ...],                    # Gdot. len=d, elm_shape=K+C+(rLi, nDi, rL(i+1))
]:
    '''Lift frame coordinates to raw core variations: ``theta_hat``, the lift of ``v``.

    ``Bdot_i = (S_i^T)^{+eps} V_i``,   ``Gdot_i = H_i x_3 T_i^{+eps}`` (``i <= d-2``),   ``Gdot_{d-1} = H_{d-1}``,

    with the frame's damped pseudo-inverses ``lift_factors``
    (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_lift_factors`). The output is a variation of the point's
    cores in left-canonical form, ``theta = (D, (L[0], ..., L[d-2], Hc[d-1]))``
    (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`): at ``eps = 0``,

    ``tv_to_dense(t3_corewise_frame(theta), theta_hat) == tv_to_dense(frame, v)``

    for **any** coordinates ``v`` -- gauged or not -- on every numerically full-rank frame
    ``t3_orthogonal_representations`` builds, minimal or not (the pseudo-inverses are exact one-sided inverses
    there); at a rank-deficient point the clipped directions drop out, ``dPhi[theta_hat] = E(Q v)`` (see
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_lift_factors`). This is how a tangent
    direction reaches the core parametrization ``Phi``: the second derivative of ``Phi`` along
    ``theta_hat`` is what carries the curvature (Weingarten) term of the Riemannian Hessian (Absil, Mahony &
    Trumpf (2013), "An extrinsic look at the Riemannian Hessian"). Its corewise direction
    ``theta_hat = (Bdot, Gdot)`` moves the point's own raw cores, so it takes ``B``.

    The last TT slot passes through **undamped**: ``H_{d-1}`` multiplies no inverse. A damping ``eps > 0``
    bounds every other slot by ``1/(2 eps)`` near a rank drop; the identity then holds to
    ``O(eps^2 / sigma^2)`` on the well-conditioned directions. The transpose
    :py:func:`tv_corewise_lift_transpose` uses the SAME factors, so the composition -- the lift's adjoint,
    then ``K``, then the lift -- is symmetric for every ``eps``.

    **Shared points.** With tied lift factors (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors`) each
    nontrivial sharing group's Tucker slots lift to ONE factor direction, ``Bdot_g = M_g^{+eps} [V_i1; ...]``
    against the stacked ``M_g = [S_i1^T; ...]``, the same array at every group mode -- the lift of the tied
    parametrization ``Phi(T theta_sh)``, ``T`` copying the group factor; singleton modes and the TT slots lift
    as above.

    Batching: the factors carry the frame stack ``C``; the coordinates carry ``K + C`` -- one lift per
    tangent at the common frame, the factors broadcast over ``K`` (grouped contractions, ``C`` pinned by
    the factors). ``frame`` is not read by the arithmetic -- the factors carry everything -- but keeps the
    ``(frame, coordinates)`` calling convention, and the mode counts are checked against it (structural).

    Examples
    --------
    A stack of three tangents at one frame, lifted exactly (``curvature_damping = 0``):

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), (3,))   # K = (3,), ungauged
    >>> theta_hat = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
    >>> print([b.shape for b in theta_hat[0]], [G.shape for G in theta_hat[1]])
    [(3, 2, 5), (3, 3, 6), (3, 2, 7)] [(3, 1, 2, 2), (3, 2, 3, 2), (3, 2, 2, 1)]
    >>> corewise_frame = fvc.t3_corewise_frame(fvo.fv_point_cores(frame, centers))   # at theta
    >>> print(np.allclose(tvo.tv_to_dense(corewise_frame, theta_hat), tvo.tv_to_dense(frame, v)))
    True
    '''
    tucker_coordinates, tt_coordinates = coordinates
    d = _check_lift_lengths(frame, coordinates, lift_factors, 'tv_corewise_lift')
    groups = _tied_lift_groups(lift_factors)

    tied_modes = set(ii for group in groups for ii in group)
    Bdot = [None if ii in tied_modes else
            contractions.contract('Cux,KCxn->KCun', lift_factors.tucker_pinvs[ii], tucker_coordinates[ii])
            for ii in range(d)]
    for gi, group in enumerate(groups):                                   # the tied lift: Bdot_g = M_g^{+eps} [V_i]
        Bdot_g = sharing_module._tied_filtered_solve(lift_factors.shared_data, gi, tucker_coordinates,
                                                     lift_factors.tied_filters[gi])
        for ii in group:
            Bdot[ii] = Bdot_g                                             # ONE array per group (T copies it)
    Gdot = tuple(contractions.contract('KCaib,Cbc->KCaic', tt_coordinates[ii], lift_factors.bond_pinvs[ii])
                 for ii in range(d - 1)) + (tt_coordinates[d - 1],)       # the last TT slot: undamped
    return tuple(Bdot), Gdot


def tv_corewise_lift_transpose(
        frame:              typ.Tuple[
            typ.Sequence[NDArray],              # down_tucker_cores. len=d, elm_shape=C+(nDi, Ni)
            typ.Sequence[NDArray],              # up_tt_cores.       len=d, elm_shape=C+(rLi, nUi, rR(i+1))
            typ.Sequence[NDArray],              # left_tt_cores.     len=d, elm_shape=C+(rLi, nDi, rL(i+1))
            typ.Sequence[NDArray],              # right_tt_cores.    len=d, elm_shape=C+(rRi, nDi, rR(i+1))
        ],
        core_directions:    typ.Tuple[
            typ.Sequence[NDArray],              # raw Tucker-core variations. len=d, elm_shape=K+C+(nDi, Ni)
            typ.Sequence[NDArray],              # raw TT-core variations.     len=d, elm_shape=K+C+(rLi, nDi, rL(i+1))
        ],
        lift_factors:       fv_operations.LiftFactors,  # the frame's, fv_operations.fv_lift_factors; stack C
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],                    # UNGAUGED tucker_coordinates. len=d, elm_shape=K+C+(nUi, Ni)
    typ.Tuple[NDArray, ...],                    # UNGAUGED tt_coordinates.    len=d, elm_shape=K+C+(rLi, nDi, rR(i+1))
]:
    '''The transpose of :py:func:`tv_corewise_lift`: raw core variations back to frame coordinates.

    ``V_i = ((S_i^T)^{+eps})^T Bdot_i``,   ``H_i = Gdot_i x_3 (T_i^{+eps})^T`` (``i <= d-2``),
    ``H_{d-1} = Gdot_{d-1}``,

    the exact adjoint of the lift in the coordinate (corewise) inner products,
    ``<L v, y>_raw == <v, L^T y>_frame`` per ``K + C`` element, for every damping -- the same
    ``lift_factors`` serve both directions, which is what keeps ``L^T K L`` symmetric. The result is
    **ungauged**: compose with :py:func:`tv_orthogonal_gauge_projection` for gauged coordinates (the
    Riemannian Hessian applies the projection outside, ``Pi L^T K L Pi``).

    With tied lift factors (a shared point) each group's raw Tucker coordinates are summed over the group's
    copies (``T^T``) and mapped back by the tied solve's adjoint, ``[V_i1; ...] = (M_g^{+eps})^T sum_i Bdot_i``;
    the result is ungauged and untied -- the shared Hessian's ``Pi_sh`` ties it.

    Batching as the lift: factors ``C``, coordinates ``K + C``. ``frame`` keeps the calling convention and
    is checked structurally (mode counts), not read.

    Examples
    --------
    The adjoint identity, at a damping where the lift is no longer an exact inverse:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.base.corewise as cw
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> lf = fvo.fv_lift_factors(frame, centers, 1e-2)
    >>> v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), ())
    >>> y = tuple(tuple(np.random.randn(*G.shape) for G in cores)                # raw, shaped like the point's cores
    ...           for cores in fvo.fv_point_cores(frame, centers))
    >>> Lv, LTy = tvo.tv_corewise_lift(frame, v, lf), tvo.tv_corewise_lift_transpose(frame, y, lf)
    >>> print(bool(np.isclose(cw.corewise_dot(Lv, y), cw.corewise_dot(v, LTy))))
    True
    '''
    Bdot, Gdot = core_directions
    d = _check_lift_lengths(frame, core_directions, lift_factors, 'tv_corewise_lift_transpose')
    groups = _tied_lift_groups(lift_factors)

    tied_modes = set(ii for group in groups for ii in group)
    V = [None if ii in tied_modes else
         contractions.contract('Cux,KCun->KCxn', lift_factors.tucker_pinvs[ii], Bdot[ii])
         for ii in range(d)]
    for gi, group in enumerate(groups):                                   # T^T, then the tied solve's adjoint
        Y_g = Bdot[group[0]]
        for ii in group[1:]:
            Y_g = Y_g + Bdot[ii]                                          # Y_g = sum over the group's copies
        blocks = sharing_module._tied_filtered_solve_transpose(lift_factors.shared_data, gi, Y_g,
                                                               lift_factors.tied_filters[gi])
        for ii, V_i in zip(group, blocks):
            V[ii] = V_i
    H = tuple(contractions.contract('KCaic,Cbc->KCaib', Gdot[ii], lift_factors.bond_pinvs[ii])
              for ii in range(d - 1)) + (Gdot[d - 1],)                    # the last TT slot: undamped
    return tuple(V), H


def _tangent_stack_split(
        frame,       # (UU, DD, LL, RR), each core stack = G
        coordinates, # (VV, HH), each core stack = K + C
) -> typ.Tuple[int, int]:  # (|K|, |C|)
    """Recover the tangent-stack / frame-stack split from a (frame, coordinates) data pair.

    The frame cores carry only the frame stack C; the coordinate cores carry the full stack K + C (the
    extra tangent stack K outermost). So |C| comes from a frame core and |K| is the remainder.
    """
    n_frame = len(frame[0][0].shape) - 2       # |C|   (down core: stack + (nD, N))
    n_full = len(coordinates[0][0].shape) - 2  # |K+C| (tucker coordinate: stack + (nU, N))
    return n_full - n_frame, n_frame


def _pair_frame_leaves(
        frame_tree,        # C-shaped tree of frame-data tuples,      n_frame levels deep
        coordinates_tree,  # C-shaped tree of coordinates-data tuples, n_frame levels deep
        n_frame:     int,  # frame-stack depth |C|
):  # -> C-shaped tree of (frame_data, coordinates_data) pairs
    """Pair a frame-data tree and a coordinates-data tree (same C-shaped outer structure, n_frame axes
    deep) leaf-by-leaf into one C-shaped tree of ``(frame_data, coordinates_data)`` pairs.

    Not a :py:func:`stacking.tree_zip`: the data-tuple leaves are themselves sequences, so tree_zip
    would recurse into the cores. We stop at the known frame-stack depth ``n_frame`` instead.
    """
    if n_frame == 0:
        return (frame_tree, coordinates_tree) # both are single data tuples -> one pair
    return tuple(_pair_frame_leaves(b, v, n_frame - 1)
                 for b, v in zip(frame_tree, coordinates_tree))


def _unpair_frame_leaves(
        paired_tree,        # C-shaped tree of (frame_data, coordinates_data) pairs
        n_frame:     int,   # frame-stack depth |C|
):  # -> (frame_tree, coordinates_tree), each C-shaped
    """Inverse of :py:func:`_pair_frame_leaves`: split a C-shaped tree of ``(frame_data,
    coordinates_data)`` pairs back into a ``(frame_tree, coordinates_tree)``.
    """
    if n_frame == 0:
        return paired_tree  # already a single (frame_data, coordinates_data) pair
    split = [_unpair_frame_leaves(p, n_frame - 1) for p in paired_tree]
    return tuple(s[0] for s in split), tuple(s[1] for s in split)


def tv_unstack_tangent_stack(
        frame,       # (UU, DD, LL, RR), each core stack = G
        coordinates, # (VV, HH), each core stack = K + C
):  # -> array-like tree (shape V) of coordinates-data tuples (each stack = G)
    """Peel the tangent stack K off the coordinates, returning a K-shaped tree of coordinate-data.

    The base point is shared across V, so the frame cores are untouched (the caller pairs the same
    frame with every leaf). Inverse of :py:func:`tv_stack_tangent_stack`.
    """
    n_tangent, _ = _tangent_stack_split(frame, coordinates)
    return stacking.unstack(coordinates, axes=tuple(range(n_tangent)))


def tv_stack_tangent_stack(
        coordinates_tree, # array-like tree (shape V) of coordinates-data tuples (each stack = G)
):  # -> coordinates-data tuple (stack = K + C)
    """Stack a K-shaped tree of coordinate-data over the tangent stack K (outermost).

    Inverse of :py:func:`tv_unstack_tangent_stack`.
    """
    return stacking.basic_ragged_stack(coordinates_tree)


def tv_unstack_frame_stack(
        frame,       # (UU, DD, LL, RR), each core stack = G
        coordinates, # (VV, HH), each core stack = K + C
):  # -> array-like tree (shape G) of (frame_data, coordinates_data) pairs
    """Peel the frame stack C off both the frame and the coordinates, returning a C-shaped tree whose
    leaves are ``(frame_data, coordinates_data)`` pairs -- one single-base-point tangent per leaf.

    Each frame-data leaf has stack () (a single base point); each coordinates-data leaf has stack K.
    The frame stack is the *inner* part of the coordinate stack (K + C), so it is peeled from the
    interior axes of the coordinate cores. The frame and coordinate leaves are paired for you (a plain
    :py:func:`stacking.tree_zip` cannot do it -- it would recurse into the data-tuple leaves -- so a
    backend user would otherwise have to hand-roll a depth-aware zip). Inverse of
    :py:func:`tv_stack_frame_stack`.
    """
    n_tangent, n_frame = _tangent_stack_split(frame, coordinates)
    frame_tree = stacking.unstack(frame, axes=tuple(range(n_frame)))
    coordinates_tree = stacking.unstack(coordinates, axes=tuple(range(n_tangent, n_tangent + n_frame)))
    return _pair_frame_leaves(frame_tree, coordinates_tree, n_frame)


def tv_stack_frame_stack(
        paired_tree,  # array-like tree (shape G) of (frame_data, coordinates_data) pairs
):  # -> (
    #        frame-data,       # stack = G
    #        coordinates-data, # stack = K + C
    #    )
    """Stack a C-shaped tree of ``(frame_data, coordinates_data)`` pairs over the frame stack C.

    The frame stack is placed *innermost* (the coordinate stack becomes K + C), matching the frame-inner
    convention. Takes exactly the paired-tree layout that :py:func:`tv_unstack_frame_stack` produces (its
    inverse), so a backend user round-trips without splitting the pairs by hand.
    """
    n_frame = stacking.tree_depth(paired_tree) - 3   # |C|; a (frame_data, coordinates_data) leaf is 3 levels deep
    frame_tree, coordinates_tree = _unpair_frame_leaves(paired_tree, n_frame)
    frame = stacking.basic_ragged_stack(frame_tree)                      # G at leading -> stack = G
    n_tangent = len(stacking.get_first_leaf(coordinates_tree).shape) - 2 # |K| (a tucker coordinate leaf)
    coordinates = stacking.stack(coordinates_tree, axes=tuple(range(n_tangent, n_tangent + n_frame)))
    return frame, coordinates


def tv_gauge_residual(
        frame: typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates
            typ.Sequence[NDArray],  # tt_coordinates
        ],

        scale:      typ.Optional[NDArray] = None,  # operand scale, broadcastable to K+C (trailing axes), >= 0; None = own norm
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
) -> NDArray:  # shape = coordinate stack_shape (K+C); per stack element (scalar/0-d when unstacked)
    '''Max violation of the gauge conditions for a tangent vector, **per stack element**.

    The gauged tangent space requires each tucker coordinate orthogonal to its down-core, and each
    left-interior tt coordinate orthogonal to its left-core (see :py:func:`tv_orthogonal_gauge_projection`).
    **Relative**: the gauge grams ``D V^T`` / ``L^T H`` are divided by the coordinate norm of the WHOLE
    tangent (all coordinate cores, per stack element; ``D`` / ``L`` are orthonormal, so the ratio is in
    ``[0, 1]``, a zero tangent is trivially gauged, and a single vanishing core -- e.g. the first TT coordinate
    at a rank-1 bond -- does not divide noise by noise). Returns the max over the checks, reduced over the **non-stack** axes (shape = the
    coordinate stack ``K+C``); a caller thresholds it against a RELATIVE tolerance. (Until 2026-08-22 this
    was the absolute ``max|D V^T|``, which scales with the tangent: a correctly gauged tangent of norm
    ``>~1e8`` -- or ``>~50`` on jax float32 -- failed the safe-mode check, and a tiny ungauged one passed.)

    **The operand scale** (``scale``). Relative-to-itself is the right yardstick for a tangent computed
    directly (a projection, a gradient), but not for one formed by **cancellation**: ``a - b`` of two gauged
    tangents that agree to ``1e-8`` (the finite-difference check ``H_fd - H p``) carries each operand's
    roundoff gauge violation, ``~1e-16 * ||a||``, over a norm of only ``~1e-8 * ||a||`` -- self-relative
    ``~1e-8``, a false failure at a ``1e-9`` tolerance. Pass the operands' scale -- ``max(||a||, ||b||)`` for
    ``a +- b``, ``|c| * ||a||`` for ``c * a`` (per stack element; the norms from
    :py:func:`~t3toolbox.backend.base.corewise.corewise_stack_norm`) -- and the grams are divided by
    ``max(||v||, scale)`` instead: a **floor** on the denominator, so passing a scale never makes the check
    stricter than the default and ``scale = 0`` is the default. ``scale`` is broadcast against the stack
    ``K+C`` by numpy's trailing-axis rule (a scalar, a ``C``-shaped or a ``K+C``-shaped array); any other
    shape raises. ``scale=None`` (the default) is the self-relative residual, unchanged. The frontend
    ``T3Tangent`` tracks this for you (:py:attr:`~t3toolbox.tangent_vectors.T3Tangent.gauge_residual`).

    Examples
    --------
    Two gauged tangents that agree to ``1e-8``: their difference is gauged to roundoff relative to the
    operands, not relative to its own tiny norm:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.backend.base.corewise as cw
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> np.random.seed(0)
    >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
    >>> a = t3m.MANIFOLD.randn(frame).coordinates                                # gauged to roundoff
    >>> b = cw.corewise_add(a, cw.corewise_scale(t3m.MANIFOLD.randn(frame).coordinates, 1e-8))
    >>> diff = cw.corewise_sub(a, b)                                             # norm ~1e-8 * ||a||
    >>> print(float(tvo.tv_gauge_residual(frame.data, diff)) > 1e-9)             # self-relative: noise / tiny norm
    True
    >>> s = np.maximum(cw.corewise_stack_norm(a, 0), cw.corewise_stack_norm(b, 0))
    >>> print(float(tvo.tv_gauge_residual(frame.data, diff, scale=s)) < 1e-14)   # relative to the operands
    True

    Each boundary leg must be open (``None``) or of size 1 (``'ones'``); otherwise ``ValueError``
    (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_require_legs_open_or_size_one`).
    '''
    fv_operations.fv_require_legs_open_or_size_one(frame, left_boundary, right_boundary,
                                                   who or 'tv_gauge_residual')
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, coordinates, scale)))
    # the tangent's coordinate norm per stack element (all cores), the scale the grams are relative to
    norm_sq = sum(xnp.sum(V * V, axis=(-2, -1)) for V in tucker_coordinates) \
        + sum(xnp.sum(H * H, axis=(-3, -2, -1)) for H in tt_coordinates)
    if scale is None:
        denominator = xnp.maximum(xnp.sqrt(norm_sq), np.finfo(float).tiny)
    else:
        own_norm = xnp.sqrt(norm_sq)
        _check_gauge_scale_shape(scale, own_norm.shape, 'tv_gauge_residual')
        denominator = xnp.maximum(xnp.maximum(own_norm, scale), np.finfo(float).tiny)   # the operands' floor
    devs = []
    for D, V in zip(down_tucker_cores, tucker_coordinates):
        g = xnp.einsum('...ia,...ja->...ij', D, V)
        devs.append(xnp.max(xnp.abs(g), axis=(-2, -1)))   # keep stack, max over the gauge-gram axes
    for L, H in zip(left_tt_cores[:-1], tt_coordinates[:-1]):
        g = xnp.einsum('...abi,...abj->...ij', L, H)
        devs.append(xnp.max(xnp.abs(g), axis=(-2, -1)))
    return xnp.max(xnp.stack(devs), axis=0) / denominator   # max over the checks, keep stack_shape; relative


def _check_gauge_scale_shape(
        scale,                                  # the operand scale passed to a *_gauge_residual
        stack_shape:    typ.Tuple[int, ...],    # the coordinate stack K+C
        who:            str,
) -> None:
    '''Structural check (always on): ``scale`` must broadcast against the coordinate stack ``K+C`` by numpy's
    trailing-axis rule WITHOUT growing it (a scalar, ``C``, or ``K+C``). Shared with the uniform twin.'''
    try:
        out = np.broadcast_shapes(tuple(np.shape(scale)), tuple(stack_shape))
    except ValueError:
        out = None
    if out != tuple(stack_shape):
        raise ValueError('%s: scale of shape %s does not broadcast against the coordinate stack K+C = %s '
                         '(pass a scalar, a C-shaped or a K+C-shaped array)'
                         % (who, tuple(np.shape(scale)), tuple(stack_shape)))


def tv_retract(
        frame:        typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores. len=d, elm_shape=C+(nDi, Ni)
            typ.Sequence[NDArray],  # up_tt_cores.       len=d, elm_shape=C+(rLi, nUi, rR(i+1))
            typ.Sequence[NDArray],  # left_tt_cores.     len=d, elm_shape=C+(rLi, nDi, rL(i+1))
            typ.Sequence[NDArray],  # right_tt_cores.    len=d, elm_shape=C+(rRi, nDi, rR(i+1))
        ],
        centers:      typ.Tuple[
            typ.Sequence[NDArray],  # Vc, the Tucker centers. len=d, elm_shape=C+(nUi, Ni)
            typ.Sequence[NDArray],  # Hc, the TT centers.     len=d, elm_shape=C+(rLi, nDi, rR(i+1))
        ],
        coordinates:  typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates. len=d, elm_shape=K+C+(nUi, Ni)
            typ.Sequence[NDArray],  # tt_coordinates.    len=d, elm_shape=K+C+(rLi, nDi, rR(i+1))
        ],
        shared_data:  typ.Optional['sharing_module.SharedFrameData'] = None,  # tied retraction (SF-T3)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores (retracted T3, the point's ranks). len=d, stack K+C
    typ.Tuple[NDArray, ...],  # tt_cores. len=d, stack K+C
]:
    '''The metric-projection retraction: ``x + v`` truncated back to the point's ranks by the T3-SVD.

    ``x + v`` is the tangent whose coordinates are ``v``'s with ``Hc[d-1]`` added to the last TT slot (the point's
    coordinates, :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_coordinates`), as a doubled-rank T3
    (:py:func:`tv_to_t3`). The implicit T3-SVD truncates it to the Tucker ranks of ``D`` and the interior TT ranks
    of the point's cores (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`). The boundary legs
    are kept open: the result has the point's legs, and a leg wider than one is neither closed nor truncated.

    With ``shared_data`` (the frame's SF-T3 companion), the embedding is built TIED
    (:py:func:`tv_to_t3` with ``shared_data``) and truncated by the GROUPED T3-SVD, so the
    retracted point's group factors are exactly one shared array per group -- the shared
    manifold's retraction.

    Examples
    --------
    ``retract(0)`` is the point, and ``retract(t v) = x + t v + O(t^2)``:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> import t3toolbox.backend.algebra.t3_conversions as t3c
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame))
    >>> zero = fvo.fv_coordinates_zeros(fvo.fv_coordinate_shapes(frame))
    >>> bool(np.allclose(t3c.t3_to_dense(tvo.tv_retract(frame, centers, zero)), x.to_dense()))
    True
    >>> t = 1e-4
    >>> y = t3c.t3_to_dense(tvo.tv_retract(frame, centers, (tuple(t * a for a in v[0]), tuple(t * a for a in v[1]))))
    >>> V = tvo.tv_to_dense(frame, v)
    >>> bool(np.linalg.norm(y - x.to_dense() - t * V) < 1e-3 * t * np.linalg.norm(V))
    True
    '''
    down_tucker_cores, point_tt_cores = fv_operations.fv_point_cores(frame, centers)
    doubled = tv_to_t3(frame, _add_point_coordinates(centers, coordinates), shared_data=shared_data)
    down_ranks = tuple(D.shape[-2] for D in down_tucker_cores)
    tt_ranks = tuple(G.shape[-3] for G in point_tt_cores) + (point_tt_cores[-1].shape[-1],)
    sharing_labels = (None if shared_data is None
                      else sharing_module.groups_to_labels(shared_data.groups))
    retracted, _, _ = ragged_t3svd.t3svd(doubled, max_tucker_ranks=down_ranks, max_tt_ranks=tt_ranks,
                                         sharing=sharing_labels, left_boundary=None, right_boundary=None)
    return retracted


def _add_point_coordinates(
        centers:     typ.Tuple[
            typ.Sequence[NDArray],  # Vc, the Tucker centers. len=d, elm_shape=C+(nUi, Ni)
            typ.Sequence[NDArray],  # Hc, the TT centers.     len=d, elm_shape=C+(rLi, nDi, rR(i+1))
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates. len=d, elm_shape=K+C+(nUi, Ni)
            typ.Sequence[NDArray],  # tt_coordinates.    len=d, elm_shape=K+C+(rLi, nDi, rR(i+1))
        ],
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],        # tucker_coordinates, unchanged
    typ.Tuple[NDArray, ...],        # tt_coordinates, with Hc[d-1] added to the last
]:
    """The coordinates of ``v + x``: ``Hc[d-1]`` added to the last TT slot, over any tangent stack ``K``."""
    tucker_coordinates, tt_coordinates = coordinates
    return tuple(tucker_coordinates), tuple(tt_coordinates[:-1]) + (tt_coordinates[-1] + centers[1][-1],)


def tv_squash_tails(
        frame:           typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores. len=d, elm_shape=C+(nDi, Ni)
            typ.Sequence[NDArray],  # up_tt_cores.       len=d, elm_shape=C+(rLi, nUi, rR(i+1))
            typ.Sequence[NDArray],  # left_tt_cores.     len=d, elm_shape=C+(rLi, nDi, rL(i+1))
            typ.Sequence[NDArray],  # right_tt_cores.    len=d, elm_shape=C+(rRi, nDi, rR(i+1))
        ],
        coordinates:     typ.Tuple[
            typ.Sequence[NDArray],  # V. len=d, elm_shape=K+C+(nUi, Ni)
            typ.Sequence[NDArray],  # H. len=d, elm_shape=K+C+(rLi, nDi, rR(i+1))
        ],
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rL0,) or C+(rL0,)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rRd,) or C+(rRd,)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], ...],  # the frame, squashed (fv_operations.fv_squash_tails)
    typ.Tuple[typ.Tuple[NDArray, ...], ...],  # (V, H): H[0] closed on the left, H[d-1] on the right
]:
    """A frame and coordinates at it with the closing vectors contracted into every core that carries the tensor's
    boundary legs: the frame's (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_squash_tails`), and ``H[0]``
    on the left leg, ``H[d-1]`` on the right leg.

    For every coordinates, the tensor closed with ones afterwards is the tensor closed with the vectors before. A
    base point's centers are coordinates with the stack ``C``, so they squash with this too, and stay the centers of
    the closed point. A vector closes the whole frame, so it has the frame's stack ``C`` (or none), shared by the
    stack ``K``. The squash keeps neither orthonormality nor the gauge on a leg wider than 1.
    """
    squashed = fv_operations.fv_squash_tails(frame, left_boundary, right_boundary)   # checks the vectors' shapes
    V, H = coordinates
    stack = tuple(H[0].shape[:-3])                                                   # K + C
    return squashed, (tuple(V), tt_operations.tt_squash_tails(H, _over_stack(left_boundary, stack),
                                                              _over_stack(right_boundary, stack)))


def tv_segment(
        frame:        typ.Tuple[typ.Sequence[NDArray], ...],  # (D, U, L, R), len=d each
        coordinates:  typ.Tuple[typ.Sequence[NDArray], ...],  # (V, H), len=d each
        start:        typ.Optional[int] = None,               # Python slice start (None -> 0; negatives wrap)
        stop:         typ.Optional[int] = None,               # Python slice stop  (None -> d; negatives wrap)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], ...],                  # the frame's piece (fv_operations.fv_segment)
    typ.Tuple[typ.Tuple[NDArray, ...], ...],                  # (V, H) at the sites start .. stop-1
]:
    """The piece of a frame and its coordinates (or centers) at the sites ``start, ..., stop - 1``: every store
    sliced. Inverse of :py:func:`tv_concatenate`."""
    piece = fv_operations.fv_segment(frame, start, stop)                  # checks the sites
    sites = range(len(frame[0]))[slice(start, stop)]
    return piece, tuple(tuple(c[sites.start:sites.stop]) for c in coordinates)


def tv_concatenate(
        pieces:  typ.Sequence[typ.Tuple[typ.Tuple, typ.Tuple]],  # (frame, coordinates) pairs, in order
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], ...],                     # the frame, joined (fv_operations.fv_concatenate)
    typ.Tuple[typ.Tuple[NDArray, ...], ...],                     # (V, H), joined
]:
    """Join pieces of frames with their coordinates (or centers) end to end: every store concatenated (inverse of
    :py:func:`tv_segment`). The frames join as in :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_concatenate`;
    the coordinates must have one stack ``K + C``. A join keeps no gauge: pieces gauged separately join into
    coordinates that are not gauged."""
    if len(pieces) < 1:
        raise ValueError('tv_concatenate needs at least one piece; got none')
    frame = fv_operations.fv_concatenate([f for f, _ in pieces])
    stacks = {tuple(c[0][0].shape[:-2]) for _, c in pieces}
    if len(stacks) > 1:
        raise ValueError('tv_concatenate: the pieces have different stacks K + C %s' % sorted(stacks))
    return frame, tuple(sum((tuple(c[k]) for _, c in pieces), ()) for k in range(2))
