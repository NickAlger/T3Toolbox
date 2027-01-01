# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Tangent-coordinates operations on raw (frame, coordinates) data.

``tv_to_t3`` (the tangent SUM over coordinate terms -- vs ``fv_conversions.fv_to_t3``'s single
term), its closing vectors ``tv_to_t3_boundaries``, ``tv_to_dense``, the orthogonal/oblique gauge projections, the tangent-space projections
of t3/dense operands, ``tv_retract``, ``tv_gauge_residual``, the lift of frame coordinates to raw
core variations and its transpose (``tv_corewise_lift[_transpose]``, the exact Hessian's), and the
tangent/frame stack converters.
"""
import math
from typing import Annotated, Any, Literal, Optional, Sequence, Tuple, Union
import numpy as np

import t3toolbox.backend.algebra.t3_conversions as t3_conversions
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.t3_svd as ragged_t3svd
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.stacking as stacking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, TypeMatch, match_types
from t3toolbox.backend.algebra.algebra_types import FRAME, COORDINATES

__all__ = [
    'tv_to_dense',
    'tv_to_t3',
    'tv_to_t3_boundaries',
    'tv_orthogonal_gauge_projection',
    'tv_oblique_gauge_projection',
    'tv_t3_to_cotangent',
    'tv_dense_to_cotangent',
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
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]
        ] = 'ones',
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]
        ] = 'ones',
) -> Annotated[NDArray, Spec(shape='K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')]:
    """Form the dense tensor represented by a frame-coordinates tangent vector.

    The tangent vector is the sum of the 2d single-core-replacement terms (one per Tucker hole
    and one per TT hole), each a T3 on the tangents' stack ``K + C``. They are made and added one at a time. For the
    point plus the tangent, add ``Hc[d-1]`` to the last TT coordinate first.
    Every term has the boundary legs ``rL[0]`` and ``rR[d]``; the boundary arguments close or keep them as for a
    T3 (:doc:`/boundary_legs`). A closing vector is one for all, ``(r,)``, or one per frame, ``C + (r,)``: the
    tangents ``K`` at a point share its environment.
    """
    s = match_types(tv_to_dense, locals())
    if s.took['left_boundary'] == 'shape=C+(rL[0],)':
        left_boundary = _shared_by_the_tangents(left_boundary, s['K'])
    if s.took['right_boundary'] == 'shape=C+(rR[d],)':
        right_boundary = _shared_by_the_tangents(right_boundary, s['K'])

    V = None
    for index in [(False, ii) for ii in range(s['d'])] + [(True, ii) for ii in range(s['d'])]:
        term = t3_conversions.t3_to_dense(fv_conversions.fv_to_t3(index, frame, coordinates),
                                          left_boundary, right_boundary)
        V = term if V is None else V + term
    return V


def _shared_by_the_tangents(
        boundary:  Annotated[NDArray, Spec(shape='C+(r,)')],     # a closing vector per frame
        K:         Annotated[Tuple[int, ...], Spec(value='K')],  # the stack of tangents at each frame
) -> Annotated[NDArray, Spec(shape='K+C+(r,)')]:
    """A closing vector per frame, repeated over the stack ``K`` of tangents at it (a view)."""
    xnp, _, _ = get_backend(False, is_jax_ndarray(boundary))
    return xnp.broadcast_to(boundary, tuple(K) + boundary.shape)


def tv_orthogonal_gauge_projection(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (fv_shared_frame_data)

        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='gauged V', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='gauged H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """Project the coordinates onto the gauge-satisfying subspace (orthogonal projection).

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
    s = match_types(tv_orthogonal_gauge_projection, locals(), who=who)
    return _orthogonal_gauge_projection(frame, coordinates, shared_data)


def _orthogonal_gauge_projection(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'],
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='gauged V', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='gauged H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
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
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='gauged V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='gauged H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='gauged')
]:
    """Project the coordinates onto the gauge-satisfying subspace while preserving the tangent vector.

    Generalizes Holtz, Rohwedder & Schneider (2012), "On manifolds of tensors of fixed TT-rank".
    The Tucker perturbation is made perpendicular to D (compensating through the up cores),
    then the TT coordinates are made left-perpendicular (compensating through the right cores).
    Stack-aware. Uniform twin: :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection`.

    Enforces the gauge conditions.
    """
    s = match_types(tv_oblique_gauge_projection, locals(), who=who)
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates

    use_jax = tree_contains_jax((frame, coordinates))
    xnp, _, _ = get_backend(False, use_jax)

    num_cores = s['d']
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
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame if shared_data, tied if shared_data')
        ],
        coordinates: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='tied if shared_data')
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (fv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='K+C+(rL[i]+rR[i], n[i], rL[i+1]+rR[i+1])')],
    ],
    Spec(properties='tied if shared_data')
]:  # n[i] = nD[i] + nU[i], but nD[i] + nD[i] at a tied mode
    """Doubled-rank Tucker tensor train representing a frame-coordinates tangent vector.

    With the Tucker cores left out, every site is the block core ``M_i = [[L_i, H_i], [0, R_i]]``, the first and the last too: on a
    bond, the first block is "the varied core is not yet passed" and the second "passed". The Tucker cores are ``[D_i; V_i]``, stacked
    along the Tucker-rank axis, and ``U_i``, which meets ``V_i``, stands beside ``H_i``.

    The boundary legs have two blocks as well, of sizes ``rL[0] + rR[0]`` and ``rL[d] + rR[d]``. A closing vector is given over
    both, ``(a, a')`` on the left and ``(b', b)`` on the right, and the result closed with them is, each chain with the Tucker
    cores ``D``,

        ``a dX b  +  a' (R_0 ... R_(d-1)) b  +  a (L_0 ... L_(d-1)) b'``

    where ``dX`` is the tangent's tensor with its legs open. So ``a`` and ``b`` close the tangent as ``(a, 0)`` and ``(0, b)``:
    :py:func:`tv_to_t3_boundaries` gives these, and ones in place of all of it gives another tensor (:doc:`/boundary_legs`).
    A cut at a bond leaves two chains of this same form: the chain of a piece of the tangent is the piece of its chain.

    Stack-aware. For the point plus the tangent, add ``Hc[d-1]`` to the last TT coordinate first.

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
    s = match_types(tv_to_t3, locals())
    num_cores, K, KC = s['d'], s['K'], s['K'] + s['C']
    nD, rL, rR = s['nD'], s['rL'], s['rR']
    nV = list(s['nU'])                                               # the rank of the V slot at each site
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
                nV[ii] = nD[ii]                                      # Ddot and H_i have the rank nD[i]
        tucker_coordinates = tuple(tucker_coordinates)
        up_tt_cores = tuple(up_tt_cores)

    use_jax = tree_contains_jax((frame, coordinates))
    xnp, _, _ = get_backend(False, use_jax)

    # The output is a single uniformly-stacked doubled-rank T3 (one per (v, g) pair). Its full stack
    # K+C comes from the coordinates; the frame cores carry only C (the shared base point), so broadcast
    # every frame-derived core up to K+C -- replicating the base point over the tangent stack K -- so
    # each concatenated doubled-rank core is uniformly stacked. No-op when K=() (the plain stack C).
    over_K = lambda core: xnp.broadcast_to(core, K + core.shape)     # a frame core, C+(...), over K
    down_tucker_cores = [over_K(D) for D in down_tucker_cores]
    up_tt_cores       = [over_K(U) for U in up_tt_cores]
    left_tt_cores     = [over_K(L) for L in left_tt_cores]
    right_tt_cores    = [over_K(R) for R in right_tt_cores]

    # Tucker cores: [D_i ; V_i] stacked along the Tucker-rank axis.
    x_tucker_cores = [xnp.concatenate([D, V], axis=-2) for D, V in zip(down_tucker_cores, tucker_coordinates)]
    if shared_data is not None:
        # the group inputs are identical objects, so the concatenations are value-equal;
        # assign ONE array per group (structural tie, never floating-point agreement)
        for group in sharing_module.nontrivial_groups(shared_data.groups):
            for ii in group[1:]:
                x_tucker_cores[ii] = x_tucker_cores[group[0]]

    # Every site is [L, H; 0, R] at the slots of D and [0, U; 0, 0] at those of V.
    def zeros(ii, a, n, b):
        return xnp.zeros(KC + (a, n, b), dtype=up_tt_cores[ii].dtype)

    x_tt_cores = []
    for ii in range(num_cores):
        L, R, U, H = left_tt_cores[ii], right_tt_cores[ii], up_tt_cores[ii], tt_coordinates[ii]
        top    = [xnp.concatenate([L, zeros(ii, rL[ii], nV[ii], rL[ii + 1])], axis=-2), xnp.concatenate([H, U], axis=-2)]
        bottom = [zeros(ii, rR[ii], nD[ii] + nV[ii], rL[ii + 1]),
                  xnp.concatenate([R, zeros(ii, rR[ii], nV[ii], rR[ii + 1])], axis=-2)]
        x_tt_cores.append(xnp.concatenate([xnp.concatenate(row, axis=-1) for row in (top, bottom)], axis=-3))

    return tuple(x_tucker_cores), tuple(x_tt_cores)


def tv_to_t3_boundaries(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(rL[0],) if left_open]+(rL[0]+rR[0],)')],   # (a, 0); open: (I, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(rR[d],) if right_open]+(rL[d]+rR[d],)')],  # (0, b); open: (0, I)
]:
    """The closing vectors of :py:func:`tv_to_t3`'s result, ``(a, 0)`` and ``(0, b)``, from closing vectors ``a``, ``b`` of the
    frame's legs ``rL[0]``, ``rR[d]``: closed with them, it is the tangent's tensor closed with ``a``, ``b``.

    ``'open'`` gives the identity in place of a vector, ``(I, 0)`` or ``(0, I)``: row ``k`` closes the result where the environment is
    slot ``k`` of the frame's leg. Of the frame and the coordinates only the boundary legs and the stacks are read.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.t3_conversions as t3_conversions
    >>> import t3toolbox.backend.algebra.tv_operations as tv_operations
    >>> np.random.seed(0)
    >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((4, 5, 6), (3, 4, 3), (2, 3, 3, 1))).frame
    >>> v = t3m.MANIFOLD.randn(frame).coordinates
    >>> a = np.array([2.0, 3.0])
    >>> left, right = tv_operations.tv_to_t3_boundaries(frame.data, v, a)
    >>> print(left, right)
    [2. 3. 0. 0.] [0. 1.]
    >>> closed = t3_conversions.t3_to_dense(tv_operations.tv_to_t3(frame.data, v), left, right)
    >>> bool(np.allclose(closed, tv_operations.tv_to_dense(frame.data, v, a)))
    True
    """
    s = match_types(tv_to_t3_boundaries, locals())
    d, rL, rR = s['d'], s['rL'], s['rR']
    return t3_operations._two_block_boundaries(left_boundary, right_boundary, (rL[0], rR[0]), (rL[d], rR[d]), s['K'], s['C'], coordinates[1][0])


def _over_stack(
        core:    NDArray,          # its stack axes, each of the size in stack or 1, then its own axes
        stack:   Tuple[int, ...],
        n_core:  int,              # the number of the core's own axes
) -> NDArray:  # the core with that stack
    """A core repeated along the stack axes where it has size 1."""
    if core.shape[:-n_core] == tuple(stack):
        return core
    xnp, _, _ = get_backend(False, tree_contains_jax(core))
    return xnp.broadcast_to(core, tuple(stack) + core.shape[-n_core:])


def _require_the_frames_legs(
        who:   str,              # the function that needs it
        x:     Tuple[int, int],  # the sizes of the tensor's boundary legs, left and right
        frame: Tuple[int, int],  # of the frame's
) -> None:
    """The projection contracts the boundary legs of a tensor with those of the frame."""
    for side, a, b in zip(('left', 'right'), x, frame):
        if a != b:
            raise ValueError('%s: the %s boundary leg of the tensor has size %d and that of the frame %d. The projection contracts the two '
                             'with each other, so they need one size; to close a leg of the tensor, squash it first (squash_tails). The legs of the T3 of '
                             'a tangent have two blocks: use MANIFOLD.transport, or the T3 on the legs of its point, to_t3_fixed_environment().' % (who, side, a, b))


def tv_t3_to_cotangent(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],  # any frame, orthonormal or not
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='K+~C+(nZ[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='K+~C+(rZ[i], nZ[i], rZ[i+1])')],
        ],  # an axis of size 1 in ~C: one tensor for that axis of the frames

        who: Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:
    """The covector ``v -> <v, x>`` on the tangent vectors at a frame, for a Tucker tensor train ``x``: its values on the vectors of the frame.

    Each value is the inner product of ``x`` with the frame, where one core is left out::

        V[i][k, o] = <U_k e_o, x>                     H[i][a, n, b] = <L_a D_n R_b, x>

        +---------- x ----------+                     +---------- x ----------+
        |           | o         |                     |           |           |
      left                    right                 left         D[i]       right
      vectors               vectors                 vectors       |        vectors
        |                       |                     |           |           |
        +--------- U[i] --------+                     | a         | n         | b
                    | k

    For a tangent ``v`` with any coordinates, gauged or not, their dot with ``(V, H)`` is ``<v, x>``, the boundary legs of both contracted with each other. So the sizes of the legs
    must agree (``ValueError``; :doc:`/boundary_legs`).

    At an orthonormal frame the gauge projection of these values gives the vector that represents the covector, the projection of ``x`` onto the tangent space
    (:py:func:`tv_project_t3_onto_tangent_space`). :py:func:`tv_dense_to_cotangent` is the same for a dense tensor.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.tv_operations import tv_t3_to_cotangent, tv_to_dense
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6), (4, 4), (1, 3, 1))
    >>> frame = tuple(tuple(np.random.randn(*shape) for shape in cores) for cores in (            # down, up, left, right
    ...     ((2, 5), (3, 6)), ((1, 2, 2), (2, 2, 1)), ((1, 2, 2), (2, 3, 2)), ((2, 2, 2), (2, 3, 1))))
    >>> V, H = tv_t3_to_cotangent(frame, x.data)
    >>> v = tuple(np.random.randn(*a.shape) for a in V), tuple(np.random.randn(*a.shape) for a in H)
    >>> value = sum(np.sum(a * b) for a, b in zip((*V, *H), (*v[0], *v[1])))
    >>> print(np.allclose(value, np.sum(tv_to_dense(frame, v) * x.to_dense())))
    True
    """
    s = match_types(tv_t3_to_cotangent, locals(), who=who)
    who = who or 'tv_t3_to_cotangent'
    _require_the_frames_legs(who, (s['rZ'][0], s['rZ'][s['d']]), (s['rL'][0], s['rR'][s['d']]))
    x = tuple(tuple(_over_stack(c, s['K'] + s['C'], n) for c in cores) for cores, n in zip(x, (2, 3)))
    return t3_linalg._inner_product_frame_transpose(frame, x, 'open', 'open')


def tv_project_t3_onto_tangent_space(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='K+~C+(nZ[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='K+~C+(rZ[i], nZ[i], rZ[i+1])')],
        ],  # an axis of size 1 in ~C: one tensor for that axis of the frames
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (fv_shared_frame_data)

        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='gauged V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='gauged H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """Orthogonal projection of a Tucker tensor train onto the tangent space at an orthogonal frame.

    The boundary legs of ``x`` are contracted with the frame's, so their sizes must agree (``ValueError``; :doc:`/boundary_legs`).

    Returns gauged coordinates representing the orthogonal projection of ``x`` *directly* onto the
    tangent space (a linear subspace); it does not subtract the base point. The frame must be an
    orthogonal representation (minimal rank is *not* required). Stack-aware: ``x`` has a stack ``K + C``, ``K``
    tensors for each frame; an axis of size 1 in place of one of ``C`` is one tensor projected at every frame along it. Uniform twin:
    :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space`.

    It is the vector that represents the covector ``v -> <v, x>``: the gauge projection of the values of :py:func:`tv_t3_to_cotangent`.
    """
    match_types(tv_project_t3_onto_tangent_space, locals(), who=who)
    who = who or 'tv_project_t3_onto_tangent_space'
    return _orthogonal_gauge_projection(frame, tv_t3_to_cotangent(frame, x, who=who), shared_data)


def _with_closed_legs(
        Z:         Annotated[NDArray, Spec(shape='stack+[(r[0],)]+E+[(r[d],)]')],    # the axes of the open legs
        n_stack:   int,                                                                # the number of axes of the stack
        sizes:     Tuple[int, int],                                                    # of the two legs, left and right
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]],
) -> Annotated[NDArray, Spec(shape='stack+(r[0],)+E+(r[d],)')]:
    """``Z`` with an axis for each closed leg, holding its closing vector: ``a`` times ``Z`` times ``b``."""
    xnp, _, _ = get_backend(False, tree_contains_jax((Z, left_boundary, right_boundary)))
    def placed(boundary, size, n_after):   # the vector, with axes of size 1 for the modes; C lines up from the right
        v = xnp.ones((size,), dtype=Z.dtype) if isinstance(boundary, str) else boundary
        return v.reshape(v.shape[:-1] + (1,) * n_after[0] + (size,) + (1,) * n_after[1])
    if not tt_operations.tt_boundary_is_open(left_boundary):
        modes = Z.ndim - n_stack
        Z = Z.reshape(Z.shape[:n_stack] + (1,) + Z.shape[n_stack:]) * placed(left_boundary, sizes[0], (0, modes))
    if not tt_operations.tt_boundary_is_open(right_boundary):
        modes = Z.ndim - n_stack
        Z = Z[..., None] * placed(right_boundary, sizes[1], (modes, 0))
    return Z


def tv_dense_to_cotangent(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],  # any frame, orthonormal or not
        Z: Annotated[NDArray, Spec(shape='K+~C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
        who:             Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:
    """The covector ``v -> <v, Z>`` on the tangent vectors at a frame, for a dense tensor ``Z``: its values on the vectors of the frame.

    What the values are, with a diagram, is in :py:func:`tv_t3_to_cotangent`, which is the same for a Tucker tensor train.

    The boundary arguments say how ``Z`` meets the legs of the frame (:doc:`/boundary_legs`). An open leg (``'open'``) is an axis of ``Z``, the left one before the modes and the
    right one after them, as ``to_dense`` returns them. A leg closed with a vector ``a`` is not an axis of ``Z``, and the covector is then ``v -> <v closed with a, Z>``.

    ``Z`` is contracted with the frame from the left, one mode at a time, and for each mode then from the right. No large Tucker tensor train is made.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.tv_operations import tv_dense_to_cotangent, tv_to_dense
    >>> np.random.seed(0)
    >>> frame = tuple(tuple(np.random.randn(*shape) for shape in cores) for cores in (            # down, up, left, right
    ...     ((2, 5), (3, 6)), ((1, 2, 2), (2, 2, 1)), ((1, 2, 2), (2, 3, 2)), ((2, 2, 2), (2, 3, 1))))
    >>> Z = np.random.randn(5, 6)
    >>> V, H = tv_dense_to_cotangent(frame, Z)
    >>> v = tuple(np.random.randn(*a.shape) for a in V), tuple(np.random.randn(*a.shape) for a in H)
    >>> value = sum(np.sum(a * b) for a, b in zip((*V, *H), (*v[0], *v[1])))
    >>> print(np.allclose(value, np.sum(tv_to_dense(frame, v) * Z)))
    True
    """
    s = match_types(tv_dense_to_cotangent, locals(), who=who)
    who = who or 'tv_dense_to_cotangent'
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    d, Ns, rL, rR = s['d'], s['N'], s['rL'], s['rR']

    use_jax = tree_contains_jax((frame, Z))
    xnp, _, _ = get_backend(False, use_jax)

    r0, rd = rL[0], rR[d]                                   # the leg axes of Z
    stack = s['K'] + s['C']
    ns = len(stack)                                         # number of leading stack axes

    # Left sweep: EL[i] is Z with modes 0..i-1 absorbed into the left bond r_i (modes i..d-1 still
    # open), shape stack + (r_i, N_i, N_{i+1}, ..., N_{d-1}, rd).
    Z = _over_stack(Z, stack, Z.ndim - ns)
    Z = _with_closed_legs(Z, ns, (r0, rd), left_boundary, right_boundary)
    EL = [Z.reshape(stack + (r0,) + Ns + (rd,))]
    for ii in range(d - 1):
        cur = EL[ii]
        cur = cur.reshape(stack + (rL[ii], Ns[ii], math.prod(Ns[ii + 1:]) * rd))
        cur = xnp.einsum('...axm,...nx->...anm', cur, down_tucker_cores[ii])  # absorb N_i into the Tucker rank
        cur = xnp.einsum('...anm,...anb->...bm', cur, left_tt_cores[ii])      # ... then into the left bond
        EL.append(cur.reshape(stack + (rL[ii + 1],) + Ns[ii + 1:] + (rd,)))

    # Each slot: right-reduce EL[i]'s remaining modes (i+1..d-1) into the right bond r_{i+1}, giving the
    # shared core_env_i, then read off both values.
    V, H = [], []
    for ii in range(d):
        cur = EL[ii]
        r_i, N_i = rL[ii], Ns[ii]
        keep = r_i * N_i
        cur = cur.reshape(stack + (keep,) + Ns[ii + 1:] + (rd,))  # trailing: the right boundary bond r_d
        for jj in range(d - 1, ii, -1):
            lead = math.prod(cur.shape[ns:-2])
            N_j, b = cur.shape[-2], cur.shape[-1]
            cur = cur.reshape(stack + (lead, N_j, b))
            cur = xnp.einsum('...mxb,...nx->...mnb', cur, down_tucker_cores[jj])  # absorb N_j into the Tucker rank
            cur = xnp.einsum('...mnb,...anb->...ma', cur, right_tt_cores[jj])     # ... then into the right bond
            cur = cur.reshape(stack + (keep,) + Ns[ii + 1:jj] + (rR[jj],))
        core_env = cur.reshape(stack + (r_i, N_i, cur.shape[-1]))  # (r_i, N_i, r_{i+1})
        H.append(xnp.einsum('...axb,...nx->...anb', core_env, down_tucker_cores[ii]))
        V.append(xnp.einsum('...axb,...anb->...nx', core_env, up_tt_cores[ii]))

    return tuple(V), tuple(H)


def tv_project_dense_onto_tangent_space(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        Z:            Annotated[NDArray, Spec(shape='K+~C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')],
        shared_data:  Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (fv_shared_frame_data)

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
        who:             Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='gauged V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='gauged H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """Orthogonal projection of a *dense* tensor onto the tangent space at an orthogonal frame.

    Contraction-only: contracts ``Z`` directly against the frame's orthonormal frames -- no SVD and no
    large intermediate Tucker tensor train (unlike densifying ``Z`` with the T3-SVD first). Returns
    gauged coordinates representing the orthogonal projection of ``Z`` *directly* onto the tangent space
    (a linear subspace); it does not subtract the base point. Stack-aware: ``Z`` has a stack ``K + C``, ``K``
    tensors for each frame; an axis of size 1 in place of one of ``C`` is one tensor projected at every frame along it. Ragged path only (uniform deferred).

    Requires an **orthogonal** frame: the canonical conditions (D row-orthonormal, L/R left/right-
    canonical, U outer-orthonormal) make each surrounding frame an isometry -- so a bare contraction
    yields the orthogonal-projection coefficient -- and make the gauged single-core directions mutually
    orthogonal. A *minimal-rank* frame is **not** required.

    The boundary arguments say how ``Z`` meets the legs of the frame (:doc:`/boundary_legs`). An open leg (``'open'``) is an axis of ``Z``,
    the left one before the modes and the right one after them, as ``to_dense`` returns them. A leg closed with a vector
    ``a`` is not an axis of ``Z``, and ``a`` is put in its place, ``a`` times ``Z``: the result is then the tangent vector that
    represents ``v -> <v closed with a, Z>``. On legs of size 1 closed with ones that is the projection of ``Z``.

    It is the vector that represents the covector ``v -> <v, Z>``: the gauge projection of the values of :py:func:`tv_dense_to_cotangent`.
    """
    match_types(tv_project_dense_onto_tangent_space, locals(), who=who)
    who = who or 'tv_project_dense_onto_tangent_space'
    return _orthogonal_gauge_projection(frame, tv_dense_to_cotangent(frame, Z, left_boundary, right_boundary, who=who), shared_data)


# The factors of a frame's lift that the lift reads (fv_operations.fv_lift_factors), on the frame's stack C: a Tucker
# factor per site and a bond factor per site, the last the identity at bond d. rG are the bonds of the point's cores.
_TUCKER_PINVS = 'len=d, elm_shape=C+(nD[i], nU[i])'
_BOND_PINVS = 'len=d, elm_shape=C+(rR[i+1], rG[i+1])'


def _require_the_bonds_of_the_point(
        who:   str,        # the function that reads them
        what:  str,        # the argument that carries rG
        s:     TypeMatch,  # a parse of the frame and of what carries rG
        i0:    int,        # the first bond that the argument carries: 0 or 1
) -> None:
    """The line beside the parse: ``rG[i] = rL[i]`` for ``i < d`` and ``rG[d] = rR[d]``."""
    d = s['d']
    point = s['rL'][:d] + (s['rR'][d],)
    if tuple(s['rG'][i0:]) != point[i0:]:
        raise ValueError('%s: %s has the bonds %s; the point\'s cores have the bonds %s, the left bases rL up to bond '
                         'd-1 and the right basis rR at bond d (fv_point_cores).'
                         % (who, what, tuple(s['rG'][i0:]), point[i0:]))


def _tied_lift_groups(
        lift_factors: fv_operations.LiftFactors,
) -> Tuple[Tuple[int, ...], ...]:  # the nontrivial sharing groups the lift ties; () unshared
    """The groups whose Tucker slots the lift ties (one per tied filter), checked against the filters."""
    if lift_factors.shared_data is None:
        return ()
    groups = sharing_module.nontrivial_groups(lift_factors.shared_data.groups)
    if len(groups) != len(lift_factors.tied_filters):
        raise ValueError('the lift factors carry %d tied filters for %d nontrivial sharing groups -- build them '
                         'with sharing.fv_tied_lift_factors' % (len(lift_factors.tied_filters), len(groups)))
    return groups


def tv_corewise_lift(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(limitations='orthonormal frame')
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        lift_factors: fv_operations.LiftFactors,  # the frame's (fv_operations.fv_lift_factors)
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='Bdot', space='X', len='d', elm_shape='K+C+(nD[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='Gdot', space='X', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
]:  # rG[i] = rL[i] for i < d, rG[d] = rR[d]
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
    ``(frame, coordinates)`` calling convention, and the coordinates and the factors are checked against its sizes
    and its stack (structural).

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
    s = match_types(tv_corewise_lift, locals(),
                    **{'lift_factors.tucker_pinvs': (lift_factors.tucker_pinvs, _TUCKER_PINVS),
                       'lift_factors.bond_pinvs': (lift_factors.bond_pinvs, _BOND_PINVS)})
    _require_the_bonds_of_the_point('tv_corewise_lift', 'lift_factors.bond_pinvs, from bond 1,', s, 1)
    d = s['d']
    tucker_coordinates, tt_coordinates = coordinates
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
                 for ii in range(d))                                      # the last factor is the identity
    return tuple(Bdot), Gdot


def tv_corewise_lift_transpose(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        core_directions: Tuple[
            Annotated[Sequence[NDArray], Spec(name='dB', space='X*', len='d', elm_shape='K+C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='dG', space='X*', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
        ],  # rG[i] = rL[i] for i < d, rG[d] = rR[d]
        lift_factors: fv_operations.LiftFactors,  # the frame's (fv_operations.fv_lift_factors)
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='ungauged V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='ungauged H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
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
    is checked structurally (its sizes and its stack), not read. The core directions have the shapes of the point's
    cores (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`), with the stack ``K + C``.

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
    s = match_types(tv_corewise_lift_transpose, locals(),
                    **{'lift_factors.tucker_pinvs': (lift_factors.tucker_pinvs, _TUCKER_PINVS),
                       'lift_factors.bond_pinvs': (lift_factors.bond_pinvs, _BOND_PINVS)})
    _require_the_bonds_of_the_point('tv_corewise_lift_transpose', 'core_directions.dG', s, 0)
    d = s['d']
    Bdot, Gdot = core_directions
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
              for ii in range(d))                                         # the last factor is the identity
    return tuple(V), H


def _pair_frame_leaves(
        frame_tree:        Tuple[Any, ...],  # C-shaped tree of frame-data tuples,       n_frame levels deep
        coordinates_tree:  Tuple[Any, ...],  # C-shaped tree of coordinates-data tuples, n_frame levels deep
        n_frame:           int,              # frame-stack depth |C|
) -> Tuple[Any, ...]:  # C-shaped tree of (frame_data, coordinates_data) pairs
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
        paired_tree:  Tuple[Any, ...],  # C-shaped tree of (frame_data, coordinates_data) pairs
        n_frame:      int,              # frame-stack depth |C|
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:  # the tree of frame data and the tree of coordinates data
    """Inverse of :py:func:`_pair_frame_leaves`: split a C-shaped tree of ``(frame_data,
    coordinates_data)`` pairs back into a ``(frame_tree, coordinates_tree)``.
    """
    if n_frame == 0:
        return paired_tree  # already a single (frame_data, coordinates_data) pair
    split = [_unpair_frame_leaves(p, n_frame - 1) for p in paired_tree]
    return tuple(s[0] for s in split), tuple(s[1] for s in split)


def tv_unstack_tangent_stack(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[Any, ...]:  # nested tuples, a level per tangent axis; each leaf the coordinates of one tangent per frame
    """Peel the tangent stack K off the coordinates, returning a K-shaped tree of coordinate-data.

    The base point is shared across V, so the frame cores are untouched (the caller pairs the same
    frame with every leaf). Inverse of :py:func:`tv_stack_tangent_stack`.
    """
    s = match_types(tv_unstack_tangent_stack, locals())
    return stacking.unstack(coordinates, axes=tuple(range(len(s['K']))))


def tv_stack_tangent_stack(
        coordinates_tree: Tuple[Any, ...],  # nested tuples, a level per tangent axis; each leaf the coordinates
                                            #   of one tangent per frame
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:  # the coordinates of the whole stack of tangents, its axes first
    """Stack a K-shaped tree of coordinate-data over the tangent stack K (outermost).

    Inverse of :py:func:`tv_unstack_tangent_stack`.
    """
    return stacking.basic_ragged_stack(coordinates_tree)


def tv_unstack_frame_stack(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[Any, ...]:  # nested tuples, a level per frame axis; each leaf a pair (frame, coordinates) at one frame
    """Peel the frame stack C off both the frame and the coordinates, returning a C-shaped tree whose
    leaves are ``(frame_data, coordinates_data)`` pairs -- one single-base-point tangent per leaf.

    Each frame-data leaf has stack () (a single base point); each coordinates-data leaf has stack K.
    The frame stack is the *inner* part of the coordinate stack (K + C), so it is peeled from the
    interior axes of the coordinate cores. The frame and coordinate leaves are paired for you (a plain
    :py:func:`stacking.tree_zip` cannot do it -- it would recurse into the data-tuple leaves -- so a
    backend user would otherwise have to hand-roll a depth-aware zip). Inverse of
    :py:func:`tv_stack_frame_stack`.
    """
    s = match_types(tv_unstack_frame_stack, locals())
    n_tangent, n_frame = len(s['K']), len(s['C'])
    frame_tree = stacking.unstack(frame, axes=tuple(range(n_frame)))
    coordinates_tree = stacking.unstack(coordinates, axes=tuple(range(n_tangent, n_tangent + n_frame)))
    return _pair_frame_leaves(frame_tree, coordinates_tree, n_frame)


def tv_stack_frame_stack(
        paired_tree: Tuple[Any, ...],  # nested tuples, a level per frame axis; each leaf a pair (frame, coordinates)
                                       #   at one frame
) -> Tuple[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
    ],
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
]:  # the whole stack of frames and the coordinates at it, the frames' axes after the tangents'; orthonormal, gauged if
    #   every pair is
    """Stack a C-shaped tree of ``(frame_data, coordinates_data)`` pairs over the frame stack C.

    The frame stack is placed *innermost* (the coordinate stack becomes K + C), matching the frame-inner
    convention; where the leaves have a frame stack of their own, the tree's axes come before it, in the frames and
    in the coordinates. Takes exactly the paired-tree layout that :py:func:`tv_unstack_frame_stack` produces (its
    inverse), so a backend user round-trips without splitting the pairs by hand.
    """
    n_frame = stacking.tree_depth(paired_tree) - 3   # |C|; a (frame_data, coordinates_data) leaf is 3 levels deep
    frame_tree, coordinates_tree = _unpair_frame_leaves(paired_tree, n_frame)
    frame = stacking.basic_ragged_stack(frame_tree)                      # G at leading -> stack = G
    n_tangent = (stacking.get_first_leaf(coordinates_tree).ndim          # |K|, of a V of shape K+C+(nU, N) beside
                 - stacking.get_first_leaf(frame_tree).ndim)             #   a D of shape C+(nD, N)
    coordinates = stacking.stack(coordinates_tree, axes=tuple(range(n_tangent, n_tangent + n_frame)))
    return frame, coordinates


def tv_gauge_residual(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        scale:           Union[None, float, NDArray] = None,     # None, a number, or an array that numpy broadcasts
                                                                 #   to the coordinates' stack without growing it
        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[NDArray, Spec(shape='K+C')]:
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
    ``K+C`` by numpy's trailing-axis rule (a scalar, a ``C``-shaped or a ``K+C``-shaped array); a shape that
    does not broadcast to ``K+C`` without growing it raises. ``scale=None`` (the default) is the self-relative
    residual, unchanged. The frontend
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
    '''
    s = match_types(tv_gauge_residual, locals(), who=who)
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, coordinates, scale)))
    # the tangent's coordinate norm per stack element (all cores), the scale the grams are relative to
    own_norm = corewise.corewise_stack_norm(coordinates, len(s['K'] + s['C']))
    denominator = xnp.maximum(own_norm, np.finfo(own_norm.dtype).tiny)
    if scale is not None:
        _check_gauge_scale_shape(scale, s['K'] + s['C'], 'tv_gauge_residual')
        denominator = xnp.maximum(denominator, scale)                                           # the operands' floor
    devs = []
    for D, V in zip(down_tucker_cores, tucker_coordinates):
        g = xnp.einsum('...ia,...ja->...ij', D, V)
        devs.append(xnp.max(xnp.abs(g), axis=(-2, -1), initial=0.0))   # keep stack, max over the gauge-gram axes; a rank may be 0
    for L, H in zip(left_tt_cores[:-1], tt_coordinates[:-1]):
        g = xnp.einsum('...abi,...abj->...ij', L, H)
        devs.append(xnp.max(xnp.abs(g), axis=(-2, -1), initial=0.0))
    return xnp.max(xnp.stack(devs), axis=0) / denominator   # max over the checks, keep stack_shape; relative


def _check_gauge_scale_shape(
        scale:        Union[float, NDArray],                          # the operand scale passed to a *_gauge_residual
        stack_shape:  Annotated[Tuple[int, ...], Spec(value='K+C')],  # the coordinates' stack
        who:          str,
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
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame if shared_data, tied if shared_data')
        ],
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        coordinates: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='tied if shared_data')
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (fv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='orthogonal(tt[d-1]), tied if shared_data')
]:  # m[i] <= nD[i]; q[i] <= rL[i] for 0 < i < d, q[0] = rL[0], q[d] = rR[d]
    '''The metric-projection retraction: ``x + v`` truncated back to the point's ranks by the T3-SVD.

    ``x + v`` is the tangent whose coordinates are ``v``'s with ``Hc[d-1]`` added to the last TT slot (the point's
    coordinates, :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_coordinates`), as a doubled-rank T3
    (:py:func:`tv_to_t3`) whose boundary legs are reduced to the frame's own. The implicit T3-SVD truncates it to the Tucker ranks of ``D`` and the interior TT ranks
    of the point's cores (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`). The result is accurate
    at any norm, since the sweeps of the T3-SVD are accurate column by column
    (:py:func:`~t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize`). The boundary legs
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
    s = match_types(tv_retract, locals())
    d = s['d']
    x_plus_v = _add_point_coordinates(centers, coordinates)
    doubled = t3_operations.t3_fixed_environment(
        tv_to_t3(frame, x_plus_v, shared_data=shared_data), s['rL'][0], s['rR'][d])
    sharing_labels = (None if shared_data is None
                      else sharing_module.groups_to_labels(shared_data.groups))
    y, _, _ = ragged_t3svd.t3svd(doubled, max_tucker_ranks=s['nD'],      # the point's ranks: rL, then rR at d
                                 max_tt_ranks=s['rL'][:d] + (s['rR'][d],),
                                 sharing=sharing_labels)
    return y


def _add_point_coordinates(
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:  # Hc[d-1] added to the last of H
    """The coordinates of ``v + x``: ``Hc[d-1]`` added to the last TT slot, over any tangent stack ``K``."""
    tucker_coordinates, tt_coordinates = coordinates
    return tuple(tucker_coordinates), tuple(tt_coordinates[:-1]) + (tt_coordinates[-1] + centers[1][-1],)


def tv_squash_tails(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
) -> Tuple[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(sL[i], nU[i], sR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(sL[i], nD[i], sL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(sR[i], nD[i], sR[i+1])')],
    ],
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(sL[i], nD[i], sR[i+1])')],
    ],
]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end, sR[d] = 1 at a closed right end
    """A frame and coordinates at it with the closing vectors contracted into every core that carries the tensor's
    boundary legs: the frame's (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_squash_tails`), and ``H[0]``
    on the left leg, ``H[d-1]`` on the right leg.

    For every coordinates, the tensor closed with ones afterwards is the tensor closed with the vectors before. A
    base point's centers are coordinates with the stack ``C``, so they squash with this too, and stay the centers of
    the closed point. A vector closes the whole frame, so it has the frame's stack ``C`` (or none), shared by the
    stack ``K``. The squash keeps neither orthonormality nor the gauge on a leg wider than 1.
    """
    s = match_types(tv_squash_tails, locals())
    squashed = fv_operations.fv_squash_tails(frame, left_boundary, right_boundary)
    if s.took['left_boundary'] == 'shape=C+(rL[0],)':
        left_boundary = _shared_by_the_tangents(left_boundary, s['K'])
    if s.took['right_boundary'] == 'shape=C+(rR[d],)':
        right_boundary = _shared_by_the_tangents(right_boundary, s['K'])
    V, H = coordinates
    return squashed, (tuple(V), tt_operations.tt_squash_tails(H, left_boundary, right_boundary))


def tv_segment(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='e', elm_shape='C+(mD[i], M[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='e', elm_shape='C+(sL[i], mU[i], sR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='e', elm_shape='C+(sL[i], mD[i], sL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='e', elm_shape='C+(sR[i], mD[i], sR[i+1])')],
        ],
        Spec(properties='orthonormal frame if frame')
    ],  # the frame's piece (fv_operations.fv_segment)
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', len='e', elm_shape='K+C+(mU[i], M[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', len='e', elm_shape='K+C+(sL[i], mD[i], sR[i+1])')],
    ],  # the coordinates' piece: theirs at the same sites; gauged at the frame's piece if they are
]:  # e = stop - start; M[i] = N[start+i], and so mD, mU, sL, sR of nD, nU, rL, rR
    """The piece of a frame and its coordinates (or centers) at the sites ``start, ..., stop - 1``: every store
    sliced. Inverse of :py:func:`tv_concatenate`."""
    s = match_types(tv_segment, locals())
    piece = fv_operations.fv_segment(frame, start, stop)                  # checks the sites
    sites = range(s['d'])[slice(start, stop)]
    return piece, tuple(tuple(c[sites.start:sites.stop]) for c in coordinates)


def tv_concatenate(
        pieces: Sequence[Tuple[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],
            Tuple[Sequence[NDArray], Sequence[NDArray]],
        ]],  # (frame, coordinates) pairs, in order, each a frame and coordinates at it
) -> Tuple[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
    ],  # the frame of the pieces (fv_operations.fv_concatenate)
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],  # the coordinates of the pieces: theirs joined
]:
    """Join pieces of frames with their coordinates (or centers) end to end: every store concatenated (inverse of
    :py:func:`tv_segment`). The frames join as in :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_concatenate`;
    the coordinates must have one stack ``K + C``. A join keeps no gauge: pieces gauged separately join into
    coordinates that are not gauged."""
    if len(pieces) < 1:
        raise ValueError('tv_concatenate needs at least one piece; got none')
    parses = [match_types('tv_concatenate', **{'pieces[%d][0]' % k: (f, FRAME), 'pieces[%d][1]' % k: (c, COORDINATES)})
              for k, (f, c) in enumerate(pieces)]
    frame = fv_operations.fv_concatenate([f for f, _ in pieces])
    for k in range(1, len(pieces)):
        if parses[k]['K'] != parses[k - 1]['K']:
            raise ValueError('tv_concatenate: pieces[%d][1] and pieces[%d][1] have different stacks of tangents K, %s '
                             'and %s; the pieces of one tangent have one stack K + C.'
                             % (k - 1, k, parses[k - 1]['K'], parses[k]['K']))
    return frame, tuple(sum((tuple(c[k]) for _, c in pieces), ()) for k in range(2))
