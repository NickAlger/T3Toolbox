# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Raw-data (frame, coordinates) conversions for the ragged layer.

``t3_orthogonal_representations`` factors t3 data into the orthogonal frame + gauged coordinates
(data-level twin of the frontend function); ``fv_to_t3`` reconstructs the SINGLE term selected
by a frame/coordinates pairing -- not the tangent sum (that is ``tv_operations.tv_to_t3``;
same-looking near-twins, different math).

``require_left_orthogonality_kept`` is internal to the library.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

from t3toolbox.backend.base.common import *
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.t3_orthogonalization as ragged_orth
import t3toolbox.backend.algebra.ut3_orthogonalization as uniform_orth
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.type_patterns import Spec, match_types

from t3toolbox.backend.base.common import NDArray, is_ndarray, get_backend

__all__ = [
    'fv_to_t3',
    't3_orthogonal_representations',
    't3_corewise_frame',
]


def t3_corewise_frame(
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[RaggedOrUniform, Spec(name='down',  len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='up',    len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        Annotated[RaggedOrUniform, Spec(name='left',  len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        Annotated[RaggedOrUniform, Spec(name='right', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ],
    Spec(properties='squashed if x_cores, minimal ranks if x_cores')
]:
    '''The **corewise** frame of a T3: the Section 6.3 substitution ``(U, L, R) -> G``, so ``(D, U, L, R) = (B, G, G, G)``.

    The counterpart of :py:func:`t3_orthogonal_representations` -- the two ways to make a frame from a
    point. Where the orthogonal representation builds an orthonormal frame with a gauge, this one just
    re-labels the cores, which is what makes the corewise geometry the over-parametrized Euclidean one
    (no gauge, additive retraction). Trivial to write and easy to write in the wrong slot order, so it
    is named here rather than open-coded.'''
    match_types(t3_corewise_frame, locals())
    tucker_cores, tt_cores = x_cores
    return (tucker_cores, tt_cores, tt_cores, tt_cores)


def fv_to_t3(
        index: Annotated[Tuple[bool, int], Spec(len='2')],  # (use_tt_coordinate, i), i may count from the end
        frame: Tuple[
            Annotated[RaggedOrUniform, Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[RaggedOrUniform, Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[RaggedOrUniform, Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ],
    Spec(properties='squashed if frame')
]:
    '''The T3 of one term of a tangent: the coordinate in one slot, the frame's cores in the others.

    With ``index = (False, i)`` the Tucker coordinate ``V[i]`` takes the place of ``D[i]`` and the up core ``U[i]``
    the place of the TT core at site ``i``; with ``(True, i)`` the TT coordinate ``H[i]`` takes the TT core's place.
    The TT cores are the left cores before site ``i`` and the right cores after it. The tangent is the sum of its
    ``2 d`` terms (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_to_dense`); a negative ``i`` counts from the
    end.

    The result is a T3 with one stack: every frame core is broadcast from ``C`` to the coordinates' ``K + C``, so a
    term of a stack of tangents is a stack of T3s (on numpy the broadcast frame cores are read-only views). In the
    form it was given, its ranks are those of the cores in the slots it names.
    '''
    s = match_types(fv_to_t3, locals())
    d, K = s['d'], s['K']
    use_tt_coord, ii = index
    if not -d <= ii < d:
        raise ValueError('fv_to_t3: index (%r, %r) names site %r of a frame with %d sites.' % (use_tt_coord, ii, ii, d))
    ii = ii % d
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates
    xnp, _, _ = get_backend(True, tree_contains_jax((frame, coordinates)))

    def over_K(core):  # a frame core, broadcast over the tangents' stack K as well
        return xnp.broadcast_to(core, K + core.shape) if K else core

    if use_tt_coord:
        tucker = [over_K(down_tucker_cores[j]) for j in range(d)]
        tt = [over_K(left_tt_cores[j]) for j in range(ii)] + [tt_coordinates[ii]] + \
             [over_K(right_tt_cores[j]) for j in range(ii + 1, d)]
    else:
        tucker = [over_K(down_tucker_cores[j]) for j in range(ii)] + [tucker_coordinates[ii]] + \
                 [over_K(down_tucker_cores[j]) for j in range(ii + 1, d)]
        tt = [over_K(left_tt_cores[j]) for j in range(ii)] + [over_K(up_tt_cores[ii])] + \
             [over_K(right_tt_cores[j]) for j in range(ii + 1, d)]

    if s['form'] == 'uniform':       # the frame's edges may be padded to different widths; one T3 has one for each kind
        n, r = max(B.shape[-2] for B in tucker), max(max(G.shape[-3], G.shape[-1]) for G in tt)
        pad = lambda a, widths: linalg.pad_or_truncate(a, [(0, 0)] * (a.ndim - len(widths))
                                                       + [(0, w - k) for w, k in zip(widths, a.shape[-len(widths):])])
        return xnp.stack([pad(B, (n, B.shape[-1])) for B in tucker]), xnp.stack([pad(G, (r, n, r)) for G in tt])
    return tuple(tucker), tuple(tt)


def _end_core(
        X: Annotated[NDArray, Spec(shape='C+(a, n, b)')],  # the remainder of a left sweep, the last TT center Hc[d-1]
        pad_masks: Optional[
            Tuple[
                Annotated[NDArray, Spec(name='rows', tags='HOST bool', shape='C+(an,)')],  # X's real rows, left unfolding, an = a n
                Annotated[NDArray, Spec(name='cols', tags='HOST bool', shape='C+(b,)')],   # X's real columns
                Annotated[NDArray, Spec(name='out',  tags='HOST bool', shape='C+(b,)')],   # the result's real columns, a prefix
            ]
        ] = None,  # uniform only
) -> Annotated[NDArray, Spec(shape='C+(a, n, k)')]:  # an isometry from X's left and mode legs to its right leg; ragged
                                                     #   k = min(a*n, b), uniform k = b
    """The last step of a left sweep: the left-orthonormal factor of the remainder ``X``, on its left unfolding.

    Where the right leg has size 1 the step is a normalization, ``X / ||X||``, whose sign is fixed; at ``X = 0`` it
    is the unit core with a one in its first real entry. Elsewhere it is the left factor of the SVD (pad-safe on the
    uniform layer), which completes a rank-deficient ``X`` to an isometry. On the uniform layer the result's column
    is the first real slot of ``out``, whichever slot of ``cols`` held ``X``'s.
    """
    xnp, _, _ = get_backend(pad_masks is not None, tree_contains_jax(X))
    lead = X.shape[:-3]
    a, n, b = X.shape[-3:]
    M = X.reshape(lead + (a * n, b))
    if pad_masks is None:
        if min(a * n, b) == 0:
            return xnp.zeros(lead + (a, n, 0), dtype=X.dtype)
        if b > 1:
            return linalg.left_svd(X)[0]
        norm = xnp.sqrt(xnp.sum(M * M, axis=(-2, -1), keepdims=True))
        unit = xnp.asarray(np.eye(a * n, 1), dtype=M.dtype)                 # a one in the first entry
        E = xnp.where(norm > 0, M / xnp.where(norm > 0, norm, xnp.ones_like(norm)), unit)
        return E.reshape(lead + (a, n, b))

    rows, cols, out = pad_masks
    first = lambda m: (np.cumsum(m, axis=-1) == 1) & m                      # HOST: the first real slot, one-hot
    m = xnp.sum(M * xnp.asarray(rows[..., :, None] & cols[..., None, :], dtype=M.dtype), axis=-1)   # the column
    norm = xnp.sqrt(xnp.sum(m * m, axis=-1, keepdims=True))
    m = xnp.where(norm > 0, m / xnp.where(norm > 0, norm, xnp.ones_like(norm)),
                  xnp.asarray(first(rows), dtype=M.dtype))
    normalized = m[..., :, None] * xnp.asarray(first(out)[..., None, :], dtype=M.dtype)
    size_one = cols.sum(axis=-1) == 1                                       # HOST, per stack element
    if np.all(size_one):
        return normalized.reshape(lead + (a, n, b))
    U, _, _ = linalg.pad_safe_svd(M * xnp.asarray(rows[..., :, None] & cols[..., None, :], dtype=M.dtype), rows, cols)
    U = xnp.pad(U, [(0, 0)] * (U.ndim - 1) + [(0, b - U.shape[-1])])        # a padded mode width of 0 leaves no column
    E = xnp.where(size_one[..., None, None], normalized, U * xnp.asarray(out[..., None, :], dtype=M.dtype))
    return E.reshape(lead + (a, n, b))


def require_left_orthogonality_kept(
        left_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='stack+(a,)')]],  # the left boundary argument
        left_size:      int,                                                                         # the left leg's size
                                                                                                     #   (uniform: most real slots)
) -> None:
    """``ValueError`` unless closing the left leg keeps a left-orthogonal first core so: the leg is open, or it has
    size 1 and is closed with ones. A closing array is contracted into the core and scales it."""
    who = 'orthogonal_representations(already_left_orthogonal=True)'
    if not (left_boundary is None or isinstance(left_boundary, str)):
        tt_operations.tt_boundary_is_open(left_boundary)            # the type check
        raise ValueError('%s needs the left end core orthogonal, but the left boundary leg is closed with an array, '
                         'which is contracted into that core and voids its orthogonality. Keep the leg open '
                         '(left_boundary=None), or squash first (squash_tails) and drop the claim.' % who)
    tt_operations.tt_require_open_or_size_one(left_boundary, left_size, 'left', who)


def t3_orthogonal_representations(
        x: Annotated[
            Tuple[
                Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
            Spec(properties='orthogonal(tt[d-1]) if already_left_orthogonal')
        ],
        already_left_orthogonal: bool = False,

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',

        uniform_masks: Optional[Tuple[Sequence[int], NDArray, NDArray]] = None,
                                  # uniform only: (shape, tucker_edge_mask, tt_edge_mask) -- HOST static ints +
                                  # bool rank masks of the input .data. Given -> every SVD in the sweep is
                                  # PAD-SAFE (linalg.pad_safe_svd) with the mask recurrences threaded per step.
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[RaggedOrUniform, Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[RaggedOrUniform, Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[RaggedOrUniform, Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        Spec(properties='orthonormal frame, squashed if x')
    ],
    Tuple[
        Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
    ],
]:
    '''The orthonormal frame of a T3 and the T3's centers at it, ``((D, U, L, R), (Vc, Hc))``.

    A sweeping orthogonalization: the Tucker cores down, a left sweep, a right sweep, then the up cores. Each sweep
    ends with one more step that makes its end core orthonormal: ``L[d-1]`` from ``Hc[d-1]`` and ``R[0]`` from
    ``Hc[0]``, which at boundary size 1 is ``Hc / ||Hc||``. The ranks are those of
    :py:func:`~t3toolbox.backend.algebra.ranks.compute_orthogonal_representation_ranks`.

    A closed boundary leg (``'ones'`` or an array) is contracted with its vector first, so it has size 1; an open
    leg (``None``) is kept (:doc:`/boundary_legs`): the frame's ``rL[0]`` is 1 at a closed left end and ``r[0]`` at an
    open one, and ``rR[d]`` likewise. With ``already_left_orthogonal=True`` the left sweep is skipped,
    and the left leg must be open, or of size 1 and closed with ones (``ValueError`` otherwise): a closing vector
    would be contracted into the first core and void its left-orthogonality. On the uniform layer with ``uniform_masks`` a closing vector has the
    padded width (:py:func:`~t3toolbox.backend.algebra.tt_operations.tt_squash_tails`).
    '''
    s = match_types(t3_orthogonal_representations, locals())
    is_uniform = s['form'] == 'uniform'

    if uniform_masks is not None and not is_uniform:
        raise ValueError('uniform_masks is only meaningful for uniform (supercore) input')

    if is_uniform:
        # uniform path operates on bare (masked) supercores -- the (n,N)/(rL,n,rR) arrays, not .data.
        down_orthogonalize_tucker_cores = lambda x: uniform_orth.down_orthogonalize_tucker_supercores(*x)
        up_orthogonalize_tt_cores = lambda x: uniform_orth.up_orthogonalize_tt_supercores(*x)
    else:
        down_orthogonalize_tucker_cores = ragged_orth.t3_down_orthogonalize_tucker_cores
        up_orthogonalize_tt_cores = ragged_orth.t3_up_orthogonalize_tt_cores

    if already_left_orthogonal and s['d'] > 1:   # the first core is claimed left-orthogonal
        if uniform_masks is not None:             # the leg's most real slots
            left_size = int(np.asarray(uniform_masks[2][0]).sum(axis=-1).max(initial=0))
        else:
            left_size = s.pads['x']['r'] if is_uniform else s['r'][0]
        require_left_orthogonality_kept(left_boundary, left_size)
    # tt_squash_tails is polymorphic over the representation (ragged core tuple / supercore)
    x = (x[0], tt_operations.tt_squash_tails(x[1], left_boundary, right_boundary))

    if uniform_masks is not None:
        # The pad-safe uniform sweep: every SVD below goes through pad_safe_svd, with the per-site masks precomputed
        # HERE (host numpy) from the ranks of the representation (ranks.compute_orthogonal_representation_ranks). Each
        # site also zeroes its don't-care completion columns (out masks), so the chain stays bitwise-clean and every
        # downstream pad-safe SVD sees genuinely zero padding. The boundary legs keep the input's masks, which may
        # have gaps; a closed leg has one real slot, slot 0.
        shape_u, tkm_u, ttm_u = uniform_masks
        d_u = tkm_u.shape[0]
        stack_u = tkm_u.shape[1:-1]
        r_u = ttm_u.shape[-1]
        N_u = x[0].shape[-1]
        one_r = np.broadcast_to(prefix_mask(np.ones((), dtype=int), r_u), stack_u + (r_u,))
        bond_masks = np.array(ttm_u, dtype=bool)
        if not tt_operations.tt_boundary_is_open(left_boundary):
            bond_masks[0] = one_r
        if not tt_operations.tt_boundary_is_open(right_boundary):
            bond_masks[-1] = one_r
        down_r, up_r, left_r, right_r = ranks.compute_orthogonal_representation_ranks(
            shape_u, tkm_u.sum(axis=-1), bond_masks.sum(axis=-1), left_boundary=None, right_boundary=None)
        shape_col = np.asarray(shape_u).reshape((d_u,) + (1,) * len(stack_u))
        inner = lambda rr: [prefix_mask(rr[i], r_u) for i in range(1, d_u)]
        left_masks = np.stack([bond_masks[0]] + inner(left_r) + [bond_masks[-1]])     # the chains before their end steps
        right_masks = np.stack([bond_masks[0]] + inner(right_r) + [bond_masks[-1]])

    if not already_left_orthogonal:
        if uniform_masks is None:
            # Down-orthogonalize the Tucker cores to get the down store D (down_tucker_cores)
            down_tucker_cores, tt_cores = down_orthogonalize_tucker_cores(x)

            # Sweep left-to-right, generating left orthogonal tt_cores L
            left_tt_cores = orth.tt_left_orthogonalize(tt_cores)
        else:
            down_tucker_cores, tt_cores = uniform_orth.down_orthogonalize_tucker_supercores(
                x[0], x[1],
                row_mask=prefix_mask(shape_col, N_u), col_mask=tkm_u,
                out_mask=prefix_mask(down_r, min(tkm_u.shape[-1], N_u)))
            down_masks = prefix_mask(down_r, down_tucker_cores.shape[-2])
            left_tt_cores = orth.tt_left_orthogonalize(
                tt_cores, pad_masks=uniform_orth._tt_left_sweep_pad_masks(bond_masks, down_masks, left_r))
    else:
        down_tucker_cores, left_tt_cores = x

    if uniform_masks is not None:
        down_masks = prefix_mask(down_r, down_tucker_cores.shape[-2])

    # Sweep right-to-left, generating tt_coordinates H, and right orthogonal tt_cores R
    if uniform_masks is None:
        right_tt_cores, tt_coordinates = orth.tt_right_orthogonalize(
            left_tt_cores, return_coordinate_cores=True,
        )
    else:
        right_tt_cores, tt_coordinates = orth.tt_right_orthogonalize(  # executed as a LEFT sweep on
            left_tt_cores, return_coordinate_cores=True,               # the reversed chain
            pad_masks=uniform_orth._tt_left_sweep_pad_masks(
                left_masks[::-1], down_masks[::-1], right_r[::-1]),
        )

    # Up-orthogonalize the TT cores to get the up store U (up_tt_cores) and tucker_coordinates V
    if uniform_masks is None:
        tucker_coordinates, up_tt_cores = up_orthogonalize_tt_cores(
            (down_tucker_cores, tt_coordinates),
        )
    else:
        r_now = tt_coordinates.shape[-1]
        kron_ab = left_masks[:-1][..., :, None] & right_masks[1:][..., None, :]    # (d,)+stack+(rL,rR)
        tucker_coordinates, up_tt_cores = uniform_orth.up_orthogonalize_tt_supercores(
            down_tucker_cores, tt_coordinates,
            row_mask=kron_ab.reshape(kron_ab.shape[:-2] + (-1,)), col_mask=down_masks,
            out_mask=prefix_mask(up_r, min(r_now * r_now, down_tucker_cores.shape[-2])))

    # The end step of each sweep: L[d-1] from the last center, R[0] from the first (the sweeps left them as the
    # centers themselves). The right one runs as a left step on the reversed core.
    reverse_core = lambda G: G.swapaxes(-3, -1)
    if uniform_masks is None:
        last_left = _end_core(tt_coordinates[-1])
        first_right = reverse_core(_end_core(reverse_core(tt_coordinates[0])))
    else:
        kron = lambda m1, m2: (m1[..., :, None] & m2[..., None, :]).reshape(m1.shape[:-1] + (-1,))
        last_left = _end_core(tt_coordinates[-1], (kron(left_masks[-2], down_masks[-1]), bond_masks[-1],
                                                  prefix_mask(left_r[-1], r_u)))
        first_right = reverse_core(_end_core(reverse_core(tt_coordinates[0]), (
            kron(right_masks[1], down_masks[0]), bond_masks[0], prefix_mask(right_r[0], r_u))))
    if is_uniform:
        xnp, _, _ = get_backend(True, tree_contains_jax((left_tt_cores, right_tt_cores)))
        left_tt_cores = xnp.concatenate([left_tt_cores[:-1], last_left[None]], axis=0)
        right_tt_cores = xnp.concatenate([first_right[None], right_tt_cores[1:]], axis=0)
    else:
        left_tt_cores = tuple(left_tt_cores[:-1]) + (last_left,)
        right_tt_cores = (first_right,) + tuple(right_tt_cores[1:])

    frame = (down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores)
    coordinate = (tucker_coordinates, tt_coordinates)
    return frame, coordinate
