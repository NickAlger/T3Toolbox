# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Left/right orthogonalization of bare tt chains -- polymorphic over ragged and uniform.

The ragged name is the polymorphic name (no ``utt_`` twins); dispatch is inferred from the input
arrays.
"""
from typing import Annotated, Optional, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'tt_left_orthogonalize',
    'tt_right_orthogonalize',
]


def _tt_left_step(
        H0:  Annotated[NDArray, Spec(shape='stack+(a, n, b)')],                    # the carry, the running right factor
        x:   Tuple[Annotated[NDArray, Spec(name='G1', shape='stack+(b, m, c)')]],  # the next TT core, alone in a tuple
) -> Tuple[
    Annotated[NDArray, Spec(name='H1', shape='stack+(k, m, c)')],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='L0', shape='stack+(a, n, k)')],  # left-orthogonal, k = min(a n, b)
        Annotated[NDArray, Spec(name='H0', shape='stack+(a, n, b)')],  # the carry
    ],
]:
    '''One core of the left-orthogonalizing sweep of :py:func:`tt_left_orthogonalize`. Closure-free
    scan body -- ``docs/contributor/scan_body_principles.md``.'''
    G1 = x[0]
    xnp, _, _ = get_backend(False, tree_contains_jax((H0, G1)))
    a, n, b = H0.shape[-3:]
    U, R = linalg._orthonormal_and_remainder(H0.reshape(H0.shape[:-3] + (a * n, b)))
    H1 = xnp.einsum('...xj,...jbk->...xbk', R, G1)
    return H1, (U.reshape(H0.shape[:-1] + U.shape[-1:]), H0)


def _tt_left_step_pad_safe(
        H0: Annotated[NDArray, Spec(shape='stack+(r, n, r)')],  # the carry, the running right factor
        x: Tuple[
            Annotated[NDArray, Spec(name='G1',       shape='stack+(r, n, r)')],
            Annotated[NDArray, Spec(name='row_mask', tags='bool', shape='stack+(rn,)')],
            Annotated[NDArray, Spec(name='col_mask', tags='bool', shape='stack+(r,)')],
            Annotated[NDArray, Spec(name='out_mask', tags='bool', shape='stack+(r,)')],
        ],  # the next TT core and the masks of this step, rn = r n
) -> Tuple[
    Annotated[NDArray, Spec(name='H1', shape='stack+(r, n, r)')],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='L0', shape='stack+(r, n, r)')],  # left-orthogonal on the real slots
        Annotated[NDArray, Spec(name='H0', shape='stack+(r, n, r)')],  # the carry
    ],
]:
    """Pad-safe twin of :py:func:`_tt_left_step` for the uniform representation: the
    left unfolding's SVD goes through :py:func:`~t3toolbox.backend.base.linalg.pad_safe_svd`, so at a
    numerically rank-deficient point the sigma~0 completion columns stay OFF the padded slots (a
    black-box SVD may place them there; the masks then erase them -- a lost tangent direction).
    ``out_mask`` zeroes the don't-care completion columns beyond the recurrence rank, so the pushed
    chain stays bitwise-clean for the next step's pad-safe SVD. Closure-free scan body; the masks
    ride the scan ``xs`` as HOST arrays (constants under jit)."""
    G1, row_mask, col_mask, out_mask = x
    use_jax = tree_contains_jax((H0, G1))
    xnp, _, _ = get_backend(True, use_jax)
    lead = H0.shape[:-3]
    rL, n, rR = H0.shape[-3:]
    U, R = linalg._orthonormal_and_remainder(H0.reshape(lead + (rL * n, rR)), row_mask, col_mask)
    L0 = (U * out_mask[..., None, :]).reshape(lead + (rL, n, rR))    # K = rR statically (rL*n >= rR)
    H1 = xnp.einsum('...xj,...jbk->...xbk', R, G1)
    return H1, (L0, H0)


def tt_left_orthogonalize(
        tt_cores:                 Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        return_coordinate_cores:  bool = False,

        pad_masks: Optional[Tuple[NDArray, NDArray, NDArray]] = None,
                   # uniform only. Per-step HOST masks (rows, cols, outs), each stacked (d-1,)+stack+(...),
                   # from ut3_orthogonalization._tt_left_sweep_pad_masks -> the sweep SVDs are pad-safe.
) -> Union[
    RaggedOrUniform,                          # the left-orthogonal cores, in the form of tt_cores
    Tuple[RaggedOrUniform, RaggedOrUniform],  # with return_coordinate_cores: also the coordinate cores
]:
    """Left-orthogonalize a Tensor train (no Tucker).

    Returns the cores ``L[0], ..., L[d-2], H[d-1]``, in the form of ``tt_cores``: the first ``d-1`` left-orthogonal,
    the last the running right factor, not orthogonalized. With ``return_coordinate_cores``, also the cores ``H[i]``,
    each the running right factor at site ``i``, and the tensor is ``L[0] ... L[i-1] H[i] G[i+1] ... G[d-1]``. The
    ranks are ``q[0] = r[0]`` and, for ``i < d-1``, ``q[i+1] = min(q[i] n[i], r[i+1])``, those of a reduced SVD of
    each left unfolding: ``L[i]`` has shape ``C+(q[i], n[i], q[i+1])`` and ``H[i]`` has ``C+(q[i], n[i], r[i+1])``,
    so the last core has the right leg ``r[d]`` of ``tt_cores``, whatever its size. A uniform chain keeps its padded
    shape.

    ``L[i]`` holds the left singular vectors of the left unfolding of ``H[i]``, the largest singular value first. The rounding
    error in each column of that unfolding is relative to the column, so the result is accurate also where the columns differ
    much in size, as in the chain ``[[L, H], [0, R]]`` of a tangent vector.

    ``pad_masks`` (uniform only): run each step's SVD through
    :py:func:`~t3toolbox.backend.base.linalg.pad_safe_svd` with the given per-step masks, so sigma~0
    completion columns stay off the padded slots and the output chain is bitwise-clean.
    """
    s = match_types(tt_left_orthogonalize, locals())
    is_uniform = s['form'] == 'uniform'
    use_jax = tree_contains_jax(tt_cores)
    xnp, xmap, xscan = get_backend(is_uniform, use_jax)

    if pad_masks is not None and not is_uniform:
        raise ValueError('tt_left_orthogonalize: pad_masks is for a uniform chain, and tt_cores is ragged. Leave '
                         'pad_masks at None.')

    init = tt_cores[0]
    if is_uniform and s['d'] > 1 and init.shape[-2] == 0 < init.shape[-1]:   # r n < r: the SVD has too few columns for the bond
        linalg._refuse_stored_width_zero('tt_left_orthogonalize')
    if pad_masks is None:
        step, xs = _tt_left_step, (tt_cores[1:],)
    else:
        step, xs = _tt_left_step_pad_safe, (tt_cores[1:],) + tuple(pad_masks)
    if s['d'] > 1:  # more than one core to sweep
        Hf, (LL0, HH0) = xscan(step, init, xs)
    else:
        Hf = init
        LL0 = ()
        HH0 = ()

    if is_uniform:
        Hf1 = Hf.reshape((1,) + Hf.shape)
        if s['d'] > 1:
            left_tt_cores = xnp.concatenate([LL0, Hf1])
            var_tt_cores  = xnp.concatenate([HH0, Hf1])
        else:
            left_tt_cores = Hf1   # d = 1: nothing was swept; the single core is the remainder (no concat of ())
            var_tt_cores  = Hf1
    else:
        left_tt_cores = tuple(LL0) + (Hf,)
        var_tt_cores  = tuple(HH0) + (Hf,)

    if return_coordinate_cores:
        return left_tt_cores, var_tt_cores
    else:
        return left_tt_cores


def tt_right_orthogonalize(
        tt_cores:                 Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        return_coordinate_cores:  bool = False,

        pad_masks: Optional[Tuple[NDArray, NDArray, NDArray]] = None,
                   # uniform only; per-step masks IN THE EXECUTED (reversed) ORIENTATION -- build with
                   # ut3_orthogonalization._tt_left_sweep_pad_masks on [::-1]-reversed inputs.
) -> Union[
    RaggedOrUniform,                          # the right-orthogonal cores, in the form of tt_cores
    Tuple[RaggedOrUniform, RaggedOrUniform],  # with return_coordinate_cores: also the coordinate cores
]:
    """Right-orthogonalize a Tensor train (no Tucker): :py:func:`tt_left_orthogonalize` of the reversed chain,
    reversed.

    The mirror image: the first core is the running left factor, not orthogonalized, with the left leg ``r[0]`` of
    ``tt_cores``; the others are right-orthogonal, with ranks ``p[d] = r[d]`` and, for ``i > 0``,
    ``p[i] = min(n[i] p[i+1], r[i])``.
    """
    match_types(tt_right_orthogonalize, locals())
    reverse = tt_operations.tt_reverse   # polymorphic (ragged core tuple or uniform supercore)

    result = tt_left_orthogonalize(
        reverse(tt_cores), return_coordinate_cores=return_coordinate_cores, pad_masks=pad_masks,
    )
    if return_coordinate_cores:
        return reverse(result[0]), reverse(result[1])
    else:
        return reverse(result)
