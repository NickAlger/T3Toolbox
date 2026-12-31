# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Dense linear-algebra primitives shared by the orthogonalization and SVD sweeps.

``truncated_svd``, the directional ``left/right/up_svd`` and ``*_svd_pair`` factorizations
(directions match the core matricization/unfolding conventions), ``pad_safe_svd`` (the mask-aware SVD of a
zero-padded matrix -- the uniform layer's replacement for a black-box SVD), the clipped and damped
reciprocal of a spectrum with its pseudo-inverse (``filtered_reciprocal``,
``damped_pseudo_inverse``), the pinned completions (``pinned_completion``, ``pinned_leading_columns``:
orthonormal columns continuing a fixed orthonormal block, tolerance-free), and ``pad_or_truncate``. Pure
array-in, array-out helpers with no T3 semantics.
"""
import functools
from typing import Annotated, Any, NoReturn, Optional, Sequence, Tuple, Union
from types import ModuleType

import numpy as np

from t3toolbox.backend.base.common import *
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.type_patterns import Spec, match_types

if jax_available:          # stop_gradient needs jax itself, not only jnp
    import jax

__all__ = [
    'pad_or_truncate',
    'truncated_svd',
    'pad_safe_svd',
    'filtered_reciprocal',
    'damped_pseudo_inverse',
    'left_svd',
    'right_svd',
    'up_svd',
    'left_svd_pair',
    'right_svd_pair',
    'up_svd_pair',
    'down_svd_pair',
    'pinned_completion',
    'pinned_leading_columns',
    'pad_safe_pinned_completion',
]


def pad_or_truncate(
        array:      NDArray,
        pad_width:  Sequence[Tuple[int, int]],  # (before, after) for each axis of array; a negative width truncates
        mode:       str = 'constant',
        **kwargs:   Any,                        # of numpy.pad
) -> NDArray:
    '''Pad and/or truncate an array per axis, using signed ``(before, after)`` widths.

    ``pad_width`` has one ``(before, after)`` pair per axis (like :py:func:`numpy.pad`), but a
    **negative** width *removes* that many entries instead of adding them: positive pads (``mode``
    controls fill, default zeros), negative truncates. The two compose -- an axis can be truncated on
    one side and padded on the other.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> a = np.arange(6).reshape(2, 3)
    >>> linalg.pad_or_truncate(a, [(1, 0), (0, 2)]).tolist()   # +1 row before, +2 cols after (zeros)
    [[0, 0, 0, 0, 0], [0, 1, 2, 0, 0], [3, 4, 5, 0, 0]]
    >>> linalg.pad_or_truncate(a, [(0, -1), (-1, 0)]).tolist()  # drop last row, drop first col
    [[1, 2]]
    '''
    xnp, _, _ = get_backend(False, is_jax_ndarray(array))

    ndim = array.ndim

    slices = []
    pad = []

    for ii in range(ndim):
        before, after = pad_width[ii]

        start = max(0, -before)
        end = array.shape[ii] - max(0, -after)
        slices.append(slice(start, max(start, end)))

        pad.append((max(0, before), max(0, after)))

    sliced_A = array[tuple(slices)]

    return xnp.pad(sliced_A, pad, mode=mode, **kwargs)


def _largest_magnitude(
        A:       NDArray,  # a stack of arrays
        n_axes:  int,      # the number of axes of one array, the last ones
) -> NDArray:  # as A, the last n_axes axes of size 1
    """``max |A|`` over the last ``n_axes`` axes, kept broadcastable against ``A``; 1 where ``A`` is zero, so that it can be
    divided by. A norm is taken of ``A`` divided by it: a plain sum of squares overflows from ``1.8e19`` in float32."""
    xnp, _, _ = get_backend(False, is_jax_ndarray(A))
    largest = xnp.max(xnp.abs(A), axis=tuple(range(-n_axes, 0)), keepdims=True, initial=0.0)   # an axis may have size 0
    return xnp.where(largest > 0, largest, xnp.ones_like(largest))


######################################
########    Truncated SVD    #########
######################################

def _svd(
        xnp:  ModuleType,                                    # numpy or jax.numpy
        A:    Annotated[NDArray, Spec(shape='stack+(m, n)')],
) -> Tuple[
    Annotated[NDArray, Spec(name='U',  shape='stack+(m, k)')],
    Annotated[NDArray, Spec(name='ss', shape='stack+(k,)')],
    Annotated[NDArray, Spec(name='Vt', shape='stack+(k, n)')],
]:  # k = min(m, n)
    """The thin SVD. The single precision SVD of some numpy builds fails to converge on finite matrices (seen on CI, numpy < 2); it is
    then taken in double precision and rounded back."""
    try:
        return xnp.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        if A.dtype != np.float32 or not np.all(np.isfinite(A)):
            raise
        return tuple(a.astype(np.float32) for a in np.linalg.svd(A.astype(np.float64), full_matrices=False))


_NO_TOLERANCE_ON_A_STACK = ('With a tolerance the elements of a stack could keep different ranks. Cap the ranks instead, which a stack takes, or unstack '
                            'first and take the elements one at a time.')


def truncated_svd(
        A:         Annotated[NDArray, Spec(shape='stack+(N, M)'), Spec(limitations='stack=() if rtol, stack=() if atol')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank r
        max_rank:  Optional[int] = None,    # a cap on the kept rank r
        rtol:      Optional[float] = None,  # relative tail tolerance
        atol:      Optional[float] = None,  # absolute tail tolerance
) -> Tuple[
    Annotated[NDArray, Spec(name='U',  shape='stack+(N, r)')],
    Annotated[NDArray, Spec(name='ss', shape='stack+(r,)')],
    Annotated[NDArray, Spec(name='Vt', shape='stack+(r, M)')],
]:
    '''Compute (truncated) singular value decomposition of matrix A.

    A = U @ diag(ss) @ Vt
    Equality may be approximate if truncation is used.

    Parameters
    ----------
    A: NDArray
        Matrix, or a stack of them. shape=stack+(N, M)
    min_rank: int
        A floor on the kept rank: the kept rank is ``max(min_rank, min(max_rank, k))``, where ``k`` is the rank
        the tolerances keep (``min(N, M)`` without them), and then at most ``min(N, M)``. ``None`` is 1,
        or 0 where ``max_rank`` is 0: a tolerance alone keeps at least rank 1. ``min_rank > max_rank`` raises.
    max_rank: int
        A cap on the kept rank, as above. ``None`` is no cap; 0 gives the zero matrix, factors of rank 0.
    rtol: float
        Relative tolerance for truncation: keep the smallest rank ``r`` whose discarded tail satisfies
        ``||sigma[r:]||_2 < max(atol, rtol * ||sigma||_2)`` (the tail-Frobenius / TT-SVD rule, so the
        truncation error of the whole matrix is bounded by the tolerance -- NOT a per-singular-value cut).
        The zero matrix keeps the least rank, 1 or ``min_rank``.
        Cannot be used for stacked A (len(A.shape) > 2).
    atol: float
        Absolute tolerance for truncation, the same tail-Frobenius rule with ``atol`` in place of
        ``rtol * ||sigma||_2``.
        Cannot be used for stacked A (len(A.shape) > 2).

    Returns
    -------
    U: NDArray
        Left singular vectors. shape=stack+(N, r).
        U.T @ U = identity matrix
    ss: NDArray
        Singular values. Non-negative. shape=stack+(r,).
    Vt: NDArray
        Right singular vectors. shape=stack+(r, M)
        Vt @ Vt.T = identity matrix

    Examples
    --------
    Default (no truncation): a full thin SVD, applied over the leading stack axes. The factors
    reconstruct ``A`` and are orthonormal:

    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> A = np.random.randn(2, 3, 4, 55, 70)              # stack_shape=(2,3,4), matrices 55x70
    >>> U, ss, Vt = linalg.truncated_svd(A)
    >>> print(U.shape, ss.shape, Vt.shape)               # r = min(55, 70) = 55
    (2, 3, 4, 55, 55) (2, 3, 4, 55) (2, 3, 4, 55, 70)
    >>> A2 = np.einsum('...ix,...x,...xj->...ij', U, ss, Vt)
    >>> print(np.allclose(A, A2))                         # U @ diag(ss) @ Vt == A
    True
    >>> print(np.allclose(np.einsum('...ix,...iy->...xy', U, U), np.eye(U.shape[-1])))   # U^T U = I
    True
    >>> print(np.allclose(np.einsum('...xj,...yj->...xy', Vt, Vt), np.eye(Vt.shape[-2])))  # Vt Vt^T = I
    True
    >>> print(bool(np.all(ss >= 0.0)))                    # singular values non-negative
    True

    ``max_rank`` caps the kept rank ``r`` (changes the output shapes), and works on a stack:

    >>> np.random.seed(0)
    >>> A = np.random.randn(2, 3, 4, 55, 70)
    >>> U, ss, Vt = linalg.truncated_svd(A, max_rank=5)
    >>> print(U.shape, ss.shape, Vt.shape)               # r capped at 5
    (2, 3, 4, 55, 5) (2, 3, 4, 5) (2, 3, 4, 5, 70)

    ``rtol`` bounds the Frobenius norm of the discarded tail by ``rtol * ||sigma||_2`` -- an approximation, so we show
    the kept rank and assert the accuracy bound rather than equality. Feed a graded spectrum (a
    Hilbert-like matrix) so the tolerance actually truncates; ``rtol``/``atol`` require an unstacked
    ``A``:

    >>> A = np.array([[1.0 / (ii + jj) for jj in range(1, 70)] for ii in range(1, 55)])  # graded spectrum
    >>> U, ss, Vt = linalg.truncated_svd(A, rtol=1e-2)
    >>> print(ss.shape[-1])                               # rtol=1e-2 keeps 3 singular values
    3
    >>> A2 = np.einsum('ix,x,xj->ij', U, ss, Vt)
    >>> rel_err = np.linalg.norm(A - A2, 2) / np.linalg.norm(A, 2)
    >>> print(bool(rel_err < 1e-2))                       # relative 2-norm error below rtol
    True
    >>> ss_full = np.linalg.svd(A, compute_uv=False)      # accuracy bound (generalized Oseledets):
    >>> dropped = np.linalg.norm(ss_full[ss.shape[-1]:])  #   ||A - A2||_F <= sqrt(dropped energy)
    >>> print(bool(np.linalg.norm(A - A2) <= dropped + 1e-12))
    True

    ``min_rank`` is a floor that overrides the tolerance -- here it forces rank 10 even though
    ``rtol`` alone would keep only 3, driving the error far below the tolerance:

    >>> U, ss, Vt = linalg.truncated_svd(A, rtol=1e-2, min_rank=10)
    >>> print(ss.shape[-1])                               # floored at min_rank=10
    10

    Gotcha: ``rtol``/``atol`` on a stacked ``A`` raises -- the kept rank could differ per stack
    element, giving ragged shapes. Unstack first, then truncate each matrix:

    >>> np.random.seed(0)
    >>> A = np.random.randn(2, 3, 4, 55, 70)
    >>> linalg.truncated_svd(A, rtol=1e-2)               # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError
    '''
    s = match_types(truncated_svd, locals(), notes={'stack=()': _NO_TOLERANCE_ON_A_STACK})
    xnp, _, _ = get_backend(False, is_jax_ndarray(A))

    #
    U0, ss0, Vt0 = _svd(xnp, A)

    if rtol is None and atol is None:
        K = min(s['N'], s['M'])
    else:
        rtol1 = 0.0 if rtol is None else rtol
        atol1 = 0.0 if atol is None else atol
        largest = _largest_magnitude(ss0, 1)
        scaled = ss0 / largest                              # squared in place of ss0, whose squares may overflow
        total_fronorm = largest[0] * xnp.sqrt(xnp.sum(scaled**2))
        tail_fronorms = largest * xnp.sqrt(xnp.cumsum(scaled[::-1]**2))[::-1]
        tol = xnp.maximum(total_fronorm * rtol1, atol1)
        K = int(xnp.sum(tail_fronorms >= tol))
        if rtol1 > 0 and float(total_fronorm) == 0.0:      # the zero matrix: no tail is below a fraction of zero, and none is needed
            K = 0

    if min_rank is not None and max_rank is not None and min_rank > max_rank:
        raise ValueError(
            'truncated_svd: min_rank=%d > max_rank=%d -- min_rank must be at most max_rank' % (min_rank, max_rank))
    floor = 0 if max_rank is not None and max_rank <= 0 else max(1, min_rank or 1)
    r = max(floor, K if max_rank is None else min(K, max_rank))

    U   = U0[..., :, :r]
    ss  = ss0[..., :r]
    Vt  = Vt0[..., :r, :]

    return U, ss, Vt


def left_svd(
        G0_i_a_j:  Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='U',  shape='stack+(i, a, x)')],
    Annotated[NDArray, Spec(name='ss', shape='stack+(x,)')],
    Annotated[NDArray, Spec(name='Vt', shape='stack+(x, j)')],
]:
    '''Compute (truncated) singular value decomposition of 3-tensor left unfolding.

    First two indices of the tensor are grouped for the SVD: ``G[i,a,j] = sum_x U[i,a,x] ss[x] Vt[x,j]``,
    with ``U`` orthonormal in its grouped ``(i,a)`` rows. Truncation args behave as in
    :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G = np.random.randn(4, 5, 6)                      # (ni, na, nj)
    >>> U, ss, Vt = linalg.left_svd(G)
    >>> print(U.shape, ss.shape, Vt.shape)               # U keeps (i,a); Vt is the 2d right factor
    (4, 5, 6) (6,) (6, 6)
    >>> print(np.allclose(np.einsum('iax,x,xj->iaj', U, ss, Vt), G))   # reconstructs G
    True
    >>> Um = U.reshape(4 * 5, -1)
    >>> print(np.allclose(Um.T @ Um, np.eye(Um.shape[1])))   # left unfolding of U is orthonormal
    True
    '''
    s = match_types(left_svd, locals())
    stack, i, a, j = s['stack'], s['i'], s['a'], s['j']

    U_ia_x, ss_x, Vt_x_j = truncated_svd(G0_i_a_j.reshape(stack + (i * a, j)), min_rank, max_rank, rtol, atol)
    return U_ia_x.reshape(stack + (i, a, ss_x.shape[-1])), ss_x, Vt_x_j


def right_svd(
        G0_i_a_j:  Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='U',  shape='stack+(i, x)')],
    Annotated[NDArray, Spec(name='ss', shape='stack+(x,)')],
    Annotated[NDArray, Spec(name='Vt', shape='stack+(x, a, j)')],
]:
    '''Compute (truncated) singular value decomposition of 3-tensor right unfolding.

    Last two indices of the tensor are grouped for the SVD: ``G[i,a,j] = sum_x U[i,x] ss[x] Vt[x,a,j]``,
    with ``Vt`` orthonormal in its grouped ``(a,j)`` rows. Truncation args behave as in
    :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G = np.random.randn(4, 5, 6)                      # (ni, na, nj)
    >>> U, ss, Vt = linalg.right_svd(G)
    >>> print(U.shape, ss.shape, Vt.shape)               # U is the 2d left factor; Vt keeps (a,j)
    (4, 4) (4,) (4, 5, 6)
    >>> print(np.allclose(np.einsum('ix,x,xaj->iaj', U, ss, Vt), G))   # reconstructs G
    True
    >>> Vm = Vt.reshape(Vt.shape[0], -1)
    >>> print(np.allclose(Vm @ Vm.T, np.eye(Vm.shape[0])))   # right unfolding of Vt is orthonormal
    True
    '''
    match_types(right_svd, locals())
    G0_j_a_i = G0_i_a_j.swapaxes(-3, -1)
    Vt_j_a_x, ss_x, U_x_i = left_svd(G0_j_a_i, min_rank, max_rank, rtol, atol)
    Vt_x_a_j = Vt_j_a_x.swapaxes(-1, -3)
    U_i_x = U_x_i.swapaxes(-2,-1)
    return U_i_x, ss_x, Vt_x_a_j


def up_svd(
        G0_i_a_j:  Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='U',  shape='stack+(i, x, j)')],
    Annotated[NDArray, Spec(name='ss', shape='stack+(x,)')],
    Annotated[NDArray, Spec(name='Vt', shape='stack+(x, a)')],
]:
    '''Compute (truncated) singular value decomposition of a 3-tensor's up matricization (middle index as rows).

    First and last indices of the tensor are grouped to form rows for the SVD; the middle index forms
    columns: ``G[i,a,j] = sum_x U[i,x,j] ss[x] Vt[x,a]``, with ``U`` orthonormal in its grouped
    ``(i,j)`` rows. Truncation args behave as in :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G = np.random.randn(4, 5, 6)                      # (ni, na, nj)
    >>> U, ss, Vt = linalg.up_svd(G)
    >>> print(U.shape, ss.shape, Vt.shape)               # U keeps (i,j) on either side of x; Vt is 2d
    (4, 5, 6) (5,) (5, 5)
    >>> print(np.allclose(np.einsum('ixj,x,xa->iaj', U, ss, Vt), G))   # reconstructs G
    True
    >>> Um = U.transpose(0, 2, 1).reshape(4 * 6, -1)
    >>> print(np.allclose(Um.T @ Um, np.eye(Um.shape[1])))   # up matricization of U is orthonormal
    True
    '''
    match_types(up_svd, locals())
    G0_i_j_a = G0_i_a_j.swapaxes(-2, -1)
    U_i_j_x, ss_x, Vt_x_a = left_svd(G0_i_j_a, min_rank, max_rank, rtol, atol)
    U_i_x_j = U_i_j_x.swapaxes(-1, -2)
    return U_i_x_j, ss_x, Vt_x_a


#

def left_svd_pair(
        G0_i_a_j:  Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        G1_j_b_k:  Annotated[NDArray, Spec(shape='stack+(j, b, k)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='new_G0', shape='stack+(i, a, x)')],
    Annotated[NDArray, Spec(name='new_G1', shape='stack+(x, b, k)')],
    Annotated[NDArray, Spec(name='ss',     shape='stack+(x,)')],
]:
    '''Compute (truncated) singular value decomposition of G0, pushing non-orthogonal remainder onto G1.

    Orthogonalizes ``G0`` via its left unfolding (so ``new_G0`` is left-orthonormal) and absorbs the
    ``ss @ Vt`` remainder into the shared bond of ``G1``, leaving the contracted product over the
    shared index unchanged. Truncation args behave as in :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G0 = np.random.randn(2, 3, 4)                     # (ni, na, nj)
    >>> G1 = np.random.randn(4, 5, 6)                     # (nj, nb, nk) -- shared bond nj=4
    >>> new_G0, new_G1, ss = linalg.left_svd_pair(G0, G1)
    >>> print(new_G0.shape, new_G1.shape, ss.shape)
    (2, 3, 4) (4, 5, 6) (4,)
    >>> before = np.einsum('iaj,jbk->iabk', G0, G1)
    >>> after  = np.einsum('iax,xbk->iabk', new_G0, new_G1)
    >>> print(np.allclose(before, after))                # product across the shared bond preserved
    True
    >>> Um = new_G0.reshape(2 * 3, -1)
    >>> print(np.allclose(Um.T @ Um, np.eye(Um.shape[1])))   # new_G0 is left-orthonormal
    True
    '''
    match_types(left_svd_pair, locals())
    xnp, _, _ = get_backend(False, is_jax_ndarray(G0_i_a_j) or is_jax_ndarray(G1_j_b_k))

    #
    U_i_a_x, ss_x, Vt_x_j = left_svd(G0_i_a_j, min_rank, max_rank, rtol, atol)
    new_G0 = U_i_a_x
    new_G1 = xnp.einsum('...x,...xj,...jbk->...xbk', ss_x, Vt_x_j, G1_j_b_k)
    return new_G0, new_G1, ss_x


def right_svd_pair(
        G0_i_a_j:  Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        G1_j_b_k:  Annotated[NDArray, Spec(shape='stack+(j, b, k)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='new_G0', shape='stack+(i, a, x)')],
    Annotated[NDArray, Spec(name='new_G1', shape='stack+(x, b, k)')],
    Annotated[NDArray, Spec(name='ss',     shape='stack+(x,)')],
]:
    '''Compute (truncated) singular value decomposition of G1, pushing non-orthogonal remainder onto G0.

    Mirror of :py:func:`left_svd_pair`: orthogonalizes ``G1`` via its right unfolding (so ``new_G1`` is
    right-orthonormal) and absorbs the remainder into the shared bond of ``G0``, leaving the contracted
    product over the shared index unchanged. Truncation args behave as in :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G0 = np.random.randn(2, 3, 4)                     # (ni, na, nj)
    >>> G1 = np.random.randn(4, 5, 6)                     # (nj, nb, nk) -- shared bond nj=4
    >>> new_G0, new_G1, ss = linalg.right_svd_pair(G0, G1)
    >>> print(new_G0.shape, new_G1.shape, ss.shape)
    (2, 3, 4) (4, 5, 6) (4,)
    >>> before = np.einsum('iaj,jbk->iabk', G0, G1)
    >>> after  = np.einsum('iax,xbk->iabk', new_G0, new_G1)
    >>> print(np.allclose(before, after))                # product across the shared bond preserved
    True
    >>> Vm = new_G1.reshape(new_G1.shape[0], -1)
    >>> print(np.allclose(Vm @ Vm.T, np.eye(Vm.shape[0])))   # new_G1 is right-orthonormal
    True
    '''
    match_types(right_svd_pair, locals())
    rev_new_G1, rev_new_G0, ss = left_svd_pair(
        G1_j_b_k.swapaxes(-1, -3), G0_i_a_j.swapaxes(-1, -3),
        max_rank=max_rank, min_rank=min_rank, rtol=rtol, atol=atol,
    )
    return rev_new_G0.swapaxes(-1,-3), rev_new_G1.swapaxes(-1,-3), ss


def up_svd_pair(
        G_i_a_j:   Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        B_a_o:     Annotated[NDArray, Spec(shape='stack+(a, o)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='new_G', shape='stack+(i, x, j)')],
    Annotated[NDArray, Spec(name='new_B', shape='stack+(x, o)')],
    Annotated[NDArray, Spec(name='ss',    shape='stack+(x,)')],
]:
    '''Compute (truncated) singular value decomposition of G, pushing non-orthogonal remainder onto B.

    ``G`` (a 3-tensor core) and ``B`` (a matrix) share ``G``'s middle index with ``B``'s first index.
    Orthogonalizes ``G`` via its up matricization (so ``new_G`` is up-orthonormal) and absorbs the
    ``ss @ Vt`` remainder into ``B``, leaving the product over the shared index unchanged. Truncation
    args behave as in :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G = np.random.randn(2, 3, 4)                      # (ni, na, nj)
    >>> B = np.random.randn(3, 7)                         # (na, N) -- shared index na=3
    >>> new_G, new_B, ss = linalg.up_svd_pair(G, B)
    >>> print(new_G.shape, new_B.shape, ss.shape)
    (2, 3, 4) (3, 7) (3,)
    >>> before = np.einsum('iaj,ao->ijo', G, B)
    >>> after  = np.einsum('ixj,xo->ijo', new_G, new_B)
    >>> print(np.allclose(before, after))                # product across the shared index preserved
    True
    >>> Um = new_G.transpose(0, 2, 1).reshape(2 * 4, -1)
    >>> print(np.allclose(Um.T @ Um, np.eye(Um.shape[1])))   # new_G is up-orthonormal
    True
    '''
    match_types(up_svd_pair, locals())
    xnp, _, _ = get_backend(False, is_jax_ndarray(G_i_a_j) or is_jax_ndarray(B_a_o))

    #
    U_i_x_j, ss_x, Vt_x_a = up_svd(
        G_i_a_j, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
    )
    new_G = U_i_x_j
    new_B = xnp.einsum('...x,...xa,...ao->...xo', ss_x, Vt_x_a, B_a_o)
    return new_G, new_B, ss_x


def down_svd_pair(
        G_i_a_j:   Annotated[NDArray, Spec(shape='stack+(i, a, j)')],
        B_a_o:     Annotated[NDArray, Spec(shape='stack+(a, o)')],
        min_rank:  Optional[int] = None,    # a floor on the kept rank x
        max_rank:  Optional[int] = None,    # a cap on the kept rank x
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='new_G', shape='stack+(i, x, j)')],
    Annotated[NDArray, Spec(name='new_B', shape='stack+(x, o)')],
    Annotated[NDArray, Spec(name='ss',    shape='stack+(x,)')],
]:
    '''Compute (truncated) singular value decomposition of B, pushing non-orthogonal remainder onto G.

    Mirror of :py:func:`up_svd_pair`: orthogonalizes the matrix ``B`` (so ``new_B`` has orthonormal
    rows) and absorbs the ``U @ ss`` remainder into ``G``'s shared middle index, leaving the product
    over the shared index unchanged. Truncation args behave as in :py:func:`truncated_svd`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> G = np.random.randn(2, 3, 4)                      # (ni, na, nj)
    >>> B = np.random.randn(3, 7)                         # (na, N) -- shared index na=3
    >>> new_G, new_B, ss = linalg.down_svd_pair(G, B)
    >>> print(new_G.shape, new_B.shape, ss.shape)
    (2, 3, 4) (3, 7) (3,)
    >>> before = np.einsum('iaj,ao->ijo', G, B)
    >>> after  = np.einsum('ixj,xo->ijo', new_G, new_B)
    >>> print(np.allclose(before, after))                # product across the shared index preserved
    True
    >>> print(np.allclose(new_B @ new_B.T, np.eye(new_B.shape[0])))   # new_B has orthonormal rows
    True
    '''
    match_types(down_svd_pair, locals())
    xnp, _, _ = get_backend(False, is_jax_ndarray(G_i_a_j) or is_jax_ndarray(B_a_o))

    #
    U_a_x, ss_x, Vt_x_o = truncated_svd(
        B_a_o, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
    )

    new_B = Vt_x_o
    new_G = xnp.einsum('...iaj,...ax,...x->...ixj', G_i_a_j, U_a_x, ss_x)
    return new_G, new_B, ss_x






######################################
########    Pad-safe SVD    ##########
######################################

@functools.lru_cache(maxsize=None)
def _haar_sketch(M: int) -> Annotated[NDArray, Spec(tags='HOST float', shape='(M, M)')]:  # orthogonal
    '''Fixed Haar-orthonormal sketch, one per width ``M`` (host numpy, fixed seed -- a jit constant).

    The QR sign fix makes the distribution Haar; Haar (``kappa = 1``) rather than plain Gaussian
    avoids the mildly heavy-tailed ``sigma_min`` of a square Gaussian sketch. Drawn ONCE per width
    from a fixed seed and cached: per-call randomness buys nothing, and a fixed sketch keeps
    ``pad_safe_svd`` deterministic (same input -> same output, across calls and processes).
    '''
    Q, R = np.linalg.qr(np.random.default_rng(0).standard_normal((M, M)))
    d = np.sign(np.diag(R))
    return Q * np.where(d == 0.0, 1.0, d)


def _refuse_stored_width_zero(
        who:  str,  # the function that does not take it
) -> NoReturn:
    """The refusal of the functions of the uniform layer that fail at a stored width of 0."""
    raise ValueError('%s does not take a stored width of 0 (n, r or N), and this call needs it. Store an edge of rank 0 at a width of 1 or more with no real slot: '
                     'x.widened(n=, r=) and masks.widened(n=, r=). Where every mode has size 0, pad the Tucker supercore to N = 1' % who)


def pad_safe_svd(
        A:         Annotated[NDArray, Spec(shape='stack+(N, M)')],  # zero on the padded rows and columns
        row_mask:  NDArray,                                         # bool, broadcastable to stack+(N,): True on a real row
        col_mask:  NDArray,                                         # bool, broadcastable to stack+(M,): True on a real column
) -> Tuple[
    Annotated[NDArray, Spec(name='U',  shape='stack+(N, k)')],  # the first q columns bitwise 0 on padded rows
    Annotated[NDArray, Spec(name='ss', shape='stack+(k,)')],    # ss[q:] == 0 exactly
    Annotated[NDArray, Spec(name='Vt', shape='stack+(k, M)')],  # the first q rows bitwise 0 on padded columns
]:                                                              # k = min(N, M); q = min(n, m)
    '''SVD of a zero-padded matrix whose null-space vectors are forced OFF the padding.

    A black-box SVD of a padded matrix is wrong when the real block is numerically rank-deficient:
    the sigma ~= 0 left singular vectors are an arbitrary basis of a degenerate subspace that
    contains the pad coordinates, so they generically land on padded rows -- and a downstream mask
    then erases them (a lost direction: sliced to its real rows, ``U`` is non-orthonormal and
    rank-deficient). ``pad_safe_svd`` takes the real/pad partition as data and realizes the contract

        ``pad -> svd -> unpad  ==  svd of the unpadded n x m real block``

    with ``n = row_mask.sum()``, ``m = col_mask.sum()`` and ``q = minimum(n, m)``:

    * ``A == U @ diag(ss) @ Vt`` -- a genuine economy SVD of the padded matrix;
    * the first ``q`` triplets are a valid economy SVD of the real block: its positive singular
      values, then real-supported null completions, with ``U[..., :q]`` **bitwise** zero on padded
      rows and ``Vt[..., :q, :]`` **bitwise** zero on padded columns (exact ``== 0.0``, not small);
    * the remaining ``K - q`` don't-care triplets carry ``ss == 0`` exactly;
    * **no rank tolerance is used anywhere** -- every count comes from the masks or from bitwise
      {0, 1} indicators, so exact and roundoff-level zeros need no distinction.

    Any real ``(n, m)`` is supported -- tall, wide, or mixed across a batch -- and pads may sit at
    arbitrary (interior) positions. Masks are runtime data of static length: under jax they may be
    traced (or host-numpy constants), and one jit compile covers every mask pattern. The only
    branch is on the static padded shape (``N < M`` transposes internally).

    Algorithm (Method D, "sketch-project", from the pad-safe SVD design record:
    ``docs/pad_safe_svd.tex``). Load-bearing details -- do not "simplify":

    * pad rows are permuted to the TRAILING pivot positions before the QR (Householder reflectors
      then never place mass on a padded row; the surplus columns come out as exact pad coordinate
      vectors, flagged by the bitwise indicator ``t``);
    * the separation constant is ``c = 4 * ||A||_F`` (Frobenius, per batch element). The filter
      ``sigma > c/2`` then has ``||A||``-sized margins on both sides. ``c = 2 * sigma_max`` is
      fragile: the threshold sits exactly at ``sigma_max`` and one-ulp rounding deletes the largest
      triplet (~38%% of generic rank-1 matrices, measured);
    * the augmented SVD's right factor is discarded (zero columns where ``t = 0`` pollute only it);
    * ``Vt`` is rebuilt from ``A.T @ U == V @ diag(ss)`` -- exactly its own QR up to column signs.

    The bitwise-zero guarantees rest on Householder-QR semantics (true for LAPACK, cuSOLVER, and
    jax's ``qr`` lowering on all backends; the big matrix never sees an SVD -- only the small
    augmented core does). They hold in float32 as well; only orthonormality/sigma accuracy scales
    with precision.

    Cost ``O(N M^2 + M^3)``, independent of the pad counts; no ``(N, N)`` intermediate exists.

    The complete derivation -- the problem and contract, why each step works, the two-sided
    separation-constant measurements, and every alternative considered (augmentation/GSVD, post-hoc
    completion, masked noise, ...) -- is ``docs/pad_safe_svd.tex`` (+pdf).

    Examples
    --------
    The failure this exists for: a zero-padded warm start (interior pad rows, and a real column
    that is exactly zero -- the padding of a rank-continuation warm start). A black-box SVD puts
    null-space mass on the padded rows, so the masked real block is no longer orthonormal:

    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> row_mask = np.array([True, False, True, True, False, True])   # pads at rows 1, 4 (interior)
    >>> col_mask = np.array([True, True, True, False])                # 3 real columns of 4
    >>> A = np.zeros((6, 4))
    >>> A[np.ix_(row_mask, col_mask)] = np.hstack([np.random.randn(4, 2), np.zeros((4, 1))])
    >>> U0, ss0, _ = np.linalg.svd(A, full_matrices=False)            # black-box SVD:
    >>> print(bool(np.all(U0[~row_mask][:, :3] == 0.0)))              #   pad rows contaminated
    False
    >>> Ur0 = U0[row_mask][:, :3]
    >>> print(float(np.round(np.linalg.norm(Ur0.T @ Ur0 - np.eye(3)), 2)))   # real block skewed
    0.26

    ``pad_safe_svd`` takes the masks (``True`` = real, the library polarity) and returns clean
    factors -- bitwise-zero pads, the real block orthonormal at full mask rank, singular values
    exactly those of the unpadded block:

    >>> U, ss, Vt = linalg.pad_safe_svd(A, row_mask, col_mask)
    >>> print(bool(np.all(U[~row_mask][:, :3] == 0.0)), bool(np.all(Vt[:3, ~col_mask] == 0.0)))
    True True
    >>> Ur = U[row_mask][:, :3]
    >>> print(np.allclose(Ur.T @ Ur, np.eye(3)))                      # no lost directions
    True
    >>> print(np.allclose(ss[:3], np.linalg.svd(A[np.ix_(row_mask, col_mask)], compute_uv=False)))
    True
    >>> print(np.allclose(np.einsum('ix,x,xj->ij', U, ss, Vt), A), float(ss[3]))
    True 0.0

    A wide real block (``n < m``) needs no transpose by the caller -- the contract is symmetric
    in ``min(n, m)`` (here 2) -- and a statically wide matrix (``N < M``) transposes internally:

    >>> B = np.zeros((3, 5)); B[:2, :4] = np.random.randn(2, 4)
    >>> Uw, sw, Vtw = linalg.pad_safe_svd(B, np.array([1, 1, 0], bool), np.array([1, 1, 1, 1, 0], bool))
    >>> print(Uw.shape, sw.shape, Vtw.shape)                          # K = min(N, M) = 3 triplets
    (3, 3) (3,) (3, 5)
    >>> print(np.allclose(sw[:2], np.linalg.svd(B[:2, :4], compute_uv=False)), bool(np.all(sw[2:] == 0.0)))
    True True
    '''
    s = match_types(pad_safe_svd, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((A, row_mask, col_mask)))
    N, M = s['N'], s['M']
    if N == M == 0:
        _refuse_stored_width_zero('pad_safe_svd')
    if N < M:  # static branch on concrete padded shapes: run tall, swap the factors back
        U_T, ss, Vt_T = pad_safe_svd(A.swapaxes(-2, -1), col_mask, row_mask)
        return Vt_T.swapaxes(-2, -1), ss, U_T.swapaxes(-2, -1)

    # broadcast the masks over the leading batch axes up front (take_along_axis needs full ndim)
    lead = np.broadcast_shapes(s['stack'], np.shape(row_mask)[:-1], np.shape(col_mask)[:-1])
    A = xnp.broadcast_to(A, lead + (N, M))
    row_mask = xnp.broadcast_to(xnp.asarray(row_mask).astype(bool), lead + (N,))
    col_mask = xnp.broadcast_to(xnp.asarray(col_mask).astype(bool), lead + (M,))

    # -- left basis: sketch, permute pads to the trailing pivots, QR, un-permute ------------------
    Omega = xnp.asarray(_haar_sketch(M), dtype=A.dtype)
    Y_nk = xnp.einsum('...nm,mk->...nk', A, Omega)                  # padded rows bitwise zero for any Omega
    key_n = xnp.where(row_mask, 0, N) + xnp.arange(N)               # distinct ints: real rows first,
    pr = xnp.argsort(key_n, axis=-1)                                #   original order (sort-stable by key)
    inv_pr = xnp.argsort(pr, axis=-1)
    Qp_nx, _ = xnp.linalg.qr(xnp.take_along_axis(Y_nk, pr[..., :, None], axis=-2))
    Q_nx = xnp.take_along_axis(Qp_nx, inv_pr[..., :, None], axis=-2)
    # bitwise split of Q's columns: data-supported | exact pad coordinate vectors (the surplus)
    t_x = xnp.max(xnp.abs(Q_nx) * (~row_mask)[..., :, None], axis=-2) > 0.5

    # -- one SVD of the small augmented core (static (M, 2M)) -------------------------------------
    B_xm = xnp.einsum('...nx,...nm->...xm', Q_nx, A)                # surplus rows bitwise zero
    largest = _largest_magnitude(A, 2)
    scaled = A / largest                                            # squared in place of A, whose squares may overflow
    normA = largest[..., 0, 0] * xnp.sqrt(xnp.sum(scaled * scaled, axis=(-2, -1)))
    c = xnp.asarray(4.0 * normA + (normA == 0.0), dtype=A.dtype)    # 4x margin -- load-bearing, see above
    pin_block = c[..., None, None] * (t_x[..., :, None] * xnp.eye(M, dtype=A.dtype))
    W1_xk, Sa_k, _ = _svd(xnp, xnp.concatenate([B_xm, pin_block], axis=-1))

    # -- classify {pin, data} with margin, sort kept descending + pins last, assemble U and ss ----
    pinned_k = Sa_k > c[..., None] / 2.0
    order = xnp.argsort(xnp.where(pinned_k, -1.0, Sa_k), axis=-1)[..., ::-1]
    W1_xk = xnp.take_along_axis(W1_xk, order[..., None, :], axis=-1)
    So_k = xnp.take_along_axis(Sa_k, order, axis=-1)
    pino_k = xnp.take_along_axis(pinned_k, order, axis=-1)
    W1_xk = xnp.where(t_x[..., :, None] & ~pino_k[..., None, :], 0.0, W1_xk)   # exact-arithmetic-zero dirt
    U_nk = xnp.einsum('...nx,...xk->...nk', Q_nx, W1_xk)            # first q columns bitwise clean
    q = xnp.minimum(xnp.sum(row_mask, axis=-1), xnp.sum(col_mask, axis=-1))
    ss_k = xnp.where(pino_k, 0.0, So_k)                             # zero pins BY FLAG (n < m support),
    ss_k = xnp.where(xnp.arange(M) < q[..., None], ss_k, 0.0)       #   then the sigma ~= 0 tail exactly

    # -- rebuild the right factor: A^T @ U == V @ diag(ss), already its own QR up to column signs --
    W_mk = xnp.einsum('...nm,...nk->...mk', A, U_nk)                # padded-column rows bitwise zero
    key_m = xnp.where(col_mask, 0, M) + xnp.arange(M)
    pc = xnp.argsort(key_m, axis=-1)
    inv_pc = xnp.argsort(pc, axis=-1)
    Vq_mk, R_kk = xnp.linalg.qr(xnp.take_along_axis(W_mk, pc[..., :, None], axis=-2))
    V_mk = xnp.take_along_axis(Vq_mk, inv_pc[..., :, None], axis=-2)
    d_k = xnp.sign(xnp.diagonal(R_kk, axis1=-2, axis2=-1))
    V_mk = V_mk * xnp.where(d_k == 0.0, 1.0, d_k)[..., None, :]
    return U_nk, ss_k, V_mk.swapaxes(-2, -1)


def _orthonormal_and_remainder(
        A:         Annotated[NDArray, Spec(shape='stack+(N, M)')],
        row_mask:  Optional[NDArray] = None,  # as in pad_safe_svd, with col_mask: the SVD is then the pad-safe one
        col_mask:  Optional[NDArray] = None,
) -> Tuple[
    Annotated[NDArray, Spec(name='U', shape='stack+(N, k)')],  # orthonormal columns
    Annotated[NDArray, Spec(name='R', shape='stack+(k, M)')],
]:  # k = min(N, M)
    """``A = U R``, the step of a sweep that orthogonalizes: ``U`` stays, and ``R`` goes on to the next core. ``U`` holds the left singular vectors of
    ``A``, the largest singular value first, and the rounding error in each column of ``U R`` is relative to that column of ``A``.

    ``U S V^T`` from one SVD of ``A`` is accurate to rounding of the largest column only. So:

    1. with ``c`` the largest entry of each column, ``A / c``, whose columns have one size, is factored as ``Q S W^T``, and ``A = Q (S W^T c)``;
    2. with ``P`` the left singular vectors of the small matrix ``S W^T c``, ``U = Q P`` and ``R = P^T (S W^T c)``. ``P`` is orthogonal, so its own errors
       do not reach the product.

    A column of zeros, for which ``c`` is 1, is exactly zero in ``R``, without the rounding errors that the SVD leaves there; its derivative is kept.
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((A, row_mask, col_mask)))
    c_1m = _largest_magnitude(A.swapaxes(-2, -1), 1).swapaxes(-2, -1)
    if row_mask is None:
        Q_nk, ss_k, Wt_km = _svd(xnp, A / c_1m)
    else:
        Q_nk, ss_k, Wt_km = pad_safe_svd(A / c_1m, row_mask, col_mask)
    B_km = ss_k[..., :, None] * Wt_km * c_1m
    rounding = jax.lax.stop_gradient(B_km) if is_jax_ndarray(B_km) else B_km
    B_km = xnp.where(xnp.any(A != 0, axis=-2, keepdims=True), B_km, B_km - rounding)
    if row_mask is None:
        P_kk, _, _ = _svd(xnp, B_km)
    else:
        q = mask_numpy(row_mask, col_mask).minimum(row_mask.sum(axis=-1), col_mask.sum(axis=-1))      # the rows of B past q are zero
        P_kk, _, _ = pad_safe_svd(B_km, prefix_mask(q, B_km.shape[-2]), col_mask)
    return xnp.einsum('...nk,...kx->...nx', Q_nk, P_kk), xnp.einsum('...kx,...km->...xm', P_kk, B_km)


def filtered_reciprocal(
        s:    Annotated[NDArray, Spec(shape='stack+C+(k,)')],                # singular values; descending
        eps:  Optional[Annotated[Union[float, NDArray], Spec(shape='~C')]],  # damping; None is the exact clipped 1/s

        rcond: Optional[Union[float, NDArray]] = None,  # relative clip: None | shape=() | shape=stack+C+(1,);
                                                        #   None is dtype eps * k
) -> Annotated[NDArray, Spec(shape='stack+C+(k,)')]:  # f(s); 0 where clipped
    '''The clipped, optionally damped reciprocal of a spectrum: ``f(s) = s / (s^2 + eps^2)``.

    Every ``s`` at or below the clip ``rcond * s[..., :1]`` (relative to the largest value, so the
    spectrum must be descending, as an SVD returns it) maps to **exactly 0**, whatever ``eps`` is.
    ``rcond`` is one scalar for the whole stack, or an array broadcastable to ``stack+C+(1,)`` -- one clip per
    stack element (the uniform lift passes each padded block's clip at its REAL dimensions this way):

    * ``eps=None`` -- the exact clipped reciprocal ``1/s``, the filter of a minimum-norm
      pseudo-inverse -- the shared geometry's clipped group solve (its tied projection and
      retraction) uses exactly this, bit for bit what it always computed;
    * ``eps`` given (one value per element of ``C``, or the same along an axis where it has size 1; the same
      over the leading ``stack`` and broadcast over the ``k`` values; a number is one value for all) -- the
      Tikhonov filter ``s / (s^2 + eps^2)``: ``~1/s`` for ``s >> eps``, ``~s/eps^2`` for ``s << eps``, and never
      above ``1/(2 eps)``. ``eps = 0`` is the exact reciprocal up to rounding (``s/s^2``).

    The clip is what makes ``eps = 0`` safe at a zero-padded warm start, whose padded
    singular values come back from LAPACK at roundoff (~1e-17) rather than at an exact zero; a zero
    spectrum (the zero tensor) is clipped entirely, so ``f`` is identically 0 there. Both guards are a
    double ``where`` (no division by zero is ever evaluated on a selected branch), so the result is
    finite everywhere and jit-safe. Dispatch is inferred from ``s`` and ``eps``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> s = np.array([4.0, 2.0, 1e-20])                      # the last value is a roundoff "zero"
    >>> linalg.filtered_reciprocal(s, None).tolist()         # exact 1/s, roundoff clipped to 0
    [0.25, 0.5, 0.0]
    >>> f = linalg.filtered_reciprocal(s, np.array(1.0))     # damped: s / (s^2 + 1)
    >>> print(np.allclose(f, [4 / 17, 2 / 5, 0.0]))
    True

    A spectrum stack carries one damping per element (shape ``C``), broadcast over its values:

    >>> S = np.array([[4.0, 2.0], [1.0, 0.5]])                # C = (2,), k = 2
    >>> print(linalg.filtered_reciprocal(S, np.array([0.0, 1.0])).round(3).tolist())
    [[0.25, 0.5], [0.5, 0.4]]
    '''
    sizes = match_types(filtered_reciprocal, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((s, eps)))
    eps = None if eps is None else xnp.asarray(eps)                    # a number: one value for all
    eff_rcond = float(np.finfo(s.dtype).eps) * sizes['k'] if rcond is None else rcond
    keep = s > eff_rcond * s[..., :1]                                  # relative clip against s_1
    if eps is None:
        return xnp.where(keep, 1.0 / xnp.where(keep, s, 1.0), 0.0)     # branch-free clipped 1/s
    eps_C1 = eps[..., None]                                            # C -> C+(1,): broadcast over k
    return xnp.where(keep, s / xnp.where(keep, s * s + eps_C1 * eps_C1, 1.0), 0.0)


def damped_pseudo_inverse(
        M:    Annotated[NDArray, Spec(shape='stack+C+(m, n)')],
        eps:  Optional[Annotated[Union[float, NDArray], Spec(shape='~C')]],  # damping; None is the clipped (minimum-norm) pinv

        rcond: Optional[Union[float, NDArray]] = None,  # relative clip: None | shape=() | shape=stack+C+(1,);
                                                        #   None is dtype eps * max(m, n)
) -> Tuple[
    Annotated[NDArray, Spec(name='M^{+eps}', shape='stack+C+(n, m)')],
    Annotated[NDArray, Spec(name='s',        shape='stack+C+(k,)')],  # the singular values of M; k = min(m, n), descending
]:
    '''The damped pseudo-inverse ``M^{+eps} = V f(S) U^T`` of a (stack of) matrices, and its spectrum.

    One thin batched SVD ``M = U S V^T`` and the filter :py:func:`filtered_reciprocal` on ``S``.
    ``eps=None`` gives the clipped minimum-norm pseudo-inverse (``numpy.linalg.pinv``'s, with the same
    default relative clip ``dtype eps * max(m, n)``); a damping ``eps`` gives the Tikhonov-regularized
    inverse ``(M^T M + eps^2 I)^{-1} M^T``, which stays bounded (by ``1/(2 eps)`` in norm) however small
    ``M``'s singular values are.

    No basis is kept -- only the product ``V f(S) U^T`` -- so the result does not depend on how the SVD
    picks the singular vectors of a degenerate or zero block (the clipped values multiply them by 0).
    That is what makes it transparent to zero padding, and why it is a plain SVD rather than
    :py:func:`pad_safe_svd` (which exists for consumers that DO keep the basis). Returns the singular
    values too, for diagnostics (the smallest real one is the conditioning the damping guards).
    Stack-aware: ``eps`` has one value per element of ``C`` (or the same along an axis where it has size 1) and
    is the same over the leading ``stack`` (a number is one value for all: ``C = ()``); dispatch is inferred.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> M = np.random.randn(4, 3)
    >>> Mp, s = linalg.damped_pseudo_inverse(M, None)
    >>> print(Mp.shape, s.shape, np.allclose(Mp, np.linalg.pinv(M)))
    (3, 4) (3,) True
    >>> Mp_eps, _ = linalg.damped_pseudo_inverse(M, np.array(0.5))         # Tikhonov
    >>> print(np.allclose(Mp_eps, np.linalg.solve(M.T @ M + 0.25 * np.eye(3), M.T)))
    True
    '''
    sizes = match_types(damped_pseudo_inverse, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((M, eps)))
    m, n = sizes['m'], sizes['n']
    eff_rcond = float(np.finfo(M.dtype).eps) * max(m, n) if rcond is None else rcond
    U_mk, s_k, Vt_kn = _svd(xnp, M)
    f_k = filtered_reciprocal(s_k, eps, eff_rcond)
    M_pinv = xnp.einsum('...kn,...k,...mk->...nm', Vt_kn, f_k, U_mk)  # V diag(f) U^T
    return M_pinv, s_k


######################################
#######    Pinned completions    #####
######################################

def _pinned_count(
        who:  str,  # the calling function, for the message
        k:    int,  # the number of completion columns asked for
        s:    int,  # the number of pinned columns
        n:    int,  # the number of rows
) -> None:
    '''Refuse a negative ``k``, or more columns than ``R^n`` leaves beside ``s`` pinned ones.'''
    if k < 0:
        raise ValueError('%s: k must be a non-negative int, got %r' % (who, k))
    if s + k > n:
        raise ValueError('%s: s + k = %d + %d exceeds n = %d: no %d orthonormal columns complete %d pinned '
                         'ones in R^%d' % (who, s, k, n, k, s, n))


def pinned_completion(
        pinned:  Annotated[NDArray, Spec(shape='stack+(n, s)')],  # orthonormal columns, held fixed
        seeds:   Annotated[NDArray, Spec(shape='stack+(n, m)')],  # directions to complete from, in order
        k:       int,                                             # the number of completion columns; requires s + k <= n
) -> Annotated[NDArray, Spec(shape='stack+(n, k)')]:  # orthonormal columns orthogonal to span(pinned), sign-fixed
    '''The ``k`` columns that continue ``pinned`` to an orthonormal set, taken from ``seeds`` in order: the
    sign-fixed Householder QR of ``[pinned | seeds[:k]]``, columns ``s..s+k-1``. Valid for any seeds (a seed in
    the span of the earlier columns is completed deterministically); no threshold. ``s = 0`` with Gaussian
    seeds is the Haar recipe of ``fv_operations._haar_rows``.

    Column ``j`` of the result is seed ``j``'s direction orthogonalized against ``pinned`` and the
    earlier completion columns (Gram--Schmidt order), with the sign that makes the QR's diagonal entry
    non-negative. When a seed adds nothing new -- it lies in the span of the earlier columns, is zero, or
    is missing (``m < k``) -- Householder QR still returns an orthonormal column there, chosen by the
    reflectors (deterministic for a given backend). So the output is orthonormal and orthogonal to
    ``span(pinned)`` for **every** input; nothing is compared with a tolerance. ``pinned`` itself need
    not be orthonormal for that, and ``s`` may be 0. The stack is vectorized (one batched QR);
    ``k = 0`` returns ``stack+(n, 0)`` without factorizing. Structural errors (``s + k > n``, mismatched
    stacks or ``n``, a negative ``k``) raise ``ValueError``. Dispatch is inferred from the inputs.

    Examples
    --------
    Complete two orthonormal columns in ``R^5`` by two more, from random seeds:

    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> P, _ = np.linalg.qr(np.random.randn(5, 2))                    # pinned: n = 5, s = 2
    >>> Q = linalg.pinned_completion(P, np.random.randn(5, 3), 2)     # m = 3 seeds, k = 2 used
    >>> print(Q.shape)
    (5, 2)
    >>> PQ = np.concatenate([P, Q], axis=1)
    >>> print(bool(np.linalg.norm(PQ.T @ PQ - np.eye(4)) < 1e-14))   # orthonormal, and orthogonal to P
    True

    Degenerate seeds are completed, not rejected: seeds inside ``span(pinned)``, all-zero seeds, or
    fewer seeds than ``k`` (the missing ones are zero columns):

    >>> for seeds in (P @ np.random.randn(2, 2), np.zeros((5, 2)), np.random.randn(5, 1)):
    ...     PQ = np.concatenate([P, linalg.pinned_completion(P, seeds, 2)], axis=1)
    ...     print(bool(np.linalg.norm(PQ.T @ PQ - np.eye(4)) < 1e-14))
    True
    True
    True

    A stack is one batched call, and ``k = 0`` is an empty completion:

    >>> Ps = np.linalg.qr(np.random.randn(2, 3, 6, 2))[0]             # stack = (2, 3), n = 6, s = 2
    >>> print(linalg.pinned_completion(Ps, np.random.randn(2, 3, 6, 4), 4).shape)
    (2, 3, 6, 4)
    >>> print(linalg.pinned_completion(P, np.random.randn(5, 3), 0).shape)
    (5, 0)

    ``s + k > n`` is structural:

    >>> linalg.pinned_completion(P, np.random.randn(5, 4), 4)       # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ...
    ValueError: s + k = 2 + 4 exceeds n = 5
    '''
    sizes = match_types(pinned_completion, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((pinned, seeds)))
    C, n, s, m = sizes['stack'], sizes['n'], sizes['s'], sizes['m']
    _pinned_count('pinned_completion', k, s, n)
    dtype = xnp.result_type(pinned, seeds)
    if k == 0:
        return xnp.zeros(C + (n, 0), dtype=dtype)

    if m >= k:
        S_Cnk = seeds[..., :k]
    else:   # missing seeds are zero columns: Householder completes them deterministically
        S_Cnk = xnp.concatenate([seeds, xnp.zeros(C + (n, k - m), dtype=seeds.dtype)], axis=-1)
    Q_Cnx, R_Cxx = xnp.linalg.qr(xnp.concatenate([pinned, S_Cnk], axis=-1))    # reduced Householder, x = s+k
    diag_Ck = xnp.diagonal(R_Cxx, axis1=-2, axis2=-1)[..., s:s + k]
    sg_Ck = xnp.where(diag_Ck >= 0, 1.0, -1.0).astype(Q_Cnx.dtype)   # the _haar_rows sign rule (float literals:
    return Q_Cnx[..., :, s:s + k] * sg_Ck[..., None, :]              #   an int where would promote float32)


def pinned_leading_columns(
        pinned:  Annotated[NDArray, Spec(shape='stack+(n, s)')],  # orthonormal columns, held fixed
        A:       Annotated[NDArray, Spec(shape='stack+(n, m)')],  # the content whose leading directions are wanted
        k:       int,                                             # the number of columns; requires s + k <= n
) -> Annotated[NDArray, Spec(shape='stack+(n, k)')]:  # the leading k left singular directions of (I - P P^T) A, completed
    '''The pinned truncated SVD: the leading ``k`` left singular directions of ``A`` projected off
    ``span(pinned)``, completed by :py:func:`pinned_completion` when the projection has rank ``< k``. The
    count ``k`` is the caller's (structural); nothing is compared with a tolerance.

    The steps: ``Aperp = A - P (P^T A)``; its thin SVD's left factor (descending); then
    ``pinned_completion(pinned, U, k)``, whose QR of the orthonormal ``[P | U_k]`` returns ``U_k`` up to
    column signs. When ``Aperp`` has at least ``k`` nonzero singular values the result spans its leading-``k``
    left singular subspace. Otherwise the columns beyond that rank come from the SVD's trailing singular
    vectors (zero or roundoff-level ``sigma``), orthogonalized against ``P`` and the leading columns by the
    QR: always a valid orthonormal completion orthogonal to ``P``, deterministic for a given input and
    backend, but **not determined by** ``A`` -- roundoff-level changes to ``A`` (e.g. its content inside
    ``span(pinned)``) can rotate those columns by O(1), and backends may differ there. A tie at the cut (``sigma_k =
    sigma_{k+1}``) returns some basis of the tied
    subspace, as any truncated SVD does. ``pinned`` must be orthonormal (not checked): the projection
    ``I - P P^T`` is wrong without it. The stack is vectorized; ``k = 0`` returns ``stack+(n, 0)``; structural errors as :py:func:`pinned_completion`.

    Examples
    --------
    A planted leading direction outside ``span(pinned)`` is recovered, whatever ``A`` holds inside it:

    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> P, _ = np.linalg.qr(np.random.randn(6, 2))                    # pinned: n = 6, s = 2
    >>> B = np.linalg.qr(np.concatenate([P, np.random.randn(6, 2)], axis=1))[0]
    >>> u, w = B[:, 2], B[:, 3]                                       # orthonormal, orthogonal to P
    >>> A = 100.0 * P @ np.random.randn(2, 4) + 10.0 * np.outer(u, [1, 0, 0, 0]) + np.outer(w, [0, 1, 0, 0])
    >>> U = linalg.pinned_leading_columns(P, A, 1)                    # off span(P): sigma = 10 (u), 1 (w)
    >>> print(U.shape, bool(abs(U[:, 0] @ u) > 1 - 1e-12))
    (6, 1) True

    When the projected content has rank below ``k`` the rest is completed -- still orthonormal and
    orthogonal to ``pinned``:

    >>> A1 = P @ np.random.randn(2, 3) + np.outer(u, np.random.randn(3))   # rank 1 off span(P), k = 3
    >>> PU = np.concatenate([P, linalg.pinned_leading_columns(P, A1, 3)], axis=1)
    >>> print(bool(np.linalg.norm(PU.T @ PU - np.eye(5)) < 1e-14))
    True
    '''
    sizes = match_types(pinned_leading_columns, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((pinned, A)))
    C, n = sizes['stack'], sizes['n']
    _pinned_count('pinned_leading_columns', k, sizes['s'], n)
    if k == 0:
        return xnp.zeros(C + (n, 0), dtype=xnp.result_type(pinned, A))
    if sizes['m'] == 0:     # no content: the completion of zero seeds
        return pinned_completion(pinned, A, k)

    PtA_Cab = contractions.contract('Cia,Cib->Cab', pinned, A)
    Aperp_Cib = A - contractions.contract('Cia,Cab->Cib', pinned, PtA_Cab)
    U_Cix, _, _ = _svd(xnp, Aperp_Cib)     # C+(n, min(n, m)), descending
    return pinned_completion(pinned, U_Cix, k)


def pad_safe_pinned_completion(
        pinned:       Annotated[NDArray, Spec(shape='stack+(n, s)')],  # orthonormal on its real columns, junk entries
                                                                       #   anything
        pinned_mask:  NDArray,                                         # HOST bool, static, broadcastable to stack+(s,):
                                                                       #   True = a real pinned column
        seeds:        Annotated[NDArray, Spec(shape='stack+(n, m)')],  # seed columns, completed in column order; junk
                                                                       #   entries anything
        seed_mask:    NDArray,                                         # HOST bool, static, broadcastable to stack+(m,):
                                                                       #   True = complete this seed (per-element counts)
        row_mask:     NDArray,                                         # HOST bool, static, broadcastable to stack+(n,):
                                                                       #   True = a real row
) -> Annotated[NDArray, Spec(shape='stack+(n, m)')]:  # column j = seed j completed against the real pins and the earlier
                                                      #   selected seeds (Gram-Schmidt order, the pinned_completion sign
                                                      #   rule) where seed_mask, else 0; bitwise 0 on junk rows. Requires,
                                                      #   per element, sum(seed_mask) <= sum(row_mask) - sum(pinned_mask)
    ''':py:func:`pinned_completion` of the real block of a padded matrix, for any mask pattern: the
    sign-fixed Householder QR of ``[real pins | selected seeds]`` on the real rows, scattered back to the
    selected seeds' columns, with every junk entry of the result bitwise zero.

    The completion of a hint-free start is defined by the ORDER of its seeds (Gram-Schmidt: column ``j`` is seed
    ``j`` made orthonormal against the pins and the earlier selected seeds), so its padded twin must reproduce
    that order exactly, which an SVD does not (it orders by singular value). Static host permutations do it:
    the rows go real-first, the columns ``[real pins | selected seeds, in order | the rest]``. The junk rows
    are zero (masked at entry) and trail, so no Householder reflector of the selected columns touches them,
    and those columns are bitwise zero there. Every count comes from the masks: no rank is decided from
    content, and degenerate seeds are completed by the reflectors as in :py:func:`pinned_completion`.

    The masks are host structure (the permutations are built from them on the host, so they may not be
    traced); the arrays may be numpy or jax, and the result follows them. A per-element count above
    ``sum(row_mask) - sum(pinned_mask)`` is structural (``ValueError``).

    Examples
    --------
    The real block of a padded matrix (interior junk rows, a junk pinned column, garbage everywhere off the
    real block) completes exactly as :py:func:`pinned_completion` of the unpadded block, and the junk rows of
    the result are bitwise zero:

    >>> import numpy as np
    >>> import t3toolbox.backend.base.linalg as linalg
    >>> np.random.seed(0)
    >>> row_mask = np.array([True, False, True, True, True, False, True])  # 5 real rows of 7
    >>> pinned_mask = np.array([True, False, True])                        # 2 real pins of 3
    >>> P_real = np.linalg.qr(np.random.randn(5, 2))[0]
    >>> pinned = np.random.randn(7, 3)                                     # garbage, then the real block
    >>> pinned[np.ix_(row_mask, pinned_mask)] = P_real
    >>> seeds = np.random.randn(7, 2)
    >>> Q = linalg.pad_safe_pinned_completion(pinned, pinned_mask, seeds, np.array([True, True]), row_mask)
    >>> print(Q.shape, bool(np.all(Q[~row_mask] == 0.0)))
    (7, 2) True
    >>> print(np.allclose(Q[row_mask], linalg.pinned_completion(P_real, seeds[row_mask], 2)))
    True

    A seed mask selects which columns to complete (per stack element in general); the unselected columns are
    zero and the selected ones complete in their own order:

    >>> Q1 = linalg.pad_safe_pinned_completion(pinned, pinned_mask, seeds, np.array([False, True]), row_mask)
    >>> print(bool(np.all(Q1[:, 0] == 0.0)), np.allclose(Q1[row_mask][:, 1:],
    ...                                                  linalg.pinned_completion(P_real, seeds[row_mask][:, 1:], 1)))
    True True
    '''
    sizes = match_types(pad_safe_pinned_completion, locals())
    require_concrete_masks(pinned_mask, seed_mask, row_mask)
    xnp, _, _ = get_backend(False, tree_contains_jax((pinned, seeds)))
    n, s, m = sizes['n'], sizes['s'], sizes['m']
    lead = np.broadcast_shapes(sizes['stack'], np.shape(pinned_mask)[:-1], np.shape(seed_mask)[:-1],
                               np.shape(row_mask)[:-1])
    pm = np.broadcast_to(np.asarray(pinned_mask, dtype=bool), lead + (s,))
    sm = np.broadcast_to(np.asarray(seed_mask, dtype=bool), lead + (m,))
    rm = np.broadcast_to(np.asarray(row_mask, dtype=bool), lead + (n,))
    if np.any(sm.sum(axis=-1) > rm.sum(axis=-1) - pm.sum(axis=-1)):
        raise ValueError('pad_safe_pinned_completion: more seeds selected than the real rows leave beside the real pins '
                         '(per element: sum(seed_mask) <= sum(row_mask) - sum(pinned_mask))')
    dtype = xnp.result_type(pinned, seeds)
    if n == 0 or m == 0:
        return xnp.zeros(lead + (n, m), dtype=dtype)

    A_nx = xnp.concatenate([xnp.where(rm[..., :, None] & pm[..., None, :], xnp.broadcast_to(pinned, lead + (n, s)), 0.0),
                            xnp.where(rm[..., :, None] & sm[..., None, :], xnp.broadcast_to(seeds, lead + (n, m)), 0.0)],
                           axis=-1).astype(dtype)                       # masked at entry
    big = s + m                                                         # host permutations from the masks:
    key_x = np.concatenate([np.where(pm, np.arange(s), big + np.arange(s)),          # [real pins | selected seeds |
                            np.where(sm, s + np.arange(m), big + s + np.arange(m))], axis=-1)   #  the rest]
    pc = np.argsort(key_x, axis=-1, kind='stable')
    pr = np.argsort(np.where(rm, 0, n) + np.arange(n), axis=-1, kind='stable')         # real rows first
    A_nx = xnp.take_along_axis(xnp.take_along_axis(A_nx, pc[..., None, :], axis=-1), pr[..., :, None], axis=-2)
    Q_nk, R_kx = xnp.linalg.qr(A_nx)                                    # reduced Householder QR, no pivoting
    sg_k = xnp.where(xnp.diagonal(R_kx, axis1=-2, axis2=-1) >= 0, 1.0, -1.0).astype(Q_nk.dtype)
    Q_nk = xnp.take_along_axis(Q_nk * sg_k[..., None, :], np.argsort(pr, axis=-1)[..., :, None], axis=-2)
    position = pm.sum(axis=-1)[..., None] + np.cumsum(sm, axis=-1) - 1  # each selected seed's QR column
    index = np.where(sm, np.minimum(position, Q_nk.shape[-1] - 1), 0)
    return xnp.take_along_axis(Q_nk, index[..., None, :], axis=-1) * sm[..., None, :].astype(dtype)
