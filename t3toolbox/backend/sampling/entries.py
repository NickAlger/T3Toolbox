# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The ``entries`` sampling type: evaluate individual T3 entries (one-hot probes) -> scalars.

Holds the t3 + tv ops, the ambient/tangent/corewise transposes, the corewise forward derivative and the
corewise Hessian (the exact Hessian's sampling term), each but the ambient transpose one call of the engine,
and the dense reference :py:func:`dense_entries`. The most-special case of probe ⊃ apply ⊃ entries; imports
from ``apply`` (its ambient transpose), never the reverse. See ``docs/entries_apply_probe.md``.

**The index** is numpy's multi-index: a tuple or a list of ``d`` integer arrays of one shape ``W`` (``index[i]`` the
coordinates in mode ``i``; a member may be a Python integer or a list); a tuple of integer arrays is the object
``np.nonzero`` returns and ``dense[index]`` reads, so ``t3_entries(x, idx)`` and ``dense_entries(T, idx)`` take one
object. One array of shape
``(d,) + W`` is refused (a ``TypeError``: ``tuple(index)`` makes it one); so are a count other than ``d``, a member that
is not of an integer dtype (a bool included) and members of two shapes (a ``ValueError``). Every function here that
takes a point or a frame is the ragged layer's: given a uniform one it raises a ``TypeError`` naming its twin in
:py:mod:`~t3toolbox.backend.sampling.ut3_sampling` or :py:mod:`~t3toolbox.backend.sampling.utv_sampling` (each names it in its
``See Also``).

Index semantics are numpy's throughout (forward and all transposes): a negative index wraps; an
out-of-range index raises under numpy but **clamps silently under jax** (gather semantics) --
validate indices yourself on the jax path.

Every function here that calls the engine takes ``left_boundary=`` and ``right_boundary=``, the environment's data at
the two end bonds of the chain (:doc:`/boundary_legs`, "Sampling"): ``'ones'`` (the default), a vector of the leg's
size (one for all, one per base point ``C + (r,)``, or one per sample ``W + C + (r,)``), or ``None``, the leg open.
In the shapes, ``[(r0,)]`` and ``[(rd,)]`` are the open legs, present only where that leg is open: the left one before
a value's own axes, the right one after. A transpose's ``c`` carries them, and its blocks contract them. The ambient
transposes take neither: they take no tensor and no frame; they are adjoints on the dense space, where there is no
chain to close.
"""
import numbers
import typing as typ

import t3toolbox.backend.sampling.apply as apply
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
from t3toolbox.backend.base.common import *

__all__ = [
    't3_entries',
    't3_entries_ambient_transpose',
    'tv_entries',
    'tv_entries_transpose',
    't3_entries_corewise_tangent',
    't3_entries_corewise_transpose',
    't3_entries_corewise_hessian',
    # Entries of a dense tensor
    'dense_entries',
]


def t3_entries(
        x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores), elm_shapes
                                                         #   C+(nDi,Ni), C+(ri,nDi,r(i+1))
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # z: ℝ, shape=W+C+[(r0,)]+[(rd,)]
    '''The entries of a Tucker tensor train at the grid points ``index``.

    One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` wanting ``z`` on the point ``x``
    (a corewise call). No jets (entry 120: along a curve, use the apply kind at ``index_to_one_hot``).

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_entries : the uniform layer's twin (a uniform point given here is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                  # a frame, and a direction at it
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
    >>> z = entries.t3_entries(x, index)
    >>> print(z.shape)
    (3,)

    One array of shape ``(d,) + W`` is not an index; ``tuple`` makes it one:

    >>> rows = np.array(index)                                                 # (d,) + W
    >>> entries.t3_entries(x, rows)                                            # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: sampling_variables: on a ragged frame the entries index is a tuple or a list of d integer arrays, ...
    >>> print(np.array_equal(entries.t3_entries(x, tuple(rows)), z))
    True
    '''
    sampling_variables._require_layout(x, 'ragged', 't3_entries', 'ut3_sampling.ut3_entries')
    (z,) = sampling_variables.sampling_variables('entries', x, index, ('z',),
                                                 left_boundary=left_boundary, right_boundary=right_boundary)
    return z


def t3_entries_ambient_transpose(
        index:              typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                                NDArray,             #   exactly (not broadcast); a member is an array, an integer or a
                                numbers.Integral,    #   (nested) list of integers
                                typ.Sequence]],
        shape:              typ.Sequence[int],       # ambient dims (N0,...,N(d-1)) -- to size the one-hots
        c:                  NDArray,                 # ℝ, shape=W+C
        sum_over_samples:   bool = False,            # True: W becomes the CP rank (scatter-adds collisions)
) -> typ.Sequence[NDArray]:  # canonical (CP) factors: E*, len=d, ith elm_shape=stack_shape+(R, Ni)
    '''Ambient transpose of :py:func:`t3_entries`: scatter ``c`` at ``index`` into CP factors.

    The ``entries`` counterpart of :py:func:`t3_apply_ambient_transpose` -- identical with the apply vectors replaced by
    the unit vectors ``e_{index_k}``, so the CP factors are one-hots and the back-projection is
    ``c * e_{idx_0} (x) ... (x) e_{idx_{d-1}}`` (``c`` an element of ``Y``, ``ℝ`` per sample, as there).
    ``sum_over_samples=True`` makes ``W`` the CP rank (scatter-adding colliding indices -- the ``J^T c`` for entry
    sampling). ``shape`` supplies the ambient dims, which (unlike the apply case, where ``ww`` carries them) ``c`` and
    ``index`` alone do not determine. Returns CP factors (see the apply version).

    The index is read as every function here reads it (the module docstring); its count is ``len(shape)``.

    Raises
    ------
    TypeError
        If ``index`` is not a tuple or a list (one array of shape ``(d,) + W``: pass ``tuple(index)``).
    ValueError
        If ``index`` has not ``len(shape)`` members, a member is not of an integer dtype (a bool included), or the
        members' shapes differ.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> index = ([3, 0], [5, 1], [7, 2])                                       # two grid points, W = (2,)
    >>> shape, c = (10, 11, 12), np.array([2.0, -1.0])                     # c: one number per sample
    >>> factors = entries.t3_entries_ambient_transpose(index, shape, c, sum_over_samples=True)
    >>> print([f.shape for f in factors])                                     # one rank-1 term per sample: R = 2
    [(2, 10), (2, 11), (2, 12)]
    >>> T = np.einsum('ri,rj,rk->ijk', *factors)
    >>> print(float(T[3, 5, 7]), float(T[0, 1, 2]), float(np.abs(T).sum()))   # c scattered at the index, zero elsewhere
    2.0 -1.0 3.0
    '''
    if packing._form(index) != 'ragged':                # the container, the count, the members (read once)
        raise TypeError("t3_entries_ambient_transpose: the index is a tuple or a list of d integer arrays, each of "
                        "shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got %s"
                        % packing._given(index))
    if len(index) != len(shape):
        raise ValueError('t3_entries_ambient_transpose: the index has one member per mode, len(shape) = %d; got %d'
                         % (len(shape), len(index)))
    index = packing._require_index_members(index, 't3_entries_ambient_transpose: ')
    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    # one-hot CP factors e_{index_i}, elm_shape = W + (Ni,). eye(N)[index] follows numpy index semantics
    # (a negative index wraps), exactly like the forward t3_entries and the tangent/corewise transposes; the
    # former `arange(N) == index` scatter matched nothing for a negative index and silently returned zero factors.
    ww = tuple(xnp.eye(N)[index[i]] for i, N in enumerate(shape))
    return apply.t3_apply_ambient_transpose(ww, c, sum_over_samples=sum_over_samples)


def tv_entries(
        frame:             typ.Tuple,                    # the base point: (D, U, L, R)
        coordinates:       typ.Tuple,                    # X, (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # Jp: ℝ, shape=W+K+C+[(r0,)]+[(rd,)]
    '''The entries of a tangent vector: ``J p``, the derivative along the direction ``coordinates`` at ``frame``.

    One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` wanting ``Jp``.

    See Also
    --------
    t3toolbox.backend.sampling.utv_sampling.utv_entries : the uniform layer's twin (a uniform point given here is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                  # a frame, and a direction at it
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
    >>> Jp = entries.tv_entries(frame, coordinates, index)
    >>> print(Jp.shape)
    (3,)
    '''
    sampling_variables._require_layout(frame, 'ragged', 'tv_entries', 'utv_sampling.utv_entries')
    (Jp,) = sampling_variables.sampling_variables('entries', frame, index, ('Jp',), coordinates=coordinates,
                                                  left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def tv_entries_transpose(
        frame:             typ.Tuple,                    # the base point: (D, U, L, R)
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        c:                 NDArray,                      # ℝ, shape=W+[K]+C+[(r0,)]+[(rd,)]
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # V blocks: X*, len=d, elm_shape=[W]+[K]+C+(nUi,Ni)
        typ.Tuple[NDArray, ...],                         # H blocks: X*, len=d, elm_shape=[W]+[K]+C+(rLi,nDi,rR(i+1))
]:
    '''The transpose of :py:func:`tv_entries`: ``J^T`` applied to ``c``, a tangent's blocks at ``frame``.

    ``c`` is an element of ``Y`` (``ℝ`` per sample; a stack ``K`` of them allowed), paired with ``z`` slot by slot. It
    carries no metric, and none is applied here: for the gradient of a weighted least-squares fit pass
    ``batch.data_metric(r)`` (or ``entries_data_metric``), which is ``r`` itself with no weight and
    no scale. One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` wanting ``JtJp`` with
    ``c`` held as its seed, ``JtJp_seed`` (the entries kind has no jet axes, so ``c`` is its own flip). The blocks are
    summed over the samples by default. For repeated calls at one frame (inside an
    iterative solver), call :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with ``held=``: the
    frame's sweeps are then computed once.

    See Also
    --------
    t3toolbox.backend.sampling.utv_sampling.utv_entries_transpose : the uniform layer's twin (a uniform point given here is
        refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                  # a frame, and a direction at it
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
    >>> Jp = entries.tv_entries(frame, coordinates, index)
    >>> c = jets.entries_data_metric(Jp, None, None, None)                     # Y* -> Y: with no weight, Jp itself
    >>> V, H = entries.tv_entries_transpose(frame, index, c)
    >>> pair = lambda a, b: sum(float(np.sum(u * v)) for u, v in zip(a[0] + a[1], tuple(b[0]) + tuple(b[1])))
    >>> print(bool(np.isclose(pair((V, H), coordinates), float(np.sum(Jp * Jp)))))      # <p, J^T J p> = |J p|^2
    True
    '''
    sampling_variables._require_layout(frame, 'ragged', 'tv_entries_transpose', 'utv_sampling.utv_entries_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=c)     # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', frame, index, ('JtJp',), held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


def t3_entries_corewise_tangent(
        x:                 typ.Tuple,                    # the point: X, (B, G), whose cores the directions vary
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        core_directions:   typ.Tuple,                    # X, (B_dot, G_dot), the shapes of B, G with K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # J x_dot: ℝ, shape=W+K+C+[(r0,)]+[(rd,)]
    '''The corewise forward derivative: ``J x_dot``, the derivative of ``z(x)`` (:py:func:`t3_entries`) along
    ``core_directions = (B_dot, G_dot)``, of the type of ``z`` with the stack of directions ``K`` after ``W``.

    The trio at a point: this is the tangent, :py:func:`t3_entries_corewise_transpose` its transpose and
    :py:func:`t3_entries_corewise_hessian` the Hessian. Per sample, with no sum over the samples (no
    ``sum_over_samples``). One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` on the
    corewise point ``x`` wanting ``Jp`` with ``core_directions`` (its raw route), each sweep once; the substitution
    ``tv_entries(t3_corewise_frame(x), core_directions, ...)`` computes the same at the cost of the frame's sweeps on
    ``(B, G, G, G)``. For repeated calls at one point, call
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with ``held=``: the point's sweeps are then
    computed once.

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_entries_corewise_tangent : the uniform layer's twin (a uniform point given here
        is refused).

    Examples
    --------
    ``z`` is homogeneous of degree ``2d`` in the cores, so the derivative along ``x`` itself is ``2d z`` (Euler):

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
    >>> z = entries.t3_entries(x, index)
    >>> Jx = entries.t3_entries_corewise_tangent(x, index, x)
    >>> print(Jx.shape)
    (3,)
    >>> print(np.allclose(Jx, 6 * z))                                     # Euler: J x = 2d z
    True
    '''
    sampling_variables._require_layout(x, 'ragged', 't3_entries_corewise_tangent',
                                       'ut3_sampling.ut3_entries_corewise_tangent')
    (Jp,) = sampling_variables.sampling_variables('entries', x, index, ('Jp',),
                                                   core_directions=core_directions,
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def t3_entries_corewise_transpose(
        x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores)
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        c:                 NDArray,                      # ℝ, shape=W+[K]+C+[(r0,)]+[(rd,)]
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # Tucker-core blocks: X*, len=d, elm_shape=[W]+[K]+C+(nDi,Ni)
        typ.Tuple[NDArray, ...],                         # TT-core blocks:     X*, len=d,
                                                         #   elm_shape=[W]+[K]+C+(ri,nDi,r(i+1))
]:
    '''The corewise transpose: ``J^T`` applied to ``c`` in the cores of the point ``x``, the gradient of
    ``phi_c(x) = <c, z(x)>`` (the pairing of ``Y`` with ``Y*``, slot by slot: no metric).

    ``c`` is an element of ``Y`` (``ℝ`` per sample; a stack ``K`` of them allowed), paired with ``z`` slot by slot. It
    carries no metric, and none is applied here: for the gradient of a weighted least-squares fit pass
    ``batch.data_metric(r)`` (or ``entries_data_metric``), which is ``r`` itself with no weight and
    no scale. One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` on the corewise point
    ``x`` wanting ``JtJp`` with ``c`` held as its seed, ``JtJp_seed`` (no jet axes: ``c`` is its own flip). Summed
    over the samples by default. For repeated calls at one
    frame (inside an iterative solver), call :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with
    ``held=``: the frame's sweeps are then computed once.

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_entries_corewise_transpose : the uniform layer's twin (a uniform point given here
        is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                  # a frame, and a direction at it
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
    >>> c = jets.entries_data_metric(entries.t3_entries(x, index), None, None, None)   # z, through the metric: Y
    >>> B, G = entries.t3_entries_corewise_transpose(x, index, c)
    >>> print([b.shape for b in B], [g.shape for g in G])
    [(2, 4), (3, 5), (2, 6)] [(1, 2, 2), (2, 3, 2), (2, 2, 1)]
    '''
    sampling_variables._require_layout(x, 'ragged', 't3_entries_corewise_transpose',
                                       'ut3_sampling.ut3_entries_corewise_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=c)     # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', x, index, ('JtJp',), held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


def t3_entries_corewise_hessian(
        x:                 typ.Tuple,                    # the point: X, (B, G), whose cores the directions vary
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        c:                 NDArray,                      # ℝ, shape=W+C+[(r0,)]+[(rd,)]
        core_directions:   typ.Tuple,                    # X, (B_dot, G_dot), the shapes of B, G with K+C
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # Tucker block: X*, len=d, elm_shape=[W]+K+C+(nDi,Ni)
        typ.Tuple[NDArray, ...],                         # TT block:     X*, len=d, elm_shape=[W]+K+C+(ri,nDi,r(i+1))
]:
    '''The corewise Hessian: the second derivative of ``phi_c(x) = <c, z(x)>`` in the cores, applied to
    ``core_directions`` (the derivative of :py:func:`t3_entries_corewise_transpose` along them). It is the Hessian of
    ``phi_c``, not of a fit; at ``c = M r`` it is the term the exact Hessian adds to Gauss-Newton.

    ``c`` is an element of ``Y`` (``ℝ`` per sample), paired with ``z`` slot by slot. It carries no metric, and none is
    applied here: for the curvature term of a weighted least-squares fit (``Kp`` at ``c = M r``), pass
    ``batch.data_metric(r)`` (or ``entries_data_metric``), which is ``r`` itself with no weight and
    no scale. One call of
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` on the corewise point ``x`` wanting ``Kp`` with
    ``c`` held as the seed ``w_tilde`` (no jet axes: ``c`` is its own flip). Summed over the samples
    (``sum_over_samples=False``: per sample, ``W`` leading the blocks' stack). For repeated calls at one frame (inside
    an iterative solver), call :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with
    ``held=``: the frame's sweeps are then computed once.

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_entries_corewise_hessian : the uniform layer's twin (a uniform point given here
        is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as entries
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                  # a frame, and a direction at it
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
    >>> c = jets.entries_data_metric(entries.t3_entries(x, index), None, None, None)   # z, through the metric: Y
    >>> KB, KG = entries.t3_entries_corewise_hessian(x, index, c, x)    # the direction x itself
    >>> print([b.shape for b in KB], [g.shape for g in KG])
    [(2, 4), (3, 5), (2, 6)] [(1, 2, 2), (2, 3, 2), (2, 2, 1)]
    '''
    sampling_variables._require_layout(x, 'ragged', 't3_entries_corewise_hessian',
                                       'ut3_sampling.ut3_entries_corewise_hessian')
    held = sampling_variables.HeldVariables(w_tilde=c)       # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', x, index, ('Kp',), held=held,
                                                       core_directions=core_directions,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


##########################################
########    Dense ground truth    ########
##########################################

def dense_entries(
        T:      NDArray,                 # E, shape=C+(N0,...,N(d-1))
        index:  typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly (not
                    NDArray,             #   broadcast); a member is an array, an integer or a (nested) list of integers
                    numbers.Integral,
                    typ.Sequence]],
) -> NDArray:                            # z: ℝ, shape=W+C
    """Entries of a dense tensor: ``T[index]``, numpy's multi-index, one number per sample.

    The dense ground truth of ``entries``. The tensor is indexed, with no arithmetic: an entry comes back as it is
    stored, whatever the other entries hold. The entries kind has no jets: an index is a point of the grid, and a
    tensor on a grid has no derivative until it is extended off it. Along a curve of input vectors that starts at
    the grid point (one such extension) the jets are those of :py:func:`~t3toolbox.backend.sampling.apply.dense_apply` at the
    one-hot vectors :py:func:`~t3toolbox.backend.sampling.jets.index_to_one_hot` (example below).

    The argument ``T`` is the tensor. The index is numpy's multi-index, a tuple or a list of ``d`` integer arrays of one
    shape ``W``, read as every function of this module reads it (the module docstring), so ``dense_entries(T, idx)`` is
    ``T[idx]`` for an unstacked ``T``; members of two shapes, which numpy's own indexing would broadcast, and bool
    members, which it would read as a mask, are refused. Index semantics are numpy's: a negative index wraps; an
    out-of-range index raises under numpy and **clamps silently under jax**.

    Parameters
    ----------
    T: NDArray
        The tensor. shape=C+(N0,...,N(d-1)); ``d`` is the length of ``index``, and the axes before the last ``d`` are
        the stack ``C``. With fewer members than ``T`` has modes, the leading modes are read as a stack, and
        ``dense_entries(x.to_dense(), idx)`` differs from ``x.entries(idx)``, which requires ``d`` members.
    index: typ.Sequence[NDArray]
        The grid points, numpy's multi-index: ``d`` integer arrays of one shape ``W``. len=d, elm_shape=W

    Returns
    -------
    NDArray
        The entries ``z``. shape=W+C

    Raises
    ------
    TypeError
        If ``index`` is not a tuple or a list (one array of shape ``(d,) + W``: pass ``tuple(index)``).
    ValueError
        If the index has no member or more members than the tensor has axes, a member is not of an integer dtype (a
        bool included), or the members' shapes differ.

    See Also
    --------
    t3toolbox.backend.sampling.probing.dense_probe
    t3toolbox.backend.sampling.apply.dense_apply
    t3toolbox.backend.sampling.jets.index_to_one_hot

    Examples
    --------

    Entries at a stack of grid points; value-match against numpy's own indexing, at the same object:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as t3e
    >>> np.random.seed(0)
    >>> T = np.random.randn(10, 11, 12)
    >>> index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])                  # d = 3 members, W = (4,)
    >>> z = t3e.dense_entries(T, index)
    >>> print(z.shape)                           # one number per sample: W
    (4,)
    >>> print(bool(np.allclose(z, T[index])))    # numpy's own multi-index: the same object
    True

    A stacked tensor: ``W`` outer, ``C`` inner:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.entries as t3e
    >>> np.random.seed(0)
    >>> T = np.random.randn(2, 10, 11, 12)       # C=(2,) stack on the tensor
    >>> index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])
    >>> z = t3e.dense_entries(T, index)
    >>> print(z.shape)                           # W + C
    (4, 2)
    >>> print(bool(np.allclose(z, T[(slice(None),) + index].T)))
    True

    Members of two shapes are refused, where numpy's own indexing would broadcast them:

    >>> t3e.dense_entries(T, ([3, 0], [1], [0, 11]))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: dense_entries: index[1] has shape (1,), where index[0] has (2,): ...

    Off the grid, along ``e_index + s pp``: the apply at the one-hot vectors moved in the direction ``pp``. Slot 0
    is the entry; slot 1 the sum over the modes of ``pp`` contracted into that mode, at the grid point in the
    others:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as t3a
    >>> import t3toolbox.backend.sampling.entries as t3e
    >>> from t3toolbox.backend.sampling.jets import affine_jet, index_to_one_hot
    >>> np.random.seed(0)
    >>> T = np.random.randn(10, 11, 12)
    >>> index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])
    >>> pp = [np.random.randn(4, N) for N in (10, 11, 12)]
    >>> z = t3a.dense_apply(T, affine_jet(index_to_one_hot(index, T.shape), pp), order=(2,))
    >>> print(z.shape)                           # F=(3,) outermost, then W=(4,)
    (3, 4)
    >>> print(bool(np.allclose(z[0], t3e.dense_entries(T, index))))
    True
    >>> slope = (np.einsum('wi,iw->w', pp[0], T[:, index[1], index[2]])
    ...          + np.einsum('wj,wj->w', pp[1], T[index[0], :, index[2]])
    ...          + np.einsum('wk,wk->w', pp[2], T[index[0], index[1], :]))
    >>> print(bool(np.allclose(z[1], slope)))
    True
    """
    if packing._form(index) != 'ragged':                # the container, the count, the members (read once)
        raise TypeError("dense_entries: the index is a tuple or a list of d integer arrays, each of shape W (numpy's "
                        'multi-index); for one array of shape (d,)+W, pass tuple(index); got %s'
                        % packing._given(index))
    xnp, _, _ = get_backend(True, tree_contains_jax((T, index)))
    T = xnp.asarray(T)
    d = len(index)
    if d == 0 or d > T.ndim:                            # the axes before the last d are the stack C
        raise ValueError('dense_entries: the index has one member per mode, 1 <= d <= T.ndim = %d; got %d'
                         % (T.ndim, d))
    index = packing._require_index_members(index, 'dense_entries: ')
    n_C, n_W = T.ndim - d, index[0].ndim
    z_CW = T[(Ellipsis,) + index]                                               # numpy's multi-index: no arithmetic
    return xnp.moveaxis(z_CW, tuple(range(n_C, n_C + n_W)), tuple(range(n_W)))  # C + W -> W + C

