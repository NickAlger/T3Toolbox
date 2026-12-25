# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The ``apply`` sampling type: contract a T3 with vectors in ALL modes -> one scalar per sample.

Holds the t3 + tv ops, the ambient/tangent/corewise transposes, the corewise forward derivative and the
corewise Hessian (the exact Hessian's sampling term), each but the ambient transpose one call of the engine,
and the dense reference :py:func:`dense_apply` (containment probe ⊃ apply ⊃ entries; this module imports from
``probing``, never the reverse). Costs and the role in Riemannian least-squares:
``docs/entries_apply_probe.md``.

Every function here is the ragged layer's: it takes the sample as a tuple or a list of arrays, one per mode (one array
is a ``TypeError`` naming :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`); and every one that takes a point or a
frame, given a uniform one, raises a ``TypeError`` naming its twin in :py:mod:`~t3toolbox.backend.sampling.ut3_sampling` or
:py:mod:`~t3toolbox.backend.sampling.utv_sampling` (each names it in its ``See Also``).

Every function here that calls the engine takes ``incoming_left=`` and ``incoming_right=``, what the rest of
the network contributes at the two end bonds of the chain (:doc:`/boundary_legs`, "Sampling"): ``'ones'`` (the default); a
vector of the leg's size, one for all or one per sample ``W + C + (r,)``; a :py:class:`~t3toolbox.backend.sampling.sampling_variables.BoundaryMessage`,
what a neighbouring piece sends; or ``'open'``, the leg open.
In the shapes, ``[(r0,)]`` and ``[(rd,)]`` are the open legs, present only where that leg is open: the left one before
a value's own axes, the right one after. A transpose's ``c`` carries them, and its blocks contract them. The ambient
transposes take neither: they take no tensor and no frame; they are adjoints on the dense space, where there is no
chain to close.
"""
from typing import Annotated, Literal, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

__all__ = [
    't3_apply',
    't3_apply_ambient_transpose',
    'tv_apply',
    'tv_apply_transpose',
    't3_apply_corewise_tangent',
    't3_apply_corewise_transpose',
    't3_apply_corewise_hessian',
    # Apply a dense tensor
    'dense_apply',
]


def t3_apply(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', space='X', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ww: Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | W+C+(r[0],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | W+C+(r[d],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r[0],)]+[(r[d],)]')]:
    '''Apply a Tucker tensor train in every mode to the input jets: one number per sample and slot.

    One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` wanting ``z`` on the point ``x``
    (a corewise call). Taylor coefficients on the jet shape ``order`` (``()`` for none).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_apply : the uniform layer's twin (a uniform point given here is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                    # a frame, and a direction at it
    >>> ww = [np.random.randn(3, n) for n in (4, 5, 6)]                          # W = (3,)
    >>> z = apply.t3_apply(x, ww)
    >>> print(z.shape)
    (3,)
    '''
    match_types(t3_apply, locals(), given={'F': packing._box(order, 't3_apply')},
                notes=packing._notes('ragged', 'ut3_sampling.ut3_apply', x=x, ww=ww))
    (z,) = sampling_variables.sampling_variables('apply', x, ww, ('z',), order=order,
                                                 incoming_left=incoming_left, incoming_right=incoming_right,
                                                 compiled=compiled)
    return z


def t3_apply_ambient_transpose(
        ww:  Annotated[Sequence[NDArray], Spec(space='V_i', len='d', elm_shape='W+(N[i],)')],  # apply vectors
        c:   Annotated[NDArray, Spec(space='ℝ', shape='W+C')],

        sum_over_samples: bool = False,  # True: W becomes the CP rank (ambient J^T c)
) -> Annotated[
    Tuple[NDArray, ...], Spec(name='CP factors', space='E*', len='d', elm_shape='[W if not sum_over_samples]+C+(R, N[i])')
]:  # R = 1; with sum_over_samples, the number of samples
    '''Ambient transpose of :py:func:`t3_apply`: back-project ``c`` into CP factors.

    The *ambient* adjoint -- the transpose of ``apply`` as a linear map on the **full tensor space**
    (``X -> ( <X, w0^W (x) ... (x) w_{d-1}^W> )_W``). Frame-free; the back-projection ``c * (w0 (x) ... (x) w_{d-1})``
    is rank-1, whose natural representation is a **canonical (CP) decomposition** (``apply`` consumes one vector per
    mode; its adjoint emits one scaled vector per mode). This is distinct from the *corewise* transpose (gradient w.r.t.
    a base point's cores) and the *tangent* transpose (Riemannian gradient) -- see ``docs/transposes.md`` for the full
    taxonomy. ``c`` is an element of ``Y`` (``ℝ`` per sample), paired with ``apply``'s output:
    ``<J^T c, T> = <c, apply(T, ww)>``, with no metric (for a weighted fit's, pass
    ``batch.data_metric(r)`` or ``apply_data_metric``).

    - ``sum_over_samples=False`` (primary): ``W`` is a passthrough stacking axis -- a ``W (+ C)`` stack
      of rank-1 CP tensors (CP rank ``R=1``).
    - ``sum_over_samples=True``: ``W`` becomes the CP **rank** -- one rank-``|W|`` CP tensor
      ``sum_W c_W * (w0^W (x) ...)`` (the ambient ``J^T c``). Cheap as CP (``O(d |W| N)``, the shared
      rank index stays implicit); the ``|W|^2`` cost of a *dense* Tucker tensor train is incurred only
      if you convert with ``t3_conversions.t3_from_canonical``.

    Returns the CP ``factors`` (``c`` folded into the first), in the layout
    ``t3_conversions.t3_from_canonical`` consumes.

    Raises
    ------
    TypeError
        If ``ww`` is not a tuple or a list of arrays, one per mode (one packed array: use
        :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`).
    '''
    s = match_types(t3_apply_ambient_transpose, locals(), notes=packing._notes('ragged', None, jets=False, ww=ww))
    jets._require_modes(s['d'], 't3_apply_ambient_transpose', 'ww')
    use_jax = tree_contains_jax((c, ww))
    xnp, _, _ = get_backend(False, use_jax)
    c = xnp.asarray(c)
    W, C = s['W'], s['C']
    nC = len(C)

    if sum_over_samples:
        # canonical rank |W|, stack C: w_i flattened over W into the rank axis, broadcast over C;
        # c folded into F_0 as  F_0[C, s, n] = c_flat[s, C] * w0_flat[s, n].
        m = int(np.prod(W, dtype=int))                       # |W|
        c_flat = xnp.moveaxis(c.reshape((m,) + C), 0, nC)    # (m,) + C  ->  C + (m,)
        factors = []
        for i, w in enumerate(ww):
            w_flat = w.reshape((1,) * nC + (m, w.shape[-1]))  # broadcastable to C + (m, Ni)
            if i == 0:
                factors.append(c_flat[..., None] * w_flat)               # C + (m, N0)
            else:
                factors.append(w_flat * xnp.ones(C + (1, 1), dtype=w.dtype))            # materialize C + (m, Ni)
    else:
        # canonical rank 1, stack W + C: c folded into F_0 as  F_0[W, C, 0, n] = c[W, C] * w0[W, n].
        c_exp = c.reshape(W + C + (1, 1))                    # W + C + (1, 1)
        factors = []
        for i, w in enumerate(ww):
            w_exp = w.reshape(W + (1,) * nC + (1, w.shape[-1]))  # broadcastable to W + C + (1, Ni)
            if i == 0:
                factors.append(c_exp * w_exp)                            # W + C + (1, N0)
            else:
                factors.append(w_exp * xnp.ones(C + (1, 1), dtype=w.dtype))             # materialize W + C + (1, Ni)

    return tuple(factors)


def tv_apply(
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
        ww: Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='Jp', space='P', shape='F+W+K+C+[(rL[0],)]+[(rR[d],)]')]:
    '''The apply of a tangent vector: ``J p``, the derivative along the direction ``coordinates`` at ``frame``.

    One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` wanting ``Jp``.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    See Also
    --------
    t3toolbox.backend.sampling.utv_sampling.utv_apply : the uniform layer's twin (a uniform point given here is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                    # a frame, and a direction at it
    >>> ww = [np.random.randn(3, n) for n in (4, 5, 6)]                          # W = (3,)
    >>> Jp = apply.tv_apply(frame, coordinates, ww)
    >>> print(Jp.shape)
    (3,)
    '''
    match_types(tv_apply, locals(), given={'F': packing._box(order, 'tv_apply')},
                notes=packing._notes('ragged', 'utv_sampling.utv_apply', frame=frame, coordinates=coordinates, ww=ww))
    (Jp,) = sampling_variables.sampling_variables('apply', frame, ww, ('Jp',), order=order, coordinates=coordinates,
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


def tv_apply_transpose(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        ww:  Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
        c:   Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(rL[0],)]+[(rR[d],)]')],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[
        Tuple[NDArray, ...], Spec(name='V', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(nU[i], N[i])')
    ],
    Annotated[
        Tuple[NDArray, ...],
        Spec(name='H', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(rL[i], nD[i], rR[i+1])')
    ],
]:
    '''The transpose of :py:func:`tv_apply`: ``J^T`` applied to ``c``, a tangent's blocks at ``frame``.

    ``c`` is an element of ``Y`` (``P*`` per sample; a stack ``K`` of them allowed), paired with ``z`` slot by slot. It
    carries no metric, and none is applied here: for the gradient of a weighted least-squares fit pass
    ``batch.data_metric(r)`` (or ``apply_data_metric``), which is ``r`` itself with no weight and
    no scale. One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` wanting ``JtJp`` with
    the flip of ``c`` (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as its seed,
    ``JtJp_seed``. The blocks are summed over the samples by default. For repeated calls at one frame (inside an
    iterative solver), call :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with
    ``held=``: the frame's sweeps are then computed once.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    See Also
    --------
    t3toolbox.backend.sampling.utv_sampling.utv_apply_transpose : the uniform layer's twin (a uniform point given here is
        refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                    # a frame, and a direction at it
    >>> ww = [np.random.randn(3, n) for n in (4, 5, 6)]                          # W = (3,)
    >>> Jp = apply.tv_apply(frame, coordinates, ww)
    >>> c = jets.apply_data_metric((), Jp, None, None)                  # Y* -> Y: with no weight, Jp itself
    >>> V, H = apply.tv_apply_transpose(frame, ww, c)
    >>> pair = lambda a, b: sum(float(np.sum(u * v)) for u, v in zip(a[0] + a[1], tuple(b[0]) + tuple(b[1])))
    >>> print(bool(np.isclose(pair((V, H), coordinates), float(np.sum(Jp * Jp)))))      # <p, J^T J p> = |J p|^2
    True
    '''
    match_types(tv_apply_transpose, locals(), given={'F': packing._box(order, 'tv_apply_transpose')},
                notes=packing._notes('ragged', 'utv_sampling.utv_apply_transpose', frame=frame, ww=ww))
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', frame, ww, ('JtJp',), order=order, held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       incoming_left=incoming_left, incoming_right=incoming_right,
                                                       compiled=compiled)
    return blocks


def t3_apply_corewise_tangent(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', space='X', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ww: Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
        core_directions: Tuple[
            Annotated[Sequence[NDArray], Spec(name='dB', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='dG', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
        ],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | W+C+(r[0],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | W+C+(r[d],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J x_dot', space='P', shape='F+W+K+C+[(r[0],)]+[(r[d],)]')]:
    '''The corewise forward derivative: ``J x_dot``, the derivative of ``z(x)`` (:py:func:`t3_apply`) along
    ``core_directions = (B_dot, G_dot)``, of the type of ``z`` with the stack of directions ``K`` after ``W``.

    The trio at a point: this is the tangent, :py:func:`t3_apply_corewise_transpose` its transpose and
    :py:func:`t3_apply_corewise_hessian` the Hessian. Per sample, with no sum over the samples (no
    ``sum_over_samples``). One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` on the
    corewise point ``x`` wanting ``Jp`` with ``core_directions`` (its raw route), each sweep once; the substitution
    ``tv_apply(t3_corewise_frame(x), core_directions, ...)`` computes the same at the cost of the frame's sweeps on
    ``(B, G, G, G)``. For repeated calls at one point, call
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with ``held=``: the point's sweeps are then
    computed once.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_apply_corewise_tangent : the uniform layer's twin (a uniform point given here is
        refused).

    Examples
    --------
    ``z`` is homogeneous of degree ``2d`` in the cores, so the derivative along ``x`` itself is ``2d z`` (Euler):

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(3, n) for n in (4, 5, 6)]                          # W = (3,)
    >>> z = apply.t3_apply(x, ww)
    >>> Jx = apply.t3_apply_corewise_tangent(x, ww, x)
    >>> print(Jx.shape)
    (3,)
    >>> print(np.allclose(Jx, 6 * z))                                     # Euler: J x = 2d z
    True
    '''
    match_types(t3_apply_corewise_tangent, locals(),
                given={'F': packing._box(order, 't3_apply_corewise_tangent')},
                notes=packing._notes('ragged', 'ut3_sampling.ut3_apply_corewise_tangent', x=x,
                                     core_directions=core_directions, ww=ww))
    (Jp,) = sampling_variables.sampling_variables('apply', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions,
                                                   incoming_left=incoming_left, incoming_right=incoming_right,
                                                   compiled=compiled)
    return Jp


def t3_apply_corewise_transpose(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', space='X', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ww:  Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
        c:   Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(r[0],)]+[(r[d],)]')],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | W+C+(r[0],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | W+C+(r[d],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[
        Tuple[NDArray, ...], Spec(name='dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])')
    ],
    Annotated[
        Tuple[NDArray, ...],
        Spec(name='dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ],
]:
    '''The corewise transpose: ``J^T`` applied to ``c`` in the cores of the point ``x``, the gradient of
    ``phi_c(x) = <c, z(x)>`` (the pairing of ``Y`` with ``Y*``, slot by slot: no metric).

    ``c`` is an element of ``Y`` (``P*`` per sample; a stack ``K`` of them allowed), paired with ``z`` slot by slot. It
    carries no metric, and none is applied here: for the gradient of a weighted least-squares fit pass
    ``batch.data_metric(r)`` (or ``apply_data_metric``), which is ``r`` itself with no weight and
    no scale. One call of :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` on the corewise point
    ``x`` wanting ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as its seed, ``JtJp_seed``. Summed over
    the samples by default. For repeated calls at one frame (inside an iterative solver), call
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with ``held=``: the frame's sweeps are
    then computed once.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_apply_corewise_transpose : the uniform layer's twin (a uniform point given here
        is refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                    # a frame, and a direction at it
    >>> ww = [np.random.randn(3, n) for n in (4, 5, 6)]                          # W = (3,)
    >>> c = jets.apply_data_metric((), apply.t3_apply(x, ww), None, None)     # z, through the metric: Y
    >>> B, G = apply.t3_apply_corewise_transpose(x, ww, c)
    >>> print([b.shape for b in B], [g.shape for g in G])
    [(2, 4), (3, 5), (2, 6)] [(1, 2, 2), (2, 3, 2), (2, 2, 1)]
    '''
    match_types(t3_apply_corewise_transpose, locals(), given={'F': packing._box(order, 't3_apply_corewise_transpose')},
                notes=packing._notes('ragged', 'ut3_sampling.ut3_apply_corewise_transpose', x=x, ww=ww))
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('JtJp',), order=order, held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       incoming_left=incoming_left, incoming_right=incoming_right,
                                                       compiled=compiled)
    return blocks


def t3_apply_corewise_hessian(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', space='X', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ww:  Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
        c:   Annotated[NDArray, Spec(space='P*', shape='F+W+C+[(r[0],)]+[(r[d],)]')],
        core_directions: Tuple[
            Annotated[Sequence[NDArray], Spec(name='dB', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='dG', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
        ],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | W+C+(r[0],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | W+C+(r[d],)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[
        Tuple[NDArray, ...], Spec(name='dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])')
    ],
    Annotated[
        Tuple[NDArray, ...],
        Spec(name='dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ],
]:
    '''The corewise Hessian: the second derivative of ``phi_c(x) = <c, z(x)>`` in the cores, applied to
    ``core_directions`` (the derivative of :py:func:`t3_apply_corewise_transpose` along them). It is the Hessian of
    ``phi_c``, not of a fit; at ``c = M r`` it is the term the exact Hessian adds to Gauss-Newton.

    ``c`` is an element of ``Y`` (``P*`` per sample), paired with ``z`` slot by slot. It carries no metric, and none is
    applied here: for the curvature term of a weighted least-squares fit (``Kp`` at ``c = M r``), pass
    ``batch.data_metric(r)`` (or ``apply_data_metric``), which is ``r`` itself with no weight and
    no scale. One call of
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` on the corewise point ``x`` wanting ``Kp`` with
    the flip of ``c`` (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as the seed
    ``w_tilde``. Summed over the samples (``sum_over_samples=False``: per sample, ``W`` leading the blocks' stack).
    For repeated calls at one frame (inside an iterative solver), call
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` with ``held=``: the frame's sweeps are
    then computed once.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    See Also
    --------
    t3toolbox.backend.sampling.ut3_sampling.ut3_apply_corewise_hessian : the uniform layer's twin (a uniform point given here is
        refused).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, coordinates = t3_orthogonal_representations(x)                    # a frame, and a direction at it
    >>> ww = [np.random.randn(3, n) for n in (4, 5, 6)]                          # W = (3,)
    >>> c = jets.apply_data_metric((), apply.t3_apply(x, ww), None, None)     # z, through the metric: Y
    >>> KB, KG = apply.t3_apply_corewise_hessian(x, ww, c, x)    # the direction x itself
    >>> print([b.shape for b in KB], [g.shape for g in KG])
    [(2, 4), (3, 5), (2, 6)] [(1, 2, 2), (2, 3, 2), (2, 2, 1)]
    '''
    match_types(t3_apply_corewise_hessian, locals(),
                given={'F': packing._box(order, 't3_apply_corewise_hessian')},
                notes=packing._notes('ragged', 'ut3_sampling.ut3_apply_corewise_hessian', x=x,
                                     core_directions=core_directions, ww=ww))
    held = sampling_variables.HeldVariables(w_tilde=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('Kp',), order=order, held=held,
                                                       core_directions=core_directions,
                                                       sum_over_samples=sum_over_samples,
                                                       incoming_left=incoming_left, incoming_right=incoming_right,
                                                       compiled=compiled)
    return blocks


##########################################
########    Dense ground truth    ########
##########################################

def dense_apply(
        T:   Annotated[NDArray, Spec(space='E', shape='C+(N[0],...,N[d-1])')],
        ww:  Annotated[Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],

        order: Tuple[int, ...] = (),  # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C')]:
    """Apply a dense tensor: contract it with a vector in every mode, one number per sample.

    The dense ground truth of ``apply``: ``z`` is the tensor ``T`` contracted with ``ww[j]`` in every mode ``j``.

    **Jets.** With a jet shape ``order = (n_1, ..., n_m)`` the inputs are input jets in ``m`` variables, as for
    :py:func:`~t3toolbox.backend.sampling.probing.dense_probe`: ``ww[j]`` has ``m`` leading jet axes of sizes of its own,
    its slot at the multi-index ``k`` the Taylor coefficient of ``s_1^k_1 ... s_m^k_m`` of the input ``w_j(s)``.
    ``z`` is the polynomial ``T`` contracted with every ``w_j(s)``, by its Taylor coefficients (**not**
    derivatives) on the box ``F = (n_1 + 1, ..., n_m + 1)``, on ``m`` leading jet axes; input slots beyond the box
    are never read. Exact: sums of contractions, one mode at a time. The entries of a tensor along a curve that
    starts at a grid point are this, at the one-hot vectors of
    :py:func:`~t3toolbox.backend.sampling.jets.index_to_one_hot`.

    In the shape comments ``F`` is the full jet sizes, ``F_in_i`` the jet sizes of the input ``ww[i]``; the
    argument ``T`` is the tensor.

    Parameters
    ----------
    T: NDArray
        The tensor to be applied. shape=C+(N0,...,N(d-1)); ``d`` is the number of vectors.
    ww: Sequence[NDArray]
        The input jets. len=d, elm_shape=F_in_i+W+(Ni,); with ``order = ()``, W+(Ni,).
    order: Tuple[int, ...]
        The jet shape: the maximum order in each jet variable. ``()`` (the default) for no jets.

    Returns
    -------
    NDArray
        The applies ``z``. shape=F+W+C

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers (an integer is not a jet shape), or ``ww`` is not a tuple or a list (one
        packed array: use :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`).
    ValueError
        If an entry of ``order`` is negative, or an input does not have the jet axes of the jet shape (each of
        at least one slot), the sample stack of ``ww[0]`` or the length of its mode.

    See Also
    --------
    t3toolbox.backend.sampling.probing.dense_probe
    t3toolbox.backend.sampling.entries.dense_entries
    t3toolbox.backend.sampling.jets.affine_jet

    Examples
    --------

    Apply to a stack of vectors; value-match against a hand-written einsum, and against the probe contracted with
    the vector of its open mode:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as t3a
    >>> import t3toolbox.backend.sampling.probing as t3p
    >>> np.random.seed(0)
    >>> T = np.random.randn(10, 11, 12)
    >>> ww = [np.random.randn(2, 3, N) for N in (10, 11, 12)]      # W=(2,3)
    >>> z = t3a.dense_apply(T, ww)
    >>> print(z.shape)                           # one number per sample: W
    (2, 3)
    >>> print(bool(np.allclose(z, np.einsum('ijk,uvi,uvj,uvk->uv', T, *ww))))
    True
    >>> print(bool(np.allclose(z, np.einsum('uvk,uvk->uv', t3p.dense_probe(T, ww)[2], ww[2]))))
    True

    A stacked tensor: ``W`` outer, ``C`` inner, as for :py:func:`~t3toolbox.backend.sampling.probing.dense_probe`:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as t3a
    >>> np.random.seed(0)
    >>> T = np.random.randn(4, 5, 10, 11, 12)    # C=(4,5) stack on the tensor
    >>> ww = [np.random.randn(2, 3, N) for N in (10, 11, 12)]
    >>> z = t3a.dense_apply(T, ww)
    >>> print(z.shape)                           # W + C
    (2, 3, 4, 5)
    >>> print(bool(np.allclose(z, np.einsum('xyijk,uvi,uvj,uvk->uvxy', T, *ww))))
    True

    Jets in two variables: the inputs ``ww + s_1 pp + s_2 qq``, of jet sizes ``(2, 2)`` (``affine_jet`` with two
    directions), at the jet shape ``(1, 2)``. The coefficient of ``s_1 s_2`` is the sum over the ordered pairs of
    distinct modes, one taking ``pp`` and the other ``qq``; that of ``s_2^2`` the pairs that take ``qq``:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.apply as t3a
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> T = np.random.randn(10, 11, 12)
    >>> ww = [np.random.randn(2, N) for N in (10, 11, 12)]
    >>> pp = [np.random.randn(2, N) for N in (10, 11, 12)]
    >>> qq = [np.random.randn(2, N) for N in (10, 11, 12)]
    >>> z = t3a.dense_apply(T, affine_jet(ww, pp, qq), order=(1, 2))
    >>> print(z.shape)                           # F=(2, 3) outermost, then W=(2,)
    (2, 3, 2)
    >>> print(bool(np.allclose(z[0, 0], t3a.dense_apply(T, ww))))                # slot (0, 0) is the plain apply
    True
    >>> with_ = lambda a, b, c: np.einsum('ijk,wi,wj,wk->w', T, a, b, c)
    >>> (w0, w1, w2), (p0, p1, p2), (q0, q1, q2) = ww, pp, qq
    >>> s1s2 = (with_(p0, q1, w2) + with_(q0, p1, w2) + with_(p0, w1, q2) + with_(q0, w1, p2)
    ...         + with_(w0, p1, q2) + with_(w0, q1, p2))
    >>> print(bool(np.allclose(z[1, 1], s1s2)))
    True
    >>> print(bool(np.allclose(z[0, 2], with_(q0, q1, w2) + with_(q0, w1, q2) + with_(w0, q1, q2))))
    True
    """
    s = match_types(dense_apply, locals(), given={'F': packing._box(order, 'dense_apply')},
                    notes=packing._notes('ragged', None, ww=ww))
    jets._require_modes(s['d'], 'dense_apply', 'ww')
    packing._require_jet_slots(s['F_in'], 'ww', 'dense_apply')
    return probing._dense_jet(T, ww, s['F'], s['W'], len(s['C']), None)

