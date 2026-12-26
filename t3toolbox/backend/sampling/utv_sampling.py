# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform tangent sampling (UT3Tangent probe / apply / entries).

The uniform mirror of the ragged ``T3Tangent`` sampling frontend. The functions ``utv_{probe,apply,entries}`` and
their transposes take the ragged ``tv_*`` signatures, with every per-mode argument packed (the input jets one array
``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array ``(d,)+F+W+[K]+C+(N,)``),
and are one call of the engine (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`) on the frame's
four supercores, ``frame = (down, up, left, right)``, and the bare coordinates ``(V, H)``. A ragged frame is refused, naming the ragged twin;
``utv_probe`` returns the packed form.

**Every slot is real**, as in :py:mod:`~t3toolbox.backend.sampling.ut3_sampling`. For a frame with masks, ``f = (down, up, left, right, shape, masks)``,
give ``ufv_masking.ufv_apply_frame_masks(f)``, and mask the coordinates and what a transpose returns with
:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_apply_coordinates_masks`, by the frame's masks over the stack ``K``
(:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks_over_stack`). A negative entries index is first brought into range by the
mode sizes (:py:func:`~t3toolbox.backend.sampling.sampling_variables.uniform_index`).

**A packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no
error and read wrongly; check the ragged data first (:py:mod:`~t3toolbox.backend.sampling.packing`'s checkers), or use the
frontend's ``PackedVectors``, which carries them and is checked.

These are the bare Jacobian ``𝒥`` (no gauge projector ``Π``) and its transpose ``𝒥ᵀ``. The transposes return bare
``(V, H)`` at the frame.

Every function here that calls the engine takes ``incoming_left=`` and ``incoming_right=``, what the rest of
the network contributes at the two end bonds of the chain (:doc:`/boundary_legs`, "Sampling"): ``'ones'`` (the default); a
vector of the leg's size, one for all or one per sample ``W + C + (r,)``; a :py:class:`~t3toolbox.backend.sampling.sampling_variables.BoundaryMessage`,
what a neighbouring piece sends; or ``'open'``, the leg open.
In the shapes, ``[(r0,)]`` and ``[(rd,)]`` are the open legs, present only where that leg is open: the left one before
a value's own axes, the right one after. A transpose's ``c`` carries them, and its blocks contract them.
"""
from typing import Annotated, Literal, Tuple, Union

import numpy as np

import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

__all__ = [
    'utv_probe',
    'utv_apply',
    'utv_entries',
    'utv_probe_transpose',
    'utv_apply_transpose',
    'utv_entries_transpose',
]


def _every_slot_real(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
    Annotated[Tuple[int, ...], Spec(name='shape',         len='d')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)')],
        ],
        Spec(name='masks')
    ],
]:  # the frame as the engine takes it: shape = (N, ..., N), every mask True
    D, U, L, R = frame
    d, C, (nD, N), (rL, nU, rR) = D.shape[0], D.shape[1:-2], D.shape[-2:], U.shape[-3:]
    ones = lambda sites, size: np.ones((sites,) + C + (size,), dtype=bool)
    return D, U, L, R, (N,) * d, (ones(d, nD), ones(d, nU), ones(d + 1, rL), ones(d + 1, rR))


def utv_probe(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        ww: Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    NDArray, Spec(name='Jp', space='P⊗V_i*', shape='(d,)+F+W+K+C+[(rL,) if left_open]+(N,)+[(rR,) if right_open]')
]:  # packed
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.probing.tv_probe` (the bare ``J``, no gauge projector): one
    call of the engine on the frame wanting ``Jp``.
    ``ww`` is packed, and so is the result.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(utv_probe, locals(),
                given={'F': packing._box(order, 'utv_probe')},
                notes=packing._notes('uniform', 'probing.tv_probe', order=order, frame=frame, coordinates=coordinates,
                                     ww=ww))
    (Jp,) = sampling_variables.sampling_variables('probe', _every_slot_real(frame), ww, ('Jp',), order=order,
                                                  coordinates=tuple(coordinates),
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


def utv_apply(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        ww: Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='Jp', space='P', shape='F+W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.apply.tv_apply` (the bare ``J``, no gauge projector): one
    call of the engine on the frame wanting ``Jp``.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(utv_apply, locals(),
                given={'F': packing._box(order, 'utv_apply')},
                notes=packing._notes('uniform', 'apply.tv_apply', order=order, frame=frame, coordinates=coordinates,
                                     ww=ww))
    (Jp,) = sampling_variables.sampling_variables('apply', _every_slot_real(frame), ww, ('Jp',), order=order,
                                                  coordinates=tuple(coordinates),
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


def utv_entries(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # packed

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='Jp', space='Y*', shape='W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.entries.tv_entries` (the bare ``J``, no gauge projector):
    one call of the engine on the frame wanting ``Jp``.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(utv_entries, locals(),
                notes=packing._notes('uniform', 'entries.tv_entries', frame=frame, coordinates=coordinates,
                                     index=index))
    (Jp,) = sampling_variables.sampling_variables('entries', _every_slot_real(frame), index, ('Jp',),
                                                  coordinates=tuple(coordinates),
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


# ----------------------------------------------------------------- the transpose 𝒥ᵀ (probe, apply, entries)
def utv_probe_transpose(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        ww:  Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        c:   Annotated[NDArray, Spec(space='P*⊗V_i', shape='(d,)+F+W+K+C+[(rL,) if left_open]+(N,)+[(rR,) if right_open]')],  # packed

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)')],
    Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.probing.tv_probe_transpose` (the bare ``J^T``, no gauge
    projector; ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.probe_flip_jet_axes`) held as its seed, ``JtJp_seed`` (``ww`` and
    ``c`` packed).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(utv_probe_transpose, locals(), given={'F': packing._box(order, 'utv_probe_transpose')},
                notes=packing._notes('uniform', 'probing.tv_probe_transpose', order=order, frame=frame, ww=ww, c=c))
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 1))
    (blocks,) = sampling_variables.sampling_variables('probe', _every_slot_real(frame), ww, ('JtJp',), order=order,
                                                      held=held, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


def utv_apply_transpose(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        ww:  Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        c:   Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)')],
    Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.apply.tv_apply_transpose` (the bare ``J^T``, no gauge projector;
    ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as its seed, ``JtJp_seed``.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(utv_apply_transpose, locals(), given={'F': packing._box(order, 'utv_apply_transpose')},
                notes=packing._notes('uniform', 'apply.tv_apply_transpose', c_per_mode=False, order=order, frame=frame,
                                     ww=ww, c=c))
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', _every_slot_real(frame), ww, ('JtJp',), order=order,
                                                      held=held, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


def utv_entries_transpose(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        index:  Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # packed
        c:      Annotated[NDArray, Spec(space='Y',       shape='W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')],

        sum_over_samples: bool = True,  # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)')],
    Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.entries.tv_entries_transpose` (the bare ``J^T``, no gauge
    projector; ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with ``c`` held as its seed,
    ``JtJp_seed`` (no jet axes: ``c`` is its own flip).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(utv_entries_transpose, locals(),
                notes=packing._notes('uniform', 'entries.tv_entries_transpose', c_per_mode=False, frame=frame,
                                     index=index, c=c))
    held = sampling_variables.HeldVariables(JtJp_seed=c)     # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', _every_slot_real(frame), index, ('JtJp',), held=held,
                                                      sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks

