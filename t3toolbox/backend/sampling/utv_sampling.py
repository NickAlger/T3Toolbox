# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform tangent sampling (UT3Tangent probe / apply / entries).

The uniform mirror of the ragged ``T3Tangent`` sampling frontend. The functions ``utv_{probe,apply,entries}`` and
their transposes take the ragged ``tv_*`` signatures, with every per-mode argument packed (the input jets one array
``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array ``(d,)+F+W+[K]+C+(N,)``),
and are one call of the engine (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`) on the frame's
six elements: the engine masks the frame, **the coordinates, with the frame's masks** (the
coordinates' own masks are not read; a uniform tangent's coordinate masks are the frame's gauge masks), the
sample, and every output. A ragged frame is refused, naming the ragged twin; ``utv_probe`` returns the packed
form. **A packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no
error and read wrongly; check the ragged data first (:py:mod:`~t3toolbox.backend.sampling.packing`'s checkers), or use the
frontend's ``PackedVectors``, which carries them and is checked.

These are the bare Jacobian ``𝒥`` (no gauge projector ``Π``) and its transpose ``𝒥ᵀ``. The transposes attach the
result tangent's coordinate masks (the frame's gauge masks over the new tangent stack) and **re-mask their
output** with them (the real block is unchanged bit for bit).

Every function here that calls the engine takes ``left_boundary=`` and ``right_boundary=``, the environment's data at
the two end bonds of the chain (:doc:`/boundary_legs`, "Sampling"): ``'ones'`` (the default), a vector of the leg's
size (one for all, one per base point ``C + (r,)``, or one per sample ``W + C + (r,)``), or ``None``, the leg open.
In the shapes, ``[(r0,)]`` and ``[(rd,)]`` are the open legs, present only where that leg is open: the left one before
a value's own axes, the right one after. A transpose's ``c`` carries them, and its blocks contract them.
"""
import typing as typ

import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
from t3toolbox.backend.base.common import *

__all__ = [
    'utv_probe',
    'utv_apply',
    'utv_entries',
    'utv_probe_transpose',
    'utv_apply_transpose',
    'utv_entries_transpose',
]


def utv_probe(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        coordinates:       typ.Tuple,                    # X, uniform coordinates .data: (V, H) read, the frame's masks
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # Jp: P⊗V_i*, packed (d,)+F+W+K+C+[(r0,)]+(N,)+[(rd,)]
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.probing.tv_probe` (the bare ``J``, no gauge projector): one
    call of the engine on the frame wanting ``Jp``. Only ``coordinates[:2]`` is read, masked by the FRAME's masks (a
    uniform tangent's coordinate masks are derived from its frame's; their own are not read). ``ww`` is packed, and
    so is the result."""
    sampling_variables._require_layout(frame, 'uniform', 'utv_probe', 'probing.tv_probe')
    (Jp,) = sampling_variables.sampling_variables('probe', frame, ww, ('Jp',), order=order,
                                                   coordinates=tuple(coordinates[:2]),
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def utv_apply(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        coordinates:       typ.Tuple,                    # X, uniform coordinates .data: (V, H) read, the frame's masks
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # Jp: P, shape=F+W+K+C+[(r0,)]+[(rd,)]
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.apply.tv_apply` (the bare ``J``, no gauge projector): one
    call of the engine on the frame wanting ``Jp``. Only ``coordinates[:2]`` is read, masked by the FRAME's masks (a
    uniform tangent's coordinate masks are derived from its frame's; their own are not read)."""
    sampling_variables._require_layout(frame, 'uniform', 'utv_apply', 'apply.tv_apply')
    (Jp,) = sampling_variables.sampling_variables('apply', frame, ww, ('Jp',), order=order,
                                                   coordinates=tuple(coordinates[:2]),
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def utv_entries(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        coordinates:       typ.Tuple,                    # X, uniform coordinates .data: (V, H) read, the frame's masks
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # Jp: ℝ, shape=W+K+C+[(r0,)]+[(rd,)]
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.entries.tv_entries` (the bare ``J``, no gauge projector):
    one call of the engine on the frame wanting ``Jp``. Only ``coordinates[:2]`` is read, masked by the FRAME's masks
    (a uniform tangent's coordinate masks are derived from its frame's; their own are not read)."""
    sampling_variables._require_layout(frame, 'uniform', 'utv_entries', 'entries.tv_entries')
    (Jp,) = sampling_variables.sampling_variables('entries', frame, index, ('Jp',),
                                                   coordinates=tuple(coordinates[:2]),
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


# ----------------------------------------------------------------- the transpose 𝒥ᵀ (probe, apply, entries)
def _gauge_masks_over_Knew(
        frame_data,      # UT3Frame .data
        out_supercore,   # a transpose-output coordinate supercore (d,)+K_new+C+(...), pins the stack
):  # -> the 4 coordinate rank masks, each (d,)+K_new+C+(size,)
    """The result tangent's coordinate masks: the frame's gauge-shifted coordinate masks
    ``(down, up, frame_left[:-1], frame_right[1:])`` broadcast (constant) over the new tangent stack
    ``K_new`` -- the leading stack of the transpose output minus the frame stack ``C``. ``sum_over_samples``
    determines ``K_new`` (``W+K`` kept / ``K`` summed); we read it off the output supercore rather than
    re-deriving it. Masks are host numpy (static aux), so this stays on ``np``."""
    return ufv_masking.ufv_coordinate_masks_over_stack(frame_data[5], frame_data[0].shape[1:-2],
                                                      out_supercore.shape[1:-2])


def _remasked_transpose_output(
        frame_data,   # UT3Frame .data
        V_tilde,      # bare transpose-output tucker coordinate supercore, (d,)+K_new+C+(nU, N)
        H_tilde,      # bare transpose-output tt coordinate supercore,    (d,)+K_new+C+(rL, nD, rR)
):  # -> uniform coordinates .data: (V_tilde, H_tilde, shape, masks)
    """Attach the result tangent's coordinate masks (:py:func:`_gauge_masks_over_Knew`) AND re-mask the
    supercores with them. One multiply by a host
    mask: the real block is unchanged bit for bit, and under jit the masks are folded constants."""
    masks = _gauge_masks_over_Knew(frame_data, V_tilde)
    V_tilde, H_tilde = ufv_masking.ufv_apply_coordinates_masks((V_tilde, H_tilde, frame_data[4], masks))
    return (V_tilde, H_tilde, frame_data[4], masks)


def utv_probe_transpose(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+[K]+C+[(r0,)]+(N,)+[(rd,)]
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
):  # -> X*: uniform coordinates .data (V_tilde, H_tilde, shape, masks); stack K_new + C
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.probing.tv_probe_transpose` (the bare ``J^T``, no gauge
    projector; ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.probe_flip_jet_axes`) held as its seed, ``JtJp_seed`` (``ww`` and
    ``c`` packed), then the result coordinate masks attached, the frame's gauge masks broadcast over the new
    tangent stack ``K_new`` (``W+K`` if ``sum_over_samples=False``, else ``K``), and the output re-masked with them."""
    sampling_variables._require_layout(frame, 'uniform', 'utv_probe_transpose', 'probing.tv_probe_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 1))
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('probe', frame, ww, ('JtJp',), order=order, held=held,
                                                                   sum_over_samples=sum_over_samples,
                                                                   left_boundary=left_boundary,
                                                                   right_boundary=right_boundary)
    return _remasked_transpose_output(frame, V_tilde, H_tilde)


def utv_apply_transpose(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*, shape=F+W+[K]+C+[(r0,)]+[(rd,)]
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
):  # -> X*: uniform coordinates .data (V_tilde, H_tilde, shape, masks); stack K_new + C
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.apply.tv_apply_transpose` (the bare ``J^T``, no gauge projector;
    ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as its seed, ``JtJp_seed``, then the
    result coordinate masks attached, the frame's gauge masks broadcast over the new tangent stack ``K_new`` (``W+K`` if
    ``sum_over_samples=False``, else ``K``), and the output re-masked with them."""
    sampling_variables._require_layout(frame, 'uniform', 'utv_apply_transpose', 'apply.tv_apply_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 0))
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('apply', frame, ww, ('JtJp',), order=order, held=held,
                                                                   sum_over_samples=sum_over_samples,
                                                                   left_boundary=left_boundary,
                                                                   right_boundary=right_boundary)
    return _remasked_transpose_output(frame, V_tilde, H_tilde)


def utv_entries_transpose(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)
        c:                 NDArray,                      # ℝ, shape=W+[K]+C+[(r0,)]+[(rd,)]
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
):  # -> X*: uniform coordinates .data (V_tilde, H_tilde, shape, masks); stack K_new + C
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.entries.tv_entries_transpose` (the bare ``J^T``, no gauge
    projector; ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with ``c`` held as its seed,
    ``JtJp_seed`` (no jet axes: ``c`` is its own flip), then the result coordinate masks attached, the frame's gauge
    masks broadcast over the new tangent stack ``K_new`` (``W+K`` if ``sum_over_samples=False``, else ``K``), and the
    output re-masked with them."""
    sampling_variables._require_layout(frame, 'uniform', 'utv_entries_transpose', 'entries.tv_entries_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=c)     # no jet axes: c is its own flip
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('entries', frame, index, ('JtJp',), held=held,
                                                                   sum_over_samples=sum_over_samples,
                                                                   left_boundary=left_boundary,
                                                                   right_boundary=right_boundary)
    return _remasked_transpose_output(frame, V_tilde, H_tilde)

