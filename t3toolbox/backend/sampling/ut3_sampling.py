# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform plain-layer sampling: probe/apply/entries on ut3 data, their corewise derivative, transpose and
Hessian, and the full sum.

Grouped by OBJECT type, deliberately asymmetric with the ragged by-sampling-type modules
(``docs/naming_conventions.md``). The twins of the ragged sampling functions (``ut3_probe``, ``ut3_apply``,
``ut3_entries`` and their ``*_corewise_tangent``, ``*_corewise_transpose``, ``*_corewise_hessian``) take the
ragged functions' signatures, with ``cores = (tucker_supercore, tt_supercore)`` and every per-mode argument packed: the input
jets one array ``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array
``(d,)+F+W+[K]+C+(N,)``, ``N`` the width of the Tucker supercore. Each is one call of the engine
(:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`) and returns the packed form: a probe result is
one array. Each parses its arguments: a ragged point is refused, naming the ragged twin; a ragged per-mode argument,
naming the packer. The workflow of a backend user: check the ragged data
(:py:mod:`~t3toolbox.backend.sampling.packing`'s checkers), pack once (:py:func:`~t3toolbox.backend.sampling.packing.pack_vectors`,
:py:func:`~t3toolbox.backend.sampling.packing.pack_index`), sample here, unpack a probe result with
:py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors` and the mode sizes.

**Every slot is real.** These are functions of the chain, whose mode sizes are ``(N, ..., N)``; they take no masks. For a uniform T3 with masks,
``x = (tucker_supercore, tt_supercore, shape, masks)``:

- give ``cores = ut3_masking.ut3_apply_masks(x)``, and mask ``core_directions`` in the same way, ``ut3_apply_masks((dB, dG, shape, masks))``. What the
  sample and a boundary vector hold at slots that are not real then meets zeros, and ``'ones'`` closes the real slots of a leg;
- mask what is shaped like the cores, the transposes and Hessians: at a slot that is not real they are not zero, since the function depends on the
  cores there;
- an entries index is read by ``N``: one with negative coordinates is first given to
  :py:func:`~t3toolbox.backend.sampling.sampling_variables.uniform_index` with ``shape``, which also checks its range.

**A packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no error and
read wrongly (its slots beyond a mode's size meet zeros, a missing one is read as zero). Keep that precondition:
check the ragged data first (:py:mod:`~t3toolbox.backend.sampling.packing`'s checkers, against
``shape``), or use the frontend's ``PackedVectors``, which carries them and is checked.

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
    'ut3_entries',
    'ut3_apply',
    'ut3_probe',
    'ut3_full_sum',
    'ut3_apply_corewise_tangent',
    'ut3_apply_corewise_transpose',
    'ut3_entries_corewise_tangent',
    'ut3_entries_corewise_transpose',
    'ut3_probe_corewise_tangent',
    'ut3_probe_corewise_transpose',
    'ut3_probe_corewise_hessian',
    'ut3_apply_corewise_hessian',
    'ut3_entries_corewise_hessian',
]


def _every_slot_real(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    Annotated[Tuple[int, ...], Spec(name='shape',    len='d')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)')],
        ],
        Spec(name='masks')
    ],
]:  # the point as the engine takes it: shape = (N, ..., N), every mask True
    B, G = cores
    d, C, (n, N), r = B.shape[0], B.shape[1:-2], B.shape[-2:], G.shape[-1]
    return B, G, (N,) * d, (np.ones((d,) + C + (n,), dtype=bool), np.ones((d + 1,) + C + (r,), dtype=bool))


def ut3_entries(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # packed

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """Entries of a uniform Tucker tensor train at ``index``: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.entries.t3_entries`, one call of the engine on ``cores`` wanting ``z``. ``index`` is one
    integer array ``(d,) + W`` (numpy's multi-index packed: :py:func:`~t3toolbox.backend.sampling.packing.pack_index`), read by
    the width ``N``: for real mode sizes below it, :py:func:`~t3toolbox.backend.sampling.sampling_variables.uniform_index` first.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_entries, locals(), notes=packing._notes('uniform', 'entries.t3_entries', cores=cores, index=index))
    (z,) = sampling_variables.sampling_variables('entries', _every_slot_real(cores), index, ('z',),
                                                 incoming_left=incoming_left, incoming_right=incoming_right,
                                                 compiled=compiled)
    return z


def ut3_apply(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww: Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """Contract a uniform Tucker tensor train with the input jets in all modes: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.apply.t3_apply`, one call of the engine on ``cores`` wanting ``z`` (``ww`` packed; one
    array per sample comes out).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_apply, locals(), given={'F': packing._box(order, 'ut3_apply')},
                notes=packing._notes('uniform', 'apply.t3_apply', order=order, cores=cores, ww=ww))
    (z,) = sampling_variables.sampling_variables('apply', _every_slot_real(cores), ww, ('z',), order=order,
                                                 incoming_left=incoming_left, incoming_right=incoming_right,
                                                 compiled=compiled)
    return z


def ut3_probe(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww: Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P⊗V_i*', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)+[(r,) if right_open]')]:  # packed
    """Probe a uniform Tucker tensor train (all modes but one contracted, for each mode in turn): the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.probing.t3_probe`, one call of the engine on ``cores`` wanting ``z``. ``ww`` is packed,
    and so is the result: :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors` with
    the mode sizes gives the ragged twin's ``d`` arrays. With an open right leg the mode axis is not the last: move the leg
    first, ``np.moveaxis(z, -1, 1)``.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_probe, locals(), given={'F': packing._box(order, 'ut3_probe')},
                notes=packing._notes('uniform', 'probing.t3_probe', order=order, cores=cores, ww=ww))
    (z,) = sampling_variables.sampling_variables('probe', _every_slot_real(cores), ww, ('z',), order=order,
                                                 incoming_left=incoming_left, incoming_right=incoming_right,
                                                 compiled=compiled)
    return z


def ut3_full_sum(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:
    """Sum the represented dense tensor over all physical modes: ``apply`` with all-ones vectors."""
    match_types(ut3_full_sum, locals(), notes=packing._notes('uniform', 't3_operations.t3_sum', cores=cores))
    xnp, _, _ = get_backend(True, tree_contains_jax(cores))
    d, N = cores[0].shape[0], cores[0].shape[-1]
    (z,) = sampling_variables.sampling_variables('apply', _every_slot_real(cores), xnp.ones((d, N)), ('z',))
    return z


# ----------------------------------------------------------------- corewise (non-manifold) tangents and transposes
# The forward derivative of a sampling op along raw directions in the point's own supercores, and its gradient
# w.r.t. them (for a uniform core-wise optimizer: Adam, L-BFGS). The transposes return the RAW gradient
# supercores (dB, dG) -- the uniform mirror of the ragged TuckerTensorTrain.*_corewise_transpose raw-tuple
# return.


def ut3_apply_corewise_tangent(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww: Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)')],
        ],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J x_dot', space='P', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The corewise forward derivative on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.apply.t3_apply_corewise_tangent`, ``J x_dot`` along ``core_directions``. One call
    of the engine on ``cores`` wanting ``Jp`` (its raw route).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_apply_corewise_tangent, locals(),
                given={'F': packing._box(order, 'ut3_apply_corewise_tangent')},
                notes=packing._notes('uniform', 'apply.t3_apply_corewise_tangent', order=order, cores=cores,
                                     core_directions=core_directions, ww=ww))
    (Jp,) = sampling_variables.sampling_variables('apply', _every_slot_real(cores), ww, ('Jp',), order=order,
                                                  core_directions=core_directions,
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


def ut3_apply_corewise_transpose(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww:  Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        c:   Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)')],
]:
    """The corewise transpose on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.apply.t3_apply_corewise_transpose`, the gradient of ``<c, z(x)>`` in the cores (``c``
    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as its seed, ``JtJp_seed``.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_apply_corewise_transpose, locals(),
                given={'F': packing._box(order, 'ut3_apply_corewise_transpose')},
                notes=packing._notes('uniform', 'apply.t3_apply_corewise_transpose', c_per_mode=False, order=order, cores=cores,
                                     ww=ww, c=c))
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', _every_slot_real(cores), ww, ('JtJp',), order=order,
                                                      held=held, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


def ut3_entries_corewise_tangent(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # packed
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)')],
        ],

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J x_dot', space='Y*', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The corewise forward derivative on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.entries.t3_entries_corewise_tangent`, ``J x_dot`` along ``core_directions``. One
    call of the engine on ``cores`` wanting ``Jp`` (its raw route).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_entries_corewise_tangent, locals(),
                notes=packing._notes('uniform', 'entries.t3_entries_corewise_tangent', cores=cores,
                                     core_directions=core_directions, index=index))
    (Jp,) = sampling_variables.sampling_variables('entries', _every_slot_real(cores), index, ('Jp',),
                                                  core_directions=core_directions,
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


def ut3_entries_corewise_transpose(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        index:  Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # packed
        c:      Annotated[NDArray, Spec(space='Y',       shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')],

        sum_over_samples: bool = True,  # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)')],
]:
    """The corewise transpose on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.entries.t3_entries_corewise_transpose`, the gradient of ``<c, z(x)>`` in the cores
    (``c`` an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with ``c`` held as its seed,
    ``JtJp_seed`` (no jet axes: ``c`` is its own flip).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_entries_corewise_transpose, locals(),
                notes=packing._notes('uniform', 'entries.t3_entries_corewise_transpose', c_per_mode=False, cores=cores,
                                     index=index, c=c))
    held = sampling_variables.HeldVariables(JtJp_seed=c)     # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', _every_slot_real(cores), index, ('JtJp',), held=held,
                                                      sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


def ut3_probe_corewise_tangent(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww: Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)')],
        ],

        order: Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    NDArray, Spec(name='J x_dot', space='P⊗V_i*', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)+[(r,) if right_open]')
]:  # packed
    """The corewise forward derivative on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.probing.t3_probe_corewise_tangent`, ``J x_dot`` along ``core_directions``. One call
    of the engine on ``cores`` wanting ``Jp`` (its raw route).
    Packed in, packed out, as :py:func:`ut3_probe`.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_probe_corewise_tangent, locals(),
                given={'F': packing._box(order, 'ut3_probe_corewise_tangent')},
                notes=packing._notes('uniform', 'probing.t3_probe_corewise_tangent', order=order, cores=cores,
                                     core_directions=core_directions, ww=ww))
    (Jp,) = sampling_variables.sampling_variables('probe', _every_slot_real(cores), ww, ('Jp',), order=order,
                                                  core_directions=core_directions,
                                                  incoming_left=incoming_left, incoming_right=incoming_right,
                                                  compiled=compiled)
    return Jp


def ut3_probe_corewise_transpose(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww:  Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        c:   Annotated[NDArray, Spec(space='P*⊗V_i', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)+[(r,) if right_open]')],  # packed

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)')],
]:
    """The corewise transpose on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.probing.t3_probe_corewise_transpose`, the gradient of ``<c, z(x)>`` in the cores (``c``
    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.probe_flip_jet_axes`) held as its seed, ``JtJp_seed`` (``ww`` and
    ``c`` packed).

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_probe_corewise_transpose, locals(),
                given={'F': packing._box(order, 'ut3_probe_corewise_transpose')},
                notes=packing._notes('uniform', 'probing.t3_probe_corewise_transpose', order=order, cores=cores, ww=ww, c=c))
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 1))
    (blocks,) = sampling_variables.sampling_variables('probe', _every_slot_real(cores), ww, ('JtJp',), order=order,
                                                      held=held, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


# ----------------------------------------------------------- corewise two-holes: the plain kinds' Hessians
# The derivatives of ut3_*_corewise_transpose along raw core directions, one engine call each (Kp).


def ut3_probe_corewise_hessian(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww:  Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        c:   Annotated[NDArray, Spec(space='P*⊗V_i', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)+[(r,) if right_open]')],  # packed
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)')],
        ],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.probing.t3_probe_corewise_hessian`: the core-coordinate Hessian
    of ``theta -> <c, probe(Phi(theta))>`` applied to ``theta_hat``, on supercores (``c`` an element of ``Y``, with no
    metric, as there; it is the Hessian of ``phi_c``, not of a fit, and at ``c = M r`` the term the exact Hessian adds
    to Gauss-Newton). The flip of ``c`` (:py:func:`~t3toolbox.backend.sampling.jets.probe_flip_jet_axes`) is held as
    the engine's seed ``w_tilde``. ``c`` and ``ww`` are packed.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

    Examples
    --------
    At a T3 with masks: the point and the direction masked with the point's masks, and the result too, which is then the ragged Hessian, padded
    with zeros:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.sampling.packing as packing
    >>> import t3toolbox.backend.sampling.probing as t3p
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
    >>> import t3toolbox.backend.sampling.ut3_sampling as ut3s
    >>> np.random.seed(0)
    >>> rng = np.random.default_rng(0)
    >>> shape, W = (4, 5, 3), 6
    >>> theta, direction = (t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww, c = ([rng.standard_normal((W, N)) for N in shape] for _ in range(2))
    >>> u, ud = (ut3.UniformTuckerTensorTrain.from_t3(x, N=6, n=4, r=4).data for x in (theta, direction))
    >>> KB, KG = ut3_apply_masks(ut3s.ut3_probe_corewise_hessian(
    ...     ut3_apply_masks(u), packing.pack_vectors(ww, N=6), packing.pack_vectors(c, N=6), ut3_apply_masks(ud[:2] + u[2:])) + u[2:])
    >>> K = t3.TuckerTensorTrain(*t3p.t3_probe_corewise_hessian(theta.data, ww, c, direction.data))
    >>> K = ut3.UniformTuckerTensorTrain.from_t3(K, N=6, n=4, r=4)
    >>> bool(np.allclose(KB, K.tucker_supercore)), bool(np.allclose(KG, K.tt_supercore))
    (True, True)
    """
    match_types(ut3_probe_corewise_hessian, locals(),
                given={'F': packing._box(order, 'ut3_probe_corewise_hessian')},
                notes=packing._notes('uniform', 'probing.t3_probe_corewise_hessian', order=order, cores=cores,
                                     core_directions=core_directions, ww=ww, c=c))
    held = sampling_variables.HeldVariables(w_tilde=jets._flipped_held(c, order, 1))
    (blocks,) = sampling_variables.sampling_variables('probe', _every_slot_real(cores), ww, ('Kp',), order=order, held=held,
                                                      core_directions=core_directions, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


def ut3_apply_corewise_hessian(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        ww:  Annotated[NDArray, Spec(name='input jets', space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)')],
        c:   Annotated[NDArray, Spec(space='P*', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')],
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)')],
        ],

        order:             Tuple[int, ...] = (),  # the jet shape; F = tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.apply.t3_apply_corewise_hessian` (``ww`` packed, the
    flip of ``c`` held as ``w_tilde``), as
    :py:func:`ut3_probe_corewise_hessian`: the Hessian of ``phi_c``, not of a fit.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_apply_corewise_hessian, locals(),
                given={'F': packing._box(order, 'ut3_apply_corewise_hessian')},
                notes=packing._notes('uniform', 'apply.t3_apply_corewise_hessian', c_per_mode=False, order=order, cores=cores,
                                     core_directions=core_directions, ww=ww, c=c))
    held = sampling_variables.HeldVariables(w_tilde=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', _every_slot_real(cores), ww, ('Kp',), order=order, held=held,
                                                      core_directions=core_directions, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks


def ut3_entries_corewise_hessian(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)')],
        ],
        index:  Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # packed
        c:      Annotated[NDArray, Spec(space='Y',       shape='W+C+[(r,) if left_open]+[(r,) if right_open]')],
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)')],
        ],

        sum_over_samples: bool = True,  # False: W joins the blocks' stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.entries.t3_entries_corewise_hessian` (``index`` one integer
    array ``(d,) + W``; the one-hot vectors are never formed: the kernel gathers and scatters columns; ``c`` held as
    ``w_tilde``, its own flip), as :py:func:`ut3_apply_corewise_hessian`: the Hessian of ``phi_c``, not of a fit.

    ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a caller's
    trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
    match_types(ut3_entries_corewise_hessian, locals(),
                notes=packing._notes('uniform', 'entries.t3_entries_corewise_hessian', c_per_mode=False, cores=cores,
                                     core_directions=core_directions, index=index, c=c))
    held = sampling_variables.HeldVariables(w_tilde=c)       # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', _every_slot_real(cores), index, ('Kp',), held=held,
                                                      core_directions=core_directions, sum_over_samples=sum_over_samples,
                                                      incoming_left=incoming_left, incoming_right=incoming_right,
                                                      compiled=compiled)
    return blocks

