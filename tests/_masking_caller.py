# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The sampling engine called at an object with masks, for tests that compare its two layouts.

The engine takes every slot of a uniform array as real. :py:func:`masked_sampling_variables` takes a uniform frame
``(D, U, L, R, shape, masks)`` or point ``(B, G, shape, masks)`` as the frontend's ``.data`` holds it, masks what goes in, and
masks ``g``, ``JtJp`` and ``Kp``, which come out in the shape of cores. A ragged frame goes to the engine as it is.
:py:func:`masked_chain` is what the functions of the chain are given, :py:func:`dense_of` calls ``ut3_to_dense``, and :py:func:`inner_product_derivative` for the gradient and the Hessian of the inner product."""
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.utv_operations as utvo
import t3toolbox.backend.optimization.fitting as fitting
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.base.common import is_ndarray


def bare(frame):
    """A frame or a point as the engine takes it: of a uniform one its supercores, masked."""
    if not is_ndarray(frame[0]):
        return frame
    return ufv_masking.ufv_apply_frame_masks(tuple(frame[:4]), *frame[4:]) if len(frame) == 6 else masked_chain(frame)


def masked_chain(data):
    """A uniform T3 with masks, given as its ``.data``, as a function of the chain takes it: ``(tucker_supercore, tt_supercore)``, masked."""
    return ut3_masking.ut3_apply_masks(tuple(data[:2]), data[2], data[3])


def dense_of(data, **boundaries):
    """The dense tensor of a uniform T3 with masks, given as its ``.data``."""
    return ut3_conversions.ut3_to_dense(masked_chain(data), data[2], **boundaries)


def inner_product_derivative(z, theta, directions=None, left_boundary='ones', right_boundary='ones'):
    """The gradient of ``<z, Phi(theta)>`` in the cores of ``theta``, or its Hessian applied to ``directions``, for two uniform T3s with masks, given as
    their ``.data``. An open leg needs one width, so there both are widened, and the result is cut back to the width of ``theta``."""
    n, r = theta[0].shape[-2], theta[1].shape[-1]
    z_cores, cores, left_boundary, right_boundary = ut3_linalg._masked_to_meet(z, theta, left_boundary, right_boundary, 'inner_product_derivative')
    shape = theta[2]
    if directions is None:
        dB, dG = ut3_linalg.ut3_inner_product_corewise_transpose(z_cores, cores, shape, left_boundary, right_boundary)
    else:
        directions = ut3_operations.ut3_widened(masked_chain((*directions, *theta[2:])), n=n, r=cores[1].shape[-1])
        dB, dG = ut3_linalg.ut3_inner_product_corewise_hessian(z_cores, cores, directions, shape, left_boundary, right_boundary)
    return masked_chain((dB, dG[..., :r, :, :r], *theta[2:]))


def masked_sampling_variables(kind, frame, sample, want, centers=None, coordinates=None, core_directions=None, y=None, **options):
    """:py:func:`sampling_variables` at a frame with masks: the same arguments."""
    if not is_ndarray(frame[0]):
        return sv.sampling_variables(kind, frame, sample, want, centers=centers, coordinates=coordinates, core_directions=core_directions,
                                     y=y, **options)
    at_the_point = lambda pair: fitting._masked_cores(frame, pair)
    at_the_frame = (lambda pair: fitting._masked_coordinates(frame, pair)) if len(frame) == 6 else at_the_point
    masked = lambda mask, pair: None if pair is None else mask(pair)
    mask_out = {'g': at_the_frame, 'JtJp': at_the_frame, 'Kp': at_the_point}
    values = sv.sampling_variables(
        kind, bare(frame), sv.uniform_index(sample, frame[-2]) if kind == 'entries' else sample, want,
        centers=masked(at_the_frame, centers), coordinates=masked(at_the_frame, coordinates),
        core_directions=masked(at_the_point, core_directions), y=fitting._masked_data(y, frame[-2]) if kind == 'probe' else y, **options)
    return tuple(mask_out[name](value) if name in mask_out else value for name, value in zip(want, values))


def tangent_chain(frame, coordinates, shared_data=None):
    """``utv_to_ut3`` at a frame with masks, given as its ``.data``: the ``.data`` of the two-block chain, its supercores masked."""
    C, S = frame[0].shape[1:-2], coordinates[0].shape[1:-2]
    coordinates = ufv_masking.ufv_apply_coordinates_masks(coordinates, frame[4], ufv_masking.ufv_coordinate_masks_over_stack(frame[5], C, S))
    cores = utvo.utv_to_ut3(ufv_masking.ufv_apply_frame_masks(tuple(frame[:4]), *frame[4:]), coordinates, shared_data)
    return (*cores, frame[4], utvo.utv_to_ut3_masks(frame[5], S[:len(S) - len(C)], None if shared_data is None else shared_data.groups))


def closed_chain(frame, coordinates, shared_data=None):
    """The dense tensor of that chain, closed as ones close the tangent vector: by ``(1, 0)`` and ``(0, 1)``."""
    left, right = utvo.utv_to_ut3_boundaries(tuple(frame[:4]), coordinates)
    return dense_of(tangent_chain(frame, coordinates, shared_data), left_boundary=left, right_boundary=right)


def retracted(frame, centers, coordinates, shared_data=None):
    """``utv_retract`` at a frame with masks, given as its ``.data``: the ``.data`` of the new point."""
    cores, masks = utvo.utv_retract(tuple(frame[:4]), centers, coordinates, *frame[4:], shared_data=shared_data)
    return (*cores, frame[4], masks)


def project_onto(frame, x):
    """``utv_project_ut3_onto_tangent_space`` on ``.data`` tuples: the projection that the loop of the augmented frame is given in the tests."""
    return utvo.utv_project_ut3_onto_tangent_space(tuple(frame[:4]), tuple(x[:2]), *frame[4:], x[3])


def orthogonal_representations(data, **options):
    """``ut3_orthogonal_representations`` of a uniform T3 given as its ``.data``: the frame's ``.data``, and the centers."""
    frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(tuple(data[:2]), *data[2:], **options)
    return (*frame, data[2], frame_masks), centers


def corewise_frame(data):
    """``ut3_corewise_frame`` of a uniform T3 given as its ``.data``, as the frame's ``.data``."""
    return (*ufv_conversions.ut3_corewise_frame(tuple(data[:2])), data[2], ufv_conversions.ut3_corewise_frame_masks(data[3]))


def uniform_t3(x, **widths):
    """``t3_to_ut3`` of ragged cores, as the ``.data`` of a uniform T3."""
    cores, shape, masks = ut3_conversions.t3_to_ut3(x, **widths)
    return (*cores, shape, masks)


def uniform_frame(frame, **widths):
    """``t3frame_to_ut3frame`` of a ragged frame, as the ``.data`` of a uniform one."""
    supercores, shape, frame_masks = ufv_conversions.t3frame_to_ut3frame(frame, **widths)
    return (*supercores, shape, frame_masks)
