# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Every public function of the uniform backend can be traced by jax. The dispatch to numpy or jax is made here, and some users call these functions directly.

The tests are those of ``test_jit.py``, which says what tracing shows, what a row is, and what the tables are for. The inputs are those of its problem as raw
arrays: supercores ``(B, G)``, a frame ``(D, U, L, R)``, coordinates ``(V, H)``, and tuples of masks.

**Which functions.** The uniform layer in the backend is told by name: the modules ``ut3_*``, ``ufv_*``, ``utv_*`` and ``uniform_*``, whole; in any other module
the functions with such a name (``sharing``, ``data_preparation``, ``uniform_index``); and what serves this layer under another name, the module ``packing`` and
``basic_uniform_stack`` and ``basic_uniform_unstack``. The classes of ``optimization.geometry`` are not here: their methods come with the fits.
"""
import importlib
import inspect
import pkgutil
import unittest

import numpy as np

import t3toolbox.backend
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.optimization.fitting as fitting
import t3toolbox.backend.optimization.uniform_fitting as uniform_fitting
import t3toolbox.backend.sampling.data_preparation as data_preparation
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
import test_jit
from test_jit import C, K, SHAPE, SHARING, JaxTestCase, both, both_of_transpose, check, check_row, setUpModule, trace

GROUPS = sharing.canonical_groups(SHARING, SHAPE)


def problem():
    """The inputs of ``test_jit.problem`` as raw arrays, by the same names."""
    q = test_jit.problem()
    cores = {name: q[name].supercores for name in ('x', 'y', 'x1', 'xs', 'x_left', 'x_right', 'frame')}
    masks = {name: q[name].data for name in ('m', 'my', 'm1', 'ms', 'fm', 'fm1', 'ma')}
    pairs = {name: q[name].coordinates for name in ('v', 'v0', 'v1', 'va', 'g', 'dx', 'gx')}
    arrays = {name: q[name].array for name in ('ww', 'jets', 'scales')}
    same = {name: q[name] for name in ('data', 'index', 'ww_list', 'a', 'b', 'w', 'M', 'MC', 'left', 'right', 'jets_left', 'jets_right', 's')}
    t, tp, tv, tdx = (q[name] for name in ('t', 'tp', 'tv', 'tdx'))
    p, fm = q['p'], masks['fm']
    old, old_m, old_centers = ufv_conversions.ut3_orthogonal_representations(cores['xs'], SHAPE, masks['ms'])          # with legs of size 1
    return dict(
        **cores, **masks, **pairs, **arrays, **same,
        centers=p.centers, frame1=q['v1'].frame.supercores, frame_a=q['va'].frame.supercores,
        old=old, old_m=old_m, old_centers=old_centers, old_cm=ufv_masking.ufv_coordinate_masks(old_m),
        km=ufv_masking.ufv_coordinate_masks_over_stack(fm, C, K + C),                                      # the masks of v
        lift=ufv_operations.ufv_lift_factors(p.frame.supercores, p.centers, SHAPE, fm, 1e-6),
        tied_lift=ufv_operations.ufv_tied_lift_factors(p.frame.supercores, p.centers, SHAPE, fm, 1e-6, q['data']),
        ranks=tuple(mask.sum(axis=-1) for mask in masks['m']), frame_ranks=tuple(mask.sum(axis=-1) for mask in fm),
        t=t.data, t_frame=tp.frame.data, t_v=tv.coordinates, t_dx=tdx.coordinates,                         # ragged
        batch=fitting.ProbeBatch((), q['ww_list'], q['ww_list']))


MASKS = {'m', 'my', 'm1', 'ms', 'fm', 'fm1', 'ma', 'km', 'old_m', 'old_cm', 'ranks', 'frame_ranks'}     # the masks, and ranks counted from them


def of(module, inputs, names, *more, **options):
    """The rows of functions that take the same inputs, after which come the arguments ``more``."""
    return {name: (inputs, lambda *given, f=getattr(module, name): f(*given, *more, **options)) for name in names.split()}


def at(module, inputs, names, *more, **options):
    """The same for functions that take the ``shape``, after the inputs that are not masks and before those that are."""
    n = sum(name not in MASKS for name in inputs.split())
    return {name: (inputs, lambda *given, f=getattr(module, name): f(*given[:n], SHAPE, *given[n:], *more, **options)) for name in names.split()}


def option(words, rows):
    """The rows, renamed ``'function, words'``."""
    return {'%s, %s' % (name, words): row for name, row in rows.items()}


CALLS = {
    # masks
    'ut3_make_masks': ('ranks', lambda ranks: ut3_masking.ut3_make_masks(*ranks, 4, 5)),
    **of(ut3_masking, 'm', 'ut3_squash_tails_masks ut3_reverse_masks ut3_direct_sum_stack_masks ut3_pushforward_masks ut3_widened_masks ut3_unstack_masks'),
    **option('an open leg', of(ut3_masking, 'm', 'ut3_squash_tails_masks', 'open')),
    **option('a stack of directions', of(ut3_masking, 'm', 'ut3_pushforward_masks', K)),
    **option('wider', of(ut3_masking, 'm', 'ut3_widened_masks', 6, 7)),
    **of(ut3_masking, 'm', 'ut3_corewise_add_masks', K),
    **of(ut3_masking, 'm', 'ut3_segment_masks', 1, 3),
    **of(ut3_masking, 'm my', 'ut3_direct_sum_masks'),
    'ut3_require_same_slots': ('m my', lambda m, my: ut3_masking.ut3_require_same_slots(m[1][0], my[1][0][..., :5], 'a', 'b', 'c')),
    'ut3_concatenate_masks': ('m', lambda m: ut3_masking.ut3_concatenate_masks([ut3_masking.ut3_segment_masks(m, 0, 1), ut3_masking.ut3_segment_masks(m, 1)])),
    'ut3_fixed_environment_masks': ('m', lambda m: ut3_masking.ut3_fixed_environment_masks(ut3_masking.ut3_pushforward_masks(m), 5)),
    'ut3_stack_masks': ('m', lambda m: ut3_masking.ut3_stack_masks((m, m))),
    'ufv_make_frame_masks': ('frame_ranks', lambda ranks: ufv_masking.ufv_make_frame_masks(*ranks, 4, 4, 5, 5)),
    **of(ufv_masking, 'fm', 'ufv_coordinate_masks ufv_point_cores_masks ufv_frame_reverse_masks ufv_squash_tails_masks ufv_unstack_masks'),
    **option('an open leg', of(ufv_masking, 'fm', 'ufv_squash_tails_masks', 'open')),
    **of(ufv_masking, 'fm', 'ufv_coordinate_masks_over_stack', C, K + C),
    **of(ufv_masking, 'fm', 'ufv_segment_masks', 1, 3),
    **of(ufv_masking, 'fm', 'ufv_widened_masks', 6, 6, 7, 8),
    **of(ufv_masking, 'm', 'ufv_corewise_coordinate_masks'),
    'ufv_concatenate_masks': ('fm', lambda m: ufv_masking.ufv_concatenate_masks([ufv_masking.ufv_segment_masks(m, 0, 1), ufv_masking.ufv_segment_masks(m, 1)])),
    'ufv_stack_masks': ('fm', lambda m: ufv_masking.ufv_stack_masks((m, m))),
    **of(utv_operations, 'fm', 'utv_to_ut3_masks'),
    **option('a stack of vectors, shared', of(utv_operations, 'fm', 'utv_to_ut3_masks', K, GROUPS)),
    **of(ufv_conversions, 'm', 'ut3_corewise_frame_masks'),

    # a T3
    **at(ut3_masking, 'x m', 'ut3_apply_masks'),
    **at(ut3_conversions, 'x', 'ut3_to_dense'),
    'ut3_to_dense, closing vectors': ('x a b', lambda x, a, b: ut3_conversions.ut3_to_dense(x, SHAPE, a, b)),
    **option('open legs', at(ut3_conversions, 'x', 'ut3_to_dense', 'open', 'open')),
    **of(ut3_linalg, 'x', 'ut3_direct_sum_stack ut3_norm_orthogonalized'),
    **at(ut3_linalg, 'x', 'ut3_even_out ut3_norm'),
    **of(ut3_linalg, 'x s', 'ut3_scale'),
    **of(ut3_linalg, 'x y', 'ut3_direct_sum'),
    'ut3_norm, a closing vector and an open leg': ('x a', lambda x, a: ut3_linalg.ut3_norm(x, SHAPE, a, 'open')),
    **option('not orthogonalized', at(ut3_linalg, 'x', 'ut3_norm', use_orthogonalization=False)),
    'ut3_zipper_boundary': ('MC', lambda M: ut3_linalg.ut3_zipper_boundary(M, C, 5, 6, 'left', M)),
    **at(ut3_linalg, 'x y', 'ut3_inner_product ut3_inner'),
    **option('not orthogonalized', at(ut3_linalg, 'x y', 'ut3_inner', use_orthogonalization=False)),
    **{name + ', matrices at the legs': ('x y M MC', lambda x, y, M, MC, f=getattr(ut3_linalg, name): f(x, y, SHAPE, M, MC))
       for name in ('ut3_inner_product', 'ut3_inner')},
    'ut3_inner_product_corewise_transpose': ('y x', lambda y, x: ut3_linalg.ut3_inner_product_corewise_transpose(y, x, SHAPE)),
    'ut3_inner_product_corewise_transpose, a matrix and an open leg': (
        'x x_left M', lambda z, x, M: ut3_linalg.ut3_inner_product_corewise_transpose(z, x, SHAPE, M[:, :5], 'open')),
    'ut3_precompute_inner_product_sweep': ('y x', lambda y, x: ut3_linalg.ut3_precompute_inner_product_sweep(y, x, SHAPE)),
    'ut3_inner_product_corewise_hessian': ('y x dx', lambda y, x, dx: ut3_linalg.ut3_inner_product_corewise_hessian(y, x, dx, SHAPE)),
    'ut3_inner_product_corewise_hessian, a matrix and an open leg': (
        'x x_left dx M', lambda z, x, dx, M: ut3_linalg.ut3_inner_product_corewise_hessian(z, x, dx, SHAPE, 'open', M[:, :5])),
    'ut3_inner_product_corewise_hessian_from_sweep': ('y x dx', lambda y, x, dx: ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep(
        y, x, dx, ut3_linalg.ut3_precompute_inner_product_sweep(y, x, SHAPE), SHAPE)),
    **of(ut3_operations, 'x', 'ut3_squash_tails ut3_reverse ut3_unstack'),
    'ut3_squash_tails, a closing vector and an open leg': ('x b', lambda x, b: ut3_operations.ut3_squash_tails(x, b, 'open')),
    **of(ut3_operations, 'x dx', 'ut3_corewise_add ut3_pushforward ut3_pushforward_boundaries'),
    'ut3_pushforward_boundaries, a closing vector and an open leg': ('x dx a', lambda x, dx, a: ut3_operations.ut3_pushforward_boundaries(x, dx, a, 'open')),
    'ut3_fixed_environment': ('x dx', lambda x, dx: ut3_operations.ut3_fixed_environment(ut3_operations.ut3_pushforward(x, dx), 5)),
    **of(ut3_operations, 'x', 'ut3_segment', 1, 3),
    **of(ut3_operations, 'x', 'ut3_widened', 6, 7, 8),
    'ut3_concatenate': ('x', lambda x: ut3_operations.ut3_concatenate([ut3_operations.ut3_segment(x, 0, 1), ut3_operations.ut3_segment(x, 1)])),
    'ut3_stack': ('x', lambda x: ut3_operations.ut3_stack((x, x))),
    **at(ut3_operations, 'x m', 'ut3_resized', (2, 2, 4), (1, 5, 4, 1)),
    'ut3_narrowed': ('x m', lambda x, m: ut3_operations.ut3_narrowed(ut3_operations.ut3_widened(x, 6, 7), ut3_masking.ut3_widened_masks(m, 6, 7), 4, 5)),
    **{name: ('x', lambda x, f=getattr(ut3_orthogonalization, name): f(*x))
       for name in ('down_orthogonalize_tucker_supercores', 'up_orthogonalize_tt_supercores')},
    **{name + ', masks': ('x m', lambda x, m, f=getattr(ut3_orthogonalization, name): f(*x, col_mask=m[0], out_mask=m[0]))
       for name in ('down_orthogonalize_tucker_supercores', 'up_orthogonalize_tt_supercores')},
    **at(ut3_orthogonalization, 'x m', 'ut3_down_orthogonalize_tucker_cores ut3_up_orthogonalize_tt_cores ut3_left_orthogonalize_tt_cores '
                                       'ut3_right_orthogonalize_tt_cores'),
    **at(ut3_orthogonalization, 'x m', 'ut3_orthogonality_residual', 'left'),
    **option('from the right', at(ut3_orthogonalization, 'x m', 'ut3_orthogonality_residual', 'right')),
    **at(ut3_svd, 'x m', 'ut3svd ut3_rank_adjustment_sweep'),
    **option('capped', at(ut3_svd, 'x m', 'ut3svd', max_tucker_ranks=(2, 2, 2), max_tt_ranks=(2, 2, 2, 2))),
    **option('already orthogonal', at(ut3_svd, 'x_right m', 'ut3svd', assume_orthogonal=True)),
    **option('shared', at(ut3_svd, 'x m', 'ut3svd ut3_rank_adjustment_sweep', sharing=SHARING)),
    **option('left to right', at(ut3_svd, 'x m', 'ut3_rank_adjustment_sweep', 'left_to_right')),
    **at(sharing, 'x m', 'ut3_tie_tucker_factors ut3_sharing_residual ut3_tucker_factors_shared', SHARING),
    **of(data_preparation, 'x scales', 'ut3_unscale_modes'),
    **of(stacking, 'x', 'basic_uniform_unstack', 3),
    'basic_uniform_stack': ('x', lambda x: stacking.basic_uniform_stack((x, x))),

    # a frame, and what stands at it
    **at(ufv_conversions, 'x m', 'ut3_orthogonal_representations'),
    **option('already orthogonal', at(ufv_conversions, 'x_left m', 'ut3_orthogonal_representations', already_left_orthogonal=True)),
    **of(ufv_conversions, 'x', 'ut3_corewise_frame'),
    **at(ufv_masking, 'frame fm', 'ufv_apply_frame_masks'),
    **at(ufv_masking, 'v km', 'ufv_apply_coordinates_masks'),
    **of(ufv_operations, 'frame', 'ufv_unstack ufv_frame_reverse ufv_squash_tails'),
    'ufv_squash_tails, a closing vector and an open leg': ('frame b', lambda frame, b: ufv_operations.ufv_squash_tails(frame, 'open', b)),
    'ufv_stack': ('frame', lambda frame: ufv_operations.ufv_stack((frame, frame))),
    **of(ufv_operations, 'frame', 'ufv_segment', 1, 3),
    'ufv_concatenate': ('frame', lambda frame: ufv_operations.ufv_concatenate([ufv_operations.ufv_segment(frame, 0, 1), ufv_operations.ufv_segment(frame, 1)])),
    **of(ufv_operations, 'frame', 'ufv_widened', 6, 6, 7, 8, 9),
    **of(ufv_operations, 'v', 'ufv_coordinates_reverse'),
    **at(ufv_operations, 'v km', 'ufv_coordinates_sum_stack', 0),
    **at(ufv_operations, 'frame fm', 'ufv_frame_orthogonality_residual ufv_orthonormalized'),
    'ufv_orthonormalized, coordinates': ('frame fm v', lambda frame, fm, v: ufv_operations.ufv_orthonormalized(frame, SHAPE, fm, v)),
    'ufv_orthonormalized, an augmented frame': ('frame_a ma va', lambda frame, m, v: ufv_operations.ufv_orthonormalized(frame, SHAPE, m, v, (4, 5))),
    **at(ufv_operations, 'frame centers fm', 'ufv_centers_consistency_residual'),
    **of(ufv_operations, 'frame centers', 'ufv_point_cores'),
    **of(ufv_operations, 'centers', 'ufv_point_coordinates'),
    **at(ufv_operations, 'frame centers fm', 'ufv_lift_factors', 1e-6),
    'ufv_lift_factors, a damping for each point': (
        'frame centers fm s', lambda frame, centers, fm, s: ufv_operations.ufv_lift_factors(frame, centers, SHAPE, fm, s * s)),
    'ufv_tied_lift_factors': ('frame centers fm data', lambda frame, centers, fm, data: ufv_operations.ufv_tied_lift_factors(frame, centers, SHAPE, fm, 1e-6, data)),
    **of(ufv_operations, 'v v', 'ufv_supercores_allclose', 2, 1e-9),
    **of(ufv_operations, 'frame', 'ufv_coordinates_randn', K),
    **at(sharing, 'frame centers fm', 'ufv_shared_frame_data', GROUPS),
    'ufv_companion_centers': ('centers fm', lambda centers, fm: sharing.ufv_companion_centers(centers[1], fm, GROUPS)),
    **{name: ('v km data', lambda v, km, data, f=getattr(sharing, name): f(v, SHAPE, km, data))
       for name in ('ufv_share_tucker_coordinates', 'ufv_tied_coordinates_residual')},
    'ufv_share_tucker_coordinates_corewise': ('v km', lambda v, km: sharing.ufv_share_tucker_coordinates_corewise(v, SHAPE, km, GROUPS)),
    'ufv_augmented_centers': ('old_centers frame_a old_cm ma', lambda centers, frame, old, new: uniform_augmented_frames.ufv_augmented_centers(
        centers, frame, SHAPE, old, new)),
    'ufv_augmented_centers, the zero tensor': ('frame_a ma', lambda frame, m: uniform_augmented_frames.ufv_augmented_centers(None, frame, SHAPE, None, m)),
    **at(utv_operations, 'frame v fm', 'utv_apply_masks utv_orthogonal_gauge_projection utv_oblique_gauge_projection utv_gauge_residual'),
    'utv_orthogonal_gauge_projection, shared': (
        'frame v fm data', lambda frame, v, fm, data: utv_operations.utv_orthogonal_gauge_projection(frame, v, SHAPE, fm, data)),
    'utv_gauge_residual, a scale': ('frame v fm s', lambda frame, v, fm, s: utv_operations.utv_gauge_residual(frame, v, SHAPE, fm, s)),
    **at(utv_operations, 'frame v', 'utv_to_dense'),
    'utv_to_dense, a closing vector and an open leg': ('frame v b', lambda frame, v, b: utv_operations.utv_to_dense(frame, v, SHAPE, b, 'open')),
    **of(utv_operations, 'frame v', 'utv_to_ut3 utv_to_ut3_boundaries utv_unstack_tangent_stack utv_unstack_frame_stack utv_squash_tails'),
    **option('shared', of(utv_operations, 'frame v data', 'utv_to_ut3')),
    **{name + ', a closing vector and an open leg': ('frame v a', lambda frame, v, a, f=getattr(utv_operations, name): f(frame, v, a, 'open'))
       for name in ('utv_to_ut3_boundaries', 'utv_squash_tails')},
    **at(utv_operations, 'frame centers v fm', 'utv_retract'),
    'utv_retract, shared': ('frame centers v fm data', lambda frame, centers, v, fm, data: utv_operations.utv_retract(frame, centers, v, SHAPE, fm, data)),
    **at(utv_operations, 'v v km', 'utv_corewise_inner', 2),
    'utv_scale': ('v', lambda v: utv_operations.utv_scale(v, 2.0)),
    **at(utv_operations, 'frame y fm my', 'utv_project_ut3_onto_tangent_space'),
    'utv_project_ut3_onto_tangent_space, shared, matrices at the legs': ('frame y fm my data M MC', lambda frame, y, fm, my, *more: (
        utv_operations.utv_project_ut3_onto_tangent_space(frame, y, SHAPE, fm, my, *more))),
    **at(utv_operations, 'v frame frame fm fm', 'utv_transport'),
    'utv_transport, shared': (
        'v frame frame fm fm data', lambda v, old, new, m_old, m_new, data: utv_operations.utv_transport(v, old, new, SHAPE, m_old, m_new, data)),
    **at(utv_operations, 'v lift fm', 'utv_corewise_lift'),
    **option('shared', at(utv_operations, 'v tied_lift fm', 'utv_corewise_lift')),
    **at(utv_operations, 'dx lift fm', 'utv_corewise_lift_transpose'),
    **option('shared', at(utv_operations, 'dx tied_lift fm', 'utv_corewise_lift_transpose')),
    'utv_stack_tangent_stack': ('v', lambda v: utv_operations.utv_stack_tangent_stack((v, v))),
    'utv_stack_frame_stack': ('frame v', lambda frame, v: utv_operations.utv_stack_frame_stack(((frame, v), (frame, v)))),
    **of(utv_operations, 'v', 'utv_sum_tangent_stack', 1),
    **of(utv_operations, 'frame v', 'utv_segment', 1, 3),
    'utv_concatenate': (
        'frame v', lambda frame, v: utv_operations.utv_concatenate([utv_operations.utv_segment(frame, v, 0, 1), utv_operations.utv_segment(frame, v, 1)])),
    **of(utv_operations, 'frame v', 'utv_widened', 6, 6, 7, 8, 9),

    # from the ragged layer
    't3_to_ut3': ('t', lambda t: ut3_conversions.t3_to_ut3(t)[0]),                                         # without the shape and the masks
    't3frame_to_ut3frame': ('t_frame', lambda frame: ufv_conversions.t3frame_to_ut3frame(frame)[0]),
    **of(ufv_conversions, 't_v', 't3coordinates_to_ut3coordinates'),
    't3tangent_to_ut3tangent': ('t_frame t_v', lambda frame, v: ufv_conversions.t3tangent_to_ut3tangent(frame, v)[:2]),
    **of(packing, 'ww_list', 'pack_vectors', 6),
    **of(packing, 'ww', 'unpack_vectors', SHAPE),
    'pack_index': ('index', lambda index: packing.pack_index(tuple(index))),
    **of(packing, 'index', 'unpack_index'),
    **of(sampling_variables, 'index', 'uniform_index', SHAPE),
    **of(uniform_fitting, 'batch', 'pack_batch', 6),
}

CONSTRUCTORS = {
    'ut3_zeros': lambda **use_jax: ut3_constructors.ut3_zeros(SHAPE, (2, 3, 2), (1, 2, 2, 1), C, **use_jax),
    'ut3_ones': lambda **use_jax: ut3_constructors.ut3_ones(SHAPE, C, **use_jax),
    'ut3_corewise_randn': lambda **use_jax: ut3_constructors.ut3_corewise_randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), C, **use_jax),
    'ufv_empty_frame': lambda **use_jax: uniform_augmented_frames.ufv_empty_frame(SHAPE, 6, C, **use_jax),
    'ufv_zero_point_frame': lambda **use_jax: ufv_operations.ufv_zero_point_frame(
        SHAPE, 6, ufv_masking.ufv_make_frame_masks([2, 2, 2], [2, 2, 2], [1, 2, 2, 1], [1, 2, 2, 1], 3, 3, 2, 2), GROUPS, **use_jax),
}


def sampling(kind, w, ends='', legs=lambda *ends: {}, legs_of_transpose=None, words='', summed=True, **order):
    """The rows of the six functions of one kind, as in ``test_jit.py``."""
    f, Jx, Jx_t, H = (getattr(ut3_sampling, name % kind) for name in ('ut3_%s', 'ut3_%s_corewise_tangent', 'ut3_%s_corewise_transpose', 'ut3_%s_corewise_hessian'))
    J, J_t = getattr(utv_sampling, 'utv_' + kind), getattr(utv_sampling, 'utv_%s_transpose' % kind)
    legs_t = legs_of_transpose or legs

    def row(z, call, legs=legs):
        n = len(z.split()) + 1
        return ' '.join((z, w, ends)), lambda *given: call(*given[:n], **legs(*given[n:]), **order)
    return {name % kind + words: a_row for name, a_row in {
        'ut3_%s': row('x', f),
        'ut3_%s_corewise_tangent': row('x dx', lambda x, dx, w, **o: Jx(x, w, dx, **o)),
        'ut3_%s_corewise_transpose': row('x dx', lambda x, dx, w, **o: Jx_t(x, w, Jx(x, w, dx, **o), sum_over_samples=summed, **o), legs_t),
        'ut3_%s_corewise_hessian': row('x dx', lambda x, dx, w, **o: H(x, w, f(x, w, **o), dx, sum_over_samples=summed, **o)),
        'utv_%s': row('frame v', J),
        'utv_%s_transpose': row('frame v', lambda frame, v, w, **o: J_t(frame, w, J(frame, v, w, **o), sum_over_samples=summed, **o), legs_t),
    }.items()}


CALLS.update(of(ut3_sampling, 'x', 'ut3_full_sum'))
for kind, w, jets, option_words, order in (('entries', 'index', '', ', messages', {}), ('apply', 'ww', 'jets', ', jets and messages', dict(order=(2,))),
                                           ('probe', 'ww', 'jets', ', jets and messages', dict(order=(2,)))):
    CALLS.update(sampling(kind, w))
    CALLS.update(sampling(kind, w, 'w', lambda b: both('open', b), words=', an open leg and closing vectors', summed=False))
    CALLS.update(sampling(kind, jets or w, 'jets_left jets_right' if jets else 'left right', both, both_of_transpose, option_words, **order))


NEEDS_THE_MASKS = {
    # the ranks are sizes of ragged cores
    **at(ut3_conversions, 'x m', 'ut3_to_t3'),
    'ut3_corewise_from_t3': ('x t_dx m', lambda x, t_dx, m: ut3_conversions.ut3_corewise_from_t3(x, t_dx, SHAPE, m)),
    **at(ufv_conversions, 'frame fm', 'ut3frame_to_t3frame'),
    **at(ufv_conversions, 'v km', 'ut3coordinates_to_t3coordinates'),
    **at(ufv_conversions, 'frame v fm', 'ut3tangent_to_t3tangent'),
    # an index is compared with them, and a completion is drawn on the host by the ranks
    'ufv_coordinates_unit': ('frame fm', lambda frame, fm: ufv_operations.ufv_coordinates_unit(frame, SHAPE, fm, (False, 0, (0, 0)))),
    'ufv_augmented_frame': ('old old_m', lambda old, m: uniform_augmented_frames.ufv_augmented_frame(old, SHAPE, m, (4, 4, 3), (1, 4, 4, 1))[:2]),
    'ufv_augmented_frame, shared': ('old old_m', lambda old, m: uniform_augmented_frames.ufv_augmented_frame(
        old, SHAPE, m, (4, 4, 3), (1, 4, 4, 1), sharing=SHARING)[:2]),
    'utv_align_augmented_frame': ('frame_a va ma', lambda frame, v, m: uniform_augmented_frames.utv_align_augmented_frame(frame, v, SHAPE, m, (4, 5))),
    'utv_align_augmented_frame, shared': ('frame_a va ma', lambda frame, v, m: uniform_augmented_frames.utv_align_augmented_frame(
        frame, v, SHAPE, m, (4, 5), sharing=SHARING)),
    'uniform_minimal': ('xs ms', lambda x, m: fitting.uniform_minimal((*x, SHAPE, m))[:2]),
    # the real slots are gathered on the host, or the ranks compared there
    **at(uniform_augmented_frames, 'frame fm', 'ufv_compact_frame', (6, 6, 7, 8)),
}

NO_ROW = {name: reason for reason, names in {
    'compiles a program itself': 'ufv_aligned_augmented_frame',
    'gives Python numbers, a decision between fits': 'ut3_continuation_ranks',
    'a file': 'ut3_save ut3_load ut3_corewise_save ut3_corewise_load ufv_save ufv_load ufv_frame_save ufv_frame_load ufv_base_point_save ufv_base_point_load '
              'ufv_coordinates_save ufv_coordinates_load',
    'integers, or read from the shapes': 'ufv_frame_widths ufv_coordinate_shapes form_of',
}.items() for name in names.split()}


class TestTracing(JaxTestCase):

    @classmethod
    def setUpClass(cls):
        cls.given = problem()

    def test_the_masks_are_data(self):
        for name, row in CALLS.items():
            with self.subTest(name):
                check_row(self, row, self.given, MASKS)

    def test_the_masks_are_constants(self):
        for name, row in {**CALLS, **NEEDS_THE_MASKS}.items():
            if MASKS & set(row[0].split()):
                with self.subTest(name):
                    check_row(self, row, self.given, MASKS, closed_over=True)

    def test_constructors(self):
        for name, call in CONSTRUCTORS.items():
            with self.subTest(name):
                check(self, trace(lambda: call(use_jax=True), []), call(use_jax=False), all_on_jax=False)

    def test_what_needs_the_masks_refuses_traced_ones(self):
        """By a ``TypeError`` of the library, and not by one of jax, as in ``test_jit.py``."""
        for name in NEEDS_THE_MASKS:
            if name.split(',')[0] not in ('ufv_augmented_frame', 'ufv_compact_frame', 'uniform_minimal'):
                with self.subTest(name):
                    self.check_refusal(name)

    @unittest.expectedFailure
    def test_augmented_frame_refuses_traced_masks(self):
        """It hands them to ``np.asarray``, and the error is the one of jax."""
        self.check_refusal('ufv_augmented_frame')

    @unittest.expectedFailure
    def test_compact_frame_refuses_traced_masks(self):
        """As ``ufv_augmented_frame``."""
        self.check_refusal('ufv_compact_frame')

    @unittest.expectedFailure
    def test_uniform_minimal_refuses_traced_masks(self):
        """As ``ufv_augmented_frame``."""
        self.check_refusal('uniform_minimal')

    def check_refusal(self, name):
        import jax
        inputs, call = NEEDS_THE_MASKS[name]
        with self.assertRaises(TypeError) as caught:
            trace(call, [self.given[z] for z in inputs.split()])
        self.assertNotIsInstance(caught.exception, jax.errors.JAXTypeError)

    def test_every_public_function_is_here(self):
        here = {name.split(',')[0] for name in {**CALLS, **CONSTRUCTORS, **NEEDS_THE_MASKS}}
        prefixes = ('ut3', 'ufv_', 'utv_', 'uniform_')
        names = []
        for found in pkgutil.walk_packages(t3toolbox.backend.__path__, 't3toolbox.backend.'):
            module, last = importlib.import_module(found.name), found.name.split('.')[-1]
            for name in getattr(module, '__all__', []):
                f = getattr(module, name)
                if inspect.isfunction(f) and f.__module__ == module.__name__ and (
                        last.startswith(prefixes) or name.startswith(prefixes) or last == 'packing' or name.startswith('basic_uniform_')):
                    names.append(name)
        self.assertEqual([name for name in names if name not in here | set(NO_ROW)], [])
        self.assertEqual(sorted(name for name in here | set(NO_ROW) if name not in names), [])       # nor a row of what is gone


if __name__ == '__main__':
    unittest.main()
