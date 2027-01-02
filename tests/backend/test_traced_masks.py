# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Masks as data: a backend function that takes masks runs under ``jax.jit`` with the masks among the arguments, one compiled program serves every rank pattern at
one set of widths, and the numbers are those with masks on the host. Every function of the uniform algebra is here, or named with the reason why not."""
import importlib
import inspect
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
from t3toolbox.backend.base import common

SHAPE, N, n, r = (6, 6, 7), 8, 5, 5
RANKS = (((2, 2, 2), (1, 2, 2, 1)), ((3, 3, 4), (1, 3, 4, 1)), ((4, 4, 2), (1, 4, 2, 1)))      # three patterns at the widths n, r
GROUPS = ((0, 1), (2,))
LABELS = (0, 0, 1)

# taken with host masks only
NOT_TRACED = {
    'ut3_continuation_ranks': 'Python ints, a decision between fits',
    'ut3_to_t3': 'ragged cores have the ranks as sizes', 'ut3frame_to_t3frame': 'as ut3_to_t3', 'ut3tangent_to_t3tangent': 'as ut3_to_t3',
    'ut3coordinates_to_t3coordinates': 'as ut3_to_t3', 'ut3_corewise_from_t3': 'from ragged cores, whose ranks it compares',
    't3_to_ut3': 'takes no masks', 't3frame_to_ut3frame': 'takes no masks', 't3tangent_to_ut3tangent': 'takes no masks',
    'ut3_save': 'a file', 'ufv_save': 'a file', 'ufv_frame_save': 'a file', 'ufv_base_point_save': 'a file', 'ufv_coordinates_save': 'a file',
    'ut3_corewise_save': 'a file', 'ufv_coordinates_unit': 'the index is compared with the masks',
    'ufv_zero_point_frame': 'a constructor: sizes and masks, no array',
    'ut3_augment_masks': 'where the new slots go is decided on the host',
    'ufv_compact_frame': 'the slots are sorted on the host, and the ranks compared with the new widths',
}


def random_masks(rng, ranks, stack, legs=1):
    """Masks with gaps, but for the first Tucker modes, whose masks are one; ``legs``: the real slots of each boundary leg."""
    tucker, tt = ranks
    tt = (legs,) + tuple(tt[1:-1]) + (legs,)
    def rows(sizes, width):
        m = np.zeros((len(sizes),) + stack + (width,), dtype=bool)
        for index in np.ndindex(*m.shape[:-1]):
            m[index][rng.choice(width, sizes[index[0]], replace=False)] = True
        return m
    mn, mr = rows(tucker, n), rows(tt, r)
    mn[1] = mn[0]
    return mn, mr


def problem(k, stack=(), legs=1):
    """One rank pattern: a T3 with junk in its padding, its frame, and what the functions need besides."""
    rng = np.random.default_rng(k)
    masks = random_masks(rng, RANKS[k], stack, legs)
    d = len(SHAPE)
    B, G = rng.standard_normal((d,) + stack + (n, N)), rng.standard_normal((d,) + stack + (r, n, r))
    B[1] = B[0]                                                                      # tied
    frame, fm, centers = ufv_conversions.ut3_orthogonal_representations((B, G), SHAPE, masks)
    K = (2,)
    V, H = (rng.standard_normal((d,) + K + c.shape[1:]) for c in centers)
    other = random_masks(np.random.default_rng(k + 10), RANKS[(k + 1) % 3], stack, legs)
    other = other[0], np.concatenate([masks[1][:1], other[1][1:-1], masks[1][-1:]])          # a leg meets a leg of the same real slots
    ww = rng.standard_normal((d, 7, N))
    return dict(cores=(B, G), masks=masks, frame=frame, fm=fm, centers=centers, v=(V, H), x2=(G * 0.5, B)[::-1], masks2=other, ww=ww,
                c=rng.standard_normal((7,) + K + stack))


W = lambda q: ut3_masking.ut3_apply_masks(q['cores'], SHAPE, q['masks'])
FR = lambda q: ufv_masking.ufv_apply_frame_masks(q['frame'], SHAPE, q['fm'])
SFD = lambda q: sharing.ufv_shared_frame_data(q['frame'], q['centers'], SHAPE, q['fm'], GROUPS)
KM = lambda q: ufv_masking.ufv_coordinate_masks_over_stack(q['fm'], q['cores'][0].shape[1:-2], q['v'][0].shape[1:-2])
BOTH = (n, n, r, r)
CALLS = {
    # the masks themselves
    'ut3_apply_masks': W,
    'ut3_compact': lambda q: ut3_masking.ut3_compact(q['cores'], q['masks']),
    'ut3_make_masks': lambda q: ut3_masking.ut3_make_masks(*(m.sum(axis=-1) for m in q['masks']), n, r),
    'ut3_require_same_slots': lambda q: ut3_masking.ut3_require_same_slots(q['masks'][1][0], q['masks2'][1][0], 'a', 'b', 'c') or 0.0,
    'ut3_squash_tails_masks': lambda q: ut3_masking.ut3_squash_tails_masks(q['masks']),
    'ut3_reverse_masks': lambda q: ut3_masking.ut3_reverse_masks(q['masks']),
    'ut3_segment_masks': lambda q: ut3_masking.ut3_segment_masks(q['masks'], 1, 3),
    'ut3_concatenate_masks': lambda q: ut3_masking.ut3_concatenate_masks([ut3_masking.ut3_segment_masks(q['masks'], 0, 1), ut3_masking.ut3_segment_masks(q['masks'], 1)]),
    'ut3_direct_sum_masks': lambda q: ut3_masking.ut3_direct_sum_masks(q['masks'], q['masks2']),
    'ut3_kronecker_masks': lambda q: ut3_masking.ut3_kronecker_masks(q['masks'], q['masks2']),
    'ut3_direct_sum_stack_masks': lambda q: ut3_masking.ut3_direct_sum_stack_masks(ut3_masking.ut3_corewise_add_masks(q['masks'], (2,)), 0),
    'ut3_corewise_add_masks': lambda q: ut3_masking.ut3_corewise_add_masks(q['masks'], (2,)),
    'ut3_pushforward_masks': lambda q: ut3_masking.ut3_pushforward_masks(q['masks'], (2,)),
    'ut3_fixed_environment_masks': lambda q: ut3_masking.ut3_fixed_environment_masks(ut3_masking.ut3_pushforward_masks(q['masks'], (2,)), r),
    'ut3_widened_masks': lambda q: ut3_masking.ut3_widened_masks(q['masks'], 7, 8),
    'ut3_unstack_masks': lambda q: ut3_masking.ut3_unstack_masks(q['masks']),
    'ut3_stack_masks': lambda q: ut3_masking.ut3_stack_masks((q['masks'], q['masks2'])),
    'ufv_make_frame_masks': lambda q: ufv_masking.ufv_make_frame_masks(*(m.sum(axis=-1) for m in q['fm']), *(m.shape[-1] for m in q['fm'])),
    'ufv_coordinate_masks': lambda q: ufv_masking.ufv_coordinate_masks(q['fm']),
    'ufv_coordinate_masks_over_stack': KM,
    'ufv_corewise_coordinate_masks': lambda q: ufv_masking.ufv_corewise_coordinate_masks(q['masks']),
    'ufv_point_cores_masks': lambda q: ufv_masking.ufv_point_cores_masks(q['fm']),
    'ufv_apply_frame_masks': FR,
    'ufv_apply_coordinates_masks': lambda q: ufv_masking.ufv_apply_coordinates_masks(q['v'], SHAPE, KM(q)),
    'ufv_frame_reverse_masks': lambda q: ufv_masking.ufv_frame_reverse_masks(q['fm']),
    'ufv_squash_tails_masks': lambda q: ufv_masking.ufv_squash_tails_masks(q['fm']),
    'ufv_segment_masks': lambda q: ufv_masking.ufv_segment_masks(q['fm'], 1, 3),
    'ufv_concatenate_masks': lambda q: ufv_masking.ufv_concatenate_masks([ufv_masking.ufv_segment_masks(q['fm'], 0, 1), ufv_masking.ufv_segment_masks(q['fm'], 1)]),
    'ufv_widened_masks': lambda q: ufv_masking.ufv_widened_masks(q['fm'], 7, 8, 9, 10),
    'ufv_unstack_masks': lambda q: ufv_masking.ufv_unstack_masks(q['fm']),
    'ufv_stack_masks': lambda q: ufv_masking.ufv_stack_masks((q['fm'], q['fm'])),
    'ut3_corewise_frame_masks': lambda q: ufv_conversions.ut3_corewise_frame_masks(q['masks']),
    'ut3_narrowed': lambda q: ut3_operations.ut3_narrowed(ut3_operations.ut3_widened(W(q), 7, 8), ut3_masking.ut3_widened_masks(q['masks'], 7, 8), n, r),
    # a T3
    'ut3_down_orthogonalize_tucker_cores': lambda q: ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores(q['cores'], SHAPE, q['masks']),
    'ut3_up_orthogonalize_tt_cores': lambda q: ut3_orthogonalization.ut3_up_orthogonalize_tt_cores(q['cores'], SHAPE, q['masks']),
    'ut3_left_orthogonalize_tt_cores': lambda q: ut3_orthogonalization.ut3_left_orthogonalize_tt_cores(q['cores'], SHAPE, q['masks']),
    'ut3_right_orthogonalize_tt_cores': lambda q: ut3_orthogonalization.ut3_right_orthogonalize_tt_cores(q['cores'], SHAPE, q['masks']),
    'ut3_orthogonality_residual': lambda q: ut3_orthogonalization.ut3_orthogonality_residual(q['cores'], SHAPE, q['masks'], 'left'),
    'ut3svd': lambda q: ut3_svd.ut3svd(q['cores'], SHAPE, q['masks'], max_tucker_ranks=2, max_tt_ranks=2),
    'ut3svd, ranks of the masks': lambda q: ut3_svd.ut3svd(q['cores'], SHAPE, q['masks']),
    'ut3svd, shared': lambda q: ut3_svd.ut3svd(q['cores'], SHAPE, q['masks'], max_tucker_ranks=2, sharing=LABELS),
    'ut3_rank_adjustment_sweep': lambda q: ut3_svd.ut3_rank_adjustment_sweep(q['cores'], SHAPE, q['masks']),
    'ut3_rank_adjustment_sweep, shared': lambda q: ut3_svd.ut3_rank_adjustment_sweep(q['cores'], SHAPE, q['masks'], sharing=LABELS),
    'ut3_orthogonal_representations': lambda q: ufv_conversions.ut3_orthogonal_representations(q['cores'], SHAPE, q['masks']),
    'ut3_tie_tucker_factors': lambda q: sharing.ut3_tie_tucker_factors(q['cores'], SHAPE, q['masks'], LABELS),
    'ut3_sharing_residual': lambda q: sharing.ut3_sharing_residual(q['cores'], SHAPE, q['masks'], LABELS),
    'ut3_tucker_factors_shared': lambda q: sharing.ut3_tucker_factors_shared(q['cores'], SHAPE, q['masks'], LABELS),
    # a frame, and what stands at it
    'ufv_frame_orthogonality_residual': lambda q: ufv_operations.ufv_frame_orthogonality_residual(q['frame'], SHAPE, q['fm']),
    'ufv_centers_consistency_residual': lambda q: ufv_operations.ufv_centers_consistency_residual(q['frame'], q['centers'], SHAPE, q['fm']),
    'ufv_coordinates_sum_stack': lambda q: ufv_operations.ufv_coordinates_sum_stack(q['v'], SHAPE, KM(q), 0),
    'ufv_orthonormalized': lambda q: ufv_operations.ufv_orthonormalized(q['frame'], SHAPE, q['fm'], q['v']),
    'ufv_lift_factors': lambda q: ufv_operations.ufv_lift_factors(q['frame'], q['centers'], SHAPE, q['fm'], 1e-6),
    'ufv_tied_lift_factors': lambda q: ufv_operations.ufv_tied_lift_factors(q['frame'], q['centers'], SHAPE, q['fm'], 1e-6, SFD(q)),
    'ufv_shared_frame_data': lambda q: SFD(q).svd_s,
    'ufv_companion_centers': lambda q: sharing.ufv_companion_centers(q['centers'][1], q['fm'], GROUPS),
    'ufv_share_tucker_coordinates': lambda q: sharing.ufv_share_tucker_coordinates(q['v'], SHAPE, KM(q), SFD(q)),
    'ufv_share_tucker_coordinates_corewise': lambda q: sharing.ufv_share_tucker_coordinates_corewise(
        q['cores'], SHAPE, ufv_masking.ufv_corewise_coordinate_masks(q['masks']), GROUPS),
    'ufv_tied_coordinates_residual': lambda q: sharing.ufv_tied_coordinates_residual(q['v'], SHAPE, KM(q), SFD(q)),
    'utv_apply_masks': lambda q: utv_operations.utv_apply_masks(q['frame'], q['v'], SHAPE, q['fm']),
    'utv_to_ut3_masks': lambda q: utv_operations.utv_to_ut3_masks(q['fm'], (2,)),
    'utv_retract': lambda q: utv_operations.utv_retract(q['frame'], q['centers'], q['v'], SHAPE, q['fm']),
    'utv_corewise_inner': lambda q: utv_operations.utv_corewise_inner(q['v'], q['v'], SHAPE, KM(q), q['v'][0].ndim - 3),
    'utv_orthogonal_gauge_projection': lambda q: utv_operations.utv_orthogonal_gauge_projection(q['frame'], q['v'], SHAPE, q['fm']),
    'utv_orthogonal_gauge_projection, shared': lambda q: utv_operations.utv_orthogonal_gauge_projection(q['frame'], q['v'], SHAPE, q['fm'], SFD(q)),
    'utv_oblique_gauge_projection': lambda q: utv_operations.utv_oblique_gauge_projection(q['frame'], q['v'], SHAPE, q['fm']),
    'utv_gauge_residual': lambda q: utv_operations.utv_gauge_residual(q['frame'], q['v'], SHAPE, q['fm'], None),
    'utv_ut3_to_cotangent': lambda q: utv_operations.utv_ut3_to_cotangent(q['frame'], q['cores'], SHAPE, q['fm'], q['masks']),
    'utv_project_ut3_onto_tangent_space': lambda q: utv_operations.utv_project_ut3_onto_tangent_space(q['frame'], q['cores'], SHAPE, q['fm'], q['masks']),
    'utv_transport': lambda q: utv_operations.utv_transport(q['v'], q['frame'], q['frame'], SHAPE, q['fm'], q['fm']),
    'utv_corewise_lift': lambda q: utv_operations.utv_corewise_lift(
        utv_operations.utv_orthogonal_gauge_projection(q['frame'], q['v'], SHAPE, q['fm']),
        ufv_operations.ufv_lift_factors(q['frame'], q['centers'], SHAPE, q['fm'], 1e-6), SHAPE, q['fm']),
    # sampling, which takes cores that are masked already
    'ut3_apply': lambda q: ut3_sampling.ut3_apply(W(q), q['ww']),
    'utv_apply': lambda q: utv_sampling.utv_apply(*utv_operations.utv_apply_masks(q['frame'], q['v'], SHAPE, q['fm']), q['ww']),
    'utv_probe': lambda q: utv_sampling.utv_probe(*utv_operations.utv_apply_masks(q['frame'], q['v'], SHAPE, q['fm']), q['ww']),
    'utv_apply_transpose': lambda q: utv_sampling.utv_apply_transpose(FR(q), q['ww'], q['c']),
    'ut3_norm': lambda q: ut3_linalg.ut3_norm(W(q), SHAPE),
}


@unittest.skipUnless(common.jax_available, 'jax not available')
class TestTracedMasks(unittest.TestCase):

    @staticmethod
    def agree(got, want):
        return len(got) == len(want) and all(np.shape(a) == np.shape(b) and np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=1e-9)
                                             for a, b in zip(got, want))

    def check(self, stack, legs=1):
        import jax
        problems = [problem(k, stack, legs) for k in range(len(RANKS))]
        x64 = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        self.addCleanup(jax.config.update, 'jax_enable_x64', x64)
        to_jax = lambda tree: jax.tree_util.tree_map(jax.numpy.asarray, tree)
        for name, call in CALLS.items():
            if name == 'ut3_unstack_masks' and stack == ():
                continue
            with self.subTest(name):
                traces = []
                traced = jax.jit(lambda q: (traces.append(1), call(q))[1])
                for q in problems:
                    masks = {k: v for k, v in q.items() if k in ('masks', 'fm', 'masks2')}
                    rest = to_jax({k: v for k, v in q.items() if k not in masks})
                    got = jax.tree_util.tree_leaves(traced(to_jax(q)))
                    want = jax.tree_util.tree_leaves(call({**rest, **masks}))
                    if not self.agree(got, want):          # compiled, an SVD may give a vector with the other sign: compare with host masks compiled too
                        want = jax.tree_util.tree_leaves(jax.jit(lambda q: call({**q, **masks}))(rest))
                    self.assertTrue(self.agree(got, want))
                self.assertEqual(len(traces), 1)                                       # one program for the three rank patterns

    def test_one_program_for_every_rank_pattern(self):
        self.check(())

    def test_a_stack_of_points_and_wide_legs(self):
        self.check((2,), legs=2)

    def test_every_function_that_takes_masks_is_here(self):
        """Augmented frames and the backend of fitting are to come."""
        named = {k.split(',')[0] for k in CALLS} | set(NOT_TRACED)
        for module in ('sharing', 'ufv_conversions', 'ufv_masking', 'ufv_operations', 'ut3_conversions', 'ut3_masking', 'ut3_operations', 'ut3_orthogonalization',
                       'ut3_svd', 'utv_operations'):
            module = importlib.import_module('t3toolbox.backend.algebra.' + module)
            for name in module.__all__:
                f = getattr(module, name)
                if inspect.isfunction(f) and f.__module__ == module.__name__ and (name.endswith('_masks') or {'masks', 'frame_masks', 'mask_x', 'old_masks'} & set(
                        inspect.signature(f).parameters)):
                    self.assertTrue(name in named or name in ('utv_corewise_lift_transpose',), name)


if __name__ == '__main__':
    unittest.main()
