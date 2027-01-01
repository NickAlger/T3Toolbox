# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``t3toolbox.uniform`` with the masks as arguments of ``jax.jit``: one compiled program serves every rank pattern at one set of widths, and the numbers are those
of the call outside. Every public function that takes masks is here, or named with the reason why not."""
import inspect
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.uniform as ut3
from t3toolbox.backend.base import common

SHAPE = (6, 6, 7)
RANKS = (((2, 2, 2), (1, 2, 2, 1)), ((3, 3, 4), (1, 3, 4, 1)), ((4, 4, 2), (1, 4, 2, 1)))
SHARING = (0, 0, 1)

NOT_TRACED = {
    'to_t3': 'ragged', 'to_t3frame': 'ragged', 'to_t3basepoint': 'ragged', 'to_t3tangent': 'ragged', 'to_t3cotangent': 'ragged', 'save': 'a file',
    'from_t3corewisetangent': 'from ragged cores, whose ranks it compares', 'from_t3corewisecotangent': 'as from_t3corewisetangent',
    'to_t3corewisetangent': 'ragged', 'to_t3corewisecotangent': 'ragged', 'random_orthogonal_frame_like': 'draws on the host, once for each compilation',
    'tangent_unit': 'the index is compared with the masks',
    'continuation_ranks': 'Python ints, a decision between fits', 'augmented_base_point': 'the completion is drawn on the host, by the ranks',
    'corewise_equal': 'a Python bool', 'data_size': 'a Python int', 'tangent_space_dimension': 'a Python int',
    'frame_has_tangent_space_ranks': 'compares dimensions, Python ints',
}


def problem(k):
    np.random.seed(k)
    x, m = ut3.randn(SHAPE, *RANKS[k])
    x, m = x.widened(5, 5), m.widened(5, 5)
    x = ut3.UT3Supercores(x.tucker_supercore[[0, 0, 2]], x.tt_supercore, SHAPE)                                 # tied
    p, fm = ut3.orthogonal_representations(x, m)
    v = ut3.gauged(ut3.MANIFOLD.randn(p.frame, fm), fm)
    ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in SHAPE])
    c = np.random.randn(4)
    return dict(x=x, m=m, p=p, fm=fm, v=v, g=ut3.UT3CotangentSupercores(p.frame, v.coordinates), d=ut3.COREWISE.randn(x, m), ww=ww, c=c,
                index=np.stack([np.random.randint(N, size=4) for N in SHAPE]))


MAN, CORE = ut3.shared(ut3.MANIFOLD, SHARING), ut3.shared(ut3.COREWISE, SHARING)
PC = lambda q: ut3.PackedVectors.pack([np.ones((4, N)) for N in SHAPE])
CO = lambda q: ut3.apply_corewise_transpose(q['x'], q['ww'], q['c'], q['m'])
CALLS = {
    **{name: (lambda q, f=getattr(ut3, name): f(q['x'], q['m'])) for name in (
        'apply_masks', 'to_dense', 'norm', 'sum', 'squash_tails', 'down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores', 'left_orthogonalize_tt_cores',
        'right_orthogonalize_tt_cores', 'is_left_orthogonal', 'is_right_orthogonal', 't3svd', 'rank_adjustment_sweep', 'orthogonal_representations',
        't3svd_orthogonal_representations', 'minimal_ranks', 'has_minimal_ranks')},
    't3svd, capped': lambda q: ut3.t3svd(q['x'], q['m'], max_tucker_ranks=2, max_tt_ranks=2),
    'inner': lambda q: ut3.inner(q['x'], q['x'], q['m'], q['m']),
    'allclose': lambda q: ut3.allclose(q['x'], 2.0 * q['x'], q['m'], q['m']),
    'has_shared_tucker_factors': lambda q: ut3.has_shared_tucker_factors(q['x'], q['m'], SHARING),
    'oversampled_ranks': lambda q: ut3.oversampled_ranks(q['x'], q['m'], 1),
    'resize': lambda q: ut3.resize(q['x'], q['m'], (3, 3, 5), (1, 5, 4, 1)),
    'base_point_at_augmented_frame': lambda q: ut3.base_point_at_augmented_frame(q['p'], q['p'].frame, q['fm'], q['fm']),
    'entries': lambda q: ut3.entries(q['x'], q['index'], q['m']),
    'apply': lambda q: ut3.apply(q['x'], q['ww'], q['m']),
    'probe': lambda q: ut3.probe(q['x'], q['ww'], q['m']),
    # frames, points, vectors
    **{name: (lambda q, f=getattr(ut3, name): f(q['p'], q['fm'])) for name in (
        'base_point_to_ut3', 'base_point_consistency_residual', 'base_point_is_consistent', 'base_point_squash_tails',
        'base_point_orthonormalized')},
    'base_point_allclose': lambda q: ut3.base_point_allclose(q['p'], q['p'], q['fm']),
    **{name: (lambda q, f=getattr(ut3, name): f(q['p'].frame, q['fm'])) for name in (
        'frame_apply_masks', 'frame_orthogonality_residual', 'frame_is_orthogonal', 'frame_orthonormal_ranks',
        'frame_has_orthonormal_ranks', 'frame_minimal_ranks', 'frame_has_minimal_ranks',
        'frame_squash_tails', 'frame_orthonormalized')},
    'frame_allclose': lambda q: ut3.frame_allclose(q['p'].frame, q['p'].frame, q['fm']),
    **{name: (lambda q, f=getattr(ut3, name): f(q['v'], q['fm'])) for name in (
        'tangent_apply_masks', 'tangent_squash_tails', 'tangent_to_ut3', 'tangent_to_ut3_fixed_environment', 'tangent_to_dense', 'gauged', 'gauge_residual', 'is_gauged',
        'tangent_coordinate_norm', 'normalized', 'tangent_orthonormalized')},
    **{name: (lambda q, f=getattr(ut3, name): f(q['v'], q['v'], q['fm'])) for name in ('tangent_add', 'tangent_coordinate_dot', 'tangent_allclose')},
    'stack_tangents': lambda q: ut3.stack_tangents((q['v'], q['v']), q['fm']),
    'tangent_pair': lambda q: ut3.tangent_pair(q['g'], q['v'], q['fm']),
    'cotangent_coordinate_dot': lambda q: ut3.cotangent_coordinate_dot(q['g'], q['v'], q['fm']),
    'ambient_to_cotangent': lambda q: ut3.ambient_to_cotangent(q['p'].frame, q['x'], q['fm'], q['m']),
    'cotangent_add': lambda q: ut3.cotangent_add(q['g'], q['g'], q['fm']),
    'cotangent_allclose': lambda q: ut3.cotangent_allclose(q['g'], q['g'], q['fm']),
    'tangent_entries': lambda q: ut3.tangent_entries(q['v'], q['index'], q['fm']),
    'tangent_apply': lambda q: ut3.tangent_apply(q['v'], q['ww'], q['fm']),
    'tangent_probe': lambda q: ut3.tangent_probe(q['v'], q['ww'], q['fm']),
    'tangent_entries_transpose': lambda q: ut3.tangent_entries_transpose(q['p'].frame, q['index'], q['c'], q['fm']),
    'tangent_apply_transpose': lambda q: ut3.tangent_apply_transpose(q['p'].frame, q['ww'], q['c'], q['fm']),
    'tangent_probe_transpose': lambda q: ut3.tangent_probe_transpose(q['p'].frame, q['ww'], PC(q), q['fm']),
    # the core space
    'corewise_apply_masks': lambda q: ut3.corewise_apply_masks(q['d'], q['m']),
    'coordinate_dot': lambda q: ut3.coordinate_dot(q['d'], q['d'], q['m']),
    'coordinate_norm': lambda q: ut3.coordinate_norm(q['d'], q['m']),
    'corewise_allclose': lambda q: ut3.corewise_allclose(q['d'], 2.0 * q['d'], q['m']),
    'pair': lambda q: ut3.pair(CO(q), q['d'], q['m']),
    'pushforward': lambda q: ut3.pushforward(q['x'], q['d'], q['m']),
    'pushforward_fixed_environment': lambda q: ut3.pushforward_fixed_environment(q['x'], q['d'], q['m']),
    'entries_corewise_tangent': lambda q: ut3.entries_corewise_tangent(q['x'], q['index'], q['d'], q['m']),
    'apply_corewise_tangent': lambda q: ut3.apply_corewise_tangent(q['x'], q['ww'], q['d'], q['m']),
    'probe_corewise_tangent': lambda q: ut3.probe_corewise_tangent(q['x'], q['ww'], q['d'], q['m']),
    'entries_corewise_transpose': lambda q: ut3.entries_corewise_transpose(q['x'], q['index'], q['c'], q['m']),
    'apply_corewise_transpose': CO,
    'probe_corewise_transpose': lambda q: ut3.probe_corewise_transpose(q['x'], q['ww'], PC(q), q['m']),
    'entries_corewise_hessian': lambda q: ut3.entries_corewise_hessian(q['x'], q['index'], q['c'], q['d'], q['m']),
    'apply_corewise_hessian': lambda q: ut3.apply_corewise_hessian(q['x'], q['ww'], q['c'], q['d'], q['m']),
    'probe_corewise_hessian': lambda q: ut3.probe_corewise_hessian(q['x'], q['ww'], PC(q), q['d'], q['m']),
    # the geometries
    'MANIFOLD.riesz': lambda q: ut3.MANIFOLD.riesz(q['g'], q['fm']),
    'MANIFOLD.inner': lambda q: ut3.MANIFOLD.inner(q['v'], q['v'], q['fm']),
    'MANIFOLD.retract': lambda q: ut3.MANIFOLD.retract(q['p'], q['v'], q['fm']),
    'MANIFOLD.project_ambient': lambda q: ut3.MANIFOLD.project_ambient(q['p'].frame, q['x'], q['fm'], q['m']),
    'MANIFOLD.transport': lambda q: ut3.MANIFOLD.transport(q['v'], q['p'].frame, q['fm'], q['fm']),
    'shared MANIFOLD.base_point': lambda q: MAN.base_point(q['x'], q['m']),
    'shared MANIFOLD.riesz': lambda q: MAN.riesz(q['p'], q['g'], q['fm']),
    'shared MANIFOLD.retract': lambda q: MAN.retract(q['p'], MAN.riesz(q['p'], q['g'], q['fm']), q['fm']),
    'COREWISE.retract': lambda q: ut3.COREWISE.retract(q['x'], q['d'], q['m']),
    'shared COREWISE.riesz': lambda q: CORE.riesz(CO(q), q['m']),
}


@unittest.skipUnless(common.jax_available, 'jax not available')
class TestMasksAsArguments(unittest.TestCase):

    def test_one_program_for_every_rank_pattern(self):
        import jax
        x64 = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        self.addCleanup(jax.config.update, 'jax_enable_x64', x64)
        problems = [problem(k) for k in range(len(RANKS))]
        close = lambda a, b: len(a) == len(b) and all(np.shape(s) == np.shape(t) and np.allclose(np.asarray(s, dtype=float), np.asarray(t, dtype=float),
                                                                                                rtol=1e-9, atol=1e-9) for s, t in zip(a, b))
        leaves, to_jax = jax.tree_util.tree_leaves, lambda t: jax.tree_util.tree_map(jax.numpy.asarray, t)
        for name, call in CALLS.items():
            with self.subTest(name):
                traces = []
                compiled = jax.jit(lambda q: (traces.append(1), call(q))[1])
                for q in problems:
                    masks = {k: q[k] for k in ('m', 'fm')}
                    rest = to_jax({k: v for k, v in q.items() if k not in masks})
                    got, want = leaves(compiled(to_jax(q))), leaves(call({**rest, **masks}))
                    if not close(got, want):                               # compiled, an SVD may give a vector with the other sign
                        want = leaves(jax.jit(lambda r: call({**r, **masks}))(rest))
                    self.assertTrue(close(got, want))
                self.assertEqual(len(traces), 1)

    def test_every_function_that_takes_masks_is_here(self):
        named = {k.split(',')[0] for k in CALLS} | set(NOT_TRACED)
        for name in ut3.__all__:
            f = getattr(ut3, name)
            if inspect.isfunction(f) and {'masks', 'x_masks'} & set(inspect.signature(f).parameters):
                self.assertIn(name, named)

    def test_what_needs_the_values_says_so(self):
        import jax
        q = problem(0)
        for call in (lambda m: ut3.to_t3(q['x'], m), lambda m: ut3.to_t3frame(q['p'].frame, q['fm'].segment() if m is None else ut3.UT3FrameMasks(
                m.tucker_edge_mask, m.tucker_edge_mask, m.tt_edge_mask, m.tt_edge_mask)),
                     lambda m: ut3.continuation_ranks(q['x'], m), lambda m: ut3.augmented_base_point(q['x'], m, (2, 2, 2), (1, 2, 2, 1), (5, 5, 5, 5))):
            with self.assertRaisesRegex(TypeError, 'traced value.*Call it outside jax.jit, or close over the masks'):
                jax.jit(call)(q['m'])

    def test_masks_of_a_compiled_function(self):
        """They come back on jax, and serve the functions outside, the ragged conversions and comparison by value among them."""
        import jax
        q = problem(1)
        y, m = jax.jit(ut3.t3svd)(q['x'], q['m'])[:2]
        self.assertIsInstance(m, ut3.UT3Masks)
        self.assertEqual(m, ut3.UT3Masks(*map(np.asarray, m.data)))
        self.assertEqual(ut3.to_t3(y, m).tt_ranks, tuple(np.asarray(m.tt_ranks)))
        self.assertEqual(repr(m), repr(ut3.UT3Masks(*map(np.asarray, m.data))))
        constants = []
        f = jax.jit(lambda x, m: (constants.append(1), ut3.norm(x, m))[1], static_argnums=1)
        for masks in (q['m'], ut3.UT3Masks(*q['m'].data), problem(2)['m']):
            f(q['x'], masks)
        self.assertEqual(len(constants), 2)                                 # static: a program for each set of ranks, by value


if __name__ == '__main__':
    unittest.main()
