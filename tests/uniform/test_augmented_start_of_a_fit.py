# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``fitting.augmented_start`` on ``ut3.MANIFOLD`` and ``ut3.shared(ut3.MANIFOLD, labels)``: the start of a fit that continues at higher ranks.

A fit has reached a point ``x`` with the tensor ``X``. The start is the same tensor at larger ranks: a base point ``(p, masks)`` whose orthonormal frame has room for
new directions. They are first random, and then turned towards the gradient of the misfit, ``grad f(X)``, by alignment passes. A pass is a step as
``test_alignment.py`` defines it (``assert_step``), with the tensor

    Z  =  the orthogonal projection of  grad f(X)  onto the tangent space at the frame of the pass,

with shared factors the space of the tied vectors. The objective ``f`` is a quadratic function of the dense tensor, from ``test_local_model.py``.
A fit has boundary legs of size 1, a limitation.
"""
import functools
import types
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.fitting as fitting
import t3toolbox.manifold as older_manifold
import t3toolbox.optimizers as optimizers
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from test_alignment import STORES, assert_step, bases
from test_local_model import LeastSquares, random_batch, tensor, with_junk
from test_shared_retract_project_transport import projected, tangent_space

n, r = 5, 4                                                             # the padded widths of x
AAB = (0, 0, 1)
OLD, OLD_RANKS = ((2, 3, 2), (1, 2, 2, 1)), ((2, 3, 2), (2, 3, 2), (1, 2, 2, 1), (1, 2, 2, 1))              # the ranks of x, and those of D, U, L, R in its frame
NEW, NEW_RANKS = ((3, 4, 3), (1, 3, 3, 1)), ((3, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1))
ZERO, ZERO_RANKS = ((0, 0, 0), (1, 0, 0, 1)), ((0, 0, 0), (0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1))

CASES = {
    'entries':       dict(kind='entries', W=(60,)),
    'applies, jets': dict(kind='apply', W=(20, 2), order=(2,), weights=('block', 'full')),
    # Modes 0 and 1 share a factor of 4 directions. Between bonds of 1 and 2 mode 0 alone has 2, so its up edge is narrower than its down edge.
    'shared, jets':  dict(kind='probe', W=(8,), order=(1,), weights=('full',), sharing=AAB, shape=(6, 6, 4), old=((4, 4, 2), (1, 2, 2, 1)), new=((5, 5, 3), (1, 3, 3, 1)),
                          old_ranks=((4, 4, 2), (2, 4, 2), (1, 2, 2, 1), (1, 2, 2, 1)), new_ranks=((5, 5, 3), (3, 5, 3), (1, 3, 3, 1), (1, 3, 3, 1))),
}
# x has bond 1 of rank 3 beside a mode of Tucker rank 1 and a bond of 2: its tensor needs n = (2, 1, 2), r = (1, 2, 2, 1)
NOT_MINIMAL = dict(kind='probe', W=(8,), old=((3, 1, 2), (1, 3, 2, 1)), new=((3, 2, 2), (1, 3, 2, 1)), new_ranks=((3, 2, 2), (3, 2, 2), (1, 3, 2, 1), (1, 3, 2, 1)))
FROM_ZERO = dict(kind='entries', W=(60,), old=ZERO, old_ranks=ZERO_RANKS)
ABOVE_THE_MODES = dict(kind='entries', W=(60,), old=((5, 3, 2), (1, 2, 2, 1)))         # mode 0 has size 4; its Tucker rank is reduced to 2


def random_x(rng, shape=(4, 5, 6), ranks=OLD, sharing=None, **options):
    """A random T3 ``(x, masks)`` with legs of size 1, gaps between its real slots and junk in its padding, tied under ``sharing``."""
    x, masks = ref.random_t3(rng, shape, **{**dict(n=n, r=r, tucker_ranks=ranks[0], tt_ranks=ranks[1], junk=1.0), **options})
    if sharing is not None:
        x, masks = ref.tied(x, masks, sharing)
    return ut3.UT3Supercores(*with_junk(rng, x.supercores, ref.real_slots(shape, x.N, masks)), shape), masks


def fit(kind, W, order=(), weights=(), sharing=None, shape=(4, 5, 6), old=OLD, new=NEW, old_ranks=OLD_RANKS, new_ranks=NEW_RANKS, target=None, seed=0):
    """A point, random data that it does not fit, and the ranks to go to. ``target``: ranks, and the data are entries of a random T3 of these. ``start(**options)`` is the
    start, ``X`` the tensor of the point, and ``gradient`` that of the misfit there."""
    rng = np.random.default_rng(seed)
    x, masks = random_x(rng, shape, old, sharing)
    batch = random_batch(rng, kind, x, W, order, (), weights, size=10.0)
    if target is not None:
        batch.y[:] = ref.dense(*random_x(rng, shape, target))[tuple(i % N for i, N in zip(batch.sample, shape))]
    geometry = ut3.MANIFOLD if sharing is None else ut3.shared(ut3.MANIFOLD, sharing)
    X = ref.dense(x, masks)
    return types.SimpleNamespace(x=x, masks=masks, batch=batch, geometry=geometry, sharing=sharing, X=X, new=new, old_ranks=old_ranks, new_ranks=new_ranks,
                                 gradient=LeastSquares(kind, batch, shape).gradient(X),
                                 start=functools.partial(fitting.augmented_start, geometry, batch, (x, masks), *new))


def tensors_of_the_centers(p, masks):
    """The tensor of a base point as each of its ``2d`` centers gives it: the chain with that center in its place."""
    (D, U, L, R), (V, H) = ref.frame_blocks(p.frame, masks), ref.coordinate_blocks(p, masks)
    return [tensor((D, L[:i] + [H[i]] + R[i + 1:])) for i in range(p.d)] + [tensor((D[:i] + [V[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:])) for i in range(p.d)]


def assert_start(it, p, masks):
    """``(p, masks)`` is the point of the fit, at an orthonormal frame of the ranks and the widths asked for, whose legs are those of ``x``. As every center gives the tensor,
    each basis of the frame holds what the old one had. With shared factors the down cores are tied."""
    for T in tensors_of_the_centers(p, masks):
        assert_close(T, it.X, scale=max(1.0, np.abs(it.X).max()))
    for A in bases(ref.frame_blocks(p.frame, masks)).values():
        assert_close(A.T @ A, np.eye(A.shape[1]), scale=1.0)
    for mask, ranks, width in zip(masks.data, it.new_ranks, (n, n, r, r)):
        np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
        assert mask.shape[-1] == width
    assert (p.frame.nD, p.frame.nU, p.frame.rL, p.frame.rR, p.frame.N) == (n, n, r, r, it.x.N)
    np.testing.assert_array_equal(masks.frame_left_mask[0], it.masks.tt_edge_mask[0])
    np.testing.assert_array_equal(masks.frame_right_mask[-1], it.masks.tt_edge_mask[-1])
    if it.sharing is not None:
        D = ref.frame_blocks(p.frame, masks)[0]
        for D_i, label in zip(D, it.sharing):
            assert_close(D_i, D[it.sharing.index(label)])


def captured(it, p, masks):
    """The projection of the gradient of the misfit onto the tangent space at ``(p, masks)``, with both legs open."""
    space = tangent_space(p, masks, (), range(p.d) if it.sharing is None else it.sharing)
    return projected(space, it.gradient)[None, ..., None]


def assert_pass(it, before, after, movement, update=STORES):
    """``after`` is what one pass makes of the start ``before``."""
    assert_step(ref.frame_blocks(before[0].frame, before[1]), ref.frame_blocks(after[0].frame, after[1]), captured(it, *before), it.old_ranks, movement, update, it.sharing)


class TestAugmentedStart(unittest.TestCase):
    def test_result(self):
        """The tensor of ``x``, at an orthonormal frame of the ranks asked for."""
        one_mode = dict(kind='apply', W=(9,), shape=(5,), old=((1,), (1, 1)), new=((1,), (1, 1)), new_ranks=((1,), (1,), (1, 1), (1, 1)))
        same = dict(kind='entries', W=(60,), new=OLD, new_ranks=OLD_RANKS)
        for name, case in {**CASES, 'ranks that are not minimal': NOT_MINIMAL, 'Tucker ranks above the modes': ABOVE_THE_MODES, 'no rank grows': same,
                           'one mode': one_mode}.items():
            with self.subTest(name):
                it = fit(**case)
                cap = 10 if name == 'entries' else 3                                                    # 10 is the default
                (p, masks), movements, seconds = it.start(**{} if cap == 10 else dict(max_passes=cap))
                assert_start(it, p, masks)
                self.assertLessEqual(len(movements), cap)
                self.assertEqual(len(movements) > 0, name not in ('no rank grows', 'one mode'))         # else there is nothing to turn
                self.assertTrue(all(type(m) is float for m in movements + (seconds,)))
                self.assertGreater(seconds, 0.0)

    def test_from_the_zero_tensor(self):
        """The centers are zero, and the frame is orthonormal, of the ranks asked for: from a T3 of rank zero at every edge or at some,
        and from cores that are zero."""
        for name, case in [('rank zero', FROM_ZERO), ('rank zero, shared', dict(CASES['shared, jets'], old=ZERO)),
                           ('a Tucker rank of zero', dict(FROM_ZERO, old=((2, 0, 2), (1, 2, 2, 1)))), ('a TT rank of zero', dict(FROM_ZERO, old=((2, 3, 2), (1, 0, 2, 1)))),
                           ('zero cores', dict(FROM_ZERO, old=((1, 1, 1), (1, 1, 1, 1))))]:
            with self.subTest(name):
                it = fit(**case)
                for B in it.x.supercores if name == 'zero cores' else ():
                    B[:] = 0.0
                it.X = np.zeros(it.x.shape)
                (p, masks), _, _ = it.start(max_passes=3)
                assert_start(it, p, masks)
                for center in sum(ref.coordinate_blocks(p, masks), []):
                    assert_close(center, np.zeros(center.shape), scale=1.0)

    def test_without_masks(self):
        """``None``: every slot is real. With legs of size 1 that is a point of rank 1 at every edge."""
        rng = np.random.default_rng(0)
        ones = (1, 1, 1), (1, 1, 1, 1)
        x, masks = random_x(rng, ranks=ones, n=1, r=1)
        (p, frame_masks), movements, _ = fitting.augmented_start(ut3.MANIFOLD, random_batch(rng, 'entries', x, (20,)), (x, None), *ones)
        self.assertEqual(movements, ())
        for T in tensors_of_the_centers(p, frame_masks):
            assert_close(T, ref.dense(x, masks))

    def test_passes(self):
        """Without oversampling the passes run at the target ranks, and ``max_passes=k + 1`` makes one pass more than ``max_passes=k``: a step with the projection of the gradient at
        the frame reached so far. All stores are turned in the first, and then D, L and U, R in turn; or all in each with ``alternate=False``."""
        for name, options, updates in [('applies, jets', {}, [STORES, 'DL', 'UR', 'DL']), ('shared, jets', {}, [STORES, 'DL', 'UR']),
                                       ('entries', dict(alternate=False), [STORES] * 3), ('from the zero tensor', {}, [STORES, 'DL'])]:
            it = fit(**{**CASES, 'from the zero tensor': FROM_ZERO}[name])
            before, _, _ = it.start(max_passes=0)
            for k, update in enumerate(updates):
                with self.subTest(name, passes=k + 1):
                    after, movements, _ = it.start(max_passes=k + 1, oversampling=0, tol=0.0, **options)
                    self.assertEqual(len(movements), k + 1)
                    assert_pass(it, before, after, movements[k], tuple(update))
                    before = after

    def test_no_passes(self):
        """``max_passes=0``: new directions that are random and depend on the seed, not on the data."""
        for name, case in CASES.items():
            with self.subTest(name):
                it = fit(**case)
                one, again, other = (it.start(max_passes=0, seed=seed) for seed in (1, 1, 2))
                it.batch = random_batch(np.random.default_rng(7), case['kind'], it.x, case['W'], case.get('order', ()))
                other_data = fitting.augmented_start(it.geometry, it.batch, (it.x, it.masks), *it.new, max_passes=0, seed=1)
                spaces = []
                for start, movements, _ in (one, again, other_data, other):
                    self.assertEqual(movements, ())
                    assert_start(it, *start)
                    spaces.append({key: A @ A.T for key, A in bases(ref.frame_blocks(start[0].frame, start[1])).items()})
                for key in [(store, i) for store, i in spaces[0] if (store, i) not in (('L', 0), ('R', it.x.d), ('L', it.x.d), ('R', 0))]:
                    assert_close(spaces[1][key], spaces[0][key])
                    assert_close(spaces[2][key], spaces[0][key])
                    self.assertGreater(np.abs(spaces[3][key] - spaces[0][key]).max(), 1e-3)

    def test_seed(self):
        """The passes begin at the start without a hint for that seed."""
        it = fit(**CASES['entries'])
        before, _, _ = it.start(max_passes=0, seed=5)
        after, movements, _ = it.start(max_passes=1, oversampling=0, seed=5)
        assert_pass(it, before, after, movements[0])

    def test_schedule(self):
        """With a ``tol`` above every movement the loop stops as soon as it may: after the oversampled passes, one that lowers the ranks, and one pair; or no pair, with
        ``alternate=False``. There are no oversampled passes without oversampling. ``max_passes`` counts them all."""
        it = fit(**CASES['entries'])
        for options, passes in [(dict(oversampled_passes=3), 3 + 1 + 2), (dict(oversampled_passes=0), 1 + 2), (dict(oversampled_passes=3, oversampling=0), 1 + 2),
                                (dict(oversampled_passes=3, alternate=False), 3 + 1), (dict(oversampled_passes=3, max_passes=2), 2)]:
            with self.subTest(**options):
                start, movements, _ = it.start(tol=100.0, **options)
                self.assertEqual(len(movements), passes)
                assert_start(it, *start)

    def test_oversampling(self):
        """At ranks one above the target there is more to choose from than at the target, and less than at five above: three different frames after two passes."""
        it = fit(**CASES['entries'])
        D = [bases(ref.frame_blocks(p.frame, masks))['D', 1] for (p, masks), _, _ in (it.start(max_passes=2, oversampling=k) for k in (0, 1, 5))]
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            self.assertGreater(np.abs(D[a] @ D[a].T - D[b] @ D[b].T).max(), 1e-3)

    def test_fixed_point(self):
        """Run to a small tolerance, one more step at the result moves nothing."""
        it = fit(**CASES['shared, jets'], seed=1)
        start, movements, _ = it.start(tol=1e-9, max_passes=2000)
        self.assertLess(len(movements), 2000)
        assert_pass(it, start, start, 0.0)

    def test_plan(self):
        """The plan says how the samples are run through, and not what is computed. It reaches the engine, which refuses a chunk of -1 axes."""
        it = fit(**CASES['applies, jets'])
        (p, masks), (q, q_masks) = (it.start(max_passes=3, plan=plan)[0] for plan in (None, fitting.Plan(chunk_ndim=1)))
        F, G = bases(ref.frame_blocks(p.frame, masks)), bases(ref.frame_blocks(q.frame, q_masks))
        for key in F:
            assert_close(G[key] @ G[key].T, F[key] @ F[key].T, rtol=1e-7, scale=1.0)                    # as in assert_step: a small gap costs digits
        with self.assertRaises(ValueError):
            it.start(max_passes=1, plan=fitting.Plan(chunk_ndim=-1))


LOW_RANK_DATA = dict(kind='entries', W=(400,), shape=(7, 8, 9), target=NEW)


class TestWhatThePassesBuy(unittest.TestCase):
    def test_observation_more_of_the_gradient(self):
        """AN OBSERVATION on one instance, and not a theorem: the tangent space at the aligned frame holds more of the gradient of the misfit than that at the start without a hint.

        The passes go to a stationary point of that quantity, not to a maximum, and which one depends on the start and the schedule (``docs/aligned_augmented_frame.md``). It is
        kept because nothing else would notice if the loop as a whole stopped improving a frame while each pass still did what a pass is."""
        it = fit(**LOW_RANK_DATA)
        without, aligned = (np.linalg.norm(captured(it, *it.start(**options)[0])) for options in (dict(max_passes=0), {}))
        self.assertGreater(aligned, 1.5 * without)

    def test_observation_at_the_zero_tensor(self):
        """The same observation from the zero tensor, on one instance: the aligned frame holds no less of the gradient there."""
        it = fit(**{**LOW_RANK_DATA, **FROM_ZERO, 'W': (400,)})
        without, aligned = (np.linalg.norm(captured(it, *it.start(**options)[0])) for options in (dict(max_passes=0), {}))
        self.assertGreaterEqual(aligned, without)

    def test_a_fit_of_growing_rank(self):
        """Newton's method from aligned starts of growing rank, the first at the zero tensor, finds a tensor of low rank from its exact data."""
        rng = np.random.default_rng(7)
        target = ref.dense(*random_x(rng))
        target = target / np.linalg.norm(target)
        x, masks = random_x(rng, ranks=ZERO)
        sample = ref.random_vectors(rng, x.shape, x.N, (120,))
        batch = fitting.ApplyBatch((), sample, np.einsum('ijk,wi,wj,wk->w', target, *(w[:, :N] for w, N in zip(sample.array, x.shape))))
        for ranks, options in [(((1, 1, 1), (1, 1, 1, 1)), dict(max_newton=4)), (OLD, dict(gtol_rel=1e-6))]:
            start, _, _ = fitting.augmented_start(ut3.MANIFOLD, batch, (x, masks), *ranks)
            (x, masks), _ = optimizers.newton_cg(ut3.MANIFOLD, batch, ut3.base_point_to_ut3(*start), start_base_point=start, **options)
        assert_close(ref.dense(x, masks), target, rtol=1e-5)


class TestRefusals(unittest.TestCase):
    def test_ranks_above_the_widths(self):
        """The arrays keep their widths, 5 and 4 here: a rank of that size fits, and one more is refused."""
        it = fit(**CASES['entries'], shape=(5, 6, 7))
        start = functools.partial(fitting.augmented_start, it.geometry, it.batch, (it.x, it.masks), max_passes=0)
        start((4, 5, 4), (1, 4, 4, 1))
        for name, ranks in [('Tucker', ((4, 6, 4), (1, 4, 4, 1))), ('TT', ((4, 5, 5), (1, 4, 5, 1)))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'augmented_start'):
                start(*ranks)

    def test_ranks_below_those_of_x(self):
        """Only the Tucker rank of mode 1 is below."""
        it = fit(**CASES['entries'])
        with self.assertRaises(ValueError):
            fitting.augmented_start(it.geometry, it.batch, (it.x, it.masks), (3, 2, 3), (1, 3, 3, 1), max_passes=0)

    def test_ranks_that_no_manifold_has(self):
        """They are lowered, with a warning: of a bond of 4 beside a mode of Tucker rank 3 and a leg of 1, 3 are left."""
        it = fit(**CASES['entries'])
        with self.assertWarnsRegex(RuntimeWarning, 'augmented_start'):
            (p, masks), _, _ = fitting.augmented_start(it.geometry, it.batch, (it.x, it.masks), (3, 4, 3), (1, 4, 3, 1), max_passes=1)
        assert_start(it, p, masks)

    def test_factors_that_are_not_tied(self):
        """Refused in safe mode under a sharing."""
        it = fit(**CASES['shared, jets'])
        it.x.tucker_supercore[1] *= 1.1
        with self.assertRaisesRegex(ValueError, 'augmented_start'):
            it.start(max_passes=0)
        with safety.unsafe():
            it.start(max_passes=0)

    def test_misfits(self):
        """Read from types and shapes, and refused in both modes."""
        rng = np.random.default_rng(1)
        it = fit(**CASES['applies, jets'])
        x, masks, batch = it.x, it.masks, it.batch
        stacked = (ut3.UT3Supercores(*(np.stack([A, A], 1) for A in x.supercores), x.shape), ut3.UT3Masks(*(np.stack([m, m], 1) for m in masks.data)))
        wide = lambda *tt_ranks: random_x(rng, ranks=((2, 3, 2), tt_ranks), N=x.N)
        other = random_batch(rng, 'apply', random_x(rng, (4, 5, 5), N=x.N)[0], (4,))
        cases = [
            ('corewise',                       dict(geometry=ut3.COREWISE), ValueError),
            ('corewise, shared',               dict(geometry=ut3.shared(ut3.COREWISE, (0, 1, 2))), ValueError),
            ('a geometry of the older layer',  dict(geometry=older_manifold.MANIFOLD), TypeError),
            ('groups of unequal modes',        dict(geometry=ut3.shared(ut3.MANIFOLD, AAB)), ValueError),
            ('x without its masks',            dict(x_old=x), TypeError),
            ('masks of another width',         dict(x_old=(x, ut3.UT3Masks(masks.tucker_edge_mask[..., 1:], masks.tt_edge_mask))), ValueError),
            ('a stack',                        dict(x_old=stacked), ValueError),
            ('a wide left leg',                dict(x_old=wide(2, 2, 2, 1)), ValueError),
            ('a wide right leg',               dict(x_old=wide(1, 2, 2, 2)), ValueError),
            ('a ragged batch',                 dict(batch=batch.unpack()), TypeError),
            ('a batch of other mode sizes',    dict(batch=other), ValueError),
            ('one Tucker rank for all',        dict(tucker_ranks=3), TypeError),
            ('one mode short',                 dict(tucker_ranks=(3, 4)), ValueError),
        ]
        good = dict(geometry=ut3.MANIFOLD, batch=batch, x_old=(x, masks), tucker_ranks=NEW[0], tt_ranks=NEW[1], max_passes=1)
        fitting.augmented_start(**good)
        for name, change, error in cases:
            for mode in (safety.safe, safety.unsafe):
                with self.subTest(name, mode=mode.__name__), mode(), self.assertRaises(error):
                    fitting.augmented_start(**{**good, **change})


class TestAGivenStart(unittest.TestCase):
    def test_refuses_the_start_of_another_point(self):
        """``newton_cg`` takes the start with the point it is of. One whose modes, stored mode axis, stack or leg slots are not those of the point is refused in both modes."""
        it = fit(**CASES['applies, jets'])
        (p, masks), _, _ = it.start(max_passes=1)
        point = ut3.base_point_to_ut3(p, masks)
        (D, U, L, R), (V, H) = p.frame.supercores, p.centers
        rebuilt = lambda D, U, L, R, V, H, shape, *m: (ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(D, U, L, R, shape), (V, H)), ut3.UT3FrameMasks(*m))
        wider = lambda A: np.pad(A, [(0, 0)] * (A.ndim - 1) + [(0, 1)])

        def other_leg(end):
            """The leg ``left[0]`` or ``right[d]`` one slot on, in the masks and in the cores."""
            U1, L1, R1, H1, left, right = (A.copy() for A in (U, L, R, H, masks.frame_left_mask, masks.frame_right_mask))
            for A in ((U1, L1, H1) if end == 0 else (U1, R1, H1)):
                A[end] = np.roll(A[end], 1, axis=-1 if end else -3)
            leg = left if end == 0 else right
            leg[end] = np.roll(leg[end], 1)
            return rebuilt(D, U1, L1, R1, V, H1, p.shape, masks.down_mask, masks.up_mask, left, right)

        run = lambda start: optimizers.newton_cg(ut3.MANIFOLD, it.batch, point, max_newton=1, start_base_point=start)
        run((p, masks))
        for name, start in [('modes', rebuilt(D, U, L, R, V, H, (4, 5, 5), *masks.data)),
                            ('stored mode axis', rebuilt(wider(D), U, L, R, wider(V), H, p.shape, *masks.data)),
                            ('stack', rebuilt(*(np.stack([A, A], 1) for A in (D, U, L, R, V, H)), p.shape, *(np.stack([m, m], 1) for m in masks.data))),
                            ('left leg', other_leg(0)), ('right leg', other_leg(-1))]:
            for mode in (safety.safe, safety.unsafe):
                with self.subTest(name, mode=mode.__name__), mode(), self.assertRaises(ValueError):
                    run(start)


if __name__ == '__main__':
    unittest.main()
