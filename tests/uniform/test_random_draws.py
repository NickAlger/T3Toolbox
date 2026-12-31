# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Random orthonormal frames, and random vectors of the three geometries.

- ``random_orthogonal_frame`` draws the frame of a random T3, and ``random_orthogonal_frame_like`` a frame with the masks of a given one, from standard
  normal cores. The law of these does not change under a rotation of a mode or of a boundary leg, so each space that the frame spans is uniformly
  distributed (``assert_uniform_spaces``).
- ``randn`` draws a standard Gaussian vector ``v`` of a space of vectors: its coefficients in an orthonormal basis of the space are independent and
  standard normal. The space is that of the tangent tensors at the frame, of the tied ones among them, or of the real entries of the cores.

The draws use numpy's global random state.
"""
import math
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

K = (20, 50)                     # 1000 samples, as a stack with two axes


def ranks_of(masks):
    """The ranks at the edges of D, U, L and R."""
    return [m.sum(axis=-1).tolist() for m in masks.data]


def at_every_edge(ranks, edges, stack):
    """``ranks``, given in any of its forms, as a number for each edge of each stack element: nested lists ``(edges,) + stack``."""
    if np.ndim(ranks) == 1:
        ranks = np.reshape(ranks, (edges,) + (1,) * len(stack))
    return np.broadcast_to(ranks, (edges,) + stack).tolist()


def assert_prefix(masks):
    """The real slots of every edge come first."""
    for m in masks.data:
        np.testing.assert_array_equal(m, np.arange(m.shape[-1]) < m.sum(axis=-1, keepdims=True))


def assert_orthonormal(frame, masks):
    """Every core of every element of the stack: ``D`` over its mode, ``U`` over its bonds, ``L`` over its first two axes, ``R`` over its last two."""
    for c in np.ndindex(*frame.stack_shape):
        for cores, axis in zip(ref.frame_blocks(frame, masks, c), (0, 1, 2, 0)):
            for A in cores:
                others = [k for k in range(A.ndim) if k != axis]
                assert_close(np.tensordot(A, A, (others, others)), np.eye(A.shape[axis]), scale=1.0)


def spaces(frame, masks, c):
    """Of a frame with three modes, orthonormal rows that span: the space of each ``D_i``, that of the left chain up to bond 2, that of the right chain
    from bond 1, and that of ``U_1`` between the chains beside it."""
    D, U, L, R = ref.frame_blocks(frame, masks, c)
    left, right = ref.chain(D[:2], L[:2]), ref.chain(D[1:], R[1:])
    around = np.einsum('xNa,anb,bMy->nxNMy', ref.chain(D[:1], L[:1]), U[1], ref.chain(D[2:], R[2:]))
    return D + [left.reshape(-1, left.shape[-1]).T, right.reshape(right.shape[0], -1), around.reshape(len(around), -1)]


def assert_uniform_spaces(frame, masks):
    """Over the stack, the mean of the orthogonal projector onto a space of dimension ``k`` in ``R^m`` is ``k/m`` times the identity.

    The ranks must be those that the tensor needs: then each space is one of the tensor, and turns with it. Its law does not change under rotations of the
    modes and legs, so the mean commutes with them, and only multiples of the identity do; the trace is ``k``.

    An entry of a projector lies in an interval of length 1, so its mean over ``M`` independent draws is off by ``t`` with a chance of at most
    ``2 exp(-2 M t^2)`` (Hoeffding): here 1e-8."""
    M, = frame.stack_shape
    for Qs in zip(*(spaces(frame, masks, (c,)) for c in range(M))):
        dim, m = Qs[0].shape
        assert_close(sum(Q.T @ Q for Q in Qs) / M, dim / m * np.eye(m), rtol=math.sqrt(19 / (2 * M)), scale=1.0)


def assert_standard_gaussian(a):
    """The rows of ``a`` are independent samples of a vector of independent standard normal numbers.

    Of ``M`` samples, a second moment has standard deviation ``sqrt(2/M)`` or less, and so has a mean: the room is 6 of them. The mean of
    all the squares, which shows a smaller error of the scale, has ``sqrt(2 / a.size)``, and the same room. The distribution of all the
    numbers together is within 0.03 of the normal one but for a chance of ``2 exp(-2 * 0.03^2 * a.size)`` (Dvoretzky, Kiefer and Wolfowitz; Massart, Ann.
    Probab. 18, 1990)."""
    assert len(a) == 1000 and a.size > 10000, a.shape
    room = 6 * math.sqrt(2 / len(a))                                            # 0.27
    assert_close(a.mean(axis=0), np.zeros(a.shape[1]), rtol=room, scale=1.0)
    assert_close(a.T @ a / len(a), np.eye(a.shape[1]), rtol=room, scale=1.0)
    assert_close(np.mean(a ** 2), 1.0, rtol=6 * math.sqrt(2 / a.size))
    numbers = np.sort(a.ravel())
    normal = np.array([(1 + math.erf(t / math.sqrt(2))) / 2 for t in numbers])
    assert np.abs(np.arange(1, a.size + 1) / a.size - normal).max() < 0.03


def orthonormal_basis(spanning):
    """An orthonormal basis, as rows, of the space that the rows of ``spanning`` span. They are more than its dimension, so that random ones span the space
    they are drawn from."""
    _, s, Q = np.linalg.svd(spanning, full_matrices=False)
    Q = Q[s > 1e-10 * s[0]]
    assert len(Q) < len(spanning)
    return Q


def tensors_at(v, masks, c):
    """The tensors, with their boundary legs as axes, of all the vectors at frame ``c``: a row for each."""
    return np.array([ref.dense_tangent_element(v, masks, k + c, 'open', 'open').ravel() for k in np.ndindex(*v.tangent_stack_shape)])


def draws_of_every_kind(draw, arrays, masks):
    """1000 independent draws where a stack is missing: ``(name, [(vectors, their masks), ...])``. ``draw(arrays, masks, *K)`` draws at the frame, point or T3 of
    those arrays, which has no stack."""
    repeat = lambda A: np.broadcast_to(A[:, None, None], A.shape[:1] + K + A.shape[1:])
    many, many_masks = [repeat(A) for A in arrays], type(masks)(*(repeat(m) for m in masks.data))
    yield 'a stack of vectors at one place', [(draw(arrays, masks, K), masks)]
    yield 'one vector at each of many equal places', [(draw(many, many_masks), many_masks)]
    yield 'one vector, a thousand times', [(draw(arrays, masks), masks) for _ in range(1000)]


def tensor_of_each(draws):
    """The tensors, with their boundary legs as axes, of all the vectors of the draws: a row for each."""
    return np.array([ref.dense_tangent_element(v, masks, s, 'open', 'open').ravel() for v, masks in draws for s in np.ndindex(*v.stack_shape)])


def tied_tangent_tensors(rng, x, masks, c, sharing, count):
    """The derivatives of the tensor of ``x`` in random directions ``(dB, dG)`` of its cores, where modes of one label have one ``dB``: a row for each."""
    B, G = ref.real_blocks(x, masks, c)
    out = []
    for _ in range(count):
        dB, dG = ([rng.standard_normal(A.shape) for A in cores] for cores in (B, G))
        dB = [dB[sharing.index(label)] for label in sharing]
        out.append(sum(ref.chain(B[:i] + [dB[i]] + B[i + 1:], G) + ref.chain(B, G[:i] + [dG[i]] + G[i + 1:]) for i in range(len(B))).ravel())
    return np.array(out)


def numbers_at(arrays, real):
    """The numbers of two arrays ``(d,) + K + rest`` at the real slots ``(d,) + rest``: a row for each element of ``K``."""
    return np.concatenate([np.moveaxis(A.reshape(A.shape[:1] + (-1,) + r.shape[1:]), 1, 0)[:, r] for A, r in zip(arrays, real)], axis=1)


def assert_gauged(v, masks):
    """``D_i V_i^T = 0`` for every mode, and ``L_i^T H_i = 0`` for every mode but the last."""
    for s in np.ndindex(*v.stack_shape):
        D, _, L, _ = ref.frame_blocks(v.frame, masks, s[len(v.tangent_stack_shape):])
        V, H = ref.coordinate_blocks(v, masks, s)
        for M in [D_i @ V_i.T for D_i, V_i in zip(D, V)] + [np.einsum('anb,anc->bc', L_i, H_i) for L_i, H_i in zip(L[:-1], H[:-1])]:
            assert_close(M, np.zeros(M.shape), scale=1.0)


def assert_zero_padding(draw, real):
    """What the option ``zero_padding`` is for: zeros in the slots that are not real, or random numbers there; the real entries are the same."""
    drawn = []
    for options in ({}, dict(zero_padding=False)):
        np.random.seed(5)
        drawn.append(draw(**options).coordinates)
    for zeros, noise, r in zip(*drawn, real):
        assert np.any(~r)
        assert np.all(zeros[~r] == 0.0) and np.all(noise[~r] != 0.0) and np.all(np.isfinite(noise))
        assert_close(noise[r], zeros[r])


def full_masks(frame):
    """The masks of ``frame`` on which every slot is real."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def scaled_core(frame, family, mode):
    """``frame`` with one core of element 1 of its stack no longer orthonormal."""
    cores = [S.copy() for S in frame.supercores]
    cores[family][mode, 1] *= 1.1
    return ut3.UT3FrameSupercores(*cores, frame.shape)


# --------------------------------------------------------------------------------------------------
class TestRandomOrthogonalFrame(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_orthonormal_with_the_ranks_given(self):
        """Each form of the ranks, where an orthonormal frame can have them all: then the four families have the ranks of the T3."""
        by_element = np.array([[2, 3], [2, 2], [3, 2]]), np.array([[2, 2], [3, 2], [2, 2], [3, 1]])
        for name, shape, n, r, stack in [('the same ranks', (4, 5, 6), (2, 2, 2), (2, 2, 2, 2), ()),
                                         ('one for each edge', (4, 5, 6), (3, 2, 1), (2, 3, 2, 2), ()),
                                         ('one for each edge, stack', (4, 5, 6), (3, 2, 1), (2, 3, 2, 2), (2, 3)),
                                         ('one for each element', (4, 5, 6), *by_element, (2,)),
                                         ('one mode', (7,), (4,), (2, 3), (2,))]:
            with self.subTest(name):
                frame, masks = ut3.random_orthogonal_frame(shape, n, r, stack)
                self.assertEqual((frame.shape, frame.stack_shape), (shape, stack))
                assert_prefix(masks)
                assert_orthonormal(frame, masks)
                n, r = at_every_edge(n, len(shape), stack), at_every_edge(r, len(shape) + 1, stack)
                down, up, left, right = ranks_of(masks)
                self.assertEqual((down, up), (n, n))
                self.assertEqual((left[:-1], right[1:]), (r[:-1], r[1:]))                          # both have all of them, but for the end of a chain

    def test_ranks_that_an_orthonormal_core_cannot_have(self):
        """They come out smaller. By hand: ``n_0`` falls from 9 to the mode size 4, bond 1 from 9 to 2 * 4 on its left side, and bond 2 to 2 * 3 on its right
        side. How far the other side of each bond falls is not looked at: it depends on which chain is made first."""
        frame, masks = ut3.random_orthogonal_frame((4, 5, 6), (9, 2, 2), (2, 9, 9, 3), (2,))
        assert_orthonormal(frame, masks)
        down, up, left, right = (np.array(ranks)[:, 1].tolist() for ranks in ranks_of(masks))
        self.assertEqual((down, up, left[:2], right[2:]), ([4, 2, 2], [4, 2, 2], [2, 8], [6, 3]))

    def test_ranks_of_zero(self):
        """At a Tucker edge and at a bond."""
        frame, masks = ut3.random_orthogonal_frame((4, 5, 6), (2, 0, 2), (1, 2, 0, 1))
        assert_orthonormal(frame, masks)
        down, _, left, right = ranks_of(masks)
        self.assertEqual((down, left[2], right[2]), ([2, 0, 2], 0, 0))

    def test_law(self):
        """Every space of the frame is uniformly distributed, and the elements of the stack are independent."""
        assert_uniform_spaces(*ut3.random_orthogonal_frame((3, 4, 3), (2, 2, 2), (2, 3, 3, 2), (2000,)))

    def test_draws_from_numpys_global_state(self):
        """The same seed gives the same spaces; the next draw gives others."""
        draw = lambda: spaces(*ut3.random_orthogonal_frame((4, 5, 6), (2, 2, 2), (2, 2, 2, 2)), ())
        first, second = draw(), draw()
        np.random.seed(0)
        for A, B, C in zip(first, second, draw()):
            assert_close(C.T @ C, A.T @ A)
            self.assertGreater(np.abs(B.T @ B - A.T @ A).max(), 1e-2)

    def test_refusals(self):
        """Too few ranks, and a negative one."""
        for name, n, r in [('Tucker ranks', (2, 2), (2, 2, 2, 2)), ('TT ranks', (2, 2, 2), (2, 2, 2)), ('negative', (2, -1, 2), (2, 2, 2, 2))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'rank'):
                ut3.random_orthogonal_frame((4, 5, 6), n, r)


class TestRandomOrthogonalFrameLike(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)

    AT_REST = (2, 3, 2), (2, 1, 2), (2, 2, 3, 1), (1, 2, 2, 3)          # of D, U, L, R: those of no T3, since U_1 has fewer than D_1, and L, R differ at bond 2
    TOO_MANY = (4, 2, 3), (2, 5, 3), (1, 4, 3, 2), (3, 2, 5, 1)         # no orthonormal frame with modes (3, 4, 2) has these

    def frame_of(self, ranks, N):
        """A frame with modes ``(3, 4, 2)`` stored at ``N``, any cores, and random masks of these ranks, ``(edges,) + stack`` for each store, with gaps."""
        ranks = [np.asarray(k) for k in ranks]
        masks = ut3.UT3FrameMasks(*(ref.random_masks(self.rng, len(k), k.shape[1:], width, k) for k, width in zip(ranks, (5, 6, 5, 7))))
        return ref.random_frame(self.rng, (3, 4, 2), N=N, masks=masks)

    def assert_like(self, new, new_masks, frame, masks):
        """Orthonormal, with the mode sizes, the stack and the stored widths of ``frame``, and the real slots of ``masks``."""
        assert_orthonormal(new, new_masks)
        self.assertEqual((new.shape, [S.shape for S in new.supercores]), (frame.shape, [S.shape for S in frame.supercores]))
        for new_mask, mask in zip(new_masks.data, masks.data):
            np.testing.assert_array_equal(new_mask, mask)

    def test_the_same_masks(self):
        """Where an orthonormal frame can have the ranks: the real slots of every edge stay, gaps and legs included. The given frame is not orthonormal."""
        def drawn(**options):                                                                      # any cores, at masks whose ranks an orthonormal frame can have
            _, masks = ref.random_frame(self.rng, orthonormal=True, **options)
            return ref.random_frame(self.rng, options.get('shape', (4, 5, 6)), N=8, masks=masks)
        for name, (frame, masks) in [('ranks of no T3, no stack', self.frame_of(self.AT_REST, N=6)),
                                     ('two stack axes', drawn(stack=(2, 3), legs=(2, 3))),
                                     ('one mode', drawn(shape=(6,), legs=(2, 3)))]:
            with self.subTest(name):
                self.assert_like(*ut3.random_orthogonal_frame_like(frame, masks), frame, masks)

    def test_every_slot_real(self):
        """``None`` says so: the ranks are the widths."""
        frame, _ = ref.random_frame(self.rng, N=8, nD=4, nU=3, rL=2, rR=3)
        self.assert_like(*ut3.random_orthogonal_frame_like(frame, None), frame, full_masks(frame))

    def test_ranks_that_no_orthonormal_frame_can_have(self):
        """Element 1 has such ranks: they are lowered to ``D <= N``, ``L <= L D``, ``R <= D R``, ``U <= L R``, by hand, and the first real slots of each edge
        stay. Element 0 keeps its masks."""
        frame, masks = self.frame_of([np.stack([a, b], axis=1) for a, b in zip(self.AT_REST, self.TOO_MANY)], N=6)
        lowered = (3, 2, 2), (2, 5, 3), (1, 3, 3, 2), (3, 2, 2, 1)
        expected = [m.copy() for m in masks.data]
        for m, ranks in zip(expected, lowered):
            for row, rank in zip(m[:, 1], ranks):
                row[np.flatnonzero(row)[rank:]] = False
        self.assert_like(*ut3.random_orthogonal_frame_like(frame, masks), frame, ut3.UT3FrameMasks(*expected))

    def test_draws_from_numpys_global_state(self):
        """The same seed gives the same spaces; the next draw gives others."""
        frame, masks = self.frame_of(self.AT_REST, N=6)
        draw = lambda: spaces(*ut3.random_orthogonal_frame_like(frame, masks), ())
        first, second = draw(), draw()
        np.random.seed(0)
        for A, B, C in zip(first, second, draw()):
            assert_close(C.T @ C, A.T @ A)
            if len(A) < A.shape[1]:                                                                # else it is the whole space
                self.assertGreater(np.abs(B.T @ B - A.T @ A).max(), 1e-2)

    def test_refuses_masks_that_do_not_fit(self):
        """Those of a frame with other widths."""
        frame, _ = ref.random_frame(self.rng, N=6)
        with self.assertRaisesRegex(ValueError, 'random_orthogonal_frame_like'):
            ut3.random_orthogonal_frame_like(frame, ref.random_frame(self.rng, nU=4)[1])

    def test_law(self):
        """Its spaces are uniformly distributed, whatever the given frame is, and each element of the stack is its own draw: here of one frame repeated."""
        x, masks = ref.random_t3(self.rng, (3, 4, 3), n=3, r=4, N=4, tucker_ranks=2, tt_ranks=(2, 3, 3, 2))
        p, masks = ut3.MANIFOLD.base_point(x, masks)
        repeat = lambda A: np.broadcast_to(A[:, None], A.shape[:1] + (2000,) + A.shape[1:])
        frame = ut3.UT3FrameSupercores(*(repeat(S) for S in p.frame.supercores), p.frame.shape)
        assert_uniform_spaces(*ut3.random_orthogonal_frame_like(frame, ut3.UT3FrameMasks(*(repeat(m) for m in masks.data))))


# --------------------------------------------------------------------------------------------------
class TestManifoldRandn(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)

    def test_law(self):
        """The standard Gaussian of the tangent space at each frame of a stack, the frames independent of each other, in gauged coordinates. The modes are
        large beside the down ranks, so that about half of the directions are in ``V``."""
        ranks = [[2, 1], [2, 3]], [[2, 1], [2, 2]], [[2, 2], [2, 2], [2, 1]], [[1, 1], [2, 2], [3, 3]]            # of D, U, L, R, at (edge, element)
        masks = ut3.UT3FrameMasks(*(ref.random_masks(self.rng, len(k), (2,), 4, np.array(k)) for k in ranks))
        frame, _ = ref.random_frame(self.rng, (6, 7), masks=masks, orthonormal=True)
        v = ut3.MANIFOLD.randn(frame, masks, K)
        self.assertIs(type(v), ut3.UT3TangentSupercores)
        self.assertIs(v.frame, frame)
        self.assertEqual(v.stack_shape, K + (2,))
        any_vectors = ref.random_tangent(self.rng, frame, masks, (150,), junk=1.0)
        bases = [orthonormal_basis(tensors_at(any_vectors, masks, (c,))) for c in range(2)]
        assert_standard_gaussian(np.concatenate([tensors_at(v, masks, (c,)) @ Q.T for c, Q in enumerate(bases)], axis=1))
        assert_gauged(ut3.UT3TangentSupercores(frame, tuple(A[:, 0, :5] for A in v.coordinates)), masks)

    def test_law_where_a_stack_is_missing(self):
        """The same with no stack ``K``, with no stack ``C``, and with neither."""
        masks = ut3.UT3FrameMasks(*(ref.random_masks(self.rng, len(k), (), 4, k) for k in ((2, 2), (2, 2), (2, 2, 2), (1, 2, 3))))
        frame, _ = ref.random_frame(self.rng, (6, 7), masks=masks, orthonormal=True)
        Q = orthonormal_basis(tensors_at(ref.random_tangent(self.rng, frame, masks, (150,), junk=1.0), masks, ()))
        draw = lambda cores, masks, *K: ut3.MANIFOLD.randn(ut3.UT3FrameSupercores(*cores, frame.shape), masks, *K)
        for name, draws in draws_of_every_kind(draw, frame.supercores, masks):
            with self.subTest(name):
                assert_standard_gaussian(tensor_of_each(draws) @ Q.T)

    def test_entrywise(self):
        """Independent standard normal coordinates, at a frame that need not be orthonormal."""
        for stack in ((), (2,)):
            with self.subTest(stack=stack):
                frame, masks = ref.random_frame(self.rng, (3, 4, 3), stack)
                v = ut3.MANIFOLD.randn(frame, masks, K, entrywise=True)
                assert_standard_gaussian(numbers_at(v.coordinates, ref.coordinate_real_slots(frame.shape, frame.N, masks)))

    def test_one_vector_and_every_slot_real(self):
        """No stack by default, and ``None`` says that every slot is real."""
        frame = ref.random_frame(self.rng, nD=3, nU=3, rL=3, rR=3)[0]
        masks = full_masks(frame)
        frame = ref.orthonormal_frame(frame, masks)
        v = ut3.MANIFOLD.randn(frame, None)
        self.assertEqual(v.stack_shape, ())
        assert_gauged(v, masks)
        self.assertTrue(np.all(numbers_at(v.coordinates, ref.coordinate_real_slots(frame.shape, frame.N, masks)) != 0.0))

    def test_zero_padding(self):
        """The option, with gauged coordinates and with any."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        for entrywise in (False, True):
            with self.subTest(entrywise=entrywise):
                assert_zero_padding(lambda **options: ut3.MANIFOLD.randn(frame, masks, (3,), entrywise=entrywise, **options),
                                    ref.coordinate_real_slots(frame.shape, frame.N, masks, (3,)))

    def test_refuses_a_frame_that_is_not_orthonormal(self):
        """In safe mode, if one core of one stack element is not orthonormal."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        for family, mode in np.ndindex(4, 3):
            bad = scaled_core(frame, family, mode)
            with self.subTest(family='DULR'[family], mode=mode):
                with self.assertRaisesRegex(ValueError, 'randn'):
                    ut3.MANIFOLD.randn(bad, masks)
                with safety.unsafe():
                    ut3.MANIFOLD.randn(bad, masks)

    def test_refuses_masks_that_do_not_fit(self):
        """Those of a frame with other widths."""
        frame, _ = ref.random_frame(self.rng, orthonormal=True)
        with self.assertRaisesRegex(ValueError, 'randn'):
            ut3.MANIFOLD.randn(frame, ref.random_frame(self.rng, nU=4)[1], entrywise=True)


class TestSharedManifoldRandn(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)
        self.geometry = ut3.shared(ut3.MANIFOLD, (0, 1, 0))
        self.x, self.x_masks = self.tied_t3()
        self.p, self.masks = self.geometry.base_point(self.x, self.x_masks)

    def tied_t3(self):
        return ref.tied(*ref.random_t3(self.rng, (4, 3, 4), (2,), n=3, r=4, N=4, tucker_ranks=2, tt_ranks=(2, 3, 2, 1), junk=1.0), (0, 1, 0))

    def test_law(self):
        """The standard Gaussian of the tied tangent tensors at each point of a stack, in gauged coordinates."""
        v = self.geometry.randn(self.p, self.masks, K)
        self.assertIs(type(v), ut3.UT3TangentSupercores)
        self.assertIs(v.frame, self.p.frame)
        self.assertEqual(v.stack_shape, K + (2,))
        coefficients = []
        for c in range(2):
            Q = orthonormal_basis(tied_tangent_tensors(self.rng, self.x, self.x_masks, (c,), (0, 1, 0), 80))
            W = tensors_at(v, self.masks, (c,))
            assert_close(W @ Q.T @ Q, W)                                                           # they are tied tangent tensors
            coefficients.append(W @ Q.T)
        assert_standard_gaussian(np.concatenate(coefficients, axis=1))
        assert_gauged(ut3.UT3TangentSupercores(self.p.frame, tuple(A[:, 0, :5] for A in v.coordinates)), self.masks)

    def test_law_where_a_stack_is_missing(self):
        """The same with no stack ``K``, with no stack ``C``, and with neither."""
        x, x_masks = ref.tied(*ref.random_t3(self.rng, (4, 3, 4), n=3, r=4, N=4, tucker_ranks=2, tt_ranks=(2, 3, 2, 1), junk=1.0), (0, 1, 0))
        p, masks = self.geometry.base_point(x, x_masks)
        Q = orthonormal_basis(tied_tangent_tensors(self.rng, x, x_masks, (), (0, 1, 0), 80))

        def draw(arrays, masks, *K):
            return self.geometry.randn(ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*arrays[:4], p.shape), tuple(arrays[4:])), masks, *K)

        for name, draws in draws_of_every_kind(draw, p.frame.supercores + p.centers, masks):
            with self.subTest(name):
                W = tensor_of_each(draws)
                assert_close(W @ Q.T @ Q, W)                                                       # they are tied tangent tensors
                assert_standard_gaussian(W @ Q.T)

    def test_the_companion_given(self):
        """The draw is the one without it."""
        drawn = []
        for options in ({}, dict(shared_data=self.geometry.shared_frame_data(self.p, self.masks))):
            np.random.seed(1)
            drawn.append(tensors_at(self.geometry.randn(self.p, self.masks, (3,), **options), self.masks, (1,)))
        assert_close(drawn[1], drawn[0])

    def test_the_companion_of_the_point_up_to_rounding(self):
        """Points whose centers differ in one entry, 0 in one and 1e-16 in the other, are one point."""
        Vc, Hc = self.p.centers
        real = ref.coordinate_real_slots(self.p.shape, self.p.frame.N, self.masks)[1]
        entry = tuple(np.argwhere(real)[0])                                                         # in mode 0, whose group has two modes
        centers = [np.where(np.arange(Hc.size).reshape(Hc.shape) == np.ravel_multi_index(entry, Hc.shape), value, Hc) for value in (0.0, 1e-16)]
        p, q = (ut3.UT3BasePointSupercores(self.p.frame, (Vc, H)) for H in centers)
        self.geometry.randn(p, self.masks, shared_data=self.geometry.shared_frame_data(q, self.masks))  # not refused

    def test_refuses_a_wrong_companion(self):
        """That of another point in safe mode, and that of other groups in every mode."""
        other_point = self.geometry.shared_frame_data(*self.geometry.base_point(*self.tied_t3()))
        other_groups = ut3.shared(ut3.MANIFOLD, (0, 1, 2)).shared_frame_data(self.p, self.masks)
        with self.assertRaisesRegex(ValueError, 'shared_data'):
            self.geometry.randn(self.p, self.masks, shared_data=other_point)
        with safety.unsafe():
            self.geometry.randn(self.p, self.masks, shared_data=other_point)
            with self.assertRaisesRegex(ValueError, 'shared_data'):
                self.geometry.randn(self.p, self.masks, shared_data=other_groups)

    def test_two_groups_and_every_slot_real(self):
        """One vector by default, gauged, whose tensor is a tied tangent tensor. ``None`` says that every slot is real."""
        sharing = (0, 1, 0, 1)
        x, _ = ref.tied(*ref.random_t3(self.rng, (4, 3, 4, 3), n=2, r=2, tucker_ranks=2, tt_ranks=2), sharing)
        geometry = ut3.shared(ut3.MANIFOLD, sharing)
        p, _ = geometry.base_point(x, None)
        v = geometry.randn(p, None)
        self.assertEqual(v.stack_shape, ())
        assert_gauged(v, full_masks(p.frame))
        Q = orthonormal_basis(tied_tangent_tensors(self.rng, x, None, (), sharing, 80))
        W = tensors_at(v, full_masks(p.frame), ())
        assert_close(W @ Q.T @ Q, W)

    def test_zero_padding(self):
        frame = self.p.frame
        assert_zero_padding(lambda **options: self.geometry.randn(self.p, self.masks, (3,), **options),
                            ref.coordinate_real_slots(frame.shape, frame.N, self.masks, (3,)))

    def test_refuses_a_point_without_the_properties(self):
        """In safe mode: one core that is not orthonormal in one element, or factors of the group that differ, here by a rotation."""
        frame, centers = self.p.frame, self.p.centers
        D = frame.down_tucker_supercore.copy()
        D[2, 1] = np.roll(D[2, 1], 1, axis=-1)                                                     # N is the mode size, 4: still orthonormal
        points = [(name, ut3.UT3BasePointSupercores(f, centers)) for name, f in
                  [('D', scaled_core(frame, 0, 1)), ('U', scaled_core(frame, 1, 0)), ('L', scaled_core(frame, 2, 1)), ('R', scaled_core(frame, 3, 2)),
                   ('not tied', ut3.UT3FrameSupercores(D, *frame.supercores[1:], frame.shape))]]
        for name, bad in points:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'randn'):
                    self.geometry.randn(bad, self.masks)
                with safety.unsafe():
                    self.geometry.randn(bad, self.masks)

    def test_refuses_groups_that_do_not_fit(self):
        """Modes of different sizes, or with different real slots in one element: in every mode."""
        down = self.masks.down_mask.copy()
        down[2, 1] = np.roll(down[2, 1], 1)
        moved = ut3.UT3FrameMasks(down, *self.masks.data[1:])
        for name, geometry, masks in [('mode sizes', ut3.shared(ut3.MANIFOLD, (0, 0, 1)), self.masks), ('real slots', self.geometry, moved)]:
            with self.subTest(name), safety.unsafe(), self.assertRaises(ValueError):
                geometry.randn(self.p, masks)


class TestCorewiseRandn(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)

    def test_law(self):
        """Independent standard normal numbers at the real slots of the cores, over a stack ``K`` and over that of the T3."""
        x, masks = ref.random_t3(self.rng, (3, 4, 3), (2,), n=3, r=4)
        v = ut3.COREWISE.randn(x, masks, K)
        self.assertIs(type(v), ut3.UT3CorewiseTangentSupercores)
        self.assertEqual((v.shape, v.stack_shape), (x.shape, K + (2,)))
        assert_standard_gaussian(numbers_at(v.coordinates, ref.real_slots(x.shape, x.N, masks)))

    def test_law_where_a_stack_is_missing(self):
        """The same with no stack ``K``, with no stack ``C``, and with neither."""
        x, masks = ref.random_t3(self.rng, (3, 4, 3), n=3, r=4)
        draw = lambda cores, masks, *K: ut3.COREWISE.randn(ut3.UT3Supercores(*cores, x.shape), masks, *K)
        for name, draws in draws_of_every_kind(draw, x.supercores, masks):
            with self.subTest(name):
                assert_standard_gaussian(np.array([np.concatenate([A[(slice(None),) + s][real] for A, real in zip(v.coordinates, ref.real_slots(x.shape, x.N, masks))])
                                                   for v, _ in draws for s in np.ndindex(*v.stack_shape)]))

    def test_law_with_tied_factors(self):
        """The tied vectors have one ``dB`` at the ``g`` modes of a group, which counts ``g`` times in the norm. So ``sqrt(g) dB`` is standard normal, beside
        the entries of ``dG``. Here one group has three modes and one has two."""
        sharing = (0, 1, 0, 0, 1)
        for stack in ((), (2,)):
            with self.subTest(stack=stack):
                x, masks = ref.tied(*ref.random_t3(self.rng, (3, 4, 3, 3, 4), stack, n=3, r=3, legs=(2, 1), junk=1.0), sharing)
                dB, dG = ut3.shared(ut3.COREWISE, sharing).randn(x, masks, K).coordinates
                real_B, real_G = ref.real_slots(x.shape, x.N, masks)
                numbers = [numbers_at([dB[i:i + 1]], [real_B[i:i + 1]]) for i in range(5)]
                for i, first in ((2, 0), (3, 0), (4, 1)):
                    assert_close(numbers[i], numbers[first])
                assert_standard_gaussian(np.concatenate([math.sqrt(3) * numbers[0], math.sqrt(2) * numbers[1], numbers_at([dG], [real_G])], axis=1))

    def test_one_vector_and_every_slot_real(self):
        """No stack by default, and ``None`` says that every slot is real: each has its own number."""
        x, _ = ref.random_t3(self.rng, stack=(2,))
        v = ut3.COREWISE.randn(x, None)
        self.assertEqual(v.stack_shape, (2,))
        every = ut3.UT3Masks(np.ones((3, 2, x.n), dtype=bool), np.ones((4, 2, x.r), dtype=bool))
        numbers = np.concatenate([A[real] for A, real in zip(v.coordinates, ref.real_slots(x.shape, x.N, every))])
        self.assertEqual(np.unique(numbers).size, numbers.size)

    def test_zero_padding(self):
        """The option, without and with tied factors."""
        x, masks = ref.tied(*ref.random_t3(self.rng, (4, 3, 4), (2,), junk=1.0), (0, 1, 0))
        real = [np.broadcast_to(r[:, None], r.shape[:1] + (3,) + r.shape[1:]) for r in ref.real_slots(x.shape, x.N, masks)]
        for name, geometry in [('not shared', ut3.COREWISE), ('shared', ut3.shared(ut3.COREWISE, (0, 1, 0)))]:
            with self.subTest(name):
                assert_zero_padding(lambda **options: geometry.randn(x, masks, (3,), **options), real)

    def test_refuses_masks_that_do_not_fit(self):
        """Those of a T3 with other widths."""
        x, _ = ref.random_t3(self.rng)
        with self.assertRaisesRegex(ValueError, 'randn'):
            ut3.COREWISE.randn(x, ref.random_t3(self.rng, n=5)[1])

    def test_refuses_groups_that_do_not_fit(self):
        """Modes of different sizes, or with different real slots in one element."""
        x, masks = ref.tied(*ref.random_t3(self.rng, (4, 3, 4), (2,), tucker_ranks=2, junk=1.0), (0, 1, 0))
        moved = masks.tucker_edge_mask.copy()
        moved[2, 1] = np.roll(moved[2, 1], 1)                                                      # 2 of 4 slots: never the same ones
        for name, sharing, masks in [('mode sizes', (0, 0, 1), masks), ('real slots', (0, 1, 0), ut3.UT3Masks(moved, masks.tt_edge_mask))]:
            with self.subTest(name), self.assertRaises(ValueError):
                ut3.shared(ut3.COREWISE, sharing).randn(x, masks)


if __name__ == '__main__':
    unittest.main()
