# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The properties that signatures state (``Spec(frame=, properties=)``) and what reads them: ``match_types`` where shapes and
masks decide, ``safety.check_numerical_properties`` where the numbers do.

:py:class:`TestTheGeometriesRefuse` breaks each condition of the geometries' functions in turn, on both layers: safe mode
refuses, unsafe mode does not, and what needs no condition is accepted. It uses public functions only, so it says what is
refused whatever does the checking.
"""
import typing
import unittest
from typing import Annotated, Optional, Union

import numpy as np

import _properties
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
import t3toolbox.uniform_tangent_vectors as ubv               # the older classes, in TestTheGeometriesRefuse
import t3toolbox.uniform_tucker_tensor_train as old_ut3
from t3toolbox.backend.algebra.ranks import compute_minimal_ranks
from t3toolbox.backend.base import common
from t3toolbox.backend.base.type_patterns import (Property, Spec, Statement, match_types, signature_patterns,
                                                  signature_statements, tuple_pattern)

SHARING = ('a', 'a', 'b')
STRUCTURE = ((6, 6, 8), (3, 3, 2), (1, 3, 2, 1))


def _bad_frame(frame):
    """The frame with its first down core doubled: not orthonormal."""
    return bvf.T3Frame((2.0 * frame.down_tucker_cores[0],) + tuple(frame.down_tucker_cores[1:]), *frame.data[1:])


class _Case:
    """Good and bad arguments of one layer, made from ragged ones."""

    def __init__(self, layer):
        np.random.seed(0)
        uniform = layer == 'uniform'
        point = ubv.UT3BasePoint.from_t3basepoint if uniform else lambda p: p
        frame = ubv.UT3Frame.from_t3frame if uniform else lambda f: f
        tangent = ubv.UT3Tangent.from_t3tangent if uniform else lambda v: v
        cotangent = ubv.UT3Cotangent.from_t3cotangent if uniform else lambda g: g
        self.t3 = old_ut3.UniformTuckerTensorTrain.from_t3 if uniform else lambda x: x
        M, S = t3m.MANIFOLD, t3m.shared(t3m.MANIFOLD, SHARING)
        x, y = (t3.TuckerTensorTrain.randn(*STRUCTURE) for _ in range(2))
        p, q = S.base_point(x), S.base_point(y)                  # tied points of one structure
        f_bad = _bad_frame(p.frame)
        v, w = S.randn(p), S.randn(q)
        untied = M.base_point(x)                                 # its Tucker cores are not tied
        self.x, self.p, self.q, self.untied = self.t3(x), point(p), point(q), point(untied)
        self.v, self.w = tangent(v), tangent(w)                  # at p, at q
        self.v_raw = tangent(M.randn(p.frame))                   # at p, not tied
        self.v_untied = tangent(M.randn(untied.frame))
        self.f, self.f_bad = frame(p.frame), frame(f_bad)
        self.p_bad = point(bvf.T3BasePoint(f_bad, p.centers))
        self.v_bad = tangent(bvf.T3Tangent(f_bad, v.coordinates))
        self.g, self.g_q = cotangent(bvf.T3Cotangent(p.frame, v.coordinates)), cotangent(bvf.T3Cotangent(q.frame, w.coordinates))
        self.g_bad = cotangent(bvf.T3Cotangent(f_bad, v.coordinates))
        self.g_untied = cotangent(bvf.T3Cotangent(untied.frame, self.v_untied.coordinates if not uniform
                                                  else M.randn(untied.frame).coordinates))


def _corewise(layer):
    """shared(COREWISE).retract's arguments: (tied point, tied vector, untied point, untied vector)."""
    np.random.seed(1)
    C = t3m.shared(t3m.COREWISE, SHARING)
    x = t3.TuckerTensorTrain.randn(*STRUCTURE)
    x = x if layer == 'ragged' else old_ut3.UniformTuckerTensorTrain.from_t3(x)
    tied = C.base_point(x)
    return C, tied, C.randn(tied), x, t3m.COREWISE.randn(tied)


class TestTheGeometriesRefuse(unittest.TestCase):

    def cases(self, layer):
        """(name, a call that breaks one condition)."""
        c, M, S = _Case(layer), t3m.MANIFOLD, t3m.shared(t3m.MANIFOLD, SHARING)
        C, tied, tied_v, untied, untied_v = _corewise(layer)
        return [
            ('inner: two frames',                 lambda: M.inner(c.v, c.w)),
            ('inner: frame',                      lambda: M.inner(c.v_bad, c.v_bad)),
            ('norm: frame',                       lambda: M.norm(c.v_bad)),
            ('riesz: frame',                      lambda: M.riesz(c.g_bad)),
            ('retract: two frames',               lambda: M.retract(c.p, c.w)),
            ('project_ambient: frame',            lambda: M.project_ambient(c.f_bad, c.x)),
            ('transport: new frame',              lambda: M.transport(c.v, c.f_bad)),
            ('randn: frame',                      lambda: M.randn(c.f_bad)),
            ('shared inner: two frames',          lambda: S.inner(c.v, c.w)),
            ('shared inner: frame',               lambda: S.inner(c.v_bad, c.v_bad)),
            ('shared norm: frame',                lambda: S.norm(c.v_bad)),
            ('shared riesz: two frames',          lambda: S.riesz(c.p, c.g_q)),
            ('shared riesz: frame',               lambda: S.riesz(c.p_bad, c.g_bad)),
            ('shared riesz: untied point',        lambda: S.riesz(c.untied, c.g_untied)),
            ('shared retract: two frames',        lambda: S.retract(c.p, c.w)),
            ('shared retract: frame',             lambda: S.retract(c.p_bad, c.v_bad)),
            ('shared retract: untied point',      lambda: S.retract(c.untied, c.v_untied)),
            ('shared retract: untied vector',     lambda: S.retract(c.p, c.v_raw)),
            ('shared project_ambient: frame',     lambda: S.project_ambient(c.p_bad, c.x)),
            ('shared project_ambient: untied',    lambda: S.project_ambient(c.untied, c.x)),
            ('shared transport: frame',           lambda: S.transport(c.v, c.p_bad)),
            ('shared transport: untied',          lambda: S.transport(c.v, c.untied)),
            ('shared randn: frame',               lambda: S.randn(c.p_bad)),
            ('shared randn: untied',              lambda: S.randn(c.untied)),
            ('shared project_tied: two frames',   lambda: S.project_tied(c.p, c.w)),
            ('shared project_tied: frame',        lambda: S.project_tied(c.p_bad, c.v_bad)),
            ('shared project_tied: untied',       lambda: S.project_tied(c.untied, c.v_untied)),
            ('shared COREWISE retract: untied point',  lambda: C.retract(untied, tied_v)),
            ('shared COREWISE retract: untied vector', lambda: C.retract(tied, untied_v)),
        ]

    def test_each_broken_condition_is_refused_in_safe_mode_only(self):
        for layer in ('ragged', 'uniform'):
            for name, call in self.cases(layer):
                with self.subTest(layer=layer, case=name):
                    with self.assertRaises(ValueError):
                        call()
                    with safety.unsafe():
                        call()

    def test_what_needs_no_condition_is_accepted(self):
        for layer in ('ragged', 'uniform'):
            c, M, S = _Case(layer), t3m.MANIFOLD, t3m.shared(t3m.MANIFOLD, SHARING)
            C, tied, tied_v, untied, untied_v = _corewise(layer)
            for name, call in [
                ('good arguments',                       lambda: (M.inner(c.v, c.v_raw), M.norm(c.v), M.riesz(c.g),
                                                                  S.riesz(c.p, c.g), S.retract(c.p, c.v), S.randn(c.p),
                                                                  S.project_tied(c.p, c.v_raw), S.transport(c.w, c.p),
                                                                  C.retract(tied, tied_v))),
                ('retract asks for no orthonormal frame', lambda: M.retract(c.p_bad, c.v_bad)),
                ('transport asks nothing of the old one', lambda: M.transport(c.v_bad, c.f)),
                ('randn, entrywise',                      lambda: M.randn(c.f_bad, entrywise=True)),
                ('COREWISE, not shared',                  lambda: t3m.COREWISE.retract(untied, untied_v)),
            ]:
                with self.subTest(layer=layer, case=name):
                    call()

    def test_other_masks_are_another_frame_in_every_mode(self):
        c = _Case('uniform')
        x = t3.TuckerTensorTrain.randn(STRUCTURE[0], (3, 2, 2), (1, 3, 2, 1))        # other ranks, the same padded widths
        p = t3m.MANIFOLD.base_point(old_ut3.UniformTuckerTensorTrain.from_t3(x, n=c.x.n, r=c.x.r))
        w = t3m.MANIFOLD.randn(p.frame)
        for mode in (safety.safe, safety.unsafe):
            with self.subTest(mode=mode.__name__), mode(), self.assertRaises(ValueError):
                t3m.MANIFOLD.inner(c.v, w)


class TestTheLanguage(unittest.TestCase):

    def test_what_cannot_be_read_is_refused_when_the_spec_is_made(self):
        for fields in (dict(properties='orthogonal'), dict(properties='minimal'), dict(properties='tied,'),
                       dict(properties='tied if'), dict(properties='tied if not'), dict(properties='tied unless flag'),
                       dict(properties='orthogonal(up[0])'), dict(frame=''), dict(frame='F, G'), dict(point='1'),
                       dict(frame='F', shape='C'), dict(properties='tied', name='x'), dict(frame=1)):
            with self.subTest(**fields), self.assertRaises(SyntaxError):
                Spec(**fields)

    def test_what_is_read(self):
        def f(
                x: Annotated[Union[t3.TuckerTensorTrain, ut3.UT3Supercores],
                             Spec(point='X', properties='orthogonal(tt[d-1]), tied if not flag')],
                y: Union[None, Annotated[t3.TuckerTensorTrain, Spec(properties='minimal ranks')],
                         Annotated[ut3.UT3Supercores, Spec(properties='tied')]],
                flag: bool = False,
        ) -> Annotated[t3.TuckerTensorTrain, Spec(properties='minimal ranks if x')]: ...
        self.assertEqual(dict(signature_statements(f)), {
            'x': (((t3.TuckerTensorTrain, ut3.UT3Supercores),
                   Statement(None, 'X', (Property('orthogonal(tt[d-1])'), Property('tied', 'flag', True)))),),
            'y': (((t3.TuckerTensorTrain,), Statement(None, None, (Property('minimal ranks'),))),
                  ((ut3.UT3Supercores,), Statement(None, None, (Property('tied'),)))),
            'return': (((t3.TuckerTensorTrain,), Statement(None, None, (Property('minimal ranks', 'x'),))),)})

    def test_the_matcher_reads_what_it_would_without_them(self):
        T = 't3.TuckerTensorTrain'
        written = (Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
                   Spec(name='tt_cores', len='d', elm_shape='C+(q[i], m[i], q[i+1])'))
        said = Spec(frame='F', properties='tied')

        def plain(a: T, b: Annotated[(T,) + written], c: Union[T, ut3.UT3Supercores], d: Optional[T]): ...

        def stated(a: Annotated[T, said], b: Annotated[(T, said) + written],
                   c: Annotated[Union[T, ut3.UT3Supercores], said], d: Optional[Annotated[T, said]]): ...
        self.assertEqual({k: v.text for k, v in signature_patterns(plain).items()},
                         {k: v.text for k, v in signature_patterns(stated).items()})

    def test_it_stands_beside_a_class_and_once(self):
        def beside_an_array(x: Annotated[np.ndarray, Spec(properties='tied')]): ...

        def twice(x: Annotated[t3.TuckerTensorTrain, Spec(frame='F'), Spec(properties='tied')]): ...
        for f in (beside_an_array, twice):
            with self.subTest(f=f.__name__), self.assertRaisesRegex(SyntaxError, 'stands beside a class'):
                signature_statements(f)


class TestWhatShapesAndMasksDecide(unittest.TestCase):
    """``minimal ranks``, ``prefix masks`` and the structure of a frame: ``match_types``, in every mode."""

    @staticmethod
    def minimal(x: Annotated[t3.TuckerTensorTrain, Spec(properties='minimal ranks')]):
        return match_types(TestWhatShapesAndMasksDecide.minimal, locals())

    @staticmethod
    def minimal_masks(x: Annotated[ut3.UT3Masks, Spec(properties='minimal ranks(N[i])')],
                      shape: Annotated[typing.Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]):
        return match_types(TestWhatShapesAndMasksDecide.minimal_masks, locals())

    @staticmethod
    def prefix(x: Annotated[ut3.UT3Masks, Spec(properties='prefix masks if flag')], flag: bool = True):
        return match_types(TestWhatShapesAndMasksDecide.prefix, locals())

    def test_minimal_ranks_are_those_of_the_rank_functions(self):
        """Of a ragged T3, of the masks of a uniform one, and of the masks of a stack of them together; the boundary legs count."""
        rng, seen = np.random.default_rng(0), set()
        N = (4, 3, 5)
        xs = []
        for _ in range(60):
            n, r = tuple(rng.integers(1, 4, 3)), tuple(rng.integers(1, 5, 4))
            if rng.random() < 0.6:
                n, r = compute_minimal_ranks(N, n, r)
            x = t3.TuckerTensorTrain.randn(N, tuple(map(int, n)), tuple(map(int, r)))
            xs.append((x, x.has_minimal_ranks()))
            seen.add(xs[-1][1])
        self.assertEqual(seen, {True, False})
        uniform = [ut3.from_t3(x, n=4, r=16)[1] for x, _ in xs]
        with safety.unsafe():
            for (x, good), u in zip(xs, uniform):
                for name, check in (('ragged', lambda: self.minimal(x)), ('masks', lambda: self.minimal_masks(u, N))):
                    with self.subTest(ranks=x.ranks, of=name):
                        if good:
                            check()
                        else:
                            with self.assertRaisesRegex(ValueError, r'x must have minimal ranks: [nr]\[\d\] = \d+ is more than'):
                                check()
        all_good = [u for (_, good), u in zip(xs, uniform) if good]
        self.minimal_masks(ut3.UT3Masks.stack(all_good), N)
        one_bad = next(u for (_, good), u in zip(xs, uniform) if not good)
        with self.assertRaisesRegex(ValueError, 'must have minimal ranks'):
            self.minimal_masks(ut3.UT3Masks.stack(all_good + [one_bad]), N)

    def test_minimal_ranks_with_sharing(self):
        """An argument named ``sharing`` makes them the shared ones: the bounds of a shared Tucker rank add over its group."""
        def shared(x: Annotated[t3.TuckerTensorTrain, Spec(properties='minimal ranks')], sharing=None):
            return match_types(shared, locals())
        x = t3.TuckerTensorTrain.randn((6, 6, 6), (4, 4, 2), (1, 2, 2, 1))       # n[0] = 4 is more than r[0]*r[1] = 2
        self.assertEqual(compute_minimal_ranks(x.shape, *x.ranks, sharing=('a', 'a', 'b')), x.ranks)
        shared(x, ('a', 'a', 'b'))
        with self.assertRaisesRegex(ValueError, r'n\[0\] = 4 is more than r\[0\]\*r\[1\] allows'):
            shared(x)

    MASKS = typing.Tuple[Annotated[np.ndarray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)', value='mn')],
                         Annotated[np.ndarray, Spec(name='tt_edge_mask', tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')]]
    SHAPE = Annotated[typing.Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    def test_masks_have_minimal_ranks_for_a_shape(self):
        """``minimal ranks(N[i])`` on masks that stand alone, checked against the rank function: one pair of masks, several shapes."""
        def f(masks: Annotated[self.MASKS, Spec(limitations='minimal ranks(N[i])')], shape: self.SHAPE):
            return match_types(f, locals())
        verdicts = set()
        for n, r in (((2, 3, 2), (1, 2, 2, 1)), ((3, 3, 2), (1, 3, 2, 1)), ((2, 2, 2), (2, 2, 2, 1))):
            masks = ut3_masking.ut3_make_masks(np.array(n), np.array(r), 4, 5)
            for shape in ((5, 6, 7), (2, 6, 7), (5, 2, 7), (3, 3, 1)):
                good = compute_minimal_ranks(shape, n, r) == (n, r)
                verdicts.add((n, good))
                with self.subTest(n=n, r=r, shape=shape):
                    self.assertEqual(_properties.holds('minimal ranks', _properties.masks_at_shape(masks, shape)), good)
                    if good:
                        f(masks, shape)
                    else:
                        with self.assertRaisesRegex(ValueError, r'masks must have minimal ranks, a limitation.*: [nr]\[\d\] = \d+ is more than'):
                            f(masks, shape)
        self.assertIn(((2, 3, 2), True), verdicts)              # the same masks, minimal for one shape and not for another
        self.assertIn(((2, 3, 2), False), verdicts)

    def test_minimal_ranks_of_masks_name_the_mode_sizes(self):
        """A signature cannot say it of masks without a shape, nor name mode sizes beside an object that has its own."""
        def no_sizes(masks: Annotated[self.MASKS, Spec(properties='minimal ranks')], shape: self.SHAPE): ...
        def no_shape(masks: Annotated[self.MASKS, Spec(properties='minimal ranks(N[i])')]): ...
        def cores(x: Annotated[typing.Tuple[
                Annotated[typing.Sequence[np.ndarray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[typing.Sequence[np.ndarray], Spec(name='tt_cores', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ], Spec(properties='minimal ranks(N[i])')]): ...
        for f, message in ((no_sizes, 'for some mode sizes'), (no_shape, 'no value of the signature is'), (cores, 'for some mode sizes')):
            with self.subTest(f=f.__name__), self.assertRaisesRegex(SyntaxError, message):
                signature_statements(f)
        with self.assertRaisesRegex(SyntaxError, 'is not a property'):                  # no other word takes them
            Spec(properties='squashed(N[i])')

    def test_masks_alone_are_squashed(self):
        """One real slot on each boundary leg, whichever it is; of a T3's two masks and of a frame's four."""
        frame_masks = typing.Tuple[tuple(Annotated[np.ndarray, Spec(name=name, tags='HOST bool', shape=shape, value=value)] for name, shape, value in (
            ('down_mask', '(d,)+C+(nD,)', 'mnD'), ('up_mask', '(d,)+C+(nU,)', 'mnU'),
            ('frame_left_mask', '(d+1,)+C+(rL,)', 'mrL'), ('frame_right_mask', '(d+1,)+C+(rR,)', 'mrR')))]

        def point(masks: Annotated[self.MASKS, Spec(limitations='squashed')]):
            return match_types(point, locals())

        def frame(masks: Annotated[frame_masks, Spec(limitations='squashed')]):
            return match_types(frame, locals())
        for first, last, good in (((1, 0, 0), (1, 0, 0), True), ((0, 1, 0), (0, 0, 1), True), ((1, 1, 0), (1, 0, 0), False), ((1, 0, 0), (0, 1, 1), False)):
            mn, mr = np.ones((2, 4), dtype=bool), np.array([first, (1, 1, 1), last], dtype=bool)
            left, right = np.array([first, (1, 1, 1), (1, 1, 1)], dtype=bool), np.array([(1, 1, 1), (1, 1, 1), last], dtype=bool)
            for f, masks in ((point, (mn, mr)), (frame, (mn, mn, left, right))):
                with self.subTest(f=f.__name__, first=first, last=last):
                    if good:
                        f(masks)
                    else:
                        with self.assertRaisesRegex(ValueError, 'must be squashed'):
                            f(masks)

    def test_squashed(self):
        """Both boundary legs of size 1: of a T3, a frame and a base point, an object or its data, and of the masks of a uniform T3 and frame."""
        P = Annotated[Union[t3.TuckerTensorTrain, ut3.UT3Masks, bvf.T3Frame, ut3.UT3FrameMasks, bvf.T3BasePoint], Spec(limitations='squashed')]

        def f(x: P):
            return match_types(f, locals())

        def raw(x: Annotated[typing.Tuple[
                Annotated[typing.Sequence[np.ndarray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[typing.Sequence[np.ndarray], Spec(name='tt_cores', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ], Spec(limitations='squashed')]):
            return match_types(raw, locals())
        # d = 6: a T3's six Tucker cores are not a uniform frame's six fields (large entries: a core read as masks shows)
        for legs, d in [(legs, 3) for legs in ((1, 1), (3, 1), (1, 2))] + [((1, 1), 6), ((2, 1), 6)]:
            for stack in ((), (2,)):
                shape, n = (5, 6, 7, 4, 5, 6)[:d], (2, 3, 2, 2, 3, 2)[:d]
                x = t3.TuckerTensorTrain.randn(shape, n, (legs[0],) + (2,) * (d - 1) + (legs[1],), stack_shape=stack)
                x = t3.TuckerTensorTrain(tuple(100.0 * B for B in x.data[0]), x.data[1])
                p = t3m.MANIFOLD.base_point(x)
                (_, masks), (_, frame_masks) = ut3.from_t3(x), ut3.from_t3basepoint(p)
                for call in (lambda: f(x), lambda: f(p), lambda: f(p.frame), lambda: f(masks), lambda: f(frame_masks),
                             lambda: raw(x.data), lambda: raw(tuple(map(list, x.data)))):
                    with self.subTest(legs=legs, d=d, stack=stack), safety.unsafe():
                        if legs == (1, 1):
                            call()
                        else:
                            with self.assertRaisesRegex(ValueError, 'must be squashed, a limitation of this implementation: its '
                                                                    'boundary legs have sizes %d and %d' % legs):
                                call()

    def test_prefix_masks(self):
        masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))[1].widened(n=4, r=3)
        self.prefix(masks)
        self.prefix(masks.direct_sum(masks), flag=False)
        with self.assertRaisesRegex(ValueError, 'x must have prefix masks: a mask has a slot of padding before a real one'):
            self.prefix(masks.direct_sum(masks))                                  # a direct sum puts the summands side by side
        self.prefix(masks)                                                       # and a refusal is not remembered

    def test_prefix_masks_leave_the_legs_out(self):
        """A gap in each mask row in turn: refused on a Tucker edge and an interior bond, and in a frame on the outer legs of its end
        cores; allowed on the two legs of the tensor. The definition the returns are tested with agrees."""
        def frame(x: Annotated[ut3.UT3FrameMasks, Spec(properties='prefix masks')]):
            return match_types(frame, locals())
        x, x_masks = ut3.zeros((4, 5, 6), (2, 3, 2), (2, 2, 2, 2))
        x, x_masks = x.widened(n=4, r=3), x_masks.widened(n=4, r=3)
        legs = {'T3': ((1, 0), (1, 3)), 'frame': ((2, 0), (3, 3))}
        for name, given, check in (('T3', x_masks, self.prefix), ('frame', ut3.MANIFOLD.base_point(x, x_masks)[1], frame)):
            for k, i in [(k, i) for k, m in enumerate(given.data) for i in range(len(m))]:
                masks = tuple(np.array(m) for m in given.data)
                masks[k][i] = np.arange(masks[k].shape[-1]) == 1                  # slot 1 real, slot 0 padding
                z = type(given)(*masks)
                with self.subTest(object=name, mask=k, row=i):
                    self.assertEqual(_properties.holds('prefix masks', z.data), (k, i) in legs[name])
                    if (k, i) in legs[name]:
                        check(z)
                    else:
                        with self.assertRaisesRegex(ValueError, 'must have prefix masks'):
                            check(z)

    def test_a_property_is_about_the_slots_that_real_names(self):
        """The cores of a T3-SVD, with junk put in the slots that are not real, are left-orthogonal on their masks and on no others."""
        rng = np.random.default_rng(0)
        x, x_masks = ut3.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)), n=4, r=3)
        cores, masks, _, _ = ut3_svd.ut3svd(x.supercores, x.shape, x_masks.data)
        real = ut3_masking.ut3_apply_masks(tuple(map(np.ones_like, cores)), x.shape, masks)
        cores = tuple(np.where(m, a, rng.standard_normal(a.shape)) for a, m in zip(cores, real))
        CORES = tuple_pattern(tucker_supercore='shape=(d,)+C+(n, N), real=(mm[i], N[i])',
                              tt_supercore='shape=(d,)+C+(r, n, r), real=(mq[i], mm[i], mq[i+1])')
        BARE = tuple_pattern(tucker_supercore='shape=(d,)+C+(n, N)', tt_supercore='shape=(d,)+C+(r, n, r)')
        MASKS, OTHER = (tuple_pattern(tucker_edge_mask='HOST bool, shape=(d,)+C+(n,), value=%s' % a,
                                      tt_edge_mask='HOST bool, shape=(d+1,)+C+(r,), value=%s' % b) for a, b in (('mm', 'mq'), ('mn', 'mr')))
        every = tuple(map(np.ones_like, masks))
        left = lambda pattern, call: _properties.holds('orthogonal(tt[d-1])', _properties.with_its_masks(cores, pattern, call, x.shape))
        self.assertTrue(left(CORES, [(MASKS, masks)]))
        self.assertTrue(left(CORES, [(OTHER, every), (MASKS, masks)]))                    # found by the letter, not by the place
        self.assertFalse(left(CORES, [(MASKS, every)]))                                   # the wrong masks
        self.assertFalse(left(BARE, [(MASKS, masks)]))                                    # no real=: every slot, junk too
        with self.assertRaisesRegex(LookupError, 'names the mask mm, and no array of the call is it'):
            left(CORES, [(OTHER, masks)])

    def test_the_letters_of_another_frame(self):
        """``F`` has its class's letters; ``G`` has its own, but for ``d``, ``N`` and the stacks."""
        for tangent, frame in ((bvf.T3Tangent, bvf.T3Frame), (ut3.UT3TangentSupercores, ut3.UT3FrameSupercores)):
            def one(v: Annotated[tangent, Spec(frame='F')], f: Annotated[frame, Spec(frame='F')]):
                return match_types(one, locals())

            def two(v: Annotated[tangent, Spec(frame='G')], f: Annotated[frame, Spec(frame='F')]):
                return match_types(two, locals())

            def points(ranks, shape=(6, 6, 8), stack=()):
                x = t3.TuckerTensorTrain.randn(shape, *ranks, stack_shape=stack)
                if frame is bvf.T3Frame:
                    return t3m.MANIFOLD.base_point(x).frame
                return ut3.MANIFOLD.base_point(*ut3.from_t3(x, N=8))[0].frame

            def randn(f):
                return t3m.MANIFOLD.randn(f) if frame is bvf.T3Frame else ut3.MANIFOLD.randn(f, None, entrywise=True)
            f, g = points(STRUCTURE[1:]), points(((2, 2, 2), (1, 2, 2, 1)))
            with self.subTest(frame=frame.__name__):
                v = randn(g)
                two(v, f)
                two(randn(f), f)                                    # G may be F
                with self.assertRaisesRegex(ValueError, 'one: .* disagree on'):
                    one(v, f)
                for other in (points(STRUCTURE[1:], (6, 6, 7)), points(STRUCTURE[1:], stack=(2,))):
                    with self.assertRaisesRegex(ValueError, r'two: .* disagree on (N|C|the number)'):
                        two(v, other)


class TestTheChecker(unittest.TestCase):

    def test_conditions(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTURE)

        def f(x: Annotated[t3.TuckerTensorTrain, Spec(properties='tied if flag')], flag=None): ...

        def g(x: Annotated[t3.TuckerTensorTrain, Spec(properties='tied if not flag')], flag=None): ...
        for function, refused in ((f, (True, ())), (g, (None, False))):
            for flag in (None, False, True, ()):
                with self.subTest(function=function.__name__, flag=flag):
                    if any(flag is r or flag == r and type(flag) is type(r) for r in refused):
                        with self.assertRaisesRegex(ValueError, 'requires x tied'):
                            safety.check_numerical_properties(function, dict(x=x, flag=flag), sharing=SHARING)
                    else:
                        safety.check_numerical_properties(function, dict(x=x, flag=flag), sharing=SHARING)

    def test_what_has_no_check_cannot_be_asked_of_an_argument(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTURE)

        def gauged(x: Annotated[t3.TuckerTensorTrain, Spec(properties='gauged')]): ...

        def unknown_condition(x: Annotated[t3.TuckerTensorTrain, Spec(properties='tied if flag')]): ...
        for f in (gauged, unknown_condition):
            with self.subTest(f=f.__name__), self.assertRaises(SyntaxError):
                safety.check_numerical_properties(f, dict(x=x))

    def test_masks_in_another_argument(self):
        """Two tangents, each read through the masks that the signature names: the frames are compared at the real slots."""
        np.random.seed(0)
        (v, masks), (w, _) = (ut3.from_t3tangent(t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn(*STRUCTURE)).frame)) for _ in range(2))
        tangent = lambda v, padding=0.0: ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(
            *(np.where(real != 0, a, padding) for a, real in zip(v.frame.supercores, ufv_masking.ufv_apply_frame_masks(
                tuple(map(np.ones_like, v.frame.supercores)), v.frame.shape, masks.data))), v.frame.shape), v.coordinates)

        def f(u: Annotated[ut3.UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
              v: Annotated[ut3.UT3TangentSupercores, Spec(frame='F')], masks: Union[ut3.UT3FrameMasks, None]):
            match_types(f, locals())
            safety.check_numerical_properties(f, locals())
        f(tangent(v), tangent(v, 7.0), masks)                                              # the padding is not compared
        with self.assertRaisesRegex(ValueError, 'f, the arguments u and v: .*different frames'):
            f(tangent(v), tangent(w), masks)
        with self.assertRaisesRegex(ValueError, 'orthonormal frame'):
            f(tangent(v, 7.0), tangent(v, 7.0), None)                                  # None: every slot is real

        def unnamed(u: Annotated[ut3.UT3TangentSupercores, Spec(properties='orthonormal frame')]): ...
        with self.assertRaisesRegex(SyntaxError, 'names the mask mnD, and no array of the call is it'):
            safety.check_numerical_properties(unnamed, dict(u=tangent(v)))

    def test_a_refusal_names_the_function_and_the_arguments(self):
        c = _Case('ragged')
        with self.assertRaisesRegex(ValueError, r'ManifoldGeometry\.inner, the arguments u and v: .*different frames'):
            t3m.MANIFOLD.inner(c.v, c.w)

    def test_under_jit_the_numbers_are_not_checked(self):
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax
        c = _Case('ragged')
        jax.jit(lambda u, v: t3m.MANIFOLD.inner(u, v))(c.v_bad.to_jax(), c.v_bad.to_jax())


if __name__ == '__main__':
    unittest.main()
