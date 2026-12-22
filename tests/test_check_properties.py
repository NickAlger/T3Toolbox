# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The properties that signatures state (``Spec(frame=, properties=)``) and the checker that reads them,
``safety.check_properties``.

:py:class:`TestTheGeometriesRefuse` breaks each condition of the geometries' functions in turn, on both layers: safe mode
refuses, unsafe mode does not, and what needs no condition is accepted. It uses public functions only, so it says what is
refused whatever does the checking.
"""
import unittest
from typing import Annotated, Optional, Union

import numpy as np

import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.base import common
from t3toolbox.backend.base.type_patterns import Property, Spec, Statement, signature_patterns, signature_statements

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
        self.t3 = ut3.UniformTuckerTensorTrain.from_t3 if uniform else lambda x: x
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
    x = x if layer == 'ragged' else ut3.UniformTuckerTensorTrain.from_t3(x)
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
        p = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(x, n=c.x.n, r=c.x.r))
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
                x: Annotated[Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],
                             Spec(point='X', properties='orthogonal(tt[d-1]), tied if not flag')],
                y: Union[None, Annotated[t3.TuckerTensorTrain, Spec(properties='minimal ranks')],
                         Annotated[ut3.UniformTuckerTensorTrain, Spec(properties='tied')]],
                flag: bool = False,
        ) -> Annotated[t3.TuckerTensorTrain, Spec(properties='minimal ranks if x')]: ...
        self.assertEqual(dict(signature_statements(f)), {
            'x': (((t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain),
                   Statement(None, 'X', (Property('orthogonal(tt[d-1])'), Property('tied', 'flag', True)))),),
            'y': (((t3.TuckerTensorTrain,), Statement(None, None, (Property('minimal ranks'),))),
                  ((ut3.UniformTuckerTensorTrain,), Statement(None, None, (Property('tied'),)))),
            'return': (((t3.TuckerTensorTrain,), Statement(None, None, (Property('minimal ranks', 'x'),))),)})

    def test_the_matcher_reads_what_it_would_without_them(self):
        T = 't3.TuckerTensorTrain'
        written = (Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
                   Spec(name='tt_cores', len='d', elm_shape='C+(q[i], m[i], q[i+1])'))
        said = Spec(frame='F', properties='tied')

        def plain(a: T, b: Annotated[(T,) + written], c: Union[T, ut3.UniformTuckerTensorTrain], d: Optional[T]): ...

        def stated(a: Annotated[T, said], b: Annotated[(T, said) + written],
                   c: Annotated[Union[T, ut3.UniformTuckerTensorTrain], said], d: Optional[Annotated[T, said]]): ...
        self.assertEqual({k: v.text for k, v in signature_patterns(plain).items()},
                         {k: v.text for k, v in signature_patterns(stated).items()})

    def test_it_stands_beside_a_class_and_once(self):
        def beside_an_array(x: Annotated[np.ndarray, Spec(properties='tied')]): ...

        def twice(x: Annotated[t3.TuckerTensorTrain, Spec(frame='F'), Spec(properties='tied')]): ...
        for f in (beside_an_array, twice):
            with self.subTest(f=f.__name__), self.assertRaisesRegex(SyntaxError, 'stands beside a class'):
                signature_statements(f)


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
                            safety.check_properties(function, dict(x=x, flag=flag), sharing=SHARING)
                    else:
                        safety.check_properties(function, dict(x=x, flag=flag), sharing=SHARING)

    def test_what_has_no_check_cannot_be_asked_of_an_argument(self):
        x = t3.TuckerTensorTrain.randn(*STRUCTURE)

        def gauged(x: Annotated[t3.TuckerTensorTrain, Spec(properties='gauged')]): ...

        def unknown_condition(x: Annotated[t3.TuckerTensorTrain, Spec(properties='tied if flag')]): ...
        for f in (gauged, unknown_condition):
            with self.subTest(f=f.__name__), self.assertRaises(SyntaxError):
                safety.check_properties(f, dict(x=x))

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
