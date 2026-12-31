# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""The tools that read the signature comments: the reader (``_signature_comments.py``) on small sources, each rewrite
once and each refusal to guess once, and test mode (``_comment_test_mode.py``) on toy functions with true and false
comments, eagerly and under ``jax.jit``.
"""
import importlib.util
import io
import json
import os
import tempfile
import typing
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

import _comment_test_mode as mode
import _signature_comments as reader
from t3toolbox.backend.base.type_patterns import Spec


def read(comment, stack_word='stack'):
    return reader.classify(reader.Comment('f.py', 'f', 'f', False, 1, 'x', comment, 'words'), stack_word)


def texts(c):
    return [text for _, text in c.readings]


class TestFindingTheComments(unittest.TestCase):

    def test_parameters_continuations_one_line_defs_and_tuple_returns(self):
        source = '''
def f(
        a,         # shape=C+(n,)
        b=None,    # len=d,
                   #   elm_shape=(r[i],)
        c=1, e=2,  # shared by two parameters: nobody's
) -> typ.Tuple[
    NDArray,       # shape=(n,)
    typ.Tuple[
        NDArray,   # shape=C
        NDArray,   # shape=K
    ],
]:
    pass

class A:
    def g(self, x) -> NDArray:  # shape=K+C
        def inner(y):  # shape=(m,)
            pass
'''
        found = {(c.function, c.target): c for c in reader.read_source('t3toolbox/m.py', source)}
        self.assertEqual(sorted(found), [('A.g', '->'), ('A.g.inner', 'y'), ('f', '->[0]'), ('f', '->[1][0]'),
                                         ('f', '->[1][1]'), ('f', 'a'), ('f', 'b')])
        self.assertEqual([found[k].nested for k in [('A.g', '->'), ('A.g.inner', 'y')]], [False, True])
        self.assertEqual(found[('f', 'b')].written, 'len=d, elm_shape=(r[i],)')
        self.assertEqual(found[('f', '->[1][1]')].readings, ((None, 'shape=K'),))
        self.assertEqual(found[('A.g', '->')].module, 't3toolbox.m')


class TestTheRewrites(unittest.TestCase):
    """Each rewrite once: the reading, and the rewrite named."""

    def check(self, comment, readings, rewrite, stack_word='stack', weak=()):
        c = read(comment, stack_word)
        self.assertEqual(c.cls, 'read', c.reason)
        self.assertEqual(texts(c), readings)
        self.assertIn(rewrite, c.rewrites)
        self.assertEqual(c.weak, weak)

    def test_as_written(self):
        c = read("'open' | 'ones' | (r[0],) | C+(r[0],)")
        self.assertEqual((c.cls, c.rewrites), ('read', ()))
        for text in ('None | ragged or uniform, len=d, elm_shape=C+(n[i],)', 'None | HOST bool, shape=(n,)',
                     'None | (V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])'):
            c = read(text)                                    # a tag sits in its member; a tuple of parts beside None
            self.assertEqual((c.cls, texts(c), c.rewrites), ('read', [text], ()), c.reason)

    def test_role_and_note(self):
        self.check('the singular values, shape=C+(n,)', ['shape=C+(n,)'], 'role')
        self.check('shape=C+(n,): the singular values', ['shape=C+(n,)'], 'note')

    def test_kinds(self):
        self.check("the data: probe len=d, F+W+(Ni,); apply F+W; entries W+(1,); None = ones",
                   ['len=d, elm_shape=F+W+(N[i],)', 'shape=F+W', 'shape=W+(1,)', 'None'], 'kinds', weak=('kinds',))
        self.assertEqual([label for label, _ in read('probe (d,)+F; apply F; entries ()').readings],
                         ['probe', 'apply', 'entries'])

    def test_none_in_the_note_and_or(self):
        self.check('shape=C+(r,); None if the leg is open', ['shape=C+(r,) | None'], 'None in the note')
        self.check('shape=(r0,) or C+(r0,)', ['shape=(r[0],) | shape=C+(r[0],)'], 'or')
        self.check('shape=C+(r,), or None', ['shape=C+(r,) | None'], 'or None')
        self.check('ragged or uniform, len=d, elm_shape=C+(n[i],); None = ones',      # the tag is not an "or"
                   ['ragged or uniform, len=d, elm_shape=C+(n[i],) | None'], 'None in the note')
        self.check('(V, H), each len=d, elm_shapes K+C+(nU[i],), K+C+(nD[i],); None = zero',
                   ['(V, H), each len=d, elm_shapes K+C+(nU[i],), K+C+(nD[i],) | None'], 'None in the note')

    def test_names(self):
        self.check('len=d, elm_shape=C+(rLi, nDi, rR(i+1))', ['len=d, elm_shape=C+(rL[i], nD[i], rR[i+1])'],
                   'glued family')
        self.check('shape=C+(N0,...,N(d-1))', ['shape=C+(N[0],...,N[d-1])'], 'whole family')
        self.check('len=d, elm_shape=F_in_i+W+(N[i],)', ['len=d, elm_shape=F_in[i]+W+(N[i],)'], 'F_in_i')
        self.check('shape=[K]+C', ['shape=K+C'], '[K]')
        self.check('shape=C+[rL0]+(N0,...,N(d-1))', ['shape=C+[(rL[0],)]+(N[0],...,N[d-1])'], 'bare leg')

    def test_stack_shape_is_C_where_the_function_writes_C_and_stack_elsewhere(self):
        self.check('shape=stack_shape+(n,)', ['shape=C+(n,)'], 'stack_shape', stack_word='C')
        self.check('shape=stack_shape+(n,)', ['shape=stack+(n,)'], 'stack_shape', stack_word='stack')
        self.assertTrue(reader._has_group_C('shape=K+C+(n,)'))
        self.assertFalse(reader._has_group_C('the C code'))

    def test_containers(self):
        self.check('len=d, C+(n[i],)', ['len=d, elm_shape=C+(n[i],)'], 'elm_shape=')
        self.check('(V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))',
                   ['(V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])'], 'each len=d')

    def test_an_unguarded_W_is_read_both_ways(self):
        self.check('len=d, elm_shape=[W]+K+C+(N[i],)',
                   ['len=d, elm_shape=W+K+C+(N[i],)', 'len=d, elm_shape=K+C+(N[i],)'], '[W]', weak=('[W]',))


class TestNoGuessing(unittest.TestCase):
    """Where a comment can be read two ways it is unreadable, with the reason."""

    def check(self, comment, reason):
        c = read(comment)
        self.assertEqual(c.cls, 'unreadable', c.readings)
        self.assertTrue(c.reason.startswith(reason), c.reason)

    def test_refusals(self):
        self.check('len=d, elm_shape=C+(kLi, n[i])', 'glued name')
        self.check('len=m, elm_shape=(M_j,)', 'glued name')
        self.check('shape=(N1,...,Nd)', 'glued index')
        self.check('shape=C+(r[i],)', 'one element')
        self.check('(Na, Rb)', 'a bare tuple')
        self.check('K+C', 'a bare group')
        self.check('(D, U, L, R), each len=d', 'a tuple named by its parts')
        self.check('tucker_cores, each shape = stack + (n, N)', 'a container in prose')
        self.check('len=d, the ranks (d,)+C', 'ambiguous end')
        self.check('a block table: (d,)+F or F', 'ambiguous end')
        self.check('X*, stack [W]+K+C', 'names a stack')
        self.check('-> shape=K+C', 'a map')
        self.check('shape=min(F_in, F)+W', 'arithmetic')
        self.check('shape=(..., n)', 'the anonymous')
        self.check('len=d, elm_shape=W+(Ni,); or packed (d,)+W+(N,)', 'the note states another form')
        self.check('int, shape=W, an axis 1 where the other is wider (it broadcasts)', 'ambiguous end')
        self.check('the block shape: probe (d,)+F; apply F; entries ()', 'the prose says "shape"')

    def test_a_comment_on_some_kinds_says_nothing_of_the_others(self):
        c = read('the data: probe len=d, F+W+(Ni,)')
        self.assertEqual(c.readings, (('probe', 'len=d, elm_shape=F+W+(N[i],)'),))
        self.assertEqual([mode._speaks_of(c, kind) for kind in ('probe', 'apply', None)], [True, False, False])

    def test_words_are_not_counted(self):
        for words in ('the step size', 'None: the default rule', 'max over the leading axis + the gram axes'):
            self.assertEqual(read(words).cls, 'words')


TOY = '''
def true_comment(
        cores,   # len=d, elm_shape=C+(r[i], n[i], r[i+1])
        x,       # shape=C+(n[0],)
) -> NDArray:    # shape=C
    pass

def false_comment(
        a,       # shape=C+(n,)
) -> NDArray:    # shape=C+(n,)
    pass

def weak(
        c,               # shape=W+C
) -> typ.Tuple[NDArray, ...]:  # len=d, elm_shape=[W]+K+C+(n[i],)
    pass

def boundary(
        a,               # shape=C+(n,)
        left_boundary,   # the closing vector, prose only
) -> NDArray:            # shape=C+[(r[0],)]
    pass
'''


PIECE = '''
def piece(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        result,
) -> Annotated[
    Tuple[
        Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='e', elm_shape='C+(m[i], M[i])')],
        Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='e', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='%s')
]:
    return result
'''


def _wrapped(test, function, body):
    """``body`` wrapped with the comments of ``function`` in TOY, recorded under a module of the test's own."""
    comments = [c for c in reader.read_source('toys/%s.py' % test, TOY) if c.function == function]
    return mode.wrap(body, comments)


def _records(test, function):
    name = 'toys.%s:%s' % (test, function)
    return {outcome: count for (fn, outcome, _), (count, _) in mode._RECORDS.items() if fn == name}


class TestTestMode(unittest.TestCase):

    def test_a_true_comment_fits_and_a_false_one_is_recorded(self):
        def true_comment(cores, x):
            return np.zeros(cores[0].shape[:-3])
        f = _wrapped('fits', 'true_comment', true_comment)
        cores = [np.zeros((2, 1, 3, 4)), np.zeros((2, 4, 5, 1))]
        self.assertEqual(f(cores, np.zeros((2, 3))).shape, (2,))
        self.assertEqual(f(cores, np.zeros((2, 3))).shape, (2,))           # the second call is remembered
        self.assertEqual(_records('fits', 'true_comment'), {'fit': 2})

        def false_comment(a):
            return a.sum(-1)
        g = _wrapped('fits', 'false_comment', false_comment)
        g(np.zeros((2, 3)))
        records = {first: example for (fn, outcome, first), (_, example) in mode._RECORDS.items()
                   if fn == 'toys.fits:false_comment'}
        self.assertEqual(_records('fits', 'false_comment'), {'returns refused': 1})
        first, example = next(iter(records.items()))
        self.assertTrue(first.startswith('false_comment: returned'), first)
        self.assertEqual(example['returned'], {'->': '(2,) float64'})

    def test_it_never_raises_and_passes_through(self):
        def false_comment(a):
            if a is None:
                raise KeyError('mine')
            return 'untouched'
        g = _wrapped('raises', 'false_comment', false_comment)
        with self.assertRaises(KeyError):
            g(None)                                   # refused, and the function raised
        self.assertEqual(g(np.zeros(3, dtype=int)), 'untouched')
        self.assertEqual(g(5), 'untouched')            # a number is an array of shape (): refused, returned
        self.assertEqual(_records('raises', 'false_comment'),
                         {'refused, raised': 1, 'refused, returned': 1, 'returns refused': 1})

    def test_an_object_in_a_field_is_matched_as_its_class(self):
        '''A batch holds its sample as a sequence of arrays or as a PackedVectors: each form fits, with the batch's own
        jet shape for F, and a false return is still recorded.'''
        import t3toolbox.fitting as fitting
        comments = [c._replace(module='toys.objects') for c in reader.read_library()
                    if (c.module, c.function) == ('t3toolbox.fitting', 'ProbeBatch.data_metric')]
        jets = lambda shape: [np.ones((2, 7, N)) for N in shape]
        ragged = fitting.ProbeBatch((1,), jets((4, 5, 6)), jets((4, 5, 6)))
        packed = ragged.pack()
        other = fitting.ProbeBatch((1,), jets((4, 5, 3)), jets((4, 5, 3))).pack(N=6)     # other mode sizes
        same = mode.wrap(lambda self, r: r, comments)
        same(ragged, ragged.y)
        same(packed, packed.y)
        self.assertEqual(_records('objects', 'ProbeBatch.data_metric'), {'fit': 2})
        mode.wrap(lambda self, r: other.y, comments)(packed, packed.y)
        self.assertEqual(_records('objects', 'ProbeBatch.data_metric'), {'fit': 2, 'returns refused': 1})

    def test_a_verdict_is_not_remembered_for_other_masks(self):
        from t3toolbox.backend.base.type_patterns import type_pattern
        text = 'HOST bool, shape=(d,)+(n,), value=mn'
        comments = [reader.Comment('f.py', 'toys.masks', 'f', False, 1, name, text, 'read', ((None, text),),
                                   patterns=(type_pattern(text),)) for name in ('a', 'b')]
        f = mode.wrap(lambda a, b: None, comments)
        x, y = np.array([[True, False]] * 2), np.array([[False, True]] * 2)
        f(x, y), f(x, x)
        self.assertEqual(_records('masks', 'f'), {'refused, returned': 1, 'fit': 1})

    def test_the_boundary_tag_comes_from_the_argument_even_when_its_comment_is_words(self):
        def boundary(a, left_boundary):
            return a if isinstance(left_boundary, str) else a.sum(-1)     # an open end keeps the leg
        h = _wrapped('tags', 'boundary', boundary)
        h(np.zeros((2, 3)), 'open')
        h(np.zeros((2, 3)), np.ones(3))
        h(np.zeros((2, 3)), np.ones(3)).shape
        self.assertEqual(_records('tags', 'boundary'), {'fit': 3})

    def test_a_weak_reading_is_refused_only_if_every_reading_is(self):
        def weak(c):
            return (np.zeros(4), np.zeros(5))         # W summed: K+C+(n,), with W+C against K+C left unsplit
        _wrapped('weak', 'weak', weak)(np.zeros(6))
        self.assertEqual(_records('weak', 'weak'), {'not checkable': 1})

    def test_a_class_name_alone_in_a_return_is_the_structure_of_self(self):
        import t3toolbox.tucker_tensor_train as t3
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 't3toolbox',
                            'tucker_tensor_train.py')
        with open(path, encoding='utf-8') as f:
            comments = [c for c in reader.read_source('t3toolbox/tucker_tensor_train.py', f.read())
                        if c.function == 'TuckerTensorTrain.to_numpy']
        self.assertEqual({c.target for c in comments}, {'self', '->'})
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
        before = {key: list(entry) for key, entry in mode._RECORDS.items()}
        mode.wrap(lambda self: self.reverse(), comments)(x)          # a train of other ranks than self's
        mine = {key[1] for key in mode._RECORDS if key[0].endswith(':TuckerTensorTrain.to_numpy')
                and key not in before}
        mode._RECORDS.clear()                                        # not a finding of the suite's own run
        mode._RECORDS.update(before)
        self.assertEqual(mine, {'returns refused'})

    def test_a_property_of_the_return_given_another_of_the_argument(self):
        '''``P if x is Q``, stated of a function that returns the T3 it is handed: asked for P where ``x`` has Q, and only there.
        ``y`` has no property.'''
        import t3toolbox.tucker_tensor_train as t3
        np.random.seed(0)
        y = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 3, 2))
        left = y.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
        P, Q = 'orthogonal(tt[e-1])', 'orthogonal(tt[d-1])'                       # left-orthogonal form, of the piece and of x
        for name, said, x, result, outcome in (
                ('holds',         P + ' if x is ' + Q,                      left, left.segment(0, 2), {'fit': 1}),
                ('is_false',      P + ' if x is ' + Q,                      left, y.segment(0, 2),    {'fit': 1, 'returns refused': 1}),
                ('is_not_asked',  P + ' if x is ' + Q,                      y,    y.segment(0, 2),    {'fit': 1}),
                ('two_words',     'orthogonal(tt[0]) if x is ' + Q,         left, left.reverse(),     {'fit': 1}),
                ('two_words_bad', 'orthogonal(tt[0]) if x is ' + Q,         left, left,               {'fit': 1, 'returns refused': 1}),
                ('wrong_length',  'orthogonal(tt[d-1]) if x is ' + Q,       left, left.segment(0, 2), {'fit': 1, 'returns not checkable': 1})):
            with self.subTest(name):
                names = dict(Annotated=typing.Annotated, NDArray=np.ndarray, Sequence=typing.Sequence, Spec=Spec, Tuple=typing.Tuple)
                exec(PIECE % said, names)
                mode.wrap(names['piece'], reader.read_source('toys/%s.py' % name, PIECE % said))(x.data, result.data)
                self.assertEqual(_records(name, 'piece'), outcome)

    def test_the_tied_members_of_a_return_have_equal_numbers(self):
        source = ("def tied(x: Annotated[NDArray, Spec(shape='(m,)')], result, sharing: Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,\n"
                  ") -> Tuple[Annotated[Sequence[NDArray], Spec(name='down', len='d', elm_shape='(n[i], N[i])', tied_by='g')],\n"
                  "           Annotated[NDArray, Spec(name='up', shape='(m,)')]]:\n"
                  "    return result\n")
        x, A, B = np.zeros(2), np.ones((2, 3)), np.zeros((2, 3))
        for name, down, sharing, outcome in (
                ('equal',      (A, B, A),         ('a', 'b', 'a'), {'fit': 1}),
                ('rounding',   (A, B, A + 1e-12), ('a', 'b', 'a'), {'fit': 1}),
                ('not_equal',  (A, B, B),         ('a', 'b', 'a'), {'fit': 1, 'returns refused': 1}),
                ('not_shared', (A, B, B),         None,            {'fit': 1})):
            with self.subTest(name):
                names = dict(Annotated=typing.Annotated, NDArray=np.ndarray, Optional=typing.Optional, Sequence=typing.Sequence, Spec=Spec, Tuple=typing.Tuple)
                exec(source, names)
                mode.wrap(names['tied'], reader.read_source('toys/%s.py' % name, source))(x, (down, x), sharing)
                self.assertEqual(_records(name, 'tied'), outcome)

    def test_a_return_that_cannot_be_checked_is_a_finding_where_it_writes_a_sum(self):
        source = ("def unchecked(\n"
                  "        a: Annotated[NDArray, Spec(shape='C+(n,)')],\n"
                  ") -> Annotated[NDArray, Spec(shape='C+(n+m,)')]:\n"
                  "    pass\n")
        comments = reader.read_source('toys/sums.py', source)
        mode.wrap(lambda a: np.zeros((2, 5)), comments)(np.zeros((2, 3)))      # nothing binds m
        self.assertEqual(_records('sums', 'unchecked'), {'returns not checkable': 1})

    def test_the_first_overload_stub_that_fits_a_call_is_its_case(self):
        source = ("@overload\n"
                  "def cases(a: Annotated[NDArray, Spec(shape='C+(n,)')]) -> Annotated[NDArray, Spec(shape='C+(n+1,)')]:\n"
                  "    ...\n"
                  "@overload\n"
                  "def cases(a: Annotated[NDArray, Spec(shape='()')]) -> Annotated[NDArray, Spec(shape='(2,)')]: ...\n"
                  "def cases(a):\n"
                  "    pass\n")
        comments = reader.read_source('toys/cases.py', source)
        self.assertEqual({(c.case, c.target) for c in comments}, {(0, 'a'), (0, '->'), (1, 'a'), (1, '->')})
        f = mode.wrap(lambda a: np.zeros(3) if np.ndim(a) == 0 else np.zeros(a.shape[:-1] + (a.shape[-1] + 1,)),
                      comments)
        f(np.zeros((4, 5)))                          # the first case, true
        f(np.zeros(()))                              # the second case, whose return is false
        f(None)                                      # no case
        self.assertEqual(_records('cases', 'cases'), {'fit': 1, 'returns refused': 1, 'refused, returned': 1})

    def test_the_group_census_records_each_group_empty_or_not_and_who_called(self):
        source = ("def summed(a: Annotated[NDArray, Spec(shape='K+C+(n,)')],\n"
                  "           c: Annotated[NDArray, Spec(shape='C')]) -> Annotated[NDArray, Spec(shape='K+C')]:\n"
                  "    pass\n")

        def summed(a, c):
            if c.size == 0:
                raise ValueError('mine')
            return a.sum(-1)
        f = mode.wrap(summed, reader.read_source('toys/census.py', source))

        def seen():
            return {s[1:] for s in mode._GROUPS if s[0] == 'toys.census:summed'}
        with self.assertRaises(ValueError):
            f(np.zeros((0, 3)), np.zeros((0,)))      # it raised: not counted
        f(np.zeros((4, 3)), np.zeros((5,)))          # its inputs do not fit: not counted
        self.assertEqual(seen(), set())
        f(np.zeros((2, 3)), np.zeros(()))
        self.assertEqual(seen(), {('K', 'nonempty', True), ('C', 'empty', True)})
        library = {'f': f, 'a': np.zeros((2, 3)), 'c': np.zeros((2,))}
        exec(compile('f(a, c)', 'not_a_test.py', 'exec'), library)
        self.assertEqual(seen(), {('K', 'nonempty', True), ('C', 'empty', True),
                                  ('K', 'empty', False), ('C', 'nonempty', False)})

    def test_the_group_census_does_not_guess_which_of_two_unsplit_groups_is_nonempty(self):
        source = ("def one(a: Annotated[NDArray, Spec(shape='K+C+(n,)')]) -> None:\n"
                  "    pass\n")
        f = mode.wrap(lambda a: None, reader.read_source('toys/unsplit.py', source))
        f(np.zeros((2, 3)))
        f(np.zeros((3,)))                            # no axes to split: both are empty
        self.assertEqual({s[1:3] for s in mode._GROUPS if s[0] == 'toys.unsplit:one'},
                         {('K', 'unsplit'), ('C', 'unsplit'), ('K', 'empty'), ('C', 'empty')})

    def test_the_group_census_records_the_jet_axes_from_the_order(self):
        """``order`` gives ``F``. A group per mode, ``F_in[i]``, is empty if it is ``()`` in every mode."""
        source = ("def jets(ww: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F_in[i]+W+(N[i],)')], order=()\n"
                  "         ) -> Annotated[NDArray, Spec(shape='F+W')]:\n"
                  "    pass\n")

        def jets(ww, order=()):
            return np.zeros(tuple(n + 1 for n in order) + (7,))
        f = mode.wrap(jets, reader.read_source('toys/jets.py', source))

        def seen():
            return {s[1:3] for s in mode._GROUPS if s[0] == 'toys.jets:jets' and s[1] != 'W'}
        f([np.zeros((7, 4)), np.zeros((7, 5))])
        self.assertEqual(seen(), {('F', 'empty'), ('F_in', 'empty')})
        first = set(mode._GROUPS)
        f([np.zeros((2, 7, 4)), np.zeros((1, 7, 5))], order=(3,))
        self.assertEqual(seen() - {s[1:3] for s in first if s[0] == 'toys.jets:jets'}, {('F', 'nonempty'), ('F_in', 'nonempty')})

    def test_under_jit_it_reads_shapes_and_does_not_retrace(self):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest('jax is not installed')
        traces = []

        def true_comment(cores, x):
            traces.append(1)
            return jnp.zeros(cores[0].shape[:-3])
        f = jax.jit(_wrapped('jit', 'true_comment', true_comment))
        cores = [jnp.zeros((2, 1, 3, 4)), jnp.zeros((2, 4, 5, 1))]
        f(cores, jnp.zeros((2, 3)))
        f(cores, jnp.ones((2, 3)))
        self.assertEqual(len(traces), 1)
        self.assertEqual(_records('jit', 'true_comment'), {'fit': 1})


def _tool():
    """``tools/signature_comments.py``, imported by path (``tools`` is not a package)."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'signature_comments.py')
    spec = importlib.util.spec_from_file_location('signature_comments_tool', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


class TestFindingsAgainstTheList(unittest.TestCase):
    """check-findings on hand-made records: a listed finding passes, a new one fails, a listed one that did not occur
    is a note."""

    def test_listed_new_and_gone(self):
        tool = _tool()
        record = {'outcome': 'returns refused', 'count': 1, 'example': {'message': ''}}
        old = dict(record, function='t3toolbox.m:f', first_line='f: returned has shape (2, 3); its comment says (4,)')
        new = dict(record, function='t3toolbox.m:g', first_line='g: returned[0] and x disagree on d.')
        listed = {'returns refused': ['t3toolbox.m:f | f: returned has shape #; its comment says #',
                                      't3toolbox.m:h | h: gone'], 'refused, returned': []}
        with tempfile.TemporaryDirectory() as folder:
            for i, records in enumerate(([old], [new, dict(old, first_line=old['first_line'].replace('2', '5'))])):
                with open(os.path.join(folder, 'records_gw%d.json' % i), 'w') as f:
                    json.dump({'calls': {}, 'wrapped': [], 'not_reached': {}, 'records': records}, f)
            with open(os.path.join(folder, 'list.json'), 'w') as f:
                json.dump(listed, f)
            tool.TEST_MODE_FINDINGS = os.path.join(folder, 'list.json')
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failed:
                tool.check_findings([folder])
            self.assertEqual(str(failed.exception).count('findings of test mode are not on'), 1)
            self.assertIn('note: listed under "returns refused" and did not occur in this run: t3toolbox.m:h',
                          out.getvalue())
            self.assertIn('NEW', out.getvalue())
            self.assertIn('t3toolbox.m:g | g: returned[#] and x disagree on d.', out.getvalue())
            self.assertNotIn('m.py: f', out.getvalue())      # f is listed, at any sizes

            listed['returns refused'].append('t3toolbox.m:g | g: returned[#] and x disagree on d.')
            with open(tool.TEST_MODE_FINDINGS, 'w') as f:
                json.dump(listed, f)
            out = io.StringIO()
            with redirect_stdout(out):
                tool.check_findings([folder])                # passes, with the note
            self.assertIn('note: ', out.getvalue())
            self.assertIn('2 findings, all on the list', out.getvalue())


class TestWhatASignatureAdmitsForAGroupOfAxes(unittest.TestCase):

    def admitted(self, arguments):
        return reader.admitted_groups(reader.read_source('toys/m.py', 'def f(%s):\n    pass\n' % arguments))

    def test_every_group_it_writes_admits_both_cases_but_those_that_are_never_empty(self):
        both = ('empty', 'nonempty')
        self.assertEqual(self.admitted("a: Annotated[NDArray, Spec(shape='F+a_new_name+(n,)')], "
                                       "ww: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F_in[i]+W+(N[i],)')], "
                                       "b: Annotated[NDArray, Spec(shape='E_left')]"),
                         {'F': both, 'a_new_name': both, 'F_in': both, 'W': both})

    def test_an_equation_admits_the_group_empty_only_and_one_with_a_condition_both(self):
        batch = "y: Annotated[NDArray, Spec(shape='W+C')], "
        x = "x: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])'), Spec(%s)]"
        both = ('empty', 'nonempty')
        for said, cases in (("limitations='C=()'", ('empty',)), ("properties='C=()'", ('empty',)),
                            ("limitations='C=() if rtol, C=() if atol'", both), ("limitations='W=() if rtol'", both)):
            with self.subTest(said):
                self.assertEqual(self.admitted(batch + x % said), {'W': both, 'C': cases})

    def test_in_the_library(self):
        comments = {}
        for c in reader.read_library():
            comments.setdefault('%s:%s' % (c.module, c.function), []).append(c)
        both, empty = ('empty', 'nonempty'), ('empty',)
        for function, letter, cases in (
                ('t3toolbox.tucker_tensor_train:TuckerTensorTrain.norm', 'C', both),
                ('t3toolbox.manifold:ManifoldGeometry.inner', 'K', both),
                ('t3toolbox.optimizers:newton_cg', 'C', empty),                             # its x0: C=()
                ('t3toolbox.optimizers:newton_cg', 'W', both),
                ('t3toolbox.optimizers:newton_cg', 'F', both),                              # the jets of its batch
                ('t3toolbox.backend.algebra.utv_operations:utv_corewise_inner', 'S', both),
                ('t3toolbox.backend.optimization.optimizers:newton_cg', 'C', empty),
                ('t3toolbox.backend.optimization.optimizers:_resolve_g0_reference', 'C', empty),   # stated of a frame whose type has no shapes
                ('t3toolbox.tucker_tensor_train:TuckerTensorTrain.t3svd', 'C', both),              # C=() if rtol
                ('t3toolbox.tangent_vectors:T3Tangent.align_augmented', 'K', empty),
                ('t3toolbox.backend.algebra.t3_svd:dense_ttsvd', 'C', None)):
            with self.subTest(function, letter=letter):
                self.assertEqual(reader.admitted_groups(comments[function]).get(letter), cases)

    def test_the_groups_that_are_never_empty_are_all_in_use(self):
        '''One whose name the library no longer writes would hide a later group of that name.'''
        used = {name for c in reader.read_library() if c.cls == 'read'
                for p in c.patterns or [reader.type_pattern(text) for _, text in c.readings]
                for name, kind in p.names if kind in ('group', 'mode group')}
        self.assertEqual(set(reader.NEVER_EMPTY) - used, set())


class TestTheGroupCensusAgainstTheList(unittest.TestCase):

    def test_listed_new_and_gone(self):
        tool, f, g = _tool(), 't3toolbox.m:f', 't3toolbox.m:g'
        tool.expected_groups = lambda functions: [(h, 'C', case) for h in functions for case in ('empty', 'nonempty')]
        empty, nonempty = 'never called with the group empty', 'never called with the group nonempty'
        with tempfile.TemporaryDirectory() as folder:
            tool.GROUP_GAPS = os.path.join(folder, 'list.json')
            for i, groups in enumerate(([[f, 'C', 'empty', True]], [[f, 'C', 'nonempty', False], [g, 'C', 'empty', True]])):
                with open(os.path.join(folder, 'records_gw%d.json' % i), 'w') as file:         # merged over processes
                    json.dump({'calls': {g: 3}, 'wrapped': [f, g], 'not_reached': {}, 'records': [], 'groups': groups}, file)
            with open(tool.GROUP_GAPS, 'w') as file:
                json.dump({empty: [f + ' | C'], nonempty: []}, file)
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit) as failed:
                tool.check_groups([folder])
            self.assertIn('1 gaps of the group census are not on', str(failed.exception))
            self.assertIn('note: listed under "%s" and no longer a gap: %s | C' % (empty, f), out.getvalue())
            self.assertIn('NEW, %s: "%s | C"' % (nonempty, g), out.getvalue())

            with redirect_stdout(io.StringIO()):
                tool.write_groups([folder])
                tool.check_groups([folder])                  # passes
            with open(tool.GROUP_GAPS) as file:
                self.assertEqual(json.load(file), {empty: [], nonempty: [g + ' | C']})


if __name__ == '__main__':
    unittest.main()
