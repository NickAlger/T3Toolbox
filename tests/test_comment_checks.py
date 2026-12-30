# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""The static checks of the signature comments (``_comment_checks.py``): the findings of the first three against
the committed list ``comment_check_findings.json`` beside this file, those of the others against the exceptions
their test classes list, and each rule once on a small comment or source, where it holds and where it does not.

A finding that is not on the list fails, and so does a listed finding that no longer occurs; each listed finding
carries a status in a few words. To rewrite the list (keeping the statuses written, a new finding with none):

    PYTHONPATH=$PWD python tools/signature_comments.py write-check-findings
"""
import json
import os
import unittest

import _comment_checks as checks
import _signature_comments as reader

LISTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'comment_check_findings.json')
REWRITE = 'PYTHONPATH=$PWD python tools/signature_comments.py write-check-findings'


class TestTodaysFindings(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(LISTED, encoding='utf-8') as f:
            cls.listed = json.load(f)
        comments = reader.read_library()
        cls.found = {name: checks.__dict__[name](comments)[0] for name in ('self_consistency', 'seam', 'flows')}

    def test_the_findings_are_the_listed_ones(self):
        for name, findings in self.found.items():
            with self.subTest(check=name):
                keys, listed = {f.key for f in findings}, self.listed.get(name, {})
                new = ['  %s  [%s] %s' % (f.key, f.where, f.what) for f in findings if f.key not in listed]
                self.assertFalse(new, '%d findings of %s are not on the list. Look at each, then rewrite the list with '
                                      '%s and write its status:\n%s' % (len(new), name, REWRITE, '\n'.join(new)))
                gone = sorted(k for k in listed if k not in keys)
                self.assertFalse(gone, 'listed findings of %s no longer occur: record it with  %s\n  %s'
                                 % (name, REWRITE, '\n  '.join(gone)))

    def test_each_listed_finding_has_a_status(self):
        for name, listed in self.listed.items():
            with self.subTest(check=name):
                self.assertEqual([k for k, status in listed.items() if not status.strip()], [])


def comment(text, function='f', target='x'):
    return reader.classify(reader.Comment('t3toolbox/f.py', 't3toolbox.f', function, False, 1, target, text,
                                          'words'))


def problems(text, function='f'):
    c = comment(text, function)
    assert c.cls == 'read', c.reason
    return [f.what for f in checks.self_consistency([c])[0]]


class TestTheReaderKeepsTheNameAndTheSpace(unittest.TestCase):

    def check(self, text, name, space, lost=False):
        c = comment(text)
        self.assertEqual((c.name, c.space, bool(c.space_lost)), (name, space, lost), c)

    def test_forms(self):
        self.check('z: P⊗V_i*, len=d, elm_shape=F+W+C+(Ni,)', 'z', 'P⊗V_i*')
        self.check('input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)', 'input jets', 'P⊗V_i')
        self.check('Y*, the data: shape=F+W', 'the data', 'Y*')
        self.check('Jp: P, shape=F+W+K+C', 'Jp', 'P')                  # the space in the body
        self.check('Y, flipped: shape=F+W', None, 'Y flipped')
        self.check('Y*: shape=F+W', None, 'Y*')
        self.check('the singular values, shape=C+(n,)', 'the singular values', None)
        self.assertIn('P_in', comment('P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)').rewrites)

    def test_no_guessing(self):
        self.check('Y: stack_shape+(r,r), the running bond factor', None, None, lost=True)   # a matrix named Y?
        self.check('Y* in Taylor coordinates (or Y in derivative ones): shape=F+W', None, None, lost=True)
        c = comment('(d,)+C+(m, kf - z): Y')                           # a shape, then a name
        self.assertEqual((c.cls, c.space, bool(c.space_lost)), ('unreadable', None, True))

    def test_words_and_unreadable_comments_keep_their_space(self):
        for text, cls, space in (('M r: Y, in r\'s form', 'words', 'Y'), ('X*, stack [W]+K+C', 'unreadable', 'X*')):
            c = comment(text)
            self.assertEqual((c.cls, c.space, c.name), (cls, space, None))


class TestSelfConsistency(unittest.TestCase):
    """Each row of the table in ``dev/archive/matcher_arc_2026-12-20/A3_BRIEF.md``, section 1, once each way."""

    def test_P_and_the_jet_block(self):
        self.assertEqual(problems('P, shape=F+W+C'), [])
        self.assertEqual(problems('P*, shape=W+C'), ['P*: the shape does not lead with a jet block'])
        self.assertEqual(problems('V_i, len=d, elm_shape=W+(N[i],)'), [])
        self.assertEqual(problems('V_i, len=d, elm_shape=F+W+(N[i],)'),
                         ['V_i has no P, and the shape leads with the jet block F'])
        self.assertEqual(problems('P⊗V_i, len=d, elm_shape=F_in[i]+W+(N[i],)'), [])

    def test_V_i_and_the_mode_axis(self):
        self.assertEqual(problems('P⊗V_i*, len=d, elm_shape=F+W+[(r[0],)]+(N[i],)+[(r[d],)]'), [])
        self.assertEqual(problems('P*⊗V_i, (d,)+F+W+C+(N,)'), [])                    # the old uniform spelling
        self.assertEqual(problems('P⊗V_i*, len=d, elm_shape=F+W+(n[i],)'),
                         ['P⊗V_i*: the last axis is (n[i],), not (N[i],)'])
        self.assertEqual(problems('P⊗V_i*, shape=F+W+(N,)'), ['P⊗V_i*: not per mode'])

    def test_X_and_the_core_shapes(self):
        self.assertEqual(problems('X, (V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])'),
                         [])
        self.assertEqual(problems('X*, len=d, elm_shape=W+K+C+(r[i], n[i], r[i+1])'), [])
        self.assertEqual(problems('X, (V, H), each len=d, elm_shapes K+C+(rL[i], nD[i], rR[i+1]), K+C+(nU[i], N[i])'),
                         ['X: the shape after the stacks is not a TT block',
                          'X: the shape after the stacks is not a Tucker block'])
        self.assertEqual(problems('X*, len=d, elm_shape=K+C+(N[i],)'),
                         ['X*: the shape after the stacks is not a Tucker or a TT block'])

    def test_index_and_numbers(self):
        self.assertEqual(problems('index^d, int, len=d, elm_shape=W'), [])
        self.assertEqual(problems('index^d, len=d, elm_shape=W'), ['index^d: the tag int is not written'])
        self.assertEqual(problems('index^d, int, shape=W'), ['index^d: not per mode'])
        self.assertEqual(problems('ℝ, shape=W+C+[(r[0],)]'), [])
        self.assertEqual(problems('ℝ, len=d, elm_shape=W+(N[i],)'), ['ℝ: the shape has a mode axis'])

    def test_Y_by_kind(self):
        self.assertEqual(problems('Y*, shape=F+W', 'apply_f'), [])
        self.assertEqual(problems('Y*, shape=W', 'entries_f'), [])
        self.assertEqual(problems('Y*, shape=F+W', 'probe_f'), ['P⊗V_i*: not per mode'])
        self.assertEqual(problems('Y*, shape=W', 'f'), [])                         # no kind: any of the three

    def test_a_registered_name(self):
        self.assertEqual(problems('mu: P, len=d, elm_shape=F+W+C+(rL[i],)'), [])
        self.assertEqual(problems('mu: P, shape=F+W+C+(rL,)'), ['mu: a bond variable, so len=d',
                                                                      'mu: the last axis is (rL,), not its size rL'])
        self.assertEqual(problems('nu_L: P, len=d, elm_shape=F+W+C+(rR[i+1],)'), [])     # rG: rL, or rR at d
        self.assertEqual(problems('eta: P, len=d, elm_shape=F+W+C+(nD[i],)'), ['eta: the last axis is (nD[i],), not its '
                                                                              'size nU'])
        self.assertEqual(problems('V_tilde: X*, len=d, elm_shape=C+(nU[i], N[i])'), [])
        self.assertEqual(problems('V_tilde: len=d, elm_shape=F+C+(nU[i], N[i])'), ['V_tilde: no jet axes in its row'])

    def test_a_member_and_a_kind(self):
        self.assertEqual(problems('xi_tilde[i]: shape=F+W+K+C+(n,)', 'xi_tilde_step'), [])    # a step's own names
        self.assertEqual(problems('z[i]: shape=F+W+C+(n,)', 'z_step'), ['z: the last axis is (n,), not its size N'])
        self.assertEqual(problems('z: P, shape=F+W+C', 'apply_f'), [])
        self.assertEqual(problems('z: ℝ, shape=W+C', 'entries_f'), [])                      # entries: no jets
        self.assertEqual(problems('z: P, len=d, elm_shape=F+W+C+(N[i],)', 'apply_f'), ['z: one per call, so one array'])

    def test_stacks(self):
        self.assertEqual(problems('shape=W+K+C+(n,)'), [])
        self.assertEqual(problems('shape=C+K+(n,)'), ['stacks: C+K, not in the order W, K, C'])
        self.assertEqual(problems("'open' | 'ones' | (r[0],) | C+(r[0],) | W+C+(r[0],)"), [])   # each member alone


SEAM = '''
def two_ways(
        cores,   # len=d, elm_shape=C+(r[i], n[i], r[i+1])
) -> NDArray:    # len=d, elm_shape=C+(rL[i], n[i], rR[i+1])
    pass

def one_way(
        cores,   # len=d, elm_shape=C+(r[i], n[i], r[i+1])
) -> NDArray:    # len=d, elm_shape=C+(r[i], n[i], r[i+1])
    pass

def other_sort(
        cores,   # len=d, elm_shape=C+(r[i], n[i], r[i+1])
) -> NDArray:    # shape=C+(n[0],...,n[d-1])
    pass

def unreadable_input(
        x,       # len=d, elm_shape=C+(r[i], n[i], r[i+1])
        y,       # shape=(..., q)
) -> NDArray:    # len=d, elm_shape=C+(rL[i], n[i], rR[i+1])
    pass
'''


class TestSeam(unittest.TestCase):

    def test_a_family_written_two_ways(self):
        findings = {f.key: f.what for f in checks.seam(reader.read_source('t3toolbox/toy.py', SEAM))[0]}
        self.assertEqual(findings, {
            't3toolbox.toy:two_ways': 'bond families: the inputs bind r, the returns use rL, rR',
            't3toolbox.toy:unreadable_input': 'bond families: the inputs bind r, the returns use rL, rR; an input '
                                              'comment is unreadable, and may bind them'})

    def test_the_sort_of_a_family(self):
        pattern = reader.type_pattern('len=d+1, elm_shape=(q[i],)')
        self.assertEqual([checks.family_sort(f, pattern) for f in ('rL', 'nU', 'q', 'rx', 'm')],
                         ['bond', 'mode', 'bond', 'bond', None])


LIBRARY = {'t3toolbox/toy.py': '''
def probe_make(
        x,          # shape=C
) -> NDArray:       # z: P⊗V_i*, len=d, elm_shape=F+W+C+(N[i],)
    pass

def probe_take(
        ww,         # P⊗V_i, len=d, elm_shape=F_in[i]+W+(N[i],)
        c,          # P*⊗V_i, len=d, elm_shape=F+W+C+(N[i],)
) -> NDArray:       # shape=C
    pass

def probe_metric(
        r,          # Y*, len=d, elm_shape=F+W+C+(N[i],)
) -> typ.Tuple[
        NDArray,    # M r: Y, r's shape
        NDArray,    # Y*, r's shape
]:
    pass

class A:
    def take(
            self,
            c,      # P*⊗V_i, len=d, elm_shape=F+W+C+(N[i],)
    ):
        pass

class B:
    def take(
            self,
            c,      # P⊗V_i*, len=d, elm_shape=F+W+C+(N[i],)
    ):
        pass

    def give(
            self,
            c,      # P*⊗V_i, len=d, elm_shape=F+W+C+(N[i],)
    ):
        pass
'''}

SNIPPET = '''
z = probe_make(x)
probe_take(ww, z)
probe_take(ww, c=z)
probe_take(ww, probe_make(x))
m, n = probe_metric(z)
probe_take(ww, m)
probe_take(ww, n)
obj.take(z)
obj.give(z)
probe_take(m, ww)
'''


class TestFlow(unittest.TestCase):

    def flows(self, sources):
        comments = reader.read_source('t3toolbox/toy.py', LIBRARY['t3toolbox/toy.py'])
        findings, counts = checks.flows(comments, sources, LIBRARY)
        return [f.key.split(': ', 1)[1] for f in findings], counts

    def test_passes(self):
        found, counts = self.flows([('snippet.py', SNIPPET, 0)])
        self.assertEqual(found, ['probe_take(c=z)', 'probe_take(c=probe_make(x))', 'probe_take(c=n)', 'give(c=z)',
                                 'probe_take(ww=m)'])
        self.assertEqual(counts['skipped: the callee\'s name is ambiguous'], 1)          # obj.take: A or B?
        self.assertEqual(counts['passes checked'], 8)                    # with z into probe_metric, which fits

    def test_scope_a_body_a_doctest_and_a_page(self):
        body = 'def f(x, ww):\n    z = probe_make(x)\n    return probe_take(ww, z)\n'
        doc = 'def g():\n    """\n    >>> z = probe_make(x)\n    >>> probe_take(ww, z)\n    """\n'
        page = 'Text.\n\n```python\nz = probe_make(x)\n```\n\nMore.\n\n```python\n>>> probe_take(ww, z)\n```\n'
        sources = [('body.py', body, 0)] + [('doc.py', code, line) for _, line, code in checks._docstrings(doc)] + \
            [('page.md', checks._markdown_code(page), 0)]
        found, _ = self.flows(sources)
        self.assertEqual(found, ['probe_take(c=z)'] * 3)
        separate, _ = self.flows([('two.py', 'def f(x):\n    z = probe_make(x)\n\ndef g(ww):\n    probe_take(ww, z)\n',
                                   0)])
        self.assertEqual(separate, [])                                                 # within one body only

    def test_the_sources(self):
        labels = [label for label, _, _ in checks.flow_sources()]
        self.assertTrue(any(label.startswith('examples/') for label in labels))
        self.assertTrue(any(label.startswith('docs/') and label.endswith('(code blocks)') for label in labels))
        self.assertTrue(any('(doctest of ' in label for label in labels))
        self.assertFalse(any(label.startswith('docs/_build') for label in labels))


CALLS = {'t3toolbox/toy.py': '''
def agrees(
        x,          # shape=stack+(a, b); the note is not compared
        y,          # name: shape=stack+(b,)
        k,          # the number of columns
) -> NDArray:       # shape=stack+(a,)
    s = match_types('agrees', x=(x, 'shape=stack+(a, b)'), y=(y, NAMED), given={'k': k})
    return x

def differs(
        x,          # shape=C+(a, b)
        y,          # shape=C+(b,)
):
    match_types('differs', x=(x, 'shape=stack+(a, b)'), y=(y, 'shape=C+(b,)'))

def leaves_one_out(
        x,          # shape=C+(a, b)
        y,          # None | shape=() | shape=C+(b,); unreadable, a reason
        z,          # words only
):
    match_types('leaves_one_out', x=(x, 'shape=C+(a, b)'), z=(z, 'shape=C'))

def no_call(
        x,          # shape=C+(a, b)
):
    def inner(
            y,      # shape=C
    ):
        match_types('inner', y=(y, 'shape=C'))

def an_object(
        x,          # an object of a frontend class: its annotation says what it is
        y,          # an object too
):
    match_types('an_object', x=(x.data, 'shape=C+(a,)'), y=(x.data, 'shape=C+(a,)'))
'''}


class TestCallAgainstComment(unittest.TestCase):
    """Check 4 on toy sources, then on the library, where every parameter that claims a shape and is not parsed is
    in ``UNPARSED`` with the reason."""

    UNPARSED = {
        't3toolbox.backend.base.linalg:filtered_reciprocal rcond':
            'a number or stack+C+(1,): neither is the other with more leading groups, so the language cannot tell '
            'them apart as alternatives',
        't3toolbox.backend.base.linalg:damped_pseudo_inverse rcond': 'as filtered_reciprocal',
        't3toolbox.backend.base.linalg:pad_safe_svd row_mask':
            'one for every element of the stack (fewer leading axes), or per element with axes of size 1 (callers '
            'pass (d, 1, N) beside A of (d, C, N, M)): (N,) | ~stack+(N,) are alternatives the language refuses',
        't3toolbox.backend.base.linalg:pad_safe_svd col_mask': 'as row_mask',
        't3toolbox.backend.base.linalg:pad_safe_pinned_completion pinned_mask': 'as pad_safe_svd row_mask',
        't3toolbox.backend.base.linalg:pad_safe_pinned_completion seed_mask': 'as pinned_mask',
        't3toolbox.backend.base.linalg:pad_safe_pinned_completion row_mask': 'as pinned_mask',
        **{'t3toolbox.backend.sampling.data_preparation:%s_rescale_direction length' % kind:
            'one number, or one per jet variable as a 1-d array or a list of numbers: a list where an array is due is '
            'no form of the language; read by _read_lengths'
           for kind in ('probe', 'apply')},
        't3toolbox.tangent_vectors:_validate_at_frame obj':
            'the constructors\' check: it parses the fields of obj one by one, under the names of the constructor\'s '
            'arguments (frame, and centers or coordinates), so that a refusal names what the caller passed',
    }

    def check(self, source):
        library = {'t3toolbox/toy.py': source}
        comments = reader.read_source('t3toolbox/toy.py', source)
        findings, counts = checks.call_against_comment(comments, library, {'t3toolbox.toy': {'NAMED': 'shape=stack+(b,)'}})
        return {f.key.split(':', 1)[1] for f in findings}, counts

    def test_the_rules(self):
        found, counts = self.check(CALLS['t3toolbox/toy.py'])
        self.assertEqual(found, {
            'differs x: the call parses shape=stack+(a, b), the comment reads shape=C+(a, b)',
            'leaves_one_out y: not parsed',
            'leaves_one_out z: parsed, and its comment states no pattern',
            'an_object y: parsed, and its comment states no pattern'})                # x.data is x's, not y's
        self.assertEqual(counts['functions with a match_types call'], 5)       # a nested function is its own
        self.assertEqual(counts['skipped: an object, parsed by its .data'], 1)

    def test_a_named_pattern_is_compared_by_its_text(self):
        source = CALLS['t3toolbox/toy.py'].replace("'shape=stack+(b,)'", "'shape=stack+(c,)'")
        library = {'t3toolbox/toy.py': source}
        comments = reader.read_source('t3toolbox/toy.py', source)
        findings, _ = checks.call_against_comment(comments, library, {'t3toolbox.toy': {'NAMED': 'shape=stack+(c,)'}})
        self.assertIn('agrees y: the call parses shape=stack+(c,), the comment reads shape=stack+(b,)',
                      {f.key.split(':', 1)[1] for f in findings})
        findings, _ = checks.call_against_comment(comments, library, {'t3toolbox.toy': {}})
        self.assertTrue(any(f.key.endswith('agrees y: the pattern NAMED is not a string or a name the module defines '
                                           '(NameError)') for f in findings))

    def test_the_library(self):
        findings, counts = checks.call_against_comment(reader.read_library())
        unparsed = {f.key[:-len(': not parsed')] for f in findings if f.key.endswith(': not parsed')}
        other = ['  %s  [%s]' % (f.key, f.where) for f in findings if not f.key.endswith(': not parsed')]
        self.assertFalse(other, 'a match_types call that does not state what the comments state:\n' + '\n'.join(other))
        self.assertEqual(sorted(unparsed - set(self.UNPARSED)), [],
                         'parameters whose comment claims a shape and that are not parsed: parse them, or list them '
                         'in UNPARSED with the reason')
        self.assertEqual(sorted(set(self.UNPARSED) - unparsed), [], 'listed in UNPARSED and now parsed: unlist them')
        self.assertGreater(counts['functions with a match_types call'], 0)     # none is left whose call states its patterns


ANNOTATIONS = '''
def converted(
        frame:   typ.Tuple[typ.Sequence[NDArray], ...],                    # (a, b, c, d), each len=d, elm_shapes C, C, C, C
        four:    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                           typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (a, b, c, d), each len=d, elm_shapes C, C, C, C
        three:   typ.Tuple[NDArray, NDArray, NDArray],                     # (a, b, c, d), each len=d, elm_shapes C, C, C, C
        bare:    typ.Tuple,                                                # (a, b), each len=d, elm_shapes C, C
        pair:    typ.Union[typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],
                           typ.Tuple[NDArray, NDArray]],                   # ragged or uniform, (a, b), each len=d, elm_shapes C, C
        ragged:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # ragged or uniform, (a, b), each len=d, elm_shapes C, C
        cores:   typ.Sequence[NDArray],                                    # ragged or uniform, len=d, elm_shape=C
        both:    RaggedOrUniform,                                          # ragged or uniform, len=d, elm_shape=C
        tied:    typ.Tuple[RaggedOrUniform, RaggedOrUniform],              # ragged or uniform, (a, b), each len=d, elm_shapes C, C
        sup:     NDArray,                                                  # shape=(d,)+C
        seq:     NDArray,                                                  # len=d, elm_shape=C
        arr:     typ.Sequence[NDArray],                                    # shape=C
        num:     float,                                                    # shape=()
        missing,                                                           # shape=C
        anyway:  typ.Any,                                                  # shape=C
        *,
        none:    typ.Sequence[int] = None,                                 # None | len=d
        maybe:   typ.Optional[typ.Sequence[int]] = None,                   # None | len=d
        ones:    typ.Union[NDArray, None] = 'ones',                        # 'open' | 'ones' | shape=C+(r,)
        lit:     typ.Union[NDArray, typ.Literal['ones']] = 'ones',         # 'ones' | shape=C+(r,)
        word:    typ.Union[NDArray, str] = 'ones',                         # 'ones' | shape=C+(r,)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],                                               # len=d, elm_shape=C
    typ.Tuple[NDArray, ...],                                               # (a, b), each len=d, elm_shapes C, C
]:
    match_types('converted')

def not_converted(
        x:  typ.Tuple,                                                     # (a, b), each len=d, elm_shapes C, C
):
    pass
'''


class TestAnnotationAgainstComment(unittest.TestCase):
    """Check 5 on a toy source, then on the library: in a function that calls ``match_types`` every annotation admits
    what its comment allows, and a tuple of a fixed number of parts has one element per part, so that an annotation
    once spelled out is not shortened to ``...`` again. ``UNCHECKED`` lists the exceptions with the reason."""

    UNCHECKED = {}

    def test_the_rules(self):
        comments = reader.read_source('t3toolbox/toy.py', ANNOTATIONS)
        findings, counts = checks.annotation_against_comment(comments, {'t3toolbox/toy.py': ANNOTATIONS})
        self.assertEqual({f.key.split(':', 1)[1] for f in findings}, {
            'converted frame: a tuple of 4 parts, annotated typ.Tuple[typ.Sequence[NDArray], ...]',
            'converted three: a tuple of 4 parts, annotated typ.Tuple[NDArray, NDArray, NDArray]',
            'converted bare: a tuple of 2 parts, annotated typ.Tuple',
            'converted ragged: a: the comment allows array, annotated typ.Sequence[NDArray]',
            'converted ragged: b: the comment allows array, annotated typ.Sequence[NDArray]',
            'converted cores: the comment allows array, annotated typ.Sequence[NDArray]',
            'converted seq: the comment allows sequence, annotated NDArray',
            'converted arr: the comment allows array, annotated typ.Sequence[NDArray]',
            'converted missing: the comment allows array, annotated nothing',
            'converted none: the comment allows None, annotated typ.Sequence[int]',
            "converted ones: the comment allows 'open', annotated NDArray | None",
            "converted ones: the comment allows 'ones', annotated NDArray | None",
            'converted ->[1]: a tuple of 2 parts, annotated typ.Tuple[NDArray, ...]'})
        self.assertEqual(counts['functions examined'], 1)                     # not_converted is not
        listed, _ = checks.annotation_against_comment(comments, {'t3toolbox/toy.py': ANNOTATIONS},
                                                      ['t3toolbox.toy:not_converted'])
        self.assertIn('t3toolbox.toy:not_converted x: a tuple of 2 parts, annotated typ.Tuple',
                      {f.key for f in listed})

    def test_the_library(self):
        findings, counts = checks.annotation_against_comment(reader.read_library())
        found = {f.key: f.where for f in findings}
        new = ['  %s  [%s]' % (key, where) for key, where in sorted(found.items()) if key not in self.UNCHECKED]
        self.assertFalse(new, 'annotations that do not admit what their comments allow:\n' + '\n'.join(new))
        self.assertEqual(sorted(set(self.UNCHECKED) - set(found)), [], 'listed in UNCHECKED and now fine: unlist them')
        self.assertGreater(counts['comments compared'], 0)


ON_ANNOTATIONS = '''
def good(
        x:     Tuple[
            Annotated[Sequence[NDArray], Spec(name='D', space='X', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='G', space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],   # words beside a pattern
        left_boundary:  Literal['open', 'ones'] = 'ones',
        k:     int = 3,
        who:   str = None,
) -> Tuple[
    Annotated[NDArray, Spec(name='z', space='Y*', shape='C')],
    int,     # the rank
]:
    """With a docstring."""
    s = match_types(good, locals(), who=who)
    return s

def late(x: Annotated[NDArray, Spec(shape='C+(a,)')]):
    y = x + 1
    s = match_types(late, locals())

def another(x: Annotated[NDArray, Spec(shape='C+(a,)')]):
    s = match_types(good, locals())

def bare(
        x:     Annotated[NDArray, Spec(shape='C+(a,)')],
        y:     Optional[NDArray],
        z:     Any,
        w,
        v:     NDArray,    # shape=C+(a,)
):
    s = match_types(bare, locals())

class A:
    def method(self, x: Annotated[NDArray, Spec(shape='C+(a,)')]):
        s = match_types(A.method, locals())
        def inner(y: Annotated[NDArray, Spec(shape='C+(a,)')]):
            return match_types(inner, locals())

def unreadable(x: Annotated[NDArray, Spec(shape='C+(a,')], y: Annotated[NDArray, Spec(shape='(d,)+C+(n,)', real='(mn[i],)')]):
    s = match_types(unreadable, locals())
'''


class TestCallsOnAnnotations(unittest.TestCase):
    """Functions that open with ``match_types(f, locals())``: what the reader makes of their annotations, and check 6
    on a toy source and on the library, where a parameter that may be an array and has no pattern is in ``WITHOUT``
    with the reason."""

    WITHOUT = {
        't3toolbox.backend.algebra.tv_operations:tv_gauge_residual scale: may be an array, and has no pattern':
            "any array that numpy broadcasts to the stack K+C: the language states no broadcasting of a shorter shape; "
            'checked in the body',
        **{'t3toolbox.tucker_tensor_train:TuckerTensorTrain.%s: the call is not the first statement' % function:
            'an operand of the other layer is refused first, by a message that says how to convert it'
           for function in ('allclose', 'direct_sum', 't3m', 'inner')},
        **{'t3toolbox.uniform_tucker_tensor_train:UniformTuckerTensorTrain.%s: the call is not the first statement' % function:
            'an operand of the other layer is refused first, by a message that says how to convert it'
           for function in ('allclose', 'direct_sum', 'inner')},
        't3toolbox.experimental.weights:UT3Weights.from_ut3svd kwargs: may be an array, and has no pattern':
            'passed on to UniformTuckerTensorTrain.t3svd, which parses them',
        **{'t3toolbox.backend.algebra.%s like: may be an array, and has no pattern' % function:
            'any array: only its dtype is read, and whether it is a jax array'
           for function in ('ut3_masking:ut3_boundary_vector', 'ut3_linalg:ut3_zipper_boundary')},
        **{'t3toolbox.backend.algebra.tt_orthogonalization:tt_%s_orthogonalize pad_masks: may be an array, and has '
           'no pattern' % side: "the masks of the sweep's steps, made by "
           'ut3_orthogonalization._tt_left_sweep_pad_masks; their widths have no letters in the signature'
           for side in ('left', 'right')},
        **{'t3toolbox.backend.base.linalg:%s: may be an array, and has no pattern' % argument:
            'unparsed, with the reason in TestCallAgainstComment.UNPARSED'
           for argument in ('filtered_reciprocal rcond', 'damped_pseudo_inverse rcond', 'pad_safe_svd row_mask',
                            'pad_safe_svd col_mask', 'pad_safe_pinned_completion pinned_mask',
                            'pad_safe_pinned_completion seed_mask', 'pad_safe_pinned_completion row_mask')},
        't3toolbox.backend.optimization.fitting:local_model base_point: may be an array, and has no pattern':
            'a frame in any of the engine\'s forms, which frame_form tells apart, and its centers',
        't3toolbox.backend.algebra.fv_operations:fv_centers_consistency_residual: the call is not the first statement':
            'centers = (Vc, None) is refused first, by a message that says Hc is required',
        't3toolbox.backend.algebra.ufv_operations:ufv_centers_consistency_residual: the call is not the first statement':
            'centers = (Vc, None) is refused first, by a message that says Hc is required',
        't3toolbox.backend.algebra.fv_conversions:t3_orthogonal_representations uniform_masks: may be an array, and '
        'has no pattern':
            "a uniform object's shape and masks, a tuple whose parts have no names yet: to settle with the uniform layer",
        't3toolbox.backend.algebra.augmented_frames:fv_aligned_augmented_frame hint: may be an array, and has no pattern':
            "opaque: handed to project unread, so its type is project's",
        't3toolbox.backend.algebra.uniform_augmented_frames:ufv_aligned_augmented_frame hint: may be an array, and has no '
        'pattern':
            "opaque: handed to project unread, so its type is project's",
        't3toolbox.uniform.augmented_frames:aligned_augmented_frame hint: may be an array, and has no pattern':
            "opaque: anything project takes, so its type is project's",
        't3toolbox.tangent_vectors:fv_aligned_augmented_frame hint: may be an array, and has no pattern':
            "opaque: anything project takes, so its type is project's",
        't3toolbox.tangent_vectors:t3svd_orthogonal_representations t3svd_kwargs: may be an array, and has no pattern':
            'passed on to TuckerTensorTrain.t3svd, which parses them',
        **{'t3toolbox.tangent_vectors:_CoordinatesAtFrame.%s: the call is not the first statement' % function:
            'an operand of another class (a cotangent beside a tangent, a uniform tangent, a number) is refused first, '
            'by a message that names the class: the annotation names the shared base class, and the parser cannot '
            'say "the class of self"'
           for function in ('__add__', '__sub__', '_check_same_frame')},
        **{"t3toolbox.backend.optimization.%s: the call reads %s and {**locals(), '%s}, not this function and its locals()" % (
            where, where.split(':')[1], point): 'a point may be its cores or the pair (cores, masks). Both are tuples, which a Union cannot tell apart, so the signature '
           'states the cores and they are what is matched; the geometry of such a point matches the masks against them'
           for where, point in [('fitting:' + f, "x_cores': _cores_of(x_cores)") for f in ('local_model', 'measured_plan', 'plan_within', 'point_objective')]
           + [('optimizers:' + f, "x0': bfit._cores_of(x0)") for f in ('adam', 'gradient_descent', 'mc_sgd', 'newton_cg')]},
        "t3toolbox.backend.optimization.fitting:augmented_start: the call reads augmented_start and {**locals(), 'x_old': x_old[:2]}, not this function "
        "and its locals()":
            "x_old is a ragged point's cores or a uniform one's .data. Both are tuples, which a Union cannot tell apart, so the signature states the first two "
            'parts, which both have',
        **{"t3toolbox.optimizers:%s: the call reads %s and {**locals(), 'x0': _fitting._arrays_of(x0)%s}, not this function and its locals()" % (
            function, function, others): 'a uniform point of t3toolbox.uniform is given as the pair of its arrays and its masks, as in t3toolbox.fitting (below). '
            'prepare_fit reads the validation batch, which has a sample stack of its own, and start_base_point'
           for function, others in [('adam', ''), ('gradient_descent', ''), ('mc_sgd', ''), ('newton_cg', ", 'val_batch': None, 'start_base_point': None")]},
        "t3toolbox.experimental.rank_continuation:fit_with_rank_continuation: the call reads fit_with_rank_continuation and {**locals(), 'x0': "
        "fitting._arrays_of(x0), 'val_batch': None}, not this function and its locals()":
            'as the optimizers: x0 is the pair of its arrays and its masks, and the validation batch has a sample stack of its own',
        **{'t3toolbox.experimental.rank_continuation:fit_with_rank_continuation %s: may be an array, and has no pattern' % argument:
            'a function, or options: no array is given here' for argument in ('callback', 'newton', 'width_step')},
        't3toolbox.optimizers:newton_cg: the call is not the first statement':
            'the options are checked first, before any setup, with messages that say what each may be',
        **{'t3toolbox.optimizers:%s kwargs: may be an array, and has no pattern' % function: 'passed on to the backend optimizer, which parses them'
           for function in ('adam', 'gradient_descent', 'mc_sgd')},
        **{"t3toolbox.fitting:%s: the call reads %s and {**locals(), %s}, not this function and its locals()" % (
            function, function, ', '.join("'%s': _arrays_of(%s)" % (name, name) for name in names)):
            'a uniform point of t3toolbox.uniform is given as the pair of its arrays and its masks. The language states no tuple of objects, so the signature '
            'states the arrays; _with_masks matches the masks against them'
           for function, names in [('backend_geometry', ['x']), ('prepare_batch', ['x']), ('check_given_base_point', ['frame', 'x']),
                                   ('local_model', ['x', 'base_point']), ('plan_within', ['x0']), ('measured_plan', ['x0']), ('augmented_start', ['x_old'])]},
        't3toolbox.corewise_vectors:_UniformCorewiseCoordinates._check_same: the call is not the first statement':
            'an operand of another class (a tensor, a covector beside a vector, a ragged vector) is refused first, by '
            'a message that names the class',
        't3toolbox.uniform_tangent_vectors:_UniformCoordinatesAtFrame._check_same_frame: the call is not the first '
        'statement':
            'an operand of another class (a cotangent beside a tangent, a ragged tangent, a number) is refused first, '
            'by a message that names the class: the annotation names the shared base class, and the parser cannot '
            'say "the class of self"',
        **{'t3toolbox.backend.sampling.data_preparation:%s_rescale_direction length: may be an array, and has no '
           'pattern' % kind: 'unparsed, with the reason in TestCallAgainstComment.UNPARSED' for kind in ('probe', 'apply')},
        't3toolbox.backend.sampling.jets:affine_jet directions: may be an array, and has no pattern':
            'm directions, each parsed by the call under its own name (directions[j]) with the pattern of ww: the '
            'language has no pattern for a varying number of arguments',
        't3toolbox.backend.algebra.utv_operations:utv_gauge_residual scale: may be an array, and has no pattern':
            'as tv_gauge_residual: any array that numpy broadcasts to the stack K+C; checked in the body',
        't3toolbox.uniform_tangent_vectors:ufv_aligned_augmented_frame hint: may be an array, and has no pattern':
            "opaque: anything project takes, so its type is project's",
        't3toolbox.uniform.tangent_vectors:t3svd_orthogonal_representations t3svd_kwargs: may be an array, and has no pattern':
            'passed on to ut3.t3svd, which parses them',
        't3toolbox.uniform_tangent_vectors:ut3svd_orthogonal_representations t3svd_kwargs: may be an array, and has '
        'no pattern':
            'passed on to UniformTuckerTensorTrain.t3svd, which parses them',
        **{'t3toolbox.corewise_vectors:%s: the call is not the first statement' % function:
            'an operand of another class (a tensor, a covector beside a vector) is refused first, by a message that '
            'names the class: the annotation of +, - and allclose names the shared base class, and the parser '
            'cannot say "the class of self"'
           for function in ('_CorewiseCoordinates.__add__', '_CorewiseCoordinates.__sub__',
                            '_CorewiseCoordinates.allclose', 'T3CorewiseTangent.coordinate_dot',
                            'T3CorewiseCotangent.pair')},
        **{'t3toolbox.manifold:%s: the call is not the first statement' % function:
            'a call that mixes the layers (a ragged tangent at a uniform frame) is refused first, by a message that '
            'says how to convert each argument'
           for function in ('ManifoldGeometry.inner', 'ManifoldGeometry.retract', 'ManifoldGeometry.project_ambient',
                            'ManifoldGeometry.transport', 'SharedManifoldGeometry.riesz',
                            'SharedManifoldGeometry.retract', 'SharedManifoldGeometry.project_ambient',
                            'SharedManifoldGeometry.transport', 'SharedManifoldGeometry.project_tied',
                            'CorewiseGeometry.inner', 'CorewiseGeometry.retract')},
    }

    def test_the_records(self):
        records = {(c.function, c.target): c for c in reader.read_source('t3toolbox/toy.py', ON_ANNOTATIONS)}
        x, z = records['good', 'x'], records['good', '->[0]']
        self.assertEqual((x.cls, x.readings, x.name, x.space), (
            'read', ((None, '(D, G), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])'),), None, 'X'))
        self.assertEqual((z.readings, z.name, z.space), (((None, 'shape=C'),), 'z', 'Y*'))
        self.assertEqual(records['good', 'left_boundary'].readings, ((None, "'open' | 'ones'"),))
        self.assertEqual(records['good', '->[1]'].cls, 'words')               # a comment, where there is no pattern
        self.assertEqual((records['unreadable', 'x'].cls, records['unreadable', 'y'].readings),
                         ('unreadable', ((None, 'shape=(d,)+C+(n,), real=(mn[i],)'),)))
        self.assertTrue(records['A.method.inner', 'y'].nested)

    def test_the_rules(self):
        findings, counts = checks.calls_on_annotations({'t3toolbox/toy.py': ON_ANNOTATIONS})
        self.assertEqual({f.key.split(':', 1)[1] for f in findings}, {
            'late: the call is not the first statement',
            'another: the call reads good and locals(), not this function and its locals()',
            'bare y: may be an array, and has no pattern', 'bare z: may be an array, and has no pattern',
            'bare w: may be an array, and has no pattern', 'bare v: may be an array, and has no pattern'})
        self.assertEqual(counts['functions examined'], 7)

    def test_a_shape_in_a_comment_there_is_not_parsed(self):
        comments = reader.read_source('t3toolbox/toy.py', ON_ANNOTATIONS)
        findings, _ = checks.call_against_comment(comments, {'t3toolbox/toy.py': ON_ANNOTATIONS}, {})
        self.assertEqual([f.key.split(':', 1)[1] for f in findings], ['bare v: not parsed'])

    def test_the_library(self):
        findings, counts = checks.calls_on_annotations()
        found = {f.key: f.where for f in findings}
        new = ['  %s  [%s]' % (key, where) for key, where in sorted(found.items()) if key not in self.WITHOUT]
        self.assertFalse(new, 'calls of match_types(f, locals()) to look at:\n' + '\n'.join(new))
        self.assertEqual(sorted(set(self.WITHOUT) - set(found)), [], 'listed in WITHOUT and now fine: unlist them')
        self.assertGreater(counts['functions examined'], 0)


if __name__ == '__main__':
    unittest.main()
