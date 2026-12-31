# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The type-pattern language and its parser ``match_types`` (``t3toolbox/backend/base/type_patterns.py``), on
arrays made here: no library object is used, and every expected value is written by hand.

What is covered: reading a pattern (each part, each body, the canonical text, every declaration error); each body
accepted and refused; tags and guards; alternatives; the numbers of axes (an extra leading stack, an unsplit
block, ``~``); the uniform form and its pads; the result record; the messages (the function's and the argument's
names, not the sentences); the cache; the patterns in a signature's annotations (``Spec``, ``signature_patterns``,
``match_types(f, locals())``), the groups that they say are empty, the bounds on sizes, the members that are tied, and the integers they ask for, with ``jit`` and ``vmap``. The named patterns of the library's objects are in
``tests/test_type_patterns_named.py``; ``jit`` and ``vmap`` of a call that states them in ``tests/test_dispatch.py``.
"""
import copy
import dataclasses
import functools
import gc
import pickle
import re
import types
import typing as typ
import unittest
import weakref
from typing import Annotated, Union

import numpy as np

import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.type_patterns as tp
from t3toolbox.backend.base.type_patterns import (Property, Spec, match_types, signature_patterns, signature_statements, type_pattern,
                                                  tuple_pattern)


def zeros(*shape, dtype=float):
    return np.zeros(shape, dtype=dtype)


def chain(stack, ranks, sizes):
    """TT cores of shapes stack + (ranks[i], sizes[i], ranks[i+1])."""
    return [zeros(*stack, ranks[i], sizes[i], ranks[i + 1]) for i in range(len(sizes))]


CHAIN = 'len=d, elm_shape=C+(r[i], n[i], r[i+1])'
LEFT = "'open' | 'ones' | (r[0],) | C+(r[0],)"
RIGHT = "'open' | 'ones' | (r[d],) | C+(r[d],)"
DENSE = 'shape=C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]'


class TestReading(unittest.TestCase):
    """A pattern is read into its parts; its canonical text reads back to the same pattern."""

    def test_the_parts_of_a_comment(self):
        p = type_pattern('z: P⊗V_i*, len=d, elm_shape=F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]; one array per mode')
        self.assertEqual((p.name, p.space, p.tags, p.note), ('z', 'P⊗V_i*', (), 'one array per mode'))
        self.assertEqual(p.body.keyword, 'elm_shape')
        self.assertEqual(p.body.length, ('d', 0))
        self.assertEqual(p.body.expr, (
            tp.Group('F'), tp.Group('W'), tp.Group('C'), tp.Bracket(tp.Axes((tp.Axis('r', ('', 0)),))),
            tp.Axes((tp.Axis('N', ('i', 0)),)), tp.Bracket(tp.Axes((tp.Axis('r', ('d', 0)),)))))

    def test_names_spaces_tags_and_notes(self):
        p = type_pattern('HOST bool, shape=(d+1,)+C+(r,), value=mr')
        self.assertEqual((p.name, p.space, p.tags, p.body.length), (None, None, ('HOST', 'bool'), ('d', 1)))
        self.assertEqual(type_pattern('the carry: shape=F+W+K+C+(rb,)').name, 'the carry')
        self.assertEqual(type_pattern('M r: Y, ragged or uniform, len=d, elm_shape=F+W+(N[i],)').tags,
                         ('ragged or uniform',))
        self.assertEqual(type_pattern('JtJp_seed: P* flipped, shape=F+W').space, 'P* flipped')
        self.assertEqual(type_pattern('index^d, int, len=d, elm_shape=W').space, 'index^d')
        self.assertEqual(type_pattern("shape=F+W; r's own form; one of two").note, "r's own form; one of two")
        self.assertIsNone(type_pattern('shape=P+(a,)').space)          # a space's letter as a group needs shape=
        self.assertEqual(type_pattern('shape=P+(a,)').body.expr[0], tp.Group('P'))

    def test_every_body(self):
        cases = {
            'shape=K+C': tp.Leaf('shape', None, (tp.Group('K'), tp.Group('C'))),
            '(a, 3, b)': tp.Leaf('shape', None, (tp.Axes((tp.Axis('a'), tp.Axis(3), tp.Axis('b'))),)),
            'shape=()': tp.Leaf('shape', None, (tp.Axes(()),)),
            'len=d, elm_shape=~W+F_in[i]+(n[i-1],)':
                tp.Leaf('elm_shape', ('d', 0), (tp.Group('W', loose=True), tp.Group('F_in', per_mode=True),
                                               tp.Axes((tp.Axis('n', ('i', -1)),)))),
            'value=(N[0],...,N[d-1])': tp.Leaf('value', None, (tp.Whole('N', False),)),
            'value=(r[0], ..., r[d])': tp.Leaf('value', None, (tp.Whole('r', True),)),
            'len=d, elm_value=(rL[i], nD[i], rR[i+1])':
                tp.Leaf('elm_value', ('d', 0), (tp.Axes((tp.Axis('rL', ('i', 0)), tp.Axis('nD', ('i', 0)),
                                                         tp.Axis('rR', ('i', 1)))),)),
            'len=m-1': tp.Leaf('len', ('m', -1), None),
            'len=3': tp.Leaf('len', (None, 3), None),
            'F = order+1': tp.Given('F', 'order+1'),
            'shape=[W if not sum_over_samples]+K+(r[d-1], r[2])':
                tp.Leaf('shape', None, (tp.Bracket(tp.Group('W'), 'sum_over_samples', True), tp.Group('K'),
                                        tp.Axes((tp.Axis('r', ('d', -1)), tp.Axis('r', ('', 2)))))),
        }
        for text, body in cases.items():
            with self.subTest(text=text):
                self.assertEqual(type_pattern(text).body, body)

    def test_alternatives_and_parts(self):
        p = type_pattern("'open' | 'ones' | (r[0],) | C+(r[0],)")
        leg = tp.Axes((tp.Axis('r', ('', 0)),))
        self.assertEqual([member.body for member in p.body.members], [
            tp.Constant('open'), tp.Constant('ones'), tp.Leaf('shape', None, (leg,)),
            tp.Leaf('shape', None, (tp.Group('C'), leg))])
        self.assertIs(p.body.members[3], type_pattern('C+(r[0],)'))          # a member is a pattern of its own
        p = type_pattern('X, (V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])')
        self.assertEqual((p.space, p.body.names), ('X', ('V', 'H')))
        self.assertEqual([part.text for part in p.body.patterns],
                         ['len=d, elm_shape=K+C+(nU[i], N[i])', 'len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])'])
        p = type_pattern('(a, b), lens d, d+1, elm_shapes C+(n[i],), C+(r[i],)')
        self.assertEqual([part.body.length for part in p.body.patterns], [('d', 0), ('d', 1)])
        self.assertEqual(p.text, '(a, b), lens d, d+1, elm_shapes C+(n[i],), C+(r[i],)')

    def test_the_canonical_text_reads_back(self):
        for text in ('z: P⊗V_i*, len=d, elm_shape=F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]; a note',
                     "'open'|'ones'|(r[0],)|C+(r[0],)", 'HOST  bool, shape = (d+1,) + C + ( r , ), value = mr',
                     '(V,H),each len=d,elm_shapes K+C+(nU[i],N[i]),K+C+(rL[i],nD[i],rR[i+1])',
                     'value=(N[0], ..., N[d-1])', 'None | ragged or uniform, len=d, elm_shape=F+~W+(N[i],)',
                     'shape=[W if not flag]+()+(3, a)', 'len=d, elm_value=(r[i], r[i+1])', 'F = order+1'):
            with self.subTest(text=text):
                p = type_pattern(text)
                self.assertIs(type_pattern(p.text), p)                # one object per canonical text
        self.assertEqual(type_pattern("'open'|'ones'|(r[0],)|C+(r[0],)").text,
                         "'open' | 'ones' | shape=(r[0],) | shape=C+(r[0],)")

    def test_a_tag_sits_in_the_alternative_it_describes(self):
        p = type_pattern("w: Y, None | float,len=d, elm_shape=F+~W+(N[i],) | HOST bool, shape=(n,); a note")
        self.assertEqual(p.text, "w: Y, None | float, len=d, elm_shape=F+~W+(N[i],) | HOST bool, shape=(n,); a note")
        self.assertEqual((p.name, p.space, p.tags, p.note), ('w', 'Y', (), 'a note'))
        self.assertEqual([member.tags for member in p.body.members], [(), ('float',), ('HOST', 'bool')])
        self.assertEqual([member.text for member in p.body.members],
                         ['None', 'float, len=d, elm_shape=F+~W+(N[i],)', 'HOST bool, shape=(n,)'])
        self.assertEqual(type_pattern('None | ragged or uniform, len=d, elm_shape=C+(n[i],)').body.members[1].tags,
                         ('ragged or uniform',))
        self.assertEqual(type_pattern('HOST bool, shape=(n,)').tags, ('HOST', 'bool'))       # one body: as before
        for text in ('ragged or uniform, None | len=d, elm_shape=C+(n[i],)', "HOST bool, 'ones' | shape=(n,)"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(SyntaxError, 'a tag goes inside the alternative it describes'):
                    type_pattern(text)
        s = match_types('f', x=(zeros(3, dtype=bool), 'None | HOST bool, shape=(n,)'))
        self.assertEqual((s['n'], dict(s.took)), (3, {'x': 'HOST bool, shape=(n,)'}))
        with self.assertRaisesRegex(ValueError, r'^f: x must have a bool dtype; got float64  \[HOST bool, shape='):
            match_types('f', x=(zeros(3), 'None | HOST bool, shape=(n,)'))

    def test_a_tuple_of_parts_beside_none_or_a_string(self):
        text = "None | 'zero' | (V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])"
        p = type_pattern(text)
        self.assertEqual(p.text, text)
        self.assertEqual((p.body.members[2].body.names, p.renamed(K='S').body.members[2].body.patterns[0].text),
                         (('V', 'H'), 'len=d, elm_shape=S+C+(nU[i], N[i])'))
        coordinates = ([zeros(5, 7, 4, 20), zeros(5, 7, 5, 21)], [zeros(5, 7, 1, 8, 2), zeros(5, 7, 2, 9, 3)])
        s = match_types('f', coordinates=(coordinates, text), x=(zeros(7), 'shape=C'))
        self.assertEqual((s['d'], s['K'], s['N'], s['rR'], dict(s.took)),
                         (2, (5,), (20, 21), (None, 2, 3), {'coordinates': text.split(' | ')[2]}))
        self.assertEqual(match_types('f', coordinates=(None, text)).took, {'coordinates': 'None'})
        self.assertEqual(match_types('f', coordinates=('zero', text)).took, {'coordinates': "'zero'"})
        with self.assertRaisesRegex(ValueError, r'^f: coordinates.H\[1\] and coordinates.V\[0\] disagree on K\+C'):
            match_types('f', coordinates=((coordinates[0], [coordinates[1][0], zeros(5, 6, 2, 9, 3)]), text))
        with self.assertRaisesRegex(TypeError, r'^f: coordinates must be a tuple \(V, H\); got a tuple of 3'):
            match_types('f', coordinates=(coordinates + ([],), text))
        with self.assertRaisesRegex(TypeError, r'^f: coordinates must be one of: None \| .zero. \| \(V, H\)'):
            match_types('f', coordinates=(zeros(3), text))
        either = 'None | ragged or uniform, (Vc, Hc), each len=d, elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])'
        s = match_types('f', centers=((zeros(2, 7, 4, 21), zeros(2, 7, 3, 9, 3)), either))
        self.assertEqual((s['d'], dict(s.pads['centers'])), (2, {'nU': 4, 'N': 21, 'rL': 3, 'nD': 9, 'rR': 3}))
        either = 'shape=C | (V, H), each len=d, elm_shapes C, K'             # an array is told from a tuple too
        self.assertEqual(match_types('f', x=(zeros(7), either)).took, {'x': 'shape=C'})
        self.assertEqual(match_types('f', x=(([zeros(7)], [zeros(5)]), either))['K'], (5,))
        for bad in ('(a, b), each len=d, elm_shapes C, K | (V, H), each len=d, elm_shapes C, K',
                    'len=d | (V, H), each len=d, elm_shapes C, K'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(SyntaxError, 'told apart'):
                    type_pattern(bad)

    def test_renamed(self):
        T3 = type_pattern('(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])')
        renamed = T3.renamed(n='nx', r='rx', C='S')
        self.assertEqual(renamed.text,
                         '(tucker_cores, tt_cores), each len=d, elm_shapes S+(nx[i], N[i]), S+(rx[i], nx[i], rx[i+1])')
        self.assertIs(T3.renamed(n='nx', r='rx', C='S'), renamed)
        self.assertEqual(type_pattern('value=(r[0],...,r[d])').renamed(r='rA').text, 'value=(rA[0],...,rA[d])')
        self.assertEqual(type_pattern("None | [(r[0],)]+C+(a, 3)").renamed(a='b', r='q').text,
                         'None | shape=[(q[0],)]+C+(b, 3)')
        for letters in ({'n': 'r'}, {'q': 'z'}, {'d': 'e'}, {'n': 'd'}, {'n': 'x', 'r': 'x'}, {'n': '2n'}):
            with self.subTest(letters=letters):
                with self.assertRaises(SyntaxError):
                    T3.renamed(**letters)

    def test_tuple_pattern(self):
        inner = tuple_pattern(a='HOST bool, shape=(k,)', b='len=d')
        outer = tuple_pattern(first='shape=C+(k,)', second=inner, third=type_pattern('value=(N[0],...,N[d-1])'))
        self.assertEqual(outer.body.names, ('first', 'second', 'third'))
        self.assertIs(outer.body.patterns[1], inner)
        self.assertIs(tuple_pattern(a='HOST bool, shape=(k,)', b='len=d'), inner)
        self.assertIn('second {(a, b) with a {HOST bool, shape=(k,)}', outer.text)
        homogeneous = tuple_pattern(V='len=d, elm_shape=C+(n[i],)', H='len=d, elm_shape=C+(r[i],)')
        self.assertIs(homogeneous, type_pattern('(V, H), each len=d, elm_shapes C+(n[i],), C+(r[i],)'))

    def test_declaration_errors(self):
        bad = {
            'shape=...+(n, n)':                       'the anonymous',
            'shape=*G+(n,)':                          r'\*G',
            'broadcast, shape=C+(n,)':                'broadcast',
            'len=d, elm_shape=C+(ni, Ni)':            'glued',
            'len=d, elm_shape=C+(r(i+1),)':           'glued',
            'shape=(r0,)':                            'glued',
            'shape=C+(rLd,)':                         'glued',
            'shape=[K]+C':                            'no guard',
            'shape=[(a,)]':                           'no guard',
            'shape=[(r[1],)]':                        'no guard',
            'shape=C+(N[i],)':                        'index i',
            'shape=F_in[i]+W':                        'per mode',
            'value=(N[i],)':                          'index i',
            "(r[0],) | (rd, )":                       'glued',
            "(a,) | (b,)":                            'told apart',
            "C+(a,) | K+(a,)":                        'told apart',
            "~C+(a,) | (a,)":                         'told apart',
            'shape=C | ragged or uniform, len=d, elm_shape=C+(n[i],)': 'told apart',
            'len=d | len=d, elm_value=(n[i],)':       'told apart',
            'None | None':                            'repeats',
            'None | F = order+1':                     'not a body',
            'shape=C+(n,), elm_shape=K':              'cannot read the body',
            'elm_shape=C+(n[i],)':                    'cannot read the body',
            'len=d+, elm_shape=C':                    'length',
            'shape=C+(n,':                            'cannot read the axis',
            'shape=C+(a b)':                          'expected',
            'shape=C$':                               'cannot read the shape',
            'shape=C+':                               'cannot read the term',
            'shape=[W if]':                           'guard',
            '(V, H), each len=d, elm_shapes C+(n[i],)': '2 shapes',
            '(V, H), lens d, elm_shapes C, K':        'length',
            'uniform, shape=C+(n,)':                  'form',
            'bool int, shape=C':                      'contradict',
            'uniform, len=d, elm_shape=C': 'there is no tag uniform',
            'int, bool, len=d, elm_shape=C': 'contradict',
            'shape=C+(C,)':                           'used both',
            'len=d, elm_shape=C+(r[i], r)':           'used both',
            'len=d+1, elm_shape=C+(r[i+1],)':         'beyond d',
            'shape=(r[d+1],)':                        'beyond d',
            'P⊗V_i':                                  'no body',
            '':                                       'no body',
        }
        for text, word in bad.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(SyntaxError, word) as raised:
                    type_pattern(text)
                self.assertIn(repr(text), str(raised.exception))      # the message names the pattern's text


    def test_a_misspelled_keyword_is_not_documentation_of_a_given(self):
        for text in ('lenn=d, elm_shape=C+(r[i],)', 'shapes=C+(a,), len=d', 'F = order+1 | None'):
            with self.subTest(text=text):
                with self.assertRaises(SyntaxError):
                    type_pattern(text)
        self.assertEqual(type_pattern('F_leaf = min(F_in, F)').body, tp.Given('F_leaf', 'min(F_in, F)'))
        with self.assertRaisesRegex(SyntaxError, r'^f: .*shape=, len=, elm_shape=, value=, elm_value='):
            match_types('f', x=(zeros(3), 'shapes=C+(a,)'))            # one field reads as F = prose: caught here


class TestBodies(unittest.TestCase):
    """Every body, accepted once and refused once."""

    def test_one_array(self):
        s = match_types('f', x=(zeros(7, 2, 3, 4), 'shape=C+(a, 3, b)'), y=(2.5, 'shape=()'), n=(4, 'int, shape=()'))
        self.assertEqual(dict(s.sizes), {'C': (7,), 'a': 2, 'b': 4})
        for value, kind in ((zeros(7, 3, 5, 4), ValueError), (zeros(3), ValueError), ([zeros(3, 3, 4)], TypeError),
                            (None, TypeError), ('ones', TypeError)):
            with self.subTest(value=np.shape(value)):
                with self.assertRaisesRegex(kind, r'^f: x '):
                    match_types('f', x=(value, 'shape=C+(a, 3, b)'))

    def test_a_sequence_of_arrays(self):
        cores = chain((7,), (2, 3, 4, 5), (8, 9, 10))
        s = match_types('f', cores=(tuple(cores), CHAIN))
        self.assertEqual(dict(s.sizes), {'d': 3, 'C': (7,), 'r': (2, 3, 4, 5), 'n': (8, 9, 10)})
        self.assertEqual(match_types('f', cores=(cores, CHAIN)), s)          # a list is a sequence too
        with self.assertRaisesRegex(ValueError, r'^f: cores\[2\] and cores\[1\] disagree on r\[2\]'):
            match_types('f', cores=(cores[:2] + [zeros(7, 6, 10, 5)], CHAIN))
        with self.assertRaisesRegex(ValueError, r'^f: cores\[1\] and cores\[0\] disagree on the number of axes of C'):
            match_types('f', cores=([cores[0], zeros(3, 9, 4), cores[2]], CHAIN))
        with self.assertRaisesRegex(TypeError, r'^f: cores must be a tuple or a list'):
            match_types('f', cores=(cores[0], CHAIN))
        with self.assertRaisesRegex(TypeError, r'^f: cores\[1\] must be one array'):
            match_types('f', cores=([cores[0], None, cores[2]], CHAIN))
        with self.assertRaisesRegex(ValueError, r'^f: y and cores disagree on d'):
            match_types('f', cores=(cores, CHAIN), y=([zeros(7), zeros(7)], 'len=d, elm_shape=C'))
        with self.assertRaisesRegex(ValueError, r'^f: y has 2 members'):
            match_types('f', y=([zeros(7), zeros(7)], 'len=3, elm_shape=C'), given={'C': (7,)})

    def test_a_tuple_of_parts(self):
        T3 = '(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])'
        x = ([zeros(7, 8, 20), zeros(7, 9, 21)], chain((7,), (2, 3, 4), (8, 9)))
        s = match_types('f', x=(x, T3))
        self.assertEqual(dict(s.sizes), {'d': 2, 'C': (7,), 'n': (8, 9), 'N': (20, 21), 'r': (2, 3, 4)})
        with self.assertRaisesRegex(TypeError, r'^f: x must be a tuple \(tucker_cores, tt_cores\)'):
            match_types('f', x=(x[0][0], T3))
        with self.assertRaisesRegex(TypeError, r'^f: x must be a tuple \(tucker_cores, tt_cores\)'):
            match_types('f', x=(x + ((2, 3),), T3))
        with self.assertRaisesRegex(ValueError, r'^f: x.tt_cores and x.tucker_cores disagree on d'):
            match_types('f', x=((x[0], x[1][:1]), T3))
        with self.assertRaisesRegex(ValueError, r'^f: x.tt_cores\[0\] and x.tucker_cores\[0\] disagree on n\[0\]'):
            match_types('f', x=((x[0], chain((7,), (2, 3, 4), (5, 9))), T3))

    def test_integers(self):
        s = match_types('f', shape=((4, 5, 6), 'value=(N[0],...,N[d-1])'),
                        tt_ranks=([1, 2, 3, 1], 'value=(r[0],...,r[d])'),
                        stack_shape=(np.array([7, 2]), 'value=C'), pair=((3, 9), 'value=(a, b)'))
        self.assertEqual(dict(s.sizes), {'d': 3, 'N': (4, 5, 6), 'r': (1, 2, 3, 1), 'C': (7, 2), 'a': 3, 'b': 9})
        self.assertTrue(all(type(n) is int for n in s['C'] + s['N']))
        with self.assertRaisesRegex(ValueError, r'^f: tt_ranks and shape disagree on d'):
            match_types('f', shape=((4, 5, 6), 'value=(N[0],...,N[d-1])'),
                        tt_ranks=((1, 2, 3), 'value=(r[0],...,r[d])'))
        s = match_types('f', a=(range(4, 7), 'value=(N[0],...,N[d-1])'), b=(np.array([3, 1]), 'value=C'),
                        c=((np.int64(2), 5), 'value=(p, q)'))
        self.assertEqual((s['N'], s['C'], s['p'], s['q']), ((4, 5, 6), (3, 1), 2, 5))  # any sequence of integers
        self.assertTrue(all(type(n) is int for n in s['N'] + s['C']))
        for value, kind in ((7, TypeError), ((4, 2.0), TypeError), ((4, True), TypeError), ((4, -1), ValueError),
                            (zeros(2, dtype=float), TypeError), (None, TypeError), ('ab', TypeError),
                            (np.zeros((2, 2), dtype=int), TypeError)):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(kind, r'^f: stack_shape '):
                    match_types('f', stack_shape=(value, 'value=C'))

    def test_a_sequence_of_integer_tuples(self):
        s = match_types('f', shapes=([(2, 8, 3), (3, 9, 4)], 'len=d, elm_value=(r[i], n[i], r[i+1])'))
        self.assertEqual(dict(s.sizes), {'d': 2, 'r': (2, 3, 4), 'n': (8, 9)})
        with self.assertRaisesRegex(ValueError, r'^f: shapes\[1\] and shapes\[0\] disagree on r\[1\]'):
            match_types('f', shapes=([(2, 8, 3), (5, 9, 4)], 'len=d, elm_value=(r[i], n[i], r[i+1])'))
        with self.assertRaisesRegex(TypeError, r'^f: shapes\[1\] must be a sequence of integers'):
            match_types('f', shapes=([(2, 8, 3), zeros(3, 9, 4)], 'len=d, elm_value=(r[i], n[i], r[i+1])'))

    def test_a_sequence_of_anything(self):
        s = match_types('f', labels=(['a', None, object()], 'len=d'), ends=((1, 2, 3, 4), 'len=d+1'))
        self.assertEqual(dict(s.sizes), {'d': 3})
        with self.assertRaisesRegex(ValueError, r'^f: ends and labels disagree on d'):
            match_types('f', labels=(['a', None, object()], 'len=d'), ends=((1, 2, 3), 'len=d+1'))
        for labels in ('abc', range(3), np.zeros((3, 2)), (0, 1, 2)):        # any ordered collection with a length
            self.assertEqual(match_types('f', labels=(labels, 'len=d'))['d'], 3)
            self.assertEqual(match_types('f', labels=(labels, 'None | len=d'))['d'], 3)
        for labels in ({0, 1, 2}, (k for k in range(3)), np.zeros(())):      # no order, or no length
            with self.assertRaisesRegex(TypeError, r'^f: labels must be'):
                match_types('f', labels=(labels, 'len=d'))
            with self.assertRaisesRegex(TypeError, r'^f: labels must be'):
                match_types('f', labels=(labels, 'None | len=d'))
        self.assertEqual(match_types('f', b=('ones', "'ones' | len=d")).took['b'], "'ones'")    # a quoted string first
        s = match_types('f', labels=(zeros(3), 'shape=C | len=d'), given={'d': 3})      # an array of axes: the
        self.assertEqual(s.took['labels'], 'shape=C')                                    #   shape, as before

    def test_documentation_of_a_given_is_not_a_pattern_of_a_value(self):
        with self.assertRaisesRegex(SyntaxError, r"^f: .*given=\{'F': \.\.\.\}"):
            match_types('f', order=((2,), 'F = order+1'))

    def test_dtype_and_host_tags(self):
        mask = zeros(3, 5, dtype=bool)
        self.assertEqual(match_types('f', mask=(mask, 'HOST bool, shape=(d, n)'))['n'], 5)
        self.assertEqual(match_types('f', index=([zeros(4, dtype=int), zeros(4, dtype=np.uint8)],
                                                 'int, len=d, elm_shape=W'))['d'], 2)
        with self.assertRaisesRegex(ValueError, r'^f: mask must have a bool dtype'):
            match_types('f', mask=(mask.astype(int), 'HOST bool, shape=(d, n)'))
        with self.assertRaisesRegex(ValueError, r'^f: index\[1\] must have an int dtype'):
            match_types('f', index=([zeros(4, dtype=int), zeros(4)], 'int, len=d, elm_shape=W'))
        with self.assertRaisesRegex(ValueError, r'^f: x must have a float dtype'):
            match_types('f', x=(zeros(4, dtype=int), 'float, shape=(n,)'))

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_the_slots_of_masks_are_compared_unless_they_are_traced(self):
        """Masks of one name are one mask: compared on the host and on jax, in every mode. Of a traced one the shape and the dtype are checked."""
        import jax
        import jax.numpy as jnp
        import t3toolbox.safety as safety
        pattern = 'bool, shape=(d,)+(n,), value=mn'
        a, b = np.array([[True, False, True]] * 2), np.array([[True, True, False]] * 2)
        read = lambda x, y: match_types('f', x=(x, pattern), y=(y, pattern))['d']          # noqa: E731
        for on in (np.asarray, jnp.asarray):
            self.assertEqual(read(on(a), a), 2)
            with self.assertRaisesRegex(ValueError, 'disagree on the mask mn'):
                read(on(a), on(b))
            with safety.unsafe(), self.assertRaisesRegex(ValueError, 'disagree on the mask mn'):
                read(on(a), on(b))
        self.assertEqual(jax.jit(lambda x, y: read(x, y) + 0)(a, b), 2)                    # no values to compare
        with self.assertRaisesRegex(ValueError, 'bool dtype'):
            jax.jit(read)(a.astype(int), b)
        real = lambda x, mask: match_types('f', x=(x, 'shape=(d,)+(n,), real=(mn[i],)'), mask=(mask, pattern))['d']          # noqa: E731
        self.assertEqual(jax.jit(lambda x, m: real(x, m) + 0)(np.zeros((2, 3)), a), 2)
        with self.assertRaisesRegex(ValueError, 'width'):
            jax.jit(real)(np.zeros((2, 3)), a[:, :2])

    def test_a_host_array_is_numpy_s_not_a_jax_array_concrete_or_traced(self):
        import jax
        mask = zeros(3, 5, dtype=bool)
        read = lambda m: match_types('f', mask=(m, 'HOST bool, shape=(d, n)'))['n']          # noqa: E731
        with self.assertRaisesRegex(TypeError, r'^f: mask must be a host \(numpy\) array; got a '):
            read(jax.numpy.asarray(mask))                                 # concrete: refused outside jit too
        with self.assertRaisesRegex(TypeError, r'^f: mask is a traced value, where a host \(numpy\) array is due'):
            jax.jit(read)(mask)


class TestSumsAndProducts(unittest.TestCase):
    """An axis whose size is worked out from others: checked, never solved for, and not for a parameter."""

    SUM = 'len=d, elm_shape=C+(r[i]+q[i], n[i], r[i+1]+q[i+1])'

    def test_reading(self):
        for text in (self.SUM, 'shape=(a*b+c,)', 'shape=(2*a+1, b)', 'len=d, elm_shape=C+(r[i]*q[i], r[i+1]*q[i+1])'):
            with self.subTest(text):
                self.assertEqual(type_pattern(text).text, text)
        self.assertEqual(type_pattern(self.SUM).renamed(r='s').text, self.SUM.replace('r[', 's['))
        self.assertEqual(dict(type_pattern('shape=(a*b+2,)').names), {'a': 'size', 'b': 'size'})
        for text in ('shape=(a+,)', 'shape=(*a,)', 'value=(n[0]+m[0],...,n[d-1])'):
            with self.subTest(text), self.assertRaises(SyntaxError):
                type_pattern(text)

    def test_a_sum_is_checked_wherever_it_stands(self):
        x, y = chain((7,), (1, 3, 1), (4, 5)), chain((7,), (2, 2, 4), (4, 5))
        z = chain((7,), (3, 5, 5), (4, 5))
        patterns = dict(x=CHAIN, y='len=d, elm_shape=C+(q[i], n[i], q[i+1])', z=self.SUM)
        for order in ('xyz', 'zyx'):                                      # before or after the sizes it needs
            s = match_types('f', **{name: (dict(x=x, y=y, z=z)[name], patterns[name]) for name in order})
            self.assertEqual((s['r'], s['q']), ((1, 3, 1), (2, 2, 4)))
        with self.assertRaisesRegex(ValueError, r'^f: z\[0\] has shape .*: axis 1 is 4, .*r\[i\]\+q\[i\] = 1\+2 = 3'):
            match_types('f', x=(x, patterns['x']), y=(y, patterns['y']), z=(chain((7,), (4, 5, 5), (4, 5)), self.SUM))
        self.assertEqual(match_types('f', a=(zeros(2, 3), 'shape=(a, b)'), c=(zeros(7), 'shape=(a*b+1,)'))['a'], 2)

    def test_a_size_that_nothing_determines(self):
        with self.assertRaisesRegex(ValueError, r'^f: c: the arguments do not determine b, which the size a\+b'):
            match_types('f', a=(zeros(2), 'shape=(a,)'), c=(zeros(7), 'shape=(a+b,)'))

    def test_not_in_a_parameter(self):
        def f(a: Annotated[np.ndarray, Spec(shape='(a+1,)')]):
            return match_types(f, locals())
        with self.assertRaisesRegex(SyntaxError, r'annotation of a: .*is for a return'):
            f(zeros(3))

        def g(a: Annotated[np.ndarray, Spec(shape='(a,)')]) -> Annotated[np.ndarray, Spec(shape='(a+1,)')]:
            return match_types(g, locals())
        self.assertEqual(g(zeros(3))['a'], 3)


class TestTagsAndGuards(unittest.TestCase):
    """A bracketed term is in or out by a tag of the call, evaluated before any shape is matched."""

    def test_a_leg_on_an_input_for_each_state_of_the_two_ends(self):
        cores = chain((7,), (2, 3, 4, 5), (8, 9, 10))
        for left, right, dense in (('open', 'open', (7, 2, 20, 21, 22, 5)), ('open', 'ones', (7, 2, 20, 21, 22)),
                                   ('ones', 'open', (7, 20, 21, 22, 5)), ('ones', 'ones', (7, 20, 21, 22))):
            with self.subTest(left=left, right=right):
                s = match_types('f', cores=(cores, CHAIN), left_boundary=(left, LEFT), right_boundary=(right, RIGHT),
                                c=(zeros(*dense), DENSE))
                self.assertEqual(dict(s.tags), {'left_open': left == 'open', 'right_open': right == 'open'})
                self.assertEqual((s['N'], s['r']), ((20, 21, 22), (2, 3, 4, 5)))
        with self.assertRaisesRegex(ValueError, r'^f: c '):                 # an open end, and c without its leg
            match_types('f', cores=(cores, CHAIN), left_boundary=('open', LEFT), right_boundary=('ones', RIGHT),
                        c=(zeros(7, 20, 21, 22), DENSE))
        with self.assertRaisesRegex(ValueError, r'^f: c and cores\[0\] disagree on r\[0\]'):
            match_types('f', cores=(cores, CHAIN), left_boundary=('open', LEFT), right_boundary=('ones', RIGHT),
                        c=(zeros(7, 3, 20, 21, 22), DENSE))

    def test_a_bracketed_leg_is_present_exactly_where_its_end_is_open(self):
        """Whatever its family: no family's legs are treated apart, and a renamed family reads the same."""
        pattern = type_pattern('shape=C+[(rL[0],)]+[(rR[0],)]+(a,)+[(rL[d],)]+[(rR[d],)]')
        cases = (                                    # left, right, the shape, then rL and rR as deduced
            ('open', 'open', (7, 2, 3, 9, 4, 5), (2, None, None, 4), (3, None, None, 5)),
            ('open', 'ones', (7, 2, 3, 9), (2, None, None, None), (3, None, None, None)),
            ('ones', 'open', (7, 9, 4, 5), (None, None, None, 4), (None, None, None, 5)),
            ('ones', 'ones', (7, 9), None, None))
        for left, right, shape, rL, rR in cases:
            for p, R in ((pattern, 'rR'), (pattern.renamed(rR='q'), 'q')):
                with self.subTest(left=left, right=right, pattern=p.text):
                    s = match_types('f', x=(zeros(*shape), p), left_boundary=(left, "'open' | 'ones'"),
                                    right_boundary=(right, "'open' | 'ones'"), given={'d': 3, 'C': (7,)})
                    self.assertEqual((s.sizes.get('rL'), s.sizes.get(R)), (rL, rR))
        self.assertFalse(hasattr(tp, 'FAR_LEGS') or hasattr(tp, 'LEG_TABLE'))

    def test_the_tag_of_an_end_given_as_a_boolean(self):
        s = match_types('f', c=(zeros(7, 2, 20, 21), DENSE), given={'left_open': True, 'right_open': False, 'd': 2})
        self.assertEqual((s['C'], s['r'], s['left_open']), ((7,), (2, None, None), True))
        with self.assertRaisesRegex(SyntaxError, r'^f: .*left_open is set twice'):
            match_types('f', left_boundary=('open', "'open' | 'ones'"), given={'left_open': True})

    def test_a_flag_guard_both_ways(self):
        V = 'len=d, elm_shape=[W if not sum_over_samples]+K+(n[i],)'
        ww = [zeros(9, 20), zeros(9, 21)]
        kept = match_types('f', ww=(ww, 'len=d, elm_shape=W+(N[i],)'), V=([zeros(9, 5, 3), zeros(9, 5, 4)], V),
                           given={'sum_over_samples': False})
        summed = match_types('f', ww=(ww, 'len=d, elm_shape=W+(N[i],)'), V=([zeros(5, 3), zeros(5, 4)], V),
                             given={'sum_over_samples': True})
        self.assertEqual((kept['K'], kept['W'], kept['sum_over_samples']), ((5,), (9,), False))
        self.assertEqual((summed['K'], summed['W'], summed['sum_over_samples']), ((5,), (9,), True))
        plain = match_types('f', x=(zeros(9, 3), 'shape=[W if keep]+(a,)'), given={'keep': np.bool_(True)})
        self.assertEqual((plain['W'], plain['keep']), ((9,), True))

    def test_a_missing_tag_is_the_calling_functions_mistake(self):
        for pattern, word in ((DENSE, 'left_boundary'), ('shape=[W if not sum_over_samples]+(a,)', 'sum_over_samples')):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(SyntaxError, r'^f: .*%s.*mistake in the function' % word):
                    match_types('f', c=(zeros(7, 3), pattern), given={'d': 1})
        with self.assertRaisesRegex(SyntaxError, r'^f: .*sum_over_samples'):   # an integer is not a flag
            match_types('f', c=(zeros(7, 3), 'shape=[W if sum_over_samples]+(a,)'), given={'sum_over_samples': 1})

    def test_a_refusal_says_which_bracketed_terms_its_arguments_carry(self):
        cores = chain((7,), (2, 3, 4, 5), (8, 9, 10))
        with self.assertRaises(ValueError) as raised:                        # an open left end, and c without its leg
            match_types('f', cores=(cores, CHAIN), left_boundary=('open', LEFT), right_boundary=('ones', RIGHT),
                        c=(zeros(7, 20, 21, 22), DENSE))
        self.assertIn('\n    left_boundary is \'open\', so c carries the leg (r[0],)', str(raised.exception))
        self.assertNotIn('carries the leg (r[d],)', str(raised.exception))   # the right end is closed
        with self.assertRaises(ValueError) as raised:
            match_types('f', ww=([zeros(9, 20)], 'len=d, elm_shape=W+(N[i],)'),
                        V=([zeros(5, 3)], 'len=d, elm_shape=[W if not sum_over_samples]+(n[i],)'),
                        given={'sum_over_samples': False})
        self.assertIn('\n    sum_over_samples is False, so V carries W', str(raised.exception))
        with self.assertRaises(ValueError) as raised:
            match_types('f', c=(zeros(7, 3, 20), DENSE), y=(zeros(8), 'shape=C'),
                        given={'left_open': True, 'right_open': False, 'd': 1})
        self.assertIn('\n    left_open is True, so c carries the leg (r[0],)', str(raised.exception))

    def test_a_tag_name_is_not_a_size(self):
        with self.assertRaisesRegex(SyntaxError, r'^f: the name keep is a tag'):
            match_types('f', x=(zeros(9, 3), 'shape=(keep, a)'), given={'keep': True})


class TestAlternatives(unittest.TestCase):
    """An argument with alternatives takes one, by sort and then by number of axes; ``took`` says which."""

    def test_each_member_of_the_four_boundary_patterns(self):
        cores, K = chain((7,), (2, 3, 4), (8, 9)), 'len=d, elm_shape=K+C+(n[i],)'
        coordinates, ww = [zeros(5, 7, 8), zeros(5, 7, 9)], [zeros(6, 8), zeros(6, 9)]
        families = {
            'metric':   ("'open' | 'ones'", {'ones': "'ones'", 'open': "'open'"}),
            'algebra':  (LEFT, {'ones': "'ones'", 'open': "'open'", (2,): 'shape=(r[0],)', (7, 2): 'shape=C+(r[0],)'}),
            'tangent':  ("'open' | 'ones' | (r[0],) | C+(r[0],) | K+C+(r[0],)",
                         {'ones': "'ones'", 'open': "'open'", (2,): 'shape=(r[0],)', (7, 2): 'shape=C+(r[0],)',
                          (5, 7, 2): 'shape=K+C+(r[0],)'}),
            'sampling': ("'open' | 'ones' | (r[0],) | C+(r[0],) | W+C+(r[0],)",
                         {'ones': "'ones'", 'open': "'open'", (2,): 'shape=(r[0],)', (7, 2): 'shape=C+(r[0],)',
                          (6, 7, 2): 'shape=W+C+(r[0],)'}),
        }
        for family, (pattern, members) in families.items():
            for value, took in members.items():
                with self.subTest(family=family, took=took):
                    boundary = zeros(*value) if isinstance(value, tuple) else value
                    s = match_types('f', cores=(cores, CHAIN), coordinates=(coordinates, K),
                                    ww=(ww, 'len=d, elm_shape=W+(n[i],)'), left_boundary=(boundary, pattern))
                    self.assertEqual(s.took, {'left_boundary': took})
                    self.assertEqual(s['left_open'], value == 'open')
            with self.subTest(family=family, refused='a list'):
                with self.assertRaisesRegex(TypeError, r'^f: left_boundary must be one of'):
                    match_types('f', cores=(cores, CHAIN), left_boundary=([1.0, 1.0], pattern))
            with self.subTest(family=family, refused='another string'):
                with self.assertRaisesRegex(TypeError, r"^f: left_boundary must be one of.*got 'zeros'"):
                    match_types('f', cores=(cores, CHAIN), left_boundary=('zeros', pattern))
        with self.assertRaisesRegex(ValueError, r'^f: left_boundary has shape \(4, 7, 2\): 3 axes'):
            match_types('f', cores=(cores, CHAIN), left_boundary=(zeros(4, 7, 2), LEFT))
        with self.assertRaisesRegex(ValueError, r'^f: left_boundary and cores\[0\] disagree on r\[0\]'):
            match_types('f', cores=(cores, CHAIN), left_boundary=(zeros(7, 3), LEFT))

    def test_alternatives_with_equal_numbers_of_axes_are_one_pattern(self):
        cores = chain((), (2, 3, 4), (8, 9))                                 # C = (): (r[0],) and C+(r[0],) coincide
        s = match_types('f', cores=(cores, CHAIN), left_boundary=(zeros(2), LEFT))
        self.assertEqual((s.took['left_boundary'], s['C'], s['r'][0]), ('shape=(r[0],)', (), 2))

    def test_no_axes_and_a_group_are_told_apart(self):
        """C is () with a leading group, so () | C is a pattern, in either order; a number takes (), an array of C's
        axes takes C, and with C = () the two coincide and the shorter is taken."""
        for pattern in ('None | shape=() | shape=C', 'shape=C | shape=()'):
            with self.subTest(pattern=pattern):
                x = 'shape=C+(a,)'
                self.assertEqual(match_types('f', x=(zeros(7, 3), x), eps=(0.5, pattern)).took['eps'], 'shape=()')
                self.assertEqual(match_types('f', x=(zeros(7, 3), x), eps=(zeros(7), pattern)).took['eps'], 'shape=C')
                self.assertEqual(match_types('f', x=(zeros(3), x), eps=(zeros(), pattern)).took['eps'], 'shape=()')
                self.assertEqual(match_types('f', eps=(0.5, pattern)).took['eps'], 'shape=()')   # C not needed
                with self.assertRaisesRegex(ValueError, r'^f: eps and x disagree on C'):
                    match_types('f', x=(zeros(7, 3), x), eps=(zeros(6), pattern))
        self.assertEqual(type_pattern('shape=() | shape=C+()').text, 'shape=() | shape=C+()')   # as before

    def test_an_alternative_that_the_other_arguments_do_not_settle_is_refused(self):
        with self.assertRaisesRegex(ValueError, r'^f: left_boundary .* number of axes of C'):
            match_types('f', left_boundary=(zeros(7, 2), LEFT))
        with self.assertRaisesRegex(ValueError, r'^f: start .* number of axes of K'):     # K and C: an unsplit block
            match_types('f', x=(zeros(5, 7, 3), 'shape=K+C+(a,)'), start=(zeros(7, 3), 'shape=(a,) | K+(a,)'))

    def test_a_choice_by_axes_needs_only_what_it_depends_on(self):
        right = '(r[d],) | stack+(r[d],)'                                    # one axis, whatever d is
        s = match_types('f', x=(zeros(7, 2, 4), 'shape=stack+(a,)'), right_boundary=(zeros(7, 2, 5), right))
        self.assertEqual((dict(s.sizes), dict(s.took)),
                         ({'stack': (7, 2), 'a': 4, 'r[d]': 5}, {'right_boundary': 'shape=stack+(r[d],)'}))
        s = match_types('f', right_boundary=(zeros(5), right), out=(zeros(5, 3), 'shape=(r[d], a)'))
        self.assertEqual((dict(s.sizes), s.took['right_boundary']), ({'a': 3, 'r[d]': 5}, 'shape=(r[d],)'))
        with self.assertRaisesRegex(KeyError, r'r was not bound by any argument; bound: .*r\[d\]'):
            s['r']
        with self.assertRaisesRegex(ValueError, r'^f: out and right_boundary disagree on r\[d\]'):
            match_types('f', right_boundary=(zeros(5), right), out=(zeros(6, 3), 'shape=(r[d], a)'))
        s = match_types('f', right_boundary=(zeros(5), right), given={'d': 2})         # d known: a member of r
        self.assertEqual(s['r'], (None, None, 5))
        s = match_types('f', x=(zeros(5, 2), 'shape=(r[d], d)'))             # an axis gives d, after r[d] was met
        self.assertEqual(dict(s.sizes), {'d': 2, 'r': (None, None, 5)})
        dense = '(N[0],...,N[d-1]) | C+(N[0],...,N[d-1])'                    # here the choice does depend on d
        with self.assertRaisesRegex(ValueError, r'^f: x has shape \(4, 5, 3\), and which of .* depends on d, which'):
            match_types('f', x=(zeros(4, 5, 3), dense), y=(zeros(4), 'shape=C'))
        with self.assertRaisesRegex(ValueError, r'^f: x has shape .* depends on the number of axes of C, which'):
            match_types('f', x=(zeros(4, 5, 3), dense), given={'d': 2})
        s = match_types('f', x=(zeros(4, 5, 3), dense), y=(zeros(4), 'shape=C'), given={'d': 2})
        self.assertEqual((s['N'], s.took['x']), ((5, 3), 'shape=C+(N[0],...,N[d-1])'))

    def test_by_sort(self):
        weight = 'None | ragged or uniform, len=d, elm_shape=C+(n[i],)'
        self.assertEqual(match_types('f', w=(None, weight)).took, {'w': 'None'})
        s = match_types('f', w=([zeros(7, 8), zeros(7, 9)], weight))
        self.assertEqual((s.took['w'], s['form'], s['n']),
                         ('ragged or uniform, len=d, elm_shape=C+(n[i],)', 'ragged', (8, 9)))
        s = match_types('f', w=(zeros(2, 7, 9), weight))
        self.assertEqual((s['form'], s['d'], s.pads['w']['n']), ('uniform', 2, 9))
        ranks = 'value=(r[0],...,r[d]) | shape=()'                            # a sequence, or one number
        self.assertEqual(match_types('f', ranks=((1, 2, 1), ranks))['r'], (1, 2, 1))
        self.assertEqual(match_types('f', ranks=(3, ranks)).took, {'ranks': 'shape=()'})
        self.assertEqual(match_types('f', ranks=(np.array([1, 2, 1]), 'None | value=(r[0],...,r[d])'))['d'], 2)

    def test_a_chosen_alternative_takes_part_in_the_solve(self):
        s = match_types('f', start=(zeros(5, 7, 2, 3), 'None | shape=K+C+(a, b)'), x=(zeros(7, 2), 'shape=C+(a,)'))
        self.assertEqual((s['K'], s['C'], s['b']), ((5,), (7,), 3))


class TestNumbersOfAxes(unittest.TestCase):
    """The numbers of axes of the groups are solved exactly from the arrays' numbers of axes, never from sizes."""

    def test_an_extra_leading_stack_is_solved(self):
        A = 'len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'
        B = 'len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'
        s = match_types('f', coresA=(chain((5, 6, 7), (1, 2, 3), (8, 9)), A),
                        coresB=(chain((7,), (4, 5, 6), (8, 9)), B))
        self.assertEqual((s['K'], s['C'], s['rA'], s['rB'], s['n']), ((5, 6), (7,), (1, 2, 3), (4, 5, 6), (8, 9)))
        s = match_types('f', coresA=(chain((7,), (1, 2, 3), (8, 9)), A), coresB=(chain((7,), (4, 5, 6), (8, 9)), B))
        self.assertEqual((s['K'], s['C']), ((), (7,)))
        with self.assertRaisesRegex(ValueError, r'^f: coresB\[0\] has shape \(5, 7, 4, 8, 5\)'):   # K: -1 axes
            match_types('f', coresA=(chain((7,), (1, 2, 3), (8, 9)), A), coresB=(chain((5, 7), (4, 5, 6), (8, 9)), B))
        with self.assertRaisesRegex(ValueError, r'^f: coresA\[0\] and coresB\[0\] disagree on C'):
            match_types('f', coresB=(chain((7,), (4, 5, 6), (8, 9)), B), coresA=(chain((5, 6), (1, 2, 3), (8, 9)), A))

    def test_an_unsplit_block_is_carried_whole(self):
        r = [zeros(3, 7, 5, 2, 20), zeros(3, 7, 5, 2, 21)]
        s = match_types('f', r=(r, 'len=d, elm_shape=F+W+K+C+(N[i],)'), given={'F': (3,)})
        self.assertEqual(dict(s.sizes), {'F': (3,), 'd': 2, 'W+K+C': (7, 5, 2), 'N': (20, 21)})
        self.assertEqual(s['W+K+C'], (7, 5, 2))
        for name in ('W', 'K', 'C'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, r'%s is inside the block W\+K\+C' % name):
                    s[name]
        with self.assertRaisesRegex(ValueError, r'^f: r\[1\] and r\[0\] disagree on W\+K\+C'):
            match_types('f', r=([r[0], zeros(3, 7, 5, 4, 21)], 'len=d, elm_shape=F+W+K+C+(N[i],)'), given={'F': (3,)})
        with self.assertRaisesRegex(ValueError, r'^f: r\[1\] has shape \(3, 7, 5, 21\)'):    # the block's total differs
            match_types('f', r=([r[0], zeros(3, 7, 5, 21)], 'len=d, elm_shape=F+W+K+C+(N[i],)'), given={'F': (3,)})
        split = match_types('f', r=(r, 'len=d, elm_shape=F+W+K+C+(N[i],)'), given={'F': (3,), 'W': (7,), 'C': (2,)})
        self.assertEqual((split['W'], split['K'], split['C']), ((7,), (5,), (2,)))

    def test_what_is_not_a_block_is_refused_with_the_given_that_settles_it(self):
        cases = {
            'the groups apart': {'x': (zeros(5, 3, 7), 'shape=K+(a,)+C')},
            'two orders':       {'x': (zeros(5, 7, 3), 'shape=K+C+(a,)'), 'y': (zeros(7, 5, 3), 'shape=C+K+(a,)')},
            'one alone':        {'x': (zeros(5, 7, 3), 'shape=K+C+(a,)'), 'y': (zeros(7, 3), 'shape=C+(a,)'),
                                 'z': (zeros(4, 9, 3), 'shape=W+S+(a,)'), 'w': (zeros(9, 4), 'shape=S+W')},
            'no d':             {'x': (zeros(7, 4, 5), 'shape=C+(N[0],...,N[d-1])')},
        }
        for case, arguments in cases.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, r'^f: the arguments do not determine .*given=\{'):
                    match_types('f', **arguments)
        s = match_types('f', x=(zeros(7, 4, 5), 'shape=C+(N[0],...,N[d-1])'), given={'d': 2})
        self.assertEqual((s['C'], s['N']), ((7,), (4, 5)))

    def test_a_group_marked_loose_has_each_axis_its_size_or_one(self):
        z = 'len=d, elm_shape=F+W+C+(N[i],)'
        y = 'len=d, elm_shape=F+W+~C+(N[i],)'
        zz = [zeros(3, 9, 7, 2, 20), zeros(3, 9, 7, 2, 21)]
        for C in ((7, 2), (1, 2), (7, 1), (1, 1)):
            with self.subTest(C=C):
                s = match_types('f', z=(zz, z), y=([zeros(3, 9, *C, 20), zeros(3, 9, *C, 21)], y),
                                given={'F': (3,), 'W': (9,)})
                self.assertEqual(s['C'], (7, 2))
        with self.assertRaisesRegex(ValueError, r'^f: y\[1\] has shape \(3, 9, 7, 3, 21\)'):
            match_types('f', z=(zz, z), y=([zeros(3, 9, 7, 2, 20), zeros(3, 9, 7, 3, 21)], y),
                        given={'F': (3,), 'W': (9,)})
        with self.assertRaisesRegex(ValueError, r'^f: y\[0\] and given disagree on W'):       # W is not marked: exact
            match_types('f', z=(zz, z), y=([zeros(3, 1, 7, 2, 20), zeros(3, 1, 7, 2, 21)], y),
                        given={'F': (3,), 'W': (9,)})

    def test_loose_sightings_alone_bind_their_largest(self):
        pattern = 'shape=~W+~C+(a,)'
        s = match_types('f', x=(zeros(9, 1, 3), pattern), y=(zeros(1, 7, 3), pattern), given={'W': (9,)})
        self.assertEqual(s['C'], (7,))
        s = match_types('f', x=(zeros(4, 1, 7, 3), 'shape=~C+(a,)'), y=(zeros(1, 5, 1, 3), 'shape=~C+(a,)'))
        self.assertEqual(s['C'], (4, 5, 7))
        with self.assertRaisesRegex(ValueError, r'^f: y and x disagree on ~C'):
            match_types('f', x=(zeros(4, 3), 'shape=~C+(a,)'), y=(zeros(5, 3), 'shape=~C+(a,)'))
        for shapes in (((0, 3), (1, 3)), ((1, 3), (0, 3))):                  # as numpy broadcasts: 0 against 1 is 0
            with self.subTest(shapes=shapes):
                s = match_types('f', x=(zeros(*shapes[0]), 'shape=~C+(a,)'), y=(zeros(*shapes[1]), 'shape=~C+(a,)'))
                self.assertEqual(s['C'], (0,))
        whole = match_types('f', r=(zeros(9, 5, 7, 3), 'shape=W+K+C+(a,)'),
                            w=(zeros(9, 1, 7, 3), 'shape=~W+~K+~C+(a,)'))
        self.assertEqual(whole['W+K+C'], (9, 5, 7))
        with self.assertRaisesRegex(ValueError, r'^f: w has shape \(9, 2, 7, 3\)'):
            match_types('f', r=(zeros(9, 5, 7, 3), 'shape=W+K+C+(a,)'), w=(zeros(9, 2, 7, 3), 'shape=~W+~K+~C+(a,)'))

    def test_the_jet_blocks_of_a_call_have_one_number_of_axes(self):
        ww = [zeros(3, 2, 9, 20), zeros(3, 1, 9, 21)]                        # F_in = (3, 2) and (3, 1); W = (9,)
        s = match_types('f', ww=(ww, 'len=d, elm_shape=F_in[i]+W+(N[i],)'), given={'F': (3, 2)})
        self.assertEqual((s['F_in'], s['W'], s['F']), (((3, 2), (3, 1)), (9,), (3, 2)))
        s = match_types('f', ww=(ww, 'len=d, elm_shape=F_in[i]+W+(N[i],)'), z=(zeros(4, 4, 9), 'shape=F+W'),
                        given={'W': (9,)})
        self.assertEqual((s['F'], s['F_in']), ((4, 4), ((3, 2), (3, 1))))
        self.assertEqual(tp.JET_BLOCKS, ('F', 'F_in'))

    def test_a_size_only_a_return_would_bind_is_absent(self):
        s = match_types('f', G=(zeros(7, 4, 5, 6), 'shape=stack+(i, a, j)'))
        self.assertEqual(dict(s.sizes), {'stack': (7,), 'i': 4, 'a': 5, 'j': 6})
        with self.assertRaisesRegex(KeyError, 'x was not bound by any argument; bound: stack, i, a, j'):
            s['x']
        s = match_types('f', G=(zeros(7, 4, 5, 6), 'shape=stack+(i, a, j)'),
                        U=(zeros(7, 4, 5, 3), 'shape=stack+(i, a, x)'),
                        ss=(zeros(7, 3), 'shape=stack+(x,)'))
        self.assertEqual(s['x'], 3)

    def test_an_axis_named_like_a_length_is_that_number(self):
        s = match_types('f', r=([zeros(3, 20), zeros(3, 21)], 'len=d, elm_shape=F+(N[i],)'),
                        b=(zeros(2, 3), 'shape=(d,)+F'))
        self.assertEqual((s['d'], s['F']), (2, (3,)))
        with self.assertRaisesRegex(ValueError, r'^f: b and r disagree on d'):
            match_types('f', r=([zeros(3, 20), zeros(3, 21)], 'len=d, elm_shape=F+(N[i],)'),
                        b=(zeros(4, 3), 'shape=(d,)+F'))
        self.assertEqual(match_types('f', b=(zeros(4, 3), 'shape=(d,)+F'))['d'], 4)

    def test_families(self):
        s = match_types('f', left=(zeros(2), 'shape=(r[0],)'), last=(zeros(5), 'shape=(r[d],)'),
                        mid=(zeros(9), 'shape=(n[1],)'),
                        given={'d': 3})
        self.assertEqual((s['r'], s['n']), ((2, None, None, 5), (None, 9)))    # d+1 members; as far as shown
        s = match_types('f', Z=([zeros(2, 4), zeros(3, 5), zeros(6, 7)], 'len=d+1, elm_shape=(rA[i], rB[i])'))
        self.assertEqual((s['d'], s['rA'], s['rB']), (2, (2, 3, 6), (4, 5, 7)))
        s = match_types('f', x=([zeros(4), zeros(5)], 'len=d, elm_shape=(N[i],)'), given={'N': (4, 5)})
        self.assertEqual(s['N'], (4, 5))
        with self.assertRaisesRegex(ValueError, r'^f: x\[1\] and given disagree on N\[1\]'):
            match_types('f', x=([zeros(4), zeros(5)], 'len=d, elm_shape=(N[i],)'), given={'N': (4, 6)})
        with self.assertRaisesRegex(SyntaxError, r'^f: the name r is used as a family .* as a size'):
            match_types('f', x=(zeros(4), 'shape=(r[0],)'), y=(zeros(4), 'shape=(r,)'))

    def test_what_is_given(self):
        s = match_types('f', x=(zeros(3, 9, 7, 4), 'shape=F+W+C+(a,)'), given={'F': [3], 'C': np.array([7])})
        self.assertEqual(dict(s.sizes), {'F': (3,), 'C': (7,), 'W': (9,), 'a': 4})
        with self.assertRaisesRegex(ValueError, r'^f: x and given disagree on C'):
            match_types('f', x=(zeros(3, 9, 7, 4), 'shape=F+W+C+(a,)'), given={'F': (3,), 'C': (8,)})
        with self.assertRaisesRegex(ValueError, r'^f: x and given disagree on a'):
            match_types('f', x=(zeros(4), 'shape=(a,)'), given={'a': 5})
        with self.assertRaisesRegex(TypeError, r"^f: given\['F'\] must be static"):
            match_types('f', x=(zeros(4), 'shape=F'), given={'F': 2.5})
        self.assertEqual(match_types('f', x=(zeros(4), 'shape=(a,)'), given={'unused': (1, 2)})['unused'], (1, 2))


    def test_a_given_family_has_the_length_d_says(self):
        for N in ((4, 5, 6), (4,)):
            with self.subTest(N=N):
                with self.assertRaisesRegex(ValueError, r'^f: x and given disagree on d'):
                    match_types('f', x=([zeros(4), zeros(5)], 'len=d, elm_shape=(N[i],)'), given={'N': N})
                with self.assertRaisesRegex(ValueError, r'^f: x and given disagree on d'):
                    match_types('f', x=((4, 5), 'value=(N[0],...,N[d-1])'), given={'N': N})
        with self.assertRaisesRegex(ValueError, r'^f: x and given disagree on d'):      # a bond family: d+1 members
            match_types('f', x=([zeros(4, 5), zeros(5, 6)], 'len=d, elm_shape=(r[i], r[i+1])'), given={'r': (4, 5)})
        s = match_types('f', x=([zeros(4, 5), zeros(5, 6)], 'len=d, elm_shape=(r[i], r[i+1])'), given={'r': (4, 5, 6)})
        self.assertEqual((s['d'], s['r']), (2, (4, 5, 6)))
        s = match_types('f', x=([zeros(9), zeros(9)], 'len=d, elm_shape=(a,)'), given={'N': (4, 5, 6)})
        self.assertEqual((s['d'], s['N']), (2, (4, 5, 6)))               # no pattern ties N to d

    def test_a_family_not_indexed_from_d_has_the_members_its_sequence_shows(self):
        s = match_types('f', x=([zeros(2)], 'len=m, elm_shape=(a[i],)'),
                        y=([zeros(3), zeros(4), zeros(5)], 'len=d, elm_shape=(b[i],)'))
        self.assertEqual((s['m'], s['d'], s['a'], s['b']), (1, 3, (2,), (3, 4, 5)))
        s = match_types('f', x=(zeros(9), 'shape=(n[1],)'), given={'d': 3})
        self.assertEqual(s['n'], (None, 9))

    def test_with_no_modes_a_family_of_d_members_is_empty(self):
        s = match_types('f', shape=((), 'value=(N[0],...,N[d-1])'), x=([], 'len=d, elm_shape=C+(n[i], N[i])'),
                        tt_ranks=((1,), 'value=(r[0],...,r[d])'))
        self.assertEqual(dict(s.sizes), {'d': 0, 'r': (1,), 'N': (), 'n': ()})

    def test_values_of_given_of_the_wrong_sort_are_refused_in_the_house_form(self):
        cases = (({'N': 5}, ([zeros(4)], 'len=d, elm_shape=(N[i],)')), ({'C': 5}, (zeros(2, 4), 'shape=C+(a,)')),
                 ({'d': (1,)}, ([zeros(4)], 'len=d, elm_shape=(N[i],)')), ({'a': (4,)}, (zeros(2, 4), 'shape=C+(a,)')),
                 ({'F_in': (2, 2)}, ([zeros(2, 4)], 'len=d, elm_shape=F_in[i]+(N[i],)')),
                 ({'C': 2.5}, (zeros(2, 4), 'shape=C+(a,)')), ({'C': ('x',)}, (zeros(2, 4), 'shape=C+(a,)')))
        for given, x in cases:
            with self.subTest(given=repr(given)):
                with self.assertRaisesRegex(TypeError, r"^f: given\['%s'\]" % next(iter(given))):
                    match_types('f', x=x, given=given)

    def test_a_block_of_no_axes_is_not_a_block(self):
        s = match_types('f', x=(zeros(3), 'shape=K+C+(a,)'), w=(zeros(3), 'shape=~K+~C+(a,)'))
        self.assertEqual(dict(s.sizes), {'K': (), 'C': (), 'a': 3})
        self.assertEqual((s['K'], s['C']), ((), ()))

    def test_every_refusal_of_a_wrong_number_of_axes_is_in_the_house_form(self):
        with self.assertRaisesRegex(ValueError, r'^f: x has shape \(3,\)'):          # the block K+C would have -1 axes
            match_types('f', x=(zeros(3), 'shape=K+C+(a, b)'))
        with self.assertRaisesRegex(ValueError, r'^f: y has shape \(3,\)'):
            match_types('f', x=(zeros(5, 3, 4), 'shape=K+C+(a, b)'), y=(zeros(3), 'shape=K+C+(a, b)'))

    def test_a_wrong_number_of_axes_says_how_many_its_pattern_needs(self):
        f, mu = (zeros(7, 3, 4), 'shape=C+(a, b)'), (zeros(3, 10), 'shape=C+(n, N)')     # C has 1 axis; 0 axes
        cases = {   # the least number needed: the pattern's axes outside groups, and the groups known before
            'V[0] has shape (2, 5): 2 axes, where its pattern needs at least 3: C has 1 axis (from f)':   # K unknown
                dict(f=f, V=([zeros(2, 5)], 'len=d, elm_shape=K+C+(n[i], N[i])')),
            'x has shape (3,): 1 axis, where its pattern needs at least 2':          # nothing known before it
                dict(x=(zeros(3), 'shape=K+C+(a, b)')),
            'x has shape (3, 4, 5): 3 axes, where its pattern needs 2':             # no group: exactly
                dict(x=(zeros(3, 4, 5), 'shape=(a, b)')),
            'z has shape (5, 7, 3): 3 axes, where its pattern needs 2: K has 1 axis (from x, y)':    # too many
                dict(x=(zeros(5, 7, 3), 'shape=K+C+(a,)'), y=(zeros(7, 3), 'shape=C+(a,)'),
                     z=(zeros(5, 7, 3), 'shape=K+(a,)')),
            't has shape (3, 3): 2 axes, where its pattern needs 3: C has 0 axes (from mu)':   # was "C = -1"
                dict(mu=mu, t=(zeros(3, 3), 'shape=C+(r, n, s)')),
            'u has shape (3, 4): 2 axes, where its pattern needs 4: C has 1 axis (from f)':   # with the mode axis
                dict(f=f, u=(zeros(3, 4), 'shape=(d,)+C+(n, N), real=(mn[i], N[i])')),
            'z has shape (4,): 1 axis, where its pattern needs 3: F has 1 axis (from given, w)':   # jets: F = F_in
                dict(w=([zeros(3, 9, 20)], 'len=d, elm_shape=F_in[i]+W+(N[i],)'), z=(zeros(4), 'shape=F+(a, b)'),
                     given={'F': (3,)}),
            'y has shape (): 0 axes, where its pattern needs 3: d = 2 (from x)':    # a whole family of d axes
                dict(x=([zeros(4), zeros(5)], 'len=d, elm_shape=(N[i],)'), y=(zeros(), 'shape=(N[0],...,N[d-1])+(a,)')),
            'w has shape (5, 3): the wrong number of axes for its pattern':        # enough axes: K = C = L = 1/2
                dict(x=(zeros(5, 3), 'shape=K+C+(a,)'), y=(zeros(5, 3), 'shape=K+L+(a,)'),
                     w=(zeros(5, 3), 'shape=C+L+(a,)')),
        }
        for message, arguments in cases.items():
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as raised:
                    match_types('f', **arguments)
                self.assertEqual(str(raised.exception).split('  [')[0], 'f: ' + message)

    def test_a_conflict_of_counts_shows_both_sides(self):
        with self.assertRaises(ValueError) as raised:
            match_types('t3_zeros', shape=((10, 11), 'value=(N[0],...,N[d-1])'),
                        tucker_ranks=((3, 4, 5), 'value=(n[0],...,n[d-1])'))
        self.assertEqual(str(raised.exception).split('\n'), [
            't3_zeros: tucker_ranks and shape disagree on d.',
            '    tucker_ranks  has the value (3, 4, 5)  so d = 3   [value=(n[0],...,n[d-1])]',
            '    shape         has the value (10, 11)   so d = 2   [value=(N[0],...,N[d-1])]'])
        with self.assertRaisesRegex(ValueError, r'^f: x\[1\] and x\[0\] disagree on the number of axes of C'):
            match_types('f', x=([zeros(7, 4), zeros(7, 2, 5)], 'len=d, elm_shape=C+(n[i],)'))
        with self.assertRaisesRegex(ValueError, r'^f: z has shape \(5, 7, 3\).*from x, y\)'):   # settled by two
            match_types('f', x=(zeros(5, 7, 3), 'shape=K+C+(a,)'), y=(zeros(7, 3), 'shape=C+(a,)'),
                        z=(zeros(5, 7, 3), 'shape=K+(a,)'))

class TestUniform(unittest.TestCase):
    """A per-mode body in the uniform form: one array whose first axis is the modes, its family axes padded."""

    UT3 = tuple_pattern(
        tucker_supercore='shape=(d,)+C+(n, N), real=(mn[i], N[i])',
        tt_supercore='shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])',
        shape='value=(N[0],...,N[d-1])',
        masks=tuple_pattern(tucker_edge_mask='HOST bool, shape=(d,)+C+(n,), value=mn',
                            tt_edge_mask='HOST bool, shape=(d+1,)+C+(r,), value=mr'))

    @staticmethod
    def ut3(d=3, C=(7,), n=4, N=12, r=5, shape=(10, 11, 12)):
        return (zeros(d, *C, n, N), zeros(d, *C, r, n, r), shape,
                (zeros(d, *C, n, dtype=bool), zeros(d + 1, *C, r, dtype=bool)))

    def test_a_uniform_t3_and_its_masks(self):
        s = match_types('f', x=(self.ut3(), self.UT3))
        self.assertEqual(dict(s.sizes), {'d': 3, 'C': (7,), 'N': (10, 11, 12)})    # true mode sizes; no true ranks
        self.assertEqual({a: dict(p) for a, p in s.pads.items()}, {'x': {'n': 4, 'N': 12, 'r': 5}})
        self.assertNotIn('form', s.tags)                                       # no argument says 'ragged or uniform'
        x = self.ut3()
        refusals = {
            'x.tt_supercore and x.tucker_supercore disagree on the padded width n':
                (x[0], zeros(3, 7, 5, 6, 5), x[2], x[3]),
            'x.tt_supercore and x.tt_supercore disagree on the padded width r':        # two pads in one core
                (x[0], zeros(3, 7, 5, 4, 6), x[2], x[3]),
            'x.masks.tt_edge_mask and x.tucker_supercore disagree on d':
                (x[0], x[1], x[2], (x[3][0], zeros(3, 7, 5, dtype=bool))),
            'x.masks.tucker_edge_mask must have a bool dtype': (x[0], x[1], x[2], (zeros(3, 7, 4), x[3][1])),
            'x.shape and x.tucker_supercore disagree on d': (x[0], x[1], (10, 11), x[3]),
            'x.tucker_supercore must be one array': ([x[0][0], x[0][1], x[0][2]], x[1], x[2], x[3]),
            'x.masks must be a tuple \\(tucker_edge_mask, tt_edge_mask\\)': (x[0], x[1], x[2], x[3][0]),
        }
        for first_line, value in refusals.items():
            with self.subTest(first_line=first_line):
                with self.assertRaisesRegex((TypeError, ValueError), '^f: ' + first_line):
                    match_types('f', x=(value, self.UT3))

    def test_a_pad_is_at_least_every_true_size(self):
        with self.assertRaisesRegex(ValueError, r'^f: x.tucker_supercore .*an axis of width 12, where N\[1\] = 13'):
            match_types('f', x=(self.ut3(shape=(10, 13, 12)), self.UT3))
        match_types('f', x=(self.ut3(shape=(10, 12, 0)), self.UT3))
        ragged = ([zeros(7, 2, 10), zeros(7, 4, 11), zeros(7, 3, 12)], chain((7,), (1, 5, 2, 1), (2, 4, 3)))
        T3 = '(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])'
        def packed(n, r=5, tucker_ranks=(2, 4, 3)):
            real = lambda ranks, width: np.broadcast_to(np.arange(width) < np.array(ranks)[:, None, None], (len(ranks), 7, width))
            return self.ut3(n=n, r=r)[:3] + ((real(tucker_ranks, n), real((1, 5, 2, 1), r)),)
        s = match_types('f', x=(ragged, T3), ux=(packed(4), self.UT3))        # the converter: true sizes, masks and pads
        self.assertEqual((s['n'], s['r'], dict(s.pads['ux'])), ((2, 4, 3), (1, 5, 2, 1), {'n': 4, 'N': 12, 'r': 5}))
        with self.assertRaisesRegex(ValueError, r'^f: ux.masks.tucker_edge_mask and x.tucker_cores\[1\] disagree on n\[1\]: '
                                                r'the mask has 3 real slots, and n\[1\] = 4'):
            match_types('f', x=(ragged, T3), ux=(packed(4, tucker_ranks=(2, 3, 3)), self.UT3))

    def test_pads_of_other_letters_are_not_compared(self):
        other = tuple_pattern(tucker_supercore='shape=(d,)+C+(ny, Ny), real=(mny[i], N[i])',
                              tt_supercore='shape=(d,)+C+(ry, ny, ry), real=(mry[i], mny[i], mry[i+1])',
                              shape='value=(N[0],...,N[d-1])')
        s = match_types('f', x=(self.ut3(r=5), self.UT3), y=(self.ut3(r=8, n=6, N=14)[:3], other))
        self.assertEqual({a: dict(p) for a, p in s.pads.items()},
                         {'x': {'n': 4, 'N': 12, 'r': 5}, 'y': {'ny': 6, 'Ny': 14, 'ry': 8}})
        with self.assertRaisesRegex(ValueError, r'^f: y.tucker_supercore and x.tucker_supercore disagree on C'):
            match_types('f', x=(self.ut3(), self.UT3), y=(self.ut3(C=(8,)), self.UT3))

    def test_one_form_per_call(self):
        A = 'ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'
        B = 'ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'
        ragged = match_types('f', coresA=(chain((5, 7), (1, 2, 3), (8, 9)), A),
                             coresB=(chain((7,), (4, 5, 6), (8, 9)), B))
        self.assertEqual((ragged['form'], ragged['K'], ragged['rA'], dict(ragged.pads)),
                         ('ragged', (5,), (1, 2, 3), {}))
        uniform = match_types('f', coresA=(zeros(2, 5, 7, 3, 9, 3), A), coresB=(zeros(2, 7, 6, 9, 6), B))
        self.assertEqual((uniform['form'], uniform['d'], uniform['K'], uniform['C']), ('uniform', 2, (5,), (7,)))
        self.assertEqual({a: dict(p) for a, p in uniform.pads.items()},
                         {'coresA': {'rA': 3, 'n': 9}, 'coresB': {'rB': 6, 'n': 9}})
        self.assertNotIn('rA', uniform.sizes)
        with self.assertRaisesRegex(TypeError, r'^f: coresA is ragged and coresB is uniform'):
            match_types('f', coresA=(chain((5, 7), (1, 2, 3), (8, 9)), A), coresB=(zeros(2, 7, 6, 9, 6), B))
        equal_shapes = [zeros(7, 3, 9, 3), zeros(7, 3, 9, 3)]                 # a sequence is ragged whatever its shapes
        self.assertEqual(match_types('f', coresB=(equal_shapes, B))['form'], 'ragged')
        with self.assertRaisesRegex(TypeError, r'^f: cores must be a tuple or a list .*uniform form'):
            match_types('f', cores=(zeros(2, 7, 3, 9, 3), CHAIN))            # a pattern with no form is ragged
        with self.assertRaisesRegex(TypeError, r'^f: cores must be one array'):
            match_types('f', cores=(equal_shapes, 'shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])'))

    def test_a_group_per_mode_is_one_block_on_a_uniform_array(self):
        s = match_types('f', ww=(zeros(3, 2, 9, 12), 'shape=(d,)+F_in[i]+W+(N,), real=(N[i],)'),
                        given={'F': (4,), 'N': (10, 11, 12)})
        self.assertEqual((s['F_in'], s['W'], s['N'], dict(s.pads['ww'])),
                         (((2,), (2,), (2,)), (9,), (10, 11, 12), {'N': 12}))


class TestTheRecord(unittest.TestCase):

    def test_it_is_read_only_plain_and_repeatable(self):
        arguments = dict(cores=(chain((7,), (2, 3, 4), (8, 9)), CHAIN), left_boundary=('open', LEFT),
                         w=(zeros(2, 7, 9), 'shape=(d,)+C+(n,), real=(mn[i],)'))
        s = match_types('f', **arguments)
        for mapping in (s.sizes, s.tags, s.pads, s.took, s.pads['w']):
            self.assertIsInstance(mapping, types.MappingProxyType)
            with self.assertRaises(TypeError):
                mapping['new'] = 1
        with self.assertRaises(AttributeError):
            s.sizes = {}

        def plain(value):
            return type(value) in (int, str, bool) or (type(value) is tuple and all(plain(v) for v in value))
        for mapping in (s.sizes, s.tags, s.took, s.pads['w']):
            for key, value in mapping.items():
                self.assertIs(type(key), str)
                self.assertTrue(plain(value), (key, value))
        again = match_types('g', **arguments)                                # the caller's name is not part of it
        self.assertEqual(again, s)
        tp._CACHE.clear()
        self.assertEqual(match_types('f', **arguments), s)                   # equal when parsed afresh
        self.assertEqual(sorted(vars(s)), ['pads', 'sizes', 'tags', 'took'])

    def test_reading_by_name(self):
        s = match_types('f', x=(zeros(7, 3), 'shape=C+(a,)'), left_boundary=('ones', "'open' | 'ones'"),
                        given={'flag': True})
        self.assertEqual((s['C'], s['a'], s['left_open'], s['flag']), ((7,), 3, False, True))
        self.assertEqual((dict(s.sizes), dict(s.tags)), ({'C': (7,), 'a': 3}, {'flag': True, 'left_open': False}))


class TestMessages(unittest.TestCase):
    """A refusal names the calling function and the argument, shows both sides, and takes the caller's note."""

    def test_two_sightings_are_shown_and_neither_presumed(self):
        with self.assertRaises(ValueError) as raised:
            match_types('t3_inner', x=([zeros(2, 4, 9)], 'len=d, elm_shape=C+(nx[i], N[i])'),
                        y=([zeros(2, 5, 1)], 'len=d, elm_shape=C+(ny[i], N[i])'))
        self.assertEqual(str(raised.exception).split('\n'), [
            't3_inner: y[0] and x[0] disagree on N[0].',
            '    y[0]  has shape (2, 5, 1)  so N[0] = 1   [len=d, elm_shape=C+(ny[i], N[i])]',
            '    x[0]  has shape (2, 4, 9)  so N[0] = 9   [len=d, elm_shape=C+(nx[i], N[i])]'])

    def test_notes(self):
        notes = {'vectors': 'Pack them with pack_vectors.', 'other': 'Not shown.'}
        with self.assertRaisesRegex(TypeError, r'^f: vectors must be one array.*\n    Pack them with pack_vectors\.$'):
            match_types('f', vectors=([zeros(3)], 'shape=(n,)'), notes=notes)
        with self.assertRaises(ValueError) as raised:                        # a refusal about two arguments
            match_types('f', vectors=(zeros(3), 'shape=(n,)'), y=(zeros(4), 'shape=(n,)'), notes=notes)
        self.assertEqual(str(raised.exception).split('\n')[-1], '    Pack them with pack_vectors.')
        self.assertNotIn('Not shown', str(raised.exception))

    def test_the_order_hint(self):
        T3 = '(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])'
        x = ([zeros(7, 8, 20), zeros(7, 9, 21)], chain((7,), (2, 3, 4), (8, 9)))
        with self.assertRaisesRegex(ValueError, r'^f: x.*(\n.*)*order \(tt_cores, tucker_cores\)'):
            match_types('f', x=((x[1], x[0]), T3))
        with self.assertRaisesRegex(ValueError, r'^f: (.*\n)*.*fits with x and ww exchanged'):
            match_types('f', x=([zeros(5, 20), zeros(5, 21)], CHAIN), ww=(x[1], 'len=d, elm_shape=W+(N[i],)'))

    def test_what_is_not_a_pair(self):
        with self.assertRaisesRegex(TypeError, r'^f: each argument is passed as name=\(value, pattern\)'):
            match_types('f', x=zeros(3))
        with self.assertRaisesRegex(TypeError, r'^f: each argument is passed as name=\(value, pattern\)'):
            match_types('f', x=(zeros(3), 5))
        with self.assertRaisesRegex(SyntaxError, r"type pattern 'shape=\[K\]'"):
            match_types('f', x=(zeros(3), 'shape=[K]'))


class TestTheCache(unittest.TestCase):

    def test_a_repeated_call_is_remembered_and_a_refusal_is_not(self):
        tp._CACHE.clear()
        cores = chain((7,), (2, 3, 4), (8, 9))
        first = match_types('f', cores=(cores, CHAIN))
        self.assertEqual(len(tp._CACHE), 1)
        self.assertIs(match_types('g', cores=(tuple(chain((7,), (2, 3, 4), (8, 9))), CHAIN)), first)
        self.assertIs(match_types('f', cores=(cores, type_pattern(CHAIN))), first)       # a string or its pattern
        self.assertIsNot(match_types('f', cores=(chain((7,), (2, 3, 5), (8, 9)), CHAIN)), first)
        self.assertEqual(len(tp._CACHE), 2)
        for _ in range(2):
            with self.assertRaises(ValueError):
                match_types('f', cores=([cores[0], cores[0]], CHAIN))
        self.assertEqual(len(tp._CACHE), 2)

    def test_what_a_key_tells_apart(self):
        tp._CACHE.clear()
        self.assertEqual(match_types('f', x=((4, 5), 'value=(a, b)'))['b'], 5)
        self.assertEqual(match_types('f', x=((4, 6), 'value=(a, b)'))['b'], 6)           # integers are keyed by value
        self.assertEqual(match_types('f', x=(np.array([4, 7]), 'value=(a, b)'))['b'], 7)
        self.assertEqual(match_types('f', x=(zeros(4, 5), 'shape=(a, b)'), given={'a': 4})['b'], 5)
        with self.assertRaises(ValueError):
            match_types('f', x=(zeros(4, 5), 'shape=(a, b)'), given={'a': 3})            # given is part of the key
        match_types('f', x=(zeros(4), 'float, shape=(a,)'))
        with self.assertRaises(ValueError):
            match_types('f', x=(zeros(4, dtype=int), 'float, shape=(a,)'))               # so is the dtype kind
        match_types('f', x=(2, 'int, shape=()'))
        with self.assertRaises(ValueError):
            match_types('f', x=(2.0, 'int, shape=()'))                                   # and a number's type
        match_types('f', x=('open', "'open' | 'ones'"))
        with self.assertRaises(TypeError):
            match_types('f', x=('twos', "'open' | 'ones'"))
        guarded = 'shape=[W if flag]+(a,)'                                               # numpy scalars: type and value
        self.assertEqual(match_types('f', x=(zeros(3, 4), guarded), given={'flag': np.True_})['W'], (3,))
        with self.assertRaises(ValueError):
            match_types('f', x=(zeros(3, 4), guarded), given={'flag': np.False_})
        self.assertEqual(match_types('f', x=(np.str_('ones'), "'open' | 'ones'")).took, {'x': "'ones'"})
        with self.assertRaises(TypeError):
            match_types('f', x=(np.str_('zeros'), "'open' | 'ones'"))
        match_types('f', x=(np.int64(2), 'int, shape=()'))
        with self.assertRaises(ValueError):
            match_types('f', x=(np.float64(2.0), 'int, shape=()'))

    def test_an_argument_given_as_a_list_is_read_the_same_on_both_paths(self):
        tp._CACHE.clear()
        fresh = match_types('f', x=[zeros(2, 3), 'shape=C+(a,)'])                        # the full parse
        self.assertEqual((fresh['C'], fresh['a']), ((2,), 3))
        self.assertIs(match_types('f', x=[zeros(2, 3), 'shape=C+(a,)']), fresh)          # the cache
        self.assertIs(match_types('f', x=(zeros(2, 3), 'shape=C+(a,)')), fresh)

    def test_it_is_bounded_and_evicts_the_least_recently_used(self):
        tp._CACHE.clear()
        size, tp._CACHE_SIZE = tp._CACHE_SIZE, 4
        try:
            results = [match_types('f', x=(zeros(n), 'shape=(a,)')) for n in range(1, 5)]
            self.assertIs(match_types('f', x=(zeros(1), 'shape=(a,)')), results[0])      # used again: now the newest
            match_types('f', x=(zeros(5), 'shape=(a,)'))                                 # evicts the shape (2,)
            self.assertEqual(len(tp._CACHE), 4)
            self.assertIs(match_types('f', x=(zeros(1), 'shape=(a,)')), results[0])
            self.assertIsNot(match_types('f', x=(zeros(2), 'shape=(a,)')), results[1])
        finally:
            tp._CACHE_SIZE = size

    def test_a_call_that_cannot_be_keyed_takes_the_slow_path(self):
        tp._CACHE.clear()
        s = match_types('f', labels=([object(), object()], 'len=d'))
        self.assertEqual((s['d'], len(tp._CACHE)), (2, 0))


Array = np.ndarray
Either = typ.TypeVar('Either', typ.Tuple[np.ndarray, ...], np.ndarray)


class TestSpec(unittest.TestCase):
    """``Spec``: what it refuses when it is made, and that it is plain data."""

    def test_what_does_not_go_together_is_refused_when_it_is_made(self):
        for fields, says in (
                (dict(elm_shape='C+(a,)'), "len='d'"),
                (dict(elm_value='(a,)'), "len='d'"),
                (dict(shape='C+(a,)', len='d'), "elm_shape='...'"),
                (dict(value='(a,)', len='d'), "elm_value='...'"),
                (dict(shape='C', value='C'), "a mask has tags='bool'"),
                (dict(shape='C', len='d', elm_shape='C'), 'shape and elm_shape do not go together'),
                (dict(), 'states no shape'),
                (dict(name='x', space='X'), 'states no shape'),
                (dict(shape='C', tags='uniform'), 'there is no tag uniform'),
                (dict(shape='C', tags='bool int'), 'contradict'),
                (dict(shape='C', tags='complex'), 'tags is'),
                (dict(shape='C', space='Q'), 'the space is not one of'),
                (dict(len=3), 'each field is a string')):
            with self.subTest(fields=repr(fields)):
                with self.assertRaises(SyntaxError) as caught:
                    Spec(**fields)
                self.assertIn(says, str(caught.exception))
                self.assertIn('Spec(', str(caught.exception))

    def test_a_field_holds_its_own_part_of_the_language_and_no_more(self):
        for fields in (dict(shape='C+(a,'), dict(shape=''), dict(shape='C, len=d'), dict(shape='C; a note'),
                       dict(shape='shape=C'), dict(shape='None | C'), dict(shape="'ones' | C"), dict(shape='C+(a[i],)'),
                       dict(shape='(a,) | (b,)'), dict(len='d', elm_shape='C+(n[i],) | C'), dict(value='C | K'),
                       dict(len='d, elm_shape=C')):
            with self.subTest(fields=repr(fields)), self.assertRaises(SyntaxError):
                Spec(**fields)

    def test_fields_are_given_by_name_and_a_misspelled_one_fails(self):
        with self.assertRaisesRegex(TypeError, 'by name'):
            Spec('C+(a,)')
        with self.assertRaisesRegex(TypeError, 'shapes'):
            Spec(shapes='C+(a,)')
        with self.assertRaisesRegex(TypeError, 'note'):                         # words on the letters are a comment
            Spec(shape='C+(a,)', note='a is the width')

    def test_it_is_plain_data(self):
        spec = Spec(len='d', name='down', elm_shape='C+(n[i],)')
        self.assertEqual(repr(spec), "Spec(name='down', len='d', elm_shape='C+(n[i],)')")
        self.assertEqual(eval(repr(spec)), spec)
        self.assertEqual(len({spec, copy.copy(spec), pickle.loads(pickle.dumps(spec))}), 1)
        with self.assertRaises(AttributeError):
            spec.name = 'up'


class TestSignaturePatterns(unittest.TestCase):
    """The pattern of an annotation is the very object that the same pattern written in the language gives."""

    def check(self, annotation, text):
        def f(x): pass
        f.__annotations__ = {'x': annotation, 'return': int}
        self.assertIs(signature_patterns(f)['x'], type_pattern(text) if isinstance(text, str) else text)

    def test_the_container_says_the_form(self):
        spec = Spec(len='d', elm_shape='C+(n[i],)')
        for sequence in (typ.Sequence[Array], typ.Tuple[Array, ...], typ.List[Array], tuple, list):
            self.check(Annotated[sequence, spec], 'len=d, elm_shape=C+(n[i],)')
        self.check(Annotated[Array, Spec(shape='(d,)+C+(n,)', real='(mn[i],)')], 'shape=(d,)+C+(n,), real=(mn[i],)')
        with self.assertRaisesRegex(SyntaxError, 'a uniform array states its own shape'):
            self.check(Annotated[Array, spec], '')
        self.check(Annotated[Either, spec], 'ragged or uniform, len=d, elm_shape=C+(n[i],)')
        self.check(Annotated[Array, Spec(tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                   'HOST bool, shape=(d+1,)+C+(r,), value=mr')

    def test_every_body(self):
        self.check(Annotated[Array, Spec(shape='K+C+[(r[0],)]+(N[0],...,N[d-1])')], 'shape=K+C+[(r[0],)]+(N[0],...,N[d-1])')
        self.check(Annotated[typ.Union[float, Array], Spec(shape='() | C')], 'shape=() | shape=C')      # a number
        self.check(Annotated[typ.Sequence[int], Spec(value='(N[0],...,N[d-1])')], 'value=(N[0],...,N[d-1])')
        self.check(Annotated[typ.Sequence[typ.Tuple[int, ...]], Spec(len='d', elm_value='(r[i], n[i])')],
                   'len=d, elm_value=(r[i], n[i])')
        self.check(Annotated[typ.Sequence[typ.Any], Spec(len='d+1')], 'len=d+1')
        self.check(Annotated[Array, Spec(tags='int', shape='W')], 'int, shape=W')

    def test_the_alternatives_are_in_one_order(self):
        legs = Annotated[Array, Spec(shape='(r[0],) | C+(r[0],)')]
        text = "'open' | 'ones' | (r[0],) | C+(r[0],)"
        self.check(typ.Union[legs, typ.Literal['open', 'ones']], text)
        self.check(typ.Union[typ.Literal['open'], legs, typ.Literal['ones']], text)
        self.check(typ.Optional[Annotated[typ.Sequence[Array], Spec(len='d', elm_shape='C')]], 'None | len=d, elm_shape=C')
        self.check(typ.Union[Annotated[Array, Spec(shape='C')], Annotated[typ.Sequence[Array], Spec(len='d')]],
                   'shape=C | len=d')

    def test_an_integer_beside_a_pattern(self):
        self.check(typ.Union[None, int, Annotated[typ.Sequence[typ.Optional[int]], Spec(len='d')]],
                   'None | int, shape=() | len=d')
        self.check(typ.Union[Annotated[Array, Spec(shape='C')], int], 'shape=C | int, shape=()')

        def f(x: Annotated[typ.Sequence[Array], Spec(len='d', elm_shape='(n[i],)')],
              caps: typ.Union[None, int, Annotated[typ.Sequence[typ.Optional[int]], Spec(len='d')]] = None):
            return match_types(f, locals())
        x = [zeros(2), zeros(3)]
        for caps, took in ((None, 'None'), (4, 'int, shape=()'), (np.int64(4), 'int, shape=()'), ((4, None), 'len=d'),
                           (np.array([4, 5]), 'len=d')):
            self.assertEqual(f(x, caps).took['caps'], took)
        for caps, error in ((True, ValueError), (2.0, ValueError), ((4,), ValueError), ({4, 5}, TypeError)):
            with self.assertRaises(error):
                f(x, caps)

    def test_an_object(self):
        V = Annotated[typ.Sequence[Array], Spec(name='V', space='X', len='d', elm_shape='K+C+(n[i],)')]
        H = Annotated[typ.Sequence[Array], Spec(name='H', space='X', len='d+1', elm_shape='K+C+(r[i],)')]
        text = '(V, H), lens d, d+1, elm_shapes K+C+(n[i],), K+C+(r[i],)'
        self.check(typ.Tuple[V, H], text)
        self.check(typ.Optional[typ.Tuple[V, H]], 'None | ' + text)
        self.check(typ.Tuple[V, Annotated[typ.Sequence[int], Spec(name='shape', value='(n[0],...,n[d-1])')]],
                   tuple_pattern(V='len=d, elm_shape=K+C+(n[i],)', shape='value=(n[0],...,n[d-1])'))

    def test_a_name_and_a_space_are_for_the_reader(self):
        self.check(Annotated[Array, Spec(name='z', space='Y*', shape='W+C')], 'shape=W+C')

    def test_parameters_without_a_pattern_are_left_out(self):
        def f(a, b: int, c: typ.Optional[str] = None, d: typ.Literal['left', 'right'] = 'left',
              e: 'a name that nothing defines' = None, g: Annotated[int, 'of another library'] = 0,         # noqa: F722
              x: Annotated[Array, Spec(shape='C')] = None, left_boundary: typ.Literal['open', 'ones'] = None,
              *args: int, **kwargs) -> Annotated[Array, Spec(shape='K')]: pass
        found = signature_patterns(f)
        self.assertEqual({name: p.text for name, p in found.items()},
                         {'x': 'shape=C', 'left_boundary': "'open' | 'ones'"})       # no None for a default of None
        with self.assertRaises(TypeError):
            found['x'] = None

    def test_annotations_left_as_text(self):
        names = {'typ': typ, 'Annotated': Annotated, 'Spec': Spec, 'NDArray': np.ndarray}
        exec("from __future__ import annotations\n"
             "def f(x: Annotated[NDArray, Spec(shape='C')], y: OnlyForATypeChecker): pass\n"
             "def g(x: Annotated[Missing, Spec(shape='C')]): pass\n"
             "def h(x: Annotated[NDArray, Spec(shapes='C')]): pass\n", names)
        self.assertEqual(list(signature_patterns(names['f'])), ['x'])
        for name in 'gh':
            with self.assertRaisesRegex(SyntaxError, '^%s, the annotation of x: ' % name):
                signature_patterns(names[name])

    def test_an_annotation_that_cannot_be_read_is_refused_by_function_and_parameter(self):
        C, named = Spec(shape='C'), Annotated[Array, Spec(name='a', shape='C')]
        for annotation, says in (
                (Annotated[typ.Sequence[Array], C], 'shape is of one array'),
                (Annotated[Either, C], 'shape is of one array'),
                (typ.Union[Annotated[Array, C], float], 'states no pattern'),
                (typ.Tuple[named, Annotated[Array, C]], 'a name of its own'),
                (typ.Tuple[named, named], 'a name of its own'),
                (typ.Tuple[named, int], 'a name of its own'),
                (typ.Sequence[named], 'states no pattern'),
                (Annotated[Array, C, Spec(shape='K')], 'states no pattern'),
                (typ.Union[Annotated[Array, C], Annotated[Array, Spec(shape='(a,)')]], 'cannot be told apart')):
            def f(x): pass
            f.__annotations__ = {'x': annotation}
            with self.subTest(annotation=repr(annotation)):
                for _ in range(2):                                                  # a refusal is not remembered
                    with self.assertRaises(SyntaxError) as caught:
                        signature_patterns(f)
                    self.assertIn('f, the annotation of x: ', str(caught.exception))
                    self.assertIn(says, str(caught.exception))

        def g(left_boundary: typ.Union[Array, None]): pass                          # it sets a tag, so it is read
        with self.assertRaisesRegex(SyntaxError, 'g, the annotation of left_boundary: .* states no pattern'):
            signature_patterns(g)

    def test_the_reading_is_remembered_by_function_and_let_go_with_it(self):
        def make(shape):
            def f(x: Annotated[Array, Spec(shape=shape)]):
                return match_types(f, locals())
            return f
        f, g = make('C+(a,)'), make('C+(b,)')                                        # one name and one code object
        self.assertIs(f.__code__, g.__code__)
        self.assertEqual((f(zeros(2))['a'], g(zeros(2))['b'], f(zeros(3))['a']), (2, 2, 3))
        self.assertIs(signature_patterns(f), signature_patterns(f))
        gone = weakref.ref(f)
        del f
        gc.collect()
        self.assertIsNone(gone())


def apply_like(
        x:                 Annotated[Array, Spec(shape='C+(a,)')],
        c:                 Annotated[Array, Spec(shape='[W if not sum_over_samples]+C')],
        left_boundary:     typ.Union[typ.Literal['open', 'ones'], Annotated[Array, Spec(shape='(b,)')]] = 'ones',
        sum_over_samples:  bool = False,
        who:               typ.Optional[str] = None,
        **more,
):
    s = match_types(apply_like, locals(), who=who, notes={'c': 'A way out.'}, **more)
    return s


class TestACallOnTheAnnotations(unittest.TestCase):
    """``match_types(f, locals())``: the values from the mapping, the patterns from the annotations."""

    def test_it_is_the_call_that_states_them(self):
        tp._CACHE.clear()
        x, c = zeros(3, 5), zeros(7, 3)
        stated = match_types('g', given={'sum_over_samples': False}, x=(x, 'shape=C+(a,)'),
                             c=(c, 'shape=[W if not sum_over_samples]+C'),
                             left_boundary=('open', "'open' | 'ones' | (b,)"))
        self.assertIs(apply_like(x, c, 'open'), stated)                                # the same entry of the cache
        self.assertEqual((stated['W'], stated['left_open']), ((7,), True))

    def test_a_flag_is_found_among_the_arguments(self):
        self.assertEqual(apply_like(zeros(3, 5), zeros(7, 3))['W'], (7,))
        s = apply_like(zeros(3, 5), zeros(3), sum_over_samples=True)
        self.assertEqual((s['C'], 'W' in s.sizes, s['sum_over_samples']), ((3,), False, True))
        s = apply_like(zeros(3, 5), zeros(3), given={'sum_over_samples': True, 'C': (3,)})      # given goes first
        self.assertEqual(s['sum_over_samples'], True)

    def test_who(self):
        for who, name in ((None, 'apply_like'), ('Frontend.apply', 'Frontend.apply')):
            with self.assertRaises(ValueError) as caught:
                apply_like(zeros(3, 5), zeros(7, 2), who=who)
            self.assertTrue(str(caught.exception).startswith(name + ': c '))
            self.assertIn('A way out.', str(caught.exception))

    def test_a_value_that_is_not_a_parameter_is_added(self):
        s = apply_like(zeros(3, 5), zeros(7, 3), **{'lift.factor': (zeros(5, 4), 'shape=(a, q)')})
        self.assertEqual(s['q'], 4)
        with self.assertRaisesRegex(ValueError, r'^apply_like: lift.factor and x disagree on a'):
            apply_like(zeros(3, 5), zeros(7, 3), **{'lift.factor': (zeros(6, 4), 'shape=(a, q)')})

    def test_a_typevar_takes_one_form_in_a_call(self):
        spec = Spec(len='d', elm_shape='C+(n[i],)')

        def f(x: Annotated[Either, spec], y: Annotated[Either, spec]):
            return match_types(f, locals())
        self.assertEqual(f([zeros(4)], [zeros(4)])['form'], 'ragged')
        self.assertEqual(f(zeros(1, 4), zeros(1, 4))['form'], 'uniform')
        with self.assertRaises(TypeError):
            f([zeros(4)], zeros(1, 4))

    def test_a_wrapped_function_and_a_nested_one(self):
        def wrapped_by(wrapper):
            @wrapper
            def f(x: Annotated[Array, Spec(shape='C+(a,)')], y=None):
                return match_types(f, locals())
            return f

        def plain(f):
            @functools.wraps(f)
            def wrapper(*args, **kwargs):
                return f(*args, **kwargs)
            return wrapper

        def test_mode(f):
            import _comment_test_mode as mode
            import _signature_comments as reader
            return mode.wrap(f, [reader.Comment('f.py', 'f', 'f', True, 1, 'x', '', 'read', ((None, 'shape=C+(a,)'),))])

        for wrapper in (lambda f: f, plain, lambda f: plain(plain(f)), test_mode):
            f = wrapped_by(wrapper)
            self.assertEqual(f(zeros(2, 3))['C'], (2,))
            with self.assertRaisesRegex(TypeError, r'^TestACall.*f: x must be one array'):
                f(None)

    def test_under_jit_and_vmap(self):
        try:
            import jax
        except ImportError:
            self.skipTest('jax is not installed')
        seen = []

        @functools.partial(jax.jit, static_argnames='flag')
        def f(x: Annotated[Array, Spec(shape='[W if flag]+C+(a,)')], y: Annotated[Array, Spec(shape='C')], flag=True):
            s = match_types(f, locals())
            seen.append((s['C'], s['a']) + ((s['W'],) if flag else ()))
            return x

        f(zeros(7, 2, 3), zeros(2))
        f(zeros(2, 3), zeros(2), flag=False)
        self.assertEqual(seen, [((2,), 3, (7,)), ((2,), 3)])

        def g(x: Annotated[Array, Spec(shape='C+(a,)')]):
            seen.append(match_types(g, locals())['C'])
            return x
        jax.vmap(g)(zeros(5, 2, 3))
        self.assertEqual(seen[-1], (2,))

    def test_mistakes_in_the_calling_function(self):
        def none(x: Array):
            match_types(none, locals())
        with self.assertRaisesRegex(SyntaxError, 'none: no parameter has a pattern'):
            none(zeros(2))

        def f(x: Annotated[Array, Spec(shape='C')]): pass
        for call in (lambda: match_types(f), lambda: match_types(f, x=(zeros(2), 'shape=C')),
                     lambda: match_types('f', {'x': zeros(2)}), lambda: match_types('f', who=(zeros(2), 'shape=C'))):
            with self.assertRaisesRegex(TypeError, 'match_types takes'):
                call()
        with self.assertRaises(KeyError):
            match_types(f, {'y': zeros(2)})


@dataclasses.dataclass(frozen=True)
class Labelled:
    """One padded array and the real width of each row."""
    array:  Annotated[Array, Spec(shape='(d,)+C+(N,)', real='(N[i],)')]
    sizes:  Annotated[typ.Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]


@dataclasses.dataclass(frozen=True)
class Holder:
    """A field that is a sequence of arrays or a Labelled."""
    rows:   typ.Union[None, Annotated[typ.Sequence[Array], Spec(len='d', elm_shape='C+(N[i],)')], Labelled]
    scale:  Annotated[Array, Spec(shape='C')]


def rows_or_labelled(x: typ.Union[Annotated[typ.Sequence[Array], Spec(len='d', elm_shape='C+(N[i],)')], Labelled]):
    return match_types(rows_or_labelled, locals())


def holds_either(h: Holder):
    return match_types(holds_either, locals())


@dataclasses.dataclass(frozen=True)
class Box:
    """An object whose fields state their types: its parts are cores and weights, not label."""
    cores:    Annotated[typ.Tuple[Array, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]
    weights:  Annotated[typ.Tuple[Array, ...], Spec(len='d+1', elm_shape='C+(r[i],)')]
    label:    str = ''

    def pair(
            self,
            other:  'Box',
            scale:  Annotated[Array, Spec(shape='C')],
    ):
        return match_types(Box.pair, locals())


BOX = 'lens d, d+1, elm_shapes C+(n[i], N[i]), C+(r[i],)'


def box(stack, n, N, r, label=''):
    return Box(tuple(zeros(*stack, a, b) for a, b in zip(n, N)), tuple(zeros(*stack, a) for a in r), label)


def spelled_out(
        a:  'Box',
        b:  Annotated[
            'Box',
            Spec(name='weights', len='d+1', elm_shape='K+(s[i],)'),
            Spec(name='cores',   len='d',   elm_shape='K+(m[i], N[i])')
        ],
):
    return match_types(spelled_out, locals())


def box_or_array(
        x:  Union[Box, Annotated[Array, Spec(shape='C+(q,)')], None],
):
    return match_types(box_or_array, locals())


class TestObjects(unittest.TestCase):
    """An object of a class whose fields state their types: ``self``, the class's name alone (its own letters), the
    class with its letters written out, and the class beside an array or ``None``."""

    def test_the_pattern_of_an_object_is_that_of_a_tuple_of_its_fields(self):
        self.assertIs(signature_patterns(Box.pair)['self'], type_pattern('(cores, weights), ' + BOX))
        self.assertIs(signature_patterns(Box.pair)['other'], signature_patterns(Box.pair)['self'])
        self.assertIs(signature_patterns(spelled_out)['b'],
                      type_pattern('(cores, weights), lens d, d+1, elm_shapes K+(m[i], N[i]), K+(s[i],)'))
        self.assertIs(signature_patterns(box_or_array)['x'],
                      type_pattern('None | (cores, weights), %s | shape=C+(q,)' % BOX))

    def test_self_and_a_class_name_have_the_letters_of_the_class(self):
        x = box((7,), (2, 3), (4, 5), (1, 6, 1), label='not a part')
        s = x.pair(box((7,), (2, 3), (4, 5), (1, 6, 1)), zeros(7))
        self.assertEqual((s['d'], s['C'], s['n'], s['N'], s['r']), (2, (7,), (2, 3), (4, 5), (1, 6, 1)))
        with self.assertRaisesRegex(ValueError, r'^Box.pair: other.cores\[1\] and self.cores\[1\] disagree on n\[1\]'):
            x.pair(box((7,), (2, 9), (4, 5), (1, 6, 1)), zeros(7))

    def test_letters_written_out_are_the_objects_own(self):
        s = spelled_out(box((7,), (2, 3), (4, 5), (1, 6, 1)), box((8, 2), (9, 9), (4, 5), (1, 2, 1)))
        self.assertEqual((s['C'], s['n'], s['K'], s['m'], s['s']), ((7,), (2, 3), (8, 2), (9, 9), (1, 2, 1)))
        with self.assertRaisesRegex(ValueError, r'^spelled_out: b.cores\[1\] and a.cores\[1\] disagree on N\[1\]'):
            spelled_out(box((7,), (2, 3), (4, 5), (1, 6, 1)), box((), (2, 3), (4, 6), (1, 6, 1)))

    def test_beside_an_array_or_none(self):
        self.assertEqual(box_or_array(box((7,), (2,), (4,), (1, 1)))['n'], (2,))
        self.assertEqual(box_or_array(zeros(7, 3))['q'], 3)
        self.assertEqual(dict(box_or_array(None).took), {'x': 'None'})

    def test_a_value_that_is_not_an_object_of_the_class_is_refused(self):
        x = box((), (2,), (4,), (1, 1))
        for call, got in ((lambda: x.pair(x.cores, zeros()), 'a tuple of 1'),
                          (lambda: x.pair(zeros(2), zeros()), 'one array of shape'),
                          (lambda: Box.pair((x.cores, x.weights), x, zeros()), 'a tuple of 2'),
                          (lambda: box_or_array((x.cores, x.weights)), 'a tuple of 2'),
                          (lambda: box_or_array([x.cores, x.weights]), 'a list of 2')):
            with self.subTest(got=got), self.assertRaisesRegex(TypeError, r'^\S+: \w+ must be a Box; got ' + got):
                call()

    def test_beside_a_sequence(self):
        """The value's class tells an object from a sequence of arrays, in a parameter and in a field."""
        rows, labelled = [zeros(7, 4), zeros(7, 5)], Labelled(zeros(2, 7, 6), (4, 5))
        for value in (rows, tuple(rows), labelled):
            with self.subTest(value=type(value).__name__):
                s = rows_or_labelled(value)
                self.assertEqual((s['d'], s['C'], s['N']), (2, (7,), (4, 5)))
                s = holds_either(Holder(value, zeros(7)))
                self.assertEqual((s['d'], s['C'], s['N']), (2, (7,), (4, 5)))
        self.assertEqual(holds_either(Holder(None, zeros(7)))['C'], (7,))
        with self.assertRaisesRegex(ValueError, r'^holds_either: h\.scale and h\.rows\.array disagree on C'):
            holds_either(Holder(labelled, zeros(8)))
        with self.assertRaisesRegex(ValueError, r'^holds_either: h\.scale and h\.rows\[0\] disagree on C'):
            holds_either(Holder(rows, zeros(8)))

    def test_beside_a_sequence_a_tuple_of_the_fields_is_a_sequence(self):
        """Also right after the object was matched: the two are not one entry of the cache."""
        array, sizes = zeros(2, 7, 6), (4, 5)
        for call in (rows_or_labelled, lambda x: holds_either(Holder(x, zeros(7)))):
            call(Labelled(array, sizes))
            with self.assertRaisesRegex(TypeError, r'\[1\] must be one array; got a tuple of 2'):
                call((array, sizes))
            with self.assertRaisesRegex(TypeError, r'must be one of: .*Labelled \(array, sizes\).*; got one array'):
                call(array)

    def test_mistakes_in_the_annotation(self):
        for annotation, says in (
                (Annotated['Box', Spec(name='cores', len='d', elm_shape='(m[i], N[i])')], 'one Spec for each'),
                (Annotated['Box', Spec(name='cores', len='d', elm_shape='(m[i], N[i])'),
                           Spec(name='weight', len='d+1', elm_shape='(s[i],)')], 'one Spec for each'),
                (typ.Union['Box', typ.Tuple[Annotated[Array, Spec(name='a', shape='C')]]], 'cannot be told apart')):
            def f(x): pass
            f.__annotations__ = {'x': annotation}
            with self.subTest(annotation=repr(annotation)), self.assertRaises(SyntaxError) as caught:
                signature_patterns(f)
            self.assertIn('f, the annotation of x: ', str(caught.exception))
            self.assertIn(says, str(caught.exception))

    def test_a_wrapped_function_and_a_class_defined_later(self):
        @functools.wraps(spelled_out)
        def wrapper(*args):
            return spelled_out(*args)
        x = box((), (2,), (4,), (1, 1))
        self.assertEqual(wrapper(x, x)['m'], (2,))
        self.assertEqual(dict(signature_patterns(wrapper)), dict(signature_patterns(spelled_out)))
        self.assertEqual(Twin((zeros(3, 5),)).own()['n'], (3,))                    # Twin is defined below


@dataclasses.dataclass(frozen=True)
class Twin:
    cores:  Annotated[typ.Tuple[Array, ...], Spec(len='d', elm_shape='(n[i], N[i])')]

    def own(self):
        return match_types(Twin.own, locals())


@dataclasses.dataclass(frozen=True)
class Pack:
    """An object that holds an object: a Box, and an array with a stack K before the box's C."""
    box:    Box
    extra:  Annotated[Array, Spec(shape='K+C+(n[0],)')]

    def with_other(self, other: 'Pack'):
        return match_types(Pack.with_other, locals(), notes={'other': 'a note on other'})

    @classmethod
    def make(cls, box: Box):
        return match_types(Pack.make, locals(), who='%s.make' % cls.__name__)


def pack(stack_k, stack_c, n, N, r):
    return Pack(box(stack_c, n, N, r), zeros(*stack_k, *stack_c, n[0]))


class TestObjectsInObjects(unittest.TestCase):
    """A field that holds an object of a class whose fields state their types: the pattern nests, the value is
    taken apart to the same depth, and a refusal names the path as a user writes it."""

    def test_the_pattern_nests(self):
        pattern = signature_patterns(Pack.with_other)['self']
        self.assertEqual(pattern.body.names, ('box', 'extra'))
        self.assertIs(pattern.body.patterns[0], signature_patterns(Box.pair)['self'])
        self.assertIs(pattern.body.patterns[1], type_pattern('shape=K+C+(n[0],)'))
        self.assertIs(signature_patterns(Pack.with_other)['other'], pattern)

    def test_the_letters_of_the_inner_object(self):
        x = pack((5,), (7,), (2, 3), (4, 5), (1, 6, 1))
        s = x.with_other(pack((5,), (7,), (2, 3), (4, 5), (1, 6, 1)))
        self.assertEqual((s['K'], s['C'], s['n'], s['N'], s['r']), ((5,), (7,), (2, 3), (4, 5), (1, 6, 1)))
        self.assertEqual(Pack.make(x.box)['n'], (2, 3))                              # a classmethod, by cls.f

    def test_a_refusal_names_the_path(self):
        x = pack((5,), (7,), (2, 3), (4, 5), (1, 6, 1))
        with self.assertRaisesRegex(ValueError, r'^Pack.with_other: other.box.cores\[1\] and self.box.cores\[1\] '
                                                r'disagree on n\[1\]'):
            x.with_other(pack((5,), (7,), (2, 9), (4, 5), (1, 6, 1)))
        with self.assertRaisesRegex(TypeError, r'^Pack.with_other: other.box must be a Box; got a tuple of 2\n'
                                               r'    a note on other$'):
            x.with_other(Pack((x.box.cores, x.box.weights), x.extra))
        with self.assertRaisesRegex(TypeError, r'^Pack.make: box must be a Box; got a Pack'):
            Pack.make(x)


@dataclasses.dataclass(frozen=True)
class Halves:
    """An object whose field is a tuple of parts."""
    halves: typ.Tuple[
        Annotated[typ.Tuple[Array, ...], Spec(name='a', len='d', elm_shape='(n[i],)')],
        Annotated[typ.Tuple[Array, ...], Spec(name='b', len='d', elm_shape='(n[i], m[i])')],
    ]


def by_paths(
        p:  Pack,
        q:  Annotated[
            'Pack',
            Spec(name='box.cores',   len='d',   elm_shape='C+(nq[i], N[i])'),
            Spec(name='box.weights', len='d+1', elm_shape='C+(rq[i],)'),
            Spec(name='extra',       shape='Kq+C+(nq[0],)'),
        ],
        h:  Annotated[
            'Halves', Spec(name='halves.a', len='d', elm_shape='(N[i],)'), Spec(name='halves.b', len='d', elm_shape='(N[i], k[i])')
        ],
):
    return match_types(by_paths, locals())


class TestLettersOfPartsByPath(unittest.TestCase):
    """The letters of an object written out beside its class: a field with parts takes one Spec for each part, by
    its path below the field (an object inside, a tuple of parts)."""

    def test_the_letters_by_path_are_the_objects_own(self):
        p, q = pack((5,), (7,), (2, 3), (4, 5), (1, 6, 1)), pack((8,), (7,), (3, 3), (4, 5), (2, 2, 2))
        h = Halves(((zeros(4), zeros(5)), (zeros(4, 9), zeros(5, 1))))
        s = by_paths(p, q, h)
        self.assertEqual((s['n'], s['nq'], s['rq'], s['K'], s['Kq'], s['k']),
                         ((2, 3), (3, 3), (2, 2, 2), (5,), (8,), (9, 1)))
        with self.assertRaisesRegex(ValueError, r'^by_paths: q.box.cores\[1\] and p.box.cores\[1\] disagree on N\[1\]'):
            by_paths(p, pack((8,), (7,), (3, 3), (4, 6), (2, 2, 2)), h)
        with self.assertRaisesRegex(ValueError, r'^by_paths: h.halves.a\[0\] and p.box.cores\[0\] disagree on N\[0\]'):
            by_paths(p, q, Halves(((zeros(3), zeros(5)), (zeros(3, 9), zeros(5, 1)))))

    def test_every_part_has_a_spec(self):
        for annotation, says in (
                (Annotated['Pack', Spec(name='box', len='d', elm_shape='(m[i], N[i])'), Spec(name='extra', shape='()')],
                 'write one Spec for each of its parts'),
                (Annotated['Pack', Spec(name='box.cores', len='d', elm_shape='(m[i], N[i])'),
                           Spec(name='extra', shape='()')], 'one Spec for each of its fields'),
                (Annotated['Halves', Spec(name='halves.a', len='d', elm_shape='(N[i],)'),
                           Spec(name='halves.c', len='d', elm_shape='(N[i],)')], 'one Spec for each part')):
            def f(x): pass
            f.__annotations__ = {'x': annotation}
            with self.subTest(annotation=repr(annotation)), self.assertRaises(SyntaxError) as caught:
                signature_patterns(f)
            self.assertIn(says, str(caught.exception))


def box_or_twin(
        x:  Union[Box, 'Twin', Annotated[Array, Spec(shape='C+(q,)')]],
        y:  Union[Annotated['Box', Spec(name='cores', len='d', elm_shape='K+(m[i], N[i])'),
                                   Spec(name='weights', len='d+1', elm_shape='K+(s[i],)')], 'Twin'],
):
    return match_types(box_or_twin, locals())


class TestSeveralClassesInAUnion(unittest.TestCase):
    """A ``Union`` of several classes whose fields state their types (a ragged class and its uniform twin): the class of
    the value says which is meant, and the value is matched against that one's pattern."""

    def test_the_class_of_the_value_chooses_the_pattern(self):
        x, t = box((7,), (2, 3), (4, 5), (1, 6, 1)), Twin((zeros(2, 4), zeros(3, 5)))
        s = box_or_twin(x, x)
        self.assertEqual((s['C'], s['n'], s['r'], s['K'], s['m'], s['s']),
                         ((7,), (2, 3), (1, 6, 1), (7,), (2, 3), (1, 6, 1)))
        s = box_or_twin(t, x)
        self.assertEqual((s['n'], s['N'], s['m'], s['K']), ((2, 3), (4, 5), (2, 3), (7,)))
        self.assertNotIn('r', s.sizes)                                               # a Twin has no weights
        self.assertNotIn('m', box_or_twin(x, t).sizes)
        with self.assertRaisesRegex(ValueError, r'^box_or_twin: y.cores\[1\] and x.cores\[1\] disagree on N\[1\]'):
            box_or_twin(x, Twin((zeros(2, 4), zeros(3, 9))))

    def test_the_pattern_returned_is_that_of_the_first(self):
        found = signature_patterns(box_or_twin)
        self.assertIs(found['x'], type_pattern('(cores, weights), %s | shape=C+(q,)' % BOX))
        self.assertIs(found['y'], signature_patterns(spelled_out)['b'])

    def test_another_value_is_refused_naming_the_classes(self):
        t = Twin((zeros(2, 4),))
        for value, got in ((zeros(2), 'one array of shape'), ((t.cores,), 'a tuple of 1'), (None, 'None')):
            with self.subTest(got=got), self.assertRaisesRegex(TypeError, r'^box_or_twin: y must be a Box or a Twin; got '
                                                                          + got):
                box_or_twin(t, value)
        with self.assertRaisesRegex(TypeError, r'^box_or_twin: x must be a Box or a Twin; got a tuple'):
            box_or_twin((t.cores,), t)


def with_masks(
        x: typ.Tuple[
            Annotated[Array, Spec(name='cores', shape='(d,)+C+(n, N)', real='(mn[i], N[i])')],
            Annotated[typ.Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
            Annotated[
                typ.Tuple[
                    Annotated[Array, Spec(name='a', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[Array, Spec(name='b', tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
):
    return match_types(with_masks, locals())


class TestATupleInsideATuple(unittest.TestCase):
    """``Spec(name=...)`` alone, beside a tuple of parts: the name of a part that is itself a tuple (a uniform object's
    masks)."""

    def value(self, **change):
        parts = dict(cores=zeros(2, 7, 3, 5), shape=(4, 5), a=np.ones((2, 7, 3), bool), b=np.ones((3, 7, 6), bool))
        parts.update(change)
        return parts['cores'], parts['shape'], (parts['a'], parts['b'])

    def test_the_pattern_is_the_one_tuple_pattern_makes(self):
        self.assertIs(signature_patterns(with_masks)['x'], tuple_pattern(
            cores='shape=(d,)+C+(n, N), real=(mn[i], N[i])', shape='value=(N[0],...,N[d-1])',
            masks=tuple_pattern(a='HOST bool, shape=(d,)+C+(n,), value=mn',
                                b='HOST bool, shape=(d+1,)+C+(r,), value=mr')))

    def test_a_refusal_names_the_path(self):
        s = with_masks(self.value())
        self.assertEqual((s['d'], s['C'], s['N'], dict(s.pads['x'])), (2, (7,), (4, 5), {'n': 3, 'N': 5, 'r': 6}))
        for change, says in ((dict(a=np.ones((2, 7, 4), bool)), r'x.masks.a and x.cores disagree on the padded width n'),
                             (dict(b=np.ones((2, 7, 6), bool)), r'x.masks.b'),
                             (dict(a=np.ones((2, 7, 3))), r'x.masks.a must have a bool dtype'),
                             (dict(shape=(4, 6)), r'an axis of width 5, where N\[1\] = 6'),
                             (dict(shape=(4, -1)), r'x.shape has a negative size')):
            with self.subTest(says=says), self.assertRaisesRegex(ValueError, says):
                with_masks(self.value(**change))

    def test_a_name_alone_is_of_a_tuple_of_parts(self):
        for annotation in (Annotated[Array, Spec(name='a')], Annotated[typ.Tuple[Array, ...], Spec(name='a')]):
            def f(x): pass
            f.__annotations__ = {'x': annotation}
            with self.subTest(annotation=repr(annotation)), self.assertRaisesRegex(SyntaxError, 'a name alone is of a tuple'):
                signature_patterns(f)
        with self.assertRaisesRegex(SyntaxError, 'states no shape'):
            Spec(name='a', tags='bool')

    def test_masks_are_keyed_by_their_slots(self):
        s = with_masks(self.value())
        self.assertIs(with_masks(self.value()), s)
        self.assertIsNot(with_masks(self.value(a=np.zeros((2, 7, 3), bool))), s)     # another mask, another parse
        self.assertEqual(with_masks(self.value(shape=(5, 5)))['N'], (5, 5))          # the sizes are read


Tree = typ.Union[Array, typ.Sequence['Tree']]             # a type that names itself


def with_integers(
        x:         Annotated[Array, Spec(shape='(a,)')],
        one:       int = 0,
        maybe:     typ.Optional[int] = None,
        several:   typ.Tuple[int, ...] = (),
        labels:    Annotated[typ.Sequence[typ.Optional[int]], Spec(len='k')] = (),
        cap:       typ.Union[None, int, Annotated[typ.Union[typ.Sequence[typ.Union[None, int, Array]], Array], Spec(len='m')]] = None,
        either:    typ.Union[int, Array] = 0,
        ranks:     typ.Union[Annotated[typ.Sequence[int], Spec(len='e')], Annotated[common.NDArray, Spec(tags='int', shape='(e,)+S')]] = (),
        number:    typ.Union[int, float] = 0,
        word:      typ.Union[int, typ.Literal['all']] = 0,
        groups:    'typ.Sequence[typ.Tuple[int, ...]]' = (),
        pair:      typ.Tuple[bool, int] = (True, 0),
        tree:      typ.Union[int, Tree] = 0,
        flag:      bool = False,
        *more:     int,
):
    return match_types(with_integers, locals())


class TestIntegers(unittest.TestCase):
    """Where an annotation says int an integer is due: a value of integer dtype that is not a boolean. Nothing is asked of
    the other plain types."""

    def accepts(self, **arguments):
        with_integers(zeros(3), **arguments)

    def refuses(self, path, **arguments):
        with self.assertRaisesRegex(TypeError, r'^with_integers: %s must' % re.escape(path)):
            with_integers(zeros(3), **arguments)

    def test_one_integer(self):
        for value in (3, -1, np.int32(3), np.uint8(3), np.array(3)):
            with self.subTest(repr(value)):
                self.accepts(one=value)
                self.accepts(maybe=value)
        for value in (True, np.bool_(True), 2.0, 2.5, np.float64(2.0), np.array(2.0), np.array(True), '2', [2], np.array([2])):
            with self.subTest(repr(value)):
                self.refuses('one', one=value)
                self.refuses('maybe', maybe=value)
        self.accepts(maybe=None)
        self.refuses('one', one=None)

    def test_a_sequence_of_integers(self):
        for value in ((), (1, 2), [1, np.int64(2)], range(3), np.array([1, 2]), (np.array(1), 2)):
            with self.subTest(repr(value)):
                self.accepts(several=value)
                self.accepts(labels=value)
        self.accepts(labels=(1, None))
        self.refuses('several[1]', several=(1, None))
        for bad in (2.0, True, '2', (2,)):
            with self.subTest(repr(bad)):
                self.refuses('several[1]', several=(1, bad))
                self.refuses('labels[1]', labels=[None, bad])
        for value in (1, None, '12', {1, 2}, np.array([1.0, 2.0]), np.array([True]), np.ones((2, 2), dtype=int)):
            with self.subTest(repr(value)):
                self.refuses('several', several=value)

    def test_a_sequence_of_sequences_and_a_tuple_of_parts(self):
        self.accepts(groups=((0, 2), [1], np.array([3, 4])))
        self.refuses('groups[1][0]', groups=((0, 2), (1.0,)))
        self.refuses('groups[0]', groups=(0, 2))
        self.accepts(pair=(False, 3))
        self.refuses('pair[1]', pair=(False, 3.0))

    def test_an_integer_or_something_else(self):
        """A value fits a Union if it fits one of its members."""
        for value in (3, np.array(3), zeros(2), np.array(2.5)):
            self.accepts(either=value)
        for value in (3, 2.5, np.float32(2.5)):
            self.accepts(number=value)
        for value in (3, 'all'):
            self.accepts(word=value)
        for name, value in dict(either=2.5, number='a', word='some').items():
            self.refuses(name, **{name: value})
        self.accepts(tree=(zeros(2), (zeros(1), zeros(3))))
        self.refuses('tree', tree=2.5)

    def test_beside_a_pattern(self):
        for value in (None, 2, (1, None), np.array([1, 2]), (np.array([1, 2]), 3), np.ones((2, 3), dtype=int)):
            self.accepts(cap=value)
        self.refuses('cap[1]', cap=(1, 2.5))
        for value in ((1, 2), np.array([1, 2]), np.ones((2, 3), dtype=int)):
            self.accepts(ranks=value)
        self.refuses('ranks[0]', ranks=(2.5, 2))
        for value in (2.5, True):                    # the pattern of an integer, int, shape=(), refuses it by its dtype
            with self.assertRaisesRegex(ValueError, 'cap'):
                self.accepts(cap=value)

    def test_the_arguments_after_a_star(self):
        with_integers(zeros(3), 0, None, (), (), None, 0, (), 0, 0, (), (True, 0), 0, False, 4, 5)
        with self.assertRaisesRegex(TypeError, r'more\[1\]'):
            with_integers(zeros(3), 0, None, (), (), None, 0, (), 0, 0, (), (True, 0), 0, False, 4, 5.0)

    def test_the_other_plain_types_are_not_checked(self):
        self.accepts(flag='yes')

    def test_a_value_is_checked_on_every_call(self):
        """Also where the shapes were seen before, and the parse is remembered."""
        self.accepts(one=2, several=(1, 2))
        self.refuses('one', one=2.0, several=(1, 2))
        self.refuses('several[0]', one=2, several=(1.0, 2))

    @unittest.skipUnless(common.jax_available, 'jax is not installed')
    def test_jax(self):
        jax, jnp = common.jax, common.jnp
        self.accepts(one=jnp.array(3), several=jnp.array([1, 2]))
        self.refuses('one', one=jnp.array(3.0))
        traced = lambda **more: jax.jit(lambda n, ns: self.accepts(one=n, several=ns, **more))
        traced()(3, jnp.array([1, 2]))
        jax.jit(lambda n: self.refuses('one', one=n))(3.0)
        jax.jit(lambda n: self.refuses('one', one=n))(True)


class TestFirst(unittest.TestCase):
    """``first`` reads the arguments it names before the others: where counts contradict each other, the argument
    read later is the one refused."""

    def call(self, first):
        sample = [np.zeros((2, 7, 4)), np.zeros((2, 7, 5))]
        return match_types('check', y=(np.zeros(7), 'shape=F+W'), sample=(sample, 'len=d, elm_shape=F_in[i]+W+(N[i],)'),
                           given={'F': (3,)}, first=first)

    def test_the_later_argument_is_refused(self):
        with self.assertRaisesRegex(ValueError, r'^check: sample\[0\] has shape \(2, 7, 4\)'):
            self.call(())
        with self.assertRaisesRegex(ValueError, r'^check: y has shape \(7,\): 1 axis, where its pattern needs 2'):
            self.call(('sample',))

    def test_a_good_call_is_the_same_and_an_unknown_name_raises(self):
        sample = [np.zeros((2, 7, 4))]
        both = dict(y=(np.zeros((3, 7)), 'shape=F+W'), sample=(sample, 'len=d, elm_shape=F_in[i]+W+(N[i],)'))
        self.assertEqual(dict(match_types('f', given={'F': (3,)}, **both).sizes),
                         dict(match_types('f', given={'F': (3,)}, first=('sample',), **both).sizes))
        with self.assertRaisesRegex(TypeError, 'first names z'):
            match_types('f', first=('z',), **both)


def tensors(
        X:     Annotated[np.ndarray, Spec(shape='C+(m, n)'), Spec(limitations='C=() if rtol, C=() if atol')],
        z:     Annotated[np.ndarray, Spec(shape='W+C')],
        rtol:  typ.Optional[float] = None,
        atol:  typ.Optional[float] = None,
):
    return match_types(tensors, locals(), notes={'X': 'Take them one at a time.'})


def blocks(
        x:  Annotated[np.ndarray, Spec(shape='W+K+C+(n,)'), Spec(limitations='K=()', properties='C=()')],
):
    return match_types(blocks, locals())


@dataclasses.dataclass(frozen=True)
class Row:
    a:  Annotated[np.ndarray, Spec(shape='C+(n,)')]

    def alone(self: Annotated['Row', Spec(limitations='C=()')]):
        return match_types(Row.alone, locals())


@dataclasses.dataclass(frozen=True)
class Rows:
    rows:  Annotated[typ.Tuple[np.ndarray, ...], Spec(len='d', elm_shape='(n[i],)')]


@dataclasses.dataclass(frozen=True)
class PackedRow:
    a:  Annotated[np.ndarray, Spec(shape='C+(n,)')]


class TestAGroupThatIsEmpty(unittest.TestCase):
    """``C=()`` in ``Spec(limitations=)`` or ``Spec(properties=)``: a value that the shapes are matched with."""

    def test_a_stack_does_not_fit_where_the_condition_holds(self):
        self.assertEqual(tensors(zeros(5, 2, 3), zeros(4, 5))['C'], (5,))
        self.assertEqual(tensors(zeros(2, 3), zeros(4), rtol=0.0)['W'], (4,))
        for tolerance in ({'rtol': 0.1}, {'rtol': 0.0}, {'atol': 0.1}):
            with self.subTest(tolerance), self.assertRaisesRegex(ValueError, r'^tensors: X has shape \(5, 2, 3\)(.|\n)*one at a time'):
                tensors(zeros(5, 2, 3), zeros(4, 5), **tolerance)

    def test_a_negated_condition(self):
        def f(x: Annotated[np.ndarray, Spec(shape='C+(n,)'), Spec(limitations='C=() if not stacked')], stacked: bool):
            return match_types(f, locals())
        self.assertEqual(f(zeros(5, 3), True)['C'], (5,))
        with self.assertRaisesRegex(ValueError, 'f: x has shape'):
            f(zeros(5, 3), False)

    def test_the_two_calls_are_told_apart_by_the_cache(self):
        x, z = zeros(5, 2, 3), zeros(4, 5)
        tensors(x, z)
        with self.assertRaises(ValueError):
            tensors(x, z, rtol=0.1)
        self.assertEqual(tensors(x, z)['C'], (5,))

    def test_it_splits_a_run_of_groups(self):
        s = blocks(zeros(4, 5, 3))
        self.assertEqual((s['W'], s['K'], s['C']), ((4, 5), (), ()))

    def test_an_empty_group_inside_a_run_leaves_the_rest_a_block(self):
        def f(x: Annotated[np.ndarray, Spec(shape='W+K+C+(n,)'), Spec(limitations='K=()')], y: Annotated[np.ndarray, Spec(shape='W+C')]):
            return match_types(f, locals())
        s = f(zeros(4, 5, 3), zeros(4, 5))
        self.assertEqual((s['W+C'], s['K'], s['n']), ((4, 5), (), 3))
        with self.assertRaisesRegex(ValueError, r'f: y and x disagree on W\+C'):
            f(zeros(4, 5, 3), zeros(4, 6))

    def test_the_jet_axes_of_every_mode(self):
        for group in ('F', 'F_in'):                  # the two have one number of axes
            def f(ww:  Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='F_in[i]+W+(N[i],)')],
                  z:   Annotated[np.ndarray, Spec(shape='F+W'), Spec(limitations=group + '=()')]):
                return match_types(f, locals())
            with self.subTest(group):
                self.assertEqual(f([zeros(4, 5, 2), zeros(4, 5, 3)], zeros(4, 5))['W'], (4, 5))
                with self.assertRaisesRegex(ValueError, 'f: z has shape'):
                    f([zeros(4, 5, 2), zeros(4, 5, 3)], zeros(7, 4, 5))

    def test_beside_a_tuple_a_sequence_a_class_and_self(self):
        def f(
                pair:  Annotated[
                    typ.Tuple[Annotated[np.ndarray, Spec(name='a', shape='S+(j,)')], Annotated[np.ndarray, Spec(name='b', shape='S+(m,)')]],
                    Spec(limitations='S=()')
                ],
                many:  Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='K+(N[i],)'), Spec(limitations='K=()')],
                row:   Annotated[Row, Spec(limitations='C=()')],
        ):
            return match_types(f, locals())
        good = {'pair': (zeros(2), zeros(3)), 'many': [zeros(4)], 'row': Row(zeros(5))}
        s = f(**good)
        self.assertEqual((s['S'], s['K'], s['C']), ((), (), ()))
        for name, stacked in (('pair', (zeros(7, 2), zeros(7, 3))), ('many', [zeros(7, 4)]), ('row', Row(zeros(7, 5)))):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'f: %s' % name):
                f(**{**good, name: stacked})
        self.assertEqual(Row(zeros(5)).alone()['C'], ())
        with self.assertRaisesRegex(ValueError, r'^Row\.alone: self\.a has shape'):
            Row(zeros(7, 5)).alone()

    def test_beside_one_class_of_a_union_it_is_of_that_class(self):
        def f(x: Union[Annotated[Row, Spec(limitations='C=()')], PackedRow]):
            return match_types(f, locals())
        self.assertEqual(f(PackedRow(zeros(7, 5)))['C'], (7,))
        with self.assertRaisesRegex(ValueError, r'f: x\.a has shape'):
            f(Row(zeros(7, 5)))

    def test_an_argument_that_is_not_given_says_nothing(self):
        def f(x: typ.Optional[Annotated[np.ndarray, Spec(shape='C'), Spec(limitations='C=()')]], y: Annotated[np.ndarray, Spec(shape='C')]):
            return match_types(f, locals())
        self.assertEqual(f(None, zeros(4))['C'], (4,))
        with self.assertRaises(ValueError):
            f(zeros(), zeros(4))

    def test_beside_a_value_given_for_the_group(self):
        def f(x: Annotated[np.ndarray, Spec(shape='C+(n,)'), Spec(limitations='C=()')], C):
            return match_types(f, {'x': x}, given={'C': C})
        self.assertEqual(f(zeros(3), ())['n'], 3)
        for x in (zeros(3), zeros(5, 3)):
            with self.subTest(x.shape), self.assertRaisesRegex(ValueError, 'f: .*of x and given disagree on the number of axes of C'):
                f(x, (5,))

    def test_mistakes_in_the_signature(self):
        for said in ('C=(3,)', 'C=1', 'len(C)=0', '=()', 'C=() if', 'C=() if not'):
            with self.subTest(said), self.assertRaises(SyntaxError):
                Spec(limitations=said)
        with self.assertRaises(SyntaxError):         # of the array and of its groups: two Specs
            Spec(shape='C', limitations='C=()')

        def another_letter(x: Annotated[np.ndarray, Spec(shape='C'), Spec(limitations='K=()')]):
            match_types(another_letter, locals())

        def of_the_return(x: Annotated[np.ndarray, Spec(shape='C')]) -> Annotated[np.ndarray, Spec(shape='C'), Spec(properties='C=()')]:
            match_types(of_the_return, locals())

        def of_a_part(x: typ.Tuple[Annotated[np.ndarray, Spec(name='a', shape='C'), Spec(limitations='C=()')]]):
            match_types(of_a_part, locals())

        def no_such_flag(x: Annotated[np.ndarray, Spec(shape='C'), Spec(limitations='C=() if rtol')]):
            match_types(no_such_flag, locals())

        for f, x, where in ((another_letter, zeros(3), 'x'), (of_the_return, zeros(3), 'return'), (of_a_part, (zeros(3),), 'x'),
                            (no_such_flag, zeros(3), 'x')):
            with self.subTest(f.__name__), self.assertRaisesRegex(SyntaxError, r'%s, the annotation of %s: ' % (f.__name__, where)):
                f(x)


def with_bounds(
        cores:  Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ranks:  Annotated[typ.Sequence[int], Spec(value='(q[0],...,q[d])', bounds='q >= r')],
        x:      typ.Optional[Annotated[np.ndarray, Spec(shape='C+(m, k)', bounds='m >= k')]] = None,
):
    return match_types(with_bounds, locals(), notes={'ranks': 'A note.'})


class TestBounds(unittest.TestCase):
    """``bounds='A >= B'``: one size of the arguments is at least another."""
    CORES = chain((7,), (1, 3, 2), (4, 5))

    def test_families_are_compared_entry_by_entry(self):
        for ranks in ((1, 3, 2), (2, 3, 9)):
            self.assertEqual(with_bounds(self.CORES, ranks)['q'], ranks)
        for ranks, entry in (((0, 3, 2), 0), ((9, 2, 9), 1), ((1, 3, 1), 2)):
            with self.subTest(ranks), self.assertRaisesRegex(ValueError, r'with_bounds: ranks: q\[%d\]' % entry):
                with_bounds(self.CORES, ranks)

    def test_two_sizes(self):
        with_bounds(self.CORES, (1, 3, 2), zeros(7, 4, 4))
        with self.assertRaisesRegex(ValueError, 'with_bounds: x: m = 3'):
            with_bounds(self.CORES, (1, 3, 2), zeros(7, 3, 4))

    def test_the_note_of_the_argument_is_added(self):
        with self.assertRaisesRegex(ValueError, 'A note.'):
            with_bounds(self.CORES, (1, 3, 1))

    def test_it_is_checked_on_every_call(self):         # a second call with the same shapes is read from the cache
        for _ in range(3):
            with self.assertRaises(ValueError):
                with_bounds(self.CORES, (1, 3, 1))

    def test_in_a_part_of_a_tuple_and_of_an_object(self):
        def of_a_part(xy: typ.Tuple[Annotated[np.ndarray, Spec(name='x', shape='(m,)')], Annotated[np.ndarray, Spec(name='y', shape='(k,)', bounds='k >= m')]]):
            return match_types(of_a_part, locals())

        def of_an_object(x: Row, y: Annotated[Row, Spec(name='a', shape='C+(k,)', bounds='k >= n')]):
            return match_types(of_an_object, locals())

        self.assertEqual(of_a_part((zeros(2), zeros(3)))['k'], 3)
        with self.assertRaises(ValueError):
            of_a_part((zeros(3), zeros(2)))
        self.assertEqual(of_an_object(Row(zeros(2)), Row(zeros(3)))['k'], 3)
        with self.assertRaises(ValueError):
            of_an_object(Row(zeros(3)), Row(zeros(2)))

    def test_what_cannot_be_read(self):
        for bounds in ('q > r', 'q <= r', 'q == r', 'q >= 3', 'q >= r + 1', 'q >= r >= s', 'q[i] >= r[i]', 'q', ''):
            with self.subTest(bounds), self.assertRaises(SyntaxError):
                Spec(value='(q[0],...,q[d])', bounds=bounds)
        for fields in (dict(name='x'), dict(len='d'), dict(properties='tied')):
            with self.subTest(fields), self.assertRaises(SyntaxError):
                Spec(**fields, bounds='q >= r')

    def test_mistakes_in_the_signature(self):
        def no_such_size(x: Annotated[np.ndarray, Spec(shape='(m,)', bounds='m >= k')]):
            match_types(no_such_size, locals())

        def a_group(x: Annotated[np.ndarray, Spec(shape='C+(m,)', bounds='m >= C')]):
            match_types(a_group, locals())

        def a_family_and_a_size(x: Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(n[i], k)', bounds='n >= k')]):
            match_types(a_family_and_a_size, locals())

        def of_two_lengths(x: Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(r[i], n[i], r[i+1])', bounds='r >= n')]):
            match_types(of_two_lengths, locals())

        def of_the_return(x: Annotated[np.ndarray, Spec(shape='(m, k)')]) -> Annotated[np.ndarray, Spec(shape='(m, k)', bounds='m >= k')]:
            match_types(of_the_return, locals())

        for f, x in ((no_such_size, zeros(3)), (a_group, zeros(3)), (a_family_and_a_size, [zeros(3, 2)]), (of_two_lengths, chain((), (1, 1), (1,))),
                     (of_the_return, zeros(3, 2))):
            with self.subTest(f.__name__), self.assertRaises(SyntaxError):
                f(x)


def with_ties(
        pair: typ.Tuple[
            Annotated[typ.Sequence[np.ndarray], Spec(name='down', len='d', elm_shape='C+(n[i], N[i])', tied_by='g')],
            Annotated[typ.Sequence[np.ndarray], Spec(name='other', len='d', elm_shape='C+(m[i],)')],
        ],
        ranks:   Union[None, int, Annotated[typ.Sequence[int], Spec(value='(q[0],...,q[d-1])', tied_by='g')]] = None,
        labels:  typ.Optional[Annotated[typ.Sequence, Spec(name='g', len='d')]] = None,
):
    return match_types(with_ties, locals())


def with_tied_masks(
        masks:   Annotated[np.ndarray, Spec(tags='bool', shape='(d,)+C+(n,)', value='mn', tied_by='g')],
        labels:  typ.Optional[Annotated[typ.Sequence, Spec(name='g', len='d')]] = None,
):
    match_types(with_tied_masks, locals())
    return masks


class TestTiedMembers(unittest.TestCase):
    """``tied_by='g'``: ``x[i] = x[j]`` whenever ``g[i] = g[j]``."""
    G = ('a', 'b', 'a')

    @staticmethod
    def pair(*shapes):
        return [zeros(7, *shape) for shape in shapes], [zeros(7, m) for m in (1, 2, 3)]          # the second is not tied

    def test_tied_arrays_have_equal_shapes(self):
        for labels in (self.G, (0, 1, 0), [0, 1, 0], np.array([5, 2, 5])):
            with_ties(self.pair((2, 5), (3, 6), (2, 5)), labels=labels)
            for shape in ((3, 5), (2, 6)):                                                      # another rank, another mode size
                with self.subTest(labels=repr(labels), shape=shape), self.assertRaisesRegex(ValueError, r'with_ties: pair\.down: members 0 and 2'):
                    with_ties(self.pair((2, 5), (3, 6), shape), labels=labels)

    def test_tied_integers_are_equal(self):
        good = self.pair((2, 5), (3, 6), (2, 5))
        self.assertEqual(with_ties(good, (4, 1, 4), self.G)['q'], (4, 1, 4))
        with self.assertRaisesRegex(ValueError, 'with_ties: ranks: members 0 and 2'):
            with_ties(good, (4, 1, 3), self.G)
        with_ties(good, 4, self.G)                                                              # another alternative of the Union

    def test_no_labels_and_labels_that_all_differ_say_nothing(self):
        for labels in (None, (0, 1, 2)):
            with_ties(self.pair((2, 5), (3, 6), (4, 7)), (1, 2, 3), labels)

    def test_every_member_of_a_group_is_compared(self):
        with self.assertRaisesRegex(ValueError, 'members 0 and 2'):
            with_ties(self.pair((2, 5), (2, 5), (3, 5)), labels=(0, 0, 0))

    def test_tied_masks_are_equal(self):
        masks = np.array([[[1, 0, 1], [1, 1, 0]], [[1, 0, 0], [0, 0, 0]], [[1, 0, 1], [1, 1, 0]]], dtype=bool)       # d = 3, C = (2,)
        with_tied_masks(masks, self.G)
        moved = masks.copy()
        moved[2, 0] = [1, 1, 0]                                                                 # as many real slots, in other places
        with_tied_masks(moved)
        with self.assertRaisesRegex(ValueError, 'members 0 and 2'):
            with_tied_masks(moved, self.G)

    @unittest.skipUnless(common.jax_available, 'needs jax')
    def test_traced_masks_are_not_compared(self):
        import jax
        moved = np.array([[1, 0, 1], [1, 0, 0], [1, 1, 0]], dtype=bool)
        jax.jit(lambda masks: with_tied_masks(masks, self.G))(moved)
        with self.assertRaises(ValueError):
            with_tied_masks(jax.numpy.asarray(moved), self.G)

    def test_the_fields_of_an_object(self):
        def of_an_object(x: Annotated[Rows, Spec(name='rows', len='d', elm_shape='(n[i],)', tied_by='g')],
                         labels: Annotated[typ.Sequence, Spec(name='g', len='d')]):
            match_types(of_an_object, locals())

        of_an_object(Rows((zeros(2), zeros(3), zeros(2))), self.G)
        with self.assertRaisesRegex(ValueError, r'x\.rows: members 0 and 2'):
            of_an_object(Rows((zeros(2), zeros(3), zeros(3))), self.G)

    def test_what_cannot_be_read(self):
        for fields in (dict(tied_by='g'), dict(name='x', tied_by='g'), dict(len='d', tied_by=''), dict(len='d', tied_by='g h'), dict(properties='tied', tied_by='g')):
            with self.subTest(fields), self.assertRaises(SyntaxError):
                Spec(**fields)

    def test_mistakes_in_the_signature(self):
        x, labels = [zeros(2), zeros(2)], (0, 0)

        def no_such_name(x: Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(n[i],)', tied_by='sharing')],
                         sharing: Annotated[typ.Sequence, Spec(name='g', len='d')]):
            match_types(no_such_name, locals())

        def two_of_the_name(x: Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(n[i],)', tied_by='g')],
                            sharing: Annotated[typ.Sequence, Spec(name='g', len='d')], other: Annotated[typ.Sequence, Spec(name='g', len='d')] = (0, 0)):
            match_types(two_of_the_name, locals())

        def of_another_length(x: Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(n[i],)')],
                              ranks: Annotated[typ.Sequence[int], Spec(len='d+1', tied_by='g')], sharing: Annotated[typ.Sequence, Spec(name='g', len='d')]):
            match_types(of_another_length, locals())

        def of_the_return(x: Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(n[i],)')],
                          sharing) -> Annotated[typ.Sequence[np.ndarray], Spec(len='d', elm_shape='(n[i],)', tied_by='g')]:
            match_types(of_the_return, locals())

        for f, arguments in ((no_such_name, (x, labels)), (two_of_the_name, (x, labels)), (of_another_length, (x, (1, 1, 1), labels)), (of_the_return, (x, labels))):
            with self.subTest(f.__name__), self.assertRaises(SyntaxError):
                f(*arguments)


class TestAPropertyOfTheReturnGivenAnotherOfAnArgument(unittest.TestCase):
    """``P if x is Q`` in ``Spec(properties=)`` of a return: how it is read, and where it is refused."""

    def test_what_is_read(self):
        def f(x: Row, frame: Row, N: Annotated[typ.Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]) -> Annotated[
                Row, Spec(properties='tied if x, orthogonal(tt[e-1]) if x is orthogonal(tt[d-1]), squashed if frame is minimal ranks(N[i])')]: ...
        ((_, statement),) = signature_statements(f)['return']
        self.assertEqual(statement.properties, (
            Property('tied', 'x'),
            Property('orthogonal(tt[e-1])', 'x', asked=Property('orthogonal(tt[d-1])')),
            Property('squashed', 'frame', asked=Property('minimal ranks', sizes='N'))))

    def test_what_cannot_be_read(self):
        for said in ('tied if x is', 'tied if x is flat', 'tied if x is not gauged', 'tied if not x is gauged', 'tied if x is gauged if y',
                     'tied if x is gauged and y is tied', 'tied if x is squashed(N[i])', 'C=() if x is tied'):
            with self.subTest(said), self.assertRaises(SyntaxError):
                Spec(properties=said)

    def test_it_is_of_a_return_and_names_an_argument(self):
        def of_an_argument(x: Annotated[Row, Spec(properties='tied if y is gauged')], y: Row): ...

        def a_limitation(x: Annotated[Row, Spec(limitations='tied if y is gauged')], y: Row): ...

        def no_such_argument(x: Row) -> Annotated[Row, Spec(properties='tied if y is gauged')]: ...

        def no_such_sizes(x: Row) -> Annotated[Row, Spec(properties='tied if x is minimal ranks(N[i])')]: ...

        for f, where in ((of_an_argument, 'x'), (a_limitation, 'x'), (no_such_argument, 'return'), (no_such_sizes, 'return')):
            with self.subTest(f.__name__), self.assertRaisesRegex(SyntaxError, r'%s, the annotation of %s: ' % (f.__name__, where)):
                signature_statements(f)


if __name__ == '__main__':
    unittest.main()
