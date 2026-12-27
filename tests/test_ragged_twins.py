# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform signature, its real slots counted, is its ragged twin's.

A uniform object is a ragged one stored with padding: where the ragged signature has the size ``n[i]``, the uniform one has the
mask ``mn[i]``, whose real slots number ``n[i]``. So counting the masks of a uniform signature, and leaving out its padded widths,
static shape and masks, gives the signature of the ragged function of the same name (``ut3_`` and ``t3_``, ``UT3Tangent`` and
``T3Tangent``, ...). A function of the supercores alone has no masks: every slot is real, so its width ``n`` is the ragged ``n[i]``; and
its argument ``cores`` is the one that the ragged function calls ``data`` or ``x``. The boundary legs are the exception: what closes one, or an open one as an axis, has the ragged leg's size
``r[0]`` and the uniform leg's padded width ``r``. Each difference is listed in ``ragged_twin_differences.json`` with its reason; to add one, write the reason.
"""
import json
import os
import re
import unittest

import _signature_comments as reader
from t3toolbox.backend.base.type_patterns import (Alternatives, Axes, Axis, Constant, Leaf, Parts, Sum, _length_text,
                                                  _term_text)

LISTED = os.path.join(os.path.dirname(__file__), 'ragged_twin_differences.json')
CLASSES = (('UniformTuckerTensorTrain', 'TuckerTensorTrain'), ('UT3Corewise', 'T3Corewise'), ('UT3', 'T3'))
FUNCTIONS = (('ut3_', 't3_'), ('utv_', 'tv_'), ('ufv_', 'fv_'))


def _counted(pattern):
    """The leaves of a pattern as text, each uniform array as the ragged sequence it stores."""
    body = pattern.body
    if isinstance(body, Parts):
        return [leaf for name, part in zip(body.names, body.patterns) if name not in ('shape', 'masks', 'mode_sizes')
                for leaf in _counted(part)]
    if isinstance(body, Alternatives):
        return [' | '.join(sorted(', '.join(_counted(member)) for member in body.members))]
    if isinstance(body, Constant):
        return [repr(body.value)]
    if isinstance(body, Leaf) and body.keyword == 'shape' and body.length is not None:
        def rank(axis):                                          # mn is of n; masks joined add, multiplied multiply
            if isinstance(axis, Sum):
                return Sum(tuple(tuple(map(rank, product)) for product in axis.products))
            return axis._replace(name=axis.name[1:]) if axis.name[0] == 'm' else axis
        def at_site(axis, k):                                    # the width n, or each of nx+ny, at site i; the third axis at bond i+1
            if isinstance(axis, Sum):
                return Sum(tuple(tuple(at_site(factor, k) for factor in product) for product in axis.products))
            return Axis(axis.name, ('i', int(k == 2))) if isinstance(axis, Axis) and axis.index is None else axis
        terms, slots = list(body.expr), (body.mask,) if body.mask is not None else body.real
        core = next((k for k in range(len(terms))[-2:][::-1] if isinstance(terms[k], Axes)), None)       # an open right leg follows the mode
        if slots:
            terms[core] = Axes(tuple(map(rank, slots)))
        elif core is not None:               # no masks: a width n is every n[i]; the third axis of a TT core is at bond i+1
            terms[core] = Axes(tuple(at_site(a, k) for k, a in enumerate(terms[core].axes)))
        kind = 'int, ' if 'int' in pattern.tags else ''
        return ['%slen=%s, elm_shape=%s' % (kind, _length_text(body.length), '+'.join(map(_term_text, terms)))]
    return [re.sub(r'(ragged or )?uniform, ', '', pattern.text)]


def _padded_legs(leaf):
    """A ragged leaf with its boundary legs as a uniform object has them: as wide as the padding."""
    leaf = re.sub(r'\[\((\w+)\[0\],\)\]', r'[(\1,) if left_open]', leaf)
    leaf = re.sub(r'\[\((\w+)\[d\],\)\]', r'[(\1,) if right_open]', leaf)
    return re.sub(r'\((\w+)\[([0d])\],(?:\)| (\w+)\[\2\]\))', lambda m: '(%s, %s)' % (m[1], m[3]) if m[3] else '(%s,)' % m[1], leaf)


def _twin(function):
    for uniform, ragged in CLASSES if '.' in function else FUNCTIONS:
        if function.startswith(uniform):
            return ragged + function[len(uniform):]
    return None


def differences():
    """{'function target': (uniform, counted; ragged)}, and the number of arguments and returns compared."""
    table = {}
    for c in reader.read_library():
        if c.cls == 'read' and c.case is None and c.patterns:
            table.setdefault(c.function, {}).setdefault(c.module, {})[c.target] = c
    found, compared = {}, 0
    for function, modules in table.items():
        twins = table.get(_twin(function), {})
        if len(modules) != 1 or len(twins) != 1:
            continue
        (mine,), (its,) = modules.values(), twins.values()
        if 'cores' in mine and 'cores' not in its and {'data', 'x'} & set(its):
            its = {**its, 'cores': its.get('data', its.get('x'))}
        for target in sorted(set(mine) & set(its)):
            uniform, ragged = ([_counted(p) for p in c[target].patterns] for c in (mine, its))
            if all(re.fullmatch(r'int, len=d(\+1)?, elm_shape=C', leaf) for leaves in uniform for leaf in leaves):
                continue                                         # ranks: counts per stack element here, integers there
            ragged = [[_padded_legs(leaf) for leaf in leaves] for leaves in ragged]
            compared += 1
            if uniform != ragged:
                found['%s %s' % (function, target)] = (uniform, ragged)
    return found, compared


class TestTheRaggedTwins(unittest.TestCase):

    def test_the_differences_are_the_listed_ones(self):
        found, compared = differences()
        self.assertGreater(compared, 600)
        with open(LISTED, encoding='utf-8') as f:
            listed = json.load(f)
        self.assertEqual([], ['%s\n    uniform, counted: %s\n    ragged:           %s' % ((k,) + found[k])
                              for k in sorted(set(found) - set(listed))], 'new differences: correct one, or list the reason')
        self.assertEqual([], sorted(set(listed) - set(found)), 'listed, and no longer different: take them off')
        self.assertEqual([], [k for k, reason in listed.items() if len(reason) < 10], 'without a reason')


if __name__ == '__main__':
    unittest.main()
