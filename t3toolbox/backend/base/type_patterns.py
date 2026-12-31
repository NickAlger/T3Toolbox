# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Type patterns: the language of the shapes written in a signature, and its parser ``match_types``.

A **type pattern** is the part of a type that Python's annotations cannot express, written formally::

    z: P⊗V_i*, len=d, elm_shape=F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]

a name (``z``), a space (``P⊗V_i*``), a body (a sequence of ``d`` arrays and the shape of the ``i``-th)
with its tags before it (none here), and a note after ``;``; several bodies joined by ``|`` are
alternatives. In a shape, a term outside parentheses is a **group** of zero or
more axes (``C``, ``W``), a name inside parentheses is one axis, ``N[i]`` is member ``i`` of a
**family** of sizes, and a bracketed term is present or absent as a **tag** of the call says.

:py:func:`match_types` takes a call's arguments with their patterns and solves for every name: the
number of modes ``d``, the stacks, each size. It returns them (a :py:class:`TypeMatch`), or refuses
with a message that names the argument. It is a parser: a function body uses what it returns.

    >>> import numpy as np
    >>> from t3toolbox.backend.base.type_patterns import match_types
    >>> cores = [np.zeros((7, 1, 4, 3)), np.zeros((7, 3, 5, 2))]
    >>> s = match_types('my_function', cores=(cores, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])'))
    >>> print(s['d'], s['C'], s['n'], s['r'])
    2 (7,) (4, 5) (1, 3, 2)

A signature carries its patterns in its annotations, ``Annotated[NDArray, Spec(shape='C+(a,)')]`` (or in a comment), and
``match_types(f, locals())``, the first statement of ``f``, reads them there (:py:func:`signature_patterns`).

The language, form by form, with examples: :doc:`/type_patterns`. The patterns of the library's own
objects (a T3, a frame, coordinates, the sampling data) are declared in
:py:mod:`t3toolbox.backend.algebra.algebra_types` and :py:mod:`t3toolbox.backend.sampling.sampling_types`.

A parsed pattern (:py:class:`TypePattern`) holds its body as plain named tuples, defined below:
``Leaf`` (one array, a sequence, or integers), ``Constant`` (``None`` or a string), ``Alternatives``,
``Parts`` (a tuple of named parts) and ``Given``; a shape is a tuple of the terms ``Group``, ``Axes``
(of ``Axis`` and ``Sum``), ``Whole`` and ``Bracket``.
"""
import collections
import collections.abc
import dataclasses
import functools
import inspect
import itertools
import math
import numbers
import operator
import re
import sys
import types
import typing as typ
import weakref
from fractions import Fraction

import numpy as np

__all__ = [
    'match_types',
    'Spec',
    'TypeMatch',
    'TypePattern',
    'type_pattern',
    'tuple_pattern',
    'signature_patterns',
    'class_pattern',
    'signature_statements',
    'real_masks',
    'masks_of_argument',
    'Statement',
    'Property',
    #
    'PROPERTIES',
    'SPACES',
    'STACKS',
    'JET_BLOCKS',
    'MODE_FAMILIES',
    'BOND_FAMILIES',
    'BOUNDARY_ARGUMENTS',
]


###############################################################################
# The vocabulary: the declared symbols of the language in this library.
###############################################################################

# The spaces, and the block of axes each occupies. Read by the reader of a pattern (a first field made of
# these is the space) and by the tools that compare a comment's space with its shape.
SPACES = {
    'P':       'the jets: a jet block (F, F_in[i]), one axis per jet variable',
    'P*':      'the dual of the jets: a jet block',
    'V_i':     'mode space i: the axis (N[i],)',
    'V_i*':    'the dual of mode space i: the axis (N[i],)',
    'X':       'the coordinates of a tangent or of a core direction: the core shapes',
    'X*':      'the dual of the coordinates: the core shapes',
    'Y':       'the dual of the measurements: the shape of z',
    'Y*':      'the measurements: the shape of z (probe P⊗V_i* per mode, apply P, entries ℝ)',
    'E':       'the ambient tensor space: the axes (N[0],...,N[d-1])',
    'E*':      'the dual of the ambient tensor space: the axes (N[0],...,N[d-1])',
    'ℝ':       'the numbers: no axes',
    'index^d': 'a grid point per sample: an integer per mode',
}

# The stacks, in the library's order W+K+C: samples, tangents at one base point, base points. Read by the tools
# that check the order; to the matcher they are groups like any other.
STACKS = ('W', 'K', 'C')

# The jet blocks. Read by the matcher: all jet blocks of one call have the same number of axes (every operand of a
# jet_contract has the same number of jet axes); their sizes may differ.
JET_BLOCKS = ('F', 'F_in')

# The library's family letters. Read by the reader, to refuse the glued spellings (Ni, r0) of these letters, and by
# the tools. The matcher derives whether a family has d or d+1 members from how the patterns index it, so that a
# renamed family (rx) or a user's own letters need no entry.
MODE_FAMILIES = ('N', 'n', 'nD', 'nU')
BOND_FAMILIES = ('r', 'rL', 'rR', 'rA', 'rB')

# The arguments that say whether an end of a chain is open, in the sampling functions (incoming_*) and in the others:
# open if and only if the value is 'open'. Read by the matcher, which sets the tags 'left_open' and 'right_open' from them. A bracketed leg with no guard, [(r[0],)] or
# [(r[d],)], is present exactly where its end is open.
BOUNDARY_ARGUMENTS = {'left_boundary': 'left', 'right_boundary': 'right', 'incoming_left': 'left', 'incoming_right': 'right'}

_DTYPE_KINDS = {'bool': 'b', 'int': 'iu', 'float': 'f'}     # a dtype tag -> the numpy dtype kinds it accepts
_TAG_WORDS = ('HOST', 'bool', 'int', 'float', 'ragged or uniform')   # in the order they are written
_EITHER = 'ragged or uniform'
_UNIFORM_FORM = "a uniform array states its own shape and which slots are real: shape='(d,)+C+(n, N)', real='(mn[i], N[i])'"
_KEYWORDS = ('shape', 'len', 'elm_shape', 'value', 'elm_value')
_NAME = r'[A-Za-z_][A-Za-z0-9_]*'


###############################################################################
# A parsed pattern: plain named tuples.
###############################################################################

class Axis(typ.NamedTuple):
    """One axis inside parentheses: ``5``, ``a``, ``N[i]``, ``r[i+1]``, ``r[0]``, ``r[d]``."""
    name:   typ.Union[str, int]                      # the size's name; an integer for a literal size
    index:  typ.Optional[typ.Tuple[str, int]] = None  # None: a plain size. A family member: ('i', 1) is [i+1],
                                                     #   ('d', -1) is [d-1], ('', 2) is [2]


class Sum(typ.NamedTuple):
    """One axis whose size is worked out from others: ``n[i]+ny[i]``, ``n[i]*ny[i]``, ``2*r[i]``. A sum of products of
    sizes. It is checked against the sizes found elsewhere, never solved for."""
    products:  typ.Tuple[typ.Tuple[Axis, ...], ...]
    name = index = None                              # not a size with a name of its own


class Group(typ.NamedTuple):
    """A block of zero or more axes with one name: ``C``, ``~C``, ``F_in[i]``."""
    name:      str
    per_mode:  bool = False    # F_in[i]: one block per mode
    loose:     bool = False    # ~C: each axis C's size or 1


class Axes(typ.NamedTuple):
    """A parenthesized term: ``(r[i], n[i], r[i+1])``, ``()``."""
    axes:  typ.Tuple[typ.Union[Axis, Sum], ...]


class Whole(typ.NamedTuple):
    """A whole family written out: ``(N[0],...,N[d-1])`` (``d`` axes) or ``(r[0],...,r[d])`` (``d+1`` axes)."""
    name:  str
    bond:  bool                # True: the last index is d, so d+1 members


class Bracket(typ.NamedTuple):
    """A term that is present or absent: a leg ``[(r[0],)]``, or a guarded term ``[W if not sum_over_samples]``."""
    term:     typ.Union[Group, Axes]
    guard:    typ.Optional[str] = None    # the tag that decides; None: a leg, decided by its end's tag
    negated:  bool = False                # 'if not'


class Leaf(typ.NamedTuple):
    """A body that is matched against one value: ``shape=``, ``len=, elm_shape=``, ``value=``, ``len=, elm_value=``,
    ``len=``. A ``shape=`` whose first axis is the modes, ``(d,)+C+(n, N)``, is a uniform array: its ``length`` is that
    axis and its ``expr`` the terms after it, where a size with no index is a padded width."""
    keyword:  str                                               # 'shape' | 'elm_shape' | 'value' | 'elm_value' | 'len'
    length:   typ.Optional[typ.Tuple[typ.Optional[str], int]]   # d+1 is ('d', 1); 3 is (None, 3); None without a length
    expr:     typ.Optional[typ.Tuple]                           # the terms; None for 'len'
    real:     typ.Optional[typ.Tuple] = None    # uniform: which slots of each last axis are real, for mode i: a mask,
                                                #   mr[i+1], masks joined (a Sum) or multiplied, or a size, N[i]
    mask:     typ.Union[None, Axis, Sum] = None                 # uniform: the mask that this array is


class Constant(typ.NamedTuple):
    """An alternative that is one value: ``None`` or a quoted string."""
    value:  typ.Optional[str]


class Object(typ.NamedTuple):
    """An alternative that is an object of a class whose fields state no types: taken as it is, checked by its reader."""
    cls:  type


class Alternatives(typ.NamedTuple):
    """Members joined by ``|``: each a pattern of its own (its tags and a ``Leaf``, ``Constant`` or ``Parts``)."""
    members:  typ.Tuple['TypePattern', ...]
    cls:      typ.Optional[str] = None  # the class whose object alone takes the ``Parts`` member, where another member
                                        #   takes a sequence; None: a tuple takes it


class Parts(typ.NamedTuple):
    """A tuple of named parts, each with a pattern of its own."""
    names:     typ.Tuple[str, ...]
    patterns:  typ.Tuple['TypePattern', ...]


class Given(typ.NamedTuple):
    """Documentation of a value passed as ``given``: ``F = order+1``."""
    name:   str
    prose:  str


@dataclasses.dataclass(frozen=True, eq=False)
class TypePattern:
    """One parsed type pattern. Made by :py:func:`type_pattern` from a string or by :py:func:`tuple_pattern` from
    parts; immutable, and one object per distinct ``text``, so it is compared and hashed by identity.

    - ``text``: the canonical spelling, which the messages show;
    - ``name``, ``space``, ``note``: those parts of the comment, or ``None``. The matcher stores and ignores them;
    - ``tags``: the words among ``HOST``, ``bool``, ``int``, ``float``, ``ragged or uniform``;
    - ``body``: a ``Leaf``, ``Constant``, ``Alternatives``, ``Parts`` or ``Given`` (named tuples of this module);
    - ``names``, ``families``, ``reads_values``, ``flags``: read off the body when the pattern is made, for the matcher.

    Examples
    --------
    >>> from t3toolbox.backend.base.type_patterns import type_pattern
    >>> p = type_pattern('z: P⊗V_i*, len=d, elm_shape=F+W+C+(N[i],); the value of a probe')
    >>> print(p.name, '|', p.space, '|', p.note)
    z | P⊗V_i* | the value of a probe
    >>> print(p.body.keyword, p.body.length, p.body.expr[0])
    elm_shape ('d', 0) Group(name='F', per_mode=False, loose=False)
    >>> print(p.renamed(N='M', C='S').text)
    z: P⊗V_i*, len=d, elm_shape=F+W+S+(M[i],); the value of a probe
    """
    text:          str
    name:          typ.Optional[str]
    space:         typ.Optional[str]
    tags:          typ.Tuple[str, ...]
    note:          typ.Optional[str]
    body:          typ.Union[Leaf, Alternatives, Parts, Given]
    names:         typ.Tuple[typ.Tuple[str, str], ...] = ()   # (name, 'group' | 'mode group' | 'size' | 'family')
    families:      typ.Tuple[typ.Tuple[str, int], ...] = ()   # the families indexed from d: (family, 1 if it
                                                              #   reaches member d, so d+1 members, else 0)
    reads_values:  bool = False                               # a value= body somewhere: the cache keys integers
    reads_masks:   bool = False                               # a mask somewhere: the cache keys its slots
    flags:         typ.Tuple[str, ...] = ()                   # the tags its guards read: [W if not sum_over_samples]

    def renamed(self, **letters: str) -> 'TypePattern':
        """This pattern with families, groups and sizes renamed throughout, parts included:
        ``T3.renamed(n='nx', r='rx')`` for a second operand. ``d`` and ``i`` keep their names. Renaming a name the
        pattern does not use, or to one it already uses, is a ``SyntaxError``."""
        key = (self, tuple(sorted(letters.items())))
        if key not in _PATTERNS:                     # remembered: a renaming written in a call costs a lookup
            _PATTERNS[key] = _renamed(self, letters)
        return _PATTERNS[key]

    def __repr__(self) -> str:
        return 'TypePattern(%r)' % self.text


@dataclasses.dataclass(frozen=True)
class TypeMatch:
    """What :py:func:`match_types` deduced from a call: four read-only mappings of plain values.

    - ``sizes``: every solved name. ``'d': 3``; a group, ``'C': (2,)``; a family, a tuple over its members,
      ``'N': (4, 5, 6)``, with ``None`` for a member that no argument shows (a family indexed from ``d`` has ``d``
      members, or ``d+1`` if it is indexed up to ``d``; another has those its arguments show); a group per mode,
      ``'F_in': ((2,), (2,), (1,))``; a block of adjacent groups that the arguments do not split, under its whole
      name, ``'W+K+C': (7, 2)``; a size at ``r[d]`` where ``d`` is not known, under ``'r[d]'``.
    - ``tags``: ``'left_open'``, ``'right_open'``, each flag given, and ``'form'`` (``'ragged'`` or ``'uniform'``).
    - ``pads``: for each argument with a uniform part, ``{family: padded width}``.
    - ``took``: for each argument (or part) whose pattern has alternatives, the text of the one it took.

    ``s[name]`` reads ``sizes``, then ``tags``. A name inside an unsplit block raises a ``ValueError`` that names
    the block; a name that nothing bound raises a ``KeyError`` that lists what was bound.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.base.type_patterns import match_types
    >>> s = match_types('f', x=(np.zeros((2, 3, 5)), 'shape=W+C+(a,)'), y=(np.zeros((3, 5)), 'shape=C+(a,)'),
    ...                 left_boundary=('open', "'open' | 'ones'"))
    >>> print(dict(s.sizes), dict(s.tags), dict(s.took))
    {'W': (2,), 'C': (3,), 'a': 5} {'left_open': True} {'left_boundary': "'open'"}
    >>> print(s['W'], s['left_open'])
    (2,) True
    """
    sizes:  typ.Mapping[str, typ.Any]
    tags:   typ.Mapping[str, typ.Any]
    pads:   typ.Mapping[str, typ.Mapping[str, int]]
    took:   typ.Mapping[str, str]

    def __getitem__(self, name: str):
        try:
            return self.sizes[name]
        except KeyError:
            pass
        if name in self.tags:
            return self.tags[name]
        for block in self.sizes:
            if '+' in block and name in block.split('+'):
                raise ValueError('%s is inside the block %s = %s: the arguments do not determine where the block '
                                 'splits. Read the block whole, or settle the split with a value in given.'
                                 % (name, block, self.sizes[block]))
        raise KeyError('%s was not bound by any argument; bound: %s'
                       % (name, ', '.join(list(self.sizes) + list(self.tags)) or 'nothing'))


###############################################################################
# Reading a pattern.
###############################################################################

def _declaration_error(text: str, what: str, token: typ.Optional[str] = None) -> SyntaxError:
    return SyntaxError('type pattern %r: %s%s' % (text, what, '' if token is None else ' (at %r)' % (token,)))


def _cut(s: str, separator: str) -> typ.Tuple[str, typ.Optional[str]]:
    """``(before, after)`` the first separator outside parentheses, brackets and quoted strings; ``after`` is None
    if there is none."""
    depth, k = 0, 0
    while k < len(s):
        ch = s[k]
        if ch in '\'"' and s.find(ch, k + 1) > 0:   # a quoted string: skip it
            k = s.find(ch, k + 1)
        elif ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        elif ch == separator and depth == 0:
            return s[:k].strip(), s[k + 1:].strip()
        k += 1
    return s.strip(), None


def _split_top(s: str, separator: str) -> typ.List[str]:
    """Split at every separator outside parentheses, brackets and quoted strings."""
    out = []
    while s is not None:
        field, s = _cut(s, separator)
        out.append(field)
    return out


_TOKEN = re.compile(r'\s*(\.\.\.|%s|\d+|[+\-~*()\[\],⊕⊗])' % _NAME)


def _tokens(expr: str, text: str) -> typ.List[typ.Optional[str]]:   # the tokens, then None for the end
    tokens, k, expr = [], 0, expr.strip()
    while k < len(expr):
        m = _TOKEN.match(expr, k)
        if m is None:
            raise _declaration_error(text, 'cannot read the shape', expr[k:])
        tokens.append(m.group(1))
        k = m.end()
    return tokens + [None]


def _is_name(token: typ.Optional[str]) -> bool:
    return token is not None and re.fullmatch(_NAME, token) is not None


def _expect(tokens, k: int, token: str, text: str) -> int:
    if tokens[k] != token:
        raise _declaration_error(text, 'expected %r' % token, tokens[k])
    return k + 1


def _read_axis(tokens, k: int, per_mode: bool, text: str) -> typ.Tuple[Axis, int]:
    token = tokens[k]
    if token is not None and token.isdigit():
        return Axis(int(token)), k + 1
    if not _is_name(token):
        raise _declaration_error(text, 'cannot read the axis', token)
    if tokens[k + 1] == '(':
        raise _declaration_error(text, 'a family is written with brackets, %s[i+1], not glued' % token, token + '(')
    if tokens[k + 1] != '[':
        if len(token) > 1 and token[-1] in 'i0d' and token[:-1] in MODE_FAMILIES + BOND_FAMILIES:
            raise _declaration_error(text, 'a family is written with brackets, %s[%s], not glued'
                                     % (token[:-1], token[-1]), token)
        return Axis(token), k + 1
    base, k = tokens[k + 2], k + 3
    if base == 'i' or base == 'd':
        if base == 'i' and not per_mode:
            raise _declaration_error(text, 'the index i is the position in a sequence: [i] needs len=..., elm_shape=',
                                     token + '[i')
        offset = 0
        if tokens[k] in ('+', '-') and (tokens[k + 1] or '').isdigit():     # [i+1], [d-1]
            offset, k = int(tokens[k] + tokens[k + 1]), k + 2
        return Axis(token, (base, offset)), _expect(tokens, k, ']', text)
    if base is not None and base.isdigit():
        return Axis(token, ('', int(base))), _expect(tokens, k, ']', text)
    raise _declaration_error(text, 'cannot read the index of %s' % token, base)


def _read_size(tokens, k: int, per_mode: bool, text: str, signs: str = '+*') -> typ.Tuple[typ.Union[Axis, Sum], int]:
    """One axis between commas: a size, or a sum of products of sizes. With ``signs='⊕⊗'``, a mask, or masks joined and
    multiplied."""
    axis, k = _read_axis(tokens, k, per_mode, text)
    products = [[axis]]
    while tokens[k] is not None and tokens[k] in signs:
        operation = tokens[k]
        axis, k = _read_axis(tokens, k + 1, per_mode, text)
        if operation == signs[0]:
            products.append([axis])
        else:
            products[-1].append(axis)
    return (axis if products == [[axis]] else Sum(tuple(map(tuple, products)))), k


def _read_axes(tokens, k: int, per_mode: bool, text: str) -> typ.Tuple[typ.Union[Axes, Whole], int]:
    """The term that starts with '(' at position k."""
    k, axes = k + 1, []
    while tokens[k] != ')':
        if tokens[k] == '...':                      # a whole family: (N[0],...,N[d-1]) or (r[0],...,r[d])
            last, k = _read_axis(tokens, _expect(tokens, k + 1, ',', text), False, text)
            if (len(axes) != 1 or axes[0].index != ('', 0) or last.name != axes[0].name
                    or last.index not in (('d', -1), ('d', 0)) or tokens[k] != ')'):
                raise _declaration_error(text, 'a whole family is written (N[0],...,N[d-1]) or (r[0],...,r[d])', '...')
            return Whole(last.name, last.index == ('d', 0)), k + 1
        axis, k = _read_size(tokens, k, per_mode, text)
        axes.append(axis)
        if tokens[k] != ')':
            k = _expect(tokens, k, ',', text)
    return Axes(tuple(axes)), k + 1


def _read_term(tokens, k: int, per_mode: bool, text: str) -> typ.Tuple[typ.Any, int]:
    token = tokens[k]
    if token == '(':
        return _read_axes(tokens, k, per_mode, text)
    if token == '~':
        if not _is_name(tokens[k + 1]):
            raise _declaration_error(text, '~ goes before a group', tokens[k + 1])
        return Group(tokens[k + 1], False, True), k + 2
    if token == '[':
        term, k = _read_term(tokens, k + 1, per_mode, text)
        guard, negated = None, False
        if tokens[k] == 'if':
            negated = tokens[k + 1] == 'not'
            guard, k = tokens[k + 1 + negated], k + 2 + negated
            if not _is_name(guard):
                raise _declaration_error(text, 'a guard is "if NAME" or "if not NAME"', guard)
        k = _expect(tokens, k, ']', text)
        is_leg = (isinstance(term, Axes) and len(term.axes) == 1 and term.axes[0].index in (('', 0), ('d', 0)))
        if guard is None and not is_leg:
            raise _declaration_error(
                text, 'a bracket with no guard must be a leg, [(r[0],)] or [(r[d],)]. A group that may be empty is '
                      'written plain (K, not [K]); a term that a flag decides writes its guard, [W if not flag]')
        if not isinstance(term, (Group, Axes)):
            raise _declaration_error(text, 'a bracket holds a group or a parenthesized term')
        return Bracket(term, guard, negated), k
    if token == '...':
        raise _declaration_error(text, 'the anonymous ... is not in the language: name the group (C, W, stack)', token)
    if token == '*':
        raise _declaration_error(text, '*G is not in the language: write the groups (K+C against C), or ~G', token)
    if not _is_name(token):
        raise _declaration_error(text, 'cannot read the term', token)
    if tokens[k + 1] == '[':                        # a group per mode: F_in[i]
        if tokens[k + 2] != 'i' or not per_mode:
            raise _declaration_error(text, 'a group per mode is written %s[i], inside len=..., elm_shape=' % token,
                                     token + '[')
        return Group(token, True, False), _expect(tokens, k + 3, ']', text)
    return Group(token, False, False), k + 1


def _read_expr(expr: str, per_mode: bool, text: str) -> typ.Tuple:
    tokens, terms, k = _tokens(expr, text), [], 0
    while True:
        term, k = _read_term(tokens, k, per_mode, text)
        terms.append(term)
        if tokens[k] is None:
            return tuple(terms)
        k = _expect(tokens, k, '+', text)


def _is_mask(axis) -> bool:
    """Whether an entry of ``real=`` names a mask, ``mr[i]``, and not a size, ``N[i]``: a mask's name begins with m."""
    return isinstance(axis.name, str) and axis.name[0] == 'm'


def _read_real(real: str, text: str) -> typ.Tuple:
    """``real='(mr[i], N[i])'``: for mode i, which slots of each of the last axes are real."""
    tokens, entries, k = _tokens(real, text), [], 1
    if tokens[0] != '(' or tokens[-2] != ')':
        raise _declaration_error(text, "real= is one entry for each of the last axes, in parentheses: real='(mn[i], N[i])'")
    while tokens[k] != ')':
        entry, k = _read_size(tokens, k, True, text, '⊕⊗')
        parts = list(itertools.chain(*entry.products)) if isinstance(entry, Sum) else [entry]
        if any(a.index is None or a.index[0] != 'i' for a in parts) or (len(parts) > 1 and not all(map(_is_mask, parts))):
            raise _declaration_error(text, 'an entry of real= is a mask, mn[i] (its name begins with m), masks joined or '
                                           'multiplied, mn[i]⊕mk[i], or a size, N[i]', _axis_text(entry, '⊕', '⊗'))
        entries.append(entry)
        if tokens[k] != ')':
            k = _expect(tokens, k, ',', text)
    return tuple(entries)


def _read_mask(value: str, text: str) -> typ.Union[Axis, Sum]:
    """``value='mr'`` beside a shape: the mask that the array is. ``mr`` is short for ``mr[i]`` at mode ``i``."""
    entry, k = _read_size(_tokens(value, text), 0, True, text, '⊕⊗')
    parts = list(itertools.chain(*entry.products)) if isinstance(entry, Sum) else [entry]
    if _tokens(value, text)[k] is not None or any(not _is_mask(a) or (a.index or 'i')[0] != 'i' for a in parts):
        raise _declaration_error(text, "beside a shape, value= says which mask the array is: value='mn', 'mn⊕mk', 'mr[i+1]'")
    whole = lambda a: a._replace(index=a.index or ('i', 0))
    return Sum(tuple(tuple(map(whole, p)) for p in entry.products)) if isinstance(entry, Sum) else whole(entry)


def _edges(expr: typ.Tuple) -> typ.Tuple:
    """The axes that ``real=`` speaks of: the last parentheses, before a leg in brackets, ``(N,)+[(r[d],)]``."""
    terms = expr[:-1] if isinstance(expr[-1], Bracket) else expr
    return terms[-1].axes if terms and isinstance(terms[-1], Axes) else ()


def _read_shape(shape: str, real: typ.Optional[str], mask: typ.Optional[str], text: str) -> Leaf:
    """``shape=``, with ``real=`` or a mask's ``value=`` beside it. The first axis is the modes if it is written ``d`` or
    ``d+1`` and others follow, or if there is a ``real=`` or a ``value=``."""
    first, rest = _cut(shape, '+')
    m = re.fullmatch(r'\(\s*(%s(?:\s*[+-]\s*\d+)?)\s*,\s*\)' % _NAME, first)
    if not rest and m and re.match(r'd\s*[+-]', m[1]) and not (real or mask):
        return Leaf('shape', _read_length(m[1], text), ())                         # d+1 numbers
    if not (rest and m and (real or mask or re.match(r'd\b', m[1]))):
        if real or mask:
            raise _declaration_error(text, "real=, or value= beside a shape, is of an array whose first axis is the modes: "
                                           "shape='(d,)+C+(n, N)'")
        return Leaf('shape', None, _read_expr(shape, False, text))
    expr = _read_expr(rest, True, text)
    last = _edges(expr)
    indexed = [a for t in expr if isinstance(t, Axes) for x in t.axes
               for a in (itertools.chain(*x.products) if isinstance(x, Sum) else (x,)) if a.index is not None]
    if indexed or any(isinstance(t, Whole) for t in expr):
        raise _declaration_error(text, 'the shape of an array whose first axis is the modes has padded widths, which are the '
                                       'same for every mode: n, not n[i]')
    if real is not None and len(_read_real(real, text)) != len(last) or mask is not None and len(last) != 1:
        raise _declaration_error(text, 'real= has one entry for each axis of the last parentheses, and a mask one axis there')
    return Leaf('shape', _read_length(m[1], text), expr, None if real is None else _read_real(real, text),
                None if mask is None else _read_mask(mask, text))


def _read_length(field: str, text: str) -> typ.Tuple[typ.Optional[str], int]:
    m = re.fullmatch(r'(%s|\d+)\s*(?:([+-])\s*(\d+))?' % _NAME, field.strip())
    if m is None:
        raise _declaration_error(text, 'cannot read the length', field)
    offset = int(m.group(3) or 0) * (-1 if m.group(2) == '-' else 1)
    return (None, int(m.group(1)) + offset) if m.group(1).isdigit() else (m.group(1), offset)


def _keyword(field: str) -> typ.Tuple[typ.Optional[str], str]:      # ('shape', 'K+C') for 'shape=K+C'
    m = re.match(r'(%s)\s*=\s*(.*)$' % _NAME, field, re.DOTALL)
    return (m.group(1), m.group(2)) if m else (None, field)


def _read_body(fields: typ.List[str], text: str) -> typ.Union[Leaf, Given]:
    """A body that is not a tuple of parts, from its fields."""
    keyword, rest = _keyword(fields[0])
    if keyword is not None and keyword not in _KEYWORDS and len(fields) == 1:
        return Given(keyword, rest.strip())
    if keyword == 'len':
        length = _read_length(rest, text)
        if len(fields) == 1:
            return Leaf('len', length, None)
        keyword, rest = _keyword(fields[1])
        if len(fields) == 2 and keyword in ('elm_shape', 'elm_value'):
            return Leaf(keyword, length, _read_expr(rest, True, text))
    elif len(fields) == 2 and keyword == 'shape' and _keyword(fields[1])[0] in ('real', 'value'):
        beside, said = _keyword(fields[1])
        return _read_shape(rest, *((said, None) if beside == 'real' else (None, said)), text)
    elif len(fields) == 1 and keyword in ('shape', None):
        return _read_shape(rest, None, None, text)
    elif len(fields) == 1 and keyword == 'value':
        return Leaf('value', None, _read_expr(rest, False, text))
    raise _declaration_error(text, 'cannot read the body: one of shape=, len=, len= with elm_shape= or elm_value=, '
                                   'value=, a tuple of parts, None, a quoted string', ', '.join(fields))


def _read_member(member: str, text: str, name=None, space=None, note=None) -> 'TypePattern':
    """One alternative, as a pattern of its own: ``None``, a quoted string, or ``[tags,] body``."""
    def constant(field):
        quoted = len(field) >= 2 and field[0] in '\'"' and field[-1] == field[0]
        return Constant(None) if field == 'None' else Constant(field[1:-1]) if quoted else None

    tags, fields = _read_tags(_split_top(member, ','), text)
    if not fields or not fields[0]:
        raise _declaration_error(text, 'there is no body')
    if tags and len(fields) == 1 and constant(fields[0]) is not None:
        raise _declaration_error(text, 'a tag goes inside the alternative it describes, after the |: None | %s, len=...'
                                 % ', '.join(tags), member)
    if len(fields) == 1 and constant(fields[0]) is not None:
        body = constant(fields[0])
    elif fields[0].startswith('(') and len(fields) > 1 and re.match(r'(each len\s*=|lens\s)', fields[1]):
        body = _read_parts(fields, tags, text)       # (names), each len=d, elm_shapes e, e
    else:
        body = _read_body(fields, text)
    return _make_pattern(name, space, tags, note, body, text)


def _read_tags(fields: typ.List[str], text: str) -> typ.Tuple[typ.Tuple[str, ...], typ.List[str]]:
    """The tag fields at the front; returns (tags in canonical order, the fields after them)."""
    tags = []
    while fields:
        words = [fields[0]] if fields[0] == 'ragged or uniform' else fields[0].split()
        if 'broadcast' in words:
            raise _declaration_error(text, 'the tag broadcast is not in the language: mark the group with ~',
                                     'broadcast')
        if 'uniform' in words and fields[0] != _EITHER:
            raise _declaration_error(text, 'there is no tag uniform: ' + _UNIFORM_FORM)
        if not words or any(word not in _TAG_WORDS for word in words):
            break
        tags, fields = tags + words, fields[1:]
    if len(tags) != len(set(tags)) or sum(tag in _DTYPE_KINDS for tag in tags) > 1:
        raise _declaration_error(text, 'the tags repeat or contradict each other', ', '.join(tags))
    return tuple(tag for tag in _TAG_WORDS if tag in tags), fields


def _read_space(field: str) -> typ.Optional[str]:
    words = field.split()
    if len(words) == 1 or (len(words) == 2 and words[1] == 'flipped'):
        if all(factor in SPACES for factor in words[0].split('⊗')):
            return ' '.join(words)
    return None


def type_pattern(
        text:  str,       # a pattern in the language: [name:] [space,] member | member ... [; note]
) -> TypePattern:
    """Read a type pattern from its text. A pattern that cannot be read raises ``SyntaxError`` naming the text and
    the token; the page :doc:`/type_patterns` states the language.

    Examples
    --------
    >>> from t3toolbox.backend.base.type_patterns import type_pattern
    >>> p = type_pattern("'open' | 'ones' | (r[0],) | C+(r[0],)")
    >>> print(p.text)
    'open' | 'ones' | shape=(r[0],) | shape=C+(r[0],)
    >>> type_pattern('shape=[K]+C')                                  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    SyntaxError: type pattern 'shape=[K]+C': a bracket with no guard must be a leg, [(r[0],)] or [(r[d],)]. ...
    """
    if text in _PATTERNS:
        return _PATTERNS[text]
    rest, note = _cut(text, ';')
    name, body_text = _cut(rest, ':')
    if body_text is None:                            # no colon: no name
        name, body_text = None, rest
    first, after = _cut(body_text, ',')
    space = _read_space(first)
    members = _split_top((after or '') if space else body_text, '|')
    if len(members) == 1:
        pattern = _read_member(members[0], text, name, space, note)
    else:                                            # each member is a pattern of its own, with its own tags
        body = Alternatives(tuple(_read_member(member, text) for member in members))
        pattern = _make_pattern(name, space, (), note, body, text)
    return _PATTERNS.setdefault(text, pattern)


def _read_parts(fields: typ.List[str], tags: typ.Tuple[str, ...], text: str) -> Parts:
    names = tuple(_split_top(fields[0][1:-1], ','))
    if not fields[0].endswith(')') or not all(_is_name(name) for name in names):
        raise _declaration_error(text, 'cannot read the names of the parts', fields[0])
    if fields[1].startswith('each'):
        lengths, rest = [_read_length(fields[1].split('=', 1)[1], text)] * len(names), fields[2:]
    else:
        lengths = [_read_length(field, text) for field in [fields[1][4:]] + fields[2:1 + len(names)]]
        rest = fields[1 + len(names):]
    if len(rest) != len(names) or len(lengths) != len(names) or not rest[0].startswith('elm_shapes'):
        raise _declaration_error(text, 'a tuple of %d parts states %d lengths (each len=, or lens) and, after '
                                       'elm_shapes, %d shapes' % (len(names), len(names), len(names)))
    exprs = [_read_expr(expr, True, text) for expr in [rest[0][len('elm_shapes'):]] + rest[1:]]
    return Parts(names, tuple(_make_pattern(None, None, tags, None, Leaf('elm_shape', length, expr), text)
                              for length, expr in zip(lengths, exprs)))


def tuple_pattern(
        **parts:  typ.Union[str, TypePattern],     # part name = its pattern, in the tuple's order; parts may nest
) -> TypePattern:
    """The pattern of a tuple of named parts, each part with a pattern of its own. For a tuple whose parts are of
    different sorts; a tuple of sequences of arrays is also written as one string,
    ``'(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])'``.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.base.type_patterns import match_types, tuple_pattern
    >>> BOX = tuple_pattern(corner='shape=(k,)', sides='value=(N[0],...,N[d-1])')
    >>> s = match_types('f', box=((np.zeros(2), (4, 5, 6)), BOX))
    >>> print(s['k'], s['d'], s['N'])
    2 3 (4, 5, 6)
    """
    patterns = tuple(type_pattern(p) if isinstance(p, str) else p for p in parts.values())
    return _make_pattern(None, None, (), None, Parts(tuple(parts), patterns), 'a tuple pattern')


# ---------------------------------------------------------------------------------------------- the canonical text

def _axis_text(axis: typ.Union[Axis, Sum], plus: str = '+', times: str = '*') -> str:
    if isinstance(axis, Sum):
        return plus.join(times.join(map(_axis_text, product)) for product in axis.products)
    if axis.index is None:
        return str(axis.name)
    base, offset = axis.index
    return '%s[%s]' % (axis.name, base + ('%+d' % offset if offset and base else str(offset) if not base else ''))


def _term_text(term) -> str:
    if isinstance(term, Group):
        return ('~' if term.loose else '') + term.name + ('[i]' if term.per_mode else '')
    if isinstance(term, Axes):
        return '(%s%s)' % (', '.join(_axis_text(axis) for axis in term.axes), ',' if len(term.axes) == 1 else '')
    if isinstance(term, Whole):
        return '(%s[0],...,%s[%s])' % (term.name, term.name, 'd' if term.bond else 'd-1')
    guard = '' if term.guard is None else ' if %s%s' % ('not ' if term.negated else '', term.guard)
    return '[%s%s]' % (_term_text(term.term), guard)


def _length_text(length: typ.Tuple[typ.Optional[str], int]) -> str:
    name, offset = length
    return str(offset) if name is None else name + ('%+d' % offset if offset else '')


def _body_text(body, tags: typ.Tuple[str, ...] = ()) -> str:
    if isinstance(body, Constant):
        return 'None' if body.value is None else repr(body.value)
    if isinstance(body, Object):
        return body.cls.__name__
    if isinstance(body, Given):
        return '%s = %s' % (body.name, body.prose)
    if isinstance(body, Alternatives):
        return ' | '.join('%s %s' % (body.cls, member.text) if body.cls and isinstance(member.body, Parts) else member.text
                          for member in body.members)
    if isinstance(body, Leaf) and body.keyword == 'shape' and body.length is not None:
        fields = ['shape=' + '+'.join(['(%s,)' % _length_text(body.length)] + list(map(_term_text, body.expr)))]
        if body.real is not None:
            fields.append('real=' + '(%s%s)' % (', '.join(_axis_text(a, '⊕', '⊗') for a in body.real), ',' if len(body.real) == 1 else ''))
        if body.mask is not None:                    # mr stands for mr[i]
            fields.append('value=' + _axis_text(body.mask, '⊕', '⊗').replace('[i]', ''))
        return ', '.join(fields)
    if isinstance(body, Leaf):
        fields = [] if body.length is None else ['len=' + _length_text(body.length)]
        if body.expr is not None:
            fields.append('%s=%s' % (body.keyword, '+'.join(map(_term_text, body.expr))))
        return ', '.join(fields)
    plain = all(isinstance(p.body, Leaf) and p.body.keyword == 'elm_shape' and p.tags == tags
                and p.name is p.space is p.note is None for p in body.patterns)
    if not plain:                                    # parts of different sorts: no string spelling; for messages
        return '(%s) with %s' % (', '.join(body.names),
                                 ', '.join('%s {%s}' % (n, p.text) for n, p in zip(body.names, body.patterns)))
    lengths = [_length_text(p.body.length) for p in body.patterns]
    lens = 'each len=' + lengths[0] if len(set(lengths)) == 1 else 'lens ' + ', '.join(lengths)
    return '(%s), %s, elm_shapes %s' % (', '.join(body.names), lens,
                                        ', '.join('+'.join(map(_term_text, p.body.expr)) for p in body.patterns))


def _leaves(body) -> typ.Iterator[Leaf]:
    """Every Leaf of a body, through parts and alternatives."""
    if isinstance(body, Leaf):
        yield body
    elif isinstance(body, (Alternatives, Parts)):
        for pattern in body.members if isinstance(body, Alternatives) else body.patterns:
            yield from _leaves(pattern.body)


def _terms(leaf: Leaf) -> typ.Iterator:
    """Every Group, Axis, Sum and Whole of a leaf's shape, the ones inside brackets included."""
    for term in leaf.expr or ():
        term = term.term if isinstance(term, Bracket) else term
        yield from (term.axes if isinstance(term, Axes) else (term,))


def _sizes(leaf: Leaf) -> typ.Iterator:
    """The terms of :py:func:`_terms`, each ``Sum`` by the sizes it is worked out from."""
    for term in _terms(leaf):
        yield from (itertools.chain(*term.products) if isinstance(term, Sum) else (term,))


def _sorts(member: 'TypePattern') -> typ.Tuple[str, ...]:
    """Which containers a member of alternatives takes: 'array' (one array or a number), 'sequence' (a tuple or a
    list); None, a string and an object of a class take neither."""
    body, tags = member.body, member.tags
    if isinstance(body, (Constant, Object)) or getattr(body, 'keyword', None) == 'shape':
        return () if isinstance(body, (Constant, Object)) else ('array',)
    if getattr(body, 'keyword', None) == 'elm_shape' and _EITHER in tags:
        return ('array', 'sequence')
    return ('sequence',)


_PATTERNS: typ.Dict[typ.Any, TypePattern] = {}  # the one table of patterns: one object per canonical text, found
                                                #   under that text, under each spelling it was read from, and
                                                #   under (pattern, renaming) for each renaming asked of it


def _nonempty(expr: typ.Tuple) -> typ.Tuple:
    """The terms of a shape without its empty ``()``, which has no axes: ``()`` and ``C+()`` are ``()`` and ``C``."""
    return tuple(term for term in expr if not (isinstance(term, Axes) and not term.axes))


def _make_pattern(name, space, tags, note, body, source: str) -> TypePattern:
    """The TypePattern of these parts, after the checks a declaration must pass (``source``: the text, for errors)."""
    fields = [space, ' '.join(tag for tag in tags if tag != _EITHER)]
    fields += [tag for tag in tags if tag == _EITHER] + [_body_text(body, tags)]
    text = ('%s: ' % name if name else '') + ', '.join(f for f in fields if f) + ('; %s' % note if note else '')
    if text in _PATTERNS:
        return _PATTERNS[text]
    leaves = list(_leaves(body))
    if _EITHER in tags and not any(leaf.keyword == 'elm_shape' for leaf in leaves):
        raise _declaration_error(source, 'ragged or uniform is for a body len=..., elm_shape=')
    if isinstance(body, Alternatives):
        members = body.members
        if any(isinstance(member.body, Given) for member in members) or len(set(members)) != len(members):
            raise _declaration_error(source, 'an alternative repeats, or is not a body')
        arrays = sorted((m for m in members if 'array' in _sorts(m)), key=lambda m: len(_nonempty(m.body.expr)))
        nested = all(m.body.keyword == 'shape' for m in arrays)
        exprs = [_nonempty(m.body.expr) for m in arrays]
        for short, long in zip(exprs, exprs[1:]):
            extra = long[:len(long) - len(short)]
            nested = nested and long[len(extra):] == short and len(extra) > 0 \
                and all(isinstance(term, Group) and not term.loose for term in extra)
        sequences = [m for m in members if 'sequence' in _sorts(m) and not (body.cls and isinstance(m.body, Parts))]
        if (len(arrays) > 1 and not nested) or len(sequences) > 1:
            raise _declaration_error(
                source, 'the alternatives cannot be told apart. At most one may be a sequence or a tuple of parts; of '
                        'two that are arrays, one must be the other with more leading groups: (r[0],) | C+(r[0],)')
    names, families = _names(body, source)           # a name used as two kinds, an index beyond d: refused here
    flags = dict.fromkeys(t.guard for leaf in leaves for t in leaf.expr or () if isinstance(t, Bracket) and t.guard)
    return _PATTERNS.setdefault(text, TypePattern(text, name, space, tags, note, body, names, families,
                                                  any(leaf.keyword in ('value', 'elm_value') for leaf in leaves),
                                                  any(leaf.mask is not None for leaf in leaves),
                                                  tuple(flags)))


def _names(body, source: str) -> typ.Tuple[typ.Tuple, typ.Tuple]:
    """The names a body uses, with the kind of each ('group', 'mode group', 'size', 'family'); and its families
    (and groups per mode) that are indexed from d, each with 1 if it reaches member d (d+1 members) and else 0."""
    kinds, reach = {}, {}

    def use(name, kind):
        if kinds.setdefault(name, kind) != kind:
            raise _declaration_error(source, 'the name %s is used both as a %s and as a %s' % (name, kinds[name], kind))

    for leaf in _leaves(body):
        per_mode = leaf.length is not None and leaf.length[0] == 'd'      # a sequence of d+k: [i+j] reaches d+k-1+j
        if leaf.length is not None and leaf.length[0] is not None:
            use(leaf.length[0], 'size')
        padded = leaf.keyword == 'shape' and leaf.length is not None      # its sizes are padded widths: names of their own
        for term in itertools.chain(_sizes(leaf), (a for a in leaf.real or () if isinstance(a, Axis) and not _is_mask(a))):
            far = None
            if padded and isinstance(term, Axis) and term.index is None:
                continue
            if isinstance(term, Group):
                use(term.name, 'mode group' if term.per_mode else 'group')
                far = min(leaf.length[1] - 1, 0) if term.per_mode and per_mode else None
            elif isinstance(term, Whole):
                use(term.name, 'family')
                use('d', 'size')
                far = 0 if term.bond else -1
            elif term.index is not None:
                use(term.name, 'family')
                base, offset = term.index
                if base == 'd':
                    use('d', 'size')
                far = leaf.length[1] - 1 + offset if base == 'i' and per_mode else offset if base == 'd' else None
            elif isinstance(term.name, str):
                use(term.name, 'size')
            if far is not None and far > 0:
                raise _declaration_error(source, 'the family %s is indexed beyond d' % term.name)
            if far is not None:
                reach[term.name] = max(reach.get(term.name, far), far)
    return tuple(kinds.items()), tuple((name, int(far == 0)) for name, far in reach.items())


def _letters(pattern: TypePattern) -> typ.Set[str]:
    """The names of a pattern: groups, sizes, families, and the padded widths of its uniform arrays."""
    widths = {a.name for leaf in _leaves(pattern.body) if leaf.length is not None for a in _sizes(leaf) if isinstance(a, Axis)}
    return {name for name, _ in pattern.names} | {name for name in widths if isinstance(name, str)}


def _renamed(pattern: TypePattern, table: typ.Dict[str, str]) -> TypePattern:
    used = _letters(pattern)
    for old, new in table.items():
        if old in ('d', 'i') or new in ('d', 'i') or not _is_name(new):
            raise _declaration_error(pattern.text, 'cannot rename %s to %s: d and i keep their names' % (old, new))
        if old not in used:
            raise _declaration_error(pattern.text, 'cannot rename %s: the pattern does not use it' % old)
        if new in used or list(table.values()).count(new) > 1:
            raise _declaration_error(pattern.text, 'cannot rename %s to %s: the name is taken' % (old, new))

    def axis_(axis):
        if isinstance(axis, Sum):
            return Sum(tuple(tuple(axis_(factor) for factor in product) for product in axis.products))
        if isinstance(axis.name, str) and axis.name[0] == 'm' and axis.name not in table and axis.name[1:] in table:
            return axis._replace(name='m' + table[axis.name[1:]])                # mn goes with n
        return axis._replace(name=table.get(axis.name, axis.name))

    def term_(term):
        if isinstance(term, Bracket):
            return term._replace(term=term_(term.term))
        if isinstance(term, Axes):
            return Axes(tuple(axis_(axis) for axis in term.axes))
        return term._replace(name=table.get(term.name, term.name))

    def body_(body):
        if isinstance(body, Leaf):
            length = body.length and (table.get(body.length[0], body.length[0]), body.length[1])
            return Leaf(body.keyword, length, body.expr and tuple(term_(term) for term in body.expr),
                        body.real and tuple(map(axis_, body.real)), body.mask and axis_(body.mask))
        if isinstance(body, Alternatives):
            return Alternatives(tuple(pattern_(member) for member in body.members), body.cls)
        if isinstance(body, Parts):
            return Parts(body.names, tuple(pattern_(p) for p in body.patterns))
        return body

    def pattern_(p):
        return _make_pattern(p.name, p.space, p.tags, p.note, body_(p.body), p.text)

    return pattern_(pattern)


###############################################################################
# Reading a signature.
###############################################################################

_BODIES = ('shape', 'elm_shape', 'value', 'elm_value')     # the fields of a Spec that say the axes, or the integers


@dataclasses.dataclass(frozen=True, repr=False)
class Spec:
    """What an array is, beside its Python type in an annotation: ``Annotated[NDArray, Spec(shape='C+(a, b)')]``. Each
    field is a string of the language (:doc:`/type_patterns`), given by name; most annotations need one to three.

    One of these says what it is:

    - ``shape``: the axes of one array, ``'K+C+(a, b)'``; alternatives are joined by ``|``, ``'(r[0],) | C+(r[0],)'``;
    - ``len`` and ``elm_shape``: a sequence of arrays, its length ``'d'`` and the axes of array ``i``,
      ``'C+(r[i], n[i], r[i+1])'`` (one array whose first axis is that sequence, where the Python type is one array);
    - ``value``: integers, as the sizes they are, ``'(N[0],...,N[d-1])'``;
    - ``len`` and ``elm_value``: a sequence of tuples of integers;
    - ``shape`` with ``real``: a uniform array, whose first axis is the modes. ``shape`` is the array's own,
      ``'(d,)+C+(r, n, r)'``, with the padded widths, and ``real`` says for mode ``i`` which slots of the last axes are real:
      ``'(mr[i], mn[i], mr[i+1])'``, a mask for each (its name begins with m), or a size, ``N[i]``, the first ``N[i]``;
    - ``shape`` with ``value``: a mask, ``Spec(tags='bool', shape='(d,)+C+(n,)', value='mn')``. Masks of one name are
      equal slot by slot; ``mn⊕mk`` are masks joined and ``mn⊗mk`` multiplied;
    - ``len`` alone: an ordered collection of which only the length is stated (a tuple, a list, a string, a range,
      an array of one axis or more; not a set or a generator);
    - ``name`` alone, beside a tuple of parts: the name of a part that is itself a tuple of parts,
      ``Annotated[Tuple[Annotated[...], Annotated[...]], Spec(name='masks')]``.

    The others are optional:

    - ``name``: what to call it. A part of an object needs one, ``'down'``: refusals name it, ``frame.down[1]``;
    - ``space``: the space it lives in, ``'X'``, ``'P⊗V_i*'``. Not used by the parser;
    - ``bounds``: ``'nD >= old_nD'``, of an argument: two sizes that the signature names, families entry by entry;
    - ``tied_by``: ``'g'``, of a sequence ``x`` (or an array whose first axis is one): ``x[i] = x[j]`` whenever ``g[i] = g[j]``, where ``g`` is the ``name`` of
      an argument, ``sharing: Optional[Annotated[Sequence, Spec(name='g', len='d')]]``. It says nothing where that is ``None``;
    - ``tags``: the dtype, ``'bool'``, ``'int'`` or ``'float'``; ``'HOST'``, a numpy array also under jax; or both.

    A ``Spec`` of the fields below says what holds of an object as a whole, and stands beside its class, or beside the
    ``Union`` of the ragged and the uniform class: ``Annotated['T3Tangent', Spec(frame='F', properties='orthonormal frame')]``.
    It has none of the fields above. :py:func:`match_types` checks what shapes and masks decide, and
    :py:func:`~t3toolbox.safety.check_numerical_properties` what needs the numbers:

    - ``frame``: a letter; objects with one letter are at one frame (a frame is itself);
    - ``point``: a letter; objects with one letter belong to one point. Stated only, not checked;
    - ``properties``: words from a closed list (:py:data:`PROPERTIES`), with commas between them; each may end in a
      condition, ``if entrywise``, ``if not entrywise``, or, on a return, ``if x``: it has the property if ``x`` has,
      and ``orthogonal(tt[0]) if x is orthogonal(tt[d-1])``: it has the first property if ``x`` has the second.
      On an argument it is what must hold, on a return what does;
    - ``limitations``: the same words, of an argument: what the implementation asks for and the mathematics does not.

    Beside the words, both take an equation on a group of axes, of an argument: ``C=()``, there is no such stack, with the same
    conditions, ``C=() if rtol``. It is a value that the shapes are matched with, and may stand beside any annotation.

    The Python type says the rest (:py:func:`signature_patterns`). Words on the letters (``n[i] = nD[i] + nU[i]``) are
    not type information: they go in a comment beside the annotation, or in the docstring. Fields that do not go
    together, or that cannot be read, raise ``SyntaxError`` when the object is made.

    Examples
    --------
    >>> from t3toolbox.backend.base.type_patterns import Spec
    >>> Spec(name='down', len='d', elm_shape='C+(nD[i], N[i])')
    Spec(name='down', len='d', elm_shape='C+(nD[i], N[i])')
    >>> Spec(elm_shape='C+(a,)')                                     # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    SyntaxError: Spec(elm_shape='C+(a,)'): elm_shape is of one member of a sequence: write its length too, len='d'. ...
    """
    name:       typ.Optional[str] = None
    space:      typ.Optional[str] = None
    tags:       typ.Optional[str] = None
    shape:      typ.Optional[str] = None
    len:        typ.Optional[str] = None
    elm_shape:  typ.Optional[str] = None
    value:      typ.Optional[str] = None
    elm_value:  typ.Optional[str] = None
    real:       typ.Optional[str] = None
    bounds:     typ.Optional[str] = None
    tied_by:    typ.Optional[str] = None
    frame:       typ.Optional[str] = None
    point:       typ.Optional[str] = None
    properties:  typ.Optional[str] = None
    limitations: typ.Optional[str] = None

    def __new__(cls, *args, **fields):
        if args:
            raise TypeError("the fields of a Spec are given by name, Spec(shape='C+(a,)'); got %r" % (args,))
        return super().__new__(cls)

    def __post_init__(self):
        if _is_statement(self):                      # refuses what cannot be read
            _read_statement(self)
        else:
            _spec_members(self)

    def __repr__(self) -> str:
        given = [(f.name, getattr(self, f.name)) for f in dataclasses.fields(self)]
        return 'Spec(%s)' % ', '.join('%s=%r' % pair for pair in given if pair[1] is not None)


###############################################################################
# What holds of an object as a whole: its frame, its point, its properties.
###############################################################################

#: The words of ``Spec(properties=)``. ``orthogonal(tt[i])``: every other core is orthogonal towards TT core ``i``, so
#: ``orthogonal(tt[d-1])`` is left-orthogonal form and ``orthogonal(tt[0])`` right-orthogonal form; ``orthogonal(tucker[i])``
#: likewise. ``tied``: tied within each sharing group, the Tucker factors of a point, or a vector. ``minimal ranks`` and
#: ``prefix masks`` (the real slots of every Tucker edge and interior bond come first; the slots of the two boundary legs are the
#: caller's, and not asked about) are read from shapes and masks, and so is ``squashed`` (both boundary legs have size 1, whichever
#: slot that is): :py:func:`match_types` checks them. These three are about ranks, which on the uniform layer the masks hold, so where the masks
#: are a value of their own the words stand on them. Minimal ranks depend on the mode sizes too: beside masks alone it is written
#: ``minimal ranks(N[i])``, with the name that the ``value=`` of a shape in the same signature gives them. A property is about the slots that ``real=`` names, and about every slot where
#: there is no ``real=`` (:py:func:`real_masks`). ``Spec(limitations=)`` has the same words. An equation on a group of axes, ``C=()``,
#: stands among the words in both.
PROPERTIES = ('orthonormal frame', 'orthogonal(tt[i])', 'orthogonal(tucker[i])', 'tied', 'gauged', 'minimal ranks',
              'minimal ranks(N[i])', 'prefix masks', 'squashed')

_STATEMENT = ('frame', 'point', 'properties', 'limitations')
_PROPERTY = re.compile(r'(?P<word>orthogonal\((?:tt|tucker)\[[\w+\- ]+\]\)|[a-z]+(?: (?!if )[a-z]+)*)(?:\((?P<sizes>\w+)\[i\]\))?'
                       r'(?: if (?P<negated>not )?(?P<condition>(?!not$)\w+)(?: is (?P<asked>.+))?)?')
_EQUATION = re.compile(r'(?P<word>(?P<group>\w+)=\(\))(?: if (?P<negated>not )?(?P<condition>(?!not$)\w+))?')


class Property(typ.NamedTuple):
    """One word of ``Spec(properties=)``, or one equation ``C=()``, with its condition if it has one."""
    word:       str
    condition:  typ.Optional[str] = None             # the name after ``if``: a flag, or an argument that has the property
    negated:    bool = False                         # ``if not``
    sizes:      typ.Optional[str] = None             # ``minimal ranks(N[i])``: the name of the mode sizes, 'N'
    group:      typ.Optional[str] = None             # ``C=()``: the group of axes that is empty, 'C'
    asked:      typ.Optional['Property'] = None      # ``P if x is Q``, of a return: Q, asked of ``x``. None: P itself, ``P if x``


class Statement(typ.NamedTuple):
    """What a signature says of an object as a whole."""
    frame:       typ.Optional[str]
    point:       typ.Optional[str]
    properties:  typ.Tuple[Property, ...]
    limitations: typ.Tuple[Property, ...] = ()       # of an argument: required by the implementation, not by the mathematics


def _is_statement(spec: Spec) -> bool:
    return any(getattr(spec, field) is not None for field in _STATEMENT)


@functools.lru_cache(maxsize=None)
def _read_statement(spec: Spec) -> Statement:
    """A ``Spec`` that speaks of an object as a whole, read. Raises ``SyntaxError``."""
    def refuse(what):
        raise SyntaxError('%r: %s' % (spec, what))

    if any(not isinstance(field, (str, type(None))) for field in dataclasses.astuple(spec)):
        refuse("each field is a string, as the language writes it: frame='F'")
    others = [f.name for f in dataclasses.fields(spec) if f.name not in _STATEMENT and getattr(spec, f.name) is not None]
    if others:
        refuse('frame, point, properties and limitations are of an object as a whole, and %s of an array: write a Spec for each'
               % ' and '.join(others))
    for field in ('frame', 'point'):
        letter = getattr(spec, field)
        if letter is not None and not letter.isidentifier():
            refuse("%s is a letter, %s='F'" % (field, field))
    def read_word(text):
        m = _PROPERTY.fullmatch(text)
        if (m and re.sub(r'\[.*\]', '[i]', m['word'])) not in PROPERTIES or m['sizes'] and m['word'] != 'minimal ranks':
            refuse('%r is not a property. The properties are %s, and a group of axes that is empty, "C=()"; one may end in a condition, "gauged if not entrywise"'
                   % (text, ', '.join(PROPERTIES)))
        return m

    def read(field):
        found = []
        for text in _split_top(field, ',') if field is not None else ():
            m = _EQUATION.fullmatch(text.strip())
            if m:
                found.append(Property(m['word'], m['condition'], bool(m['negated']), None, m['group']))
                continue
            m = read_word(text.strip())
            asked = None
            if m['asked'] is not None:
                q = read_word(m['asked'])
                if m['negated'] or q['condition'] is not None:
                    refuse('%r: after "if x is" stands one property, without a "not" or a condition of its own' % text.strip())
                asked = Property(q['word'], sizes=q['sizes'])
            found.append(Property(m['word'], m['condition'], bool(m['negated']), m['sizes'], None, asked))
        return tuple(found)

    return Statement(spec.frame, spec.point, read(spec.properties), read(spec.limitations))


def _without_statements(annotation, namespace: typ.Dict[str, typ.Any]):
    """An annotation without the ``Spec`` s that speak of an object as a whole: what the matcher reads."""
    origin, arguments = typ.get_origin(annotation), typ.get_args(annotation)
    if origin is typ.Annotated:
        base = _without_statements(arguments[0], namespace)
        kept = tuple(m for m in annotation.__metadata__ if not (isinstance(m, Spec) and _is_statement(m)))
        return typ.Annotated[(base,) + kept] if kept else _evaluated(base, namespace)
    if origin is typ.Union or (origin is tuple and Ellipsis not in arguments and arguments):
        stripped = tuple(_without_statements(a, namespace) for a in arguments)
        return annotation if all(a is b for a, b in zip(stripped, arguments)) else origin[stripped]
    return annotation


def _in_a_part(annotation, within: bool = False) -> bool:
    """Whether a ``Spec`` that speaks of an object as a whole stands inside a tuple of parts, where nothing would read it."""
    if within and any(isinstance(m, Spec) and _is_statement(m) for m in getattr(annotation, '__metadata__', ())):
        return True
    return any(_in_a_part(a, within or typ.get_origin(annotation) is tuple) for a in typ.get_args(annotation)
               if typ.get_origin(annotation) is not typ.Literal)


def _only_equations(spec: Spec) -> bool:
    statement = _read_statement(spec)
    return statement.frame is statement.point is None and all(p.group for p in statement.properties + statement.limitations)


def _statements(annotation, namespace) -> typ.List[typ.Tuple[typ.Tuple[type, ...], Statement]]:
    """(the classes, what is said of an object of one of them) for each ``Spec`` of an annotation that speaks of an
    object as a whole. Beside anything but classes and tuples of parts it holds equations alone, and the class is ``object``."""
    annotation = _evaluated(annotation, namespace)
    if typ.get_origin(annotation) is not typ.Annotated:
        return [found for member in _union_members(annotation) if member is not annotation
                for found in _statements(member, namespace)]
    specs = [m for m in annotation.__metadata__ if isinstance(m, Spec) and _is_statement(m)]
    if not specs:
        return _statements(typ.get_args(annotation)[0], namespace)
    classes = tuple(_evaluated(c, namespace) for c in _union_members(_evaluated(typ.get_args(annotation)[0], namespace)))
    if len(specs) == 1 and all(typ.get_origin(c) is tuple for c in classes) and specs[0].frame is specs[0].point is None:
        statement = _read_statement(specs[0])                                    # the data of an object, spelled out
        only_masks = all('bool' in (spec.tags or '') for c in classes for spec in _specs(c))
        for p in statement.properties + statement.limitations:
            if p.word == 'minimal ranks' and only_masks != (p.sizes is not None):
                raise SyntaxError('%r: masks alone have minimal ranks for some mode sizes, "minimal ranks(N[i])"; an object that has its shape, '
                                  '"minimal ranks"' % (specs[0],))
        return [((tuple, list), statement)]
    if len(specs) == 1 and _only_equations(specs[0]) and not all(isinstance(c, type) and dataclasses.is_dataclass(c) for c in classes):
        return [((object,), _read_statement(specs[0]))]
    if len(specs) > 1 or not all(isinstance(c, type) and dataclasses.is_dataclass(c) for c in classes):
        raise SyntaxError('%r stands beside a class, a Union of classes or (without a frame or a point) a tuple of parts, and once; the Python type beside it is %s'
                          % (specs[0], typ.get_args(annotation)[0]))
    return [(classes, _read_statement(specs[0]))]


def _letters_by_frame(choices, annotation, namespace: typ.Dict[str, typ.Any]):
    """The (class, pattern) pairs of an annotation, where an object at the frame ``F`` has its class's letters, and one at
    another frame ``G``, named by its class alone, letters of its own: ``nD_G``, ``rL_G``, ``mnD_G``. The two frames share
    ``d``, the mode sizes ``N`` and the stacks ``C`` and ``K``; where more differs, the shapes are written out."""
    frames = {cls: statement.frame for classes, statement in _statements(annotation, namespace) for cls in classes}
    out = []
    for cls, pattern in choices:
        frame = frames.get(cls)
        if frame not in (None, 'F') and pattern == class_pattern(cls):
            own = _letters(pattern) - {'d', 'N', 'C', 'K'}
            pattern = pattern.renamed(**{name: '%s_%s' % (name, frame) for name in own})
        out.append((cls, pattern))
    return out


def _above_minimal(fields: typ.Sequence, sharing: typ.Optional[typ.Sequence]) -> typ.Optional[str]:
    """The first rank of a T3, ``(tucker_cores, tt_cores)`` or ``(tucker_supercore, tt_supercore, shape, masks)``, that is larger
    than its neighbours allow, in words; ``None`` if its ranks are minimal. A boundary leg keeps its size, and bounds the
    ranks beside it. ``sharing``: a group label for each mode, the bounds of a shared Tucker rank add over its group."""
    if len(fields) == 2:
        N = [B.shape[-1] for B in fields[0]]
        n = [np.array(B.shape[-2]) for B in fields[0]]
        r = [np.array(G.shape[-3]) for G in fields[1]] + [np.array(G.shape[-1]) for G in fields[1][-1:]]
    elif any(_traced(mask) for mask in fields[3]):
        return None                                  # known at run time only
    else:
        N, (n, r) = fields[2], (np.asarray(mask).sum(axis=-1) for mask in fields[3])
    d = len(N)
    groups = [[j for j in range(d) if j == i or sharing is not None and sharing[j] == sharing[i]] for i in range(d)]
    for i in range(d):
        products = ' + '.join('r[%d]*r[%d]' % (j, j + 1) for j in groups[i])
        bounds = [('n[%d]' % i, n[i], 'N[%d]' % i, N[i]),
                  ('n[%d]' % i, n[i], products, sum(np.minimum(N[j], r[j] * r[j + 1]) for j in groups[i]))]
        if i > 0:
            bounds.append(('r[%d]' % i, r[i], 'n[%d]*r[%d]' % (i, i + 1), n[i] * r[i + 1]))
        if i < d - 1:
            bounds.append(('r[%d]' % (i + 1), r[i + 1], 'r[%d]*n[%d]' % (i, i), r[i] * n[i]))
        for name, rank, text, bound in bounds:
            above = np.ravel(rank > bound)
            if above.any():                          # shown for the first stack element that breaks it
                return '%s = %d is more than %s allows' % (name, np.ravel(rank)[np.argmax(above)], text)
    return None


def _wide_legs(fields: typ.Sequence, sharing=None) -> typ.Optional[str]:
    """Says which sizes the boundary legs of a T3 or a frame have, or of an object that holds a frame first; ``None`` if both
    are 1 (0 for a rank-0 end)."""
    if getattr(fields[0], 'dtype', None) == bool:                                 # masks alone
        fields = (None, None, None, fields)
    # an object that holds a frame first: a ragged frame is tuples of cores; a uniform one has six fields, its masks last (the six
    # Tucker cores of a T3 with d = 6 are arrays to the last)
    if isinstance(fields[0], (tuple, list)) and (isinstance(fields[0][0], (tuple, list))
                                                 or (len(fields[0]) == 6 and isinstance(fields[0][-1], (tuple, list)))):
        return _wide_legs(fields[0])
    first, last = (None, None) if fields[0] is None else (fields[1], fields[1]) if len(fields) == 2 or len(fields[3]) == 2 else (fields[2], fields[3])
    if len(fields) in (2, 4) and isinstance(first, (tuple, list)):                # ragged
        legs = first[0].shape[-3], last[-1].shape[-1]
    else:
        masks = fields[-1]                                                        # (mn, mr), or (mnD, mnU, mrL, mrR)
        if any(_traced(m) for m in masks):
            return None                                                           # known at run time only
        legs = tuple(int(np.asarray(m).sum(axis=-1).max(initial=0)) for m in (masks[1 if len(masks) == 2 else 2][0], masks[-1][-1]))
    return None if max(legs) <= 1 else 'its boundary legs have sizes %d and %d' % legs


def _with_gaps(fields: typ.Sequence, sharing=None) -> typ.Optional[str]:
    """Says that a mask of an interior edge of an object has a slot of padding before a real one; ``None`` if none has. The
    boundary legs are left out: rows ``0`` and ``d`` of a T3's TT masks, ``left[0]`` and ``right[d]`` of a frame's."""
    masks = [np.asarray(value) for value in fields if getattr(value, 'dtype', None) == bool and not _traced(value)]
    if len(masks) == 2:                                                           # (mn, mr)
        masks = [masks[0], masks[1][1:-1]]
    elif len(masks) == 4:                                                         # (mnD, mnU, mrL, mrR)
        masks = [masks[0], masks[1], masks[2][1:], masks[3][:-1]]
    if any(np.any(m[..., 1:] & ~m[..., :-1]) for m in masks):
        return 'a mask has a slot of padding before a real one'
    return next(filter(None, (_with_gaps(value) for value in fields if isinstance(value, (tuple, list)))), None)


# property -> (how a refusal says it, the function that says why an object has it not, or None)
_STRUCTURAL = {'minimal ranks': ('have minimal ranks', _above_minimal), 'prefix masks': ('have prefix masks', _with_gaps),
               'squashed': ('be squashed', _wide_legs)}


def real_masks(
        pattern:  'TypePattern',                                    # of an object given as its arrays, such as a T3's supercores
        call:     typ.Iterable[typ.Tuple['TypePattern', typ.Any]],  # the patterns of a call, each with its value; the masks are among them
) -> typ.Dict[str, typ.Tuple]:                                      # array's name -> the mask on each of its last axes, None on a mode axis
    """The masks that the ``real=`` of an object's arrays name, found by those names in the ``value=`` of the call's other arrays: which slots
    a property of the object is about. Empty where no array has a ``real=``: the property is then about every slot. A named mask that is
    not in the call raises ``LookupError``. An array of a part with parts of its own has the path as its name, ``'frame.left_tt_supercore'``.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.base.type_patterns import real_masks, tuple_pattern
    >>> CORES = tuple_pattern(tucker_supercore='shape=(d,)+C+(n, N), real=(mn[i], N[i])',
    ...                       tt_supercore='shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])')
    >>> MASKS = tuple_pattern(tucker_edge_mask='HOST bool, shape=(d,)+C+(n,), value=mn', tt_edge_mask='HOST bool, shape=(d+1,)+C+(r,), value=mr')
    >>> mn, mr = np.ones((3, 2), dtype=bool), np.ones((4, 5), dtype=bool)
    >>> found = real_masks(CORES, [(MASKS, (mn, mr))])
    >>> found['tucker_supercore'][0] is mn, found['tt_supercore'][0] is mr, found['tucker_supercore'][1]
    (True, True, None)
    """
    def name(slots):                                     # mn[i] and mn[i+1] are of one mask; a joined mask by the names joined
        return tuple(tuple(axis.name for axis in product) for product in slots.products) if isinstance(slots, Sum) else slots.name

    def is_size(slots):                                  # N[i], or a literal
        return isinstance(slots, Axis) and not str(slots.name).startswith('m')

    masks = {}

    def collect(pattern, value):
        body = pattern.body
        if isinstance(body, Parts) and isinstance(value, (tuple, list)) and len(value) == len(body.patterns):
            for part, v in zip(body.patterns, value):
                collect(part, v)
        elif isinstance(body, Alternatives):
            for member in body.members:
                collect(member, value)
        elif isinstance(body, Leaf) and body.mask is not None and getattr(body.mask, 'index', None) in (None, ('i', 0)):
            masks.setdefault(name(body.mask), value)
    for other, value in call:
        collect(other, value)

    found = {}

    def look_up(body, path):
        for part, p in zip(body.names, body.patterns) if isinstance(body, Parts) else ():
            look_up(p.body, path + part + '.')
            for slots in getattr(p.body, 'real', None) or ():
                if not is_size(slots) and name(slots) not in masks:
                    raise LookupError('real= of %s names the mask %s, and no array of the call is it' % (path + part, name(slots)))
                found.setdefault(path + part, []).append(None if is_size(slots) else masks[name(slots)])
    look_up(pattern.body, '')
    return {part: tuple(on_axes) for part, on_axes in found.items()}


def masks_of_argument(
        function:  typ.Callable,               # whose signature names the masks
        values:    typ.Mapping[str, typ.Any],  # its arguments: locals()
        argument:  str,                        # the name of the one whose masks are wanted
) -> typ.Optional[typ.Dict[str, typ.Tuple]]:   # as real_masks gives them; None where None was given for the masks: every slot is real
    """The masks on the arrays of one argument of a call, found among the other arguments as the signature says: :py:func:`real_masks`, for a
    call. The arrays and the masks may be fields of objects.

    Examples
    --------
    >>> import typing as typ
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.base.type_patterns import masks_of_argument
    >>> def f(x: ut3.UT3Supercores, masks: typ.Union[ut3.UT3Masks, None]): ...
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> found = masks_of_argument(f, dict(x=x, masks=masks), 'x')
    >>> print(found['tucker_supercore'][0] is masks.tucker_edge_mask, masks_of_argument(f, dict(x=x, masks=None), 'x'))
    True None
    """
    patterns, objects = _read_signature(function)

    def taken_apart(name):  # its pattern and its value, an object as the tuple of its fields
        value = values[name]
        obj, pattern = next((o for o in objects.get(name, ()) if isinstance(value, o[0].cls)), (None, patterns[name]))
        return pattern, value if obj is None else _fields_of(value, obj, name, name)
    try:
        return real_masks(taken_apart(argument)[0], [taken_apart(name) for name in patterns])
    except LookupError as e:
        named = {getattr(slots, 'name', None) for leaf in _leaves(taken_apart(argument)[0].body) for slots in leaf.real or ()}
        if any(values[name] is None and any(getattr(leaf.mask, 'name', None) in named - {None} for leaf in _leaves(p.body)) for name, p in patterns.items()):
            return None
        raise SyntaxError('%s, the annotation of %s: %s' % (function.__qualname__, argument, e)) from None


def is_asked_for(p: Property, names: typ.Mapping[str, typ.Any], who: str, argument: str) -> bool:
    """Whether the condition of a property of an argument holds: the value named after ``if`` is neither ``None`` nor
    ``False``."""
    if p.condition is None:
        return True
    if p.condition not in names:
        raise SyntaxError('%s, the annotation of %s: "%s if %s" names no argument' % (who, argument, p.word, p.condition))
    value = names[p.condition]
    return (value is not None and value is not False) != p.negated


def _check_structural_properties(function, values, fields: typ.Mapping[str, typ.Any], who: str, sizes: typ.Mapping[str, typ.Any]) -> None:
    """The properties and limitations of the arguments that shapes and masks decide (:py:data:`_STRUCTURAL`). ``fields``: the
    arguments, an object taken apart; ``sizes``: what the letters of the signature are in this call. An argument named ``sharing`` is
    the group label of each mode."""
    for name, found in signature_statements(function).items():
        for classes, statement in found if name in fields else ():
            for p in statement.properties + statement.limitations if isinstance(values[name], classes) else ():
                if p.word in _STRUCTURAL and is_asked_for(p, values, who, name):
                    must, why_not = _STRUCTURAL[p.word]
                    why = why_not(fields[name] if p.sizes is None else (None, None, sizes[p.sizes], fields[name]), values.get('sharing'))
                    if why is not None:
                        raise _Refusal(ValueError, (name,), '%s must %s%s: %s.' % (
                            name, must, ', a limitation of this implementation' if p in statement.limitations else '', why))


def empty_groups(
        function:  typ.Callable,
        values:    typ.Mapping[str, typ.Any],  # its arguments: locals()
        who:       str,                        # for a refusal
) -> typ.Dict[str, '_Source']:                 # group -> where the signature says so
    """The groups of axes that the equations of a signature, ``C=()``, say are empty in this call: of the arguments given, those whose
    condition holds."""
    empty = {}
    for name, found in signature_statements(function).items():
        value = values.get(name)
        for classes, statement in found if not isinstance(value, (str, type(None))) else ():
            for p in statement.properties + statement.limitations if isinstance(value, classes) else ():
                if p.group is not None and is_asked_for(p, values, who, name):
                    condition = '' if p.condition is None else ' if %s%s' % ('not ' if p.negated else '', p.condition)
                    kind = 'limitation' if p in statement.limitations else 'precondition'
                    empty.setdefault(p.group, _Source(name, '%s%s, a %s of %s' % (p.word, condition, kind, name), '', ''))
    return empty


_STATEMENTS: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()    # function -> what its signature states


def signature_statements(
        function:  typ.Callable,                     # a function, or a wrapper of one that has __wrapped__
) -> typ.Mapping[str, typ.Tuple[typ.Tuple[typ.Tuple[type, ...], Statement], ...]]:
    """What a signature says of its arguments and its return as whole objects, ``Spec(frame=, point=, properties=)``:
    parameter (``'return'`` for the return, ``'return[0]'`` for an element of a tuple) -> (the classes, the :py:class:`Statement`) for each class that has one of
    its own. A parameter of which nothing is said is left out. Read once per function.

    Examples
    --------
    >>> import t3toolbox.manifold as t3m
    >>> from t3toolbox.backend.base.type_patterns import signature_statements
    >>> for name, found in signature_statements(t3m.ManifoldGeometry.riesz).items():
    ...     print(name, [(statement.frame, [p.word for p in statement.properties]) for _, statement in found])
    g [('F', ['orthonormal frame'])]
    return [('F', ['gauged'])]
    """
    if function not in _STATEMENTS:
        inner = inspect.unwrap(function)
        found = {}
        for name, annotation in inner.__annotations__.items():
            try:
                if name == 'return' and typ.get_origin(annotation) is tuple:       # one entry for each element
                    for k, part in enumerate(typ.get_args(annotation)):
                        stated = tuple(_statements(part, inner.__globals__)) if part is not Ellipsis else ()
                        if stated:
                            found['return[%d]' % k] = stated
                    continue
                if name != 'return' and _in_a_part(_evaluated(annotation, inner.__globals__)):
                    raise SyntaxError('what holds of an object, and which groups are empty, stands beside the whole tuple and not beside a part of it')
                stated = tuple(_statements(annotation, inner.__globals__))
            except SyntaxError as e:
                raise SyntaxError('%s, the annotation of %s: %s' % (inner.__qualname__, name, e)) from None
            if stated:
                found[name] = stated
        for name, stated in found.items():
            said = [p for _, statement in stated for p in statement.properties + statement.limitations]
            for p in (p for p in said if p.asked is not None):
                if not name.startswith('return'):
                    raise SyntaxError('%s, the annotation of %s: "%s if %s is %s" is of a return; on an argument a property is what must hold'
                                      % (inner.__qualname__, name, p.word, p.condition, p.asked.word))
                if p.condition not in inspect.signature(inner).parameters:
                    raise SyntaxError('%s, the annotation of %s: "%s if %s is %s" names no argument'
                                      % (inner.__qualname__, name, p.word, p.condition, p.asked.word))
            for p in (q for p in said for q in (p, p.asked) if q is not None and q.sizes is not None):       # minimal ranks(N[i]): N is the name of a shape
                if not any((spec.value or '').startswith('(%s[0],' % p.sizes) for a in inner.__annotations__.values()
                           for spec in _specs(_evaluated(a, inner.__globals__))):
                    raise SyntaxError('%s, the annotation of %s: "minimal ranks(%s[i])", and no value of the signature is (%s[0],...,%s[d-1])'
                                      % (inner.__qualname__, name, p.sizes, p.sizes, p.sizes))
            groups = {p.group for p in said} - {None}
            if groups and name.startswith('return'):
                raise SyntaxError('%s, the annotation of %s: "%s=()" is of an argument; a return without the axes is written without the letter'
                                  % (inner.__qualname__, name, min(groups)))
            patterns, objects = _read_signature(inner) if groups else ({}, {})
            written = {used for p in [*patterns.values(), *(p for found_ in objects.values() for _, p in found_)] for used, kind in p.names
                       if kind in ('group', 'mode group')}
            if groups - written:
                raise SyntaxError('%s, the annotation of %s: "%s=()", and no argument of the signature has that group of axes'
                                  % (inner.__qualname__, name, min(groups - written)))
        _STATEMENTS[function] = types.MappingProxyType(found)
    return _STATEMENTS[function]


@functools.lru_cache(maxsize=None)                   # an object's parts are the same in many signatures
def _spec_members(
        spec:  Spec,
) -> typ.Tuple[TypePattern, ...]:
    """The alternatives that a ``Spec`` states, each a pattern of its own, without the name and the space: those are
    for the reader of the signature, and what a call is matched against has none. None for a name alone. Raises
    ``SyntaxError``."""
    def refuse(what):
        raise SyntaxError('%r: %s' % (spec, what))

    if any(not isinstance(field, (str, type(None))) for field in dataclasses.astuple(spec)):
        refuse("each field is a string, as the language writes it: len='3'")
    stated = [field for field in _BODIES if getattr(spec, field) is not None]
    if spec.bounds is not None and (not stated or not _BOUND.fullmatch(spec.bounds)):
        refuse("bounds= stands beside a shape or a value, and says that one named size is at least another: bounds='nD >= old_nD'")
    if spec.tied_by is not None and not (spec.tied_by.isidentifier() and (stated or spec.len)):
        refuse("tied_by= stands beside the type of a sequence, and is the name of the argument with a label for each member: tied_by='g', and Spec(name='g', len='d') there")
    mask = spec.value if stated == ['shape', 'value'] else None        # beside a shape, value= names a mask
    stated = ['shape'] if mask is not None else stated
    if spec.real is not None and (stated != ['shape'] or mask is not None):
        refuse("real= goes with the shape of an array of numbers: shape='(d,)+C+(n, N)', real='(mn[i], N[i])'")
    if mask is not None and 'bool' not in (spec.tags or '').split():
        refuse("value= beside a shape says which mask the array is: a mask has tags='bool'")
    if len(stated) > 1:
        refuse('%s do not go together: write one of %s' % (' and '.join(stated), ', '.join(_BODIES)))
    if not stated and spec.len is None and spec.name is not None and spec.space is None and spec.tags is None:
        return ()                                    # a name alone: of a tuple of parts, which state the rest
    if not stated and spec.len is None:
        refuse("it states no shape: write shape='...' for one array, len='d', elm_shape='...' for a sequence of arrays")
    keyword = stated[0] if stated else 'len'
    per_member = keyword in ('elm_shape', 'elm_value')
    if per_member and spec.len is None:
        refuse("%s is of one member of a sequence: write its length too, len='d'. One array is shape='...'" % keyword)
    if keyword in ('shape', 'value') and spec.len is not None:
        refuse("%s is of the whole, and has no len: write len='d', elm_%s='...' for a sequence" % (keyword, keyword))
    if spec.space is not None and _read_space(spec.space) is None:
        refuse('the space is not one of %s, nor a product P⊗V_i of them' % ', '.join(SPACES))
    tags, rest = _read_tags([spec.tags], repr(spec)) if spec.tags is not None else ((), [])
    if rest or _EITHER in tags:
        refuse("tags is 'HOST', one of 'bool', 'int', 'float', or both, 'HOST bool'")
    length = None if spec.len is None else _read_length(spec.len, repr(spec))
    if not stated:
        expressions = [None]
    else:
        texts = _split_top(spec.shape, '|') if keyword == 'shape' else [getattr(spec, keyword)]
        if 'None' in texts:
            refuse('None is said by the Python type, Union[None, Annotated[...]]')
        expressions = [_read_expr(text, per_member, repr(spec)) for text in texts] if keyword != 'shape' else texts
    bodies = [_read_shape(e, spec.real, mask, repr(spec)) if keyword == 'shape' else Leaf(keyword, length, e)
              for e in expressions]
    members = tuple(_make_pattern(None, None, tags, None, body, repr(spec)) for body in bodies)
    if len(members) > 1:
        _make_pattern(None, None, (), None, Alternatives(members), repr(spec))       # refused if not told apart
    return members


_BOUND = re.compile(r'(?P<large>%s) >= (?P<small>%s)' % (_NAME, _NAME))
_BOUNDS: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()    # function -> what signature_bounds returns


def signature_bounds(
        function: typ.Callable,                         # a function, or a wrapper of one that has __wrapped__
) -> typ.Tuple[typ.Tuple[str, str, str], ...]:          # (argument, A, B) for each bounds='A >= B' in its annotation
    """The bounds that a signature states, ``Spec(bounds='nD >= old_nD')``. Read once per function. Raises ``SyntaxError`` for one on a return, or for a
    name that is not a size of the arguments."""
    if function not in _BOUNDS:
        def stated(annotation):                         # in every part, whatever contains it
            for part in (*typ.get_args(annotation), *getattr(annotation, '__metadata__', ())):
                if not isinstance(part, Spec):
                    yield from stated(part)
                elif part.bounds is not None:
                    yield _BOUND.fullmatch(part.bounds)

        inner = inspect.unwrap(function)
        found = dict.fromkeys((name, m['large'], m['small']) for name, annotation in inner.__annotations__.items()
                              for m in stated(_evaluated(annotation, inner.__globals__)))
        patterns, objects = _read_signature(inner) if found else ({}, {})
        kinds = {used: kind for p in [*patterns.values(), *(p for choices in objects.values() for _, p in choices)] for used, kind in p.names}
        for name, large, small in found:
            if name == 'return' or (kinds.get(large), kinds.get(small)) not in (('size', 'size'), ('family', 'family')):
                raise SyntaxError("%s, the annotation of %s: bounds='%s >= %s' is of an argument, and compares two sizes, or two families, that the arguments name"
                                  % (inner.__qualname__, name, large, small))
        _BOUNDS[function] = tuple(found)
    return _BOUNDS[function]


def _check_bounds(function, sizes: typ.Mapping[str, typ.Any]) -> None:
    """``sizes``: what the letters of the signature are in this call. One that no argument given has is not compared."""
    for name, large, small in signature_bounds(function):
        a, b = sizes.get(large), sizes.get(small)
        if a is None or b is None:
            continue
        if isinstance(a, tuple) and len(a) != len(b):
            raise _Refusal(SyntaxError, (name,), '%s: bounds=%s >= %s compares %d entries with %d' % (name, large, small, len(a), len(b)))
        entries = [('', a, b)] if not isinstance(a, tuple) else [('[%d]' % i, *pair) for i, pair in enumerate(zip(a, b))]
        for at, x, y in entries:
            if x is not None and y is not None and x < y:
                raise _Refusal(ValueError, (name,), '%s: %s%s = %d is less than %s%s = %d   [bounds=%s >= %s]'
                               % (name, large, at, x, small, at, y, large, small))


class Tie(typ.NamedTuple):
    """One ``tied_by=`` of a signature: a sequence, and the labels that say which of its members are equal."""
    argument:  str                                      # that the sequence is in, or 'return'
    path:      typ.Tuple[typ.Union[int, str], ...]      # from its value to the sequence: positions in a tuple, fields of an object
    text:      str                                      # the sequence in a message, 'old_frame.down'
    labels:    str                                      # the argument with the labels


_TIES: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()      # function -> what signature_ties returns


def signature_ties(
        function: typ.Callable,                         # a function, or a wrapper of one that has __wrapped__
) -> typ.Tuple[Tie, ...]:
    """What a signature says is tied, ``Spec(tied_by='g')``, of its arguments and its return. Read once per function. Raises ``SyntaxError`` where not exactly
    one argument is a sequence of the name ``g``."""
    if function not in _TIES:
        inner = inspect.unwrap(function)

        def name_of(annotation):                        # that a part of a tuple gives itself
            return next((s.name for s in getattr(annotation, '__metadata__', ()) if isinstance(s, Spec) and s.name), None)

        def stated(annotation, path, text):             # (path, text, letter) in every part
            annotation = _evaluated(annotation, inner.__globals__)
            origin, parts = typ.get_origin(annotation), typ.get_args(annotation)
            if origin is typ.Annotated:
                fields = _object_class(annotation, inner.__globals__) is not None                      # a Spec of an object is of its field
                for spec in (s for s in annotation.__metadata__ if isinstance(s, Spec) and s.tied_by):
                    yield (path + tuple(spec.name.split('.')), '%s.%s' % (text, spec.name), spec.tied_by) if fields else (path, text, spec.tied_by)
                yield from stated(parts[0], path, text)
            elif origin is typ.Union:
                for part in parts:
                    yield from stated(part, path, text)
            elif origin is tuple and Ellipsis not in parts:
                for k, part in enumerate(parts):
                    name = name_of(part)
                    yield from stated(part, path + (k,), '%s.%s' % (text, name) if name else '%s[%d]' % (text, k))

        def named(annotation):                          # the names of the sequences that an argument is
            for spec in _specs(_evaluated(annotation, inner.__globals__)):
                if spec.name and spec.len:
                    yield spec.name

        found = [(name, *tie) for name, annotation in inner.__annotations__.items() for tie in stated(annotation, (), name)]
        ties = []
        for argument, path, text, letter in dict.fromkeys(found):
            labels = [name for name, annotation in inner.__annotations__.items() if name != 'return' and letter in named(annotation)
                      and typ.get_origin(_evaluated(annotation, inner.__globals__)) is not tuple]
            if len(labels) != 1:
                raise SyntaxError("%s, the annotation of %s: tied_by='%s', and %s of the arguments is a sequence of that name, Spec(name='%s', len='d')"
                                  % (inner.__qualname__, argument, letter, 'more than one' if labels else 'none', letter))
            ties.append(Tie(argument, path, text, labels[0]))
        _TIES[function] = tuple(ties)
    return _TIES[function]


def tied_members(
        value:   typ.Any,                               # what an argument or a return is
        tie:     Tie,
        labels:  typ.Optional[typ.Sequence],            # what the argument with the labels is
) -> typ.Iterator[typ.Tuple[int, int, typ.Any, typ.Any]]:
    """``(i, j, x[i], x[j])`` for each member ``j`` of the sequence with the label of an earlier one, ``i`` the first of them. None where there are no
    labels, or the value is not the sequence but another alternative of a ``Union``."""
    for key in tie.path:
        value = getattr(value, key, None) if isinstance(key, str) else value[key] if isinstance(value, (tuple, list)) and key < len(value) else None
    if labels is None or not (isinstance(value, (tuple, list)) or getattr(value, 'shape', ())):
        return
    labels = list(labels)
    if len(labels) != len(value):
        raise _Refusal(SyntaxError, (tie.argument,), '%s has %d members, and %s, which says which are tied, has %d' % (tie.text, len(value), tie.labels, len(labels)))
    for j, label in enumerate(labels):
        i = labels.index(label)
        if i < j:
            yield i, j, value[i], value[j]


def _check_ties(function, values: typ.Mapping[str, typ.Any]) -> None:
    """What can be read without the numbers of an array: tied arrays have equal shapes, and tied integers and masks are equal."""
    for tie in signature_ties(function):
        if tie.argument == 'return':
            continue
        for i, j, a, b in tied_members(values.get(tie.argument), tie, values.get(tie.labels)):
            array = hasattr(a, 'shape') and hasattr(b, 'shape')
            if array and a.shape != b.shape:
                what = 'have shapes %s and %s' % (tuple(a.shape), tuple(b.shape))
            elif array and (_dtype_kind(a) not in ('b', 'i', 'u') or _traced(a) or _traced(b) or np.array_equal(a, b)) or not array and a == b:
                continue
            else:
                what = 'are %s and %s' % ((np.asarray(a).astype(int).tolist(), np.asarray(b).astype(int).tolist()) if array else (a, b))
            raise _Refusal(ValueError, (tie.argument,), '%s: members %d and %d are tied by %s, and %s' % (tie.text, i, j, tie.labels, what))


_SIGNATURES: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()    # function -> (patterns, objects)


def _specs(annotation) -> typ.List[Spec]:
    """Every ``Spec`` in an annotation, in order."""
    if typ.get_origin(annotation) is typ.Annotated:
        return [spec for spec in annotation.__metadata__ if isinstance(spec, Spec)]
    return [spec for argument in typ.get_args(annotation) for spec in _specs(argument)]


def _evaluated(annotation, namespace: typ.Dict[str, typ.Any]):
    """An annotation as an object, where it is text: a quoted name (``'TuckerTensorTrain'``, a forward reference), or
    an annotation left as text by ``from __future__ import annotations``. A text that cannot be evaluated (a name that
    only a type checker imports) stays text, unless it writes a ``Spec``."""
    if isinstance(annotation, typ.ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        try:
            return eval(annotation, namespace)
        except Exception as e:                       # noqa: BLE001 (whatever evaluating it raises)
            if Spec.__name__ + '(' in annotation:
                raise SyntaxError('%s: %s' % (type(e).__name__, e)) from None
    return annotation


@functools.lru_cache(maxsize=None)                   # a class is read once
def _class_fields(cls: type) -> typ.Tuple[typ.Tuple[str, typ.Any], ...]:
    """(field, its annotation) of each field of a dataclass whose annotation states a type pattern, in the class's
    order: the parts of an object of the class. Empty for any other class."""
    if not dataclasses.is_dataclass(cls):
        return ()
    namespace = vars(sys.modules[cls.__module__])
    fields = [(f.name, _evaluated(f.type, namespace)) for f in dataclasses.fields(cls)]
    try:
        return tuple((name, annotation) for name, annotation in fields if _states_pattern(annotation, namespace))
    except SyntaxError as e:
        raise SyntaxError('%s, the annotation of a field: %s' % (cls.__qualname__, e)) from None


def _object_class(annotation, namespace) -> typ.Optional[type]:
    """The class that an annotation names, alone or in an ``Annotated``, if its fields state their types; else None."""
    if typ.get_origin(annotation) is typ.Annotated:
        annotation = typ.get_args(annotation)[0]
    annotation = _evaluated(annotation, namespace)
    return annotation if isinstance(annotation, type) and _class_fields(annotation) else None


def _states_pattern(annotation, namespace) -> bool:
    """Whether an annotation states a pattern: it writes a ``Spec``, or names a class whose fields state theirs."""
    return bool(_specs(annotation)) or any(_object_class(member, namespace) for member in _union_members(annotation))


def _union_members(annotation) -> typ.Tuple:
    return typ.get_args(annotation) if typ.get_origin(annotation) is typ.Union else (annotation,)


def _object_beside_sequence(annotation, namespace) -> typ.Optional[type]:
    """The class of a ``Union`` that joins one object with a sequence of arrays, ``Union[Annotated[Sequence[NDArray],
    ...], PackedVectors]``: an object is a tuple of parts, so the value's class says which of the two is meant. None
    for any other annotation."""
    members = _union_members(annotation)
    classes = [_object_class(member, namespace) for member in members]
    if sum(cls is not None for cls in classes) != 1:
        return None
    others = [pattern for member, cls in zip(members, classes) if cls is None
              for pattern in _annotation_members(member, namespace)]
    if any(isinstance(p.body, Parts) for p in others) or not any('sequence' in _sorts(p) for p in others):
        return None
    return next(cls for cls in classes if cls is not None)


def _annotation_pattern(annotation, namespace: typ.Optional[typ.Dict[str, typ.Any]] = None) -> TypePattern:
    """The pattern an annotation states. Its alternatives are in the order strings, ``None``, the rest, however the
    ``Union`` orders them. A class written as text is looked up in ``namespace``."""
    members = sorted(_annotation_members(annotation, namespace or {}),
                     key=lambda m: int(m.body.value is None) if isinstance(m.body, Constant) else 2)
    if len(members) == 1:
        return members[0]
    cls = _object_beside_sequence(annotation, namespace or {})
    return _make_pattern(None, None, (), None, Alternatives(tuple(members), cls and cls.__name__),
                         ' | '.join(m.text for m in members))


def _annotation_choices(annotation, namespace) -> typ.List[typ.Tuple[typ.Optional[type], TypePattern]]:
    """(class, pattern) for each class of an annotation whose fields state their types: the pattern of the annotation
    with the other such classes of its ``Union`` left out, since two objects are told apart by their class and not by
    their shapes. ``(None, pattern)`` where there is no such class."""
    members = _union_members(annotation)
    classes = [_object_class(member, namespace) for member in members]
    if not any(classes):
        return [(None, _annotation_pattern(annotation, namespace))]
    return [(cls, _annotation_pattern(typ.Union[tuple(m for m, other in zip(members, classes) if other in (None, cls))],
                                      namespace))
            for cls in classes if cls is not None]


def _annotation_members(annotation, namespace) -> typ.List[TypePattern]:
    """The alternatives of an annotation, each a pattern of its own."""
    origin, arguments, specs = typ.get_origin(annotation), typ.get_args(annotation), _specs(annotation)
    if annotation is None or annotation is type(None):
        return [type_pattern('None')]
    if origin is typ.Literal:
        return [type_pattern(repr(word)) for word in arguments]
    if annotation is int:                                        # beside a pattern in a Union: one integer
        return list(_spec_members(Spec(tags='int', shape='()')))
    if origin is typ.Union:
        return [member for argument in arguments for member in _annotation_members(argument, namespace)]
    if origin is tuple and Ellipsis not in arguments:            # a tuple of parts: each part says its name
        names = tuple(spec.name for spec in specs)
        if len(names) != len(arguments) or None in names or len(set(names)) < len(names):
            raise SyntaxError("each part of a tuple needs one Spec, with a name of its own, Spec(name='...', ...); the "
                              "names of these %d parts: %s" % (len(arguments), ', '.join(map(str, names))))
        parts = Parts(names, tuple(_annotation_pattern(argument, namespace) for argument in arguments))
        return [_make_pattern(None, None, (), None, parts, 'a tuple')]
    cls = _object_class(annotation, namespace)
    if cls is not None:                                          # an object: its parts are the class's fields
        fields = _class_fields(cls)
        if specs:                                                # its letters spelled out, one Spec for each field
            stated, names = {}, [name for name, _ in fields]
            for spec in specs:                                   # by the field's name, or a path into it
                head, _, rest = str(spec.name).partition('.')
                stated.setdefault(head, []).append(dataclasses.replace(spec, name=rest) if rest else spec)
            if sorted(stated) != sorted(names) or any(len(v) > 1 and not all(m.name for m in v) for v in stated.values()):
                raise SyntaxError('an object of %s whose letters are written out has one Spec for each of its fields, '
                                  'by name, or for a field with parts one for each part, by its path (frame.left): %s; '
                                  'got the names %s'
                                  % (cls.__name__, ', '.join(names), ', '.join(str(spec.name) for spec in specs)))
            module = vars(sys.modules[cls.__module__])
            fields = [(name, _respelled(name, field, stated[name], cls, module)) for name, field in fields]
        module = vars(sys.modules[cls.__module__])
        parts = Parts(tuple(name for name, _ in fields), tuple(_annotation_pattern(a, module) for _, a in fields))
        return [_make_pattern(None, None, (), None, parts, cls.__name__)]
    if origin is typ.Annotated and len(specs) == 1:
        members = _spec_members(specs[0])
        if not members and typ.get_origin(arguments[0]) is tuple and Ellipsis not in typ.get_args(arguments[0]):
            return _annotation_members(arguments[0], namespace)  # a tuple of parts and its name
        if not members:
            raise SyntaxError('%r: a name alone is of a tuple of parts, Tuple[Annotated[...], ...], each part with its '
                              'own Spec; the Python type beside it is %s' % (specs[0], arguments[0]))
        return [_in_container(member, arguments[0], specs[0]) for member in members]
    if dataclasses.is_dataclass(annotation):                     # a class that states no types on its fields
        return [_make_pattern(None, None, (), None, Object(annotation), annotation.__name__)]
    raise SyntaxError('%s states no pattern: it needs Annotated[..., Spec(...)], or a class whose fields state theirs'
                      % (annotation,))


def _respelled(name: str, field, specs: typ.List[Spec], cls: type, namespace):
    """A field's annotation with other ``Spec`` s beside its Python type: the field of an object whose letters are
    written out. A field of one Python type takes one ``Spec``, named as the field; a field with parts (an object, a
    tuple of parts) one for each of its parts, named by the path below the field."""
    paths = [spec.name for spec in specs]
    if paths == [name]:                                          # the field itself
        if typ.get_origin(field) is not typ.Annotated or len(_specs(field)) != 1:
            raise SyntaxError('the field %s of %s is an object or a tuple of parts: write one Spec for each of its '
                              'parts, by its path, %s.part' % (name, cls.__name__, name))
        return typ.Annotated[typ.get_args(field)[0], specs[0]]
    inner = _object_class(field, namespace)
    if inner is not None and all(paths):                         # an object inside: its letters by their paths
        return typ.Annotated[(inner,) + tuple(specs)]
    if typ.get_origin(field) is tuple and Ellipsis not in typ.get_args(field) and all(paths):   # a tuple of parts
        parts = typ.get_args(field)
        names = [_specs(part)[0].name for part in parts]
        if sorted(paths) != sorted(names):
            raise SyntaxError('a tuple of parts of %s has one Spec for each part, by its path: %s; got %s'
                              % (cls.__name__, ', '.join(names), ', '.join(paths)))
        by_name = {spec.name: spec for spec in specs}
        return typ.Tuple[tuple(typ.Annotated[typ.get_args(part)[0], by_name[name]] for part, name in zip(parts, names))]
    raise SyntaxError('the field %s of %s has no parts named %s' % (name, cls.__name__, ', '.join(map(str, paths))))


def _in_container(member: TypePattern, container, spec: Spec) -> TypePattern:
    """One alternative of a ``Spec``, against its Python type: ``len=, elm_shape=`` is of a sequence of arrays (ragged), or of
    a TypeVar, which stands for either form; one array states its own ``shape``."""
    sequence = (typ.get_origin(container) or container) in (tuple, list, collections.abc.Sequence)
    either = isinstance(container, typ.TypeVar)
    if member.body.keyword == 'shape' and (sequence or either):
        raise SyntaxError('%r: shape is of one array, and the Python type beside it is %s' % (spec, container))
    if member.body.keyword == 'elm_shape' and either:
        return _make_pattern(None, None, member.tags + (_EITHER,), None, member.body, repr(spec))
    if member.body.keyword == 'elm_shape' and not sequence:
        raise SyntaxError('%r: len= and elm_shape= are of a sequence of arrays, and the Python type beside it is %s; %s'
                          % (spec, container, _UNIFORM_FORM))
    return member


class _Object(typ.NamedTuple):
    """A parameter whose value is an object of a class (or may be): match_types matches the object's fields."""
    cls:     type
    alone:   bool                     # nothing else is allowed: any other value is refused
    fields:  typ.Tuple[typ.Tuple[str, typ.Optional['_Object']], ...]   # its parts in order: each field, and the
                                                                       #   object it holds if it holds one
    beside:  typ.Tuple[type, ...] = ()  # the other classes of its Union, each with its own _Object: named in a refusal
    marked:  bool = False             # its Union also takes a sequence: the fields go on as a _Fields, not a tuple


class _Fields(tuple):
    """The fields of an object whose ``Union`` also takes a sequence, which a plain tuple of them would be taken for."""


@functools.lru_cache(maxsize=None)                   # a class is read once
def _object_of(cls: type, alone: bool, beside: typ.Tuple[type, ...] = (), marked: bool = False) -> _Object:
    """An object of ``cls`` as match_types takes it apart: a field that holds an object of a class whose fields
    state their types (a tangent's frame) is taken apart in turn, also where its ``Union`` allows something else."""
    module = vars(sys.modules[cls.__module__])
    fields = []
    for field, annotation in _class_fields(cls):
        members = _union_members(annotation)
        inner = next((c for c in (_object_class(member, module) for member in members) if c is not None), None)
        fields.append((field, None if inner is None else _object_of(
            inner, len(members) == 1, (), _object_beside_sequence(annotation, module) is not None)))
    return _Object(cls, alone, tuple(fields), beside, marked)


def _method_class(function) -> typ.Optional[type]:
    """The class that defines a method, by its qualified name: ``TuckerTensorTrain`` for ``TuckerTensorTrain.inner``."""
    owner = None
    for part in function.__qualname__.split('.')[:-1]:
        owner = (function.__globals__ if owner is None else vars(owner)).get(part)
        if not isinstance(owner, type):
            return None
    return owner


def _read_signature(
        function:  typ.Callable,
) -> typ.Tuple[
    typ.Mapping[str, TypePattern],                                      # the patterns, by name
    typ.Mapping[str, typ.Tuple[typ.Tuple[_Object, TypePattern], ...]],  # the objects, by name: one for each class
]:
    if function not in _SIGNATURES:
        inner = inspect.unwrap(function)
        annotations, namespace = dict(inner.__annotations__), inner.__globals__
        first = next(iter(inspect.signature(inner).parameters), None)
        cls = _method_class(inner) if first == 'self' and 'self' not in annotations else None
        if cls is not None and _class_fields(cls):   # self: an object of its class, read from the class
            annotations = {'self': cls, **annotations}
        patterns, objects = {}, {}
        for name, annotation in annotations.items():
            if name == 'return':
                continue
            try:
                stated, annotation = annotation, _without_statements(_evaluated(annotation, namespace), namespace)
                if not _states_pattern(annotation, namespace) and name not in BOUNDARY_ARGUMENTS:
                    continue
                choices = _letters_by_frame(_annotation_choices(annotation, namespace), stated, namespace)
                patterns[name] = choices[0][1]
                if any(isinstance(term, Sum) for _, pattern in choices for leaf in _leaves(pattern.body)
                       for term in itertools.chain(_terms(leaf), leaf.real or (), (leaf.mask,))):
                    raise SyntaxError('a size worked out from others (n[i]+ny[i]) is for a return; in a parameter each '
                                      'size is a name')
                if choices[0][0] is not None:
                    members = _union_members(annotation)
                    classes = tuple(cls for cls, _ in choices)
                    marked = _object_beside_sequence(annotation, namespace) is not None
                    objects[name] = tuple(
                        (_object_of(cls, len(classes) == len(members), tuple(c for c in classes if c is not cls), marked),
                         pattern)
                        for cls, pattern in choices)
            except SyntaxError as e:
                raise SyntaxError('%s, the annotation of %s: %s' % (inner.__qualname__, name, e)) from None
        _SIGNATURES[function] = types.MappingProxyType(patterns), types.MappingProxyType(objects)
    return _SIGNATURES[function]


def signature_patterns(
        function:  typ.Callable,             # a function, or a wrapper of one that has __wrapped__ (functools.wraps)
) -> typ.Mapping[str, TypePattern]:          # parameter -> its pattern, in the signature's order
    """The type patterns in the annotations of a function's parameters, as :py:func:`match_types` reads them. A
    parameter whose annotation carries no pattern is left out.

    A :py:class:`Spec` in an ``Annotated`` states the shape, and the Python type beside it the rest:

    - ``Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(n[i],)')]`` is ragged; with a TypeVar, which
      stands for a sequence or one array, it is either.
    - ``Annotated[NDArray, Spec(shape='(d,)+C+(n,)', real='(mn[i],)')]`` is uniform: one array, its first axis the modes.
    - ``Union`` joins alternatives; ``None``, ``Literal['ones']`` and ``int`` (one integer: ``Spec(tags='int',
      shape='()')``) in it are alternatives too.
    - ``Tuple[A, B]`` is a tuple of parts, and each of its parts an ``Annotated`` whose ``Spec`` has a name.
    - A name elsewhere and a space are for the reader of the signature: the pattern returned has none.

    **Objects.** A dataclass may state its types once, on its fields:
    ``tucker_cores: Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]``. An object of it is a
    tuple of parts, one for each such field, named as the field:

    - the class's name alone, ``'TuckerTensorTrain'``, has the class's own letters;
    - ``Annotated['TuckerTensorTrain', Spec(name='tucker_cores', ...), Spec(name='tt_cores', ...)]`` has others, one
      ``Spec`` for each field, by name;
    - a method's ``self``, which has no annotation, is an object of the method's class;
    - a field that holds an object of such a class (a tangent's ``frame``) is a part with parts of its own;
    - in a ``Union`` of several such classes, ``Union['TuckerTensorTrain', 'UniformTuckerTensorTrain']``, the value's
      class says which is meant, and the value is matched against that one's pattern. The pattern returned here is that
      of the first.

    - in a ``Union`` with a sequence of arrays, ``Union[Annotated[Sequence[NDArray], ...], 'PackedVectors']``, likewise:
      an object of the class is matched against the class's pattern, and a tuple or a list against the sequence's. The
      same in a field of a class;
    - a class whose fields state no types, in a ``Union`` with patterns, ``Union[Literal['ones'], BoundaryMessage]``: an
      object of it passes as it is, and the function that reads it checks it.

    :py:func:`match_types` then takes the fields of the value, which must be an object of the class (also where the
    class stands in a ``Union`` with an array or ``None``: a tuple there is refused), and an object in a field apart in
    turn; a refusal names the path, ``v.frame.down_tucker_cores[1]``.
    In the annotation of a return the class's name alone has the class's letters too, the same sizes as ``self``; a result
    whose sizes are its own (a sum's ranks, an SVD's) has them written out.

    A boundary argument (``left_boundary``, ``right_boundary``) is read also where only ``'open'`` and ``'ones'`` are
    allowed, since its value sets a tag. The annotation of the return is not read: a call is not matched against it.

    The annotations are read once per function. One that cannot be read raises ``SyntaxError`` naming the function and
    the parameter.

    Examples
    --------
    >>> from typing import Annotated, Optional, Sequence
    >>> import numpy as np
    >>> from t3toolbox.backend.base.type_patterns import Spec, signature_patterns
    >>> def f(
    ...         cores:  Annotated[Sequence[np.ndarray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ...         v:      Optional[Annotated[np.ndarray, Spec(space='Y*', shape='C')]] = None,
    ...         rtol:   float = 0.0,
    ... ):
    ...     pass
    >>> for name, pattern in signature_patterns(f).items():
    ...     print(name, '|', pattern.text)
    cores | len=d, elm_shape=C+(r[i], n[i], r[i+1])
    v | None | shape=C
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> print(signature_patterns(t3.TuckerTensorTrain.norm)['self'].text)
    (tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
    """
    return _read_signature(function)[0]


@functools.lru_cache(maxsize=None)                   # a class is read once
def class_pattern(
        cls:  type,          # a dataclass whose fields state their types
) -> TypePattern:            # a tuple of parts, named as the fields
    """The type pattern of an object of ``cls``, read from the annotations of its fields, where the class states its
    types. For a constructor, which checks its fields one by one under their own names, and for a tree of objects; a
    method reads its ``self`` with :py:func:`match_types`.

    Examples
    --------
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.base.type_patterns import class_pattern
    >>> print(class_pattern(t3.TuckerTensorTrain).text)
    (tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
    """
    if not _class_fields(cls):
        raise TypeError('%s is not a dataclass whose fields state their types' % (cls,))
    return _annotation_pattern(cls, vars(sys.modules[cls.__module__]))


def _fields_of(value, obj: _Object, path: str, argument: str):
    """The fields of an object as the tuple its pattern matches, an object in a field taken apart in turn; another
    value where the annotation allows one. ``path`` is how a user writes the value, ``v.frame``."""
    if isinstance(value, obj.cls):
        fields = tuple(getattr(value, field) if inner is None else
                       _fields_of(getattr(value, field), inner, '%s.%s' % (path, field), argument)
                       for field, inner in obj.fields)
        return _Fields(fields) if obj.marked else fields
    if obj.alone or (isinstance(value, (tuple, list)) and not obj.marked):
        classes = ' or a '.join(c.__name__ for c in (obj.cls,) + obj.beside)
        kind = type(value)
        got = 'a %s.%s' % (kind.__module__, kind.__name__) if kind.__name__ in classes.split() else _describe(value)
        raise _Refusal(TypeError, (argument,), '%s must be a %s; got %s' % (path, classes, got))
    return value


###############################################################################
# Matching.
###############################################################################

class _Refusal(Exception):
    """An argument does not fit. Raised inside; ``match_types`` raises it as ``kind`` with the caller's name."""
    def __init__(self, kind, arguments: typ.Tuple, text: str):
        super().__init__(text)
        self.kind, self.arguments, self.text = kind, arguments, text


class _Source(typ.NamedTuple):
    """Where a value was read: for the messages."""
    argument:  typ.Optional[str]     # the top-level argument
    path:      str                   # as a person would write it: x.tucker_cores[1]
    has:       str                   # 'has shape (2, 4, 9)'
    text:      str                   # the pattern's text


class _Occurrence(typ.NamedTuple):
    """One shape to be matched against one list of terms: an array, an array of a sequence, or integers."""
    source:   _Source
    shape:    typ.Tuple[int, ...]    # the array's shape (a uniform array's without its mode axis), or the integers
    items:    typ.Tuple              # the pattern's terms, every bracket in or out: Axis, Group, Whole
    index:    typ.Optional[int]      # the position in a ragged sequence; None outside one
    uniform:  typ.Optional[int]      # for a uniform array, the length of its mode axis: its family axes are pads
    leaf:     typ.Optional[Leaf] = None    # for an array whose shape= has a mode axis: its pattern, its sizes are widths
    array:    typ.Any = None               # and the array, if it is a mask


_GIVEN = _Source(None, 'given', '', '')
_COUNTS = _Source(None, 'the counts of the arguments', '', '')


def _refused(
        refusal:  _Refusal,
        who:      str,                                  # the name the message starts with
        notes:    typ.Optional[typ.Mapping[str, str]],  # argument -> a sentence for its refusals
        hint:     typ.Optional[str] = None,             # a last line, on the order of the arguments
) -> Exception:                                         # the exception match_types raises
    """A refusal as the exception a user sees: the caller's name, the text, the notes of its arguments, the hint."""
    lines = ['%s: %s' % (who, refusal.text)]
    lines += ['    ' + (notes or {})[argument] for argument in dict.fromkeys(refusal.arguments)
              if argument in (notes or {})]
    return refusal.kind('\n'.join(lines + (['    ' + hint] if hint else [])))


def _describe(value) -> str:
    if value is None or isinstance(value, str):
        return 'None' if value is None else repr(str(value))
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        return 'one array of shape %s' % (tuple(value.shape),)
    if isinstance(value, (tuple, list)):
        return 'a %s of %d' % (type(value).__name__, len(value))
    name = type(value).__name__
    return '%s %s' % ('an' if name[:1] in 'aeiou' else 'a', name)


def _disagreement(label: str, new, old) -> _Refusal:
    """Two sightings of one name disagree: show both, presume neither."""
    width, has = max(len(new[1].path), len(old[1].path)), max(len(new[1].has), len(old[1].has))
    lines = ['%s and %s disagree on %s.' % (new[1].path, old[1].path, label)]
    for value, source in (new, old):
        lines.append(('    %-*s  %-*s  so %s = %s' % (width, source.path, has, source.has, label, value)
                      + ('   [%s]' % source.text if source.text else '')))
    return _Refusal(ValueError, (new[1].argument, old[1].argument), '\n'.join(lines))


def _bind(values: typ.Dict, key, value, source: _Source, label: typ.Optional[str] = None) -> None:
    """The first sighting of a name binds it and records where; a later one is compared."""
    known = values.setdefault(key, (value, source))
    if known[0] != value:
        raise _disagreement(label or (key[0] if key[1] is None else '%s[%d]' % key), (value, source), known)


def _read_given(given: typ.Mapping, kinds: typ.Dict[str, str]) -> typ.Dict:
    """The values of ``given`` as plain Python (integers, booleans, tuples of them), each of the sort that its name
    has in the patterns of the call."""
    def plain(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, numbers.Integral):
            return int(value)
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (tuple, list)):
            return tuple(plain(v) for v in value)
        raise _Refusal(TypeError, (), 'given[%r] must be static: an integer, a boolean or a tuple of them; got %s.%s'
                       % (name, _describe(value), ' Under jax.jit a size cannot be a traced value.' if _traced(value)
                          else ''))

    due = {'size': 'an integer', 'group': 'a tuple of integers', 'family': 'a tuple of integers',
           'mode group': 'a tuple of tuples of integers'}
    static = {}
    for name, value in given.items():
        static[name], kind = plain(value), kinds.get(name)
        tuples = static[name] if kind == 'mode group' and type(static[name]) is tuple else (static[name],)
        fits = type(static[name]) is int if kind == 'size' else all(
            type(t) is tuple and all(type(v) is int for v in t) for t in tuples)
        if kind is not None and not fits and type(static[name]) is not bool:      # a boolean is a tag: the caller's
            raise _Refusal(TypeError, (), 'given[%r] is %r, where the patterns use %s as a %s: %s is due'
                           % (name, static[name], name, kind, due[kind]))
    return static


@functools.lru_cache(maxsize=256)                     # asked of every jax array of every call
def _is_tracer(kind: type) -> bool:
    return any(cls.__name__.endswith('Tracer') for cls in kind.__mro__)


def _traced(value) -> bool:
    """Whether a value is a jax tracer: a value known only at run time under ``jax.jit``."""
    return _is_tracer(type(value))


def _integers(argument: str, path: str, value, items, index, text: str) -> _Occurrence:
    """The integers of a ``value=`` body, read as a shape: any sequence whose items are integers in the sense of
    ``operator.index`` (a tuple, a list, a range, a one-axis numpy or concrete jax integer array), not booleans."""
    if _traced(value):
        raise _Refusal(TypeError, (argument,), '%s is a traced value: under jax.jit a size cannot be traced; close '
                       'over it as a constant, or pass it as a static argument  [%s]' % (path, text))
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):          # an array: one axis of integers
        if len(value.shape) != 1 or np.dtype(value.dtype).kind not in 'iu':
            raise _Refusal(TypeError, (argument,), '%s must be a sequence of integers; got %s of dtype %s  [%s]'
                           % (path, _describe(value), np.dtype(value.dtype).name, text))
        value = np.asarray(value).tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, collections.abc.Sequence):
        raise _Refusal(TypeError, (argument,), '%s must be a sequence of integers; got %s  [%s]'
                       % (path, _describe(value), text))
    if any(_traced(v) for v in value):
        raise _Refusal(TypeError, (argument,), '%s holds a traced value: under jax.jit a size cannot be traced; close '
                       'over it as a constant, or pass it as a static argument  [%s]' % (path, text))
    integers = []
    for v in value:
        try:
            if isinstance(v, (bool, np.bool_)):
                raise TypeError
            integers.append(operator.index(v))
        except TypeError:
            raise _Refusal(TypeError, (argument,), '%s must be a sequence of integers; it holds %r, a %s  [%s]'
                           % (path, v, type(v).__name__, text)) from None
    if any(v < 0 for v in integers):
        raise _Refusal(ValueError, (argument,), '%s has a negative size: %s  [%s]' % (path, tuple(integers), text))
    integers = tuple(integers)
    return _Occurrence(_Source(argument, path, 'has the value %s' % (integers,), text), integers, items, index, None)


def _has_length(value) -> bool:
    """Whether a value is what ``len`` alone takes: an ordered collection with a length (a tuple, a list, a string,
    a range, an array of one axis or more), not a set, a mapping or a generator."""
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        return len(value.shape) > 0
    return isinstance(value, collections.abc.Sequence)


def _array_occurrence(argument: str, path: str, value, items, index, pattern: TypePattern) -> _Occurrence:
    """One array (or number) with its container and tags checked."""
    if isinstance(value, numbers.Number):
        shape, dtype = (), np.asarray(value).dtype
    elif hasattr(value, 'shape') and hasattr(value, 'dtype'):
        shape, dtype = tuple(value.shape), value.dtype
    else:
        raise _Refusal(TypeError, (argument,), '%s must be one array; got %s  [%s]'
                       % (path, _describe(value), pattern.text))
    for tag in pattern.tags:
        if tag == 'HOST' and _traced(value):
            raise _Refusal(TypeError, (argument,), '%s is a traced value, where a host (numpy) array is due: static '
                           'structure, a mask, cannot be traced under jax.jit; close over it as a constant and trace '
                           'only the data  [%s]' % (path, pattern.text))
        if tag == 'HOST' and not isinstance(value, (np.ndarray, np.generic, numbers.Number)):
            raise _Refusal(TypeError, (argument,), '%s must be a host (numpy) array; got a %s  [%s]'
                           % (path, type(value).__name__, pattern.text))
        if tag in _DTYPE_KINDS and dtype.kind not in _DTYPE_KINDS[tag]:
            raise _Refusal(ValueError, (argument,), '%s must have %s %s dtype; got %s  [%s]'
                           % (path, 'an' if tag == 'int' else 'a', tag, dtype, pattern.text))
    return _Occurrence(_Source(argument, path, 'has shape %s' % (shape,), pattern.text), shape, items, index, None)


def _decided(term: Bracket, tags: typ.Dict) -> typ.Tuple[str, typ.Optional[bool]]:
    """The tag a bracketed term reads, and whether the term is present (None: the call does not supply the tag). A
    leg, [(r[0],)] or [(r[d],)], reads its end's tag: it is present exactly where the end is open."""
    tag = term.guard or ('left_open' if term.term.axes[0].index == ('', 0) else 'right_open')
    return tag, tags[tag] != term.negated if isinstance(tags.get(tag), bool) else None


def _present(expr: typ.Tuple, tags: typ.Dict, text: str) -> typ.Tuple:
    """The terms of a shape with every bracket decided by the tags: a flat tuple of Axis, Group, Whole."""
    items = []
    for term in expr:
        if isinstance(term, Bracket):
            tag, present = _decided(term, tags)
            if present is None:
                supply = ('given={%r: ...}' % tag if term.guard else
                          'the argument %s_boundary, incoming_%s or given={%r: ...}' % (tag[:-5], tag[:-5], tag))
                raise _Refusal(SyntaxError, (), 'the pattern %r has the term %s, which reads the tag %s, and the '
                               'call does not supply it: it needs %s. This is a mistake in the function that '
                               'calls match_types, not in its caller.' % (text, _term_text(term), tag, supply))
            if not present:
                continue
            term = term.term
        items.extend(term.axes if isinstance(term, Axes) else (term,))
    return tuple(items)


def _carried(arguments: typ.Sequence, patterns: typ.Dict, tags: typ.Dict) -> str:
    """For a refusal: a line for each bracketed term that an argument's pattern has in this call, with its reason."""
    lines = []
    for argument in (a for a in arguments if a in patterns):
        for term in (term for leaf in _leaves(patterns[argument].body) for term in leaf.expr or ()):
            tag, present = _decided(term, tags) if isinstance(term, Bracket) else (None, False)
            if present:
                why = '%s is %s' % (tag, tags[tag])
                ends = [a for a, end in BOUNDARY_ARGUMENTS.items() if a in patterns and end == tag[:-5]]
                if term.guard is None and ends:
                    why = "%s is 'open'" % ends[0]
                lines.append('\n    %s, so %s carries %s%s'
                             % (why, argument, '' if term.guard else 'the leg ', _term_text(term.term)))
    return ''.join(dict.fromkeys(lines))


def _flatten(argument: str, path: str, value, pattern: TypePattern, leaves: typ.List, took: typ.Dict) -> None:
    """Step 1: the leaves of an argument along its tuple pattern, each (argument, path, value, pattern). Where a
    tuple of parts is one of several alternatives, a tuple or a list takes it; beside a sequence, an object does."""
    if isinstance(pattern.body, Alternatives) and isinstance(value, _Fields if pattern.body.cls else (tuple, list)):
        for member in (m for m in pattern.body.members if isinstance(m.body, Parts)):
            took[path], pattern = member.text, member
    if isinstance(pattern.body, Alternatives) and any(isinstance(m.body, Object) and isinstance(value, m.body.cls)
                                                      for m in pattern.body.members):
        took[path] = type(value).__name__
        return
    body = pattern.body
    if isinstance(body, Given):
        raise _Refusal(SyntaxError, (), 'the pattern %r of %s documents a value known beforehand; pass the value '
                       'itself: given={%r: ...}. (If a body was meant, its keywords are %s.)'
                       % (pattern.text, path, body.name, ', '.join(k + '=' for k in _KEYWORDS)))
    if not isinstance(body, Parts):
        leaves.append((argument, path, value, pattern))
        return
    if not isinstance(value, (tuple, list)) or len(value) != len(body.names):
        raise _Refusal(TypeError, (argument,), '%s must be a tuple (%s); got %s'
                       % (path, ', '.join(body.names), _describe(value)))
    for part, sub_pattern, part_value in zip(body.names, body.patterns, value):
        _flatten(argument, '%s.%s' % (path, part), part_value, sub_pattern, leaves, took)


def _by_sort(argument: str, path: str, value, pattern: TypePattern) -> typ.List[TypePattern]:
    """The members of a pattern that a value of this sort can take (the alternatives' rule, by sort)."""
    if isinstance(pattern.body, Leaf):
        return [pattern]
    members = getattr(pattern.body, 'members', (pattern,))
    leaves = [m for m in members if isinstance(m.body, Leaf)]
    if value is None or isinstance(value, str):
        fit = [m for m in members if m.body == Constant(value)]
    elif isinstance(value, (tuple, list)):
        fit = [m for m in leaves if 'sequence' in _sorts(m)]
    else:                                            # a value= member also takes a range or an integer array
        fit = [m for m in leaves if 'array' in _sorts(m)] or \
            [m for m in leaves if m.body.keyword == 'value' and (isinstance(value, range) or hasattr(value, 'dtype'))]
    lengths = [m for m in leaves if m.body.keyword == 'len']
    taken = fit if isinstance(value, str) else [m for m in fit if 'array' in _sorts(m) and _nonempty(m.body.expr)]
    if lengths and _has_length(value) and not taken:     # only a length: any ordered collection that a quoted
        fit = lengths                                    #   string, or an alternative with axes, does not take
    if not fit:
        raise _Refusal(TypeError, (argument,), '%s must be one of: %s; got %s'
                       % (path, pattern.text, _describe(value)))
    return fit


def _read_leaf(argument, path, value, pattern: TypePattern, tags, forms, occurrences, counts) -> None:
    """The occurrences and the counts of one leaf (a pattern whose body is a ``Leaf``), its containers checked."""
    leaf, text = pattern.body, pattern.text
    items = None if leaf.expr is None else _present(leaf.expr, tags, text)
    if leaf.keyword == 'shape':
        whole = _array_occurrence(argument, path, value, items, None, pattern)
        if leaf.length is not None:                  # its first axis is the modes
            if len(whole.shape) == 0:
                raise _Refusal(TypeError, (argument,), '%s must be one array whose first axis is the modes; got %s  [%s]'
                               % (path, _describe(value), text))
            counts.append((leaf.length, whole.shape[0], whole.source))
            whole = whole._replace(shape=whole.shape[1:], uniform=whole.shape[0], leaf=leaf,
                                   array=None if leaf.mask is None else value)
        occurrences.append(whole)
        return
    if leaf.keyword == 'value':
        occurrences.append(_integers(argument, path, value, items, None, text))
        return
    if leaf.keyword == 'len':
        if not _has_length(value):
            raise _Refusal(TypeError, (argument,), '%s must be an ordered collection with a length (a tuple, a list, '
                           'a string, a range, an array); got %s  [%s]' % (path, _describe(value), text))
        counts.append((leaf.length, len(value), _Source(argument, path, 'has %d members' % len(value), text)))
        return
    form = 'ragged'
    if leaf.keyword == 'elm_shape' and _EITHER in pattern.tags:
        form = forms[path] = 'ragged' if isinstance(value, (tuple, list)) else 'uniform'
    if form == 'uniform':                            # one array, its first axis the modes
        whole = _array_occurrence(argument, path, value, items, None, pattern)
        if len(whole.shape) == 0:
            raise _Refusal(TypeError, (argument,), '%s must be one array whose first axis is the modes (the uniform '
                           'form); got %s  [%s]' % (path, _describe(value), text))
        counts.append((leaf.length, whole.shape[0], whole.source))
        occurrences.append(whole._replace(shape=whole.shape[1:], uniform=whole.shape[0]))
        return
    if not isinstance(value, (tuple, list)):
        hint = ' One array is the uniform form.' if leaf.keyword == 'elm_shape' and hasattr(value, 'shape') else ''
        raise _Refusal(TypeError, (argument,), '%s must be a tuple or a list (one member per mode); got %s.%s  [%s]'
                       % (path, _describe(value), hint, text))
    counts.append((leaf.length, len(value), _Source(argument, path, 'has %d members' % len(value), text)))
    for i, member in enumerate(value):
        if leaf.keyword == 'elm_shape':
            occurrences.append(_array_occurrence(argument, '%s[%d]' % (path, i), member, items, i, pattern))
        elif leaf.keyword == 'elm_value':
            occurrences.append(_integers(argument, '%s[%d]' % (path, i), member, items, i, text))


# ---------------------------------------------------------------------------------------------- numbers of axes

@functools.lru_cache(maxsize=1024)
def _solve_lengths(
        rows:  typ.Tuple[typ.Tuple[typ.Tuple[int, ...], int], ...],   # (coefficients of the n unknowns, right side)
        n:     int,
) -> typ.Tuple[typ.Optional[int], ...]:                              # len=n: each unknown, None if not determined
    """Exact elimination over the rationals; remembered, since the same patterns on arrays of the same numbers of
    axes are one system. Raises ``ValueError`` for an inconsistent system, or a solution that is not a nonnegative
    integer."""
    mat = [[Fraction(c) for c in coefficients] + [Fraction(rhs)] for coefficients, rhs in rows]
    pivots, r = [], 0
    for c in range(n):
        pivot = next((i for i in range(r, len(mat)) if mat[i][c] != 0), None)
        if pivot is None:
            continue
        mat[r], mat[pivot] = mat[pivot], mat[r]
        mat[r] = [x / mat[r][c] for x in mat[r]]
        for i in range(len(mat)):
            if i != r and mat[i][c] != 0:
                k = mat[i][c]
                mat[i] = [x - k * y for x, y in zip(mat[i], mat[r])]
        pivots.append((r, c))
        r += 1
    if any(all(x == 0 for x in row[:n]) and row[n] != 0 for row in mat):
        raise ValueError('inconsistent')
    out = [None] * n
    for rr, cc in pivots:
        if all(mat[rr][j] == 0 for j in range(n) if j != cc):     # no free unknown in the row: determined
            if mat[rr][n].denominator != 1 or mat[rr][n] < 0:
                raise ValueError('inconsistent')
            out[cc] = int(mat[rr][n])
    return tuple(out)


def _solution(rows: typ.List) -> typ.Dict[str, typ.Optional[int]]:
    """The unknowns of rows ``(coefficients {name: c}, right-hand side, source)``, solved."""
    names = tuple(dict.fromkeys(name for row in rows for name in row[0]))
    matrix = tuple(dict.fromkeys((tuple(row[0].get(name, 0) for name in names), row[1]) for row in rows))
    return dict(zip(names, _solve_lengths(matrix, len(names))))


def _blame(rows: typ.List, kinds: typ.Dict[str, str]) -> _Refusal:
    """The system is inconsistent: the first argument that breaks it, against the one before it that settled the
    same unknown alone (both are shown), or else with what the ones before it settled together. An array is told how
    many axes its pattern needs (at least, while a group is not known), where that number shows what is wrong."""
    for k, (coefficients, rhs, source, fixed) in enumerate(rows):
        try:
            _solution(rows[:k + 1])
        except ValueError:
            if source is None or source is _GIVEN:
                break
            shape = source.has.startswith('has shape')
            alone = [row for row in rows[:k] if row[0] == coefficients and row[2] is not None and row[1] != rhs
                     and (row[2] is _GIVEN or row[2].has)]        # an equation, C=(), is told as what settled C
            if alone and list(coefficients.values()) == [1] and not (shape and rhs < 0):
                name = next(iter(coefficients))
                label = name if kinds.get(name) == 'size' else 'the number of axes of %s' % name
                return _disagreement(label, (rhs, source), alone[0][1:3])
            before = _solution(rows[:k])
            known = ['%s has %d %s' % (name, before[name], 'axis' if before[name] == 1 else 'axes')
                     if kinds.get(name, 'group') in ('group', 'mode group') else '%s = %d' % (name, before[name])
                     for name in coefficients if before.get(name) is not None]
            names = set(coefficients)
            for row in rows[:k] * k:                 # the unknowns tied to this argument's through earlier arguments
                names |= set(row[0]) if names & set(row[0]) else set()
            settled_by = dict.fromkeys(row[2].path.split('[')[0] for row in rows[:k]
                                       if row[2] is not None and names & set(row[0]))
            where = '%s (from %s)' % (' and '.join(known), ', '.join(settled_by)) if known else ''
            least = fixed + sum(c * before[name] for name, c in coefficients.items() if before.get(name) is not None)
            unknown = any(before.get(name) is None for name in coefficients)       # each a number of axes: >= 0
            if shape and (rhs + fixed < least or not unknown):
                return _Refusal(ValueError, (source.argument,), '%s %s: %d %s, where its pattern needs %s%d%s  [%s]'
                                % (source.path, source.has, rhs + fixed, 'axis' if rhs + fixed == 1 else 'axes',
                                   'at least ' if unknown else '', least, where and ': ' + where, source.text))
            what = 'the wrong number of axes' if shape else 'the wrong count'
            return _Refusal(ValueError, (source.argument,), '%s %s: %s for its pattern%s  [%s]'
                            % (source.path, source.has, what, where and ', where ' + where, source.text))
    return _Refusal(ValueError, (), 'the values in given contradict each other, or the jet blocks %s do not have one '
                    'number of axes' % ', '.join(JET_BLOCKS))


def _unsplit_blocks(occurrences, solved: typ.Dict[str, typ.Optional[int]]) -> typ.Optional[typ.List[typ.Tuple[str, ...]]]:
    """The runs of adjacent groups whose split is not determined, if each such group is always in the same run (all
    marked ~ or none): the blocks to carry whole. None if they are not such runs. A group known to be empty does not end a run."""
    runs, undetermined = set(), {name for name, n in solved.items() if n is None}
    for occurrence in occurrences:
        run = []
        for item in occurrence.items + (None,):
            if isinstance(item, Group) and item.name in undetermined and not item.per_mode:
                run.append(item)
            elif run and not (isinstance(item, Group) and solved[item.name] == 0):
                if len({g.loose for g in run}) > 1:
                    return None
                runs.add(tuple(g.name for g in run))
                run = []
    names = [name for run in runs for name in run]
    return sorted(runs) if len(names) == len(set(names)) and set(names) == undetermined else None


def _numbers_of_axes(occurrences, counts, static, kinds, beyond_d, empty) -> typ.Tuple[typ.Dict, typ.Dict]:
    """Step 3: the number of axes of every group and every length (``d``), from one exact linear system; never
    from sizes. Returns ``(solved, block_of)``: name -> integer, with an unsplit block under its whole name, and
    group -> the block it is inside."""
    rows = []         # (coefficients {name: c}, right-hand side, source, the axes or members of no unknown)
    for name, value in static.items():
        kind = kinds.get(name)
        if kind == 'size' and isinstance(value, int):
            rows.append(({name: 1}, value, _GIVEN, 0))
        elif kind == 'mode group' and len(value) > 0:
            rows.append(({name: 1}, len(value[0]), _GIVEN, 0))
        elif kind == 'group' or (name in JET_BLOCKS and kind is None):    # a jet block, even if no pattern names it
            rows.append(({name: 1}, len(value), _GIVEN, 0))
        if name in beyond_d:                         # a family indexed from d: it has d members, or d+1
            rows.append(({'d': 1}, len(value) - beyond_d[name], _GIVEN, 0))
    rows += [({name: 1}, 0, source, 0) for name, source in empty.items()]
    jets = [name for name in JET_BLOCKS if kinds.get(name, 'group' if name in static else None) is not None]
    rows += [({a: 1, b: -1}, 0, None, 0) for a, b in zip(jets, jets[1:])]
    for (name, offset), n, source in counts:         # a literal length is a row with no unknown
        rows.append(({name: 1} if name else {}, n - offset, source, offset))
    row_of = {}                                      # the arrays of one sequence share their terms, and so their row
    for occurrence in occurrences:
        items = occurrence.items
        if id(items) not in row_of:
            coefficients, fixed = {}, 0
            for item in items:
                if isinstance(item, Group):
                    coefficients[item.name] = coefficients.get(item.name, 0) + 1
                elif isinstance(item, Whole):
                    coefficients['d'] = coefficients.get('d', 0) + 1
                    fixed += item.bond
                else:
                    fixed += 1
            row_of[id(items)] = (coefficients, fixed)
        coefficients, fixed = row_of[id(items)]
        rows.append((coefficients, len(occurrence.shape) - fixed, occurrence.source,
                     fixed + (occurrence.uniform is not None)))   # a uniform array's mode axis is in its message
    block_of = {}
    try:
        solved = _solution(rows)
        undetermined = {name for name, n in solved.items() if n is None}
        blocks = _unsplit_blocks(occurrences, solved) if undetermined else None
        if blocks and all(len({row[0].get(name, 0) for name in block}) == 1 for row in rows for block in blocks):
            block_of = {name: '+'.join(block) for block in blocks for name in block}
            rows = [({block_of.get(name, name): c for name, c in row[0].items()},) + row[1:] for row in rows]
            solved = _solution(rows)
    except ValueError:
        raise _blame(rows, kinds) from None
    for name, block in list(block_of.items()):       # a block of no axes: each of its groups is (), and determined
        if solved[block] == 0:
            solved[name] = 0
            del block_of[name]
    if all(n is not None for n in solved.values()):
        return solved, block_of
    groups = sorted(name for name in undetermined if kinds.get(name) != 'size')
    sizes = sorted(undetermined - set(groups))
    what = ' and '.join((['the numbers of axes of %s' % ', '.join(groups)] if groups else []) + sizes)
    raise _Refusal(ValueError, (), 'the arguments do not determine %s. A value in given settles it: given={%r: ...}.'
                   % (what, (groups + sizes)[0]))


def _by_axes(argument: str, path: str, value, members, pattern: TypePattern, tags, solved) -> TypePattern:
    """Step 4: among array alternatives, the first whose number of axes fits, with the groups as solved. An axis at
    a fixed place, ``r[d]``, is one axis whatever ``d`` is; only a whole family needs ``d``."""
    occurrence = _array_occurrence(argument, path, value, (), None, members[0])
    needs = []
    for member in sorted(members, key=lambda m: len(_nonempty(m.body.expr))):
        items = _present(member.body.expr, tags, member.text)
        unknown = [it.name for it in items if isinstance(it, Group) and solved.get(it.name) is None]
        if unknown or (solved.get('d') is None and any(isinstance(it, Whole) for it in items)):
            raise _Refusal(ValueError, (argument,), '%s %s, and which of %s it is depends on %s, which the other '
                           'arguments do not determine. A value in given settles it.'
                           % (path, occurrence.source.has, pattern.text,
                              'the number of axes of %s' % ', '.join(unknown) if unknown else 'd'))
        need = sum(solved[it.name] if isinstance(it, Group) else solved['d'] + it.bond if isinstance(it, Whole) else 1
                   for it in items)
        if need == len(occurrence.shape):
            return member
        needs.append('%d for %s' % (need, member.text))
    raise _Refusal(ValueError, (argument,), '%s %s: %d axes, where its pattern needs %s  [%s]'
                   % (path, occurrence.source.has, len(occurrence.shape), ', '.join(needs), pattern.text))


# ---------------------------------------------------------------------------------------------- sizes

def _bind_sizes(occurrence: _Occurrence, solved, block_of, values, pads, widths, wide, loose, later, sums) -> None:
    """Step 5, for one occurrence: walk its shape along its terms; the first sighting of a name binds it."""
    source, shape, index, position, k = occurrence.source, occurrence.shape, occurrence.index, 0, 0
    items = occurrence.items
    while k < len(items):
        item = items[k]
        if isinstance(item, Axis):
            size = shape[position]
            if item.index is None and isinstance(item.name, int):
                if size != item.name:
                    raise _Refusal(ValueError, (source.argument,),
                                   '%s %s: axis %d is %d, where its pattern says %d  [%s]'
                                   % (source.path, source.has, position, size, item.name, source.text))
            elif item.index is None and occurrence.leaf is not None:
                wide.append((item.name, size, source))      # compared after every true size: those say what is wrong
            elif item.index is None:
                _bind(values, (item.name, None), size, source)
            elif occurrence.uniform is not None and item.index[0] == 'i':      # a padded axis of a uniform array
                _bind(pads, (source.argument, item.name), size, source,
                      'the padded width of %s in %s' % (item.name, source.argument))
            elif item.index[0] == 'd' and solved.get('d') is None:     # d is not known here: bound after the walk
                later.append((item, size, source))
            else:
                base, offset = item.index
                member = offset + (index if base == 'i' else solved['d'] if base == 'd' else 0)
                if member < 0:
                    raise _Refusal(SyntaxError, (), 'the pattern %r indexes the family %s below 0'
                                   % (source.text, item.name))
                _bind(values, (item.name, member), size, source)
            position, k = position + 1, k + 1
        elif isinstance(item, Sum):                  # checked when every size is known
            if occurrence.uniform is None or not any(axis.index for axis in itertools.chain(*item.products)):
                sums.append((item, index, position, source, shape[position],       # a padded width is no such sum
                             values if occurrence.leaf is None else widths))
            position, k = position + 1, k + 1
        elif isinstance(item, Whole):
            for member in range(solved['d'] + item.bond):
                _bind(values, (item.name, member), shape[position + member], source)
            position, k = position + solved['d'] + item.bond, k + 1
        else:
            name = block_of.get(item.name, item.name)
            run = 1
            if item.name in block_of:                # an unsplit block is matched whole, and the empty groups in it with it
                run += next(j for j, other in enumerate(items[k:]) if getattr(other, 'name', None) == name.split('+')[-1])
            got = shape[position:position + solved[name]]
            if item.loose:
                loose.append((name, got, source))
            elif not item.per_mode:
                _bind(values, (name, None), got, source)
            else:                                    # a group per mode; on a uniform array, the same for every mode
                for member in ([index] if occurrence.uniform is None else range(occurrence.uniform)):
                    _bind(values, (name, member), got, source)
            position, k = position + solved[name], k + run


def _check_sums(sums, d) -> None:
    """Each axis that is a sum or a product of sizes, against those sizes."""
    def size(axis, index, values):
        if isinstance(axis.name, int):
            return axis.name
        base, offset = axis.index or (None, None)
        member = None if base is None else offset + {'i': index, 'd': d, '': 0}[base]
        return values.get((axis.name, member), (None,))[0]

    for item, index, position, source, got, values in sums:
        products = [[size(axis, index, values) for axis in product] for product in item.products]
        if any(n is None for product in products for n in product):
            unknown = [_axis_text(a) for p in item.products for a in p if size(a, index, values) is None]
            raise _Refusal(ValueError, (source.argument,), '%s: the arguments do not determine %s, which the size %s is '
                           'worked out from  [%s]' % (source.path, unknown[0], _axis_text(item), source.text))
        due = sum(map(math.prod, products))
        if got != due:
            raise _Refusal(ValueError, (source.argument,), '%s %s: axis %d is %d, where its pattern says %s = %s = %d  [%s]'
                           % (source.path, source.has, position, got, _axis_text(item),
                              '+'.join('*'.join(map(str, product)) for product in products), due, source.text))


def _bind_loose(loose, values) -> None:
    """``~G``: each axis G's size or 1. With no plain G anywhere, G is its ~ sightings broadcast together, as numpy
    broadcasts: they must agree up to 1."""
    together = {}
    for name, got, source in loose:
        known = values.get((name, None)) or together.get(name)
        if known is None:
            together[name] = (got, source)
        elif (name, None) in values and any(a != b and a != 1 for a, b in zip(got, known[0])):
            raise _Refusal(ValueError, (source.argument, known[1].argument),
                           '%s %s: its axes %s are %s, where each must be 1 or its size in %s = %s (from %s)  [%s]'
                           % (source.path, source.has, '+'.join('~' + g for g in name.split('+')), got, name, known[0],
                              known[1].path, source.text))
        elif any(a != b and a != 1 and b != 1 for a, b in zip(got, known[0])):
            raise _disagreement('~' + name, (got, source), known)
        elif (name, None) not in values:
            together[name] = (tuple(b if a == 1 else a for a, b in zip(known[0], got)), source)
    values.update({(name, None): entry for name, entry in together.items()})


class _MaskAt(typ.NamedTuple):
    """The mask of one edge, a row of an array of masks, read when it is asked for."""
    array: typ.Any
    mode: int

    @property
    def shape(self) -> typ.Tuple[int, ...]:
        return tuple(self.array.shape[1:])

    @property
    def traced(self) -> bool:
        return _traced(self.array)

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self.array)[self.mode]


def _bind_masks(occurrences, values) -> typ.Dict:
    """Step 5, the masks: one name is one pattern of slots at each member, compared along the stacks they share. Returns
    name -> {member: (the mask there, where it was read)}. The values are read only where there is something to compare them with, since
    those of a mask on a GPU have to be waited for. A traced mask has none: of it the shape and the dtype are checked, no more."""
    def bind(entry, mode, mask, source):
        kept, known = known_masks.setdefault(entry.name, {}).setdefault(mode + entry.index[1], (mask, source))
        if kept is not mask:
            differ(entry, mode, mask, source, kept, known)

    def differ(entry, mode, mask, source, due, known):
        if mask.traced or due.traced:                # their widths are compared as sizes
            return
        mask, due = mask.values, due.values
        try:
            equal = np.array_equal(*np.broadcast_arrays(mask, due))
        except ValueError:                           # of other widths
            equal = False
        if not equal:
            label = (_axis_text(entry, '⊕', '⊗').replace('[i]', '') if isinstance(entry, Sum) else '%s[%d]' % (entry.name, mode + entry.index[1]))
            raise _Refusal(ValueError, (source.argument, known.argument), '%s and %s disagree on the mask %s%s: which slots are '
                           'real.\n    %s  %s\n    %s  %s' % (source.path, known.path, label, ' at mode %d' % mode if
                                                           isinstance(entry, Sum) else '', _slots(mask), source.path,
                                                           _slots(due), known.path))

    known_masks, masks = {}, [o for o in occurrences if o.leaf.mask is not None]
    for o in (o for o in masks if isinstance(o.leaf.mask, Axis)):
        for mode in range(o.uniform):
            bind(o.leaf.mask, mode, _MaskAt(o.array, mode), o.source)
    for o in (o for o in masks if isinstance(o.leaf.mask, Sum)):
        for mode in range(o.uniform):                # one of whose parts no argument shows is not compared
            parts = [[known_masks.get(a.name, {}).get(mode + a.index[1]) for a in p] for p in o.leaf.mask.products]
            if all(part is not None and not part[0].traced for p in parts for part in p):
                due = _joined([functools.reduce(_multiplied, [part[0].values for part in p]) for p in parts])
                differ(o.leaf.mask, mode, _MaskAt(o.array, mode), o.source, _MaskAt(due[None], 0), parts[0][0][1])
    for name, members in known_masks.items():        # mn[i] has n[i] real slots, where another argument shows the size n[i]
        for mode, (mask, source) in members.items():
            size, known = values.get((name[1:], mode), (None, None))
            if size is None or mask.traced:
                continue
            slots = int(mask.values.sum(axis=-1).max(initial=0))
            if size != slots:
                raise _Refusal(ValueError, (source.argument, known.argument), '%s and %s disagree on %s[%d]: the mask has %d '
                               'real slots, and %s[%d] = %d.' % (source.path, known.path, name[1:], mode, slots, name[1:],
                                                                 mode, size))
    return known_masks


def _joined(masks: typ.List) -> np.ndarray:          # mA ⊕ mB: end to end, the padding included
    stack = np.broadcast_shapes(*[m.shape[:-1] for m in masks])
    return np.concatenate([np.broadcast_to(m, stack + m.shape[-1:]) for m in masks], axis=-1)


def _multiplied(a, b) -> np.ndarray:                 # mA ⊗ mB: the Kronecker product
    product = a[..., :, None] & b[..., None, :]
    return product.reshape(product.shape[:-2] + (-1,))


def _slots(mask) -> str:                             # a mask, for a refusal
    if mask.ndim == 1 and mask.size <= 40:
        return ''.join('1' if real else '0' for real in mask)
    return 'a mask of shape %s, with %d real slots' % (mask.shape, int(mask.sum()))


def _check_real(occurrences, masks, values, tags) -> None:
    """Each ``real=``, against the array's own axes: a mask is as long as its axis, a size at most that."""
    for o in (o for o in occurrences if o.leaf.real is not None):
        last = o.leaf.expr[-1]
        end = len(o.shape) - bool(isinstance(last, Bracket) and _decided(last, tags)[1])       # a right leg, where it is open
        for width, entry in zip(o.shape[end - len(o.leaf.real):end], o.leaf.real):
            for mode in range(o.uniform):
                if isinstance(entry, Axis) and not _is_mask(entry):
                    size, known = values.get((entry.name, mode + entry.index[1]), (0, None))
                    if size > width:
                        raise _Refusal(ValueError, (o.source.argument, known.argument), '%s %s: an axis of width %d, where %s[%d] '
                                       '= %d slots are real (from %s). A padded width is at least every true size.  [%s]'
                                       % (o.source.path, o.source.has, width, entry.name, mode + entry.index[1], size,
                                          known.path, o.source.text))
                    continue
                parts = [[masks.get(a.name, {}).get(mode + a.index[1]) for a in p]
                         for p in (entry.products if isinstance(entry, Sum) else ((entry,),))]
                if all(part is not None for p in parts for part in p):
                    due = sum(math.prod(part[0].shape[-1] for part in p) for p in parts)
                    if due != width:
                        known = parts[0][0][1]
                        raise _Refusal(ValueError, (o.source.argument, known.argument), '%s %s: an axis of width %d, where its '
                                       'mask %s has %d slots (from %s)  [%s]' % (o.source.path, o.source.has, width,
                                       _axis_text(entry, '⊕', '⊗'), due, known.path, o.source.text))


def _match(given: typ.Mapping, arguments: typ.Mapping, empty: typ.Mapping[str, _Source]) -> 'TypeMatch':
    """The parse itself; raises ``_Refusal``."""
    patterns, kinds, beyond_d = {}, {}, {}           # beyond_d: a family indexed from d -> 1 if d+1 members, else 0
    for name, pair in arguments.items():
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2 and isinstance(pair[1], (str, TypePattern))):
            raise _Refusal(TypeError, (), 'each argument is passed as name=(value, pattern), the pattern a string or '
                           'a TypePattern; got %s=%s' % (name, _describe(pair)))
        patterns[name] = pattern = type_pattern(pair[1]) if isinstance(pair[1], str) else pair[1]
        for used, kind in pattern.names:
            if kinds.setdefault(used, kind) != kind:
                raise _Refusal(SyntaxError, (), 'the name %s is used as a %s by one pattern of the call and as a %s by '
                               'the pattern of %s' % (used, kinds[used], kind, name))
        for family, plus in pattern.families:
            beyond_d[family] = max(beyond_d.get(family, 0), plus)
    kinds.setdefault('d', 'size')                    # the number of modes is a count, also where no pattern says so

    # step 2, the tags: the boundary arguments and the booleans given
    static = _read_given(given, kinds)
    tags = {name: value for name, value in static.items() if isinstance(value, bool)}
    for name, end in BOUNDARY_ARGUMENTS.items():
        if name in arguments:
            if end + '_open' in tags:
                raise _Refusal(SyntaxError, (), 'the tag %s_open is set twice: by the argument %s and in given'
                               % (end, name))
            tags[end + '_open'] = isinstance(arguments[name][0], str) and arguments[name][0] == 'open'
    for name in tags:
        if name in kinds:
            raise _Refusal(SyntaxError, (), 'the name %s is a tag of this call and also a %s in a pattern'
                           % (name, kinds[name]))
    try:
        return _steps(arguments, patterns, kinds, beyond_d, static, tags, empty)
    except _Refusal as refusal:                      # say which bracketed terms its arguments carry in this call
        refusal.text += _carried(refusal.arguments, patterns, tags)
        raise


def _steps(arguments, patterns, kinds, beyond_d, static, tags, empty) -> 'TypeMatch':
    """Steps 1 to 6 of the parse, the tags known."""
    leaves = []                                      # steps 1 and 2: each leaf takes the member its sort allows
    forms, took, counts, waiting = {}, {}, [], {}
    for name, (value, _) in arguments.items():
        _flatten(name, name, value, patterns[name], leaves, took)
    per_leaf = [[] for _ in leaves]                  # the occurrences of each leaf, in the arguments' order
    for slot, (argument, path, value, pattern) in enumerate(leaves):
        members = _by_sort(argument, path, value, pattern)
        if len(members) > 1:
            waiting[slot] = members                  # array alternatives: told apart by number of axes, in step 4
            continue
        if isinstance(pattern.body, Alternatives):
            took[path] = members[0].text
        if isinstance(members[0].body, Leaf):
            _read_leaf(argument, path, value, members[0], tags, forms, per_leaf[slot], counts)
    if len(set(forms.values())) > 1:
        (a, form_a), (b, form_b) = next((x, y) for x in forms.items() for y in forms.items() if x[1] != y[1])
        raise _Refusal(TypeError, (a.split('.')[0], b.split('.')[0]), '%s is %s and %s is %s: the arguments that say '
                       '"ragged or uniform" take one form in one call (a sequence of arrays is ragged, one array is '
                       'uniform)' % (a, form_a, b, form_b))
    if forms:
        tags['form'] = next(iter(forms.values()))

    # step 3: the numbers of axes; step 4: the alternatives that waited for them
    solved, block_of = _numbers_of_axes([o for group in per_leaf for o in group], counts, static, kinds, beyond_d, empty)
    for slot, members in waiting.items():
        argument, path, value, pattern = leaves[slot]
        member = _by_axes(argument, path, value, members, pattern, tags, solved)
        took[path] = member.text
        _read_leaf(argument, path, value, member, tags, forms, per_leaf[slot], counts)

    # step 5: the sizes. What is known beforehand is bound first: the values given, then the lengths just solved
    values, pads, widths, wide, loose, later, sums = {}, {}, {}, [], [], [], []
    for name, value in static.items():
        if isinstance(value, bool):
            continue
        if kinds.get(name) in ('family', 'mode group'):
            for member, member_value in enumerate(value):
                values[(name, member)] = (member_value, _GIVEN)
        else:
            values[(name, None)] = (value, _GIVEN)
    values.update({(name, None): ((), source) for name, source in empty.items() if kinds.get(name) == 'group'})
    for name, n in solved.items():
        if kinds.get(name) == 'size':
            _bind(values, (name, None), n, _COUNTS)
    for group in per_leaf:
        for occurrence in group:
            _bind_sizes(occurrence, solved, block_of, values, pads, widths, wide, loose, later, sums)
    d = values.get(('d', None), (None,))[0]
    for item, size, source in later:                 # an axis at r[d]: a member of r if some axis gave d; else the
        key = (_axis_text(item), None) if d is None else (item.name, d + item.index[1])    # size under 'r[d]'
        _bind(values, key, size, source)
    _bind_loose(loose, values)
    for name, size, source in wide:
        _bind(widths, (name, None), size, source, 'the padded width %s' % name)
    _check_sums(sums, d)
    padded = [o for group in per_leaf for o in group if o.leaf is not None]
    _check_real(padded, _bind_masks(padded, values), values, tags)
    for (argument, family), (pad, source) in pads.items():      # a pad is at least every true size that is known
        for (name, member), (true, true_source) in values.items():
            if name == family and member is not None and true > pad:
                raise _Refusal(ValueError, (argument, true_source.argument),
                               '%s %s, so %s is padded to %d in %s; but %s[%d] = %d (from %s). A padded width is at '
                               'least every true size.' % (source.path, source.has, family, pad, argument, family,
                                                           member, true, true_source.path))

    # step 6: the record
    sizes, families = {}, {}
    for (name, member), (value, _) in values.items():
        if member is None:
            sizes[name] = value
        else:
            families.setdefault(name, {})[member] = value
    if sizes.get('d') == 0:                          # no modes: a family of d members has none, and is ()
        families.update({name: {} for name, plus in beyond_d.items() if plus == 0 and name not in families})
    for name, members in families.items():
        count = max(members, default=-1) + 1
        if 'd' in sizes and name in beyond_d:         # indexed from d: d members, or d+1
            count = max(count, sizes['d'] + beyond_d[name])
        sizes[name] = tuple(members.get(member) for member in range(count))
    argument_pads = {}
    for (argument, family), (pad, _) in pads.items():
        argument_pads.setdefault(argument, {})[family] = pad
    for occurrence in padded:
        for name in (a.name for a in _sizes(occurrence.leaf) if isinstance(a, Axis) and isinstance(a.name, str)):
            if (name, None) in widths:
                argument_pads.setdefault(occurrence.source.argument, {})[name] = widths[(name, None)][0]
    readonly = types.MappingProxyType
    return TypeMatch(readonly(sizes), readonly(tags), readonly({a: readonly(p) for a, p in argument_pads.items()}),
                     readonly(took))


def _order_hint(given: typ.Mapping, arguments: typ.Mapping, empty: typ.Mapping[str, _Source]) -> typ.Optional[str]:
    """After a refusal: would the call fit with a tuple's parts, or two arguments, in another order?"""
    def fits(trial):
        try:
            _match(given, trial, empty)
            return True
        except (_Refusal, TypeError, ValueError, SyntaxError):
            return False

    for name, (value, pattern) in arguments.items():
        parts = getattr((type_pattern(pattern) if isinstance(pattern, str) else pattern).body, 'names', ())
        if isinstance(value, (tuple, list)) and 1 < len(value) == len(parts) <= 4:
            for order in itertools.permutations(range(len(parts))):
                reordered = tuple(value[j] for j in order)
                if order != tuple(range(len(parts))) and fits({**arguments, name: (reordered, pattern)}):
                    return ('The call fits if the parts of %s are read in the order (%s); they are (%s). Were they '
                            'given out of order?' % (name, ', '.join(parts[order.index(j)] for j in range(len(parts))),
                                                     ', '.join(parts)))
    for a, b in itertools.combinations(arguments, 2):
        if fits({**arguments, a: (arguments[b][0], arguments[a][1]), b: (arguments[a][0], arguments[b][1])}):
            return 'The call fits with %s and %s exchanged. Were they given in the other order?' % (a, b)
    return None


# ---------------------------------------------------------------------------------------------- the integers

_INTEGERS: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()    # function -> ((parameter, where its integers are), ...)


def _where_integers(annotation, namespace, within=()):
    """Where an annotation says ``int``: ``int`` itself; ``('each', w)``, in every member of a sequence; ``('parts', (w, ...))``, in
    the parts of a tuple; ``('any', (w, ...))``, in a Union, whose other members stand as they are. ``None``: nowhere.
    ``within``: the names written as text that are being read, since a type may name itself (a tree of trees)."""
    if isinstance(annotation, (str, typ.ForwardRef)):
        if annotation in within:
            return None
        within, annotation = within + (annotation,), _evaluated(annotation, namespace)
    origin, arguments = typ.get_origin(annotation), typ.get_args(annotation)
    if annotation is int:
        return int
    if origin is typ.Annotated:
        return _where_integers(arguments[0], namespace, within)
    if arguments and (origin in (list, collections.abc.Sequence) or (origin is tuple and Ellipsis in arguments)):
        each = _where_integers(arguments[0], namespace, within)
        return each and ('each', each)
    if origin is tuple or origin is typ.Union:
        inner = tuple(_where_integers(a, namespace, within) for a in arguments)
        if any(inner):
            return ('parts', inner) if origin is tuple else ('any', tuple(w or _evaluated(a, namespace) for w, a in zip(inner, arguments)))
    return None


def _dtype_kind(value) -> str:                       # 'i', 'u', 'f', ...; '' for what has no dtype
    return getattr(getattr(value, 'dtype', None), 'kind', '')


def _is_integer(value) -> bool:
    """Whether a value is one integer: of integer dtype, and not a boolean. A jax tracer has a dtype, so it may be one."""
    if isinstance(value, int):
        return not isinstance(value, bool)
    return getattr(value, 'shape', None) == () and _dtype_kind(value) in ('i', 'u')


def _may_be(value, annotation) -> bool:
    """Whether a value may be of a member of a Union that says nothing of integers. What cannot be told passes."""
    origin = typ.get_origin(annotation) or annotation
    if origin is typ.Annotated:
        return _may_be(value, typ.get_args(annotation)[0])
    if origin is typ.Union:                          # NDArray in an Annotated: numpy's or jax's
        return any(_may_be(value, a) for a in typ.get_args(annotation))
    if origin is typ.Literal:
        return isinstance(value, str) and value in typ.get_args(annotation)
    if origin is float:
        return isinstance(value, float) or (getattr(value, 'shape', None) == () and _dtype_kind(value) == 'f')
    if origin is np.ndarray:                         # any array; a numpy scalar is a number
        return hasattr(value, 'shape') and hasattr(value, 'dtype') and not isinstance(value, np.generic)
    if origin in (tuple, list):
        return isinstance(value, (tuple, list))
    return origin is typ.Any or not isinstance(origin, type) or isinstance(value, origin)


def _all_plain(value, where) -> bool:
    """The usual cases, settled quickly: a Python ``int``, a flat tuple or list of them, the ``None`` of an ``Optional``."""
    if where is int:
        return type(value) is int
    if type(where) is not tuple:
        return value is None and where is type(None)
    if where[0] == 'any':
        for w in where[1]:
            if _all_plain(value, w):
                return True
        return False
    return where[0] == 'each' and where[1] is int and type(value) in (tuple, list) and set(map(type, value)) <= {int}


def _misfit(value, where, path: str) -> typ.Optional[typ.Tuple[str, typ.Any, typ.Any]]:
    """``(path, value, what is due there)`` of the first value that is not an integer where one is due; ``None`` if all are."""
    wrong = (path, value, where)
    if where is int:
        return None if _is_integer(value) else wrong
    if type(where) is not tuple:
        return None if _may_be(value, where) else wrong
    if where[0] == 'any':
        misfits = [_misfit(value, w, path) for w in where[1]]
        deepest = max(misfits, key=lambda m: math.inf if m is None else len(m[0]))      # None, that a member fits, before all
        return wrong if deepest is not None and deepest[0] == path else deepest
    members = itertools.repeat(where[1]) if where[0] == 'each' else where[1]
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):                              # an array of integers, along its one axis
        one_axis = len(value.shape) == 1 and _dtype_kind(value) in ('i', 'u')
        return None if one_axis and all(_misfit(0, w, path) is None for w in (where[1:] if where[0] == 'each' else where[1])) else wrong
    if isinstance(value, str) or not isinstance(value, collections.abc.Sequence):
        return wrong
    found = (_misfit(v, w, '%s[%d]' % (path, k)) for k, (v, w) in enumerate(zip(value, members)) if w is not None)
    return next((m for m in found if m is not None), None)


def _in_words(where) -> str:                         # what is due, for a refusal
    if type(where) is tuple:
        return {'each': 'a sequence of integers', 'parts': 'a tuple with integers'}.get(where[0]) or ' or '.join(
            dict.fromkeys(map(_in_words, where[1])))
    if typ.get_origin(where) is typ.Annotated:
        return _in_words(typ.get_args(where)[0])
    if typ.get_origin(where) is typ.Union:
        return ' or '.join(dict.fromkeys(map(_in_words, typ.get_args(where))))
    if where is np.ndarray or getattr(where, '__name__', '').endswith('Array'):
        return 'an array'
    return {int: 'an integer', float: 'a float', type(None): 'None'}.get(where) or getattr(where, '__name__', str(where))


def _check_integers(function, values) -> None:
    """Each argument against the ``int`` s of its annotation, also where no pattern stands beside them."""
    if function not in _INTEGERS:
        inner = inspect.unwrap(function)
        found = [(p, _where_integers(p.annotation, inner.__globals__)) for p in inspect.signature(inner).parameters.values()
                 if p.kind is not p.VAR_KEYWORD]
        _INTEGERS[function] = tuple((p.name, ('each', where) if p.kind is p.VAR_POSITIONAL else where)       # *shape: int
                                    for p, where in found if where is not None)
    for name, where in _INTEGERS[function]:
        if name in values and not _all_plain(values[name], where):
            misfit = _misfit(values[name], where, name)
            if misfit is not None:
                path, value, due = misfit
                got = '%r, %s' % (value, _describe(value)) if isinstance(value, (numbers.Number, np.generic)) else _describe(value)
                dtype = ' of dtype %s' % value.dtype if hasattr(value, 'dtype') and not isinstance(value, np.generic) else ''
                raise _Refusal(TypeError, (), '%s must be %s; got %s%s' % (path, _in_words(due), got, dtype))


# ---------------------------------------------------------------------------------------------- the cache

_CACHE: 'collections.OrderedDict' = collections.OrderedDict()   # key -> TypeMatch; least recently used first
_CACHE_SIZE = 4096


def _signature(value, with_values: bool):
    """What of a value a match depends on, as a hashable key: containers, shapes, dtype kinds and whether an array is
    numpy's, jax's or traced; None; numbers and strings by type and value; where a pattern reads integers, their values.
    ``TypeError`` (or ``AttributeError``) for a value that cannot be keyed."""
    kind = type(value)
    if kind is np.ndarray and not with_values:
        return (value.shape, value.dtype.kind, True)
    if kind is _Fields:
        return ('object', _signature(tuple(value), with_values))
    if kind is tuple or kind is list:
        if not with_values:                          # numpy members, the common case, keyed here without a call
            return tuple([(m.shape, m.dtype.kind, True) if type(m) is np.ndarray else _signature(m, False)
                          for m in value])
        return tuple([_signature(member, with_values) for member in value])
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str, np.generic)):
        return (kind, value.item() if isinstance(value, np.generic) else value)
    if kind is np.ndarray and value.dtype.kind in 'iub':
        return ('values', _signature(value.tolist(), True))
    if with_values and isinstance(value, range):
        return ('values', tuple(value))
    shape = value.shape
    if with_values and np.dtype(value.dtype).kind in 'iub':  # a jax integer array: its values, or no key when traced
        if _traced(value):
            raise TypeError
        return ('values', _signature(np.asarray(value).tolist(), True))
    if type(shape) is not tuple:
        raise TypeError
    return (shape, value.dtype.kind, kind is np.ndarray or ('traced' if _is_tracer(kind) else False))


def _argument_key(value, pattern: TypePattern):
    """The key of one argument: along a tuple of parts, so that integers are keyed by their values only in the parts
    that read them (a uniform T3's ``shape``), and masks by their slots."""
    if pattern.reads_masks:
        body = pattern.body
        if type(body) is Alternatives and type(value) in (tuple, _Fields):
            body = next((m.body for m in body.members if type(m.body) is Parts), body)
        if type(body) is Parts and type(value) in (tuple, _Fields) and len(value) == len(body.names):
            return (type(value) is _Fields, tuple([_argument_key(v, p) for v, p in zip(value, body.patterns)]))
        if type(value) is np.ndarray:
            return (value.shape, value.dtype.kind, value.tobytes())
    if pattern.reads_values and type(pattern.body) is Parts and type(value) is tuple \
            and len(value) == len(pattern.body.names):
        return tuple([_argument_key(v, p) for v, p in zip(value, pattern.body.patterns)])
    return _signature(value, pattern.reads_values)


def match_types(
        function:     typ.Union[str, typ.Callable],                         # the calling function, or its name
        values:       typ.Optional[typ.Mapping[str, typ.Any]] = None,       # with a function: parameter -> value
        /,
        *,
        given:        typ.Optional[typ.Mapping[str, typ.Any]] = None,       # name -> a value known beforehand
        notes:        typ.Optional[typ.Mapping[str, str]] = None,           # argument -> a sentence for its refusals
        who:          typ.Optional[str] = None,                             # a name for messages, if not function's
        first:        typ.Sequence[str] = (),                               # arguments read before the others
        **arguments:  typ.Tuple[typ.Any, typ.Union[str, TypePattern]],      # name=(value, pattern)
) -> TypeMatch:
    """Parse the arguments of a call against their type patterns: return what they determine, or refuse.

    ``match_types(f, locals())``, the first statement of ``f``, takes the patterns from the annotations of ``f``
    (:py:func:`signature_patterns`) and each value, by the parameter's name, from the mapping. Parameters whose
    annotation carries no pattern are ignored, and so is everything else in the mapping.

    ``match_types('f', x=(x, pattern), ...)`` states them in the call: each argument is ``name=(value, pattern)``, the
    pattern a string of the language (:doc:`/type_patterns`) or a :py:class:`TypePattern`. The first form takes such
    arguments too, for a value that is not a parameter (a field of one).

    A name that appears in several patterns has one value across the call, exactly. The numbers of axes of the groups
    are solved first, from the numbers of axes of the arrays alone; then the sizes are read, the first sighting of a
    name binding it. The result is a :py:class:`TypeMatch`.

    - ``given``: values known beforehand, by name: a size (``d=3``), a group (``F=(3, 2)``), a family's true sizes
      (``N=(4, 5, 6)``), or a boolean, which is a tag that a guarded term reads (``sum_over_samples=True``).
      With a function, a flag that is one of its parameters is found in the mapping. A group that the signature says is empty,
      ``Spec(limitations='C=()')``, is known too; a ``given`` that says otherwise is refused, as an argument would be.
    - An argument named ``left_boundary`` or ``right_boundary`` (in sampling ``incoming_left``, ``incoming_right``) sets
      the tag ``left_open`` or ``right_open``: the end is open if and only if the value is ``'open'``. A bracketed leg,
      ``[(r[0],)]``, is present at an open end.
    - ``who``: the name that messages start with, where a function speaks for its caller. ``None``: its own name.
    - ``notes``: a sentence to add to the refusals of one argument, for a way out that only the caller knows.
    - ``first``: the names of arguments to read before the others (the rest in their order). Where arguments
      contradict each other in their numbers of axes, the refusal names the one read later, so a reference that others
      are checked against (a sample, before the data on it) is named here.

    It reads containers, shapes, dtypes, integers, ``None`` and strings, never an array's values, so under
    ``jax.jit`` it runs once, at trace time, and under ``jax.vmap`` it sees the arrays without the mapped axis. A
    size must be static: a traced integer is refused.

    An ``int`` in the annotation of any parameter of the function is checked too, also where no pattern stands beside it:
    what counts as one, and what else is not checked, is in section 7 of :doc:`/type_patterns`.

    **What raises.** A value that does not fit raises ``TypeError`` (a wrong container, or no integer where the annotation says
    ``int``) or ``ValueError`` (a wrong count, number of axes, size or dtype), with a message that starts with the function's name and names the argument.
    A pattern that cannot be read, or a call whose patterns contradict each other, raises ``SyntaxError``: that is a
    mistake in the calling function.

    Examples
    --------
    A function that parses its arguments:

    >>> from typing import Annotated, Sequence
    >>> import numpy as np
    >>> from t3toolbox.backend.base.type_patterns import Spec, match_types
    >>> def number_of_entries(
    ...         cores:  Annotated[Sequence[np.ndarray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ... ) -> int:
    ...     s = match_types(number_of_entries, locals())
    ...     return int(np.prod(s['C'] + s['n']))
    >>> number_of_entries([np.zeros((7, 1, 4, 3)), np.zeros((7, 3, 5, 2))])
    140

    The patterns stated in the call. Two chains share their mode sizes, the first with a stack ``K`` beyond the
    second's ``C``:

    >>> A = [np.zeros((9, 2, 1, 4, 3)), np.zeros((9, 2, 3, 5, 1))]
    >>> B = [np.zeros((2, 2, 4, 6)), np.zeros((2, 6, 5, 2))]
    >>> s = match_types('zipper', coresA=(A, 'len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'),
    ...                 coresB=(B, 'len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'))
    >>> print(s['d'], s['K'], s['C'], s['n'], s['rA'], s['rB'])
    2 (9,) (2,) (4, 5) (1, 3, 1) (2, 6, 2)

    A refusal shows both sightings and presumes neither:

    >>> B[1] = np.zeros((2, 6, 7, 2))
    >>> match_types('zipper', coresA=(A, 'len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'),
    ...             coresB=(B, 'len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'))
    Traceback (most recent call last):
        ...
    ValueError: zipper: coresB[1] and coresA[1] disagree on n[1].
        coresB[1]  has shape (2, 6, 7, 2)     so n[1] = 7   [len=d, elm_shape=C+(rB[i], n[i], rB[i+1])]
        coresA[1]  has shape (9, 2, 3, 5, 1)  so n[1] = 5   [len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])]
    """
    if isinstance(function, str) != (values is None) or not isinstance(who, (str, type(None))):
        raise TypeError('match_types takes a function and a mapping of its arguments, match_types(f, locals()), or a '
                        'name and arguments with their patterns, match_types("f", x=(x, "shape=C")); who is a name')
    given, empty = {} if given is None else given, {}
    if values is not None:
        function = getattr(function, '__func__', function)   # a classmethod, cls.f: its function
        stated = signature_statements(function)
        patterns, objects = _read_signature(function)
        if not patterns:
            raise SyntaxError('%s: no parameter has a pattern in its annotation' % function.__qualname__)
        who = who or function.__qualname__
        given = {**{flag: values[flag] for p in patterns.values() for flag in p.flags if flag in values}, **given}
        empty = empty_groups(function, values, who) if stated else {}
        taken = {}
        for name, pattern in patterns.items():
            value = values[name]
            if name in objects:                      # an object is matched by its fields, against its class's pattern
                obj, pattern = next((o for o in objects[name] if isinstance(value, o[0].cls)), objects[name][0])
                try:
                    value = _fields_of(value, obj, name, name)
                except _Refusal as refusal:
                    raise _refused(refusal, who, notes) from None
            taken[name] = (value, pattern)
        arguments = {**taken, **arguments}
        structural = {name: value for name, (value, _) in taken.items() if name in stated}
    if first:                                        # the arguments named first are read first: a conflict blames a later one
        unknown = [name for name in first if name not in arguments]
        if unknown:
            raise TypeError('match_types: first names %s, which the call does not parse' % ', '.join(unknown))
        arguments = {**{name: arguments[name] for name in first}, **arguments}
    try:                                             # the same patterns on the same shapes have the same parse
        key = [tuple([(name, _signature(value, True)) for name, value in given.items()]), tuple(empty.items())]
        for name, (value, pattern) in arguments.items():
            pattern = type_pattern(pattern) if type(pattern) is str else pattern
            key.append((name, pattern, _argument_key(value, pattern)))
        key = tuple(key)
        hit = _CACHE.get(key)
    except (TypeError, AttributeError, ValueError):  # a value that cannot be keyed: the slow path, which says why
        key = hit = None
    try:
        result = _match(given, arguments, empty) if hit is None else hit
        if values is not None and structural:        # after the parse: the objects are well formed
            _check_structural_properties(function, values, structural, who, result)
        if values is not None:
            _check_integers(function, values)
    except _Refusal as refusal:
        hint = _order_hint(given, arguments, empty) if refusal.arguments and refusal.kind is not SyntaxError else None
        raise _refused(refusal, who or function, notes, hint) from None
    if values is not None:
        try:
            _check_bounds(function, result.sizes)
            _check_ties(function, values)
        except _Refusal as refusal:                  # the arguments fit their patterns: no hint about their order
            raise _refused(refusal, who, notes) from None
    if hit is not None:
        _CACHE.move_to_end(key)
    elif key is not None:
        _CACHE[key] = result
        if len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)               # the least recently used
    return result
