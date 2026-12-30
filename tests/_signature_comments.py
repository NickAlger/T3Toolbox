# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The types the library's signatures state, read as type patterns: a test helper (not a test file), shared by the
ratchet (``test_signature_comment_ratchet.py``), test mode (``_comment_test_mode.py``) and
``tools/signature_comments.py``.

A signature states its types in its annotations (below, "A signature that writes its patterns in its annotations").
Where a parameter, a return or an element of a returned tuple has no annotation that states a pattern, its trailing
``#`` comment, in ``t3toolbox/``, is put in one class:

- **words**: it claims no shape, value or container. Not counted, not checked.
- **read**: :py:func:`t3toolbox.backend.base.type_patterns.type_pattern` reads it, as written or after the
  rewrites below, each of which is recorded.
- **unreadable**: it claims a shape and cannot be read; a short reason says why.

The rewrites turn the older spellings into the canonical language (``docs/type_patterns.md``); they live here,
not in the library, and none of them guesses. Where a comment can be read two ways it is unreadable:

| rewrite | from | to |
|---|---|---|
| role | prose before the body, ended by ``:``, ``,`` or ``.`` | dropped (kept in the record) |
| note | prose after the body, not after ``;`` | a note |
| kinds | ``probe A; apply B; entries C`` | a reading labelled by kind, for each kind named (weak) |
| None in the note | ``...; None = ones``, ``None: open``, ``None if ...`` | ``... \\| None`` |
| or | ``A or B``, ``A or None`` | ``A \\| B`` |
| glued family | ``Ni``, ``r(i+1)``, ``r0``, ``rd``, ``rL0``, ``N(d-1)``, of the vocabulary's families | ``N[i]`` ... |
| whole family | ``(N0,...,N(d-1))`` | ``(N[0],...,N[d-1])`` |
| F_in_i | the input jets' block per mode | ``F_in[i]`` |
| stack_shape | the old name of a leading group | ``C`` where the function writes ``C`` elsewhere, else ``stack`` |
| [K] | an optional ``K`` | ``K`` |
| bare leg | ``[rL0]`` | ``[(rL[0],)]`` |
| elm_shape= | ``len=d, C+(n,)`` | ``len=d, elm_shape=C+(n,)`` |
| each len=d | a tuple of parts with no lengths | ``each len=d`` |
| [W] | an unguarded optional ``W`` | two readings, with and without ``W`` (weak) |
| P_in | ``P_in_i`` in a space | ``P`` (the input jets are ``P⊗V_i`` on their own box ``F_in[i]``) |

The name and the space of a read comment are kept beside its readings, which hold the body alone. They come from
the role and from the reading: before a ``:`` is the name (``z: P⊗V_i*, ...``; ``Y: stack+(r, r)`` names a matrix
``Y``); a field of the role that is a space, of the vocabulary's factors joined by ``⊗`` and perhaps ``flipped``, is
the space (``Y*, the data: ...``); a role with no ``:`` and no space is the name. Where a field starts with a space
and goes on in prose (``Y* in Taylor coordinates``), or two spaces are written, the space is not guessed: the role
is kept in ``space_lost``.

**A signature that writes its patterns in its annotations** (``Annotated[NDArray, Spec(shape='C')]``, or a class whose
fields state their types, ``'TuckerTensorTrain'``) gives the same records: one for each parameter that has a pattern, one
for each element of the return that has one, and a method's ``self`` where either is recorded, its reading the pattern
that the library's own reader makes of the annotation, or "unreadable" with the library's reason. Nothing is rewritten.
A class's name alone has the class's letters, in a return as in a parameter: the same sizes as ``self``. The trailing
comment of such a parameter or element is words for a person, and gives no record of its own. A ``typing.overload``
stub is one case of the definition that follows: its records are those of that function, with :py:attr:`Comment.case`
its place among the function's stubs.

A weak reading passes if any of its readings fits. Which readings a function's arguments take together is
test mode's business: the readings of one comment are listed in :py:attr:`Comment.readings`.

Refused as guesses, each with its reason: a glued name whose stem is not a family (``kLi``: one size, or ``kL[i]``?);
a glued index other than ``0``, ``d``, ``i``, ``i+1``, ``d-1`` (``N1``: 0- or 1-based?); a bare tuple or group with
no keyword (``(Na, Rb)``, ``K+C``: a shape, or the value?), unless it is one kind's part; a body after prose that
says "shape" (the value may be the shape itself); prose before or after the body that states a shape too; a role
that says "each", "per", "stack" or "or"; a tuple named by its parts (``(D, U, L, R)``).
"""
import ast
import collections
import importlib
import io
import os
import re
import tokenize
import typing as typ

import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.type_patterns import (BOND_FAMILIES, BOUNDARY_ARGUMENTS, MODE_FAMILIES, SPACES, Axes, Given, Group,
                                                  Leaf, Spec, _annotation_choices, _class_fields, _leaves, _specs, _states_pattern,
                                                  _letters_by_frame, _without_statements, type_pattern)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = sorted(MODE_FAMILIES + BOND_FAMILIES, key=len, reverse=True)       # longest first: rL before r
KINDS = ('probe', 'apply', 'entries')
NEVER_EMPTY = (                                  # the groups of axes that cannot be empty; the group census counts all others
    'E_left', 'E_right',                         # the whole shape of a boundary vector, its leg included
    'own', 'tail', 'target_tail',                # a core's or a mask's own axes, after its stack
    'rest',                                      # C and the modes not yet contracted, one at least
)
GROUP_CASES = ('empty', 'nonempty')


class Comment(typ.NamedTuple):
    """One signature comment and how it was read."""
    file:       str                              # repo-relative, 't3toolbox/backend/base/linalg.py'
    module:     str                              # 't3toolbox.backend.base.linalg'
    function:   str                              # qualified name without <locals>: 'Class.method', 'outer.inner'
    nested:     bool                             # defined inside a function: test mode cannot reach it
    line:       int                              # the comment's first line
    target:     str                              # a parameter's name; '->' the return; '->[0][1]' an element of it
    written:    str                              # the comment as written, continuation lines joined
    cls:        str                              # 'words' | 'read' | 'unreadable'
    readings:   typ.Tuple[typ.Tuple[typ.Optional[str], str], ...] = ()   # (kind label or None, pattern text)
    rewrites:   typ.Tuple[str, ...] = ()         # the rewrites applied, by name
    weak:       typ.Tuple[str, ...] = ()         # 'kinds', '[W]': the reading passes if any alternative fits
    reason:     typ.Optional[str] = None         # unreadable: why, '<kind>: <detail>'
    name:       typ.Optional[str] = None         # read: the comment's name, 'z', 'the input jets'
    space:      typ.Optional[str] = None         # its space, 'P⊗V_i*', 'Y flipped'; of every class
    space_lost: typ.Optional[str] = None         # prose that writes a space the reader could not recover
    classes:    typ.Tuple[typ.Optional[str], ...] = ()   # of an annotation: the class of each reading, or None
    patterns:   typ.Tuple = ()                   # of an annotation: the library's TypePattern of each reading
    case:       typ.Optional[int] = None         # of a typing.overload stub: its place among the function's stubs


class Unreadable(Exception):
    """A comment that claims a shape and cannot be read; the message is '<kind>: <detail>'."""


###############################################################################
# Finding the comments.
###############################################################################

def _comment_lines(source: str) -> typ.Dict[int, typ.Tuple[int, str, bool]]:
    """line -> (column, text without '#', whether the line holds only the comment)."""
    lines, out = source.splitlines(), {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            line, column = token.start
            out[line] = (column, token.string[1:].strip(), lines[line - 1][:column].strip() == '')
    return out


def _trailing(comments, line: int, last: int) -> typ.Optional[str]:
    """The trailing comment on ``line`` with its comment-only continuation lines up to ``last``."""
    if line not in comments or comments[line][2]:
        return None
    column, text, _ = comments[line]
    parts, line = [text], line + 1
    while line <= last and line in comments and comments[line][2] and comments[line][0] >= column:
        parts.append(comments[line][1])
        line += 1
    return ' '.join(part for part in parts if part)


def _tuple_elements(node) -> typ.Optional[typ.List]:
    """The elements of a return annotation ``typ.Tuple[a, b, ...]`` (not ``Tuple[X, ...]``), else None."""
    if not isinstance(node, ast.Subscript):
        return None
    name = node.value.attr if isinstance(node.value, ast.Attribute) else getattr(node.value, 'id', None)
    inner = node.slice.value if type(node.slice).__name__ == 'Index' else node.slice     # Python 3.8
    if name not in ('Tuple', 'tuple') or not isinstance(inner, ast.Tuple):
        return None
    if any(isinstance(e, ast.Constant) and e.value is Ellipsis for e in inner.elts):
        return None
    return list(inner.elts)


def _return_targets(node, comments, last: int, path: str = '->') -> typ.List[typ.Tuple[str, int, str]]:
    """(target, line, comment) of the return: one per commented element of a tuple written over several lines,
    nested tuples included; else the return as a whole."""
    elements = _tuple_elements(node)
    if elements and node.lineno != node.end_lineno:
        ends = collections.Counter(e.end_lineno for e in elements)
        found = []
        for k, element in enumerate(elements):
            inner = _return_targets(element, comments, last, '%s[%d]' % (path, k))
            if inner and element.lineno != element.end_lineno:
                found += inner
            elif ends[element.end_lineno] == 1:
                text = _trailing(comments, element.end_lineno, last)
                if text is not None:
                    found.append(('%s[%d]' % (path, k), element.end_lineno, text))
        whole = _trailing(comments, node.lineno, last)
        if found:
            return found + ([(path, node.lineno, whole)] if whole is not None and path == '->' else [])
    for line in range(node.lineno, node.end_lineno + 1):
        text = _trailing(comments, line, last)
        if text is not None:
            return [(path, line, text)]
    return []


def _parameters(function) -> typ.List[ast.arg]:
    a = function.args
    return a.posonlyargs + a.args + ([a.vararg] if a.vararg else []) + a.kwonlyargs + ([a.kwarg] if a.kwarg else [])


def _has_spec(node, namespace: typ.Optional[typ.Dict[str, typ.Any]] = None) -> bool:
    """Whether an annotation states a pattern: it writes a ``Spec(...)``, the library's object for a pattern, or (where
    the module's ``namespace`` is given) it names a class whose fields state their types, alone or in a ``Union``."""
    if node is None:
        return False
    if any(isinstance(n, ast.Call) and getattr(n.func, 'id', None) == Spec.__name__ for n in ast.walk(node)):
        return True
    try:
        return namespace is not None and _states_pattern(eval(compile(ast.Expression(node), '', 'eval'),
                                                              dict(namespace)), namespace)
    except Exception:                                # noqa: BLE001 (a name the module does not define)
        return False


def _annotated_elements(node, path: str, namespace=None) -> typ.Iterator[typ.Tuple[str, ast.AST]]:
    """(target, annotation) of each element of a return that states a pattern, nested tuples included."""
    elements = _tuple_elements(node)
    if elements is not None:
        for k, element in enumerate(elements):
            yield from _annotated_elements(element, '%s[%d]' % (path, k), namespace)
    elif _has_spec(node, namespace):
        yield path, node


def annotated_targets(function, namespace: typ.Optional[typ.Dict[str, typ.Any]] = None) -> typ.Dict[str, ast.AST]:
    """target -> annotation, for each parameter and each element of the return whose annotation states a pattern: a
    ``Spec``, or, given the module's ``namespace``, a class whose fields state their types. As in the library
    (``signature_patterns``), a boundary argument states one with ``'open'`` and ``'ones'`` alone; here only where the
    signature writes a ``Spec`` somewhere, since elsewhere a comment states it."""
    parameters = _parameters(function)
    out = {p.arg: p.annotation for p in parameters if _has_spec(p.annotation, namespace)}
    out.update(_annotated_elements(function.returns, '->', namespace))
    writes = any(_has_spec(node) for node in [p.annotation for p in parameters] + [function.returns])
    return {**{p.arg: p.annotation for p in parameters if writes and p.arg in BOUNDARY_ARGUMENTS and p.annotation}, **out}


def _signatures(tree, comments) -> typ.Iterator[typ.Tuple[ast.AST, str, bool, typ.List[typ.Tuple[str, int, str]]]]:
    """(the function, its name, nested, [(target, line, comment)]) of every function of a module."""
    def walk(node, prefix, nested):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from walk(child, prefix + child.name + '.', nested)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield child, prefix + child.name, nested
                yield from walk(child, prefix + child.name + '.', True)
            else:
                yield from walk(child, prefix, nested)

    for node, name, nested in walk(tree, '', False):
        last = node.body[0].lineno - 1
        returns_line = node.returns.lineno if node.returns is not None else None
        a = node.args
        parameters = _parameters(node)
        defaults = dict(zip([id(p) for p in (a.posonlyargs + a.args)[len(a.posonlyargs + a.args) - len(a.defaults):]],
                            a.defaults))
        defaults.update({id(p): d for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
        ends = {p.arg: (defaults[id(p)] if id(p) in defaults else p).end_lineno for p in parameters}
        shared = collections.Counter(ends.values())
        targets = []
        for p in parameters:
            line = ends[p.arg]
            if shared[line] == 1 and line != returns_line:          # a one-line def: the comment is the return's
                text = _trailing(comments, line, last)
                if text is not None:
                    targets.append((p.arg, line, text))
        if node.returns is not None:
            targets += _return_targets(node.returns, comments, last)
        yield node, name, nested, targets


def library_files(root: str = REPO) -> typ.List[str]:
    """The repo-relative paths of the library's module files."""
    out = []
    for folder, subfolders, files in os.walk(os.path.join(root, 't3toolbox')):
        subfolders[:] = sorted(f for f in subfolders if f != '__pycache__')
        out += [os.path.relpath(os.path.join(folder, f), root) for f in sorted(files) if f.endswith('.py')]
    return out


def read_source(file: str, source: str) -> typ.List[Comment]:
    """Every signature comment of one module's source, classified, and every pattern its annotations state."""
    module = file[:-3].replace(os.sep, '.')
    module = module[:-len('.__init__')] if module.endswith('.__init__') else module
    comments, out, namespace = _comment_lines(source), [], _namespace(module)
    stubs = collections.Counter()                    # function -> its typing.overload stubs so far
    for node, function, nested, targets in _signatures(ast.parse(source), comments):
        case = None
        if any(_name_of(d) == 'overload' for d in node.decorator_list):
            case, stubs[function] = stubs[function], stubs[function] + 1
        annotated = annotated_targets(node, namespace)
        annotated = {**_annotated_self(module, node, function, nested, annotated), **annotated}
        for target, annotation in annotated.items():
            out.append(from_annotation(Comment(file, module, function, nested, annotation.lineno, target,
                                               ast.unparse(annotation), 'words', case=case), annotation))
        if case is not None:
            continue                                 # a stub's trailing comments are words for a person
        targets = [t for t in targets                                                    # '->' holds '->[0][1]'
                   if not any(a == t[0] or (t[0].startswith('->') and a.startswith(t[0])) for a in annotated)]
        stack_word = 'C' if any(_has_group_C(text) for _, _, text in targets) else 'stack'
        for target, line, text in targets:
            out.append(classify(Comment(file, module, function, nested, line, target, text, 'words'), stack_word))
    return out


def _namespace(module: str) -> typ.Optional[typ.Dict[str, typ.Any]]:
    """The names of a module, or None for a source made in a test."""
    try:
        return vars(importlib.import_module(module))
    except ImportError:
        return None


def _name_of(node) -> typ.Optional[str]:
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, 'id', None)


def _annotated_self(module: str, node, function: str, nested: bool, annotated) -> typ.Dict[str, ast.AST]:
    """``self`` of a method where another parameter or the return states a pattern, as an object of its class, where the
    class states its types on its fields: their letters are then those of ``self`` (``match_types`` reads it so too)."""
    parameters = _parameters(node)
    if nested or function.count('.') != 1 or not parameters or parameters[0].arg != 'self' or parameters[0].annotation \
            or not annotated:
        return {}
    cls = getattr(importlib.import_module(module), function.split('.')[0], None) if _namespace(module) else None
    return {'self': ast.copy_location(ast.Constant(cls.__name__), node)} if isinstance(cls, type) and _class_fields(cls) else {}


def from_annotation(comment: Comment, annotation: ast.AST) -> Comment:
    """The record of a pattern that an annotation states: its reading is the library's own. A ``Union`` of several
    classes whose fields state their types has one reading for each class: a value fits the one of its class."""
    try:
        names = vars(importlib.import_module(comment.module))
    except ImportError:                              # a source made in a test
        names = {**vars(typ), **vars(common), Spec.__name__: Spec}
    try:
        evaluated = eval(compile(ast.Expression(annotation), comment.file, 'eval'), dict(names))
        whole = evaluated
        evaluated = _without_statements(whole, names)        # its frame, point and properties are not a pattern
        if evaluated is not whole and not _states_pattern(evaluated, names):
            return comment                               # it states nothing else
        choices, specs = _letters_by_frame(_annotation_choices(evaluated, names), whole, names), _specs(evaluated)
    except Exception as e:                           # noqa: BLE001 (the library's refusal, or a name not defined)
        return comment._replace(cls='unreadable', reason='%s' % e)
    spaces = {spec.space for spec in specs}
    if len(spaces - {None}) == 1 and all(cls is not None and not any(spec.space for _, field in _class_fields(cls)
                                                                     for spec in _specs(field)) for cls, _ in choices):
        spaces -= {None}    # an object of a class with no space of its own, written out: the space one field states
    elif len(spaces - {None}) == 1 and all(spec.space or spec.value or 'HOST' in (spec.tags or '').split()
                                           or not (spec.shape or spec.len) for spec in specs):
        spaces -= {None}    # a uniform object written out: its arrays state the space; its shape and masks have none
    if spaces <= {None} and comment.target not in ('self', '->') and not comment.target.startswith('->'):
        # a parameter that names a class alone has the space its fields state (a tangent's coordinates are in X)
        spaces = {spec.space for cls, _ in choices if cls is not None for _, field in _class_fields(cls)
                  for spec in _specs(field) if spec.space} or spaces
    return comment._replace(cls='read', readings=tuple((None, pattern.text) for _, pattern in choices),
                            classes=tuple(None if cls is None else cls.__name__ for cls, _ in choices),
                            patterns=tuple(pattern for _, pattern in choices),
                            name=specs[0].name if len(specs) == 1 else None,
                            space=spaces.pop() if len(spaces) == 1 else None,
                            space_lost=comment.written if len(spaces) > 1 else None)


def read_library(root: str = REPO) -> typ.List[Comment]:
    """Every signature comment of the library, classified."""
    out = []
    for file in library_files(root):
        with open(os.path.join(root, file), encoding='utf-8') as f:
            out += read_source(file, f.read())
    return out


def admitted_groups(comments: typ.Iterable[Comment]) -> typ.Dict[str, typ.Tuple[str, ...]]:
    """What a function's signature admits for each group of axes that it writes (a stack ``W``, ``K``, ``C``, ``S``; the
    jet axes ``F``, ``F_in[i]``; ...), from its read comments: {name: the cases of GROUP_CASES}. The one place that says so:

    - ``C`` is on every core. So where the signature writes an argument's TT cores with no group (an optimizer's
      ``x0``), it admits ``C`` empty only, though a batch beside it is of a class that has a ``C``;
    - any other group admits both, but those of NEVER_EMPTY, which are left out. The language cannot say that a group is
      nonempty."""
    patterns = [(c.target, p) for c in comments if c.cls == 'read'
                for p in c.patterns or [type_pattern(text) for _, text in c.readings]]
    written = {name for _, p in patterns for name, kind in p.names if kind in ('group', 'mode group')}
    admitted = {name: GROUP_CASES for name in sorted(written.difference(NEVER_EMPTY))}
    if 'C' in admitted and any(_cores_without_a_group(p) for target, p in patterns if not target.startswith('->')):
        admitted['C'] = ('empty',)
    return admitted


def _cores_without_a_group(pattern) -> bool:
    """Whether a pattern has a sequence of arrays of three axes (TT cores), and no group of axes anywhere."""
    return not any(kind in ('group', 'mode group') for _, kind in pattern.names) and any(
        leaf.length and sum(len(term.axes) for term in leaf.expr or () if isinstance(term, Axes)) == 3
        for leaf in _leaves(pattern.body))


def unreadable_counts(comments: typ.Iterable[Comment]) -> typ.Dict[str, int]:
    """file -> its number of unreadable comments (files with none are absent)."""
    return dict(sorted(collections.Counter(c.file for c in comments if c.cls == 'unreadable').items()))


###############################################################################
# Does a comment claim a shape?
###############################################################################

_GROUP = r'(?:W|C|K|F|S|M|F_in_i|F_in|stack_shape|stack|\[K\]|\[W\])'
_CLAIM = re.compile(r'''
      \b(?:shape|elm_shapes?|len|value|elm_value)\s*=          # a keyword
    | \blen-\w
    | \(\s*d\s*(?:[+-]\s*\d+\s*)?,\s*\)                        # (d,) (d+1,)
    | (?<![\w.])%s\s*\+\s*[(\[A-Za-z~]                         # a group joined to a term
    | [)\]]\s*\+\s*[(\[~A-Za-z]                                # a term joined to a group
    | \bstack_shape\b
    | \[\(                                                     # a bracketed leg
    | (?:^|[:|,]\s*)\((?:[^()]|\([^()]*\))*,(?:[^()]|\([^()]*\))*\)\s*(?:$|[|;,])   # a bare tuple of sizes
    ''' % _GROUP, re.X)


def claims_shape(text: str) -> bool:
    """Whether a comment claims a shape, a value or a container (and so is not words); also a boundary argument of the
    metric, ``'open' | 'ones'``, whose alternatives are a quoted string and ``None``."""
    head = text.split(';')[0].strip()
    return bool(_CLAIM.search(text)) or head in ('C', 'K', 'W', 'K+C', 'W+K+C', 'stack') or \
        _STRINGS_AND_NONE.fullmatch(head) is not None


_STRINGS_AND_NONE = re.compile(r"(?=.*\bNone\b)(?=.*')(?:'[^']*'|None)(?:\s*\|\s*(?:'[^']*'|None))+")


def _has_group_C(text: str) -> bool:
    """Whether a comment writes the group C (the stack of base points)."""
    return re.search(r'(?:^|[+=(,|\s])~?C(?=\s*(?:\+|,|;|\||$|\)))', text) is not None


###############################################################################
# The rewrites of a body.
###############################################################################

_FAMILY = '|'.join(FAMILIES)
_GLUED = re.compile(r'(?<![\w\[.])(%s)(i|\(i\s*([+-])\s*1\)|0|d|\(d\s*-\s*1\))(?![\w\[(])' % _FAMILY)
_OTHER_INDEX = re.compile(r'(?<![\w\[.])(%s)([1-9]\d*|\([^()]*\))(?![\w\[(])' % _FAMILY)
_GLUED_OTHER = re.compile(r'(?<![\w\[.])([A-Za-z][A-Za-z0-9_]*?)(i|_[ijk]|\(i\s*[+-]\s*1\))(?![\w\[(])')
_WHOLE = re.compile(r'\(\s*(%s)0\s*,\s*\.\.\.\s*,\s*\1(?:d|\(d\s*-\s*1\))\s*\)' % _FAMILY)


def _index(glued: str) -> str:            # 'i' -> 'i', '(i+1)' -> 'i+1'
    return re.sub(r'[\s()]', '', glued)


def _rewrite_names(body: str, stack_word: str, done: typ.List[str]) -> str:
    """The rewrites of the names in a body: F_in_i, glued families, whole families, stack_shape, [K], bare legs."""
    def step(name, new):
        nonlocal body
        if new != body:
            done.append(name)
            body = new

    step('F_in_i', re.sub(r'\bF_in_i\b', 'F_in[i]', body))
    step('bare leg', re.sub(r'\[(%s)(?:\[(0|d)\]|(0|d))\]' % _FAMILY,
                            lambda m: '[(%s[%s],)]' % (m.group(1), m.group(2) or m.group(3)), body))
    if _WHOLE.search(body):
        done.append('whole family')
    for match in _OTHER_INDEX.finditer(body):
        if not re.fullmatch(r'\((?:i\s*[+-]\s*1|d\s*-\s*1)\)', match.group(2)):
            raise Unreadable('glued index: %s, a family at a place the old spelling leaves unclear (0- or 1-based?)'
                             % match.group(0))
    step('glued family', _GLUED.sub(lambda m: '%s[%s]' % (m.group(1), _index(m.group(2))), body))
    for match in _GLUED_OTHER.finditer(body):
        if match.group(1) not in ('', 'F_in[') and not body[match.end():].startswith('['):
            raise Unreadable('glued name: %s is not a family of the vocabulary, so it cannot be told whether it is '
                             'one size or %s[i]' % (match.group(0), match.group(1)))
    step('stack_shape', re.sub(r'\bstack_shape\b(?!\s*=)', stack_word, body))
    step('[K]', re.sub(r'\[K\]', 'K', body))
    return body


def _split_top(text: str, separator: str) -> typ.List[str]:
    """``text`` split at ``separator`` outside brackets and braces (a tuple's parts, ``(Vc, Hc) with Vc {...}``)."""
    out, depth, start = [], 0, 0
    for k, ch in enumerate(text):
        depth += (ch in '([{') - (ch in ')]}')
        if depth == 0 and text.startswith(separator, k):
            out.append(text[start:k])
            start = k + len(separator)
    return out + [text[start:]]


def _rewrite_body(body: str, stack_word: str, done: typ.List[str]) -> typ.List[str]:
    """The canonical text of a body, or two (with and without an unguarded [W]). Raises Unreadable."""
    body = _rewrite_names(body.strip(), stack_word, done)
    pieces = [p.strip(' ,').replace('ragged+or+uniform', 'ragged or uniform')       # the tag is not two alternatives
              for p in _split_top(body.replace('ragged or uniform', 'ragged+or+uniform'), ' or ')]
    if len(pieces) > 1:
        done.append('or None' if 'None' in pieces else 'or')
        body = ' | '.join(pieces)
    fields = _split_top(body, ',')
    for k, field in enumerate(fields[:-1]):
        if field.lstrip().startswith('(') and fields[k + 1].strip().startswith('elm_shapes'):
            done.append('each len=d')
            fields.insert(k + 1, ' each len=d')
            break
    for k, field in enumerate(fields[:-1]):
        if re.fullmatch(r'\s*len\s*=\s*[\w+\-]+\s*', field) and not re.match(r'\s*\w+\s*=', fields[k + 1]) and \
                '|' not in fields[k + 1] and '=' not in fields[k + 1] and re.match(r'\s*[\[(~A-Z]', fields[k + 1]) and \
                re.search(r'[(+\[]', fields[k + 1]):
            done.append('elm_shape=')
            fields[k + 1] = ' elm_shape=' + fields[k + 1].strip()
    body = ','.join(fields)
    if '[W]' not in body:
        return [body]
    done.append('[W]')
    return [re.sub(r'\[W\]', 'W', body), re.sub(r'\[W\]\s*\+\s*|\s*\+\s*\[W\]', '', body)]


def _read(body: str, stack_word: str, alone: bool, role: str) -> typ.Tuple[typ.List[str], typ.List[str]]:
    """The readings of one body (no role, no note) and the rewrites they took. ``alone``: the body is not one of
    several kinds, so a bare tuple or group with no keyword cannot be told from a value. Raises Unreadable or
    SyntaxError."""
    if re.search(r"(?<!'s )\bshapes?\b", role) and '=' not in body:      # "z's shape": it has z's shape
        raise Unreadable('the prose says "shape" and the body has no keyword: the value may be the shape itself '
                         '("%s")' % role[:40])
    with_parts = 'elm_shapes' in body or re.search(r'\)\s+with\s', body)      # '(Vc, Hc) with Vc {...}': its parts
    for names in [] if with_parts else re.findall(r'\(([^()]*,[^()]*)\)', body):
        names = [n.strip() for n in names.split(',') if n.strip()]
        if len(names) > 1 and (all(re.fullmatch(r'[DULRVHBG](?:c|_dot|_sc)?', n) for n in names)
                               or any(re.fullmatch(_PART, n) and len(n) > 2 for n in names)):
            raise Unreadable('a tuple named by its parts, without elm_shapes: %s' % body[:60])
    done = []
    texts = _rewrite_body(body, stack_word, done)
    readings = []
    for text in texts:
        pattern = type_pattern(text)
        lower = [name for name, kind in pattern.names if kind in ('group', 'mode group')
                 and not (name[0].isupper() or name == 'stack')]
        if lower:
            raise SyntaxError('a word read as a group: %s' % ', '.join(lower))
        if alone and isinstance(pattern.body, Leaf) and not pattern.body.length and not re.search(r'\b(?:shape|len|value)\s*=', body):
            groups = all(isinstance(term, Group) for term in pattern.body.expr)
            if groups or len(pattern.body.expr) == 1:          # 'K+C', '(Na, Rb)': a shape, or the value itself?
                raise Unreadable('a bare %s with no keyword: a shape or a value? %s'
                                 % ('group' if groups else 'tuple', body[:50]))
        if isinstance(pattern.body, Given):
            raise SyntaxError('NAME = ... documents a given; here it is a keyword the language lacks: %s' % text)
        readings.append(pattern.text)
    return readings, done


###############################################################################
# Finding the body in a comment.
###############################################################################

_MAP = re.compile(r'->|→')
_PART = r'[DULRVHBG](?:c|_dot|_sc)?|\w*(?:cores?|supercores?|_sc|_dot|dirs|weights|masks?|coordinates)\w*|' \
        r'tucker|tt|down|up|left|right|shape'


def _cuts(head: str) -> typ.Tuple[typ.List[int], typ.List[int]]:
    """Where a body may start and end in the head of a comment: after and before a top-level ':', ',', '.' or space
    (a start only after the first three, or at a keyword)."""
    starts, ends, depth = [0], [len(head)], 0
    for k, ch in enumerate(head):
        depth += (ch in '([') - (ch in ')]')
        if depth:
            continue
        if ch in ':,.' and (k + 1 == len(head) or head[k + 1] == ' '):
            starts.append(k + 1)
            ends.append(k)
        elif ch == ' ' or head.startswith('--', k) or ch == '—':
            ends.append(k)
        if re.match(r'(?<![\w=])(?:shape|len|value|elm_shape)\s*=', head[k:]) and (k == 0 or head[k - 1] == ' '):
            starts.append(k)
    return sorted(set(starts)), sorted(set(ends), reverse=True)


def _states_shape(prose: str) -> bool:
    """Whether prose around a body states a shape too (then the cut would be a guess)."""
    if re.match(r'[\s(]*(?:\||\+|or\b)', prose) or re.search(r'\[[WK]\]|\bbroadcast', prose):
        return True                                  # another alternative, a term in prose, a looser shape
    tuples = re.search(r'\([^()]*,[^()]*\)', prose)
    return bool(claims_shape(prose) or tuples) and not re.fullmatch(r'[\s\w.,:\'-]*', prose)


def _locate(
        head:        str,          # a comment before its first ';', or one kind's part of it
        stack_word:  str,          # what stack_shape becomes
        alone:       bool = True,  # False for one kind's part: a bare body is read as a shape there
        outer:       str = '',     # the prose before the kinds
) -> typ.Tuple[str, str, typ.List[str], typ.List[str]]:   # (role as written, implicit note, readings, rewrites)
    """Find the body: the longest readable text from the earliest start whose role is prose. Raises
    Unreadable."""
    starts, ends = _cuts(head)
    error = None
    for start in starts:
        role = head[:start].strip(' ,.:')
        if role and (_states_shape(role) or '=' in role or _MAP.search(role) or re.search(r'\bor\s*$', role)
                     or re.search(r'\b(?:each|per|scalar|ragged|uniform|packed)\b', role)      # another form
                     or head[start - 1] == ' ' and head[:start].rstrip()[-1:] not in (':', ',', '.')):
            break                                    # 'supercore shape = ...': the value may be the shape
        longest = None                               # why the longest candidate from this start did not read
        for end in (e for e in ends if e > start):
            body = head[start:end].strip(' ,.:')
            whole = start == 0 and end == len(head)
            if not body or len(_split_top(body, ':')) > 1 or not (
                    re.search(r'[=+(|]', body) or whole and re.fullmatch(r'[A-Z]\w*|stack', body)):
                continue                             # a word alone is prose, not a group
            try:
                readings, done = _read(body, stack_word, alone, outer + ' ' + role)
            except (Unreadable, SyntaxError) as e:      # the longest's error; an Unreadable says more
                longest = e if longest is None or isinstance(e, Unreadable) > isinstance(longest, Unreadable) \
                    else longest
                continue
            note = head[end:].strip(' ,.:-—')
            if note and _states_shape(note):
                if isinstance(longest, Unreadable):
                    raise longest
                raise Unreadable('ambiguous end: the prose after the body states a shape too ("%s")' % note[:40])
            if re.search(r'\bstacks?\b', role) and all(re.fullmatch(r'[\w~+]*', r.split('=')[-1])
                                                        for r in readings):
                raise Unreadable('names a stack: "%s" says what a stack is, not the shape of the value' % role)
            return head[:start], note, readings, (['role'] if role else []) + done + (['note'] if note else [])
        error = longest or error
    raise Unreadable(_reason(head, error))


def _reason(head: str, error: typ.Optional[BaseException]) -> str:
    """The reason a head that claims a shape has no reading: the first kind that fits, then the reader's error."""
    if isinstance(error, Unreadable):
        return str(error)
    detail = str(error).split(': ', 1)[-1] if error is not None else 'no body found'
    plain = re.sub(r'\w\(i\s*[+-]\s*1\)|\[i\s*[+-]\s*1\]|\(d\s*-\s*1\)', 'x', head)   # glued indices are not arithmetic
    checks = [
        ('the index i is the position' in detail or 'a group per mode is written' in detail,
         'one element: [i] outside a sequence, the length unstated'),
        (_MAP.search(head), 'a map: input -> output'),
        (re.search(r'\bmin\(|\bmax\(|\w\s*\*\s*\w|\)\s*\*|\b[a-z]\w*\s*[+-]\s*\d|\w\s*\+\s*k\d', plain),
         'arithmetic in a shape'),
        (re.search(r'\(\s*\.\.\.|\.\.\.\s*\)|\+\s*\.\.\.|(?<!\.)\.\.\s*,', _WHOLE.sub('', plain)),
         'the anonymous ...: write a group'),
        (re.search(r'\bpacked\b|\buniform\b|\bragged\b', head), 'the form in prose (packed, uniform, ragged)'),
        (re.search(r'\bdtype\s*=', head), 'dtype=: the language writes the dtype as a tag'),
        (re.search(r'\belm_shape\s*=', head) and not re.search(r'\blen\s*=', head), 'elm_shape= with no len='),
        (re.search(r'\beach\b|\bper\b', head), 'a container in prose (each, per)'),
        (re.search(r'\bstack(?:_shape)?\b(?!\s*\+)', head), 'names a stack, not the shape of the value'),
    ]
    for hit, reason in checks:
        if hit:
            return reason + ': ' + head[:60]
    return 'not in the language: ' + detail[:90]


###############################################################################
# One comment.
###############################################################################

_KIND_MARK = re.compile(r'(?:^|(?<=[;,|:.]))\s*\b(probe|apply|entries)\b\s*:?\s+(?=\S)')
_NONE_NOTE = re.compile(r'\s*None\s*(?:=|:|->|→|\bmeans\b|\bif\b|\bfor\b|\(|,)')


def _kind_parts(text: str) -> typ.Optional[typ.Tuple[str, typ.List[typ.Tuple[str, str]], str]]:
    """(role, [(kind, its text)], note) when a comment states the shape of one or more kinds, else None. A kind it
    does not name is left unstated."""
    marks = [m for m in _KIND_MARK.finditer(text) if _top_level(text, m.start(1))
             and not re.match(r'(?:probe|apply|entries)\s+(?:and|or|a|the|one|kind|only)\b', text[m.start(1):])]
    if not marks or len({m.group(1) for m in marks}) != len(marks) or len(marks) == 1 and not claims_shape(
            text[marks[0].end():]):
        return None
    role = text[:marks[0].start(1)].strip(' ,;:|.')
    if _states_shape(role):
        raise Unreadable('kinds: the prose before the kinds states a shape too ("%s")' % role[:40])
    parts, note = [], ''
    for m, nxt in zip(marks, marks[1:] + [None]):
        piece = text[m.end():nxt.start(1) if nxt else len(text)].strip().rstrip(',;|').strip()
        if nxt is None:
            piece, *rest = _split_top(piece, ';')
            note = ';'.join(rest).strip()
        parts.append((m.group(1), piece.strip()))
    return role, parts, note


def _top_level(text: str, k: int) -> bool:
    return all(text[:k].count(a) == text[:k].count(b) for a, b in ('()', '[]', '{}'))


def classify(comment: Comment, stack_word: str = 'stack') -> Comment:
    """The comment with its class, readings, rewrites and reason filled in. ``stack_word`` is what
    ``stack_shape`` becomes: ``'C'`` in a function that writes the group C elsewhere."""
    text = comment.written.strip()
    if not claims_shape(text):
        return _with_space(comment._replace(cls='words'))
    try:
        kinds = _kind_parts(text)
        if kinds is not None:
            role, parts, note = kinds
            readings, done, roles = [], ['kinds'] + (['role'] if role else []), [role]
            for kind, piece in parts:
                piece_role, _, texts, more = _locate(piece, stack_word, False, role)
                readings += [(kind, t) for t in texts]
                done += [d for d in more if d not in done]
                roles.append(piece_role)
            if _NONE_NOTE.match(note):
                readings.append((None, 'None'))
                done.append('None in the note')
            weak = ('kinds',) + (('[W]',) if '[W]' in done else ())
            return _with_name_and_space(comment._replace(cls='read', readings=tuple(readings), rewrites=tuple(done),
                                                         weak=weak), roles)
        head, *notes = _split_top(text, ';')
        role, implicit, texts, done = _locate(head, stack_word)
        for note in notes:
            if re.match(r'\s*(?:or|else|uniform|packed|ragged)\b', note) and claims_shape(note):
                raise Unreadable('the note states another form: "%s"' % note.strip()[:50])
        if (notes and _NONE_NOTE.match(notes[0]) or re.search(r'\bor None\b', implicit)) and \
                not any(t.endswith('| None') or t == 'None' for t in texts):
            texts = [_with_none(t) for t in texts]
            done.append('None in the note')
        weak = ('[W]',) if '[W]' in done else ()
        return _with_name_and_space(comment._replace(cls='read', readings=tuple((None, t) for t in texts),
                                                     rewrites=tuple(done), weak=weak), [role])
    except Unreadable as e:
        return _with_space(comment._replace(cls='unreadable', reason=str(e)))
    except SyntaxError as e:
        return _with_space(comment._replace(cls='unreadable',
                                            reason='not in the language: ' + str(e).split(': ', 1)[-1][:90]))


def _with_none(text: str) -> str:
    return type_pattern(text + ' | None').text


###############################################################################
# The name and the space.
###############################################################################

_SPACE_START = re.compile(r'(?:(?:P_in(?:_i)?|P|V_i|X|Y|E)\*|Y|ℝ|index\^d)(?=\s|$)|\S*⊗')   # a space in prose


def _space_of(field: str) -> typ.Optional[str]:
    """The space a field of a role writes, ``P_in`` read as ``P``; None if the field is not a space."""
    words = re.sub(r'\bP_in(?:_i)?(?=[⊗*\s]|$)', 'P', field.strip()).split()
    if len(words) in (1, 2) and words[1:] in ([], ['flipped']) and all(f in SPACES for f in words[0].split('⊗')):
        return ' '.join(words)
    return None


def _role_name_and_spaces(role: str) -> typ.Tuple[typ.Optional[str], typ.List[str], bool]:
    """(name, the spaces written, whether a field starts with a space and goes on in prose) of a role as written.
    Before a top-level ':' is the name, or, of several fields, the name and a space; after it, spaces and prose."""
    parts = _split_top(role.strip().rstrip(' ,.'), ':')
    before, after = parts[0], (':'.join(parts[1:]) if len(parts) > 1 else None)
    heads = [f.strip() for f in _split_top(before, ',') if f.strip()]
    tails = [f.strip() for f in _split_top(after or '', ',') if f.strip()]
    spaces, prose, lost = [], [], False
    for k, field in enumerate(heads + tails):
        in_tail = k >= len(heads)
        if in_tail and claims_shape(before):         # '(d,)+C+(m, k): Y': a shape, then a name
            lost = lost or bool(_space_of(field))
            continue
        alone = not in_tail and after is not None and len(heads) == 1      # 'z:', 'Y*:', 'Y:'
        if field == 'flipped' and spaces and not spaces[-1].endswith('flipped'):
            spaces[-1] += ' flipped'                 # 'Y, flipped'
        elif _space_of(field) and alone and re.fullmatch(r'[A-Za-z_]\w*', field):
            lost = True                              # 'Y: ...': the space Y, or a matrix named Y?
        elif _space_of(field):
            spaces.append(_space_of(field))
        elif _SPACE_START.match(field):
            lost = True                              # 'Y* in Taylor coordinates'
        elif not in_tail:
            prose.append(field)
    return (', '.join(prose) or None), spaces, lost


def _with_space(comment: Comment) -> Comment:
    """A comment that is words or unreadable, with the space its prose writes before any ';' (its name is not
    kept: the whole comment is prose)."""
    _, spaces, lost = _role_name_and_spaces(_split_top(comment.written, ';')[0])
    return comment._replace(space=spaces[0] if len(set(spaces)) == 1 else None,
                            space_lost=(comment.written if lost or len(set(spaces)) > 1 else None))


def _with_name_and_space(comment: Comment, roles: typ.List[str]) -> Comment:
    """A read comment with its name and space, from its roles (one, or one per kind and the prose before the kinds)
    and its readings."""
    names, spaces, lost = [], [], [r.strip() for r in roles if _role_name_and_spaces(r)[2]]
    for role in roles:
        name, written, _ = _role_name_and_spaces(role)
        names += [name] if name else []
        spaces += written
    spaces += [type_pattern(text).space for _, text in comment.readings if type_pattern(text).space]
    rewrites = comment.rewrites + (('P_in',) if any(re.search(r'\bP_in', r) for r in roles) else ())
    if len(set(spaces)) > 1:
        lost.append('two spaces: ' + ', '.join(sorted(set(spaces))))
    return comment._replace(name=names[0] if names else None, space=spaces[0] if len(set(spaces)) == 1 else None,
                            space_lost='; '.join(lost) or None, rewrites=rewrites)
