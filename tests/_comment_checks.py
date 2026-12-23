# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Six static checks of the signature comments: a test helper (not a test file), shared by
``test_comment_checks.py`` and ``tools/signature_comments.py``. Each reads the comments through
``_signature_comments.py`` and returns its findings with its counts.

- :py:func:`self_consistency`: a comment agrees with itself. Its space against its shape (``P`` with a leading jet
  block, ``V_i`` with the axis ``(N[i],)``, ...), a registered sampling variable's name against the engine's table
  (``_SHAPES``, ``_KIND_SHAPES``), its stacks in the order ``W``, ``K``, ``C``.
- :py:func:`seam`: families across the seam. A function where an input binds a family that no return uses while a
  return uses a family of the same sort (mode or bond) that no input binds: one family written two ways, or a size
  the function makes (an SVD's kept rank).
- :py:func:`flows`: a value of one declared space passed where another is due. Within one function body, one
  doctest or one docs page: a name assigned from a call whose return comment has a space, or the call itself, passed
  as the argument of a call whose parameter comment has another.
- :py:func:`call_against_comment`: in a function that calls ``match_types``, the call states what the comments state.
  Each argument the call parses under a parameter's name has the pattern that parameter's comment reads as (a named
  pattern is compared by its text; the name, the space and the note are not compared), and each parameter whose
  comment claims a shape is parsed. An object of a frontend class, parsed as ``x=(x.data, PATTERN)``, has its type
  in its annotation and needs no comment.
- :py:func:`annotation_against_comment`: in a function that calls ``match_types``, each annotation admits what its
  comment allows. A tuple of ``k`` named parts is annotated as a tuple of ``k`` elements (``...`` and a bare ``Tuple``
  do not say how many); a ``None`` or a quoted string among the alternatives is admitted; ``ragged or uniform`` admits
  a sequence and an array, a per-mode body with no form word a sequence, ``uniform`` and ``shape=`` an array (or a
  number where the shape is ``()``). An annotation the check cannot read (``typ.Any``, an alias, a class) passes.
- :py:func:`calls_on_annotations`: in a function that opens with ``match_types(f, locals())``, which reads its patterns
  from its annotations, the call is the first statement and names that function, and every parameter that may be an
  array has a pattern. Checks 4 and 5 have nothing to compare there: the annotation is the one statement.

A comment that is unreadable, or that has no space, is skipped by the rules that need it.
"""
import ast
import collections
import doctest
import importlib
import itertools
import os
import re
import typing as typ

from t3toolbox.backend.base.type_patterns import (BOND_FAMILIES, JET_BLOCKS, MODE_FAMILIES, STACKS, Alternatives,
                                                  Axes, Bracket, Constant, Group, Leaf, Parts, Sum, Whole, _axis_text, _leaves,
                                                  type_pattern)
from t3toolbox.backend.sampling.sampling_variables import _KIND_SHAPES, _SHAPES

import _signature_comments as reader

KINDS = ('probe', 'apply', 'entries')
Y_OF = {'probe': ('P⊗V_i*', 'P*⊗V_i'), 'apply': ('P', 'P*'), 'entries': ('ℝ', 'ℝ')}     # kind -> (Y*, Y)
TUCKER_RANKS = tuple(f for f in MODE_FAMILIES if f != 'N')                               # n, nD, nU
STEP_LETTERS = {'N': 'N', 'nD': 'n', 'nU': 'n', 'rL': 'r', 'rR': 'r', 'rG': 'r'}          # a step's own size names


class Finding(typ.NamedTuple):
    key:     str         # stable across edits elsewhere: what the committed list is keyed by
    where:   str         # file:line
    written: str         # the comment, or the source, as written
    read:    str         # as read
    what:    str         # what disagrees


def kind_of(function: str) -> typ.Optional[str]:
    """The kind a function's name says (``probe_data_metric``, ``T3Tangent.apply_transpose``), else None."""
    m = re.search(r'(?:^|_)(probe|apply|entries)(?:_|$)', function.split('.')[-1])
    return m.group(1) if m else None


def expand(space: str, kind: typ.Optional[str]) -> typ.FrozenSet[str]:
    """The spaces ``space`` stands for: ``Y*`` and ``Y`` by kind (all three where the kind is unknown)."""
    base, flipped = (space[:-len(' flipped')], ' flipped') if space.endswith(' flipped') else (space, '')
    if base not in ('Y', 'Y*'):
        return frozenset([space])
    return frozenset(Y_OF[k][base == 'Y'] + flipped for k in ([kind] if kind else KINDS))


###############################################################################
# 1. A comment agrees with itself.
###############################################################################

class _Leaf(typ.NamedTuple):
    leaf:      Leaf
    tags:      typ.Tuple[str, ...]
    part:      typ.Optional[int]     # the index of its part in a tuple of parts
    parts:     int                   # how many parts the tuple has (1 outside one)


def _array_leaves(pattern, part=None, parts=1) -> typ.Iterator[_Leaf]:
    body = pattern.body
    if isinstance(body, Leaf) and body.expr is not None and body.keyword in ('shape', 'elm_shape'):
        yield _Leaf(body, pattern.tags, part, parts)
    elif isinstance(body, Parts):
        for k, p in enumerate(body.patterns):
            yield from _array_leaves(p, k, len(body.patterns))
    elif isinstance(body, Alternatives):
        for member in body.members:
            yield from _array_leaves(member)


def _is_jet_block(term) -> bool:
    """A jet block: the matcher's (F, F_in), the leaf sizes F_leaf of the reference, or the member of one of them at a site, F_in_i."""
    return isinstance(term, Group) and (term.name[:-2] if term.name.endswith('_i') else term.name) in JET_BLOCKS + ('F_leaf',)


def _is_member(leaf: Leaf) -> bool:
    """Whether an array is the member at one site i of an object with one array per mode, by its axes: ``(nU_i, N_i)``."""
    return leaf.length is None and any(str(a.name).endswith('_i') for t in leaf.expr if isinstance(t, Axes) for a in t.axes)


def _view(leaf: Leaf) -> typ.Tuple[bool, bool, typ.List]:
    """(per mode, a uniform array ``shape=(d,)+...``, whose sizes are padded widths with no index, the terms after the mode
    axis)."""
    return leaf.length == ('d', 0), leaf.keyword == 'shape' and leaf.length is not None, list(leaf.expr)


def _last_axis(terms):
    """The last single axis, past a bracketed right leg."""
    while terms and isinstance(terms[-1], Bracket):
        terms = terms[:-1]
    return terms[-1].axes[-1] if terms and isinstance(terms[-1], Axes) and terms[-1].axes else None


def _is(axis, letters, old: bool) -> bool:
    """Whether an axis is a member [i] of one of ``letters`` (in a uniform array, the bare letter);
    ``nD_G``, of an object at another frame, is an ``nD``, and ``N_i``, ``rL_i1`` are the sizes at one site."""
    return axis is not None and str(axis.name).split('_')[0] in letters and (axis.index == ('i', 0) or str(axis.name).endswith('_i')
                                                                            or old and axis.index is None)


def _text(axis) -> str:
    return '(%s,)' % _axis_text(axis) if axis is not None else 'no single axis'


def _stack_problems(terms) -> typ.List[str]:
    found = [t.term.name if isinstance(t, Bracket) else t.name for t in terms
             if isinstance(t, Group) or isinstance(t, Bracket) and isinstance(t.term, Group)]
    found = [g for g in found if g in STACKS]
    if found != sorted(found, key=STACKS.index) or len(set(found)) != len(found):
        return ['stacks: %s, not in the order W, K, C' % '+'.join(found)]
    return []


def _block_problem(terms, old: bool, which: typ.Optional[str]) -> typ.Optional[str]:
    """Whether the terms after the stacks are a Tucker block (Tucker rank, N[i]) or a TT block (bond, Tucker rank,
    bond); ``which`` names the one required."""
    k = 0
    while k < len(terms) and (isinstance(terms[k], Group) or isinstance(terms[k], Bracket)
                              and isinstance(terms[k].term, Group)):
        k += 1
    rest = terms[k:]
    axes = rest[0].axes if len(rest) == 1 and isinstance(rest[0], Axes) else ()
    tucker = len(axes) == 2 and _is(axes[0], TUCKER_RANKS, old) and _is(axes[1], ('N',), old)
    tt = len(axes) == 3 and _is(axes[1], TUCKER_RANKS, old) and str(axes[0].name)[:1] == 'r' and \
        str(axes[2].name)[:1] == 'r'
    if (which == 'Tucker' and tucker) or (which == 'TT' and tt) or (which is None and (tucker or tt)):
        return None
    return 'the shape after the stacks is not a %s block' % (which or 'Tucker or a TT')


def space_problems(space: str, leaves: typ.List[_Leaf]) -> typ.List[str]:
    """What in the shapes disagrees with one space (``Y`` already expanded)."""
    factors = space.replace(' flipped', '').split('⊗')
    out = []
    for lf in leaves:
        per_mode, old, terms = _view(lf.leaf)
        jets = bool(terms) and _is_jet_block(terms[0])
        if ('P' in factors or 'P*' in factors) and not jets:
            out.append('%s: the shape does not lead with a jet block' % space)
        if not ('P' in factors or 'P*' in factors) and jets:
            out.append('%s has no P, and the shape leads with the jet block %s' % (space, terms[0].name))
        if 'V_i' in factors or 'V_i*' in factors:
            if not per_mode and not _is_member(lf.leaf):
                out.append('%s: not per mode' % space)
            elif not _is(_last_axis(terms), ('N',), old):
                out.append('%s: the last axis is %s, not (N[i],)' % (space, _text(_last_axis(terms))))
        if ('X' in factors or 'X*' in factors) and 'bool' not in lf.tags:   # a mask of an object is not in its space
            which = None if lf.parts != 2 else ('Tucker', 'TT')[lf.part]
            problem = _block_problem(terms, old, which)
            if problem:
                out.append('%s: %s' % (space, problem))
        if 'index^d' in factors and not (per_mode and 'int' in lf.tags):
            out.append('index^d: %s' % ('the tag int is not written' if per_mode else 'not per mode'))
        if 'ℝ' in factors and (per_mode or any(a.name == 'N' for t in terms if isinstance(t, Axes) for a in t.axes)
                               or any(isinstance(t, Whole) and t.name == 'N' for t in terms)):
            out.append('ℝ: the shape has a mode axis')
    return sorted(set(out))


def registered(name: typ.Optional[str]) -> typ.Optional[typ.Tuple[str, bool]]:
    """(the variable, whether one member of it is meant) when a comment's name is a row of the engine's table."""
    if not name:
        return None
    base, member = (name[:-3], True) if name.endswith('[i]') else (name, False)
    return (base, member) if base in _SHAPES and not base.startswith('_') else None


def name_problems(variable: str, member: bool, kind: typ.Optional[str], leaves: typ.List[_Leaf]) -> typ.List[str]:
    """What disagrees with the variable's row of ``_SHAPES`` (by kind, ``_KIND_SHAPES``)."""
    index, jets, size = _KIND_SHAPES.get(kind, {}).get(variable, _SHAPES[variable])
    out = []
    for lf in leaves:
        per_mode, old, terms = _view(lf.leaf)
        length = lf.leaf.length
        if member or index == 'one':
            if lf.leaf.keyword != 'shape' or old:
                out.append('%s: %s, so one array' % (variable, 'one member' if member else 'one per call'))
        elif index in ('site', 'mode', 'bond') and not per_mode:
            out.append('%s: a %s variable, so len=d' % (variable, index))
        has_jets = bool(terms) and isinstance(terms[0], Group) and terms[0].name in JET_BLOCKS
        if jets == 'none' and has_jets:
            out.append('%s: no jet axes in its row' % variable)
        elif jets != 'none' and not has_jets and kind != 'entries':
            out.append('%s: jet axes in its row, and the shape has no jet block' % variable)
        if size in ('V', 'VD', 'H', 'HG'):
            problem = _block_problem(terms, old, 'Tucker' if size in ('V', 'VD') else 'TT')
            if problem:
                out.append('%s: %s' % (variable, problem))
        elif size is not None:
            letters = ('rL', 'rR') if size == 'rG' else (size,)
            axis = _last_axis(terms)
            if index == 'bond' and variable.startswith('nu') and axis is not None and axis.index and axis.index[1] == 1:
                axis = axis._replace(index=(axis.index[0], 0))          # nu[i] is on bond i + 1
            fits = _is(axis, letters, old) or member and axis is not None and axis.index is None and (
                axis.name in letters or str(axis.name).startswith(STEP_LETTERS[size]))
            if not fits:
                out.append('%s: the last axis is %s, not its size %s' % (variable, _text(axis), size))
    return sorted(set(out))


def self_consistency(comments: typ.List[reader.Comment]) -> typ.Tuple[typ.List[Finding], typ.Dict[str, int]]:
    """The findings of check 1, and its counts."""
    counts, findings = collections.Counter(), []
    for c in comments:
        counts[c.cls] += 1
        counts['skipped: unreadable, with a space'] += c.cls == 'unreadable' and bool(c.space)
        if c.cls != 'read':
            continue
        counts['space'] += bool(c.space)
        counts['space lost'] += bool(c.space_lost)
        variable = registered(c.name)
        counts['registered name'] += bool(variable)
        problems = []
        for label, text in c.readings:
            leaves = list(_array_leaves(type_pattern(text)))
            kind = label or kind_of(c.function)
            problems += [p for lf in leaves for p in _stack_problems(lf.leaf.expr)]
            if c.space:
                tries = [space_problems(s, leaves) for s in sorted(expand(c.space, kind))]
                problems += min(tries, key=len)
            if variable:
                problems += name_problems(variable[0], variable[1], kind, leaves)
        for what in sorted(set(problems)):
            findings.append(Finding('%s:%s %s: %s' % (c.module, c.function, c.target, what), '%s:%d' % (c.file, c.line),
                                    c.written, ' || '.join(t for _, t in c.readings), what))
    counts['findings'] = len(findings)
    return findings, dict(counts)


###############################################################################
# 2. Families across the seam.
###############################################################################

def family_sort(family: str, pattern) -> typ.Optional[str]:
    """'mode' or 'bond': by the vocabulary, else by how the pattern indexes it from d, else by its first letter."""
    if family in MODE_FAMILIES or family in BOND_FAMILIES:
        return 'mode' if family in MODE_FAMILIES else 'bond'
    reach = dict(pattern.families).get(family)
    if reach is not None:
        return 'bond' if reach else 'mode'
    return {'n': 'mode', 'N': 'mode', 'r': 'bond'}.get(family[:1])


def _families(comments: typ.Iterable[reader.Comment]) -> typ.Dict[str, str]:
    out = {}
    for c in comments:
        for _, text in c.readings:
            pattern = type_pattern(text)
            out.update({name: family_sort(name, pattern) for name, kind in pattern.names if kind == 'family'})
            for name, bond in _mask_ranks(pattern):
                out[name] = family_sort(name, pattern) if name in MODE_FAMILIES + BOND_FAMILIES else \
                    'bond' if bond or out.get(name) == 'bond' else 'mode'
    return out


def _mask_ranks(pattern) -> typ.Iterator[typ.Tuple[str, bool]]:
    """(the rank a mask is of, ``n`` for ``mn``, and whether it stands where a bond does) for each mask a pattern names: a
    mask of ``d+1`` members, or shifted by one, and the outer axes of three are bonds."""
    for leaf in _leaves(pattern.body):
        entries = [(a, len(leaf.real) == 3 and k != 1) for k, a in enumerate(leaf.real or ())]
        entries += [(leaf.mask, leaf.length[1] == 1)] if leaf.mask is not None else []
        for entry, bond in entries:
            for a in itertools.chain(*entry.products) if isinstance(entry, Sum) else (entry,):
                if a.name[0] == 'm':
                    yield a.name[1:], bond or a.index[1] == 1


def seam(comments: typ.List[reader.Comment]) -> typ.Tuple[typ.List[Finding], typ.Dict[str, int]]:
    """The findings of check 2, and its counts."""
    by_function = collections.defaultdict(list)
    for c in comments:
        by_function[(c.file, c.module, c.function, -1 if c.case is None else c.case)].append(c)
    counts, findings = collections.Counter(), []
    for (file, module, function, case), cs in sorted(by_function.items()):
        inputs = [c for c in cs if not c.target.startswith('->')]
        returns = [c for c in cs if c.target.startswith('->') and c.cls == 'read']
        if not returns:
            continue
        counts['examined: functions with a read return'] += 1
        unreadable = any(c.cls == 'unreadable' for c in inputs)
        counts['of which an input comment is unreadable'] += unreadable
        bound, used = _families(c for c in inputs if c.cls == 'read'), _families(returns)
        pairs = []
        for sort in ('mode', 'bond'):
            unused = sorted(f for f, s in bound.items() if s == sort and f not in used)
            new = sorted(f for f, s in used.items() if s == sort and f not in bound)
            if unused and new:
                pairs.append('%s families: the inputs bind %s, the returns use %s' % (sort, ', '.join(unused),
                                                                                    ', '.join(new)))
        if pairs:
            findings.append(Finding('%s:%s%s' % (module, function, '' if case < 0 else ' case %d' % case),
                                    '%s:%d' % (file, min(c.line for c in returns)),
                                    ' || '.join('%s: %s' % (c.target, c.written) for c in returns),
                                    ' || '.join('%s: %s' % (c.target, t) for c in returns for _, t in c.readings),
                                    '; '.join(pairs) + ('; an input comment is unreadable, and may bind them'
                                                        if unreadable else '')))
    counts['findings'] = len(findings)
    return findings, dict(counts)


###############################################################################
# 3. Flow.
###############################################################################

class Declared(typ.NamedTuple):
    function:  str                                     # module:qualname
    method:    bool                                    # defined in a class: its first parameter is the object
    params:    typ.Tuple[str, ...]                     # in order
    spaces:    typ.Dict[str, str]                      # parameter -> its space; '->', '->[k]' the returns'


def declarations(comments: typ.List[reader.Comment],
                 library: typ.Optional[typ.Dict[str, str]] = None) -> typ.Dict[str, typ.List[Declared]]:
    """The last name of each library function -> what each function of that name declares. ``library``: file ->
    source, read from the repository where not given."""
    spaces = collections.defaultdict(dict)
    for c in comments:
        if c.space and c.case is None:               # a typing.overload stub's is not the definition's
            spaces[(c.file, c.function)][c.target] = c.space
    out = collections.defaultdict(list)
    for file in sorted({f for f, _ in spaces}):
        if library is not None:
            tree = ast.parse(library[file])
        else:
            with open(os.path.join(reader.REPO, file), encoding='utf-8') as f:
                tree = ast.parse(f.read())
        for qualname, node, method in _functions(tree):
            declared = spaces.get((file, qualname))
            if declared:
                a = node.args
                params = tuple(p.arg for p in a.posonlyargs + a.args + a.kwonlyargs)
                module = file[:-3].replace(os.sep, '.')
                out[qualname.split('.')[-1]].append(Declared(module + ':' + qualname, method, params, declared))
    return dict(out)


def _functions(tree, prefix='', in_class=False):
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            yield from _functions(node, prefix + node.name + '.', True)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node, in_class
            yield from _functions(node, prefix + node.name + '.', False)


def _callee(func) -> typ.Optional[str]:
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None


def _kind_in(call: ast.Call) -> typ.Optional[str]:
    """A kind written as a literal argument of a call (``taylor_to_derivatives('apply', ...)``)."""
    for a in list(call.args) + [k.value for k in call.keywords]:
        if isinstance(a, ast.Constant) and a.value in KINDS:
            return a.value
    return None


class _Flow:
    """The passes of one unit of source: a function body, a module's top level, a doctest, a docs page."""

    def __init__(self, table, where, counts, findings):
        self.table, self.where, self.counts, self.findings, self.env = table, where, counts, findings, {}

    def _answer(self, call: ast.Call, slot: typ.Callable) -> typ.Optional[typ.FrozenSet[str]]:
        """The spaces one slot of a call declares, the same in every function of the callee's name; None where no
        function declares it; 'ambiguous' where they differ."""
        name = _callee(call.func)
        found = set()
        for d in self.table.get(name, []):
            key = slot(d)
            if key in d.spaces:
                found.add(expand(d.spaces[key], kind_of(d.function.split(':')[1]) or _kind_in(call)))
        return None if not found else next(iter(found)) if len(found) == 1 else 'ambiguous'

    def _space_of(self, node) -> typ.Optional[typ.FrozenSet[str]]:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Call):
            answer = self._answer(node, lambda d: '->')
            return None if answer == 'ambiguous' else answer
        return None

    def run(self, statements) -> None:
        for statement in statements:
            self._statement(statement)

    def _statement(self, node) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return                                   # a unit of its own
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                self._statement(child)
            else:
                self._expression(child)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self._bind(target, node.value)

    def _bind(self, target, value) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = self._space_of(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for k, element in enumerate(target.elts):
                space = None
                if isinstance(value, ast.Call):
                    answer = self._answer(value, lambda d, k=k: '->[%d]' % k)
                    space = None if answer == 'ambiguous' else answer
                if isinstance(element, ast.Name):
                    self.env[element.id] = space

    def _expression(self, node) -> None:
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                self._call(child)

    def _call(self, call: ast.Call) -> None:
        name = _callee(call.func)
        if name not in self.table:
            return
        bound = [(k, a) for k, a in enumerate(call.args) if not isinstance(a, ast.Starred)
                 and not any(isinstance(b, ast.Starred) for b in call.args[:k])]
        for position, argument in bound + [(k.arg, k.value) for k in call.keywords if k.arg]:
            given = self._space_of(argument)
            if given is None:
                continue

            def slot(d, position=position):
                params = d.params[1:] if d.method and isinstance(call.func, ast.Attribute) else d.params
                return params[position] if isinstance(position, int) and position < len(params) else position
            due = self._answer(call, slot)
            if due is None:
                continue
            if due == 'ambiguous':
                self.counts['skipped: the callee\'s name is ambiguous'] += 1
                continue
            self.counts['passes checked'] += 1
            if not given & due:
                params = {slot(d) for d in self.table[name] if slot(d) in d.spaces}
                param = sorted(params)[0] if params else str(position)
                source = ast.unparse(argument) if hasattr(ast, 'unparse') else '?'
                self.findings.append(Finding(
                    '%s: %s(%s=%s)' % (self.where(None), name, param, source[:60]), self.where(call),
                    source[:100], '%s given' % ' or '.join(sorted(given)),
                    '%s given where %s is due' % (' or '.join(sorted(given)), ' or '.join(sorted(due)))))


def _units(tree) -> typ.Iterator[typ.Tuple[str, typ.List]]:
    """(name, statements) of each unit of a module: its top level and each function body."""
    yield '<top>', tree.body
    for qualname, node, _ in _functions(tree):
        yield qualname, node.body
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            yield node.name, [s for s in node.body if not isinstance(s, (ast.FunctionDef, ast.ClassDef))]


def _run(source: str, label: str, line0: int, table, counts, findings) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        counts['skipped: source that does not parse'] += 1
        return
    for unit, statements in _units(tree):
        def where(node, unit=unit):
            return '%s:%s' % (label, unit) if node is None else '%s:%d' % (label.split(' ')[0], line0 + node.lineno)
        _Flow(table, where, counts, findings).run(statements)
        counts['units'] += 1


def _docstrings(source: str) -> typ.Iterator[typ.Tuple[str, int, str]]:
    """(name, line, the examples' source) of each docstring with examples."""
    parser = doctest.DocTestParser()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc and '>>>' in doc:
                yield getattr(node, 'name', '<module>'), getattr(node, 'lineno', 1), \
                    ''.join(e.source for e in parser.get_examples(doc))


def _markdown_code(text: str) -> str:
    """The python code blocks of a docs page in order, doctest blocks as their examples."""
    blocks = re.findall(r'^```(?:python|pycon|py)?[^\n]*\n(.*?)^```', text, re.M | re.S)
    out = []
    for block in blocks:
        code = ''.join(e.source for e in doctest.DocTestParser().get_examples(block)) if '>>>' in block else block
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        out.append(code)
    return '\n'.join(out)


def flow_sources(root: str = reader.REPO) -> typ.Iterator[typ.Tuple[str, str, int]]:
    """(label, source, first line) of everything the flow check reads: the library's function bodies, the examples,
    the doctests of the library's docstrings, and the code blocks of each docs page (one page, one unit)."""
    for file in reader.library_files(root):
        with open(os.path.join(root, file), encoding='utf-8') as f:
            source = f.read()
        yield file, source, 0
        for name, line, code in _docstrings(source):
            yield '%s (doctest of %s)' % (file, name), code, line
    for folder, sub, files in os.walk(os.path.join(root, 'examples')):
        sub[:] = sorted(s for s in sub if s != '__pycache__')
        for name in sorted(files):
            if name.endswith('.py'):
                path = os.path.join(folder, name)
                with open(path, encoding='utf-8') as f:
                    yield os.path.relpath(path, root), f.read(), 0
    for folder, sub, files in os.walk(os.path.join(root, 'docs')):
        sub[:] = sorted(s for s in sub if not s.startswith('_'))
        for name in sorted(files):
            if name.endswith('.md'):
                path = os.path.join(folder, name)
                with open(path, encoding='utf-8') as f:
                    yield os.path.relpath(path, root) + ' (code blocks)', _markdown_code(f.read()), 0


def flows(comments: typ.List[reader.Comment], sources=None, library=None) -> typ.Tuple[typ.List[Finding],
                                                                                      typ.Dict[str, int]]:
    """The findings of check 3, and its counts. ``sources``: (label, source, first line), :py:func:`flow_sources`
    where not given; ``library``: the sources of the files of ``comments``, as for :py:func:`declarations`."""
    table = declarations(comments, library)
    counts, findings = collections.Counter(), []
    for label, source, line0 in (flow_sources() if sources is None else sources):
        _run(source, label, line0, table, counts, findings)
    unique = collections.OrderedDict((f.key, f) for f in findings)
    counts['callee names with a declared space'] = len(table)
    counts['findings'] = len(unique)
    return list(unique.values()), dict(counts)


###############################################################################
# 4. Call against comment.
###############################################################################

def _own_nodes(function) -> typ.Iterator:
    """The nodes of a function's body, without those of the functions, lambdas and classes defined in it."""
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    todo = [node for node in function.body if not isinstance(node, nested)]
    while todo:
        node = todo.pop()
        yield node
        todo += [child for child in ast.iter_child_nodes(node) if not isinstance(child, nested)]


def _parameters(function) -> typ.List[str]:
    a = function.args
    return [p.arg for p in a.posonlyargs + a.args + ([a.vararg] if a.vararg else []) + a.kwonlyargs
            + ([a.kwarg] if a.kwarg else [])]


def _pattern_text(node, namespace: typ.Callable[[], dict]) -> str:
    """The text of the pattern a call writes: a string as written, else the expression evaluated in the module (a
    named pattern, ``T3.renamed(...)``). Raises ValueError for an expression that cannot be evaluated there."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    try:
        value = eval(compile(ast.Expression(body=node), '<pattern>', 'eval'), dict(namespace()))
    except Exception as e:
        raise ValueError('the pattern %s is not a string or a name the module defines (%s)'
                         % (ast.unparse(node) if hasattr(ast, 'unparse') else '?', type(e).__name__))
    return value if isinstance(value, str) else value.text


def _compared(text: str) -> typ.Tuple:
    """What of a pattern the two must agree on: its tags and its body (not its name, space or note)."""
    pattern = type_pattern(text)
    return pattern.tags, pattern.body


def call_against_comment(
        comments:    typ.List[reader.Comment],
        library:     typ.Optional[typ.Dict[str, str]] = None,             # file -> source; read from the repo if None
        namespaces:  typ.Optional[typ.Dict[str, dict]] = None,            # module -> its names; imported if None
) -> typ.Tuple[typ.List[Finding], typ.Dict[str, int]]:
    """The findings of check 4, and its counts. A finding's key is ``module:function parameter: what``; a parameter
    that claims a shape and is not parsed has the key ``module:function parameter: not parsed``."""
    by_function = collections.defaultdict(dict)
    for c in comments:
        if c.case is None and not c.target.startswith('->') and c.target != 'self':   # self: read from its class
            by_function[(c.file, c.function)][c.target] = c
    counts, findings = collections.Counter(), []
    files = sorted({c.file for c in comments})
    for file in files:
        if library is not None:
            source = library[file]
        else:
            with open(os.path.join(reader.REPO, file), encoding='utf-8') as f:
                source = f.read()
        if 'match_types' not in source:
            continue
        module = file[:-3].replace(os.sep, '.')
        namespace = (lambda module=module: namespaces[module]) if namespaces is not None else \
            (lambda module=module: vars(importlib.import_module(module)))
        for qualname, node, _ in _functions(ast.parse(source)):
            calls = [n for n in _own_nodes(node) if isinstance(n, ast.Call) and _callee(n.func) == 'match_types']
            if not calls:
                continue
            counts['functions with a match_types call'] += 1
            params, written = _parameters(node), by_function.get((file, qualname), {})
            parsed = set()

            def find(param, what, written_text='', read=''):
                findings.append(Finding('%s:%s %s: %s' % (module, qualname, param, what), '%s:%d' % (file, node.lineno),
                                        written_text, read, what))

            if any(_on_annotations(call) for call in calls):
                counts['functions parsed from their annotations'] += 1
                try:
                    names = namespace()                  # to read a class's name as an object
                except (KeyError, ImportError):          # a toy source
                    names = None
                parsed |= set(reader.annotated_targets(node, names))
            for call in calls:
                for keyword in call.keywords:
                    if keyword.arg in ('given', 'notes', 'who'):
                        continue
                    if keyword.arg is None:
                        counts['skipped: ** arguments'] += 1
                        continue
                    if keyword.arg not in params:
                        counts['skipped: an argument that is not a parameter'] += 1
                        continue
                    parsed.add(keyword.arg)
                    value = keyword.value
                    if not (isinstance(value, ast.Tuple) and len(value.elts) == 2):
                        find(keyword.arg, 'the call does not pass (value, pattern)')
                        continue
                    passed = value.elts[0]
                    if (isinstance(passed, ast.Attribute) and passed.attr == 'data'
                            and isinstance(passed.value, ast.Name) and passed.value.id == keyword.arg):
                        counts['skipped: an object, parsed by its .data'] += 1
                        continue
                    try:
                        text = _pattern_text(value.elts[1], namespace)
                    except ValueError as e:
                        find(keyword.arg, str(e))
                        continue
                    comment = written.get(keyword.arg)
                    counts['arguments compared'] += 1
                    if comment is None or comment.cls == 'words':
                        find(keyword.arg, 'parsed, and its comment states no pattern',
                             comment.written if comment else '', text)
                    elif comment.cls == 'unreadable':
                        find(keyword.arg, 'parsed, and its comment cannot be read (%s)' % comment.reason,
                             comment.written, text)
                    elif _compared(text) not in [_compared(t) for _, t in comment.readings]:
                        find(keyword.arg, 'the call parses %s, the comment reads %s'
                             % (type_pattern(text).text, ' or '.join(t for _, t in comment.readings)),
                             comment.written, text)
            for param in params:
                comment = written.get(param)
                if comment is not None and comment.cls != 'words' and param not in parsed:
                    find(param, 'not parsed', comment.written, ' || '.join(t for _, t in comment.readings))
    counts['findings'] = len(findings)
    return findings, dict(counts)


###############################################################################
# 5. Annotation against comment.
###############################################################################

ARRAYS = ('NDArray', 'ndarray', 'Array')
SEQUENCES = ('Tuple', 'tuple', 'Sequence', 'List', 'list')
NUMBERS = ('int', 'float', 'complex', 'bool')


def _head(node) -> typ.Optional[str]:
    """``Tuple`` for ``typ.Tuple[...]``, ``Tuple`` or ``tuple``."""
    node = node.value if isinstance(node, ast.Subscript) else node
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, 'id', None)


def _arguments(node) -> typ.List:
    inner = node.slice.value if type(node.slice).__name__ == 'Index' else node.slice          # Python 3.8
    return list(inner.elts) if isinstance(inner, ast.Tuple) else [inner]


def _alternatives(node) -> typ.List:
    """The members of a union, unions flattened; ``Optional[X]`` is X and None. A missing annotation is []."""
    if node is None:
        return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _alternatives(node.left) + _alternatives(node.right)
    if isinstance(node, ast.Subscript) and _head(node) in ('Union', 'Optional'):
        extra = [ast.Constant(None)] if _head(node) == 'Optional' else []
        return [m for a in _arguments(node) for m in _alternatives(a)] + extra
    return [node]


def _admits(node) -> typ.Set[str]:
    """What one alternative admits: 'None', 'array', 'sequence', 'number', 'str', 'str:VALUE', or 'any'."""
    head = _head(node)
    if isinstance(node, ast.Constant):
        return {'None'} if node.value is None else {'any'}
    if head == 'Literal':
        return {'str:%s' % a.value for a in _arguments(node) if isinstance(a, ast.Constant)}
    return {'array'} if head in ARRAYS else {'sequence'} if head in SEQUENCES else {'number'} if head in NUMBERS \
        else {'str'} if head == 'str' else {'sequence', 'array'} if head == 'RaggedOrUniform' else {'any'}


def _elements(node) -> typ.Optional[typ.List]:
    """The elements of ``Tuple[a, b]`` written out; None for ``Tuple[X, ...]``, a bare ``Tuple`` or another
    sequence."""
    if not (isinstance(node, ast.Subscript) and _head(node) in ('Tuple', 'tuple')):
        return None
    elements = _arguments(node)
    return None if any(isinstance(e, ast.Constant) and e.value is Ellipsis for e in elements) else elements


def _written(nodes) -> str:
    return ' | '.join(ast.unparse(n) for n in nodes) or 'nothing'


def annotation_problems(pattern, nodes: typ.List) -> typ.List[str]:
    """What of the pattern the annotation, given as its alternatives ``nodes``, does not admit."""
    body, out = pattern.body, []
    admitted = set().union(*[_admits(n) for n in nodes])
    if 'any' in admitted:
        return []
    if isinstance(body, Alternatives):
        return [p for member in body.members for p in annotation_problems(member, nodes)]
    if isinstance(body, Constant):
        if body.value is None and 'None' not in admitted:
            out.append('the comment allows None, annotated %s' % _written(nodes))
        if body.value is not None and not admitted & {'str', 'str:' + body.value}:
            out.append("the comment allows '%s', annotated %s" % (body.value, _written(nodes)))
    elif isinstance(body, Parts):
        tuples = [_elements(n) for n in nodes if 'sequence' in _admits(n)]
        if not tuples or any(t is None or len(t) != len(body.names) for t in tuples):
            return ['a tuple of %d parts, annotated %s' % (len(body.names), _written(nodes))]
        for j, part in enumerate(body.patterns):
            out += ['%s: %s' % (body.names[j], p) for p in annotation_problems(part, [t[j] for t in tuples])]
    elif isinstance(body, Leaf) and body.keyword != 'value':
        if body.keyword == 'shape':
            needed = [{'array', 'number'} if body.expr == (Axes(()),) else {'array'}]
        else:
            needed = [{'sequence'}, {'array'}] if 'ragged or uniform' in pattern.tags else \
                [{'array'}] if 'uniform' in pattern.tags else [{'sequence'}]
        missing = [' or '.join(sorted(n)) for n in needed if not admitted & n]
        if missing:
            out.append('the comment allows %s, annotated %s' % (' and '.join(missing), _written(nodes)))
    return out


def _target_annotation(function, target: str):
    """The annotation of a parameter, of the return, or of one element of the return ('->[1][0]')."""
    if not target.startswith('->'):
        a = function.args
        return next((p.annotation for p in a.posonlyargs + a.args + [a.vararg, a.kwarg] + a.kwonlyargs
                     if p is not None and p.arg == target), None)
    node = function.returns
    for k in re.findall(r'\[(\d+)\]', target):
        node = _elements(node)[int(k)]
    return node


def annotation_against_comment(
        comments:  typ.List[reader.Comment],
        library:   typ.Optional[typ.Dict[str, str]] = None,  # file -> source; read from the repo if None
        listed:    typ.Iterable[str] = (),                   # module:qualname of unconverted functions
) -> typ.Tuple[typ.List[Finding], typ.Dict[str, int]]:
    """The findings of check 5, and its counts. In a function that calls ``match_types``, and in those ``listed``,
    each comment read as a pattern against its annotation. A finding's key is ``module:function target: what``."""
    by_function = collections.defaultdict(list)
    for c in comments:
        if c.target == 'self' or c.case is not None:     # read from its class; a stub's is not the definition's
            continue
        if c.cls == 'read':
            by_function[(c.file, c.function)].append(c)
    counts, findings, listed = collections.Counter(), [], set(listed)
    for file in sorted({c.file for c in comments}):
        if library is not None:
            source = library[file]
        else:
            with open(os.path.join(reader.REPO, file), encoding='utf-8') as f:
                source = f.read()
        module = file[:-3].replace(os.sep, '.')
        for qualname, node, _ in _functions(ast.parse(source)):
            converted = any(isinstance(n, ast.Call) and _callee(n.func) == 'match_types' for n in _own_nodes(node))
            if not (converted or module + ':' + qualname in listed):
                continue
            counts['functions examined'] += 1
            for c in by_function.get((file, qualname), []):
                counts['comments compared'] += 1
                nodes = _alternatives(_target_annotation(node, c.target))
                tries = [annotation_problems(type_pattern(text), nodes) for _, text in c.readings]
                for what in sorted(set(min(tries, key=len))):
                    findings.append(Finding('%s:%s %s: %s' % (module, qualname, c.target, what),
                                            '%s:%d' % (file, c.line), c.written,
                                            ' || '.join(t for _, t in c.readings), what))
    counts['findings'] = len(findings)
    return findings, dict(counts)


###############################################################################
# 6. The call that reads the annotations.
###############################################################################

def _on_annotations(call: ast.Call) -> bool:
    """Whether a ``match_types`` call is of the form ``match_types(f, locals())``."""
    return len(call.args) == 2


def calls_on_annotations(
        library:  typ.Optional[typ.Dict[str, str]] = None,   # file -> source; read from the repo if None
) -> typ.Tuple[typ.List[Finding], typ.Dict[str, int]]:
    """The findings of check 6, and its counts. A finding's key is ``module:function: what``, or ``module:function
    parameter: what`` for a parameter that may be an array (by a name in its annotation, or for want of one) and has
    no pattern."""
    counts, findings = collections.Counter(), []
    for file in sorted(library) if library is not None else reader.library_files():
        if library is not None:
            source = library[file]
        else:
            with open(os.path.join(reader.REPO, file), encoding='utf-8') as f:
                source = f.read()
        if 'match_types' not in source:
            continue
        for qualname, node, method in _functions(ast.parse(source)):
            calls = [n for n in _own_nodes(node) if isinstance(n, ast.Call) and _callee(n.func) == 'match_types'
                     and _on_annotations(n)]
            if not calls:
                continue
            counts['functions examined'] += 1
            problems = []
            first = node.body[ast.get_docstring(node) is not None]
            if len(calls) > 1 or getattr(first, 'value', None) is not calls[0]:
                problems.append(': the call is not the first statement')
            named, values = [ast.unparse(a) for a in calls[0].args]
            if values != 'locals()' or not ('.' + qualname).endswith('.' + named):
                problems.append(': the call reads %s and %s, not this function and its locals()' % (named, values))
            patterns = reader.annotated_targets(node)
            for p in reader._parameters(node)[method:]:                        # not a method's self
                names = {getattr(n, 'attr', getattr(n, 'id', None)) for n in ast.walk(p.annotation or ast.Name('Any'))}
                if p.arg not in patterns and names & {*ARRAYS, 'RaggedOrUniform', 'Any'}:
                    problems.append(' %s: may be an array, and has no pattern' % p.arg)
            for what in problems:
                findings.append(Finding('%s:%s%s' % (file[:-3].replace(os.sep, '.'), qualname, what),
                                        '%s:%d' % (file, node.lineno), '', '', what))
    counts['findings'] = len(findings)
    return findings, dict(counts)
