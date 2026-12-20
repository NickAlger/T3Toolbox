"""Move a file's signature comments into its annotations (step C of the matcher arc). The mechanical part only.

    python dev/validator/annotate_files.py FILE.py ...              # rewrite the files in place, print what is left
    python dev/validator/annotate_files.py --dry FILE.py ...        # print the report, change nothing
    python dev/validator/annotate_files.py --compare FILE.py ...    # the patterns each converted call reads now,
                                                                    #   against those its call stated at HEAD

What it does, signature by signature (``dev/validator/ANNOTATED_C_BRIEF.md``):

- A comment that ``tests/_signature_comments.py`` reads becomes ``Annotated[..., Spec(...)]``. The pattern comes from
  the function's own ``match_types`` call where the call states one for that argument (the call is what was checked),
  else from the comment. Where the two differ the report says so. The Python type says the container: a sequence of
  arrays, one array (``uniform``), ``RaggedOrUniform`` (``ragged or uniform``); ``None`` and quoted strings go into the
  ``Union``. The comment's space is kept on each ``Spec``; what is left of the comment stays a trailing comment.
- ``None | an int | d of them, each an int or None`` (the caps of a truncation) becomes the type the frontend states.
- The signature is laid out as the maintainer asked (``workshop_2026-12-14/OUTCOMES.md``): one argument on one line
  where it fits (about 125 characters, its comment included), contiguous lines a table, an argument that does not fit
  broken at its first bracket into a block of its own; a tuple's parts one per line, their names lined up.
- ``match_types('f', x=(x, P), ...)`` becomes ``match_types(f, locals())`` where each argument is a parameter passed
  as itself and its annotation now states the pattern; ``given=``, ``notes=``, ``who=`` and values that are not
  parameters stay beside ``locals()``. A name that is not the function's becomes ``who=``.
- ``typ.X`` becomes ``X`` in the code (not in strings or comments), with ``from typing import ...``; ``Spec`` is
  imported; names from ``algebra_types`` that the file no longer uses are dropped from its import.

What it leaves to a person, each listed in its report as ``LEFT``: a call that is not the first statement, or whose
arguments are not plain parameters; a nested function; a signature with a comment inside a type, which it does not
rewrite; a pattern it cannot spell (a tuple inside alternatives, a part that is a tuple); words that might be a name;
the types never stated (``dev/validator/annotated_missing.py``). The diff is read signature by signature afterwards.
"""
import ast
import collections
import importlib
import io
import os
import re
import subprocess
import sys
import tokenize
import typing

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, 'tests')]

import _signature_comments as reader                                               # noqa: E402
from t3toolbox.backend.base import type_patterns as tp                              # noqa: E402

WIDTH = 125
FORMS = ('uniform', 'ragged or uniform')
CAPS = re.compile(r'None \| an int \| (d|d\+1) of them, each an int or None')


###############################################################################
# An annotation as a small tree, to lay out.
###############################################################################

class Sub(typing.NamedTuple):
    """``head[item, item, ...]``; an item is a str, a Sub or a SpecText."""
    head:   str
    items:  tuple


class SpecText(typing.NamedTuple):
    fields:  tuple          # ((key, value), ...), in the order of Spec's fields
    pad:     int = 0        # the width ``name='...',`` is padded to, so that parts line up


def flat(node) -> str:
    if isinstance(node, str):
        return node
    if isinstance(node, SpecText):
        texts = ['%s=%r' % kv for kv in node.fields]
        if node.pad and node.fields[0][0] == 'name' and len(texts) > 1:
            return 'Spec(%s%s)' % ((texts[0] + ',').ljust(node.pad), ', '.join(texts[1:]))
        return 'Spec(%s)' % ', '.join(texts)
    return '%s[%s]' % (node.head, ', '.join(flat(item) for item in node.items))


def spec(name=None, space=None, tags=None, **body) -> SpecText:
    fields = [('name', name), ('space', space), ('tags', tags or None)]
    fields += [(key, body[key]) for key in ('shape', 'len', 'elm_shape', 'value', 'elm_value') if key in body]
    return SpecText(tuple((k, v) for k, v in fields if v is not None))


def padded(nodes):
    """Parts with a name each: their ``name=`` fields padded to one width."""
    width = max((len("name=%r," % n.items[1].fields[0][1]) + 1 for n in nodes
                 if isinstance(n, Sub) and n.head == 'Annotated' and isinstance(n.items[1], SpecText)
                 and n.items[1].fields and n.items[1].fields[0][0] == 'name'), default=0)
    return tuple(n._replace(items=(n.items[0], n.items[1]._replace(pad=width)))
                 if isinstance(n, Sub) and n.head == 'Annotated' and isinstance(n.items[1], SpecText) else n
                 for n in nodes)


###############################################################################
# From a pattern and the Python type to an annotation.
###############################################################################

class Unspellable(Exception):
    pass


def _py_members(text: typing.Optional[str]) -> typing.List[str]:
    """The alternatives of a Python annotation as written (typ. and common. dropped)."""
    if not text:
        return []
    node = ast.parse(text, mode='eval').body
    out = []

    def walk(n):
        name = ast.unparse(n.value) if isinstance(n, ast.Subscript) else None
        if name in ('Union', 'typ.Union'):
            for e in (n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]):
                walk(e)
        elif name in ('Optional', 'typ.Optional'):
            out.append('None')
            walk(n.slice)
        else:
            out.append(re.sub(r'\b(?:typ|common)\.', '', ast.unparse(n)))
    walk(node)
    return out


def _first(members, pattern, default):
    for m in members:
        if re.fullmatch(pattern, m):
            return m
    return default


def _expr(leaf) -> str:
    return '+'.join(tp._term_text(t) for t in leaf.expr)


def _tags(pattern) -> typing.Optional[str]:
    return ' '.join(t for t in pattern.tags if t not in FORMS) or None


def _leaf_node(p, py, is_return, name, space):
    """One alternative that is not None, a string or a shape: Annotated[container, Spec(...)]."""
    leaf = p.body
    if isinstance(leaf, tp.Parts):                   # None | (a, b): Optional[Tuple[...]]
        return node_for(p, [], is_return, None, space)
    if not isinstance(leaf, tp.Leaf):
        raise Unspellable('a %s inside alternatives' % type(leaf).__name__)
    length = None if leaf.length is None else tp._length_text(leaf.length)
    if leaf.keyword == 'elm_shape':
        if 'uniform' in p.tags:
            container = 'NDArray'
        elif 'ragged or uniform' in p.tags:
            container = 'RaggedOrUniform'
        elif is_return:
            container = 'Tuple[NDArray, ...]'
        else:
            container = _first(py, r'(?:Sequence|Tuple)\[NDArray(?:, \.\.\.)?\]', 'Sequence[NDArray]')
        return Sub('Annotated', (container, spec(name, space, _tags(p), len=length, elm_shape=_expr(leaf))))
    if leaf.keyword == 'value':
        container = _first(py, r'(?:Sequence|Tuple)\[int(?:, \.\.\.)?\]', 'Tuple[int, ...]' if is_return else
                           'Sequence[int]')
        return Sub('Annotated', (container, spec(name, space, _tags(p), value=_expr(leaf))))
    if leaf.keyword == 'elm_value':
        container = _first(py, r'(?:Sequence|Tuple)\[(?:Sequence|Tuple)\[int.*', 'Tuple[Tuple[int, ...], ...]')
        return Sub('Annotated', (container, spec(name, space, _tags(p), len=length, elm_value=_expr(leaf))))
    if leaf.keyword == 'len':
        container = _first(py, r'(?:Sequence|Tuple|List)\b.*|str', 'Sequence')
        return Sub('Annotated', (container, spec(name, space, _tags(p), len=length)))
    raise Unspellable('the keyword %s' % leaf.keyword)


def node_for(p, py: typing.List[str], is_return: bool, name=None, space=None):
    """The annotation that states the pattern ``p``, with the Python type's alternatives ``py``."""
    space = space or p.space
    body = p.body
    if isinstance(body, tp.Parts):
        parts = []
        for part_name, part in zip(body.names, body.patterns):
            if isinstance(part.body, tp.Parts):
                raise Unspellable('a part that is %s' % type(part.body).__name__)
            if isinstance(part.body, tp.Alternatives):       # None | a leaf: Optional[Annotated[...]]
                parts.append(node_for(part, [], is_return, part_name, space))
                continue
            parts.append(_leaf_node(part, [], is_return, part_name, space))
        return Sub('Tuple', padded(parts))
    members = body.members if isinstance(body, tp.Alternatives) else (p,)
    items = []
    if any(isinstance(m.body, tp.Constant) and m.body.value is None for m in members):
        items.append('None')
    strings = [m.body.value for m in members if isinstance(m.body, tp.Constant) and m.body.value is not None]
    if strings:
        items.append('Literal[%s]' % ', '.join(map(repr, strings)))
    shapes = collections.OrderedDict()
    rest = []
    for m in members:
        if isinstance(m.body, tp.Leaf) and m.body.keyword == 'shape':
            shapes.setdefault(m.tags, []).append(m)
        elif not isinstance(m.body, tp.Constant):
            rest.append(m)
    for tags, group in shapes.items():
        container = 'Union[float, NDArray]' if 'float' in py and not rest and not strings else 'NDArray'
        text = ' | '.join(_expr(m.body) for m in group)
        items.append(Sub('Annotated', (container, spec(name, space, _tags(group[0]), shape=text))))
    for m in rest:
        items.append(_leaf_node(m, py, is_return, name, space))
    if len(items) == 1:
        return items[0]
    if len(items) == 2 and items[0] == 'None':
        return Sub('Optional', (items[1],))
    return Sub('Union', tuple(items))


###############################################################################
# Reading a function: its comments, its call, its parameters.
###############################################################################

class Param(typing.NamedTuple):
    name:      str
    prefix:    str                    # '', '*' or '**'
    node:      typing.Any             # the annotation: a str, or a Sub; None for no annotation
    default:   typing.Optional[str]
    words:     str
    blank:     bool                   # a blank line before it
    extra:     typing.Tuple[str, ...]  # comment-only lines after it, as written


class Element(typing.NamedTuple):
    node:      typing.Any             # an annotation, or a list of Elements (a nested tuple)
    words:     str


def _source(source_lines, node) -> str:
    """The source of a node, its lines joined (it has no comment inside)."""
    text = ast.get_source_segment('\n'.join(source_lines), node)
    if '#' in text:
        raise Unspellable('a comment inside a type (line %d)' % node.lineno)
    return re.sub(r'\s*\n\s*', ' ', text).replace('[ ', '[').replace(' ]', ']')


def _strip(text: str) -> str:
    return re.sub(r'\btyp\.', '', text)


def _words(comment, used_name: bool) -> str:
    """What of a read comment is not its pattern: the role (less a name used and the space), the notes."""
    text = comment.written.strip()
    head, *notes = reader._split_top(text, ';')
    try:
        role, implicit, _, _ = reader._locate(head, 'C')
    except Exception:                                # noqa: BLE001 (kinds, or a stack_word that differs)
        return None
    role = role.strip(' ,.:')
    name, spaces, _ = reader._role_name_and_spaces(role)
    if role and spaces:
        fields = [f.strip() for f in reader._split_top(role, ',')]
        role = ', '.join(f for f in fields if not reader._space_of(f)).strip(' ,:')
    if used_name and name:
        role = role.replace(name, '', 1).strip(' ,:')
    pieces = [role, implicit.strip(' ,.:;-')] + [n.strip() for n in notes]
    return '; '.join(p for p in pieces if p)


def _short_name(name: typing.Optional[str]) -> typing.Optional[str]:
    if name and set(name.split()) <= set(tp._TAG_WORDS) | {'float64', 'float32'}:
        return None                                  # tags (HOST bool), not a name
    return name if name and len(name) <= 30 and len(name.split()) <= 3 and not re.search(r'[()=,:]', name) else None


class Function(typing.NamedTuple):
    node:       ast.FunctionDef
    qualname:   str
    nested:     bool
    first:      int                # the def line (1-based)
    last:       int                # the line with the colon that ends the signature
    indent:     int


def _functions(tree, lines):
    def walk(node, prefix, nested):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from walk(child, prefix + child.name + '.', nested)
            elif isinstance(child, ast.FunctionDef):
                yield child, prefix + child.name, nested
                yield from walk(child, prefix + child.name + '.<locals>.', True)
            else:
                yield from walk(child, prefix, nested)

    source = '\n'.join(lines) + '\n'
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    for node, qualname, nested in walk(tree, '', False):
        k = next(i for i, t in enumerate(tokens) if t.start[0] == node.lineno and t.string == 'def')
        depth, last = 0, None
        for t in tokens[k:]:
            if t.type == tokenize.OP and t.string in '([{':
                depth += 1
            elif t.type == tokenize.OP and t.string in ')]}':
                depth -= 1
            elif t.type == tokenize.OP and t.string == ':' and depth == 0:
                last = t.start[0]
                break
        yield Function(node, qualname, nested, node.lineno, last, len(lines[node.lineno - 1]) -
                       len(lines[node.lineno - 1].lstrip()))


def _old_call(function: Function, module):
    """The function's own match_types call with a name: (node, {parameter: pattern}, extras, problems)."""
    calls = [n for n in _own_nodes(function.node) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') ==
             'match_types']
    if len(calls) != 1:
        return None, {}, [], (['%d calls of match_types' % len(calls)] if calls else [])
    call = calls[0]
    if not call.args or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
        return call, {}, [], ['the call already reads a function, or names it by a variable']
    params = {a.arg for a in _arguments(function.node)}
    patterns, extras, problems = {}, [], []
    for kw in call.keywords:
        if kw.arg in ('given', 'notes', 'who'):
            extras.append(kw)
            continue
        value = kw.value
        if kw.arg is None and isinstance(value, ast.Dict) and all(
                isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value not in params for k in value.keys):
            extras.append(kw)                        # **{'x.field': (value, pattern)}: values that are not parameters
            continue
        if kw.arg is None or kw.arg not in params or not isinstance(value, ast.Tuple) or len(value.elts) != 2 or \
                not (isinstance(value.elts[0], ast.Name) and value.elts[0].id == kw.arg):
            extras.append(kw)
            if kw.arg is None or kw.arg in params:
                problems.append('the argument %s is not a parameter passed as itself' % (kw.arg or '**'))
            continue
        pattern = eval(compile(ast.Expression(value.elts[1]), '<call>', 'eval'), vars(module))
        patterns[kw.arg] = tp.type_pattern(pattern) if isinstance(pattern, str) else pattern
    return call, patterns, extras, problems


def _own_nodes(function_node):
    """The nodes of a function's body, not those of functions or classes inside it."""
    stack = list(function_node.body)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                stack.append(child)


def _arguments(node):
    a = node.args
    return a.posonlyargs + a.args + ([a.vararg] if a.vararg else []) + a.kwonlyargs + ([a.kwarg] if a.kwarg else [])


def _first_statement(node):
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and \
            isinstance(body[0].value.value, str):
        body = body[1:]
    return body[0] if body else None


###############################################################################
# Converting one function.
###############################################################################

def convert_function(function: Function, lines, comments_by_target, module, comment_lines, report):
    """New lines for the signature, and the edit of the call: (signature lines or None, call edit or None)."""
    node, who = function.node, function.qualname
    records = comments_by_target
    call, call_patterns, extras, problems = _old_call(function, module)
    a = node.args
    if a.posonlyargs or a.vararg or a.kwarg:
        report.append('LEFT %s: *args, **kwargs or positional-only parameters: the signature is not rewritten' % who)
        return None, None

    parameters = _arguments(node)
    defaults = dict(zip([p.arg for p in (a.posonlyargs + a.args)[len(a.posonlyargs + a.args) - len(a.defaults):]],
                        a.defaults))
    defaults.update({p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    ends = {p.arg: (defaults[p.arg] if p.arg in defaults else p).end_lineno for p in parameters}

    # A comment the script does not see (inside a type that spans lines) would be lost: then leave the signature.
    allowed = set(ends.values()) | {function.last}
    if node.returns is not None:
        allowed |= {e.end_lineno for e in ast.walk(node.returns) if hasattr(e, 'end_lineno')}
    inside = [n for n in range(function.first, function.last + 1)
              if n in comment_lines and not comment_lines[n][2] and n not in allowed]
    if inside:
        report.append('LEFT %s: a comment inside a type (line %d): the signature is not rewritten' % (who, inside[0]))
        return None, None                            # the call stays as it is, beside the comments

    try:
        return _convert(function, lines, records, comment_lines, report, call, call_patterns, extras, problems,
                        parameters, defaults, ends)
    except Unspellable as e:
        report.append('LEFT %s: %s: the signature is not rewritten' % (who, e))
        return None, None                            # the call stays as it is, beside the comments


def _convert(function, lines, records, comment_lines, report, call, call_patterns, extras, problems, parameters,
             defaults, ends):
    node, who, a = function.node, function.qualname, function.node.args
    params = []
    stated = {}                                                           # parameter -> its pattern, as stated now
    for k, p in enumerate(parameters):
        annotation = _strip(_source(lines, p.annotation)) if p.annotation is not None else None
        default = _source(lines, defaults[p.arg]) if p.arg in defaults else None
        record = records.get(p.arg)
        words = record.written.strip() if record is not None and record.cls != 'read' else ''
        new = annotation
        pattern = call_patterns.get(p.arg)
        if record is not None and record.cls == 'read':
            if pattern is None:
                pattern = tp.type_pattern(record.readings[0][1]) if len(record.readings) == 1 else None
            elif record.readings != ((None, pattern.text),):
                report.append('NOTE %s %s: the comment reads %s; the call stated %s (the call is kept)'
                              % (who, p.arg, ' | '.join(r for _, r in record.readings), pattern.text))
            words = _words(record, False)
            if words is None:
                report.append('LEFT %s %s: the words of the comment not found; all of it kept' % (who, p.arg))
                words = record.written.strip()
        if pattern is not None:
            try:
                new = node_for(pattern, _py_members(annotation), False, space=record.space if record else None)
                stated[p.arg] = pattern
            except Unspellable as e:
                report.append('LEFT %s %s: %s; the comment is kept' % (who, p.arg, e))
                new, words = annotation, record.written.strip() if record else ''
        elif record is not None and CAPS.fullmatch(record.written.strip()):
            length = CAPS.fullmatch(record.written.strip()).group(1)
            new = Sub('Union', ('None', 'int', Sub('Annotated', ('Sequence[Optional[int]]', spec(len=length)))))
            words = ''
        if record is not None and record.cls == 'read' and record.space is None and record.space_lost:
            report.append('NOTE %s %s: a space in prose not kept: %s' % (who, p.arg, record.space_lost))
        previous_end = ends[parameters[k - 1].arg] if k else function.first
        blank = k > 0 and any(not lines[n - 1].strip() for n in range(previous_end + 1, p.lineno))
        stop = parameters[k + 1].lineno if k + 1 < len(parameters) else \
            (node.returns.lineno if node.returns is not None else function.last)
        extra = tuple(lines[n - 1] for n in range(ends[p.arg] + 1, stop)
                      if n in comment_lines and comment_lines[n][2] and not _continues(comment_lines, n, ends[p.arg]))
        if a.kwonlyargs and p is a.kwonlyargs[0]:
            params.append(Param('*', '', None, None, '', False, ()))
        params.append(Param(p.arg, '', new, default, words, blank, extra))

    returns = _returns(node, lines, records, who, report)
    last = comment_lines.get(function.last)
    if last and not last[2] and not returns.words and '->' not in records and \
            not any(c.line == function.last for c in records.values()):
        returns = returns._replace(words=_trailing_text(comment_lines, function.last))
    if call is not None and not problems and call_patterns:
        missing = [name for name in call_patterns if name not in stated]
        if missing:
            problems.append('no pattern stated for %s' % ', '.join(missing))
    sig = layout(function, params, returns)
    edit = _call_edit(function, call, call_patterns, extras, problems, report)
    return sig, edit


def _trailing_text(comment_lines, line) -> str:
    """The trailing comment on a line with its comment-only continuation lines, joined."""
    column, text, _ = comment_lines[line]
    parts, line = [text], line + 1
    while line in comment_lines and comment_lines[line][2] and comment_lines[line][0] >= column:
        parts.append(comment_lines[line][1])
        line += 1
    return ' '.join(p for p in parts if p)


def _continues(comment_lines, n, end):
    """Whether comment-only line n continues the trailing comment of the parameter that ends on line ``end``."""
    if end not in comment_lines or comment_lines[end][2]:
        return False
    column = comment_lines[end][0]
    return all(k in comment_lines and comment_lines[k][2] and comment_lines[k][0] >= column
               for k in range(end + 1, n + 1))


def _returns(node, lines, records, who, report):
    """The return as an Element (a list of Elements for a tuple written element by element), or None."""
    if node.returns is None:
        record = records.get('->')
        return Element(None, record.written.strip() if record else '')

    def element(ann, path):
        record = records.get(path)
        sub = reader._tuple_elements(ann)
        if sub is not None and any(t.startswith(path + '[') for t in records):
            return Element([element(e, '%s[%d]' % (path, k)) for k, e in enumerate(sub)],
                           record.written.strip() if record else '')
        text = _strip(_source(lines, ann))
        if record is None:
            return Element(text, '')
        if record.cls != 'read':
            return Element(text, record.written.strip())
        name = _short_name(record.name)
        try:
            new = node_for(tp.type_pattern(record.readings[0][1]), _py_members(text), True, name=name,
                           space=record.space)
        except Unspellable as e:
            report.append('LEFT %s %s: %s; the comment is kept' % (who, path, e))
            return Element(text, record.written.strip())
        if len(record.readings) > 1:
            report.append('LEFT %s %s: %d readings; the first is written' % (who, path, len(record.readings)))
        if record.name and not name:
            report.append('NOTE %s %s: words that might be its name left in the comment: %s' % (who, path,
                                                                                               record.name))
        words = _words(record, bool(name))
        if words is None:
            report.append('LEFT %s %s: the words of the comment not found; all of it kept' % (who, path))
            words = record.written.strip()
        return Element(new, words)

    return element(node.returns, '->')


###############################################################################
# Laying out a signature.
###############################################################################

def _fits(text: str) -> bool:
    return len(text) <= WIDTH


def _with_comment(code: str, words: str) -> str:
    return code + ('  # ' + words if words else '')


def _broken(prefix: str, node, suffix: str, indent: int) -> typing.List[str]:
    """``prefix`` + the annotation broken at its first bracket + ``suffix`` on its closing line."""
    inner = ' ' * (indent + 4)
    if isinstance(node, str) or not isinstance(node, Sub):
        return [prefix + flat(node) + suffix]
    if node.head == 'Tuple':
        out = [prefix + 'Tuple[']
        for item in node.items:
            out += _broken(inner, item, ',', indent + 4) if not _fits(inner + flat(item) + ',') else \
                [inner + flat(item) + ',']
        return out + [' ' * indent + ']' + suffix]
    if node.head in ('Union', 'Optional'):
        joined = ', '.join(flat(item) for item in node.items)
        if _fits(inner + joined):
            return [prefix + node.head + '[', inner + joined, ' ' * indent + ']' + suffix]
        out = [prefix + node.head + '[']
        for k, item in enumerate(node.items):
            end = ',' if k + 1 < len(node.items) else ''
            out += _broken(inner, item, end, indent + 4) if not _fits(inner + flat(item) + end) else \
                [inner + flat(item) + end]
        return out + [' ' * indent + ']' + suffix]
    if node.head == 'Annotated':
        node = node._replace(items=tuple(i._replace(pad=0) if isinstance(i, SpecText) else i for i in node.items))
        joined = ', '.join(flat(item) for item in node.items)
        if _fits(inner + joined):
            return [prefix + 'Annotated[', inner + joined, ' ' * indent + ']' + suffix]
        return [prefix + 'Annotated[', inner + flat(node.items[0]) + ',', inner + flat(node.items[1]),
                ' ' * indent + ']' + suffix]
    return [prefix + flat(node) + suffix]


def layout(function: Function, params, returns) -> typing.List[str]:
    base = function.indent
    out = [' ' * base + 'def %s(' % function.node.name]
    blocks = []
    for p in params:
        if p.blank or not blocks:
            blocks.append([])
        blocks[-1].append(p)
    for k, block in enumerate(blocks):
        if k:
            out.append('')
        out += _block(block, base + 8)
    return out + _return_lines(returns, base)


def _code(p) -> typing.Tuple[typing.Optional[str], str]:
    """(annotation with default and comma, or None if there is no annotation; the name with default and comma for a
    parameter with no annotation)."""
    if p.name == '*':
        return None, '*,'
    if p.node is None:
        return None, p.name + ('=%s' % p.default if p.default is not None else '') + ','
    return flat(p.node) + (' = %s' % p.default if p.default is not None else '') + ',', ''


def _column(run, indent) -> typing.Optional[int]:
    """The column of a table's annotations: two spaces after its longest name; None for one annotated row."""
    names = [p.name for p in run if p.node is not None]
    return indent + max(len(n) + 1 for n in names) + 2 if len(names) > 1 else None


def _row(p, indent, column) -> str:
    code, bare = _code(p)
    if code is None:
        return ' ' * indent + bare
    head = ' ' * indent + p.name + ':'
    return (head.ljust(column) if column else head + ' ') + code


def _block(block, indent):
    """The lines of a run of parameters between blank lines: tables of one-liners, broken parameters alone."""
    broken = set()
    for _ in range(4):                               # the table's column depends on which rows fit
        runs, run = [], []
        for p in block:
            if p.name in broken:
                runs.append(run)
                run = []
            else:
                run.append(p)
        runs.append(run)
        changed = False
        for run in runs:
            column = _column(run, indent)
            for p in run:
                if isinstance(p.node, Sub) and not _fits(_with_comment(_row(p, indent, column), p.words)):
                    broken.add(p.name)
                    changed = True
        if not changed:
            break
    out, run = [], []

    def flush():
        column = _column(run, indent)
        rows = [_row(p, indent, column) for p in run]
        width = max((len(r) for r, p in zip(rows, run) if p.words), default=0)
        for r, p in zip(rows, run):
            out.append(r.ljust(width) + '  # ' + p.words if p.words else r)
            out.extend(p.extra)
        run.clear()

    for p in block:
        if p.name in broken:
            flush()
            tail = (' = %s' % p.default if p.default is not None else '') + ','
            lines = _broken(' ' * indent + p.name + ': ', p.node, tail, indent)
            if p.words:
                lines[-1] = lines[-1] + '  # ' + p.words
            out.extend(lines)
            out.extend(p.extra)
        else:
            run.append(p)
    flush()
    return out


def _return_lines(returns, base) -> typing.List[str]:
    if returns.node is None:
        return [' ' * base + '):' + ('  # ' + returns.words if returns.words else '')]
    if isinstance(returns.node, list):
        moved = []
        nodes = iter(padded([e.node for e in returns.node if not isinstance(e.node, list)]))
        returns = returns._replace(node=[e if isinstance(e.node, list) else e._replace(node=next(nodes))
                                         for e in returns.node])
        codes = [' ' * (base + 4) + flat(e.node) + ',' if not isinstance(e.node, list) else '' for e in returns.node]
        column = max((len(c) for c, e in zip(codes, returns.node) if c and e.words and _fits(c)), default=0)
        if any(c and e.words and _fits(c) and column + 4 + len(e.words) > WIDTH + 5 and re.search(r'[=<>]', e.words)
               for c, e in zip(codes, returns.node)):          # a remark on the letters does not fit: they go after ]:
            for k, (c, e) in enumerate(zip(codes, returns.node)):
                if c and e.words and re.search(r'[=<>]', e.words):
                    moved.append(e.words)
                    returns.node[k] = e._replace(words='')
        if moved:
            returns = returns._replace(words='; '.join(([returns.words] if returns.words else []) + moved))
        out = [' ' * base + ') -> Tuple[']
        out += _elements(returns.node, base + 4)
        columns = [line.find('  # ') + 2 for line in out if line.startswith(' ' * (base + 4) + 'Annotated[')
                   and '  # ' in line]               # the comment after ]: is in the elements' table
        close = ' ' * base + ']:'
        if not returns.words:
            return out + [close]
        return out + [(close.ljust(max(columns) - 2) if columns else close) + '  # ' + returns.words]
    line = ' ' * base + ') -> ' + flat(returns.node) + ':'
    if _fits(_with_comment(line, returns.words)) or not isinstance(returns.node, Sub):
        return [_with_comment(line, returns.words)]
    lines = _broken(' ' * base + ') -> ', returns.node, ':', base)
    if returns.words:
        lines[-1] += '  # ' + returns.words
    return lines


def _elements(elements, indent) -> typing.List[str]:
    """The elements of a returned tuple, one per line, a nested tuple broken; comments in columns within a run."""
    out, run = [], []

    def flush():
        width = max((len(c) for c, w in run if w), default=0)
        out.extend(c.ljust(width) + '  # ' + w if w else c for c, w in run)
        run.clear()

    nodes = padded([e.node for e in elements if not isinstance(e.node, list)])
    it = iter(nodes)
    for e in elements:
        if isinstance(e.node, list):
            flush()
            out.append(' ' * indent + 'Tuple[')
            out.extend(_elements(e.node, indent + 4))
            out.append(' ' * indent + '],' + ('  # ' + e.words if e.words else ''))
            continue
        node = next(it)
        code = ' ' * indent + flat(node) + ','
        if _fits(code) or not isinstance(node, Sub):     # words that do not fit are wrapped below it
            run.append((code, e.words))
        else:
            flush()
            lines = _broken(' ' * indent, node, ',', indent)
            if e.words:
                lines[-1] += '  # ' + e.words
            out.extend(lines)
    flush()
    return out


###############################################################################
# The call.
###############################################################################

def _call_edit(function: Function, call, patterns, extras, problems, report):
    who = function.qualname
    if call is None:
        return None
    if not patterns and not problems:
        report.append('LEFT %s: the call states no parameter (values that are not parameters only)' % who)
        return None
    if function.nested:
        problems.append('a nested function')
    if problems:
        report.append('LEFT %s: the call is kept: %s' % (who, '; '.join(problems)))
        return None
    pieces = [who.replace('.<locals>.', '.'), 'locals()']
    name = call.args[0].value
    if name != who and not any(kw.arg == 'who' for kw in extras):
        pieces.append('who=%r' % name)
    source = '\n'.join(LINES)
    for kw in extras:
        text = ast.get_source_segment(source, kw)
        pieces.append(text)
    first = _first_statement(function.node)
    statement = next((s for s in function.node.body if any(n is call for n in ast.walk(s))), None)
    if statement is not first:
        report.append('LEFT %s: the call is not the first statement (it reads the values as they are there)' % who)
    return call, 'match_types(%s)' % ', '.join(pieces)


###############################################################################
# A file.
###############################################################################

LINES: typing.List[str] = []


def _module_name(path: str) -> str:
    rel = os.path.relpath(os.path.abspath(path), REPO)
    return rel[:-3].replace(os.sep, '.')


def convert_file(path: str, dry: bool) -> typing.List[str]:
    global LINES
    source = open(path, encoding='utf-8').read()
    lines = source.split('\n')
    LINES = lines
    rel = os.path.relpath(os.path.abspath(path), REPO)
    module = importlib.import_module(_module_name(path))
    records = collections.defaultdict(dict)
    for c in reader.read_source(rel, source):
        records[c.function][c.target] = c
    comment_lines = reader._comment_lines(source)
    tree = ast.parse(source)
    report = []
    edits = []                                       # (first line, last line, new lines) or a call edit
    for function in _functions(tree, lines):
        name = function.qualname.replace('.<locals>.', '.')
        own = records.get(name, {})
        has_call = any(isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'match_types'
                       for n in _own_nodes(function.node))
        if function.first == function.last and not any(c.cls == 'read' for c in own.values()):
            continue                                 # a one-line def with nothing to state
        if not own and not has_call and not any('typ.' in lines[n - 1] for n in range(function.first,
                                                                                         function.last + 1)):
            continue
        sig, call_edit = convert_function(function, lines, own, module, comment_lines, report)
        if sig is not None:
            last = function.last                     # the return's comment, continued on comment-only lines
            if last in comment_lines and not comment_lines[last][2]:
                while last + 1 in comment_lines and comment_lines[last + 1][2] and \
                        comment_lines[last + 1][0] >= comment_lines[function.last][0]:
                    last += 1
            edits.append((function.first, last, _wrapped(sig)))
        if call_edit is not None:
            edits.append(call_edit)
    new_lines = _apply(lines, edits)
    text = '\n'.join(new_lines)
    text = _typing_names(text, report)
    text = _imports(text, report)
    if not dry:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
    return report


def _wrapped(lines) -> typing.List[str]:
    """A trailing comment that makes its line longer than WIDTH, wrapped onto comment lines below it."""
    out = []
    for line in lines:
        k = line.find('  # ')
        if k < 0 or len(line) <= WIDTH + 5:                  # about 125: a comment is wrapped past 130
            out.append(line)
            continue
        column, words = k + 2, line[k + 4:].split(' ')
        first = line[:k + 4]
        current, pieces = first, []
        for w in words:
            if len(current) + len(w) + 1 > WIDTH and current.strip() not in ('#', '#  ') and current != first:
                pieces.append(current.rstrip())
                current = ' ' * column + '#   '
            current += w + ' '
        pieces.append(current.rstrip())
        out.extend(pieces)
    return out


def _apply(lines, edits):
    """Apply signature edits (whole lines) and call edits (a span within lines), bottom up."""
    spans = []
    for edit in edits:
        if isinstance(edit[0], ast.Call):
            call, text = edit
            spans.append((call.lineno, call.col_offset, call.end_lineno, call.end_col_offset, text))
        else:
            first, last, new = edit
            spans.append((first, 0, last, len(lines[last - 1]), '\n'.join(new)))
    spans.sort(reverse=True)
    out = list(lines)
    for l1, c1, l2, c2, text in spans:
        before, after = out[l1 - 1][:c1], out[l2 - 1][c2:]
        if c1 == 0 and c2 == len(out[l2 - 1]):
            replacement = text.split('\n')
        else:
            replacement = (before + text + after).split('\n')
        out[l1 - 1:l2] = replacement
    return out


def _typing_names(text: str, report) -> str:
    """``typ.X`` -> ``X`` in code (tokens), never in strings or comments."""
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    lines = text.split('\n')
    spans = []
    for k in range(len(tokens) - 2):
        t, dot, name = tokens[k:k + 3]
        if t.type == tokenize.NAME and t.string == 'typ' and dot.string == '.' and name.type == tokenize.NAME and \
                (k == 0 or tokens[k - 1].string != '.'):
            spans.append((t.start, dot.end))
    comments = {t.start[0]: t.start[1] for t in tokens if t.type == tokenize.COMMENT}
    removed = collections.Counter()
    for (l1, c1), (l2, c2) in reversed(spans):
        lines[l1 - 1] = lines[l1 - 1][:c1] + lines[l1 - 1][c2:]
        removed[l1] += c2 - c1
    for line, width in removed.items():              # a trailing comment in a column (3 spaces or more before it,
        if line in comments:                         #   in a signature left as it was or in a body) keeps its column
            k = comments[line] - width
            text = lines[line - 1]
            code = text[:k].rstrip()
            if code and comments[line] - len(code) - width >= 3:
                lines[line - 1] = code + ' ' * (comments[line] - len(code)) + text[k:]
    return '\n'.join(lines)


def _imports(text: str, report) -> str:
    if re.search(r'^from __future__ import annotations$', text, flags=re.M):   # a converted file does not use it
        text = re.sub(r'^from __future__ import annotations\n\n?', '', text, flags=re.M)
        report.append('NOTE from __future__ import annotations removed: names imported for type checking only '
                      'are now evaluated')
    tree = ast.parse(text)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names = sorted(n for n in used if n in typing.__all__ and n not in ('TYPE_CHECKING',))
    assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets
                if isinstance(t, ast.Name)}
    if set(names) & assigned:
        report.append('NOTE a name from typing is also assigned in the file: %s' % ', '.join(set(names) & assigned))
    lines = text.split('\n')
    line = 'from typing import %s' % ', '.join(names)
    if 'import typing as typ' in lines:
        k = lines.index('import typing as typ')
        if 'typ' in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}:
            report.append('LEFT typ is still used: import typing as typ kept')
            lines.insert(k + 1, line)
        else:
            lines[k] = line
    elif names and not any(l.startswith('from typing import') for l in lines):
        report.append('LEFT no import typing as typ: add %s' % line)
    text = '\n'.join(lines)
    if 'Spec(' in text:
        text = re.sub(r'^from t3toolbox\.backend\.base\.type_patterns import (?!.*\bSpec\b)(.*)$',
                      r'from t3toolbox.backend.base.type_patterns import Spec, \1', text, flags=re.M)
        if not re.search(r'^from t3toolbox\.backend\.base\.type_patterns import .*\bSpec\b', text, flags=re.M):
            report.append('LEFT Spec is used and not imported: add it')
    tree = ast.parse(text)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}

    lines = text.split('\n')
    for node in reversed([n for n in tree.body if isinstance(n, ast.ImportFrom)
                          and n.module == 't3toolbox.backend.algebra.algebra_types']):
        kept = [a.name for a in node.names if a.name in used]   # the import may span lines, in brackets
        line = 'from t3toolbox.backend.algebra.algebra_types import %s' % ', '.join(kept)
        lines[node.lineno - 1:node.end_lineno] = [line] if kept else []
    text = '\n'.join(lines)
    return re.sub(r'\n\n\n\n+', '\n\n\n', text.replace('\n\n\n\nimport', '\n\nimport'))


###############################################################################
# Comparing the patterns with those of the calls at HEAD.
###############################################################################

def compare(path: str) -> typing.List[str]:
    """For each function that reads its own annotations now: each pattern against the one its call stated at HEAD,
    by identity; parameters checked now and not then, and the reverse."""
    rel = os.path.relpath(os.path.abspath(path), REPO)
    old_source = subprocess.run(['git', 'show', 'HEAD:' + rel], capture_output=True, text=True, cwd=REPO).stdout
    name = _module_name(path)
    module = importlib.import_module(name)
    old = type(sys)('_old_' + name.replace('.', '_'))
    old.__file__ = path
    sys.modules[old.__name__] = old                  # a dataclass under from __future__ looks its module up
    exec(compile(old_source, path, 'exec'), vars(old))
    old_tree = ast.parse(old_source)
    out = []
    for function in _functions(old_tree, old_source.split('\n')):
        LINES[:] = old_source.split('\n')
        call, patterns, _, problems = _old_call(function, old)
        if call is None or not patterns:
            continue
        new_function = module
        for part in function.qualname.split('.'):
            new_function = getattr(new_function, part, None)
        if new_function is None:
            out.append('%s: not found in the new module' % function.qualname)
            continue
        try:
            now = tp.signature_patterns(new_function)
        except SyntaxError as e:
            out.append('%s: the annotations do not read: %s' % (function.qualname, e))
            continue
        if not now:
            out.append('%s: still on its explicit call' % function.qualname)
            continue
        for parameter, pattern in patterns.items():
            if parameter not in now:
                out.append('%s %s: checked by the call at HEAD, not now' % (function.qualname, parameter))
            elif now[parameter] is not pattern:
                out.append('%s %s: another object.\n    HEAD: %s\n    now:  %s'
                           % (function.qualname, parameter, pattern.text, now[parameter].text))
        for parameter in now:
            if parameter not in patterns:
                out.append('%s %s: checked now, not by the call at HEAD: %s'
                           % (function.qualname, parameter, now[parameter].text))
        if not any(line.startswith(function.qualname + ' ') for line in out):
            out.append('%s: %d patterns, each the same object' % (function.qualname, len(patterns)))
    return out


if __name__ == '__main__':
    arguments = sys.argv[1:]
    files = [a for a in arguments if not a.startswith('--')]
    for path in files:
        print('==', path)
        if '--compare' in arguments:
            print('\n'.join(compare(path)))
        else:
            print('\n'.join(convert_file(path, '--dry' in arguments)) or 'nothing left')
