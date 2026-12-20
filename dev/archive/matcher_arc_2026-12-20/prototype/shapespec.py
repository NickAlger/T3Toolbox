"""PROTOTYPE (dev/validator; not library code). Shape contracts: parse, solve, match.

A shape contract is a Python tuple expression with free variables,

    'len=d, elm_shape=C+(r_i, n_i, r_(i+1))'        a sequence of d arrays, the i-th of shape C + (r[i], n[i], r[i+1])
    'shape=W+C+(a,)'   or   'W+C+(a,)'               one array

and matching a set of arguments against their contracts is solving for the free variables. A term outside
parentheses is a GROUP (a tuple of zero or more axes); a name inside parentheses is one axis (an int); a name
ending in `_i` (or, in a sequence, the legacy glued `Ni`, `rLi`, `r(i+1)`) is a per-mode FAMILY, indexed by the
element's position. A variable shared by several arguments takes one value. The solution is returned.

    s = match_shapes('t3_probe', x=(x, T3), ww=(ww, 'len=d, elm_shape=F_in_i+W+(N_i,)'), given={'len_F_in': m})
    s.d, s.C, s.W, s.N_i, s.len('W')

Marks:  ~G   this occurrence of G may have size-1 axes (one pattern per argument);   [G]   G, absent in some
settings (matched as G);   _   an axis of any size;   tags after the shape: HOST, bool, int, float.

Two stages, as in `contractions.contract`: the NUMBERS of axes of the groups are solved from the numbers of axes of
the arrays (an exact linear system; never guessed from sizes: where the system does not pin a split, a `len_G` is
asked for, or the groups are compared together and their split is left unread); then the SIZES are bound, the
first sighting of a variable binding it and the others compared with it, each with where it came from.
"""
import re
import functools
import numbers
import typing as typ
from fractions import Fraction

import numpy as np

__all__ = ['match_shapes', 'Struct', 'Bindings', 'parse_spec', 'TuplePattern', 'ShapeMatch']


# ------------------------------------------------------------------------------------------------ parsing

class _Axis(typ.NamedTuple):
    kind:    str                     # 'lit' | 'sym' | 'fam' | 'anon'
    key:     typ.Any                 # the int, the symbol 'a', or the family key 'N_i'
    offset:  int = 0                 # a family's index offset: r_(i+1) has 1


class _Group(typ.NamedTuple):
    key:    str                      # 'C', or the family key 'F_in_i'
    fam:    bool
    bcast:  bool                     # ~G: G's number of axes, each G's size or 1
    numpy:  bool = False             # *G: any axes that numpy-broadcast with G, from the right


class Spec:
    """One parsed contract. Parsed once per distinct text (`parse_spec` is cached), so it is hashed by identity."""
    __slots__ = ('is_seq', 'length', 'items', 'tags', 'text', 'n_fixed', 'optional', 'loose', 'bare')

    def __init__(self, is_seq, length, items, tags, text, optional=False):
        self.is_seq, self.length, self.items, self.tags, self.text = is_seq, length, items, tags, text
        self.items = items or ()
        self.bare = items is None                       # 'len=d' alone: the members are not arrays, or not read
        items = self.items
        self.n_fixed = sum(1 for it in items if isinstance(it, _Axis))
        self.optional = optional                        # '... | None': the argument may be None
        self.loose = 'broadcast' in tags or any(isinstance(it, _Group) and (it.key == '...' or it.numpy)
                                                 for it in items)
        # loose: its number of axes says nothing about the groups (an anonymous group, or a broadcast array)


class Struct:
    """A fixed tuple of named parts, each with its own contract: Struct(tucker_cores='len=d, ...', tt_cores='...')."""
    def __init__(self, **parts):
        self.parts = tuple((name, parse_spec(spec) if isinstance(spec, str) else spec) for name, spec in parts.items())


_TAGS = ('HOST', 'bool', 'int', 'float', 'static', 'broadcast')
_NAME = r'[A-Za-z][A-Za-z0-9_]*'


def _split_top(s: str, sep: str) -> typ.List[str]:
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    out.append(cur)
    return [t.strip() for t in out]


def _parse_axis(tok: str, in_seq: bool, text: str) -> _Axis:
    if tok == '_':
        return _Axis('anon', None)
    if re.fullmatch(r'\d+', tok):
        return _Axis('lit', int(tok))
    m = re.fullmatch(r'(%s?)_?\(i([+-]\d+)\)' % _NAME, tok)          # r(i+1), r_(i+1), rL(i+1)
    if m:
        return _Axis('fam', m.group(1).rstrip('_') + '_i', int(m.group(2)))
    m = re.fullmatch(r'(%s)([+-]\d+)' % _NAME, tok)                   # d+1: an axis one longer than d
    if m:
        return _Axis('sym', m.group(1), int(m.group(2)))
    if not re.fullmatch(_NAME, tok):
        raise SyntaxError('shape contract %r: cannot read the axis %r' % (text, tok))
    if tok.endswith('_i'):
        return _Axis('fam', tok)
    if in_seq and len(tok) > 1 and tok.endswith('i'):                 # the legacy glued form: Ni, rLi, nDi
        return _Axis('fam', tok[:-1] + '_i')
    return _Axis('sym', tok)


def _parse_shape(expr: str, in_seq: bool, text: str) -> typ.Tuple:
    items = []
    for term in _split_top(expr, '+'):
        if term.startswith('(') and term.endswith(')'):
            for tok in _split_top(term[1:-1].strip(), ','):
                if tok:
                    items.append(_parse_axis(tok, in_seq, text))
            continue
        if term == '...':                                             # an anonymous group: any axes
            items.append(_Group('...', False, False))
            continue
        bcast, star = term.startswith('~'), term.startswith('*')
        name = term.lstrip('~*')
        if name.startswith('[') and name.endswith(']'):               # [K]: K, absent in some settings
            name = name[1:-1]
        if not re.fullmatch(_NAME, name):
            raise SyntaxError('shape contract %r: cannot read the term %r' % (text, term))
        items.append(_Group(name, name.endswith('_i'), bcast, star))
    return tuple(items)


@functools.lru_cache(maxsize=None)
def parse_spec(text: str) -> Spec:
    length, shape, tags = None, None, []
    body, optional = text, False
    if re.search(r'\|\s*None\s*$', text):
        body, optional = text[:text.rindex('|')].strip(), True
    for f in _split_top(body, ','):
        if f.startswith('len='):
            m = re.fullmatch(r'(%s|\d+)([+-]\d+)?' % _NAME, f[4:].replace(' ', ''))
            if not m:
                raise SyntaxError('shape contract %r: cannot read the length %r' % (text, f))
            sym, off = m.group(1), int(m.group(2) or 0)
            length = (None, int(sym) + off) if sym.isdigit() else (sym, off)
        elif f.startswith('elm_shape=') or f.startswith('shape='):
            shape = f.split('=', 1)[1]
        elif f and all(t in _TAGS for t in f.split()):
            tags.extend(f.split())
        elif shape is None:
            shape = f                                                  # a bare shape expression
        else:
            raise SyntaxError('shape contract %r: cannot read the field %r' % (text, f))
    if shape is None and length is None:
        raise SyntaxError('shape contract %r: no shape' % text)
    if shape is None:                                   # 'len=d' alone: a sequence of anything, its length only
        return Spec(True, length, None, tuple(tags), text, optional)
    is_seq = length is not None
    return Spec(is_seq, length, _parse_shape(shape, is_seq, text), tuple(tags), text, optional)


# ------------------------------------------------------------------------------------------------ the result

class Bindings:
    """The solution of a match: s.d, s.C (a tuple), s.N_i (a tuple over the modes), s.len('W')."""
    def __init__(self, values, lens, unsplit):
        self.__dict__.update(_values=values, _lens=lens, _unsplit=unsplit)

    def __getattr__(self, name):
        if name in self._unsplit:
            run = self._unsplit[name]
            raise ValueError('the shapes do not say where %s splits: give %s'
                             % ('+'.join(run), ' or '.join('len_' + g for g in run)))
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None

    __getitem__ = __getattr__

    def len(self, group: str) -> int:
        if group in self._unsplit:
            self.__getattr__(group)
        return self._lens[group]

    def __repr__(self):
        return 'Bindings(%s)' % ', '.join('%s=%r' % kv for kv in sorted(self._values.items()))


# ------------------------------------------------------------------------------------------------ lengths

def _solve_lengths(rows, n):
    """Exact elimination. rows: (coeffs over n groups, rhs). Returns [length or None]; raises ValueError."""
    mat = [[Fraction(c) for c in coeffs] + [Fraction(rhs)] for coeffs, rhs in rows]
    pivots, r = [], 0
    for c in range(n):
        piv = next((i for i in range(r, len(mat)) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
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
        if all(mat[rr][j] == 0 for j in range(n) if j != cc):          # no free column in the row: determined
            v = mat[rr][n]
            if v.denominator != 1 or v < 0:
                raise ValueError('inconsistent')
            out[cc] = int(v)
    return out


@functools.lru_cache(maxsize=4096)
def _group_lengths(patterns, given_lens):
    """patterns: the distinct (spec, ndim) pairs of a call, solved once per distinct set, as `contract` does."""
    groups = list(dict.fromkeys([it.key for spec, _ in patterns for it in spec.items if isinstance(it, _Group)]
                                + [g for g, _ in given_lens]))
    groups = [g for g in groups if g != '...']
    rows = [([sum(1 for it in spec.items if isinstance(it, _Group) and it.key == g) for g in groups],
             ndim - spec.n_fixed) for spec, ndim in patterns if not spec.loose]
    rows += [([1 if h == g else 0 for h in groups], v) for g, v in given_lens]
    return dict(zip(groups, _solve_lengths(rows, len(groups))), **{'...': None})


# ------------------------------------------------------------------------------------------------ matching

def _describe(v) -> str:
    if hasattr(v, 'shape'):
        return 'one array of shape %s' % (tuple(v.shape),)
    if isinstance(v, (tuple, list)):
        return 'a %s of %d' % (type(v).__name__, len(v))
    return 'a %s' % type(v).__name__


def _leaves(fname, name, value, spec, out):
    """Flatten the arguments to (name, value, Spec) leaves; a Struct's container is checked here."""
    if isinstance(spec, Struct):
        if not isinstance(value, (tuple, list)) or len(value) != len(spec.parts):
            raise TypeError('%s: %s must be a tuple (%s); got %s'
                            % (fname, name, ', '.join(p for p, _ in spec.parts), _describe(value)))
        for (part, sub), v in zip(spec.parts, value):
            _leaves(fname, '%s.%s' % (name, part), v, sub, out)
    else:
        spec = parse_spec(spec) if isinstance(spec, str) else spec
        if not (value is None and spec.optional):
            out.append((name, value, spec))


_CACHE: typ.Dict[typ.Any, Bindings] = {}


def match_shapes(
        message_prefix:  typ.Optional[str] = None,    # what the messages start with: the caller's name; None: this one's
        /,
        given:  typ.Optional[typ.Dict[str, typ.Any]] = None,    # known values: d=3, C=(2,), N_i=(4,5,6), len_W=1
        **args: typ.Tuple[typ.Any, typ.Any],          # name=(value, pattern): a string, or a TuplePattern
) -> Bindings:
    fname = message_prefix or 'match_shapes'
    leaves = []
    try:
        for name, (value, spec) in args.items():
            _leaves(fname, name, value, spec, leaves)
    except TypeError as error:
        hint = _order_hint(fname, given or {}, args)
        if hint:
            raise TypeError('%s\n    %s' % (error, hint)) from None
        raise

    # the fast path: the same contracts on the same shapes have the same solution
    try:
        key = [tuple(sorted(given.items())) if given else None]
        for _, value, spec in leaves:
            if spec.is_seq:
                if type(value) is not tuple and type(value) is not list:
                    raise AttributeError
                key.append((spec, len(value) if spec.bare else tuple([v.shape for v in value])))
                if spec.tags:
                    key.append(tuple([(v.dtype.kind, type(v) is np.ndarray) for v in value]))
            else:
                key.append((spec, value.shape))
                if spec.tags:
                    key.append((value.dtype.kind, type(value) is np.ndarray))
        key = tuple(key)
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
    except (AttributeError, TypeError):                 # a wrong container, a number, an unhashable given: the slow path
        key = None

    try:
        result = _match(fname, given or {}, leaves)
    except (TypeError, ValueError) as error:
        hint = _order_hint(fname, given or {}, args)
        if hint:
            raise type(error)('%s\n    %s' % (error, hint)) from None
        raise
    if key is not None and len(_CACHE) < 4096:
        _CACHE[key] = result
    return result


def _match(fname, given, leaves) -> Bindings:
    # containers, tags; the arrays as occurrences (path, shape, spec, index in its sequence, argument)
    occs, seqs = [], []
    for name, value, spec in leaves:
        members = [(name, value, None)]
        if spec.is_seq:
            if not isinstance(value, (tuple, list)):
                raise TypeError('%s: %s must be a tuple or a list of arrays; got %s  [contract: %s]'
                                % (fname, name, _describe(value), spec.text))
            seqs.append((name, len(value), spec))
            members = [] if spec.bare else [('%s[%d]' % (name, i), v, i) for i, v in enumerate(value)]
        for path, v, i in members:
            if not (hasattr(v, 'shape') and hasattr(v, 'dtype')) and not isinstance(v, numbers.Number):
                raise TypeError('%s: %s must be one array; got %s  [contract: %s]'
                                % (fname, path, _describe(v), spec.text))
            dtype = v.dtype if hasattr(v, 'dtype') else np.asarray(v).dtype
            for tag in spec.tags:
                if tag == 'HOST' and not isinstance(v, (np.ndarray, numbers.Number)):
                    raise TypeError('%s: %s must be a host (numpy) array, static structure; got a %s  [contract: %s]'
                                    % (fname, path, type(v).__name__, spec.text))
                kinds = {'bool': 'b', 'int': 'iu', 'float': 'f'}.get(tag)
                if kinds and dtype.kind not in kinds:
                    raise ValueError('%s: %s must have a %s dtype; got %s  [contract: %s]'
                                     % (fname, path, tag, dtype, spec.text))
            occs.append((path, tuple(np.shape(v)), spec, i, name))

    values = {}                                         # (key, index) -> (value, path, shape)
    given_lens = []
    for k, v in given.items():
        if k.startswith('len_'):
            given_lens.append((k[4:], int(v)))
        elif k.endswith('_i'):
            for i, vi in enumerate(v):
                values[(k, i)] = (tuple(vi) if isinstance(vi, (tuple, list)) else int(vi), 'given', None)
        elif isinstance(v, (tuple, list)):
            values[(k, None)] = (tuple(v), 'given', None)
            given_lens.append((k, len(v)))              # a group given by value has its number of axes
        else:
            values[(k, None)] = (int(v), 'given', None)

    def label(key, index):
        return key if index is None else '%s[%d]' % (key[:-2], index)

    def where(entry):
        return entry[1] if entry[2] is None else '%s, shape %s' % (entry[1], entry[2])

    spec_of = {}

    def bind(key, index, value, path, shape, what, spec):
        known = values.get((key, index))
        if known is None:
            values[(key, index)] = (value, path, shape)
            spec_of[(key, index)] = spec.text
        elif known[0] != value:
            if known[2] is None or shape is None:       # against a given value, or a length: one line
                raise ValueError('%s: %s%s has %s = %s, but %s = %s (from %s)  [contract: %s]'
                                 % (fname, path, '' if shape is None else ', of shape %s,' % (shape,), what, value,
                                    label(key, index), known[0], where(known), spec.text))
            name = label(key, index)                    # two arrays disagree: show both, presume neither
            a, b = (path, shape, value, spec.text), (known[1], known[2], known[0], spec_of.get((key, index), ''))
            w = max(len(a[0]), len(b[0]))
            ws = max(len(str(a[1])), len(str(b[1])))
            raise ValueError('%s: %s and %s disagree on %s.\n' % (fname, a[0], b[0], name) + '\n'.join(
                '    %-*s  has shape %-*s  so %s = %s   [%s]' % (w, x[0], ws, x[1], name, x[2], x[3]) for x in (a, b)))

    for name, n, spec in seqs:                          # the lengths of the sequences
        sym, off = spec.length
        if sym is None and n != off:
            raise ValueError('%s: %s has %d arrays; expected %d  [contract: %s]' % (fname, name, n, off, spec.text))
        if sym is not None:
            if n - off < 0:
                raise ValueError('%s: %s has %d arrays: too few  [contract: %s]' % (fname, name, n, spec.text))
            if off and (sym, None) in values and values[(sym, None)][0] != n - off:
                known = values[(sym, None)]
                raise ValueError('%s: %s has %d arrays; expected %s%s = %d, with %s = %d (from %s)  [contract: %s]'
                                 % (fname, name, n, sym, '%+d' % off if off else '', known[0] + off, sym, known[0],
                                    where(known), spec.text))
            bind(sym, None, n - off, name, None, 'len', spec)

    for path, shape, spec, _, _ in occs:                # the numbers of axes of the groups
        if len(shape) < spec.n_fixed and 'broadcast' not in spec.tags:
            raise ValueError('%s: %s has shape %s: too few axes  [contract: %s]' % (fname, path, shape, spec.text))
    patterns = tuple(dict.fromkeys((o[2], len(o[1])) for o in occs))
    group_keys = {it.key for o in occs for it in o[2].items if isinstance(it, _Group)}
    given_lens = tuple(sorted((g + '_i' if g not in group_keys and g + '_i' in group_keys else g, n)
                              for g, n in given_lens))          # len_F_in is the per-mode group F_in_i's
    try:
        lens = _group_lengths(patterns, given_lens)
    except ValueError:
        _blame_lengths(fname, occs, given_lens)

    stars = []
    for path, shape, spec, index, arg in occs:          # the sizes
        if 'broadcast' in spec.tags:
            continue                                    # compared whole, below
        open_groups = [it.key for it in spec.items if isinstance(it, _Group) and lens[it.key] is None]
        block = len(shape) - spec.n_fixed - sum(lens[it.key] for it in spec.items
                                                if isinstance(it, _Group) and lens[it.key] is not None)
        pos, k, items = 0, 0, spec.items
        while k < len(items):
            it = items[k]
            if isinstance(it, _Axis):
                size = shape[pos]
                if it.kind == 'lit' and size != it.key:
                    raise ValueError('%s: %s, of shape %s, has axis %d = %d; it must be %d  [contract: %s]'
                                     % (fname, path, shape, pos, size, it.key, spec.text))
                if it.kind == 'sym':
                    bind(it.key, None, size - it.offset, path, shape,
                         'axis %d%s' % (pos, ' %+d' % -it.offset if it.offset else ''), spec)
                if it.kind == 'fam':
                    if index is None:
                        raise SyntaxError('%s: the per-mode axis %s needs a sequence  [contract: %s]'
                                          % (fname, it.key, spec.text))
                    bind(it.key, index + it.offset, size, path, shape, 'axis %d' % pos, spec)
                pos, k = pos + 1, k + 1
            elif it.numpy:                              # *G: what is left of the shape, compared with G below
                others = [g for g in items if isinstance(g, _Group) and g is not it]
                if any(g.numpy or lens[g.key] is None for g in others):
                    raise ValueError('%s: %s: beside *%s every other group must have a known number of axes  '
                                     '[contract: %s]' % (fname, path, it.key, spec.text))
                n = len(shape) - spec.n_fixed - sum(lens[g.key] for g in others)
                stars.append((it.key, shape[pos:pos + n], path, shape, spec))
                pos, k = pos + n, k + 1
            elif lens[it.key] is None:                  # open groups: compared together, their split left unread
                run = []
                while k < len(items) and isinstance(items[k], _Group) and lens[items[k].key] is None:
                    run.append(items[k])
                    k += 1
                if [g.key for g in run] == ['...'] == open_groups:
                    pos += block                        # the anonymous group: any axes
                    continue
                if len(run) != len(open_groups) or any(g.bcast or g.fam or g.key == '...' for g in run):
                    raise ValueError('%s: the shapes do not determine the numbers of axes of %s: give %s'
                                     % (fname, ', '.join(open_groups), ' or '.join('len_' + g for g in open_groups)))
                key = '+'.join(g.key for g in run)
                bind(key, None, shape[pos:pos + block], path, shape, 'the axes %s' % key, spec)
                pos += block
            else:
                got = shape[pos:pos + lens[it.key]]
                if it.bcast:                            # one pattern of size-1 axes per argument, checked below
                    bind('~%s@%s' % (it.key, arg), None, got, path, shape, 'the axes ~%s' % it.key, spec)
                else:
                    bind(it.key, index if it.fam else None, got, path, shape, 'the axes %s' % it.key, spec)
                pos, k = pos + lens[it.key], k + 1

    for (key, _), (got, path, shape) in list(values.items()):      # ~G against G: each axis G's, or 1
        if not key.startswith('~'):
            continue
        g = key[1:].split('@')[0]
        full = values.get((g, None))
        if full is None or full[1].startswith('the broadcast'):   # no exact occurrence: G is the broadcast of the ~G's
            if full is not None and any(a != b and a != 1 and b != 1 for a, b in zip(got, full[0])):
                raise ValueError('%s: %s, of shape %s, has the axes ~%s = %s, which do not broadcast with %s (%s)'
                                 % (fname, path, shape, g, got, full[0], full[1]))
            both = got if full is None else tuple(max(a, b) for a, b in zip(got, full[0]))
            values[(g, None)] = (both, 'the broadcast of the ~%s axes, the last from %s' % (g, path), None)
        elif any(a != b and a != 1 for a, b in zip(got, full[0])):
            raise ValueError('%s: %s, of shape %s, has the axes ~%s = %s; each must be 1 or its size in %s = %s '
                             '(from %s)' % (fname, path, shape, g, got, g, full[0], where(full)))

    for g, got, path, shape, spec in stars:             # *G: numpy-broadcasts with G, from the right
        full = values.get((g, None))
        if full is None:
            raise ValueError('%s: %s broadcasts with %s, which no other argument determines  [contract: %s]'
                             % (fname, path, g, spec.text))
        if any(a != b and a != 1 and b != 1 for a, b in zip(reversed(got), reversed(full[0]))):
            raise ValueError('%s: %s, of shape %s, has the leading axes %s, which do not broadcast with %s = %s '
                             '(from %s)  [contract: %s]' % (fname, path, shape, got, g, full[0], where(full),
                                                            spec.text))

    for path, shape, spec, index, arg in occs:          # a 'broadcast' array: numpy-broadcastable to its shape
        if 'broadcast' not in spec.tags:
            continue
        want = []
        for it in spec.items:
            if isinstance(it, _Axis) and it.kind in ('lit', 'anon'):
                want.append(it.key)                     # None for an axis of any size
                continue
            fam = it.fam if isinstance(it, _Group) else it.kind == 'fam'
            slot = (it.key, None if not fam else index + (0 if isinstance(it, _Group) else it.offset))
            if slot not in values:
                raise ValueError('%s: %s is broadcast to its contract, which the other arguments must determine: %s '
                                 'is not  [contract: %s]' % (fname, path, it.key, spec.text))
            if isinstance(it, _Group):
                want.extend(values[slot][0])
            else:
                want.append(values[slot][0] + (it.offset if it.kind == 'sym' else 0))
        if len(shape) > len(want) or any(a != 1 and b is not None and a != b
                                         for a, b in zip(reversed(shape), reversed(want))):
            raise ValueError('%s: %s, of shape %s, does not broadcast to %s  [contract: %s]'
                             % (fname, path, shape, tuple(want), spec.text))

    out, families, unsplit = {}, {}, {}
    for (key, index), (value, _, _) in values.items():
        if key.startswith('~'):
            continue
        if '+' in key:
            unsplit.update({g: tuple(key.split('+')) for g in key.split('+')})
            out[key] = value                            # s['K+C']: the block as a whole
        elif index is None:
            out[key] = value
        else:
            families.setdefault(key, {})[index] = value
    for key, fam in families.items():
        out[key] = tuple(fam.get(i) for i in range(max(fam) + 1))      # None: a member no argument shows
    return Bindings(out, {g: n for g, n in lens.items() if n is not None}, unsplit)


def _blame_lengths(fname, occs, given_lens):
    """The numbers of axes are inconsistent: name the first array that breaks the system, and what was known."""
    patterns = []
    for path, shape, spec, _, _ in occs:
        before = _group_lengths(tuple(patterns), given_lens) if patterns else {}
        patterns.append((spec, len(shape)))
        try:
            _group_lengths(tuple(dict.fromkeys(patterns)), given_lens)
        except ValueError:
            known = ', '.join('%s has %d' % (g, before[g]) for g in dict.fromkeys(
                it.key for it in spec.items if isinstance(it, _Group)) if before.get(g) is not None)
            raise ValueError('%s: %s has shape %s, %d axes: the wrong number for its contract%s  [contract: %s]'
                             % (fname, path, shape, len(shape),
                                ', where %s (from the arguments before it)' % known if known else '',
                                spec.text)) from None
    raise ValueError('%s: the given group lengths are inconsistent with the contracts' % fname)


def _order_hint(fname, given, args):
    """After a refusal only: would the call fit with a tuple's parts, or two arguments, in another order?"""
    import itertools

    def fits(trial):
        leaves = []
        try:
            for name, (value, spec) in trial.items():
                _leaves(fname, name, value, spec, leaves)
            _match(fname, given, leaves)
            return True
        except (TypeError, ValueError, SyntaxError):
            return False

    for name, (value, spec) in args.items():
        if isinstance(spec, Struct) and isinstance(value, (tuple, list)) and len(value) == len(spec.parts) <= 4:
            for perm in itertools.permutations(range(len(value))):
                if perm != tuple(range(len(value))) and fits({**args, name: (tuple(value[j] for j in perm), spec)}):
                    return ('the call fits if the parts of %s are read in the order (%s): it is (%s). Were they '
                            'given out of order?' % (name, ', '.join(spec.parts[perm.index(j)][0] for j in
                                                                      range(len(value))),
                                                      ', '.join(p for p, _ in spec.parts)))
    for a, b in itertools.combinations(args, 2):
        if fits({**args, a: (args[b][0], args[a][1]), b: (args[a][0], args[b][1])}):
            return 'the call fits with %s and %s exchanged. Were they given in the other order?' % (a, b)
    return None


# The names ruled on 2026-12-03 (DECISIONS.md, round 2), as aliases: this prototype keeps its first names inside.
TuplePattern = Struct
ShapeMatch = Bindings
