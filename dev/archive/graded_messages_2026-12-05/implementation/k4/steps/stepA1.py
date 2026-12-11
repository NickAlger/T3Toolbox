"""K4 part A, step A1: the backend batch (``backend/fitting.py``): the private reader of the kind and the order shared
with the frontend batch (note D7; the constructor's lines moved, its words with the class name a parameter, the
backend's words unchanged), a structural ``__repr__`` (D8; prose §3, §4.5), §4.5's sentence of the class docstring.

    python3 -B stepA1.py TREE
"""
import sys

from _edit import Files, block, sub

F = Files(sys.argv[1])
P = 't3toolbox/backend/fitting.py'
t = F[P]
assert '_read_kind_and_order' not in t, 'built already'

# ---- the reader, before the class; the constructor calls it
OLD_INIT = """    ) -> None:
        if not isinstance(kind, str):
            raise TypeError('LeastSquaresBatch: the kind is a string, one of %s, the first argument: '
                            'LeastSquaresBatch(kind, order, sample, y, *, block_weight=..., full_weight=..., '
                            'minibatch_scale=..., drawn_indices=...); got a %s' % (_KINDS, type(kind).__name__))
        if kind not in _KINDS:
            raise ValueError('LeastSquaresBatch: unknown kind %r; expected one of %s' % (kind, _KINDS))
        order = contractions._read_order(order, 'LeastSquaresBatch')
        if kind == 'entries' and order != ():
            raise ValueError("LeastSquaresBatch: the entries kind has no jets: its order is (), got %r "
                             "(a derivative of entries is the apply kind at the one-hot jet)" % (order,))
"""
NEW_INIT = """    ) -> None:
        kind, order = _read_kind_and_order(kind, order, 'LeastSquaresBatch')
"""
t = sub(t, OLD_INIT, NEW_INIT, 'the constructor')

READER = '''def _read_kind_and_order(
        kind:   str,                        # 'probe' | 'apply' | 'entries'
        order:  typ.Tuple[int, ...],        # a tuple of nonnegative ints; entries: ()
        who:    str,                        # the class the words name: 'LeastSquaresBatch', or the frontend's
) -> typ.Tuple[
        str,                                # the kind
        typ.Tuple[int, ...],                # the order, Python ints
]:
    \'\'\'The kind and the order of a least-squares batch, checked (structural, always): the kind one of ``_KINDS``, the
    order a tuple of nonnegative integers, ``()`` for entries. The one reader of the two batch classes, the backend's
    and the frontend's (:py:class:`t3toolbox.fitting.LeastSquaresBatch`), each message naming the caller's class.\'\'\'
    if not isinstance(kind, str):
        raise TypeError('%s: the kind is a string, one of %s, the first argument: '
                        '%s(kind, order, sample, y, *, block_weight=..., full_weight=..., '
                        'minibatch_scale=..., drawn_indices=...); got a %s' % (who, _KINDS, who, type(kind).__name__))
    if kind not in _KINDS:
        raise ValueError('%s: unknown kind %r; expected one of %s' % (who, kind, _KINDS))
    order = contractions._read_order(order, who)
    if kind == 'entries' and order != ():
        raise ValueError("%s: the entries kind has no jets: its order is (), got %r "
                         "(a derivative of entries is the apply kind at the one-hot jet)" % (who, order))
    return kind, order


@dataclass(frozen=True, eq=False, init=False)
class LeastSquaresBatch:
'''
t = sub(t, '@dataclass(frozen=True, eq=False, init=False)\nclass LeastSquaresBatch:\n', READER, 'the reader')

# ---- __repr__ (structure only, never the arrays; never raises)
REPR = '''    __hash__ = None

    def __repr__(self) -> str:
        \'\'\'The kind, the jet shape and the form, never the arrays:
        ``t3toolbox.backend.fitting.LeastSquaresBatch(kind='apply', order=(), ragged)``.\'\'\'
        members = (self.sample, self.y, self.full_weight) if self.kind == 'probe' else (self.sample,)
        forms = [packing._form(m) for m in members if m is not None]
        form = next((f for f in forms if f is not None), None) or 'no per-mode member'
        return 't3toolbox.backend.fitting.LeastSquaresBatch(kind=%r, order=%r, %s)' % (self.kind, self.order, form)

    def data_metric(
'''
t = sub(t, '    __hash__ = None\n\n    def data_metric(\n', REPR, '__repr__')

# ---- §4.5: the class docstring's sentence
old, new = block('t3toolbox/backend/fitting.py', 'PAIR')
t = sub(t, old, new, '§4.5')

F[P] = t
F.write()
