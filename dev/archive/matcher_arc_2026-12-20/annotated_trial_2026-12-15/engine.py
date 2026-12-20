"""Throwaway reader: typ.Annotated -> today's patterns. The Python type gives the container; the string, the rest."""
import typing as typ, re
from t3toolbox.backend.base.type_patterns import match_types, tuple_pattern
def container(t):
    if isinstance(t, typ.TypeVar): return 'ragged or uniform'
    return 'sequence' if getattr(typ.get_origin(t), '__name__', '') in ('tuple', 'list', 'Sequence') else 'array'
def member(t):                                   # (part name or None, pattern text or TypePattern or None)
    if typ.get_origin(t) is typ.Annotated:
        base, text = typ.get_args(t)[:2]; c = container(base)
        m = re.match(r'([A-Za-z_][\w ]*):\s*(.*)', text); name, body = (m.group(1), m.group(2)) if m else (None, text)
        if 'elm_shape' in body and c != 'sequence':
            sp = re.match(r'((?:X\*?|Y\*?|HOST bool), )?(.*)', body); lead = sp.group(1) or ''
            word = 'uniform, ' if c == 'array' else 'ragged or uniform, '
            body = lead + word + sp.group(2)
        return name, body
    o, a = typ.get_origin(t), typ.get_args(t)
    if o is tuple and a and a[-1] is not Ellipsis:
        ms = [member(x) for x in a]
        if any(p is None for _, p in ms): return None, None
        return None, tuple_pattern(**{n or ('masks' if not isinstance(p, str) else 'part%d' % i): p for i, (n, p) in enumerate(ms)})
    if o is typ.Union:
        out = ['None' if x is type(None) else "'%s'" % typ.get_args(x)[0] if typ.get_origin(x) is typ.Literal else member(x)[1] for x in a]
        return None, (None if any(p is None for p in out) else ' | '.join(sorted(out, key=lambda p: p != 'None')))
    return None, None
def patterns(f): return {n: member(t)[1] for n, t in typ.get_type_hints(f, include_extras=True).items()}
def parse(f, arguments, given=None):
    p = patterns(f)
    return match_types(f.__qualname__, given=given, **{n: (v, p[n]) for n, v in arguments.items() if p.get(n) is not None})
