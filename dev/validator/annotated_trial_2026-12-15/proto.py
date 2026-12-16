"""Throwaway: patterns read from typ.Annotated instead of comments, on the parser we have."""
import typing as typ, inspect, numpy as np
from t3toolbox.backend.base.common import NDArray, RaggedOrPacked
from t3toolbox.backend.base.type_patterns import type_pattern, tuple_pattern, match_types
A, Seq, Tup = typ.Annotated, typ.Sequence, typ.Tuple

def kind(t):                                   # what the PYTHON type says: one array, a sequence of arrays, either
    if isinstance(t, typ.TypeVar): return 'ragged or uniform, '
    o = typ.get_origin(t)
    if getattr(o, '__name__', '') in ('tuple', 'list', 'Sequence'): return ''
    return 'array'
def pattern(t, uniform=False):                 # an annotation -> one of today's patterns (text, or a TypePattern)
    if typ.get_origin(t) is A:
        base, *meta = typ.get_args(t); text = next(m for m in meta if isinstance(m, str)); k = kind(base)
        if text.startswith('len='): text = ('uniform, ' if k == 'array' and 'elm_shape' in text else '' if k == 'array' else k) + text
        return text
    o, a = typ.get_origin(t), typ.get_args(t)
    if o is tuple: return tuple_pattern(**{n: pattern(x) for n, x in zip(getattr(t, '_names', None) or ['part%d' % i for i in range(len(a))], a)})
    if o is typ.Union:
        out = []
        for x in a:
            if x is type(None): out.append('None')
            elif typ.get_origin(x) is typ.Literal: out += ["'%s'" % v for v in typ.get_args(x)]
            else: out.append(pattern(x))
        return ' | '.join(out)
    return None
def parse(function, arguments, given=None):    # the explicit call at the top of a body
    hints = typ.get_type_hints(function, include_extras=True)
    pats = {n: (v, pattern(hints[n])) for n, v in arguments.items() if n in hints and pattern(hints[n]) is not None}
    return match_types(function.__name__, given=given, **pats)

# ---- three signatures in the new form
def t3_zeros(
        shape:         A[Seq[int], 'value=(N[0],...,N[d-1])'],
        tucker_ranks:  A[Seq[int], 'value=(n[0],...,n[d-1])'],
        tt_ranks:      A[Seq[int], 'value=(r[0],...,r[d])'],
        stack_shape:   A[Seq[int], 'value=C'] = (),
):
    s = parse(t3_zeros, locals()); return dict(s.sizes)

def tv_to_dense(
        frame:           Tup[A[Seq[NDArray], 'len=d, elm_shape=C+(nD[i], N[i])'],            # down
                             A[Seq[NDArray], 'len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])'],  # up
                             A[Seq[NDArray], 'len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])'],  # left
                             A[Seq[NDArray], 'len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])']], # right
        coordinates:     Tup[A[Seq[NDArray], 'X, len=d, elm_shape=K+C+(nU[i], N[i])'],           # V
                             A[Seq[NDArray], 'X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])']],# H
        left_boundary:   typ.Union[A[NDArray, '(rL[0],) | C+(rL[0],) | K+C+(rL[0],)'], None, typ.Literal['ones']] = 'ones',
):
    s = parse(tv_to_dense, locals()); return dict(s.sizes), dict(s.tags), dict(s.took)

def either(                                    # both layers: the TypeVar carries the form
        cores:  Tup[A[RaggedOrPacked, 'len=d, elm_shape=C+(n[i], N[i])'], A[RaggedOrPacked, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])']],
) -> A[RaggedOrPacked, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])']:
    s = parse(either, locals()); return dict(s.sizes), dict(s.tags), {k: dict(v) for k, v in s.pads.items()}

def uniform_t3(                                # parts of different sorts: what a comment cannot state today
        x:  Tup[A[NDArray, 'len=d, elm_shape=C+(n[i], N[i])'], A[NDArray, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])'],
                A[Seq[int], 'value=(N[0],...,N[d-1])'],
                Tup[A[np.ndarray, 'HOST bool, uniform, len=d, elm_shape=C+(n[i],)'], A[np.ndarray, 'HOST bool, uniform, len=d+1, elm_shape=C+(r[i],)']]],
):
    s = parse(uniform_t3, locals()); return dict(s.sizes), {k: dict(v) for k, v in s.pads.items()}

if __name__ == '__main__':
    import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as u, t3toolbox.manifold as m
    np.random.seed(0)
    def show(label, f):
        try: print(label, '\n    ', f())
        except Exception as e: print(label, '\n     %s: %s' % (type(e).__name__, str(e)[:330]))
    x = t3.TuckerTensorTrain.randn((5,6,7),(2,3,4),(1,2,3,1),stack_shape=(3,)); ux = u.UniformTuckerTensorTrain.from_t3(x)
    show('t3_zeros', lambda: t3_zeros([5,6,7],[2,3,4],(1,2,3,1),(3,)))
    show('t3_zeros, shape one short', lambda: t3_zeros([5,6],[2,3,4],(1,2,3,1)))
    v = m.MANIFOLD.randn(m.MANIFOLD.base_point(x).frame, tangent_stack_shape=(2,))
    F, V = v.data
    show('tv_to_dense', lambda: tv_to_dense(F, V)); show('tv_to_dense, left open', lambda: tv_to_dense(F, V, None))
    show('tv_to_dense, three stores', lambda: tv_to_dense(F[:3], V))
    show('either, ragged', lambda: either(x.data)); show('either, uniform', lambda: either(ux.data[:2])); show('either, mixed', lambda: either((x.data[0], ux.data[1])))
    show('uniform_t3, the whole .data', lambda: uniform_t3(ux.data))
    print(str(inspect.signature(t3_zeros))[:400])
