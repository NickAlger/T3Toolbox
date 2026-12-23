"""What the type language says today of the forms the boundary design needs."""
import numpy as np
from t3toolbox.backend.base.type_patterns import match_types
def tt(r, n=(3, 4), C=()): return [np.zeros(C + (r[i], n[i], r[i+1])) for i in range(len(n))]
def go(label, **kw):
    try: s = match_types('f', **kw); print('ok     ', label, '|', dict(s.took), dict(s.tags))
    except Exception as e: print('REFUSED', label, '|', type(e).__name__, str(e).split('\n')[0][:170])
T = 'len=d, elm_shape=C+(r%s[i], n%s[i], r%s[i+1])'; X, Y = T % ('', '', ''), T % ('y', 'y', 'y')
x, y = tt((2, 3, 2)), tt((2, 5, 2)); dense = 'shape=C+[(r[0],)]+(n[0],...,n[d-1])+[(r[d],)]'
go('value, legs open',      x=(x, X), left_boundary=(None, "'ones' | None"), right_boundary=(None, "'ones' | None"), z=(np.zeros((2, 3, 4, 2)), dense))
go('value, legs closed',    x=(x, X), left_boundary=('ones', "'ones' | None"), right_boundary=('ones', "'ones' | None"), z=(np.zeros((3, 4)), dense))
go('value, spelled open',   x=(x, X), left_boundary=('open', "'ones' | 'open'"), right_boundary=('open', "'ones' | 'open'"), z=(np.zeros((2, 3, 4, 2)), dense))
S_ = 'len=d, elm_shape=C+(r[i]+ry[i], n[i]+ny[i], r[i+1]+ry[i+1])'
go('sum, legs joined',      x=(x, X), y=(y, Y), z=(tt((4, 8, 4), (6, 8)), S_))
go('sum, legs shared',      x=(x, X), y=(y, Y), z=(tt((2, 8, 2), (6, 8)), S_))
go('sum, legs shared, free letters', x=(x, X), y=(y, Y), z=(tt((2, 8, 2), (6, 8)), T % ('z', 'z', 'z')))
go('the same with WRONG legs, free letters', x=(x, X), y=(y, Y), z=(tt((9, 8, 9), (6, 8)), T % ('z', 'z', 'z')))
Mx = "'ones' | None | (r[0], ry[0]) | C+(r[0], ry[0])"
go('inner, a matrix',       x=(x, X), y=(y, Y), left_boundary=(np.zeros((2, 2)), Mx), right_boundary=(None, "'ones' | None"))
go('inner, a stacked matrix', x=(tt((2, 3, 2), C=(7,)), X), y=(tt((2, 5, 2), C=(7,)), Y), left_boundary=(np.zeros((7, 2, 2)), Mx), right_boundary=(None, "'ones' | None"))
go('inner, matrix or a vector for each', x=(x, X), y=(y, Y), left_boundary=((np.zeros(2), np.zeros(2)), "'ones' | None | (r[0], ry[0]) | (a, b), each len=1, elm_shapes (r[0],), (ry[0],)"))
go('inner, matrix or one vector, stacked', x=(tt((2, 3, 2), C=(7,)), X), y=(tt((2, 5, 2), C=(7,)), Y), left_boundary=(np.zeros((7, 2)), "'ones' | None | (r[0], ry[0]) | C+(r[0],)"))
from typing import Annotated, Literal, Sequence, Tuple, Union
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec
import t3toolbox.tucker_tensor_train as t3
A = Annotated
def inner(x: A[Sequence[NDArray], Spec(len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')], y: A[Sequence[NDArray], Spec(len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
          left_boundary: Union[None, Literal['ones'], A[NDArray, Spec(shape='(rx[0], ry[0]) | C+(rx[0], ry[0])')],
                               Tuple[A[NDArray, Spec(name='a', shape='~C+(rx[0],)')], A[NDArray, Spec(name='b', shape='~C+(ry[0],)')]]] = 'ones'):
    return match_types(inner, locals()).took
for n, b in (('matrix', np.zeros((2, 3))), ('stack of matrices', np.zeros((7, 2, 3))), ('a vector for each', (np.zeros((7, 2)), np.zeros((1, 3))))):
    try: print('ok      inner in a signature,', n, dict(inner(tt((2, 3, 2), C=(7,)), tt((3, 5, 3), C=(7,)), b)))
    except Exception as e: print('REFUSED inner in a signature,', n, type(e).__name__, str(e)[:200])
