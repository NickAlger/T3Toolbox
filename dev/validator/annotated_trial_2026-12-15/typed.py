import typing as typ
import numpy as np
from t3toolbox.backend.base.common import RaggedOrPacked
NDArray = np.ndarray
def tv_to_dense(
        frame:           typ.Tuple[typ.Annotated[typ.Sequence[NDArray], 'len=d, elm_shape=C+(nD[i], N[i])'],
                                   typ.Annotated[typ.Sequence[NDArray], 'len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])'],
                                   typ.Annotated[typ.Sequence[NDArray], 'len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])'],
                                   typ.Annotated[typ.Sequence[NDArray], 'len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])']],
        coordinates:     typ.Tuple[typ.Annotated[typ.Sequence[NDArray], 'X, len=d, elm_shape=K+C+(nU[i], N[i])'],
                                   typ.Annotated[typ.Sequence[NDArray], 'X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])']],
        left_boundary:   typ.Union[typ.Annotated[NDArray, '(rL[0],) | C+(rL[0],) | K+C+(rL[0],)'], None, typ.Literal['ones']] = 'ones',
) -> NDArray: ...
def either(cores: typ.Tuple[typ.Annotated[RaggedOrPacked, 'len=d, elm_shape=C+(n[i], N[i])'],
                            typ.Annotated[RaggedOrPacked, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])']],
) -> typ.Annotated[RaggedOrPacked, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])']: ...
a = np.zeros((2, 2))
tv_to_dense(((a,), (a,), (a,), (a,)), ((a,), (a,)))
tv_to_dense(((a,), (a,), (a,)), ((a,), (a,)))
tv_to_dense(((a,), (a,), (a,), (a,)), ((a,), (a,)), 'zeros')
either(((a,), a))
reveal_type(either((a, a)))
