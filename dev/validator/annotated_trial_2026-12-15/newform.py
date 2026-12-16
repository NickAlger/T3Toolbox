import typing as typ
from typing import Annotated
import numpy as np
from t3toolbox.backend.base.common import NDArray
from engine import parse
RaggedOrUniform = typ.TypeVar('RaggedOrUniform', typ.Tuple[NDArray, ...], NDArray)
#[t3_zeros A]
def t3_zeros(
        shape: Annotated[
            typ.Sequence[int],
            'value=(N[0],...,N[d-1])'
        ],
        tucker_ranks: Annotated[
            typ.Sequence[int],
            'value=(n[0],...,n[d-1])'
        ],
        tt_ranks: Annotated[
            typ.Sequence[int],
            'value=(r[0],...,r[d])'
        ],
        stack_shape: Annotated[
            typ.Sequence[int],
            'value=C'
        ] = (),
        use_jax: bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> typ.Tuple[
    Annotated[
        typ.Tuple[NDArray, ...],
        'tucker_cores: len=d, elm_shape=C+(n[i], N[i])'
    ],
    Annotated[
        typ.Tuple[NDArray, ...],
        'tt_cores: len=d, elm_shape=C+(r[i], n[i], r[i+1])'
    ],
]:
    #[]
    s = parse(t3_zeros, locals()); return s
#[t3_zeros B]
def t3_zeros(
        shape:         Annotated[typ.Sequence[int], 'value=(N[0],...,N[d-1])'],
        tucker_ranks:  Annotated[typ.Sequence[int], 'value=(n[0],...,n[d-1])'],
        tt_ranks:      Annotated[typ.Sequence[int], 'value=(r[0],...,r[d])'],
        stack_shape:   Annotated[typ.Sequence[int], 'value=C'] = (),

        use_jax:       bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> typ.Tuple[
    Annotated[typ.Tuple[NDArray, ...], 'tucker_cores: len=d, elm_shape=C+(n[i], N[i])'],
    Annotated[typ.Tuple[NDArray, ...], 'tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])'],
]:
    #[]
    s = parse(t3_zeros, locals()); return s
#[left_svd B]
def left_svd(
        G0_i_a_j:  Annotated[NDArray, 'shape=stack+(i, a, j)'],
        min_rank:  int = None,    # a floor on the kept rank x
        max_rank:  int = None,    # a cap on the kept rank x
        rtol:      float = None,  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      float = None,  # tail tolerance, as in truncated_svd; requires stack = ()
) -> typ.Tuple[
    Annotated[NDArray, 'U:  shape=stack+(i, a, x)'],
    Annotated[NDArray, 'ss: shape=stack+(x,)'],
    Annotated[NDArray, 'Vt: shape=stack+(x, j)'],
]:
    #[]
    s = parse(left_svd, locals()); return s
#[tv_to_dense A]
def tv_to_dense(
        frame: typ.Tuple[
            Annotated[
                typ.Sequence[NDArray],
                'down: len=d, elm_shape=C+(nD[i], N[i])'
            ],
            Annotated[
                typ.Sequence[NDArray],
                'up: len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])'
            ],
            Annotated[
                typ.Sequence[NDArray],
                'left: len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])'
            ],
            Annotated[
                typ.Sequence[NDArray],
                'right: len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])'
            ],
        ],
        coordinates: typ.Tuple[
            Annotated[
                typ.Sequence[NDArray],
                'V: X, len=d, elm_shape=K+C+(nU[i], N[i])'
            ],
            Annotated[
                typ.Sequence[NDArray],
                'H: X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])'
            ],
        ],
        left_boundary: typ.Union[
            Annotated[
                NDArray,
                '(rL[0],) | C+(rL[0],) | K+C+(rL[0],)'
            ],
            None,
            typ.Literal['ones'],
        ] = 'ones',
        right_boundary: typ.Union[
            Annotated[
                NDArray,
                '(rR[d],) | C+(rR[d],) | K+C+(rR[d],)'
            ],
            None,
            typ.Literal['ones'],
        ] = 'ones',
) -> Annotated[
    NDArray,
    'shape=K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]'
]:
    #[]
    s = parse(tv_to_dense, locals()); return s
#[tv_to_dense B]
def tv_to_dense(
        frame: typ.Tuple[
            Annotated[typ.Sequence[NDArray], 'down:  len=d, elm_shape=C+(nD[i], N[i])'],
            Annotated[typ.Sequence[NDArray], 'up:    len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])'],
            Annotated[typ.Sequence[NDArray], 'left:  len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])'],
            Annotated[typ.Sequence[NDArray], 'right: len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])'],
        ],
        coordinates: typ.Tuple[
            Annotated[typ.Sequence[NDArray], 'V: X, len=d, elm_shape=K+C+(nU[i], N[i])'],
            Annotated[typ.Sequence[NDArray], 'H: X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])'],
        ],
        left_boundary: typ.Union[
            Annotated[NDArray, '(rL[0],) | C+(rL[0],) | K+C+(rL[0],)'], None, typ.Literal['ones'],
        ] = 'ones',
        right_boundary: typ.Union[
            Annotated[NDArray, '(rR[d],) | C+(rR[d],) | K+C+(rR[d],)'], None, typ.Literal['ones'],
        ] = 'ones',
) -> Annotated[NDArray, 'shape=K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]']:
    #[]
    s = parse(tv_to_dense, locals()); return s
#[fv_to_t3 B]
def fv_to_t3(
        index: typ.Tuple[bool, int],  # (use_tt_coordinate, i), i may count from the end
        frame: typ.Tuple[
            Annotated[RaggedOrUniform, 'down:  len=d, elm_shape=C+(nD[i], N[i])'],
            Annotated[RaggedOrUniform, 'up:    len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])'],
            Annotated[RaggedOrUniform, 'left:  len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])'],
            Annotated[RaggedOrUniform, 'right: len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])'],
        ],
        coordinates: typ.Tuple[
            Annotated[RaggedOrUniform, 'V: X, len=d, elm_shape=K+C+(nU[i], N[i])'],
            Annotated[RaggedOrUniform, 'H: X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])'],
        ],
) -> typ.Tuple[
    Annotated[RaggedOrUniform, 'tucker_cores: len=d, elm_shape=K+C+(n[i], N[i])'],
    Annotated[RaggedOrUniform, 'tt_cores:     len=d, elm_shape=K+C+(r[i], n[i], r[i+1])'],
]:
    #[]
    s = parse(fv_to_t3, locals()); return s
#[ut3_scale B]
def ut3_scale(
        x: typ.Tuple[
            Annotated[NDArray, 'tucker_supercore: len=d, elm_shape=C+(n[i], N[i])'],
            Annotated[NDArray, 'tt_supercore:     len=d, elm_shape=C+(r[i], n[i], r[i+1])'],
            Annotated[typ.Sequence[int], 'shape: value=(N[0],...,N[d-1])'],
            typ.Tuple[
                Annotated[np.ndarray, 'tucker_edge_mask: HOST bool, len=d,   elm_shape=C+(n[i],)'],
                Annotated[np.ndarray, 'tt_edge_mask:     HOST bool, len=d+1, elm_shape=C+(r[i],)'],
            ],
        ],
        s: Annotated[typ.Union[float, NDArray], '() | C'],
):
    #[]
    p = parse(ut3_scale, locals()); return p
#[probe_data_metric B]
def probe_data_metric(
        order: typ.Sequence[int],  # the jet shape; F = tuple(n+1 for n in order)
        r: Annotated[RaggedOrUniform, 'Y*, len=d, elm_shape=F+W+K+C+(N[i],)'],
        block_weight: typ.Optional[
            Annotated[NDArray, 'shape=(d,)+F']
        ],                         # None is ones
        full_weight: typ.Optional[
            Annotated[RaggedOrUniform, 'len=d, elm_shape=F+~W+~K+~C+(N[i],)']
        ],                         # None is ones
        minibatch_scale: typ.Optional[
            Annotated[typ.Union[float, NDArray], 'shape=()']
        ],                         # None is 1
) -> Annotated[RaggedOrUniform, 'M r: Y, len=d, elm_shape=F+W+K+C+(N[i],)']:
    #[]
    s = parse(probe_data_metric, locals(), given={'F': tuple(n + 1 for n in order)}); return s
#[end]
