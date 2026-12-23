# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""
Basic Tucker tensor trains with non-uniform (ragged) shape and ranks.
"""
import math
import os
import numpy as np
import numbers
from dataclasses import dataclass
from functools import cached_property

import t3toolbox.backend.algebra.t3_conversions as t3_conversions
import t3toolbox.backend.algebra.t3_constructors as t3_constructors
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.apply as apply
import t3toolbox.backend.sampling.entries as entries
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.data_preparation as data_preparation
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.algebra.t3_operations as ragged_operations
import t3toolbox.backend.algebra.t3_orthogonalization as ragged_orthogonalization
import t3toolbox.backend.algebra.t3_linalg as ragged_linalg
import t3toolbox.backend.algebra.t3_svd as ragged_t3svd
import t3toolbox.backend.algebra.sharing as backend_sharing
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.safety as safety
import t3toolbox.corewise_vectors as cv

import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, class_pattern, match_types
from typing import Annotated, BinaryIO, Literal, Optional, Sequence, Tuple, Union, overload

jax = None
if common.jax_available:
    import jax


__all__ = [
    'TuckerTensorTrain',
    'T3Weights',
    't3_absorb_weights',
    't3_weighted_norm',
    't3_weighted_inner',
]


###########################################
########    Tucker Tensor Train    ########
###########################################


#####################################################################
#########    The frontend's checks of a sampling call    ############
#####################################################################
# Each sampling method parses its arguments under its own name; the form of a direction is guarded here.

def _core_directions(
        x,                               # the point: a TuckerTensorTrain or a UniformTuckerTensorTrain
        core_directions,                 # a T3CorewiseTangent (ragged) or a UT3CorewiseTangent (uniform)
        who:   str,                      # the method, for the messages
        what:  str = 'core_directions',  # the argument, for the messages
):                                       # its arrays, as the backend takes them: (dB, dG), or the two supercores
    '''A direction in the cores is a corewise tangent of ``x``'s layer, of ``x``'s core shapes with a stack ``K`` in
    front of ``x``'s (structural, every mode; a covector, a raw tuple or a ``TuckerTensorTrain`` raises ``TypeError``).'''
    cls = cv.T3CorewiseTangent if isinstance(x, TuckerTensorTrain) else cv.UT3CorewiseTangent
    cv._require_at_point(x, core_directions, who, what, cls)
    return core_directions.coordinates


def _refuse_other_layer(
        who: str,  # the method, for the message
        x,         # self: a TuckerTensorTrain or a UniformTuckerTensorTrain
        other,     # the other operand
) -> None:
    '''``TypeError`` when a T3's method meets a T3 of the other layer, ragged with uniform (structural, every mode):
    ragged works with ragged and uniform with uniform, and the message says how to convert.'''
    if cv._is_tensor(other) and isinstance(other, TuckerTensorTrain) != isinstance(x, TuckerTensorTrain):
        layer = lambda z: 'ragged' if isinstance(z, TuckerTensorTrain) else 'uniform'
        raise TypeError('%s: self is a %s (%s) and other a %s (%s); ragged works with ragged and uniform with '
                        'uniform. Convert one first: UniformTuckerTensorTrain.from_t3(x) makes a ragged x uniform, '
                        'ux.to_t3() makes a uniform ux ragged.'
                        % (who, type(x).__name__, layer(x), type(other).__name__, layer(other)))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class TuckerTensorTrain(common.ExplicitEquality):
    """
    Tucker tensor train with non-uniform (ragged) shape and ranks.

    Tensor network diagram for a TuckerTensorTrain with ``d`` free indices::

            r0        r1        r2       r(d-1)          rd
        1 ------ G0 ------ G1 ------ ... ------ G(d-1) ------ 1
                 |         |                    |
                 | n0      | n1                 | n(d-1)
                 |         |                    |
                 B0        B1                   B(d-1)
                 |         |                    |
                 | N0      | N1                 | N(d-1)
                 |         |                    |

    Cores:
    ------
    The TuckerTensorTrain is defined by its cores:

    - :py:attr:`~tucker_cores`: Tuple[NDArray,...]
        ``tucker_cores = (B0, ..., B(d-1))``, ``Bi.shape=stack_shape+(ni, Ni)``
    - :py:attr:`~tt_cores`: Tuple[NDArray,...]
        ``tt_cores = (G0, ..., G(d-1))``, ``Gi.shape=stack_shape+(ri, ni, r(i+1))``

    Example:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
    >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
    >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores) # TuckerTensorTrain, cores filled with zeros
    >>> print(x.core_shapes)
    (((4, 14), (5, 15), (6, 16)), ((1, 4, 3), (3, 5, 2), (2, 6, 1)))
    >>> print(x.data == (tucker_cores, tt_cores))
    True

    Shape and ranks:
    ----------------
    The structure of a Tucker tensor train is defined by its shape and ranks:

    - :py:attr:`~shape`: Tuple[int,...]
        ``shape = (N0, N1, ..., N(d-1))``
    - :py:attr:`~tucker_ranks`: Tuple[int,...]
        ``tucker_ranks = (n0, n1, ..., n(d-1))``
    - :py:attr:`~tt_ranks`: Tuple[int,...]
        ``tt_ranks = (r0, r1, ..., rd)``
    - :py:attr:`~stack_shape`: Tuple[int,...]
        (optional, more on this below)

    Often, the first and last TT-ranks satisfy ``r0=rd=1``, and "1" in the diagram
    is the number 1. However, it is allowed for these ranks to not be 1, in which case
    the "1"s in the diagram are vectors of ones by default. Functions whose result depends on them take
    ``left_boundary=`` and ``right_boundary=`` to close these legs with other vectors or leave them open
    (:doc:`/boundary_legs`). You can make ``r0=rd=1`` using :py:meth:`~squash_tails`.

    Example:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
    >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
    >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores) # TuckerTensorTrain, cores filled with zeros
    >>> print(x.d)
    3
    >>> print(x.shape)
    (14, 15, 16)
    >>> print(x.tucker_ranks)
    (4, 5, 6)
    >>> print(x.tt_ranks)
    (1, 3, 2, 1)


    Stacking:
    ---------
    Many stacked Tucker tensor trains with the same shape and ranks may be stored in this object for vectorized operations.
    In this case,

    - ``tucker_cores[ii].shape=stack_shape+(ni,Ni)``
    - ``tt_cores[ii].shape=stack_shape+(ri, ni, r(i+1))``

    If no stacking is used, then ``stack_shape=()``.

    Operations that use a numerical tolerance (``rtol`` or ``atol``) cannot be used with stacked TuckerTensorTrains
    because the shape of the results could vary between different elements of the stack.

    Examples:

    Create a stacked TuckerTensorTrain from stacked core arrays:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> tucker_cores = [np.ones((6,7, 4,14)),np.ones((6,7, 5,15)),np.ones((6,7, 6,16))]
    >>> tt_cores = [np.ones((6,7, 1,4,3)), np.ones((6,7, 3,5,2)), np.ones((6,7, 2,6,1))]
    >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores) # TuckerTensorTrain, cores filled with ones
    >>> print(x.stack_shape)
    (6, 7)
    >>> print(x.structure)
    ((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), (6, 7))

    Create a stacked TuckerTensorTrain by stacking several TuckerTensorTrains:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> x00 = t3.TuckerTensorTrain.randn((13,14,15), (4,5,6), (2,8,9,3))
    >>> x01 = t3.TuckerTensorTrain.randn((13,14,15), (4,5,6), (2,8,9,3))
    >>> x10 = t3.TuckerTensorTrain.randn((13,14,15), (4,5,6), (2,8,9,3))
    >>> x11 = t3.TuckerTensorTrain.randn((13,14,15), (4,5,6), (2,8,9,3))
    >>> print([B.shape for B in x00.tucker_cores])
    [(4, 13), (5, 14), (6, 15)]
    >>> print([G.shape for G in x00.tt_cores])
    [(2, 4, 8), (8, 5, 9), (9, 6, 3)]
    >>> print(x00.stack_shape)
    ()
    >>> x_stacked = t3.TuckerTensorTrain.stack([[x00, x01], [x10, x11]])
    >>> print([B.shape for B in x_stacked.tucker_cores])
    [(2, 2, 4, 13), (2, 2, 5, 14), (2, 2, 6, 15)]
    >>> print([G.shape for G in x_stacked.tt_cores])
    [(2, 2, 2, 4, 8), (2, 2, 8, 5, 9), (2, 2, 9, 6, 3)]
    >>> print(x_stacked.stack_shape)
    (2, 2)

    Using ``rtol`` option in :py:meth:`~t3svd` yields an error for stacked TuckerTensorTrains

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> x = t3.TuckerTensorTrain.randn((13,14,15), (4,5,6), (2,8,9,3))
    >>> result = x.t3svd() # OK
    >>> result = x.t3svd(rtol=1e-2) # OK
    >>> x = t3.TuckerTensorTrain.randn((13,14,15), (4,5,6), (2,8,9,3), stack_shape=(2,3))
    >>> result = x.t3svd() # OK
    >>> result = x.t3svd(rtol=1e-2) # Error!   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError


    Minimal ranks:
    --------------
    Tucker tensor train ranks are minimal if they satisfy the following conditions,
        - ``r(i+1) <= (ri*ni)`` for ``i=1,...,d``
        - ``ri <= (ni*r(i+1))`` for ``i=1,...,d``
        - ``ni <= (ri*r(i+1))`` for ``i=1,...,d``
        - ``ni <= Ni`` for ``i=1,...,d``

    The first three conditions say that the product of any two dimensions of a TT core
    is at least as large as the other dimension. The last condition says that the Tucker ranks
    are less than the tensor shape.

    Here, minimal ranks are defined with respect to a generic Tucker tensor train
    with the given shape and rank structure. We do not account for numerical
    rank deficiency.

    Minimal ranks always exist and are unique.
        - Minimal TT ranks are equal to the ranks of ``(N0*...*Ni) x (N(i+1)*...*N(d-1))`` matrix unfoldings.
        - Minimal Tucker ranks are equal to the ranks of ``Ni x (N0*...*N(i-1)*N(i+1)*...*N(d-1))`` matricizations.

    More on the connection between minimal ranks and unfoldings/matricizations: :doc:`/t3svd_minimal_ranks`.

    Example:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,99,6,7), (1,4,9,7,1)) # random T3
    >>> print(x.ranks)
    ((4, 99, 6, 7), (1, 4, 9, 7, 1))
    >>> print(x.minimal_ranks())
    ((4, 14, 6, 7), (1, 4, 9, 7, 1))
    >>> print(x.has_minimal_ranks())
    False
    >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (1,4,9,7,1))
    >>> print(x.has_minimal_ranks())
    True
    >>> x = t3.TuckerTensorTrain.zeros((13,14,15,16), (4,5,6,7), (1,4,9,7,1)) # T3 filled with zeros
    >>> print(x.has_minimal_ranks()) # minimal ranks depends on structural ranks, not numerical ranks
    True

    Making a TuckerTensorTrain have minimal ranks using :py:meth:`~t3svd`:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (1,99,9,7,1))
    >>> print(x.has_minimal_ranks())
    False
    >>> print(x.minimal_ranks())            # the inflated TT bond 99 is structurally minimal at 4
    ((4, 5, 6, 7), (1, 4, 9, 7, 1))
    >>> x2, _, _ = x.t3svd()
    >>> print(x2.has_minimal_ranks())
    True


    Tensor linear algebra:
    ----------------------
    Linear algebra operations (:py:meth:`addition <__add__>`, :py:meth:`subtraction <__sub__>`, :py:meth:`multiplication <__mul__>`,
    :py:meth:`negation <__neg__>`, :py:meth:`inner products <inner>`, :py:meth:`norms <norm>`, :py:meth:`summing over axes <sum>`)
    are mathematically defined with respect to the ``N0 x ... x N(d-1)`` dense tensors represented by the Tucker tensor trains.
    These operations are performed implicitly using Tucker tensor train cores as a computational device,
    because the dense tensors can be extremely large.
    The results faithfully represent what one would have gotten if one performed the operations on the dense tensors.
    E.g.:
    .. math:: (x + y).to_dense() = x.to_dense() + y.to_dense()

    Adding Tucker tensor trains adds their ranks, and multiplication multiplies their ranks.
    To prevent ranks growing too large when many linear algebra operations are performed in sequence,
    it may be useful to perform truncated T3SVDs between operations
    (using either ``max_tucker_ranks``, ``rtol``, or ``atol`` as parameters in :py:meth:`t3svd`).

    For corewise operations, see :py:mod:`t3toolbox.backend.base.corewise`

    Examples:

    Add two TuckerTensorTrains

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (2,8,9,7,3))
    >>> y = t3.TuckerTensorTrain.randn((13,14,15,16), (9,8,7,6), (1,2,3,4,5))
    >>> print(np.allclose((x + y).to_dense(), x.to_dense() + y.to_dense()))
    True

    A more complicated linear algebra operation with three TuckerTensorTrains

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (2,3,4,3), (1,2,4,3,2))
    >>> y = t3.TuckerTensorTrain.randn((13,14,15,16), (4,3,5,1), (4,3,2,1,2))
    >>> z = t3.TuckerTensorTrain.randn((13,14,15,16), (1,2,3,4), (1,2,3,4,5))
    >>> result = (x * (y * 2.4 + z)).inner(z) + (x - y).norm() + z.sum()
    >>> X, Y, Z = x.to_dense(), y.to_dense(), z.to_dense()
    >>> result2 = np.einsum('ijkl,ijkl', (X * (Y * 2.4 + Z)), Z) + np.linalg.norm(X - Y) + Z.sum()
    >>> print(np.allclose(result, result2))
    True
    """

    tucker_cores:  Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]
    """Tucker cores for the TuckerTensorTrain.
    
    - ``tucker_cores=(B0, ..., B(d-1))``. 
    - ``len(tucker_cores)=d``, 
    - ``tucker_cores[ii]=stack_shape+(ni, Ni)``.
    
    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
    >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
    >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
    >>> print(x.tucker_cores == tucker_cores)
    True
    """

    tt_cores:      Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')]
    """TT cores for the TuckerTensorTrain.

    - ``tt_cores=(G0, ..., G(d-1))``. 
    - ``len(tt_cores)=d``, 
    - ``tt_cores[ii]=stack_shape+(ri, ni, r(i+1))``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
    >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
    >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
    >>> print(x.tt_cores == tt_cores)
    True
    """

    @cached_property
    def data(self) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ]:
        """Tuple containing the Tucker cores and TT cores. ``data=(tucker_cores, tt_cores)``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.ones((4,14)),np.ones((5,15)),np.ones((6,16)))
        >>> tt_cores = (np.ones((1,4,3)), np.ones((3,5,2)), np.ones((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.data == (tucker_cores, tt_cores))
        True
        """
        return tuple(self.tucker_cores), tuple(self.tt_cores)

    def __repr__(self) -> str:
        ss = f", stack_shape={self.stack_shape}" if self.stack_shape else ""
        return (f"TuckerTensorTrain(shape={self.shape}, tucker_ranks={self.tucker_ranks}, "
                f"tt_ranks={self.tt_ranks}{ss})")

    @cached_property
    def d(self) -> int:
        """Number of indices of the tensor. ``d=len(tucker_cores)=len(tt_cores)``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.d)
        3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.d)
        2
        """
        return len(self.tucker_cores)

    @cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """If this object contains multiple stacked T3s with the same structure, this is the shape of the stack.
        If no stacking is used then ``stack_shape=()``.

        - ``tucker_cores[ii].shape  = stack_shape+(ni, Ni)``
        - ``tt_cores[ii].shape      = stack_shape+(ri, ni, r(i+1))``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = [np.zeros((4,14)),np.zeros((5,15)), np.zeros((6,16))]
        >>> tt_cores = [np.zeros((1,4,3)), np.zeros((3,5,2)), np.ones((2,6,1))]
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.stack_shape)
        ()
        >>> tucker_cores = [np.zeros((6, 4,14)),np.zeros((6, 5,15)), np.zeros((6, 6,16))]
        >>> tt_cores = [np.zeros((6, 1,4,3)), np.zeros((6, 3,5,2)), np.ones((6, 2,6,1))]
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.stack_shape)
        (6,)
        >>> tucker_cores = [np.zeros((6,7, 4,14)),np.zeros((6,7, 5,15)), np.zeros((6,7, 6,16))]
        >>> tt_cores = [np.zeros((6,7, 1,4,3)), np.zeros((6,7, 3,5,2)), np.ones((6,7, 2,6,1))]
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.stack_shape)
        (6, 7)
        """
        return self.tucker_cores[0].shape[:-2]

    @cached_property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        """Shape of the represented dense tensor. ``shape=(N0,...,N(d-1))``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.shape)
        (14, 15, 16)
        """
        return tuple([B.shape[-1] for B in self.tucker_cores])

    @cached_property
    def tucker_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(n[0],...,n[d-1])')]:
        """Tucker ranks. ``tucker_ranks=(n0,...,n(d-1))``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.tucker_ranks)
        (4, 5, 6)
        """
        return tuple([B.shape[-2] for B in self.tucker_cores])

    @cached_property
    def tt_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(r[0],...,r[d])')]:
        """TT ranks. ``tt_ranks=(r0,...,rd)``

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.tt_ranks)
        (1, 3, 2, 1)
        """
        rr = tuple([G.shape[-3] for G in self.tt_cores]) + (self.tt_cores[-1].shape[-1],)
        return rr

    @cached_property
    def ranks(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='tucker_ranks', value='(n[0],...,n[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='tt_ranks',     value='(r[0],...,r[d])')],
    ]:
        """Tuple containing Tucker ranks and TT ranks.

        - ``ranks           = (tucker_ranks, tt_ranks)``
        - ``tucker_ranks    = (n0,...,n(d-1))``
        - ``tt_ranks        = (r0,...,rd)``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.ranks)
        ((4, 5, 6), (1, 3, 2, 1))
        """
        return self.tucker_ranks, self.tt_ranks

    @cached_property
    def structure(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',        value='(N[0],...,N[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='tucker_ranks', value='(n[0],...,n[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='tt_ranks',     value='(r[0],...,r[d])')],
        Annotated[Tuple[int, ...], Spec(name='stack_shape',  value='C')],
    ]:
        """Tuple containing tensor shape, Tucker ranks, TT ranks, and stack shape.

        - ``structure = (shape, tucker_ranks, tt_ranks, stack_shape)``
        - ``shape           = (N0,...,N(d-1))``
        - ``tucker_ranks    = (n0,...,n(d-1))``
        - ``tt_ranks        = (r0,...,rd)``
        - ``stack_shape`` (optional, default: ``stack_shape=()``)

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.structure)
        ((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), ())
        """
        return self.shape, self.tucker_ranks, self.tt_ranks, self.stack_shape

    @staticmethod
    def get_core_shapes(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
    ) -> Tuple[
        Annotated[Tuple[Tuple[int, ...], ...], Spec(name='tucker_core_shapes', len='d', elm_value='C+(n[i], N[i])')],
        Annotated[
            Tuple[Tuple[int, ...], ...], Spec(name='tt_core_shapes', len='d', elm_value='C+(r[i], n[i], r[i+1])')
        ],
    ]:
        """Compute the Tucker and TT core shapes for a Tucker tensor train.

        Parameters
        ----------
        shape: Sequence[int]
            Shape of hypothetical TuckerTensorTrain. ``len(shape)=d``.
        tucker_ranks: Sequence[int]
            Tucker ranks of hypothetical TuckerTensorTrain. ``len(tucker_ranks)=d``.
        tt_ranks: Sequence[int]
            TT ranks of hypothetical TuckerTensorTrain. ``len(tt_ranks)=d+1``

        Returns
        -------
        (tucker_core_shapes, t_core_shapes): Tuple[Tuple[int,...], Tuple[int,...]]
            Tucker and TT core shapes for hypothetical TuckerTensorTrain with given shape and ranks.


        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,4,5), stack_shape=(9,))
        >>> print(t3.TuckerTensorTrain.get_core_shapes(x.shape, x.tucker_ranks, x.tt_ranks, stack_shape=x.stack_shape))
        (((9, 4, 14), (9, 5, 15), (9, 6, 16)), ((9, 1, 4, 3), (9, 3, 5, 4), (9, 4, 6, 5)))
        >>> print(x.core_shapes)    # the core_shapes property reports the per-slice shapes (stack stripped)
        (((4, 14), (5, 15), (6, 16)), ((1, 4, 3), (3, 5, 4), (4, 6, 5)))
        """
        match_types(TuckerTensorTrain.get_core_shapes, locals())
        return ragged_operations.t3_core_shapes(
            shape, tucker_ranks, tt_ranks, stack_shape,
        )

    @cached_property
    def core_shapes(self) -> Tuple[
        Annotated[Tuple[Tuple[int, ...], ...], Spec(name='tucker core shapes', len='d', elm_value='(n[i], N[i])')],
        Annotated[
            Tuple[Tuple[int, ...], ...], Spec(name='tt core shapes', len='d', elm_value='(r[i], n[i], r[i+1])')
        ],
    ]:
        """Shapes of the Tucker and TT cores.

        - ``cores_shapes            = (tucker_core_shapes, tt_core_shapes)``.
        - ``len(tucker_core_shapes) = len(tt_core_shapes) = d``
        - ``tucker_core_shapes[ii]  = (ni, Ni)``
        - ``tt_core_shapes[ii]      = (ri, ni, r(i+1))``

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores) # TuckerTensorTrain, cores filled with zeros
        >>> print(x.core_shapes)
        (((4, 14), (5, 15), (6, 16)), ((1, 4, 3), (3, 5, 2), (2, 6, 1)))
        """
        return (
            tuple([B.shape[len(self.stack_shape):] for B in self.tucker_cores]),
            tuple([G.shape[len(self.stack_shape):] for G in self.tt_cores]),
        )

    @cached_property
    def size(self) -> int:
        """Size of the dense tensor represented by this TuckerTensorTrain. ``size=N0*...*N(d-1)``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores) # TuckerTensorTrain, cores filled with zeros
        >>> print(x.size == 14*15*16)
        True
        """
        return math.prod(self.shape)

    @cached_property
    def data_size(self) -> int:
        """Sum of the sizes of all Tucker and TT cores.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> tucker_cores = (np.zeros((4,14)), np.zeros((5,15)), np.zeros((6,16)))
        >>> tt_cores = (np.zeros((1,4,3)), np.zeros((3,5,2)), np.zeros((2,6,1)))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores) # TuckerTensorTrain, cores filled with zeros
        >>> print(x.data_size == 4*14 + 5*15 + 6*16 + 1*4*3 + 3*5*2 + 2*6*1)
        True
        """
        return sum([x.size for x in self.tucker_cores]) + sum([x.size for x in self.tt_cores])

    @staticmethod
    def get_minimal_ranks(
            shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks: Union[
                Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
                Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
            ],
            tt_ranks: Union[
                Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
                Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
            ],
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='stack_left+(r[0],)')]
            ] = 'ones',  # only whether it is None is read
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='stack_right+(r[d],)')]
            ] = 'ones',  # only whether it is None is read
    ) -> Tuple[
        Union[
            Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],  # the minimal Tucker ranks, in the form of tucker_ranks
        Union[
            Annotated[Tuple[int, ...], Spec(name='tt ranks', value='(q[0],...,q[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],  # the minimal TT ranks, in the form of tt_ranks
    ]:
        '''Find minimal ranks for a hypothetical TuckerTensorTrain with given shape and ranks.

        Minimal ranks satisfy:
            - Left TT core unfoldings are full rank: ``r(i+1) <= (ri*ni)``
            - Right TT core unfoldings are full rank: ``ri <= (ni*r(i+1))``
            - Up TT core matricizations are full rank: ``ni <= (ri*r(i+1))``
            - Tucker ranks do not exceed shape: ``ni <= Ni``

        In this function, minimal ranks are defined with respect to a
        generic Tucker tensor train of the given form based on its structure.
        We do not account for possible additional rank deficiency due to
        the numerical values within the cores.

        Minimal ranks always exist and are unique.
            - Minimal TT ranks are equal to the ranks of ``(N0*...*N(i-1)) x (Ni*...*N(d-1))`` matrix unfoldings.
            - Minimal Tucker ranks are equal to the ranks of ``Ni x (N0*...*N(i-1)*N(i+1)*...*N(d-1))`` matricizations.

        With ``sharing`` (one hashable group label per mode), minimality is with respect to Tucker
        factors tied within each group: reductions apply group-wide, and the per-mode Tucker ceiling
        ``ni <= min(Ni, ri*r(i+1))`` is replaced by the group ceiling
        ``n_g <= min(N_g, sum_{i in g} min(N_g, ri*r(i+1)))``. Per-mode ceilings ADD across a group
        (a shared basis column is useless only if it is useless for every mode of the group), so a
        shared rank may exceed ``ri*r(i+1)`` at individual modes. See
        :py:func:`~t3toolbox.backend.algebra.ranks.compute_minimal_ranks`.

        A closed boundary leg (the default) has minimal size 1. An open one (``None``, :doc:`/boundary_legs`)
        is a leg of the tensor: it keeps its size and bounds the bonds next to it. Only whether the
        argument is ``None`` is read. The methods :py:meth:`minimal_ranks` and
        :py:meth:`has_minimal_ranks` take the same arguments for this tensor's own ranks.

        Examples
        --------
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> print(t3.TuckerTensorTrain.get_minimal_ranks((10,11,12,13), (14,15,16,17), (98,99,100,101,102)))
        ((10, 11, 12, 13), (1, 10, 100, 13, 1))
        >>> print(t3.TuckerTensorTrain.get_minimal_ranks((10,11,12,13), (14,15,16,17), (98,99,100,101,102),
        ...                                              left_boundary=None))   # the left leg open
        ((10, 11, 12, 13), (98, 99, 100, 13, 1))

        The group ceiling can keep a shared rank the per-mode reduction would clip (and, by clipping
        one mode of the group but not another, untie):

        >>> print(t3.TuckerTensorTrain.get_minimal_ranks((6, 6, 4), (4, 4, 3), (1, 2, 2, 1)))
        ((2, 4, 2), (1, 2, 2, 1))
        >>> print(t3.TuckerTensorTrain.get_minimal_ranks((6, 6, 4), (4, 4, 3), (1, 2, 2, 1), sharing=(0, 0, 1)))
        ((4, 4, 2), (1, 2, 2, 1))
        '''
        match_types(TuckerTensorTrain.get_minimal_ranks, locals())
        sharing = None if sharing is None else tuple(sharing)
        return ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks, sharing=sharing,
                                           left_boundary=left_boundary, right_boundary=right_boundary)

    def minimal_ranks(
            self,
            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
            ] = 'ones',  # only whether it is None is read
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
            ] = 'ones',  # only whether it is None is read
    ) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='tt ranks',     value='(q[0],...,q[d])')],
    ]:
        """Ranks of the smallest possible TuckerTensorTrain that could represent 
        the same dense tensor as this TuckerTensorTrain. 
        TuckerTensorTrains ranks may be made minimal using T3-SVD.

        The boundary arguments say which legs are open, as in :py:meth:`get_minimal_ranks`: only whether an argument
        is ``None`` is read (:doc:`/boundary_legs`).

        - ``minimal_ranks = (minimal_tucker_ranks, minimal_tt_ranks)``
        - ``len(minimal_tucker_ranks) = d``
        - ``len(minimal_tt_ranks) = d+1``

        Examples
        --------

        A Tucker rank is not minimal:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,99,6,7), (1,4,9,7,1))
        >>> print(x.ranks)
        ((4, 99, 6, 7), (1, 4, 9, 7, 1))
        >>> print(x.minimal_ranks())
        ((4, 14, 6, 7), (1, 4, 9, 7, 1))

        A TT-rank is not minimal:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (1,4,99,7,1))
        >>> print(x.ranks)
        ((4, 5, 6, 7), (1, 4, 99, 7, 1))
        >>> print(x.minimal_ranks())
        ((4, 5, 6, 7), (1, 4, 20, 7, 1))
        """
        match_types(TuckerTensorTrain.minimal_ranks, locals())
        minimal_tucker_ranks, minimal_tt_ranks = TuckerTensorTrain.get_minimal_ranks(
            self.shape, self.tucker_ranks, self.tt_ranks,
            left_boundary=left_boundary, right_boundary=right_boundary,
        )
        return minimal_tucker_ranks, minimal_tt_ranks

    def oversampled_ranks(
            self,
            p:        int,                                                  # the rank increment, p >= 0
            sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
            ] = 'ones',  # only whether it is None is read
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
            ] = 'ones',  # only whether it is None is read
    ) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='tt ranks',     value='(q[0],...,q[d])')],
    ]:
        """This point's ranks plus ``p`` on every Tucker rank and interior bond, made structurally minimal and never
        below the current ones: the working ranks of an oversampled alignment (``fv_aligned_augmented_frame``'s
        ``oversampling``). An open boundary leg (``None``) keeps its size; see
        :py:func:`~t3toolbox.backend.algebra.ranks.oversampled_ranks` and :doc:`/boundary_legs`.

        Examples
        --------
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> t3.TuckerTensorTrain.zeros((4, 6, 5), (2, 3, 2), (1, 2, 2, 1)).oversampled_ranks(2)
        ((4, 5, 4), (1, 4, 4, 1))
        """
        match_types(TuckerTensorTrain.oversampled_ranks, locals())
        sharing = None if sharing is None else tuple(sharing)
        return ranks.oversampled_ranks(self.shape, self.tucker_ranks, self.tt_ranks, p, sharing,
                                       left_boundary=left_boundary, right_boundary=right_boundary)

    def has_minimal_ranks(
            self,
            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
            ] = 'ones',  # only whether it is None is read
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
            ] = 'ones',  # only whether it is None is read
    ) -> bool:
        """True if this Tucker tensor train's ranks are minimal, False otherwise. The boundary arguments are those of
        :py:meth:`minimal_ranks`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,99,6,7), (1,4,9,7,1))
        >>> print(x.has_minimal_ranks()) # Tucker rank too big
        False
        >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (1,99,9,7,1))
        >>> print(x.has_minimal_ranks()) # TT rank too big
        False
        >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (1,4,9,7,1))
        >>> print(x.has_minimal_ranks())
        True

        Make ranks minimal with t3svd:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((13,14,15,16), (4,5,6,7), (1,99,9,7,1))
        >>> print(x.has_minimal_ranks())
        False
        >>> print(x.minimal_ranks())
        ((4, 5, 6, 7), (1, 4, 9, 7, 1))
        >>> x2 = x.t3svd()[0]
        >>> print(x2.has_minimal_ranks())
        True
        """
        match_types(TuckerTensorTrain.has_minimal_ranks, locals())
        return (self.tucker_ranks, self.tt_ranks) == self.minimal_ranks(left_boundary, right_boundary)

    def has_numerically_minimal_ranks(
            self,
            rtol: Optional[float] = None,

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Annotated[Union[bool, NDArray], Spec(tags='HOST bool', shape='C')]:
        """True if the ranks are **numerically** minimal: no stored rank is numerically redundant.

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Distinct from :py:meth:`has_minimal_ranks`, which is **structural** (ranks equal the structural
        minimum). A tensor can be structurally minimal yet have a near-zero singular value at some rank
        boundary (numerically redundant); this catches that. Algorithm: the cheap **structural** check
        first (structural redundancy implies numerical redundancy), then -- only if structurally minimal
        -- an :py:meth:`t3svd` at relative tolerance ``rtol`` and a comparison of the truncated ranks to
        the stored ranks. The ``t3svd`` makes this O(tensor) -- a diagnostic, not a hot-path check.

        For an **orthonormal frame** prefer :py:meth:`T3Frame.has_numerically_minimal_ranks`, which needs
        no SVD (orthonormal cores are full-rank, so structurally-minimal => numerically-minimal).

        The boundary arguments say which legs are open, as in :py:meth:`get_minimal_ranks` and
        :py:meth:`t3svd`; a closed leg must have size 1 to be minimal (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1))
        >>> print(x.has_minimal_ranks(), x.has_numerically_minimal_ranks())   # full-rank random tensor
        True True
        >>> xbig = x.resize((6, 7, 5), (3, 2, 2), (1, 2, 2, 1))  # tucker_0 padded -> a redundant rank
        >>> print(xbig.has_minimal_ranks(), xbig.has_numerically_minimal_ranks())
        False False
        """
        match_types(TuckerTensorTrain.has_numerically_minimal_ranks, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data)
        boundaries = dict(left_boundary=left_boundary, right_boundary=right_boundary)
        if self.ranks != self.get_minimal_ranks(self.shape, self.tucker_ranks, self.tt_ranks, **boundaries):
            return np.zeros(self.stack_shape, dtype=bool)[()]     # structural redundancy => numerical redundancy
        if self.stack_shape:                             # per element: t3svd(rtol=) needs an unstacked train
            out = np.empty(self.stack_shape, dtype=bool)
            for idx in np.ndindex(*self.stack_shape):
                elem = TuckerTensorTrain(tuple(B[idx] for B in self.tucker_cores), tuple(G[idx] for G in self.tt_cores))
                elem_boundaries = {k: (v[idx] if common.is_ndarray(v) and v.ndim > 1 else v)
                                   for k, v in boundaries.items()}
                out[idx] = elem.has_numerically_minimal_ranks(rtol, **elem_boundaries)
            return out
        truncated = self.t3svd(rtol=rtol, **boundaries)[0]
        return (self.tucker_ranks, self.tt_ranks) == (truncated.tucker_ranks, truncated.tt_ranks)

    def is_left_orthogonal(self, atol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if this T3 is in **left-orthogonal form**: every Tucker core
        down-orthogonal and every TT core except the last left-orthogonal (the last TT core is the center
        remainder).

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Non-enforcing convenience checker (max-abs deviation from the identities ``<= atol``; see
        :py:func:`~t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual`). A
        :py:meth:`t3svd` result is left-orthogonal, as is the result of
        ``rank_adjustment_sweep('left_to_right')``. **Per-stack-element bool array** (scalar when
        unstacked); reduce with ``.all()`` for a single verdict.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 7, 8), (5, 6, 7), (1, 4, 3, 1))
        >>> print(x.is_left_orthogonal())     # a random T3 is not in any orthogonal form
        False
        >>> x2, _, _ = x.t3svd()              # a t3svd result is left-orthogonal
        >>> print(x2.is_left_orthogonal())
        True
        >>> print(x2.is_right_orthogonal())   # ...but not right-orthogonal
        False

        Stacked: a per-element bool array. Stack a left-orthogonal element with a non-orthogonal one:

        >>> m = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))  # minimal -> t3svd keeps ranks
        >>> stacked = t3.TuckerTensorTrain.stack([m.t3svd()[0], m])
        >>> print(stacked.is_left_orthogonal().shape, stacked.is_left_orthogonal())
        (2,) [ True False]
        """
        if atol is None:
            atol = safety.comparison_rtol(self.data)
        return ragged_orthogonalization.t3_orthogonality_residual(self.data, 'left') <= atol

    def is_right_orthogonal(self, atol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if this T3 is in **right-orthogonal form**: every Tucker core
        down-orthogonal and every TT core except the first right-orthogonal (the first TT core is the
        center remainder).

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Non-enforcing convenience checker (see :py:meth:`is_left_orthogonal`). The result of
        ``rank_adjustment_sweep('right_to_left')`` is right-orthogonal when its input's Tucker cores were
        orthonormal (any ``t3svd`` result); on a generic input only the TT cores are. This is the form
        ``t3svd(..., assume_orthogonal=True)`` needs. **Per-stack-element bool array** (scalar when unstacked);
        reduce with ``.all()``.
        """
        if atol is None:
            atol = safety.comparison_rtol(self.data)
        return ragged_orthogonalization.t3_orthogonality_residual(self.data, 'right') <= atol

    def has_shared_tucker_factors(
            self,
            sharing:  Annotated[Sequence, Spec(len='d')],  # one hashable group label per mode
            rtol:     Optional[float] = None,                        # relative tolerance on the factor deviation
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if the Tucker factors are tied within every sharing group.

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Non-enforcing convenience checker (relative factor deviation ``<= rtol``; see
        :py:func:`~t3toolbox.backend.algebra.sharing.tucker_sharing_residual`). Structural problems -- wrong
        ``sharing`` length, unequal mode sizes or Tucker ranks within a group -- raise
        unconditionally. **Per-stack-element bool array** (scalar when unstacked); reduce with
        ``.all()`` for a single verdict. A tied T3 is what :py:meth:`share` returns and what the
        shared geometries (``shared(MANIFOLD, sharing)``, ``shared(COREWISE, sharing)``) preserve along an optimization.
        Note sharing ties the **factors** within groups -- it is not tensor symmetry.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> print(bool(x.has_shared_tucker_factors((0, 0, 1))))   # a random T3 is not tied
        False
        >>> x_shared = x.share((0, 0, 1))
        >>> print(bool(x_shared.has_shared_tucker_factors((0, 0, 1))))
        True
        """
        match_types(TuckerTensorTrain.has_shared_tucker_factors, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data)
        sharing = tuple(sharing)
        return backend_sharing.tucker_factors_shared(self.tucker_cores, sharing, rtol=rtol)

    def validate(self) -> None:
        """Check that the cores fit together: one Tucker core and one TT core per mode, at least one mode, each
        Tucker rank shared by its two cores, each TT rank by its two neighbouring cores, and one stack on every core.
        A misfit raises ``ValueError`` (``TypeError`` for a wrong container) naming the cores.
        """
        tucker_pattern, tt_pattern = class_pattern(TuckerTensorTrain).body.patterns
        s = match_types('TuckerTensorTrain', tucker_cores=(self.tucker_cores, tucker_pattern),
                        tt_cores=(self.tt_cores, tt_pattern))
        if s['d'] < 1:
            raise ValueError('TuckerTensorTrain: tucker_cores and tt_cores are empty; a Tucker tensor train has at '
                             'least one mode.')

    def __post_init__(self) -> None:
        self.validate()

    ############################################
    ##########    Basic operations    ##########
    ############################################

    def to_dense(
            self,
            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]')]:
        """The dense tensor of this Tucker tensor train.

        Each boundary leg is closed with ones (the default), closed with a given vector, or left open
        (``None``); an open leg is an axis of the result, the left leg before the modes and the right leg
        after. See :doc:`/boundary_legs`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tucker_cores = (randn(4,14),randn(5,15),randn(6,16))
        >>> tt_cores = (randn(2,4,3), randn(3,5,2), randn(2,6,5))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> x_dense = x.to_dense() # Convert TuckerTensorTrain to dense tensor
        >>> ((B0,B1,B2), (G0,G1,G2)) = tucker_cores, tt_cores
        >>> x_dense2 = np.einsum('xi,yj,zk,axb,byc,czd->ijk', B0, B1, B2, G0, G1, G2)
        >>> print(np.allclose(x_dense, x_dense2))
        True

        Boundary legs left open, or closed with a given vector:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tucker_cores = (randn(4,14),randn(5,15),randn(6,16))
        >>> tt_cores = (randn(2,4,3), randn(3,5,2), randn(2,6,3))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> x_open = x.to_dense(left_boundary=None, right_boundary=None)
        >>> print(x_open.shape)                      # the legs r0=2 and rd=3 are axes
        (2, 14, 15, 16, 3)
        >>> ((B0,B1,B2), (G0,G1,G2)) = tucker_cores, tt_cores
        >>> print(np.allclose(x_open, np.einsum('xi,yj,zk,axb,byc,czd->aijkd', B0, B1, B2, G0, G1, G2)))
        True
        >>> a = randn(2)
        >>> x_a = x.to_dense(left_boundary=a, right_boundary=None)
        >>> print(x_a.shape, np.allclose(x_a, np.einsum('a,aijkd->ijkd', a, x_open)))
        (14, 15, 16, 3) True

        Example with stacking

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tucker_cores = (randn(2,3, 4,10), randn(2,3, 5,11), randn(2,3, 6,12))
        >>> tt_cores = (randn(2,3, 2,4,3), randn(2,3, 3,5,2), randn(2,3, 2,6,5))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> x_dense = x.to_dense() # Convert TuckerTensorTrain to dense tensor
        >>> print(x_dense.shape)                    # leading (2,3) is the stack_shape
        (2, 3, 10, 11, 12)
        >>> ((B0,B1,B2), (G0,G1,G2)) = tucker_cores, tt_cores
        >>> x_dense2 = np.einsum('uvxi,uvyj,uvzk,uvaxb,uvbyc,uvczd->uvijk', B0, B1, B2, G0, G1, G2)
        >>> print(np.allclose(x_dense, x_dense2))
        True
        """
        match_types(TuckerTensorTrain.to_dense, locals())
        return t3_conversions.t3_to_dense(self.data, left_boundary, right_boundary)

    def segment(
            self,
            start:  int,  # requires stop > start
            stop:   int,  # requires stop > start
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='minimal ranks if self, orthogonal(tt[0]) if self'),
        Spec(name='tucker_cores', len='e', elm_shape='C+(m[i], M[i])'),
        Spec(name='tt_cores',     len='e', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # e = stop - start; M[i] = N[start+i], m[i] = n[start+i], q[i] = r[start+i]; left-orthogonal if self is
        """Extract contiguous segment of this TuckerTensorTrain. Segments must have length at least one.

        Parameters
        ----------
        start: int
            Starting index for segment, as in a Python slice: a negative one counts from the end.
        stop: int
            Stopping index for segment, as in a Python slice: a negative one counts from the end, and one past ``d``
            means ``d``.

        Returns
        -------
        TuckerTensorTrain
            Segment of this TuckerTensorTrain, with ``shape=(N(start), ..., N(stop-1))``.

        Raises
        ------
        ValueError
            If ``start`` and ``stop`` select no mode.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.concatenate`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> randn = np.random.randn
        >>> tucker_cores = (randn(4,14), randn(5,15), randn(6,16), randn(7,17))
        >>> tt_cores = (randn(2,4,3), randn(3,5,2), randn(2,6,2), randn(2,7,4))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> x01 = x.segment(1,3)
        >>> print(x01.core_shapes)
        (((5, 15), (6, 16)), ((3, 5, 2), (2, 6, 2)))
        """
        return TuckerTensorTrain(*ragged_operations.t3_segment(self.data, start, stop))

    @staticmethod
    def concatenate(
            xx: Sequence['TuckerTensorTrain'],
    ) -> 'TuckerTensorTrain':
        """Concatenates TuckerTensorTrain segments.

        Parameters
        ----------
        xx: Sequence[TuckerTensorTrain]
            TuckerTensorTrain segments to be concatenated

        Returns
        -------
        TuckerTensorTrain
            Concatenated TuckerTensorTrain.

        Raises
        ------
        ValueError
            If segments have incompatible leading and trailing TT ranks.
            I.e., if ``x[ii].tt_ranks[-1] != x[ii+1].tt_ranks[0]``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.segment`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tk = (randn(4,14), randn(5,15), randn(6,16), randn(7,17), randn(8,18), randn(9,19))
        >>> tt = (randn(2,4,3), randn(3,5,2), randn(2,6,2), randn(2,7,3), (randn(3,8,4)), (randn(4,9,1)))
        >>> x = t3.TuckerTensorTrain(tk[:3], tt[:3])
        >>> y = t3.TuckerTensorTrain(tk[3:4], tt[3:4])
        >>> z = t3.TuckerTensorTrain(tk[4:], tt[4:])
        >>> xyz = t3.TuckerTensorTrain.concatenate([x, y, z])
        >>> xyz2 = t3.TuckerTensorTrain(tk, tt)              # the same train, built in one piece
        >>> print(np.allclose(xyz.to_dense(), xyz2.to_dense()))
        True
        """
        return TuckerTensorTrain(*ragged_operations.t3_concatenate([x.data for x in xx]))

    def squash_tails(
            self,
            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')
    ]:  # q[i] = r[i], but q[0] = 1 at a closed left end and q[d] = 1 at a closed right end
        """Contract the boundary vectors into the end TT cores, so that each closed end has size 1.

        ``G0 <- sum_a b_L[a] G0[a,:,:]`` and ``G(d-1) <- sum_b G(d-1)[:,:,b] b_R[b]``; an end given ``None`` is
        left as it is. The result closed with ones is this train closed with the given vectors: for closing
        vectors ``a`` and ``b``, ``x.squash_tails(a, b).to_dense() == x.to_dense(a, b)``. See :doc:`/boundary_legs`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tucker_cores = (randn(2,3, 4,10), randn(2,3, 5,11), randn(2,3, 6,12))
        >>> tt_cores = (randn(2,3, 2,4,3), randn(2,3, 3,5,2), randn(2,3, 2,6,5))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.tt_ranks)
        (2, 3, 2, 5)
        >>> x2 = x.squash_tails()
        >>> print(x2.tt_ranks)                  # leading/trailing bonds forced to 1
        (1, 3, 2, 1)
        >>> print(np.allclose(x.to_dense(), x2.to_dense()))   # same dense tensor
        True

        With a closing vector on the left and the right leg left open:

        >>> a = randn(2,3, 2)                   # one vector per stack element: stack_shape + (r0,)
        >>> x3 = x.squash_tails(left_boundary=a, right_boundary=None)
        >>> print(x3.tt_ranks)
        (1, 3, 2, 5)
        >>> print(np.allclose(x3.to_dense(right_boundary=None), x.to_dense(left_boundary=a, right_boundary=None)))
        True
        """
        match_types(TuckerTensorTrain.squash_tails, locals())
        return TuckerTensorTrain(*ragged_operations.t3_squash_tails(self.data, left_boundary, right_boundary))

    def reverse(
            self,
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='minimal ranks if self, squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], M[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # M[i] = N[d-1-i], m[i] = n[d-1-i], q[i] = r[d-i]
        """Reverse Tucker tensor train.

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train with index order reversed.
            ``shape=(N(d-1), ..., N0)``,
            ``tucker_ranks=(n(d-1),...,n0)``,
            ``tt_ranks=(rd,r(d-1),...,r1,r0)``: the boundary legs swap.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tucker_cores = (randn(2,3, 4,10), randn(2,3, 5,11), randn(2,3, 6,12))
        >>> tt_cores = (randn(2,3, 1,4,2), randn(2,3, 2,5,3), randn(2,3, 3,6,4))
        >>> x = t3.TuckerTensorTrain(tucker_cores, tt_cores)
        >>> print(x.structure)
        ((10, 11, 12), (4, 5, 6), (1, 2, 3, 4), (2, 3))
        >>> reversed_x = x.reverse()
        >>> print(reversed_x.structure)             # shape, Tucker and TT ranks all reversed
        ((12, 11, 10), (6, 5, 4), (4, 3, 2, 1), (2, 3))
        >>> x_dense = x.to_dense()
        >>> reversed_x_dense = reversed_x.to_dense()
        >>> x_dense2 = reversed_x_dense.transpose([0,1, 4,3,2])   # un-reverse the free axes
        >>> print(np.allclose(x_dense, x_dense2))
        True
        """
        reversed_tucker_cores = tuple([B.copy() for B in self.tucker_cores[::-1]])
        reversed_tt_cores = tt_operations.tt_reverse(self.tt_cores)
        return TuckerTensorTrain(reversed_tucker_cores, reversed_tt_cores)

    def unscale_modes(
            self,
            scales: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='(N[i],)')],  # from <kind>_rescale_modes
    ) -> Annotated[
        'TuckerTensorTrain', Spec(properties='minimal ranks if self, squashed if self')
    ]:  # column j of Tucker core i times scales[i][j]
        """This tensor, fitted in rescaled mode coordinates, as a function of the original mode coordinates.

        The inverse of :py:func:`t3toolbox.fitting.probe_rescale_modes` (or
        :py:func:`t3toolbox.fitting.apply_rescale_modes`) on the fitted tensor. If the sample
        of a fit had coordinate ``j`` of mode ``i`` multiplied by ``scales[i][j]``, the fitted tensor lives in
        the rescaled mode coordinates. This returns the tensor that gives the same values at the original inputs:
        entry ``(j_0, ..., j_(d-1))`` is multiplied by ``scales[0][j_0] * ... * scales[d-1][j_(d-1)]``. Only the
        Tucker cores change, and the ranks stay. It calls
        :py:func:`t3toolbox.backend.sampling.data_preparation.t3_unscale_modes`.

        Parameters
        ----------
        scales: Sequence[NDArray]
            The scales that were given to ``<kind>_rescale_modes``: one per mode coordinate, ``len=d``,
            ``elm_shape=(Ni,)``.

        Returns
        -------
        TuckerTensorTrain
            The same tensor in the original mode coordinates.

        Raises
        ------
        TypeError
            If ``scales`` is not a tuple or a list (a ``PackedVectors``: its ``.unpack()``).
        ValueError
            If ``scales`` is not one vector of length ``Ni`` per mode.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.fitting as fitting
        >>> np.random.seed(0)
        >>> x_true = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ww = [np.random.randn(7, N) for N in x_true.shape]              # inputs in the original mode coordinates
        >>> y = x_true.apply(ww)
        >>> scales = [10.0 ** np.random.randn(N) for N in x_true.shape]     # one scale per mode coordinate
        >>> ww_rescaled, y_rescaled = fitting.apply_rescale_modes((), ww, y, scales)

        A tensor that fits the rescaled sample (here it is written down, where a fit would find it):

        >>> x_fitted = t3.TuckerTensorTrain(tuple(B / s for B, s in zip(x_true.tucker_cores, scales)), x_true.tt_cores)
        >>> print(np.allclose(x_fitted.apply(ww_rescaled), y_rescaled))
        True

        Back in the original mode coordinates it is the tensor that was sampled:

        >>> x = x_fitted.unscale_modes(scales)
        >>> print(np.allclose(x.apply(ww), y), x.structure == x_true.structure)
        True True
        >>> print(np.allclose(x.to_dense(), x_true.to_dense()))
        True
        """
        return TuckerTensorTrain(*data_preparation.t3_unscale_modes(self.data, scales))

    def resize(
            self: Annotated['TuckerTensorTrain', Spec(properties='tied if sharing')],
            new_shape:         Annotated[Sequence[int], Spec(value='(new_N[0],...,new_N[d-1])')],
            new_tucker_ranks:  Annotated[Sequence[int], Spec(value='(new_n[0],...,new_n[d-1])')],
            new_tt_ranks:      Annotated[Sequence[int], Spec(value='(new_r[0],...,new_r[d])')],
            sharing:           Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='tied if sharing'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(new_n[i], new_N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(new_r[i], new_n[i], new_r[i+1])')
    ]:
        '''Change shape and ranks by resizing cores. Makes cores bigger via zero padding. Makes cores smaller via truncation.

        With ``sharing``, the resized group factors stay SHARED -- one array assigned to every group
        mode (the input's factors must already be tied; safe mode checks). This is the zero-padded
        warm start of shared rank continuation: pad the group factor once, same array at every mode.

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train with cores resized so that
            ``shape=new_shape``,
            ``tucker_ranks=new_tucker_ranks``,
            ``tt_ranks=new_tt_ranks``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,6,5), (1,3,2,1))
        >>> padded_x = x.resize((17,18,17), (8,8,8), (1,5,6,1))
        >>> print(padded_x.structure)
        ((17, 18, 17), (8, 8, 8), (1, 5, 6, 1), ())

        Example where first and last ranks are nonzero:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,6,5), (3,3,2,4))
        >>> padded_x = x.resize((17,18,17), (8,8,8), (5,5,6,7))
        >>> print(padded_x.structure)
        ((17, 18, 17), (8, 8, 8), (5, 5, 6, 7), ())

        Shared factors: a plain resize pads each mode separately (tied VALUES, separate arrays);
        ``sharing=`` keeps the group factor one object -- and the represented tensor unchanged:

        >>> np.random.seed(0)
        >>> xs = t3.TuckerTensorTrain.randn((5, 5, 4), (2, 2, 2), (1, 2, 2, 1)).share((0, 0, 1),
        ...                                                                           max_tucker_ranks=2)
        >>> xp = xs.resize(xs.shape, (3, 3, 2), (1, 2, 2, 1), sharing=(0, 0, 1))
        >>> print(xp.tucker_cores[0] is xp.tucker_cores[1],
        ...       bool(np.allclose(xp.to_dense(), xs.to_dense())))
        True True
        '''
        match_types(TuckerTensorTrain.resize, locals())
        sharing = None if sharing is None else tuple(sharing)
        tucker_cores, tt_cores = self.data

        safety.check_numerical_properties(TuckerTensorTrain.resize, locals())

        new_tucker_cores = ragged_operations.tucker_change_core_shapes(tucker_cores, new_shape, new_tucker_ranks)
        new_tt_cores = tt_operations.tt_change_core_shapes(tt_cores, new_tucker_ranks, new_tt_ranks)

        if sharing is not None:
            # exact on tied input (drift-form mean returns the reference bitwise); ONE array per group
            new_tucker_cores = backend_sharing.tucker_tie_factors(new_tucker_cores, sharing)

        return TuckerTensorTrain(tuple(new_tucker_cores), tuple(new_tt_cores))

    def to_jax(self) -> 'TuckerTensorTrain':
        """Convert core arrays defining TuckerTensorTrain to Jax arrays.

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train where ``tucker_cores`` and ``tt_cores`` are jax arrays.

        See Also:
        ---------
        :py:meth:`.TuckerTensorTrain.to_numpy`
        """
        return TuckerTensorTrain(
            tuple(common.to_jax(B) for B in self.tucker_cores),
            tuple(common.to_jax(G) for G in self.tt_cores)
        )

    def to_numpy(self) -> 'TuckerTensorTrain':
        """Convert arrays defining TuckerTensorTrain into Numpy arrays.

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train where ``tucker_cores`` and ``tt_cores`` are numpy arrays.

        See Also:
        ---------
        :py:meth:`.TuckerTensorTrain.to_jax`
        """
        return TuckerTensorTrain(
            tuple(common.to_numpy(B) for B in self.tucker_cores),
            tuple(common.to_numpy(G) for G in self.tt_cores)
        )

    @cached_property
    def contains_jax(self) -> bool:
        """True if any Tucker or TT cores are jax arrays, False if all Tucker and TT cores are numpy arrays.

        See Also:
        ---------
        :py:meth:`.TuckerTensorTrain.to_jax`
        :py:meth:`.TuckerTensorTrain.to_numpy`
        """
        return common.tree_contains_jax(self.data)

    def copy(self) -> 'TuckerTensorTrain':
        """Copy TuckerTensorTrain.

        Returns
        -------
        TuckerTensorTrain
            Deep copy.
        """
        return TuckerTensorTrain(
            tuple(B.copy() for B in self.tucker_cores),
            tuple(G.copy() for G in self.tt_cores)
        )

    ####################################################
    ##########    Vectorization / stacking    ##########
    ####################################################

    def unstack(self): # returns an array-like structure of nested tuples containing TuckerTensorTrains
        """If this object contains multiple stacked T3s, this unstacks them
        into an array-like tree of nested tuples with the same "tree shape" as self.stack_shape.

        Returns
        -------
        Array-like tree of nested tuples with TuckerTensorTrain leafs
            Unstacked TuckerTensorTrain.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.stack`
        :py:attr:`.TuckerTensorTrain.stack_shape`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1), stack_shape=(3,5))
        >>> unstacked_x = x.unstack()
        >>> print([len(s) for s in unstacked_x])    # nested tuples mirror stack_shape=(3,5)
        [5, 5, 5]
        >>> tucker13 = tuple([B[1,3] for B in x.tucker_cores])   # build slice (1,3) by hand
        >>> tt13 = tuple([G[1,3] for G in x.tt_cores])
        >>> x13 = t3.TuckerTensorTrain(tucker13, tt13)
        >>> print(bool((x13 - unstacked_x[1][3]).norm() < 1e-11))   # matches unstacked leaf [1][3]
        True
        """
        def _dfs(xx):
            if common.is_ndarray(xx[0][0]):
                return TuckerTensorTrain(*xx)
            return tuple([_dfs(x) for x in xx])

        return _dfs(ragged_operations.t3_unstack(self.data))

    @staticmethod
    def stack(
            xx,  # array-like structure of nested tuples containing TuckerTensorTrains
    ) -> 'TuckerTensorTrain':  # the T3s stacked, the tree's levels before their own stack
        """Stacks an array-like tree of TuckerTensorTrains into one stacked TuckerTensorTrain.

        Parameters
        ----------
        xx: Array-like tree of nested tuples with TuckerTensorTrain leafs
            TuckerTensorTrains to be stacked. All TuckerTensorTrains must have the same shape and ranks.

        Returns
        -------
        TuckerTensorTrain
            Stacked TuckerTensorTrain.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.unstack`
        :py:attr:`.TuckerTensorTrain.stack_shape`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.backend.base.corewise as cw
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,6,2), (1,4,2,1), stack_shape=(3,5))
        >>> xx = x.unstack()
        >>> print(len(xx))
        3
        >>> print(len(xx[0]))
        5
        >>> x2 = t3.TuckerTensorTrain.stack(xx)
        >>> print(cw.corewise_norm(cw.corewise_sub(x.data, x2.data)))
        0.0
        """
        leaves = []                                     # (how the user writes it, the T3), in order

        def _data(xs, path):
            if isinstance(xs, TuckerTensorTrain):
                leaves.append((path, xs))
                return xs.data
            return tuple([_data(x, '%s[%d]' % (path, k)) for k, x in enumerate(xs)])
        xx_data = _data(xx, 'xx')
        match_types('TuckerTensorTrain.stack', **{path: (x.data, class_pattern(TuckerTensorTrain)) for path, x in leaves})

        stacked_tucker_cores, stacked_tt_cores = ragged_operations.t3_stack(xx_data)
        return TuckerTensorTrain(stacked_tucker_cores, stacked_tt_cores)

    ############################################################################
    ##########    Constructing specific types of TuckerTensorTrain    ##########
    ############################################################################

    @staticmethod
    def zeros(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Optional[Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')]] = None,  # None: all ones
            tt_ranks:      Optional[Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')]] = None,    # None: all ones
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:       bool = False,
    ) -> 'TuckerTensorTrain':
        """Construct a Tucker tensor train of zeros.

        Parameters
        ----------
        shape: Sequence[int]
            Shape of the TuckerTensorTrain. ``len(shape)=d``.
        tucker_ranks: Sequence[int], optional
            Tucker ranks. ``len(tucker_ranks)=d``. Default (``tucker_ranks=None``): all Tucker ranks equal 1 .
        tt_ranks: Sequence[int], optional
            TT ranks. ``len(tt_ranks)=d+1``. Default (``tt_ranks=None``): all TT ranks equal 1.
        stack_shape: Sequence[int], optional
            Stack shape. Default (``stack_shape=()``): No stacking.
        use_jax: bool, optional
            Cores are jax arrays if True, and numpy arrays if False. (default: ``use_jax=False``)

        Returns
        -------
        TuckerTensorTrain
            Zero TuckerTensorTrain with the desired shape and ranks.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.ones`
        :py:meth:`.TuckerTensorTrain.randn`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> shape = (14, 15, 16)
        >>> tucker_ranks = (4, 5, 6)
        >>> tt_ranks = (1, 3, 2, 1)
        >>> stack_shape = (2,3)
        >>> z = t3.TuckerTensorTrain.zeros(shape, tucker_ranks, tt_ranks, stack_shape)
        >>> print(np.linalg.norm(z.to_dense()))
        0.0
        """
        s = match_types(TuckerTensorTrain.zeros, locals())
        d = s['d']
        tucker_ranks = (1,)*d if tucker_ranks is None else tucker_ranks
        tt_ranks = (1,)*(d+1) if tt_ranks is None else tt_ranks

        return TuckerTensorTrain(*t3_constructors.t3_zeros(
            shape, tucker_ranks, tt_ranks, stack_shape, use_jax=use_jax,
        ))

    @staticmethod
    def ones(
            shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:      bool = False,
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='minimal ranks, squashed'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(1, N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(1, 1, 1)')
    ]:
        """Construct TuckerTensorTrain representation of dense tensor filled with ones.
        Has Tucker and TT ranks equal to 1.

        Parameters
        ----------
        shape: Sequence[int]
            Shape of the TuckerTensorTrain. ``len(shape)=d``.
        stack_shape: Sequence[int], optional
            Stack shape. Default (``stack_shape=()``): No stacking.
        use_jax: bool, optional
            Cores are jax arrays if True, and numpy arrays if False. (default: ``use_jax=False``)

        Returns
        -------
        TuckerTensorTrain
            Ones TuckerTensorTrain with the desired shape. ``tucker_ranks=(1,...,1)`` and ``tt_ranks=(1,...,1)``

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.zeros`
        :py:meth:`.TuckerTensorTrain.randn`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> shape = (14, 15, 16)
        >>> stack_shape = (2,3)
        >>> x = t3.TuckerTensorTrain.ones(shape, stack_shape=stack_shape)
        >>> print(np.linalg.norm(x.to_dense() - np.ones(stack_shape+shape)))
        0.0
        >>> print(x.tucker_ranks)
        (1, 1, 1)
        >>> print(x.tt_ranks)
        (1, 1, 1, 1)
        """
        match_types(TuckerTensorTrain.ones, locals())
        return TuckerTensorTrain(*t3_constructors.t3_ones(
            shape, stack_shape, use_jax=use_jax,
        ))

    @staticmethod
    def randn(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:       bool = False,
    ) -> 'TuckerTensorTrain':
        """Construct a Tucker tensor train with random cores. Core entries are i.i.d. draws from N(0,1).

        Parameters
        ----------
        shape: Sequence[int]
            Shape of the TuckerTensorTrain. ``len(shape)=d``.
        tucker_ranks: Sequence[int]
            Tucker ranks. ``len(tucker_ranks)=d``.
        tt_ranks: Sequence[int]
            TT ranks. ``len(tt_ranks)=d+1``.
        stack_shape: Sequence[int], optional
            Stack shape. Default (``stack_shape=()``): No stacking.
        use_jax: bool, optional
            Cores are jax arrays if True, and numpy arrays if False. (default: ``use_jax=False``)

        Returns
        -------
        TuckerTensorTrain
            Random TuckerTensorTrain with the desired shape and ranks.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.zeros`
        :py:meth:`.TuckerTensorTrain.ones`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> shape = (14, 15, 16)
        >>> tucker_ranks = (4, 5, 6)
        >>> tt_ranks = (1, 3, 2, 1)
        >>> stack_shape = (2, 3)
        >>> x = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks, stack_shape=stack_shape) # random cores
        >>> print(x.structure == (shape, tucker_ranks, tt_ranks, stack_shape))
        True
        >>> print(np.any(x.tucker_cores[0] != 0.0))  # cores are filled with N(0,1) draws, not zeros
        True
        """
        match_types(TuckerTensorTrain.randn, locals())
        return TuckerTensorTrain(*t3_constructors.t3_corewise_randn(
            shape, tucker_ranks, tt_ranks, stack_shape, use_jax=use_jax,
        ))

    ###################################################################################
    ##########    Coverting TuckerTensorTrain to/from other tensor formats   ##########
    ###################################################################################

    @staticmethod
    def from_canonical(
            factors: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(k, N[i])')],  # k the canonical rank
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(k, N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(k, k, k)')
    ]:
        """Constructs TuckerTensorTrain from Canonical decomposition.

        Canonical decomposition represents a tensor X as a sum of rank-1 tensors of the form

            X[i1, ..., id] = sum_j F0[j,i1] * ... * F(d-1)[j,id],

        where F0,...,F(d-1) are the canonical factor matrices.

        The TT cores are superdiagonal, with both boundary legs of size ``canonical_rank``; the default
        closure with ones (:doc:`/boundary_legs`) performs the sum over ``j``. With both legs open, the
        dense tensor is ``x[a, i1, ..., id, b] = delta_ab F0[a,i1] ... F(d-1)[a,id]``.

        Parameters
        ----------
        factors: Sequence[NDArray]
            Canonical factors. ``len(factors)=d``, ``factors[ii].shape=stack_shape+(canonical_rank, Ni)``.

        Returns
        -------
        T: TuckerTensorTrain
            TuckerTensorTrain representation of dense tensor which is represented by provided canonical decomposition.
            ``T.to_dense()[S,i1,...,id] = sum(factors[S,:,i1]*...*factors[S,:,id])``. Here ``S`` is a stack index.

        Raises
        ------
        ValueError
            If factor matrices in factors have inconsistent shapes.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> rank = 3
        >>> shape = (5,6,7)
        >>> stack_shape = (2,3)
        >>> FF = [np.random.randn(*(stack_shape+(rank, N))) for N in shape]
        >>> x = t3.TuckerTensorTrain.from_canonical(FF)
        >>> x_dense = x.to_dense()
        >>> x_dense2 = np.einsum('abri,abrj,abrk->abijk', FF[0], FF[1], FF[2])
        >>> print(np.allclose(x_dense, x_dense2))
        True
        >>> print(x.tucker_ranks)
        (3, 3, 3)
        >>> print(x.tt_ranks)
        (3, 3, 3, 3)
        """
        match_types(TuckerTensorTrain.from_canonical, locals())
        return TuckerTensorTrain(*t3_conversions.t3_from_canonical(factors))

    @staticmethod
    def from_tensor_train(
            tt_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], N[i], r[i+1])')],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(N[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], N[i], r[i+1])')
    ]:  # the Tucker cores are identities
        """Convert tensor train into Tucker tensor train by using identity matrices for Tucker bases.

        Parameters
        ----------
        tt_cores: Sequence[NDArray]
            Tensor train cores. ``len(tt_cores)=d``, ``tt_cores[ii].shape=stack_shape+(ri, Ni, r(i+1))``.

        Returns
        -------
        T: TuckerTensorTrain
            Input tensor train, converted to TuckerTensorTrain format.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.to_tensor_train`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> tt_cores = [randn(4,14,5), randn(5,15,3), randn(3,16,2)]
        >>> x = t3.TuckerTensorTrain.from_tensor_train(tt_cores)
        >>> x_dense = x.to_dense()
        >>> x_dense2 = np.einsum('...aib,...bjc,...ckd->...ijk', *tt_cores)
        >>> print(np.allclose(x_dense, x_dense2))
        True
        """
        match_types(TuckerTensorTrain.from_tensor_train, locals())
        return TuckerTensorTrain(*t3_conversions.t3_from_tensor_train(tt_cores))

    def to_tensor_train(
            self,
    ) -> Annotated[Tuple[NDArray, ...], Spec(name='tt_cores', len='d', elm_shape='C+(r[i], N[i], r[i+1])')]:
        """Convert this TuckerTensorTrain to a tensor train by contracting Tucker bases with TT cores.

        Returns
        -------
        tt_cores: Sequence[NDArray]
            Tensor train cores. ``len(tt_cores)=d``, ``tt_cores[ii].shape=stack_shape+(ri, Ni, r(i+1))``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.from_tensor_train`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (5,6,7), (2,3,4,1), (2,3))
        >>> big_tt_cores = x.to_tensor_train()
        >>> x_dense = np.einsum('...aib,...bjc,...ckd->...ijk', *big_tt_cores)
        >>> x_dense2 = x.to_dense()
        >>> print(np.allclose(x_dense, x_dense2))
        True
        """
        return t3_conversions.t3_to_tensor_train(self.data)

    #############################################################
    ##########    Converting data to/from 1D vector    ##########
    #############################################################

    def to_vector(
            self,
    ) -> Annotated[NDArray, Spec(name='x_flat', shape='(m,)')]:  # the core entries; m = data_size
        """Converts a TuckerTensorTrain into a 1D vector containing the core entries.

        Returns
        -------
        NDArray
            The vector of all core entries. ``shape=(self.data_size,)``

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.from_vector`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.backend.base.corewise as cw
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,4,5), stack_shape=(2,3))
        >>> x_flat = x.to_vector()
        >>> x2 = t3.TuckerTensorTrain.from_vector(x_flat, x.shape, x.tucker_ranks, x.tt_ranks, stack_shape=x.stack_shape)
        >>> print(cw.corewise_norm(cw.corewise_sub(x.data, x2.data)))
        0.0
        """
        return t3_conversions.t3_to_vector(self.data)

    @staticmethod
    def from_vector(
            x_flat:        Annotated[NDArray, Spec(shape='(m,)')],  # the core entries, as to_vector lays them out
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
    ) -> 'TuckerTensorTrain':
        """Constructs a TuckerTensorTrain from a 1D vector containing the core entries.

        Parameters
        ----------
        x_flat: NDArray
            The flattened vector of core entries. ``x_flat.shape=(data_size,)``
        shape: Sequence[int]
            Shape of the tensor.
        tucker_ranks: Sequence[int]
            Tucker ranks of the tensor.
        tt_ranks: Sequence[int]
            TT ranks.
        stack_shape: Sequence[int], optional
            Stack shape. Default (``stack_shape=()``): No stacking.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.to_vector`

        Returns
        -------
        T: TuckerTensorTrain
            TuckerTensorTrain constructed from the vector of all core entries.
            ``T.data_size=len(x_flat)``,
            ``T.shape=shape``, ``T.tucker_ranks=tucker_ranks``, ``T.tt_ranks=tt_ranks``,
            ``T.stack_shape=stack_shape``.

        Raises
        ------
        ValueError
            If ``x_flat`` has another length than ``data_size``, the number of core entries.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.backend.base.corewise as cw
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,4,5), stack_shape=(2,3))
        >>> x_flat = x.to_vector()
        >>> x2 = t3.TuckerTensorTrain.from_vector(x_flat, x.shape, x.tucker_ranks, x.tt_ranks, stack_shape=x.stack_shape)
        >>> print(cw.corewise_norm(cw.corewise_sub(x.data, x2.data)))
        0.0
        """
        s = match_types(TuckerTensorTrain.from_vector, locals())
        t3_conversions._require_vector_length('TuckerTensorTrain.from_vector', s)
        return TuckerTensorTrain(*t3_conversions.t3_from_vector(
            x_flat, shape, tucker_ranks, tt_ranks, stack_shape=stack_shape,
        ))


    ###############################################################
    ##########    Saving to file and loading from file   ##########
    ###############################################################

    def save(
            self,
            file: Union[str, os.PathLike, BinaryIO],  # a path, or an open file object
    ) -> None:
        """Save a Tucker tensor train to a file.

        Parameters
        ----------
        file:  str or file
            Either the filename (string) or an open file (file-like object)
            where the data will be saved. If file is a string or a Path, the
            ``.npz`` extension will be appended to the filename if it is not
            already there.

        Raises
        ------
        ValueError
            If the Tucker tensor train is inconsistent
        RuntimeError
            If the Tucker tensor train fails to save.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.load`


        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> import os, tempfile
        >>> fname = os.path.join(tempfile.mkdtemp(), 't3_file.npz')
        >>> x.save(fname) # Save to file 't3_file.npz' in a temporary directory
        >>> x2 = t3.TuckerTensorTrain.load(fname) # Load from file
        >>> tucker_cores, tt_cores = x.data
        >>> tucker_cores2, tt_cores2 = x2.data
        >>> print([float(np.linalg.norm(B - B2)) for B, B2 in zip(tucker_cores, tucker_cores2)])
        [0.0, 0.0, 0.0]
        >>> print([float(np.linalg.norm(G - G2)) for G, G2 in zip(tt_cores, tt_cores2)])
        [0.0, 0.0, 0.0]
        """
        common.save_core_families(file, self.data, kind='TuckerTensorTrain')

    @staticmethod
    def load(
            file:     Union[str, os.PathLike, BinaryIO],  # a path, or an open file object
            use_jax:  bool = False,
    ) -> 'TuckerTensorTrain':
        """Load a Tucker tensor train from a file.

        Parameters
        ----------
        file:  str or file
            Either the filename (string) or an open file (file-like object)
            where the data will be saved. If file is a string or a Path, the
            ``.npz`` extension will be appended to the filename if it is not
            already there.
        use_jax: bool, optional
            If True, TuckerTensorTrain cores are jax arrays. If False, they are numpy arrays.
            Default (``use_jax=False``): use numpy arrays.

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train loaded from the file

        Raises
        ------
        RuntimeError
            Error raised if the Tucker tensor train fails to load.
        ValueError
            Error raised if the Tucker tensor train fails is inconsistent.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.save`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> import os, tempfile
        >>> fname = os.path.join(tempfile.mkdtemp(), 't3_file.npz')
        >>> x.save(fname) # Save to file 't3_file.npz' in a temporary directory
        >>> x2 = t3.TuckerTensorTrain.load(fname) # Load from file
        >>> tucker_cores, tt_cores = x.data
        >>> tucker_cores2, tt_cores2 = x2.data
        >>> print([float(np.linalg.norm(B - B2)) for B, B2 in zip(tucker_cores, tucker_cores2)])
        [0.0, 0.0, 0.0]
        >>> print([float(np.linalg.norm(G - G2)) for G, G2 in zip(tt_cores, tt_cores2)])
        [0.0, 0.0, 0.0]
        """
        tucker_cores, tt_cores = common.load_core_families(file, kind='TuckerTensorTrain')
        x = TuckerTensorTrain(tucker_cores, tt_cores)
        return x.to_jax() if use_jax else x

    ##########################################
    ##########    Linear Algebra    ##########
    ##########################################

    @overload
    def __add__(
            self,
            other: Annotated[
                'TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
            ],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+n_other[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]+r_other[i], n[i]+n_other[i], r[i+1]+r_other[i+1])')
    ]: ...
    @overload
    def __add__(
            self,
            other: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+1, N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]+1, n[i]+1, r[i+1]+1)')
    ]: ...
    @overload
    def __add__(
            self,
            other: Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')],
    ) -> Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]: ...

    def __add__(
            self,
            other: Union['TuckerTensorTrain', NDArray, float],
    ) -> Union[
        Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
        ],
        Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]
    ]:  # m[i], q[i]: as the cases above say
        """Add this TuckerTensorTrains self to other tensor, yielding a tensor ``result = self + other`` with summed ranks.

        Addition is defined with respect to the dense ``N0 x ... x N(d-1)`` tensor that
        is *represented* by the TuckerTensorTrain.

        For corewise addition, see :func:`t3toolbox.backend.base.corewise.corewise_add`

        Allowed types are as follows:

        - ``TuckerTensorTrain + TuckerTensorTrain -> TuckerTensorTrain``
            (self + other).to_dense() = self.to_dense() + other.to_dense()

        - ``TuckerTensorTrain + NDArray -> NDArray``
            self + other = self.to_dense() + other, the boundary legs closed with ones

        - ``TuckerTensorTrain + scalar -> TuckerTensorTrain``
            (self + other).to_dense() = self.to_dense() + other * np.ones(self.stack_shape + self.shape)

        - ``TuckerTensorTrain + stack of scalars -> TuckerTensorTrain``
            each tensor of the stack plus its own number, as in :py:meth:`__mul__`

        Parameters
        ----------
        other: TuckerTensorTrain or NDArray or scalar
            Other tensor or scalar to add to this TuckerTensorTrain.
            If ``other`` is TuckerTensorTrain, requires ``other.shape=self.shape`` and ``other.stack_shape=self.stack_shape``.
            If ``other`` is NDArray, requires ``other.shape=self.stack_shape+self.shape`` (a dense tensor), or
            ``other.shape=self.stack_shape`` (one scalar per stack element, lined up with the stack axes), or
            ``other.shape=()``.

        Returns
        -------
        result: TuckerTensorTrain or NDArray
            Sum of tensors self and other.
            If ``other`` is TuckerTensorTrain or scalar, ``result.shape=self.shape``, ``result.stack_shape=self.stack_shape``.
            If other is ``NDArray``, ``result.shape=self.stack_shape+self.shape``.

        Raises
        ------
        ValueError
            If shapes and/or stack shapes of self and other are inconsistent.
        TypeError
            If ``other`` is a UniformTuckerTensorTrain: ragged works with ragged; convert one of the two first.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__sub__`
        :py:meth:`.TuckerTensorTrain.__neg__`
        :py:meth:`.TuckerTensorTrain.__mul__`
        :py:meth:`.TuckerTensorTrain.inner`
        :py:meth:`.TuckerTensorTrain.norm`
        :py:meth:`.TuckerTensorTrain.sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> y = t3.TuckerTensorTrain.randn((14,15,16), (3,7,2), (1,5,6,1))
        >>> z = x + y
        >>> print(np.allclose(x.to_dense() + y.to_dense(), z.to_dense()))
        True
        >>> print(z.structure)                  # adding T3s ADDS their ranks: Tucker 4+3,5+7,6+2; TT 1+1,3+5,2+6,1+1
        ((14, 15, 16), (7, 12, 8), (2, 8, 8, 2), ())

        Adding T3 + dense

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> y = np.random.randn(14,15,16)
        >>> z = x + y
        >>> print(np.linalg.norm(x.to_dense() + y - z))
        0.0
        >>> print(type(z))
        <class 'numpy.ndarray'>

        Adding T3 + scalar

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> s = 3.5
        >>> z = x + s
        >>> print(np.linalg.norm(x.to_dense() + s - z.to_dense()))
        0.0
        >>> print(z.structure)
        ((14, 15, 16), (5, 6, 7), (2, 4, 3, 2), ())

        Python's ``sum`` starts from the number 0, and a number adds 1 to every rank. Start it from the first T3 instead:

        >>> xx = [t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1)) for _ in range(3)]
        >>> print(sum(xx).tt_ranks, sum(xx[1:], xx[0]).tt_ranks)
        (4, 10, 7, 4) (3, 9, 6, 3)
        """
        cv._refuse_tensor_arithmetic(other, 'x + v, x - v')
        _refuse_other_layer('TuckerTensorTrain.__add__', self, other)
        if isinstance(other, TuckerTensorTrain):
            of_class = class_pattern(TuckerTensorTrain)
            match_types('TuckerTensorTrain.__add__', self=(self.data, of_class),
                        other=(other.data, of_class.renamed(n='n_other', r='r_other')))
            return TuckerTensorTrain(*ragged_linalg.t3_add(self.data, other.data))

        elif common.is_ndarray(other):
            if other.shape in ((), self.stack_shape): # a number, or one per stack element
                return TuckerTensorTrain(*ragged_linalg.t3_plus_scalar(self.data, other))

            if other.shape != self.stack_shape + self.shape:
                raise ValueError('TuckerTensorTrain.__add__: other is an array of shape %s; an array added to this T3 '
                                 'has shape () (a number), C = %s (one number per stack element) or '
                                 'C+(N[0],...,N[d-1]) = %s (a dense tensor).'
                                 % (other.shape, self.stack_shape, self.stack_shape + self.shape))
            return self.to_dense() + other

        else: # assume other is a scalar
            return TuckerTensorTrain(*ragged_linalg.t3_plus_scalar(self.data, other))

    __radd__ = __add__      # 1.5 + x, X + x (a dense array)

    @overload
    def __mul__(
            self,
            other: Annotated[
                'TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
            ],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]*n_other[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]*r_other[i], n[i]*n_other[i], r[i+1]*r_other[i+1])')
    ]: ...
    @overload
    def __mul__(
            self,
            other: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'TuckerTensorTrain', Spec(properties='squashed if self, minimal ranks if self, orthogonal(tucker[d-1]) if self')
    ]: ...
    @overload
    def __mul__(
            self,
            other: Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')],
    ) -> Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]: ...

    def __mul__(
            self,
            other: Union['TuckerTensorTrain', NDArray, float],
    ) -> Union[
        Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
        ],
        Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]
    ]:  # m[i], q[i]: as the cases above say
        """Elementwise multiplication of a Tucker tensor train by another tensor, ``result = self * other``.

        Multiplication is defined with respect to the dense ``N0 x ... x N(d-1)`` tensor that
        is *represented* by the TuckerTensorTrain.

        For corewise scaling, see :func:`t3toolbox.backend.base.corewise.corewise_scale`

        Allowed types are as follows:

        - ``TuckerTensorTrain * TuckerTensorTrain -> TuckerTensorTrain``
            (self * other).to_dense() = self.to_dense() * other.to_dense()

        - ``TuckerTensorTrain * NDArray -> NDArray``
            self * other = self.to_dense() * other

        - ``TuckerTensorTrain * scalar -> TuckerTensorTrain``
            (self * other).to_dense() = self.to_dense() * other

        - ``TuckerTensorTrain * stack of scalars -> TuckerTensorTrain``
            each tensor of the stack times its own number (example below)

        Parameters
        ----------
        other: TuckerTensorTrain or NDArray or scalar
            Other tensor or scalar to be multiplied this TuckerTensorTrain with.
            If ``other`` is TuckerTensorTrain, requires ``other.shape=self.shape`` and ``other.stack_shape=self.stack_shape``.
            If ``other`` is NDArray, requires ``other.shape=self.stack_shape+self.shape`` (a dense tensor), or
            ``other.shape=self.stack_shape`` (one scalar per stack element), or ``other.shape=()``.
            A stack of scalars lines up with the stack axes, which is not numpy's alignment of ``self.to_dense() * other``.

        Returns
        -------
        result: TuckerTensorTrain or NDArray
            Elementwise multiplication of tensors ``self`` and ``other``.
            If ``other`` is TuckerTensorTrain or scalar, ``result.shape=self.shape``, ``result.stack_shape=self.stack_shape``.
            If ``other`` is NDArray, ``result.shape=self.stack_shape+self.shape``.

        Raises
        ------
        ValueError
            If shapes and/or stack shapes of self and other are inconsistent.
        TypeError
            If ``other`` is a UniformTuckerTensorTrain: ragged works with ragged; convert one of the two first.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.__sub__`
        :py:meth:`.TuckerTensorTrain.__neg__`
        :py:meth:`.TuckerTensorTrain.inner`
        :py:meth:`.TuckerTensorTrain.norm`
        :py:meth:`.TuckerTensorTrain.sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), stack_shape=(2, 3))
        >>> sx = x * 3.2                                  # scale a T3 by a scalar -> T3
        >>> print(np.allclose(3.2 * x.to_dense(), sx.to_dense()))
        True

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), stack_shape=(3,))
        >>> s = np.array([2.0, -1.0, 0.5])                # one scalar per stack element
        >>> print(np.allclose((x * s).to_dense(), s[:, None, None, None] * x.to_dense()))
        True

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), stack_shape=(2, 3))
        >>> y = np.random.randn(*(x.stack_shape + x.shape))
        >>> xy = x * y                                    # T3 * ndarray -> dense ndarray (elementwise product)
        >>> print(xy.shape)
        (2, 3, 14, 15, 16)
        >>> print(np.allclose(x.to_dense() * y, xy))
        True

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), stack_shape=(2, 3))
        >>> y = t3.TuckerTensorTrain.randn((14, 15, 16), (2, 3, 4), (3, 2, 3, 2), stack_shape=(2, 3))
        >>> xy = x * y                                    # elementwise product of two T3s -> T3
        >>> print(np.allclose(x.to_dense() * y.to_dense(), xy.to_dense()))
        True
        >>> print(xy.tucker_ranks)                        # Tucker ranks MULTIPLY: 4*2, 5*3, 6*4
        (8, 15, 24)
        >>> print(xy.tt_ranks)                            # and the TT bonds: 1*3, 3*2, 2*3, 1*2
        (3, 6, 6, 2)
        """
        cv._refuse_tensor_arithmetic(other, 'x * v')
        _refuse_other_layer('TuckerTensorTrain.__mul__', self, other)
        if common.is_ndarray(other):
            if other.shape in ((), self.stack_shape):   # a number, or one per stack element
                return TuckerTensorTrain(*ragged_linalg.t3_scale(self.data, other))
            else:
                if other.shape != self.stack_shape + self.shape:
                    raise ValueError('TuckerTensorTrain.__mul__: other is an array of shape %s; an array multiplied '
                                     'with this T3 has shape () (a number), C = %s (one number per stack element) '
                                     'or C+(N[0],...,N[d-1]) = %s (a dense tensor).'
                                     % (other.shape, self.stack_shape, self.stack_shape + self.shape))
                return self.to_dense() * other

        elif isinstance(other, TuckerTensorTrain):
            of_class = class_pattern(TuckerTensorTrain)
            match_types('TuckerTensorTrain.__mul__', self=(self.data, of_class),
                        other=(other.data, of_class.renamed(n='n_other', r='r_other')))
            return self.t3m(other, method='form_then_round')

        else: # assume scalar
            return TuckerTensorTrain(*ragged_linalg.t3_scale(self.data, other))

    def t3m(
            self,
            other: Annotated[
                'TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
            ],
            method: Literal[
                'form_then_round', 'inplace_fused', 'swap'
            ] = 'inplace_fused',  # with 'swap' and a truncation, self and other are squashed: a limitation

            max_tucker_ranks:  Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]] = None,
            max_tt_ranks:      Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,

            rtol:  Optional[float] = None,  # requires C = ()
            atol:  Optional[float] = None,  # requires C = ()

            oversample: float = 1,  # method='swap' only; intermediate-rank relaxation
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # no truncation asked: m[i] = n[i] n_other[i], q[i] = r[i] r_other[i]; else no larger, but q[0] and q[d] the same
        """Elementwise (Hadamard) product ``self ⊙ other`` with optional rank truncation.

        Like ``self * other`` (whose ranks multiply: ``n_x·n_y`` Tucker, ``r_x·r_y`` TT) but able to
        **truncate** the result. ``method`` selects the algorithm -- all give the same product, with
        different cost/memory trade-offs (see ``docs/ttm_t3m_ht_note.tex``):

        - ``'form_then_round'`` -- form the full product, then round. Parallel forming; cheapest to
          run for small bonds. This is what ``*`` uses.
        - ``'inplace_fused'`` (default) -- a fused sweep that never materializes the full product;
          the right default for large ``d``.
        - ``'swap'`` -- the swap-based TTM generalization; best when the TT bond ``r`` greatly exceeds
          the number of modes ``d`` (``O(d²·r³)`` compute, ``O(r̃²)`` memory).

        Truncation (any combination; default none ⇒ exact full product): ``max_tucker_ranks`` /
        ``max_tt_ranks`` (a scalar caps every position, or a per-position sequence) and ``rtol`` /
        ``atol`` (per-step relative/absolute tolerances). With no truncation asked, every method returns the
        exact product, as ``*`` does. The boundary TT ranks are multiplied like the others and are not truncated: a
        boundary leg wider than 1 is a leg of the tensor (:doc:`/boundary_legs`), and a cap at an end of
        ``max_tt_ranks`` is not read. A truncated product by ``'swap'`` needs boundary legs of size 1 (``ValueError``
        otherwise). To close the legs, use ``x.squash_tails(a, b).t3m(y.squash_tails(a2, b2))``.

        ``oversample`` (``method='swap'`` only, ``>= 1``, default ``1`` = off): relaxes the
        intermediate ranks/tolerances by this factor during the swaps and runs a final ``t3svd``
        cleanup at the exact targets. ``1`` is the lowest-memory / lowest-quality corner; a modest
        ``2`` is a good default for near-``form_then_round`` quality at a small memory cost; quality
        approaches ``form_then_round`` as ``oversample → ∞``. See ``docs/ttm_t3m_ht_note.tex`` for why this is needed (the Tucker leaf-frame coupling).

        .. warning::
            ``rtol``/``atol`` are **not supported for stacked** Tucker tensor trains (different stack
            elements could truncate to different ranks). Use ``max_*_ranks`` for stacked input, or
            unstack first. Max-rank truncation *is* stacking-compatible.
        """
        _refuse_other_layer('TuckerTensorTrain.t3m', self, other)
        match_types(TuckerTensorTrain.t3m, locals())
        if (rtol is not None or atol is not None) and len(self.stack_shape) > 0:
            raise ValueError(
                'rtol/atol truncation is not supported for stacked Tucker tensor trains '
                '(stack elements could truncate to different ranks).\n'
                'Use max_tucker_ranks/max_tt_ranks for stacked input, or unstack first.')

        valid = ('form_then_round', 'inplace_fused', 'swap')
        if method not in valid:
            raise ValueError('t3m method must be one of %s, got %r' % (valid, method))
        if oversample < 1:
            raise ValueError('t3m oversample must be >= 1, got %r' % (oversample,))
        if oversample != 1 and method != 'swap':
            raise ValueError('t3m oversample only applies to method="swap", got method=%r' % (method,))
        backend = {
            'form_then_round': ragged_linalg.t3m_form_then_round,
            'inplace_fused': ragged_linalg.t3m_inplace_fused,
            'swap': ragged_linalg.t3m_swap,
        }[method]

        kw = dict(max_tucker_ranks=max_tucker_ranks, max_tt_ranks=max_tt_ranks, rtol=rtol, atol=atol)
        if method == 'swap':
            kw['oversample'] = oversample
        return TuckerTensorTrain(*backend(self.data, other.data, **kw))

    __rmul__ = __mul__      # scalar * x == x * scalar (elementwise * commutes)
    __array_ufunc__ = None  # an array on the left, s * x, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'TuckerTensorTrain', Spec(properties='squashed if self, minimal ranks if self, orthogonal(tucker[d-1]) if self')
    ]:
        """Scale by ``1/s`` -- ``x / 2 == x * 0.5``; a stack of divisors (shape ``C``) lines up with the stack axes,
        as in :py:meth:`__mul__`. For elementwise division by a tensor there is no T3 operation (ranks are
        unbounded); go dense."""
        _refuse_other_layer('TuckerTensorTrain.__truediv__', self, s)
        if np.shape(s) not in ((), self.stack_shape):
            raise TypeError('TuckerTensorTrain.__truediv__ takes a number, or one per stack element (shape C = %s); '
                            'got %s of shape %s' % (self.stack_shape, type(s).__name__, np.shape(s)))
        return self * (1.0 / s)

    def allclose(
            self,
            other: Annotated[
                'TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
            ],

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the REPRESENTED tensors are numerically equal, per stack element:
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)``.

        The mathematical (tensor-level) equality check: whether ``x.to_dense() - y.to_dense()`` is small, without forming
        them. So the boundary legs are closed with ones, as there, and may have different sizes (:doc:`/boundary_legs`). The difference is formed as a T3 (ranks add),
        the scale of each operand first spread evenly over its cores, and its norm taken through orthogonalization: accurate
        to rounding of the larger norm, whatever the two forms. Structural mismatches (shape / d / stack) raise, as for
        subtraction. The representation-level (bitwise) check is
        :py:meth:`corewise_equal`; ``==`` is intentionally not defined -- say which you mean.
        """
        _refuse_other_layer('TuckerTensorTrain.allclose', self, other)
        match_types(TuckerTensorTrain.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data, other.data)
        atol = 0.0 if atol is None else atol
        x, y = (TuckerTensorTrain(*ragged_linalg.t3_even_out(z.data)) for z in (self, other))
        diff = (x - y).norm()
        use_jax = common.tree_contains_jax((self.data, other.data))
        xnp, _, _ = common.get_backend(False, use_jax)
        ref = xnp.maximum(self.norm(), other.norm())
        return diff <= atol + rtol * ref

    def corewise_equal(
            self,
            other: object,  # anything: False but for a TuckerTensorTrain with the same cores
    ) -> bool:  # single bool: bitwise-identical representations
        """Bitwise equality of the REPRESENTATIONS: the same core structure and every stored core
        ``np.array_equal``. ``False`` on any mismatch, never raises. Two different representations
        of the same tensor (e.g. before/after ``t3svd``) are NOT corewise-equal -- for tensor-level
        equality use :py:meth:`allclose`."""
        return type(other) is type(self) and corewise.corewise_equal(self.data, other.data)

    def __neg__(
            self,
    ) -> Annotated[
        'TuckerTensorTrain', Spec(properties='squashed if self, minimal ranks if self, orthogonal(tucker[d-1]) if self')
    ]:
        """Scale a TuckerTensorTrain by -1. ``result=-self``.

        Negation is defined with respect to the dense ``N0 x ... x N(d-1)`` tensor that
        is *represented* by the TuckerTensorTrains.

        Returns
        -------
        result: TuckerTensorTrain or NDArray
            Negative of this TuckerTensorTrain satisfying ``result.to_dense() = -self.to_dense()``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.__sub__`
        :py:meth:`.TuckerTensorTrain.__mul__`
        :py:meth:`.TuckerTensorTrain.inner`
        :py:meth:`.TuckerTensorTrain.norm`
        :py:meth:`.TuckerTensorTrain.sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1), stack_shape=(2,3))
        >>> neg_x = -x
        >>> print(np.linalg.norm(x.to_dense() + neg_x.to_dense()))
        0.0
        """
        return self * (-1.0)

    @overload
    def __sub__(
            self,
            other: Annotated[
                'TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
            ],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+n_other[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]+r_other[i], n[i]+n_other[i], r[i+1]+r_other[i+1])')
    ]: ...
    @overload
    def __sub__(
            self,
            other: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+1, N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]+1, n[i]+1, r[i+1]+1)')
    ]: ...
    @overload
    def __sub__(
            self,
            other: Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')],
    ) -> Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]: ...

    def __sub__(
            self,
            other: Union['TuckerTensorTrain', NDArray, float],
    ) -> Union[
        Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
        ],
        Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]
    ]:  # m[i], q[i]: as the cases above say
        """Subtract Tucker tensor trains, ``result = self - other``, yielding a Tucker tensor train with summed ranks.

        Subtraction is defined with respect to the dense ``N0 x ... x N(d-1)`` tensor that
        is *represented* by this TuckerTensorTrains.

        For corewise subtraction, see :func:`t3toolbox.backend.base.corewise.corewise_sub`

        Allowed types are as follows:

        - ``TuckerTensorTrain - TuckerTensorTrain -> TuckerTensorTrain``
            (self - other).to_dense() = self.to_dense() - other.to_dense()

        - ``TuckerTensorTrain - NDArray -> NDArray``
            self - other = self.to_dense() - other

        - ``TuckerTensorTrain - scalar -> TuckerTensorTrain``
            (self - other).to_dense() = self.to_dense() - other

        Parameters
        ----------
        other: TuckerTensorTrain or NDArray or scalar
            Other tensor or scalar to be subtracted from this TuckerTensorTrain.
            If ``other`` is TuckerTensorTrain, requires ``other.shape=self.shape`` and ``other.stack_shape=self.stack_shape``.
            If ``other`` is NDArray, requires ``other.shape=self.stack_shape+self.shape`` (a dense tensor), or
            ``other.shape=self.stack_shape`` (one scalar per stack element, lined up with the stack axes), or
            ``other.shape=()``.

        Returns
        -------
        result: TuckerTensorTrain or NDArray
            Difference, ``result = self - other``.
            If ``other` is TuckerTensorTrain or scalar, ``result.shape=self.shape``, ``result.stack_shape=self.stack_shape``.
            If ``other`` is NDArray, ``result.shape=self.stack_shape+self.shape``.

        Raises
        ------
        ValueError
            If shapes and/or stack shapes of self and other are inconsistent.
        TypeError
            If ``other`` is a UniformTuckerTensorTrain: ragged works with ragged; convert one of the two first.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.__neg__`
        :py:meth:`.TuckerTensorTrain.__mul__`
        :py:meth:`.TuckerTensorTrain.inner`
        :py:meth:`.TuckerTensorTrain.norm`
        :py:meth:`.TuckerTensorTrain.sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> y = t3.TuckerTensorTrain.randn((14,15,16), (3,7,2), (1,5,6,1))
        >>> z = x - y
        >>> print(np.linalg.norm(x.to_dense() - y.to_dense() - z.to_dense()))
        0.0
        >>> print(z.structure)
        ((14, 15, 16), (7, 12, 8), (2, 8, 8, 2), ())

        T3 - dense

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> y = np.random.randn(14,15,16)
        >>> z = x - y
        >>> print(np.linalg.norm(x.to_dense() - y - z))
        0.0
        >>> print(type(z))
        <class 'numpy.ndarray'>

        T3 - scalar

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> s = 3.5
        >>> z = x - s
        >>> print(np.linalg.norm(x.to_dense() - s - z.to_dense()))
        0.0
        >>> print(z.structure)
        ((14, 15, 16), (5, 6, 7), (2, 4, 3, 2), ())
        """
        _refuse_other_layer('TuckerTensorTrain.__sub__', self, other)
        if isinstance(other, TuckerTensorTrain):
            of_class = class_pattern(TuckerTensorTrain)
            match_types('TuckerTensorTrain.__sub__', self=(self.data, of_class),
                        other=(other.data, of_class.renamed(n='n_other', r='r_other')))
        return self + (-other)

    @overload
    def __rsub__(
            self,
            other: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+1, N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]+1, n[i]+1, r[i+1]+1)')
    ]: ...
    @overload
    def __rsub__(
            self,
            other: Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')],
    ) -> Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]: ...

    def __rsub__(
            self,
            other: Union[NDArray, float],
    ) -> Union[
        Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
        ],
        Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]
    ]:  # m[i], q[i]: as the cases above say
        """``other - self`` for a number, one number per stack element, or a dense tensor on the left; the result as in
        :py:meth:`__add__`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox as t3t
        >>> np.random.seed(0)
        >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> X = np.random.randn(4, 5, 6)
        >>> print(np.allclose(X - x, X - x.to_dense()), np.allclose((1.5 - x).to_dense(), 1.5 - x.to_dense()))
        True True
        """
        return (-self) + other

    def inner(
            self,
            other: Union[
                Annotated[
                    'TuckerTensorTrain',
                    Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                    Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
                ],
                Annotated[NDArray, Spec(shape='C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]')]
            ],
            use_orthogonalization: bool = True,  # for numerical stability

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
            ] = 'ones',  # None or a vector needs other's leg of size r[0]
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
            ] = 'ones',  # None or a vector needs other's leg of size r[d]
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """Compute Hilbert-Schmidt inner product of this TuckerTensorTrain with other tensor, ``result=(self, other)_HS``.

        The Hilbert-Schmidt inner product is defined with respect to the dense tensors *represented* by the
        TuckerTensorTrains, ``self.to_dense(left_boundary, right_boundary)`` and its counterpart for ``other``.

        Boundary legs (:doc:`/boundary_legs`): ``'ones'`` closes each operand's leg with ones of its own
        size; an array closes both operands' legs with that vector; ``None`` contracts the leg between the
        two operands, whose sizes must agree. A dense ``other`` is compared with
        ``self.to_dense(left_boundary, right_boundary)``, so it carries an open leg as an axis.

        For corewise dot product, see :func:`t3toolbox.backend.base.corewise.corewise_dot`

        Allowed types are as follows:

        - ``other: TuckerTensorTrain``
            ``self.inner(other) = np.sum(self.to_dense() * other.to_dense())``

        - ``other: NDArray``
            ``self.inner(other) = np.sum(self.to_dense() * other)``

        Parameters
        ----------
        other: TuckerTensorTrain or NDArray
            Other tensor to take the inner product with: a TuckerTensorTrain of the same shape, or a dense tensor
            laid out as ``self.to_dense(left_boundary, right_boundary)``.
        use_orthogonalization: bool, optional
            If True, orthogonalize tensors before computing inner product (more stable).
            If False, use simple zippering without orthogonalization (faster, better for automatic differentiation).
            Default: ``use_orthogonalization=True``.

        Returns
        -------
        scalar or NDArray
            Hilbert-Schmidt inner product of Tucker tensor trains, (self, other)_HS.
            If stacked, ``result.shape=self.stack_shape``. Otherwise, result is scalar.

        Raises
        ------
        ValueError
            - Error raised if the TuckerTensorTrains have different shapes and/or stack shapes.
        TypeError
            If ``other`` is a UniformTuckerTensorTrain: ragged works with ragged; convert one of the two first.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.__sub__`
        :py:meth:`.TuckerTensorTrain.__neg__`
        :py:meth:`.TuckerTensorTrain.__mul__`
        :py:meth:`.TuckerTensorTrain.norm`
        :py:meth:`.TuckerTensorTrain.sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (2, 3, 2, 2))
        >>> y = t3.TuckerTensorTrain.randn((14, 15, 16), (3, 7, 2), (3, 5, 6, 3))
        >>> hs = x.inner(y)                               # Hilbert-Schmidt inner product (a scalar)
        >>> print(np.allclose(hs, np.sum(x.to_dense() * y.to_dense())))
        True

        (T3, T3) with stacking -- one inner product per stack element:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (2, 3, 2, 2), stack_shape=(2, 3))
        >>> y = t3.TuckerTensorTrain.randn((14, 15, 16), (3, 7, 2), (3, 5, 6, 3), stack_shape=(2, 3))
        >>> hs = x.inner(y)
        >>> print(hs.shape)                               # result carries the stack shape
        (2, 3)
        >>> print(np.allclose(hs, np.sum(x.to_dense() * y.to_dense(), axis=(2, 3, 4))))
        True

        Inner product of a T3 with a dense tensor:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (3, 7, 2), (3, 5, 6, 3))
        >>> y = np.random.randn(14, 15, 16)
        >>> print(np.allclose(x.inner(y), np.sum(x.to_dense() * y)))
        True

        ...with stacking (the dense array carries the stack axes):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (3, 7, 2), (3, 5, 6, 3), stack_shape=(2, 3))
        >>> y = np.random.randn(2, 3, 14, 15, 16)         # shape = stack_shape + shape
        >>> print(np.allclose(x.inner(y), np.einsum('ijxyz,ijxyz->ij', x.to_dense(), y)))
        True

        Gotcha -- the two tensors must have the same shape (raises otherwise):

        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((4, 5), (2, 2), (1, 2, 1))
        >>> y = t3.TuckerTensorTrain.randn((4, 6), (2, 2), (1, 2, 1))   # different shape!
        >>> x.inner(y)                                    # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError

        With both boundary legs open, the legs are contracted between the operands:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (2, 3, 2, 3))
        >>> y = t3.TuckerTensorTrain.randn((14, 15, 16), (3, 7, 2), (2, 5, 6, 3))
        >>> hs = x.inner(y, left_boundary=None, right_boundary=None)
        >>> X, Y = x.to_dense(None, None), y.to_dense(None, None)    # shapes (2, 14, 15, 16, 3)
        >>> print(np.allclose(hs, np.sum(X * Y)))
        True
        """
        _refuse_other_layer('TuckerTensorTrain.inner', self, other)
        if not isinstance(other, TuckerTensorTrain) and not common.is_ndarray(other):
            raise NotImplementedError(
                'T3 inner product only implemented for other in: {T3, dense}.\n'
                + 'type(other) = ' + str(type(other))
            )
        match_types(TuckerTensorTrain.inner, locals())
        if isinstance(other, TuckerTensorTrain):
            return ragged_linalg.t3_inner_product(
                self.data, other.data, use_orthogonalization, left_boundary, right_boundary,
            )

        dense = self.to_dense(left_boundary, right_boundary)       # other has its shape
        contraction_inds = tuple(range(len(self.stack_shape), len(other.shape)))
        contraction_inds = contraction_inds if contraction_inds else None

        return (dense * other).sum(axis=tuple(contraction_inds))

    def norm(
            self,
            use_orthogonalization: bool = True,  # for numerical stability

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """Compute Hilbert-Schmidt (Frobenius) norm of this TuckerTensorTrain.

        The Hilbert-Schmidt norm is defined with respect to the dense tensor *represented* by the
        TuckerTensorTrain:

        ``x.norm(left_boundary=a, right_boundary=b) = np.linalg.norm(x.to_dense(a, b))``, over the non-stack axes: a closed leg is
        contracted with its vector, an open leg (``None``) is an axis of the tensor. See :doc:`/boundary_legs`.

        For the distance between two forms of nearly one tensor, ``(x - y).norm()`` can lose digits when the norm is large
        and the two hold their scale in different cores, as a left- and a right-orthogonal T3 do: rounding errors then grow
        like ``eps ||x||**2``. :py:meth:`allclose` does not;
        :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_even_out` on both first is the remedy.

        For corewise norm, see :func:`t3toolbox.backend.base.corewise.corewise_norm`

        Parameters
        ----------
        use_orthogonalization: bool, optional
            If True, compute norm by orthogonalizing (more stable).
            If False, compute norm with conventional zippering (faster, more suited for automatic differentiation).
            Default: ``use_orthogonalization=True``.

        Returns
        -------
        result: scalar or NDArray
            Hilbert-Schmidt (Frobenius) norm of Tucker tensor train, ||x||_HS.
            If stacked, ``result.shape=self.stack_shape``. Otherwise, result is scalar.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.__sub__`
        :py:meth:`.TuckerTensorTrain.__neg__`
        :py:meth:`.TuckerTensorTrain.__mul__`
        :py:meth:`.TuckerTensorTrain.inner`
        :py:meth:`.TuckerTensorTrain.sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,2))
        >>> print(np.allclose(x.norm(), np.linalg.norm(x.to_dense())))
        True

        Stacked -- ``norm()`` returns an array of shape ``stack_shape``, one norm per slice:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,2), stack_shape=(2,3))
        >>> norms_x = x.norm(use_orthogonalization=True)
        >>> print(norms_x.shape)
        (2, 3)
        >>> x_dense = x.to_dense()
        >>> norms_x_dense = np.sqrt(np.sum(x_dense**2, axis=(-3,-2,-1)))
        >>> print(np.allclose(norms_x, norms_x_dense))
        True
        """
        match_types(TuckerTensorTrain.norm, locals())
        return ragged_linalg.t3_norm(self.data, use_orthogonalization, left_boundary, right_boundary)

    def sum(
            self,
            axis: Union[int, Sequence[int], None] = None,  # modes to sum (None -> all)

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Union[
        Annotated[
            'TuckerTensorTrain',
            Spec(properties='squashed if self'),
            Spec(name='tucker_cores', len='e', elm_shape='C+(m[i], M[i])'),
            Spec(name='tt_cores',     len='e', elm_shape='C+(q[i], m[i], q[i+1])')
        ],  # some modes kept: a T3 over the e modes kept
        Annotated[NDArray, Spec(shape='C+[(r[0],)]+[(r[d],)]')],  # all modes summed
    ]:
        """Sum over one or more axes of TuckerTensorTrain.

        The sum is defined with respect to the dense tensor *represented* by the TuckerTensorTrain.

        Boundary legs (:doc:`/boundary_legs`): a full sum closes each leg as given and keeps an open leg
        (``None``) as an axis, the last axes of the result, left before right. A partial sum returns a T3:
        a closing array is contracted into the end core, while ``'ones'`` and ``None`` leave the leg as it is.

        For corewise norm, see :func:`t3toolbox.backend.base.corewise.corewise_norm`

        If all axes are summed over, returns NDArray or scalar, depending on whether or not self is stacked.
        If at least one axis is not summed over, returns TuckerTensorTrain.

        Parameters
        ----------
        axis: int or Sequence[int], optional
            If ``int``, sum over index specified by ``axis`.
            If ``Sequence[int]``, sum over all indices in ``axis``.
            If None (default), sum over all axes.

        Returns
        -------
        result: scalar or NDArray or TuckerTensorTrain
            Sum of tensor over specified axes.
            Case 1a: ``axis`` is None or ``axis`` contains all indices ``1,dots,d`` and self is not stacked: ``result`` is scalar.
            Case 1b: ``axis`` is None or ``axis`` contains all axes ``1,...,d`` and self is stacked: ``result`` is NDArray and ``result.shape=self.stack_shape``.
            Case 2: ``axis`` is ``int``, or ``axis`` is ``Sequence[int]``, and ``axis`` is missing at least ine index from ``1,...,d``: ``result`` is TuckerTensorTrain.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.__sub__`
        :py:meth:`.TuckerTensorTrain.__neg__`
        :py:meth:`.TuckerTensorTrain.__mul__`
        :py:meth:`.TuckerTensorTrain.inner`
        :py:meth:`.TuckerTensorTrain.norm`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10,11,12,13), (7,8,9,10), (2,3,4,3,1), (2,3))
        >>> S = x.sum()                         # all free axes summed -> ndarray over the stack
        >>> dense_x = x.to_dense()
        >>> non_stack_axes = (2,3,4,5)
        >>> print(np.allclose(S, dense_x.sum(axis=non_stack_axes)))
        True
        >>> print(type(S))
        <class 'numpy.ndarray'>
        >>> print(S.shape)
        (2, 3)

        Axis is a tuple of ints:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10,11,12,13), (7,8,9,10), (2,3,4,3,1), (2,3))
        >>> axis = (1,3)
        >>> S = x.sum(axis=axis)                # some axes kept -> TuckerTensorTrain
        >>> dense_x = x.to_dense()
        >>> shifted_axis = tuple(ii + len(x.stack_shape) for ii in axis)
        >>> print(np.allclose(S.to_dense(), dense_x.sum(axis=shifted_axis)))
        True
        >>> print(type(S))
        <class 't3toolbox.tucker_tensor_train.TuckerTensorTrain'>
        >>> print(S.shape)
        (10, 12)
        >>> print(S.stack_shape)
        (2, 3)

        Axis is int:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10,11,12,13), (7,8,9,10), (2,3,4,3,1), (2,3))
        >>> axis = 1
        >>> S = x.sum(axis=axis)
        >>> dense_x = x.to_dense()
        >>> shifted_axis = axis + len(x.stack_shape)
        >>> print(np.allclose(S.to_dense(), dense_x.sum(axis=shifted_axis)))
        True
        >>> print(type(S))
        <class 't3toolbox.tucker_tensor_train.TuckerTensorTrain'>
        >>> print(S.shape)
        (10, 12, 13)
        >>> print(S.stack_shape)
        (2, 3)
        """
        match_types(TuckerTensorTrain.sum, locals())
        result = ragged_operations.t3_sum(self.data, axis, left_boundary, right_boundary)
        if isinstance(result, Sequence):
            result = TuckerTensorTrain(*result)
        return result

    def sum_stack(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: sum over all stack axes
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='S+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='S+(q[i], m[i], q[i+1])')
    ]:  # S what is kept of C; m[i] = k n[i], q[i] = k r[i], k the elements summed
        '''Sum the tensors represented by a stacked TuckerTensorTrain over one or more stack axes.

        This is the genuine *tensor* sum: the result represents the sum of the dense tensors over
        the chosen stack axes,

            ``result.to_dense() = self.to_dense().sum(axis=stack axes)``.

        The summed-over stack axes are removed; any remaining stack axes are kept.
        For a corewise sum of the core arrays instead, see :py:meth:`.sum_stack_corewise`.

        The result is the direct sum of the chains over the stack, as for ``+``: every Tucker and TT
        rank, the two boundary legs included, is multiplied by the summed stack size ``S``. Closed with
        ones it is the sum of the tensors closed with ones; :py:meth:`squash_tails` makes its boundary
        legs size 1. See :doc:`/boundary_legs`.

        .. warning::
            Ranks grow (this is the ``S``-fold generalization of :py:meth:`__add__`, which is the
            ``S=2`` case). Follow with :py:meth:`t3svd` to truncate the ranks if needed.

        Parameters
        ----------
        axis: int or Sequence[int], optional
            Stack axis or axes to sum over, indexed within ``stack_shape``.
            Default (``axis=None``): sum over all stack axes (the result is unstacked).

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train representing the sum over the chosen stack axes.
            Its ``stack_shape`` consists of the un-summed stack axes.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.sum`
        :py:meth:`.TuckerTensorTrain.sum_stack_corewise`
        :py:meth:`.TuckerTensorTrain.__add__`
        :py:meth:`.TuckerTensorTrain.t3svd`

        Examples
        --------
        Sum over all stack axes (the result is unstacked):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4,5,6), (2,3,2), (1,2,2,1), stack_shape=(3,))
        >>> y = x.sum_stack()
        >>> print(y.stack_shape)
        ()
        >>> print(np.allclose(y.to_dense(), x.to_dense().sum(axis=0)))
        True

        Ranks grow by the summed stack size (here ``S=3``):

        >>> print(x.tucker_ranks, '->', y.tucker_ranks)
        (2, 3, 2) -> (6, 9, 6)
        >>> print(x.tt_ranks, '->', y.tt_ranks)         # the boundary legs too
        (1, 2, 2, 1) -> (3, 6, 6, 3)

        Sum over one of several stack axes (the rest are kept):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4,5,6), (2,3,2), (1,2,2,1), stack_shape=(2,3))
        >>> y = x.sum_stack(axis=0)
        >>> print(y.stack_shape)
        (3,)
        >>> print(np.allclose(y.to_dense(), x.to_dense().sum(axis=0)))
        True
        '''
        return TuckerTensorTrain(*ragged_linalg.t3_sum_stack(self.data, axis=axis))

    def sum_stack_corewise(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: sum over all stack axes
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self'),
        Spec(name='tucker_cores', len='d', elm_shape='S+(n[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='S+(r[i], n[i], r[i+1])')
    ]:  # S what is kept of C
        '''Sum the *core arrays* of a stacked TuckerTensorTrain over one or more stack axes.

        This is a corewise sum: the Tucker and TT core arrays are summed directly along the chosen
        stack axes (see :py:func:`t3toolbox.backend.base.corewise.corewise_sum`). Because a Tucker tensor train
        is multilinear in its cores, this is generally **not** the tensor sum of the represented
        tensors (for that, use :py:meth:`.TuckerTensorTrain.sum_stack`). It is useful when the cores carry an additive
        structure of their own (e.g. stacked tangent-vector coordinates), and it leaves ranks unchanged.

        Parameters
        ----------
        axis: int or Sequence[int], optional
            Stack axis or axes to sum over, indexed within ``stack_shape``.
            Default (``axis=None``): sum over all stack axes (the result is unstacked).

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train whose cores are the corewise sums over the chosen stack axes.
            Tucker and TT ranks are unchanged; its ``stack_shape`` consists of the un-summed stack axes.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.sum_stack`
        :py:func:`t3toolbox.backend.base.corewise.corewise_sum`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.backend.base.corewise as cw
        >>> x = t3.TuckerTensorTrain.randn((4,5,6), (2,3,2), (1,2,2,1), stack_shape=(2,3))
        >>> y = x.sum_stack_corewise(axis=0)
        >>> print(y.stack_shape)
        (3,)
        >>> print(y.ranks) # ranks are unchanged
        ((2, 3, 2), (1, 2, 2, 1))
        >>> tucker_cores2 = tuple(B.sum(axis=0) for B in x.tucker_cores)
        >>> tt_cores2 = tuple(G.sum(axis=0) for G in x.tt_cores)
        >>> print(cw.corewise_norm(cw.corewise_sub((tucker_cores2, tt_cores2), y.data)))
        0.0
        '''
        return TuckerTensorTrain(*corewise.corewise_stack_sum(self.data, axis, len(self.stack_shape)))


    ##########################################
    ########    Orthogonalization    #########
    ##########################################

    def down_svd_tucker_core(
            self,
            ii:        int,                     # which Tucker core to orthogonalize
            min_rank:  Optional[int] = None,    # a floor on the kept rank k
            max_rank:  Optional[int] = None,    # a cap on the kept rank k
            rtol:      Optional[float] = None,  # requires C = ()
            atol:      Optional[float] = None,  # requires C = ()
    ) -> Tuple[
        Annotated[
            'TuckerTensorTrain',
            Spec(properties='squashed if self'),
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')
        ],  # new_x; m[i] = n[i] but at mode ii
        Annotated[NDArray, Spec(name='singular values', shape='C+(k,)')],  # k = m[ii]
    ]:
        '''Compute SVD of ith tucker core and contract non-orthogonal factor into the TT-core above.

        Parameters
        ----------
        ii: int
            index of TT core to SVD
        min_rank: int, optional
            Minimum rank for truncation. Default (``None``): no minimum rank.
        max_rank: int, optional
            Maximum rank for truncation. Default (``None``): no maximum rank.
        rtol: float, optional
            Relative tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``rtol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``rtol=None``.
        atol: float, optional
            Absolute tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``atol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``atol=None``.

        Returns
        -------
        new_x: TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with ith tucker core down orthogonal.
            I.e., ``np.einsum('...io,jo->...ij', B, B) = (stacked) identity matrix``, where ``B=new_x.tucker_cores[ii]``.
            May have different ith Tucker rank.
        ss: NDArray
            Singular values of ith Tucker core.
            ``ss[ii].shape = new_x.stack_shape + new_x.tucker_ranks[ii]``.

        Raises
        ------
        ValueError
            If this TuckerTensorTrain is stacked and ``rtol`` or ``atol`` are not ``None``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.left_svd_tt_core`
        :py:meth:`.TuckerTensorTrain.right_svd_tt_core`
        :py:meth:`.TuckerTensorTrain.up_svd_tt_core`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> ind = 1
        >>> x2, ss = x.down_svd_tucker_core(ind)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> tucker_cores2, tt_cores2 = x2.data
        >>> rank = len(ss)
        >>> B = tucker_cores2[ind]
        >>> print(bool(np.linalg.norm(B @ B.T - np.eye(rank)) < 1e-12)) # Tucker core is (down) orthogonal
        True
        '''
        result = ragged_orthogonalization.t3_down_svd_tucker_core(
            self.data, ii, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )
        return TuckerTensorTrain(*result[0]), result[1]

    def left_svd_tt_core(
            self,
            ii:        int,                     # which tt core to orthogonalize
            min_rank:  Optional[int] = None,    # a floor on the kept rank k
            max_rank:  Optional[int] = None,    # a cap on the kept rank k
            rtol:      Optional[float] = None,  # requires C = ()
            atol:      Optional[float] = None,  # requires C = ()

            right_boundary: Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Tuple[
        Annotated[
            'TuckerTensorTrain',
            Spec(properties='squashed if self'),
            Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')
        ],  # new_x; q[i] = r[i] but at bond ii+1
        Annotated[NDArray, Spec(name='singular values', shape='C+(k,)')],  # k = q[ii+1]
    ]:
        '''Compute SVD of ith TT-core left unfolding and contract non-orthogonal factor into the TT-core to the right.

        Parameters
        ----------
        ii: int
            index of TT core to SVD
        min_rank: int, optional
            Minimum rank for truncation. Default (``None``): no minimum rank.
        max_rank: int, optional
            Maximum rank for truncation. Default (``None``): no maximum rank.
        rtol: float, optional
            Relative tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``rtol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``rtol=None``.
        atol: float, optional
            Absolute tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``atol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``atol=None``.
        right_boundary: NDArray or 'ones', optional
            Read only at the last core (``ii = d-1``), where the factor ``S V^T`` is contracted with this
            vector: the result closed with ones is this train closed with it. ``None`` raises there, since
            an open leg cannot take the factor. See :doc:`/boundary_legs`.

        Returns
        -------
        new_x: TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with ith TT-core orthogonal.
            I.e., ``einsum('...iaj,...iak->...jk', G, G) = (stacked) identity matrix``, where ``G=new_x.tt_cores[ii]``.
            May have different (i+1)th TT rank.
        ss: NDArray
            Singular values of prior ith TT-core left unfolding.
            ``ss.shape = new_x.stack_shape + (new_x.tt_ranks[ii+1],)``.

        Raises
        ------
        ValueError
            If this TuckerTensorTrain is stacked and ``rtol`` or ``atol`` are not ``None``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.down_svd_tucker_core`
        :py:meth:`.TuckerTensorTrain.right_svd_tt_core`
        :py:meth:`.TuckerTensorTrain.up_svd_tt_core`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> ind = 1
        >>> x2, ss = x.left_svd_tt_core(ind)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> tucker_cores2, tt_cores2 = x2.data
        >>> G = tt_cores2[ind]
        >>> print(bool(np.linalg.norm(np.einsum('iaj,iak->jk', G, G) - np.eye(G.shape[2])) < 1e-12)) # TT-core is left-orthogonal
        True
        '''
        match_types(TuckerTensorTrain.left_svd_tt_core, locals())
        result = ragged_orthogonalization.t3_left_svd_tt_core(
            self.data, ii, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
            right_boundary=right_boundary,
        )
        return TuckerTensorTrain(*result[0]), result[1]

    def right_svd_tt_core(
            self,
            ii:        int,                     # which tt core to orthogonalize
            min_rank:  Optional[int] = None,    # a floor on the kept rank k
            max_rank:  Optional[int] = None,    # a cap on the kept rank k
            rtol:      Optional[float] = None,  # requires C = ()
            atol:      Optional[float] = None,  # requires C = ()

            left_boundary: Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
    ) -> Tuple[
        Annotated[
            'TuckerTensorTrain',
            Spec(properties='squashed if self'),
            Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')
        ],  # new_x; q[i] = r[i] but at bond ii
        Annotated[NDArray, Spec(name='singular values', shape='C+(k,)')],  # k = q[ii]
    ]:
        '''Compute SVD of ith TT-core right unfolding and contract non-orthogonal factor into the TT-core to the left.

        Parameters
        ----------
        ii: int
            index of TT core to SVD
        min_rank: int, optional
            Minimum rank for truncation. Default (``None``): no minimum rank.
        max_rank: int, optional
            Maximum rank for truncation. Default (``None``): no maximum rank.
        rtol: float, optional
            Relative tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``rtol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``rtol=None``.
        atol: float, optional
            Absolute tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``atol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``atol=None``.
        left_boundary: NDArray or 'ones', optional
            Read only at the first core (``ii = 0``), where the factor ``U S`` is contracted with this
            vector: the result closed with ones is this train closed with it. ``None`` raises there, since
            an open leg cannot take the factor. See :doc:`/boundary_legs`.

        Returns
        -------
        new_x: TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with ith TT-core orthogonal.
            I.e., ``einsum('...iaj,...kaj->...ik', G, G) = (stacked) identity matrix``, where ``G=new_tt_cores[ii]``.
            May have different ith TT rank.
        ss: NDArray
            Singular values of prior ith TT-core right unfolding.
            ``ss.shape = new_x.stack_shape + (new_x.tt_ranks[ii],)``.

        Raises
        ------
        ValueError
            If this TuckerTensorTrain is stacked and ``rtol`` or ``atol`` are not ``None``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.down_svd_tucker_core`
        :py:meth:`.TuckerTensorTrain.left_svd_tt_core`
        :py:meth:`.TuckerTensorTrain.up_svd_tt_core`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> ind = 1
        >>> x2, ss = x.right_svd_tt_core(ind)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> tucker_cores2, tt_cores2 = x2.data
        >>> G = tt_cores2[ind]
        >>> print(bool(np.linalg.norm(np.einsum('iaj,kaj->ik', G, G) - np.eye(G.shape[0])) < 1e-12)) # TT-core is right orthogonal
        True
        '''
        match_types(TuckerTensorTrain.right_svd_tt_core, locals())
        result = ragged_orthogonalization.t3_right_svd_tt_core(
            self.data, ii, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
            left_boundary=left_boundary,
        )
        return TuckerTensorTrain(*result[0]), result[1]

    def up_svd_tt_core(
            self,
            ii:        int,                     # which tt core to orthogonalize
            min_rank:  Optional[int] = None,    # a floor on the kept rank k
            max_rank:  Optional[int] = None,    # a cap on the kept rank k
            rtol:      Optional[float] = None,  # requires C = ()
            atol:      Optional[float] = None,  # requires C = ()
    ) -> Tuple[
        Annotated[
            'TuckerTensorTrain',
            Spec(properties='squashed if self'),
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')
        ],  # new_x; m[i] = n[i] but at mode ii
        Annotated[NDArray, Spec(name='singular values', shape='C+(k,)')],  # k = m[ii]
    ]:
        '''Compute SVD of ith TT-core matricization and contract non-orthogonal factor down into the tucker core below.

        Parameters
        ----------
        ii: int
            index of TT core to SVD
        min_rank: int, optional
            Minimum rank for truncation. Default (``None``): no minimum rank.
        max_rank: int, optional
            Maximum rank for truncation. Default (``None``): no maximum rank.
        rtol: float, optional
            Relative tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``rtol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``rtol=None``.
        atol: float, optional
            Absolute tolerance for truncation (in Hilbert-Schmidt/Frobenius norm).
            Default (``None``): no ``atol`` truncation.
            If this TuckerTensorTrain is stacked, requires ``atol=None``.

        Returns
        -------
        new_x: TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with ith TT-core up orthogonal.
            I.e., ``einsum('...iaj,...ibj->...ab', G, G) = (stacked) identity matrix``, where ``G=new_tt_cores[ii]``.
            May have different ith Tucker rank.
        ss: NDArray
            ``ss.shape = new_x.stack_shape + (new_x.tucker_ranks[ii],)``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.down_svd_tucker_core`
        :py:meth:`.TuckerTensorTrain.left_svd_tt_core`
        :py:meth:`.TuckerTensorTrain.up_svd_tt_core`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> ind = 1
        >>> x2, ss = x.up_svd_tt_core(ind)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> tucker_cores2, tt_cores2 = x2.data
        >>> G = tt_cores2[ind]
        >>> print(bool(np.linalg.norm(np.einsum('iaj,ibj->ab', G, G) - np.eye(G.shape[1])) < 1e-12)) # TT-core is up orthogonal
        True
        '''
        result = ragged_orthogonalization.t3_up_svd_tt_core(
            self.data, ii, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )
        return TuckerTensorTrain(*result[0]), result[1]

    ####

    def orthogonalize_relative_to_tucker_core(
            self,
            ii: int,  # the Tucker core kept non-orthogonal; negatives count from the end
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='orthogonal(tucker[ii]), minimal ranks if self, squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # q[0] = r[0], q[d] = r[d]
        '''Orthogonalize cores in the TuckerTensorTrain relative to the ith Tucker core.

        - ith Tucker core is not orthogonalized
        - All other Tucker cores are down orthogonalized.
        - TT-cores to the left are left orthogonalized.
        - TT-core directly above is up orthogonalized.
        - TT-cores to the right are right orthogonalized.

        Parameters
        ----------
        ii: int
            index of tucker core that is not orthogonalized

        Returns
        -------
        TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but orthogonalized relative to the ith Tucker core.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.orthogonalize_relative_to_tt_core`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> x2 = x.orthogonalize_relative_to_tucker_core(1)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> ((B0, B1, B2), (G0, G1, G2)) = x2.data
        >>> X = np.einsum('xi,axb,byc,czd,zk->iyk', B0, G0, G1, G2, B2) # Contraction of everything except B1
        >>> print(bool(np.linalg.norm(np.einsum('iyk,iwk->yw', X, X) - np.eye(B1.shape[0])) < 1e-12)) # Complement of B1 is orthogonal
        True

        Example where first and last TT-ranks are not 1:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,2))
        >>> x2 = x.orthogonalize_relative_to_tucker_core(0)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> ((B0, B1, B2), (G0, G1, G2)) = x2.data
        >>> X = np.einsum('yj,zk,axb,byc,czd->axjkd', B1, B2, G0, G1, G2) # Contraction of everything except B0
        >>> print(bool(np.linalg.norm(np.einsum('axjkd,ayjkd->xy', X, X) - np.eye(B0.shape[0])) < 1e-12)) # Complement of B0 is orthogonal
        True
        '''
        return TuckerTensorTrain(*ragged_orthogonalization.t3_orthogonalize_relative_to_tucker_core(
            self.data, ii,
        ))

    def orthogonalize_relative_to_tt_core(
            self,
            ii: int,  # the TT core kept non-orthogonal; negatives count from the end
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='orthogonal(tt[ii]), minimal ranks if self, squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # m[i] = min(n[i], N[i]); q[0] = r[0], q[d] = r[d]
        '''Orthogonalize cores in the TuckerTensorTrain relative to the ith TT-core.

        - All Tucker cores are down orthogonalized.
        - TT-cores to the left are left orthogonalized.
        - ith TT-core is not orthogonalized.
        - TT-cores to the right are right orthogonalized.

        Parameters
        ----------
        ii: int
            index of TT-core that is not orthogonalized

        Returns
        -------
        TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but orthogonalized relative to the ith TT-core.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.orthogonalize_relative_to_tucker_core`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> x2 = x.orthogonalize_relative_to_tt_core(1)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> ((B0, B1, B2), (G0, G1, G2)) = x2.data
        >>> XL = np.einsum('axb,xi -> aib', G0, B0) # Everything to the left of G1
        >>> print(bool(np.linalg.norm(np.einsum('aib,aic->bc', XL, XL) - np.eye(G1.shape[0])) < 1e-12)) # Left subtree is left orthogonal
        True
        >>> print(bool(np.linalg.norm(np.einsum('xi,yi->xy', B1, B1) - np.eye(G1.shape[1])) < 1e-12)) # Core below G1 is down orthogonal
        True
        >>> XR = np.einsum('axb,xi->aib', G2, B2) # Everything to the right of G1
        >>> print(bool(np.linalg.norm(np.einsum('aib,cib->ac', XR, XR) - np.eye(G1.shape[2])) < 1e-12)) # Right subtree is right orthogonal
        True

        Example where first and last TT-ranks are not 1:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,2))
        >>> x2 = x.orthogonalize_relative_to_tt_core(0)
        >>> print(np.allclose(x.to_dense(), x2.to_dense())) # Tensor unchanged
        True
        >>> ((B0, B1, B2), (G0, G1, G2)) = x2.data
        >>> XR = np.einsum('yi,zj,byc,czd->bijd', B1, B2, G1, G2) # Everything to the right of G0
        >>> print(bool(np.linalg.norm(np.einsum('bijd,cijd->bc', XR, XR) - np.eye(G0.shape[2])) < 1e-12)) # Right subtree is right orthogonal
        True
        '''
        return TuckerTensorTrain(*ragged_orthogonalization.t3_orthogonalize_relative_to_tt_core(
            self.data, ii,
        ))

    def down_orthogonalize_tucker_cores(
        self,
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')
    ]:  # m[i] = min(n[i], N[i])
        """Orthogonalize Tucker cores downwards, pushing remainders onto TT cores above.

        Returns
        -------
        TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with all Tucker cores down orthogonal.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.up_orthogonalize_tt_cores`
        :py:meth:`.TuckerTensorTrain.left_orthogonalize_tt_cores`
        :py:meth:`.TuckerTensorTrain.right_orthogonalize_tt_cores`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> x_orth = x.down_orthogonalize_tucker_cores()
        >>> print(bool((x - x_orth).norm() < 1e-11)) # represents the same tensor
        True
        >>> ind = 1
        >>> B = x_orth.data[0][ind]
        >>> print(bool(np.linalg.norm(B @ B.T - np.eye(B.shape[0])) < 1e-12)) # Tucker core is down orthogonal
        True

        Stacked -- ``norm()`` returns a per-stack array; orthogonality holds on every slice:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1), stack_shape=(2,3))
        >>> x_orth = x.down_orthogonalize_tucker_cores()
        >>> print(bool(np.max((x - x_orth).norm()) < 1e-11)) # same tensor on every stack slice
        True
        >>> ind = 1
        >>> B = x_orth.data[0][ind]
        >>> BtB = np.einsum('abio,abjo->abij',B,B)
        >>> errs = [[np.linalg.norm(BtB[ii,jj] - np.eye(BtB.shape[-1])) for jj in range(3)] for ii in range(2)]
        >>> print(bool(np.max(errs) < 1e-12))
        True
        """
        return TuckerTensorTrain(*ragged_orthogonalization.t3_down_orthogonalize_tucker_cores(self.data))

    def up_orthogonalize_tt_cores(
        self,
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')
    ]:  # m[i] = min(r[i] r[i+1], n[i])
        """Up orthogonalize TT cores, pushing remainders onto Tucker cores below.

        Returns
        -------
        TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with all TT cores up orthogonal.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.down_orthogonalize_tucker_cores`
        :py:meth:`.TuckerTensorTrain.left_orthogonalize_tt_cores`
        :py:meth:`.TuckerTensorTrain.right_orthogonalize_tt_cores`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> x_orth = x.up_orthogonalize_tt_cores()
        >>> print(bool((x - x_orth).norm() < 1e-11)) # represents the same tensor
        True
        >>> ind = 1
        >>> G = x_orth.data[1][ind]
        >>> print(bool(np.linalg.norm(np.einsum('iaj,ibj->ab',G,G)-np.eye(G.shape[1])) < 1e-12)) # TT core is up orthogonal
        True

        Stacked -- ``norm()`` returns a per-stack array; orthogonality holds on every slice:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1), stack_shape=(2,3))
        >>> x_orth = x.up_orthogonalize_tt_cores()
        >>> print(bool(np.max((x - x_orth).norm()) < 1e-11)) # same tensor on every stack slice
        True
        >>> ind = 1
        >>> G = x_orth.data[1][ind]
        >>> GdG = np.einsum('xyaib,xyajb->xyij',G,G)
        >>> errs = [[np.linalg.norm(GdG[ii,jj] - np.eye(GdG.shape[-1])) for jj in range(3)] for ii in range(2)]
        >>> print(bool(np.max(errs) < 1e-12))
        True
        """
        return TuckerTensorTrain(
            *ragged_orthogonalization.t3_up_orthogonalize_tt_cores(self.data),
        )

    def left_orthogonalize_tt_cores(
        self,
        return_coordinate_cores: bool = False,
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')
    ]:  # q[i] <= r[i], q[0] = r[0], q[d] = r[d]; with return_coordinate_cores, (it, the coordinate cores)
        """Left orthogonalize the TT cores, possibly returning coordinate cores as well.

        Parameters
        ----------
        return_coordinate_cores: bool, optional
            If True, also return each TT core just before it is orthogonalized. Default: ``return_coordinate_cores=False``.
            Used to construct coordinate cores when converting a TuckerTensorTrain to frame-coordinate format.

        Returns
        -------
        new_x: TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with all TT cores but the last left orthogonal.
        var_cores: Tuple[NDArray,...], optional
            TT cores just before they are orthogonalized. Only returned if ``return_coordinate_cores=True``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.down_orthogonalize_tucker_cores`
        :py:meth:`.TuckerTensorTrain.up_orthogonalize_tt_cores`
        :py:meth:`.TuckerTensorTrain.right_orthogonalize_tt_cores`

        Examples
        --------

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> x_orth = x.left_orthogonalize_tt_cores()
        >>> print(bool((x - x_orth).norm() < 1e-11)) # represents the same tensor
        True
        >>> ind = 1
        >>> G = x_orth.data[1][ind]
        >>> print(bool(np.linalg.norm(np.einsum('iaj,iak->jk',G,G)-np.eye(G.shape[2])) < 1e-12)) # TT core is left orthogonal
        True

        Stacked -- ``norm()`` returns a per-stack array; orthogonality holds on every slice:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1), stack_shape=(2,3))
        >>> x_orth = x.left_orthogonalize_tt_cores()
        >>> print(bool(np.max((x - x_orth).norm()) < 1e-11)) # same tensor on every stack slice
        True
        >>> ind = 1
        >>> G = x_orth.data[1][ind]
        >>> print(bool(np.linalg.norm(np.einsum('xyiaj,xyiak->xyjk',G,G)-np.eye(G.shape[-1])) < 1e-12))
        True
        """
        result = orth.tt_left_orthogonalize(
            self.tt_cores, return_coordinate_cores=return_coordinate_cores,
        )
        if return_coordinate_cores:
            return TuckerTensorTrain(self.tucker_cores, result[0]), result[1]
        else:
            return TuckerTensorTrain(self.tucker_cores, result)

    def right_orthogonalize_tt_cores(
        self,
        return_coordinate_cores: bool = False,
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')
    ]:  # q[i] <= r[i], q[0] = r[0], q[d] = r[d]; with return_coordinate_cores, (it, the coordinate cores)
        """Right orthogonalize the TT cores, possibly returning coordinate cores as well.

        Parameters
        ----------
        return_coordinate_cores: bool, optional
            If True, also return each TT core just before it is orthogonalized. Default: ``return_coordinate_cores=False``.
            Used to construct coordinate cores when converting a TuckerTensorTrain to frame-coordinate format.

        Returns
        -------
        new_x: TuckerTensorTrain
            New TuckerTensorTrain representing the same tensor, but with all TT cores but the first right orthogonal.
        var_cores: Tuple[NDArray,...], optional
            TT cores just before they are orthogonalized. Only returned if ``return_coordinate_cores=True``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.down_orthogonalize_tucker_cores`
        :py:meth:`.TuckerTensorTrain.up_orthogonalize_tt_cores`
        :py:meth:`.TuckerTensorTrain.left_orthogonalize_tt_cores`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> x_orth = x.right_orthogonalize_tt_cores()
        >>> print(bool((x - x_orth).norm() < 1e-11)) # represents the same tensor
        True
        >>> ind = 1
        >>> G = x_orth.data[1][ind]
        >>> print(bool(np.linalg.norm(np.einsum('iaj,kaj->ik',G,G)-np.eye(G.shape[0])) < 1e-12)) # TT core is right orthogonal
        True

        Stacked -- ``norm()`` returns a per-stack array; orthogonality holds on every slice:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1), stack_shape=(2,3))
        >>> x_orth = x.right_orthogonalize_tt_cores()
        >>> print(bool(np.max((x - x_orth).norm()) < 1e-11)) # same tensor on every stack slice
        True
        >>> ind = 1
        >>> G = x_orth.data[1][ind]
        >>> print(bool(np.linalg.norm(np.einsum('xyiaj,xykaj->xyik',G,G)-np.eye(G.shape[2])) < 1e-12))
        True
        """
        result = orth.tt_right_orthogonalize(
            self.tt_cores, return_coordinate_cores=return_coordinate_cores,
        )
        if return_coordinate_cores:
            return TuckerTensorTrain(self.tucker_cores, result[0]), result[1]
        else:
            return TuckerTensorTrain(self.tucker_cores, result)

    #######################################################
    ##########    Entries, Apply, and Probing    ##########
    #######################################################

    def entries(
            self,
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],  # one W exactly (not broadcast)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+C+[(r[0],)]+[(r[d],)]')]:
        '''Compute an entry (or multiple entries) of a Tucker tensor train.

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``None``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        This is the entry of the ``N0 x ... x N(d-1)`` tensor *represented* by the
        Tucker tensor train, even though this dense tensor is never formed.

        Parameters
        ----------
        self: TuckerTensorTrain
            Tucker tensor train with ``shape=(N0,...,N(d-1))``
        index: Sequence[NDArray]
            The grid points as numpy's multi-index: a tuple or a list of ``d`` integer arrays, all of one shape
            ``W`` (``idx_stack_shape``; not broadcast), ``index[i]`` the coordinates in mode ``i``. A member may be a
            Python integer for one entry. Every way of writing one (a grid, flat positions, random samples, a stack)
            is shown on the user guide's page on entries, applies and probes. For a tuple and an unstacked ``x`` the
            same object indexes the dense tensor: ``x.entries(idx)`` is ``x.to_dense()[idx]`` (not for a list: from numpy 1.23 a list is a fancy index along axis 0, and earlier versions read a list of
            arrays as a multi-index, with a ``FutureWarning``). numpy index semantics throughout (``entries`` and all
            three transposes agree): a negative index wraps. An out-of-range index raises under numpy but **clamps
            silently under jax** (gather semantics) -- validate indices yourself on the jax path.

        Returns
        -------
        :py:class:`.NDArray`
            Array of selected entries with ``shape=idx_stack_shape+t3_stack_shape`` (frame-inner: the
            index stack is outer, the T3 stack inner). A scalar for an unstacked T3 and a single index.

        Raises
        ------
        TypeError
            If ``index`` is one array (of shape ``(d,) + W``: pass ``tuple(index)``) or not a tuple or a list.
        ValueError
            If ``index`` has not ``d`` members, a member is not of an integer dtype (a bool included), or the members'
            shapes differ.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.apply`
        :py:meth:`.TuckerTensorTrain.probe`

        Examples
        --------

        Compute one entry, at a tuple of ``d`` integers:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> result = x.entries((9, 4, 7))
        >>> result2 = x.to_dense()[9, 4, 7]
        >>> print(np.allclose(result, result2))
        True

        Many entries at once: ``d`` integer arrays of one shape ``W``, entry ``w`` at ``(idx[0][w], idx[1][w],
        idx[2][w])``; the result has shape ``W``:

        >>> idx = (np.array([9, 0, 13]), np.array([4, 14, 2]), np.array([7, 15, 0]))     # W = (3,)
        >>> print(x.entries(idx).shape)
        (3,)
        >>> print(np.allclose(x.entries(idx), [x.to_dense()[idx[0][w], idx[1][w], idx[2][w]] for w in range(3)]))
        True

        The index is numpy's multi-index: for a tuple and an unstacked ``x``, ``x.entries(idx)`` and
        ``x.to_dense()[idx]`` take the same object, for example the grid points ``np.nonzero`` returns:

        >>> idx = np.nonzero(x.to_dense() > 3.0)                  # a tuple of 3 integer arrays, each of shape W
        >>> print(len(idx), x.entries(idx).shape == idx[0].shape)
        3 True
        >>> print(np.allclose(x.entries(idx), x.to_dense()[idx]))
        True

        One array of shape ``(d,) + W`` is not an index (``tuple`` makes it one):

        >>> rows = np.array([[9, 0], [4, 1], [7, 2]])            # (d,) + W, W = (2,)
        >>> x.entries(rows)                                      # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        TypeError: TuckerTensorTrain.entries: index must be a tuple or a list (one member per mode); ... pass tuple(index).
        >>> print(np.allclose(x.entries(tuple(rows)), x.to_dense()[tuple(rows)]))
        True

        With stacked index and stacked T3s -- output is frame-inner ``idx_stack_shape + t3_stack_shape``:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> choice = np.random.choice
        >>> t3_stack_shape = (2,3)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,2), t3_stack_shape)
        >>> idx_stack_shape = (4,5,1)
        >>> index = [choice(14, size=idx_stack_shape), choice(15, size=idx_stack_shape), choice(16, size=idx_stack_shape)]
        >>> entries = x.entries(index)
        >>> print(entries.shape)               # frame-inner: idx stack (4,5,1) outer, T3 stack (2,3) inner
        (4, 5, 1, 2, 3)
        >>> ii, jj = 1, 2          # T3 stack index (inner)
        >>> ll, mm, nn =  3, 2, 0  # index stack (outer)
        >>> entry_ij_lmn = entries[ll,mm,nn, ii,jj]
        >>> x_ij_dense = x.to_dense()[ii,jj]
        >>> index_lmk = (index[0][ll,mm,nn], index[1][ll,mm,nn], index[2][ll,mm,nn])
        >>> entry_ij_lmn_true = x_ij_dense[index_lmk]
        >>> print(np.allclose(entry_ij_lmn, entry_ij_lmn_true))
        True

        Differentiable / jit-able under jax -- jit gives the same value as the eager call:

        >>> import numpy as np
        >>> import jax
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> get_entry_123 = lambda x: x.entries((1,2,3))
        >>> A = t3.TuckerTensorTrain.randn((10,10,10),(5,5,5),(1,4,4,1)).to_jax()
        >>> a123 = get_entry_123(A)
        >>> a123_jit = jax.jit(get_entry_123)(A)        # jit compile, then call
        >>> print(np.allclose(a123, a123_jit))
        True

        ``jax.grad`` differentiates through the cores; the directional derivative matches a finite difference:

        >>> import numpy as np
        >>> import jax
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.backend.base.corewise as cw
        >>> jax.config.update("jax_enable_x64", True)   # double precision for the finite difference
        >>> np.random.seed(0)
        >>> get_entry_123 = lambda x: x.entries((1,2,3))
        >>> A0 = t3.TuckerTensorTrain.randn((10,10,10),(5,5,5),(1,4,4,1), use_jax=True)
        >>> f0 = get_entry_123(A0)
        >>> G0 = jax.grad(get_entry_123)(A0)            # gradient w.r.t. the cores
        >>> dA = t3.TuckerTensorTrain.randn((10,10,10),(5,5,5),(1,4,4,1), use_jax=True)
        >>> df = cw.corewise_dot(dA.data, G0.data)      # sensitivity in direction dA
        >>> s = 1e-7
        >>> A1 = cw.corewise_add(A0.data, cw.corewise_scale(dA.data, s)) # A1 = A0 + s*dA
        >>> df_diff = (get_entry_123(t3.TuckerTensorTrain(*A1)) - f0) / s # finite difference
        >>> print(bool(np.allclose(df, df_diff, rtol=1e-5)))
        True
        >>> jax.config.update("jax_enable_x64", False)  # restore the default (no leak into later doctests)
        '''
        match_types(TuckerTensorTrain.entries, locals(), notes=packing._notes('ragged', None, index=index))
        return entries.t3_entries(self.data, index, left_boundary=left_boundary, right_boundary=right_boundary)

    def apply(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r[0],)]+[(r[d],)]')]:
        '''Contract a Tucker tensor train with vectors in all indices.

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``None``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        Parameters
        ----------
        self: TuckerTensorTrain
            Tucker tensor train with ``shape=(N0,...,N(d-1))``
        ww: Sequence[NDArray]
            Vectors to contract with indices of ``self``. ``len=d``, ``elm_shape=vec_stack_shape+(Ni,)``

        Returns
        -------
        NDArray or scalar
            Result of contracting ``self`` with the vectors in all indices. Scalar if ``ww``
            elements are vectors; ``NDArray`` with ``shape=vec_stack_shape+t3_stack_shape`` (frame-inner:
            vec stack outer, T3 stack inner) if ``ww`` elements are matrices and/or the T3 is stacked.

        Raises
        ------
        TypeError
            If ``ww`` is not a tuple or a list of ``d`` arrays (one packed array: use
            :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors` with ``self.shape``).
        ValueError
            If the vectors in ``ww`` are inconsistent with each other or with the Tucker tensor train.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.entries`
        :py:meth:`.TuckerTensorTrain.probe`

        Examples
        --------

        Apply to one set of vectors:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,1))
        >>> vecs = [np.random.randn(14), np.random.randn(15), np.random.randn(16)]
        >>> result = x.apply(vecs) # Contract x with vecs in all indices
        >>> result2 = np.einsum('ijk,i,j,k', x.to_dense(), vecs[0], vecs[1], vecs[2])
        >>> print(np.allclose(result, result2))
        True

        Apply to stacked vectors and stacked T3s (vectorized) -- output is frame-inner
        ``vec_stack_shape + t3_stack_shape``:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> stack_shape = (2,3)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,1), stack_shape)
        >>> vec_stack_shape = (4,5,1)
        >>> vecs = [randn(*(vec_stack_shape+(14,))), randn(*(vec_stack_shape+(15,))), randn(*(vec_stack_shape+(16,)))]
        >>> result = x.apply(vecs)
        >>> print(result.shape)                # frame-inner: vec stack (4,5,1) outer, T3 stack (2,3) inner
        (4, 5, 1, 2, 3)
        >>> ii, jj = 1, 2 # T3 stack index (inner)
        >>> ll, mm, nn =  3, 2, 0 # vectors stack index (outer)
        >>> result_ij_lmn = result[ll,mm,nn, ii,jj]
        >>> x_ij_dense = x.to_dense()[ii,jj]
        >>> vecs_lmn = [vecs[0][ll,mm,nn], vecs[1][ll,mm,nn], vecs[2][ll,mm,nn]]
        >>> result_ij_lmn_true = np.einsum('abc,a,b,c', x_ij_dense, *vecs_lmn)
        >>> print(np.allclose(result_ij_lmn, result_ij_lmn_true))
        True

        ``apply`` is differentiable under jax -- the directional derivative of the symmetric
        contraction ``u -> A(u,u,u)`` matches a finite difference:

        >>> import numpy as np
        >>> import jax
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> jax.config.update("jax_enable_x64", True)
        >>> np.random.seed(0)
        >>> A = t3.TuckerTensorTrain.randn((10,10,10),(5,5,5),(1,4,4,1)).to_jax()
        >>> apply_A_sym = lambda u: A.apply((u,u,u)) # symmetric apply (jax dispatch inferred from A)
        >>> u0 = np.random.randn(10)
        >>> Auuu0 = apply_A_sym(u0)
        >>> g0 = jax.grad(apply_A_sym)(u0) # gradient by automatic differentiation
        >>> du = np.random.randn(10)
        >>> dAuuu = np.dot(g0, du) # derivative in direction du
        >>> s = 1e-7
        >>> dAuuu_diff = (apply_A_sym(u0 + s*du) - Auuu0) / s # finite difference
        >>> print(bool(np.allclose(dAuuu, dAuuu_diff, rtol=1e-5)))
        True
        >>> jax.config.update("jax_enable_x64", False)  # restore the default (no leak into later doctests)
        '''
        s = match_types(TuckerTensorTrain.apply, locals(), given={'F': packing._box(order, 'TuckerTensorTrain.apply')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.apply')
        return apply.t3_apply(self.data, ww, order=order, left_boundary=left_boundary, right_boundary=right_boundary)

    def probe(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        Tuple[NDArray, ...], Spec(name='z', space='P⊗V_i*', len='d', elm_shape='F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]')
    ]:
        """Probe a TuckerTensorTrain.

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``None``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        Parameters
        ----------
        self: TuckerTensorTrain
            Tucker tensor train with ``shape=(N0,...,N(d-1))``
        ww: Sequence[NDArray]
            Vectors to probe ``self`` with ``len=d``, ``elm_shape=W+(Ni,)``

        Returns
        -------
        Sequence[:py:class:`NDArray`]
            Results of contracting ``self`` with the vectors in all but one index for all indices.
            Sequence of vectors if ``ww`` elements are vectors, and sequence of ``NDArray``s each
            with ``elm_shape=W+(Ni,)`` if ``ww`` elements are matrices.
        
        Raises
        ------
        TypeError
            If ``ww`` is not a tuple or a list of ``d`` arrays (one packed array: use
            :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors` with ``self.shape``).
        ValueError
            If the vectors in ``ww`` are inconsistent with each other or with the Tucker tensor train.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.entries`
        :py:meth:`.TuckerTensorTrain.apply`

        Examples
        --------

        Basic probing example:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10,11,12),(5,6,4),(2,3,4,2))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> zz = x.probe(ww)                    # contract all-but-one index, for each index
        >>> x_dense = x.to_dense()
        >>> zz0_true = np.einsum('abc,b,c', x_dense, ww[1], ww[2])
        >>> zz1_true = np.einsum('abc,a,c', x_dense, ww[0], ww[2])
        >>> zz2_true = np.einsum('abc,a,b', x_dense, ww[0], ww[1])
        >>> print(np.allclose(zz[0], zz0_true), np.allclose(zz[1], zz1_true), np.allclose(zz[2], zz2_true))
        True True True

        Probe with stacked vectors and stacked T3s -- each probe is frame-inner ``W + C + (Ni,)``:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> randn = np.random.randn
        >>> stack_shape = (2,3)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (2,3,2,1), stack_shape)
        >>> vstack_shape = (4,5,1)
        >>> ww = [randn(*(vstack_shape+(14,))), randn(*(vstack_shape+(15,))), randn(*(vstack_shape+(16,)))]
        >>> result = x.probe(ww)
        >>> print(result[0].shape)             # probe stack (4,5,1) outer, T3 stack (2,3) inner, then N0=14
        (4, 5, 1, 2, 3, 14)
        >>> ii, jj = 1, 2          # T3 (frame) stack index
        >>> ll, mm, nn =  3, 2, 0  # vector (probe) stack index
        >>> result_ij_lmn_0 = result[0][ll,mm,nn, ii,jj]
        >>> result_ij_lmn_1 = result[1][ll,mm,nn, ii,jj]
        >>> result_ij_lmn_2 = result[2][ll,mm,nn, ii,jj]
        >>> x_ij_dense = x.to_dense()[ii,jj]
        >>> result_ij_lmn_0_true = np.einsum('abc,b,c', x_ij_dense, ww[1][ll,mm,nn], ww[2][ll,mm,nn])
        >>> result_ij_lmn_1_true = np.einsum('abc,a,c', x_ij_dense, ww[0][ll,mm,nn], ww[2][ll,mm,nn])
        >>> result_ij_lmn_2_true = np.einsum('abc,a,b', x_ij_dense, ww[0][ll,mm,nn], ww[1][ll,mm,nn])
        >>> print(np.allclose(result_ij_lmn_0, result_ij_lmn_0_true))
        True
        >>> print(np.allclose(result_ij_lmn_1, result_ij_lmn_1_true))
        True
        >>> print(np.allclose(result_ij_lmn_2, result_ij_lmn_2_true))
        True

        **Input jets** (``order``): ``probe`` is evaluated along the line ``ww + s pp`` (or the plane
        ``ww + s pp + t qq``) and returns its Taylor coefficients in ``s`` (and ``t``), the jet axes outermost:

        >>> from t3toolbox.backend.sampling.jets import affine_jet
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ww, pp, qq = ([np.random.randn(7, N) for N in x.shape] for _ in range(3))   # W = (7,)
        >>> print([z.shape for z in x.probe(ww)])                                     # order=(): W + (Ni,)
        [(7, 4), (7, 5), (7, 6)]
        >>> print([z.shape for z in x.probe(affine_jet(ww, pp), (2,))])               # F + W + (Ni,), F = (3,)
        [(3, 7, 4), (3, 7, 5), (3, 7, 6)]
        >>> print([z.shape for z in x.probe(affine_jet(ww, pp, qq), (1, 1))])         # F = (2, 2)
        [(2, 2, 7, 4), (2, 2, 7, 5), (2, 2, 7, 6)]

        The trap: input jets given **without** ``order`` read their jet axis as one more sample axis. The call
        passes, and slot 1 is the probe at ``pp`` alone, not the first derivative along the line:

        >>> wrong = x.probe(affine_jet(ww, pp))                                       # W read as (2, 7)
        >>> right = x.probe(affine_jet(ww, pp), (1,))
        >>> print(wrong[0].shape, right[0].shape, bool(np.allclose(wrong[0][1], right[0][1])))
        (2, 7, 4) (2, 7, 4) False
        """
        s = match_types(TuckerTensorTrain.probe, locals(), given={'F': packing._box(order, 'TuckerTensorTrain.probe')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.probe')
        return probing.t3_probe(self.data, ww, order=order, left_boundary=left_boundary, right_boundary=right_boundary)

    @staticmethod
    def probe_ambient_transpose(
            ww:  Annotated[Sequence[NDArray], Spec(space='V_i', len='d', elm_shape='W+(N[i],)')],  # probe vectors
            c:   Annotated[Sequence[NDArray], Spec(space='V_i', len='d', elm_shape='W+C+(N[i],)')],

            sum_over_samples: bool = False,  # True: W folds into the CP rank
    ) -> Annotated[
        Tuple[NDArray, ...], Spec(name='CP factors', space='E*', len='d', elm_shape='[W if not sum_over_samples]+C+(R, N[i])')
    ]:  # R = d; with sum_over_samples, d times the number of samples
        """Ambient transpose of :py:meth:`probe`: back-project ``c`` into canonical (CP) factors.

        The probe counterpart of :py:meth:`apply_ambient_transpose` -- the literal adjoint of ``probe`` as a linear map
        on the full tensor space (one of **three** probe transposes; full taxonomy in ``docs/transposes.md``). ``probe``
        returns ``d`` vectors, so ``c`` (an element of ``Y``: ``V_i`` per mode and sample, with no metric) is ``d``
        vectors; the back-projection is the **rank-``d``** tensor ``sum_i (w0 (x) ... (x) c_i (x) ... (x) w_{d-1})``
        (``c_i`` in slot ``i``, probe vectors elsewhere), returned as **CP factors**. Frame-free. Realize a
        ``TuckerTensorTrain`` with :py:meth:`from_canonical`.

        The other two probe transposes are ``probe_corewise_transpose`` (gradient w.r.t. a frame's cores,
        for Adam / L-BFGS) and ``T3Frame.probe_transpose`` (a covector at a frame; the Riemannian gradient is its ``MANIFOLD.riesz``).

        ``sum_over_samples=False`` (the default) keeps the probe stack ``W`` (a ``W (+ C)`` stack of rank-``d`` CPs);
        ``True`` folds ``W`` into the CP rank (one rank-``d|W|`` CP, the ambient ``J^T c``), cheap as CP.

        Raises
        ------
        TypeError
            If ``ww`` is not a tuple or a list of ``d`` arrays (one packed array: use
            :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`); for probe, likewise ``c``.

        See Also
        --------
        probe
        apply_ambient_transpose
        probe_corewise_transpose
        from_canonical

        Examples
        --------
        Adjoint identity ``<probe_ambient_transpose(z, ww), x>_F == sum_i <z_i, x.probe(ww)_i>``:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> zt = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> T = t3.TuckerTensorTrain.from_canonical(t3.TuckerTensorTrain.probe_ambient_transpose(ww, c=zt))
        >>> lhs = float(np.sum(T.to_dense() * x.to_dense()))
        >>> rhs = float(sum(np.sum(z * p) for z, p in zip(zt, x.probe(ww))))
        >>> print(bool(abs(lhs - rhs) < 1e-9))
        True

        **The argument order** (changed in this release: the sample first, then ``c``). A call in the old order
        ``(c, ww)`` runs, since both are ``d`` vectors, and returns the transpose of a different problem. Checked
        against ``probe`` at the intended sample, ``<J^T c, y> = <c, y.probe(ww)>``:

        >>> y = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> lhs = float(sum(np.sum(a * b) for a, b in zip(zt, y.probe(ww))))
        >>> pair = lambda f: float(np.sum(t3.TuckerTensorTrain.from_canonical(f).to_dense() * y.to_dense()))
        >>> right = t3.TuckerTensorTrain.probe_ambient_transpose(ww, zt)      # the sample, then c
        >>> wrong = t3.TuckerTensorTrain.probe_ambient_transpose(zt, ww)      # the old order: runs, and is wrong
        >>> print(abs(lhs - pair(right)) < 1e-9 * abs(lhs), abs(lhs - pair(wrong)) < 1e-9 * abs(lhs))
        True False
        """
        match_types(TuckerTensorTrain.probe_ambient_transpose, locals(),
                    notes=packing._notes('ragged', None, jets=False, ww=ww, c=c))
        return probing.t3_probe_ambient_transpose(ww, c, sum_over_samples=sum_over_samples)

    def probe_corewise_transpose(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
            c: Annotated[
                Sequence[NDArray], Spec(space='P*⊗V_i', len='d', elm_shape='F+W+K+C+[(r[0],)]+(N[i],)+[(r[d],)]')
            ],

            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: W joins the stack

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'cv.T3CorewiseCotangent',
        Spec(name='coordinates.dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])'),
        Spec(name='coordinates.dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ]:
        """Corewise (non-manifold) transpose of :py:meth:`probe`: the derivative of ``⟨c, self.probe(ww)⟩`` in this
        tensor's cores, a covector of the core space.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        The probe counterpart of :py:meth:`apply_corewise_transpose`, which says what the three transposes are
        (``docs/transposes.md``). ``c`` is an element of ``Y`` (``P*⊗V_i`` per mode), paired with ``probe``'s output
        slot by slot, with no metric: for the gradient of a weighted least-squares fit pass ``batch.data_metric(r)``
        (or ``probe_data_metric``). ``sum_over_samples=True`` (the default) is the summed ``Jᵀc``; ``False`` keeps the
        probe stack ``W``.

        See Also
        --------
        probe
        probe_ambient_transpose
        apply_corewise_transpose

        Examples
        --------
        **The argument order** (changed in this release: the sample first, then ``c``, as everywhere in the library).
        ``c`` and the sample are both ``d`` vectors here, so a call in the old order ``(c, ww)`` runs, and returns the
        transpose of a different problem. Checked against the forward derivative at the intended sample,
        ``⟨c, J v⟩ = (Jᵀc)(v)``:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> v = t3m.COREWISE.randn(x)
        >>> ww, c = ([np.random.randn(3, N) for N in x.shape] for _ in range(2))
        >>> lhs = sum(float(np.sum(a * b)) for a, b in zip(c, x.probe_corewise_tangent(ww, v)))
        >>> right = x.probe_corewise_transpose(ww, c)                 # the sample, then c
        >>> wrong = x.probe_corewise_transpose(c, ww)                 # the old order: runs, and is wrong
        >>> print(type(right).__name__, abs(lhs - right.pair(v)) < 1e-12 * abs(lhs), abs(lhs - wrong.pair(v)) < 1e-12 * abs(lhs))
        T3CorewiseCotangent True False
        """
        s = match_types(TuckerTensorTrain.probe_corewise_transpose, locals(),
                        given={'F': packing._box(order, 'TuckerTensorTrain.probe_corewise_transpose')},
                        notes=packing._notes('ragged', None, ww=ww, c=c))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.probe_corewise_transpose')
        return cv.T3CorewiseCotangent(probing.t3_probe_corewise_transpose(self.data, ww, c, order=order,
                                                                          sum_over_samples=sum_over_samples,
                                                                          left_boundary=left_boundary,
                                                                          right_boundary=right_boundary))

    @staticmethod
    def apply_ambient_transpose(
            ww:  Annotated[Sequence[NDArray], Spec(space='V_i', len='d', elm_shape='W+(N[i],)')],  # apply vectors
            c:   Annotated[NDArray, Spec(space='ℝ', shape='W+C')],

            sum_over_samples: bool = False,  # True: W becomes the CP rank
    ) -> Annotated[
        Tuple[NDArray, ...], Spec(name='CP factors', space='E*', len='d', elm_shape='[W if not sum_over_samples]+C+(R, N[i])')
    ]:  # R = 1; with sum_over_samples, the number of samples
        """Ambient transpose of :py:meth:`apply`: back-project ``c`` into canonical (CP) factors.

        This is **one of three** transposes of ``apply`` -- make sure it is the one you want (full
        taxonomy and costs in ``docs/transposes.md``):

        - **ambient** (this method): the literal adjoint of ``apply`` viewed as a linear map on the
          *full tensor space*. Frame-free; the back-projection ``c * (w0 (x) ... (x) w_{d-1})`` is
          rank-1, returned as **CP factors** -- the natural type, since ``apply`` consumes one vector
          per mode and its adjoint emits one scaled vector per mode. Convert to a ``TuckerTensorTrain``
          with :py:meth:`from_canonical` if you want T3 form.
        - **corewise** (``apply_corewise_transpose``): the gradient w.r.t. a base point's cores, for
          core-wise optimizers (Adam, L-BFGS). Most users who reach for "the transpose to get a
          gradient" actually want *this* -- hence the explicit names, so neither is the silent default.
        - **tangent** (``T3Frame.apply_transpose``): a covector at a frame, whose Riesz map is the Riemannian
          gradient, for manifold optimization.

        ``sum_over_samples`` (default ``False``) chooses where the probe stack ``W`` lands (both modes are cheap,
        ``O(d|W|N)``):

        - ``False`` (default, primary): ``W`` is a passthrough stacking axis -- a ``W (+ C)`` stack of
          rank-1 CP tensors (CP rank ``R=1``), one back-projection per probe.
        - ``True``: ``W`` becomes the CP **rank** -- one rank-``|W|`` CP tensor
          ``sum_W c_W (w0^W (x) ...)`` (the ambient ``J^T c``). Cheap as CP; the ``|W|^2`` cost of a
          *dense* T3 is paid only if you then call :py:meth:`from_canonical`.

        Returns the CP ``factors`` (``c`` folded into the first), in the layout :py:meth:`from_canonical` consumes.
        ``c`` is an element of ``Y`` (``ℝ`` per sample), paired with ``apply``'s output, with no metric (for a weighted
        fit's, pass ``batch.data_metric(r)`` or ``apply_data_metric``). See *Batching & stacking* §11
        (``docs/batching_and_stacking.md``) for the stacking conventions.

        Raises
        ------
        TypeError
            If ``ww`` is not a tuple or a list of ``d`` arrays (one packed array: use
            :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`); for probe, likewise ``c``.

        See Also
        --------
        apply
        apply_corewise_transpose
        entries_ambient_transpose
        from_canonical

        Examples
        --------
        Adjoint identity ``<apply_ambient_transpose(c, ww), x>_F == c * x.apply(ww)`` -- realize the CP
        factors as a T3 with :py:meth:`from_canonical`:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> factors = t3.TuckerTensorTrain.apply_ambient_transpose(ww, c=1.7)
        >>> ATc = t3.TuckerTensorTrain.from_canonical(factors)     # CP factors -> a TuckerTensorTrain
        >>> lhs = float(np.sum(ATc.to_dense() * x.to_dense()))
        >>> print(bool(abs(lhs - 1.7 * float(x.apply(ww))) < 1e-9))
        True
        """
        match_types(TuckerTensorTrain.apply_ambient_transpose, locals(),
                    notes=packing._notes('ragged', None, jets=False, ww=ww))
        return apply.t3_apply_ambient_transpose(ww, c, sum_over_samples=sum_over_samples)

    @staticmethod
    def entries_ambient_transpose(
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],  # one W exactly (not broadcast)
            shape:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            c:      Annotated[NDArray, Spec(space='Y', shape='W+C')],

            sum_over_samples: bool = False,  # True: W becomes the CP rank (collisions scatter-add)
    ) -> Annotated[
        Tuple[NDArray, ...], Spec(name='CP factors', space='E*', len='d', elm_shape='[W if not sum_over_samples]+C+(R, N[i])')
    ]:  # R = 1; with sum_over_samples, the number of samples
        """Ambient transpose of :py:meth:`entries`: scatter ``c`` at ``index`` into canonical (CP) factors.

        The ``entries`` counterpart of :py:meth:`apply_ambient_transpose` -- identical, with the apply
        vectors replaced by the unit vectors ``e_{index_k}``, so the CP factors are one-hots and the
        back-projection is ``c * e_{idx_0} (x) ... (x) e_{idx_{d-1}}``. See that method (and
        ``docs/transposes.md``) for the **ambient vs corewise vs tangent** distinction -- this is the
        *ambient* one (the frame-free adjoint on the full tensor space); the gradient-for-optimizers
        versions are ``entries_corewise_transpose`` and ``T3Frame.entries_transpose``.

        ``sum_over_samples=True`` makes ``W`` the CP rank (scatter-adding colliding indices -- the ``J^T c`` for entry
        sampling); ``False`` keeps ``W`` as a stacking axis. ``shape`` supplies the ambient dims ``(N0, ..., N(d-1))``,
        which (unlike :py:meth:`apply_ambient_transpose`, where ``ww`` carries them) ``c`` and ``index`` alone do not
        determine. ``c`` is an element of ``Y`` (``ℝ`` per sample), with no metric. Returns CP ``factors`` for
        :py:meth:`from_canonical`.

        Raises
        ------
        TypeError
            If ``index`` is one array (of shape ``(d,) + W``: pass ``tuple(index)``) or not a tuple or a list.
        ValueError
            If ``index`` has not ``len(shape)`` members, a member is not of an integer dtype (a bool included), or the
            members' shapes differ.

        See Also
        --------
        entries
        entries_corewise_transpose
        apply_ambient_transpose
        from_canonical

        Examples
        --------
        Back-projecting ``c`` scatters it at the index (realize the CP factors with :py:meth:`from_canonical`):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> factors = t3.TuckerTensorTrain.entries_ambient_transpose((3, 5, 7), x.shape, c=2.0)
        >>> ETc = t3.TuckerTensorTrain.from_canonical(factors)
        >>> print(bool(abs(float(ETc.to_dense()[3, 5, 7]) - 2.0) < 1e-9))     # c lands at the index
        True
        >>> rest = ETc.to_dense().copy(); rest[3, 5, 7] = 0.0
        >>> print(bool(np.linalg.norm(rest) < 1e-9))                          # zero elsewhere
        True
        """
        match_types(TuckerTensorTrain.entries_ambient_transpose, locals(),
                    notes=packing._notes('ragged', None, index=index))
        return entries.t3_entries_ambient_transpose(index, shape, c, sum_over_samples=sum_over_samples)

    def apply_corewise_transpose(
            self,
            ww:  Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
            c:   Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(r[0],)]+[(r[d],)]')],

            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: W joins the stack

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'cv.T3CorewiseCotangent',
        Spec(name='coordinates.dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])'),
        Spec(name='coordinates.dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ]:
        """Corewise (non-manifold) transpose of :py:meth:`apply`: the derivative of ``⟨c, self.apply(ww)⟩`` in this
        tensor's cores, a covector of the core space.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        One of **three** transposes of ``apply`` -- pick the one you want (full taxonomy and costs in
        ``docs/transposes.md``):

        - **corewise** (this method): the derivative with respect to ``self``'s cores, treated as independent
          variables -- what a **core-wise optimizer** (Adam, L-BFGS, SGD) needs. It returns a
          :py:class:`~t3toolbox.corewise_vectors.T3CorewiseCotangent`, arrays of the cores' shapes read as a
          linear functional on core directions: a *covector, not a tensor* (``COREWISE.riesz`` gives the gradient
          vector). No ``|W|`` blow-up: the probe stack collapses into the fixed-size cores.
        - **ambient** (:py:meth:`apply_ambient_transpose`): the frame-free adjoint, returned as the CP
          factors of ``c * (w0 (x) ... (x) w_{d-1})``.
        - **tangent** (``T3Frame.apply_transpose``): a covector at the frame; its Riesz map is the Riemannian gradient.

        ``c`` is an element of ``Y`` (``P*`` per sample), paired with ``apply``'s output slot by slot. It carries no
        metric, and none is applied here: for the gradient of a weighted least-squares fit pass
        ``batch.data_metric(r)`` (or ``apply_data_metric``). ``sum_over_samples=True`` (the default) is the summed
        ``Jᵀc`` (the Gauss-Newton gradient ``Jᵀ(M r)`` when ``c = batch.data_metric(r)``); ``False`` keeps the probe
        stack ``W`` (one covector per probe, e.g. to assemble ``JᵀJ``). No orthogonality is required.

        A corewise covector is meaningful only at the point where it is taken (the cores are a representation, not
        intrinsic), so combining them across points (as L-BFGS history does) is a heuristic; for the principled
        version use the tangent transpose.

        See Also
        --------
        apply
        apply_ambient_transpose
        entries_corewise_transpose
        apply_corewise_tangent

        Examples
        --------
        The covector pairs with a core direction as the derivative of ``⟨c, apply⟩`` along it:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> g = x.apply_corewise_transpose(ww, c=np.asarray(2.0))
        >>> print(type(g).__name__, [a.shape for a in g.tucker_coordinates])
        T3CorewiseCotangent [(5, 10), (6, 11), (4, 12)]
        >>> v = t3m.COREWISE.randn(x)
        >>> bool(np.isclose(g.pair(v), 2.0 * x.apply_corewise_tangent(ww, v)))
        True
        """
        s = match_types(TuckerTensorTrain.apply_corewise_transpose, locals(),
                        given={'F': packing._box(order, 'TuckerTensorTrain.apply_corewise_transpose')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.apply_corewise_transpose')
        return cv.T3CorewiseCotangent(apply.t3_apply_corewise_transpose(self.data, ww, c, order=order,
                                                                        sum_over_samples=sum_over_samples,
                                                                        left_boundary=left_boundary,
                                                                        right_boundary=right_boundary))

    def entries_corewise_transpose(
            self,
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],  # one W exactly (not broadcast)
            c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(r[0],)]+[(r[d],)]')],

            sum_over_samples: bool = True,  # False: W joins the stack

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'cv.T3CorewiseCotangent',
        Spec(name='coordinates.dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])'),
        Spec(name='coordinates.dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ]:
        """Corewise (non-manifold) transpose of :py:meth:`entries`: the derivative of ``⟨c, self.entries(index)⟩`` in
        this tensor's cores, a covector of the core space.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        The ``entries`` counterpart of :py:meth:`apply_corewise_transpose` -- see it (and ``docs/transposes.md``) for
        the ambient-vs-corewise-vs-tangent distinction. Unlike :py:meth:`entries_ambient_transpose` it needs **no**
        ``shape`` argument -- the ambient dims come from ``self``. ``c`` is an element of ``Y`` (``ℝ`` per sample),
        with no metric, as there. ``sum_over_samples=True`` (the default) scatter-adds colliding indices (``Jᵀc``).

        See Also
        --------
        entries
        entries_ambient_transpose
        apply_corewise_transpose
        """
        match_types(TuckerTensorTrain.entries_corewise_transpose, locals(),
                    notes=packing._notes('ragged', None, index=index))
        return cv.T3CorewiseCotangent(entries.t3_entries_corewise_transpose(self.data, index, c,
                                                                            sum_over_samples=sum_over_samples,
                                                                            left_boundary=left_boundary,
                                                                            right_boundary=right_boundary))

    def pushforward(
            self,
            v: 'cv.T3CorewiseTangent',
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='K+C+(n[i]+n[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], n[i]+n[i], q[i+1])')
    ]:  # q[i] = 2 r[i] for 0 < i < d; q[0] = r[0], q[d] = r[d]
        """The tensor of the core-space vector ``v`` at this point: the derivative of ``(B, G) ↦`` the tensor along
        ``v``, as a T3 of doubled ranks.

        It is the sum of the ``2d`` T3s that each have one core of ``self`` replaced by its direction in ``v``::

            J v  =  Σ_i  x with B[i] replaced by dB[i]   +   Σ_i  x with G[i] replaced by dG[i]

        and the first-order term of ``x + s v`` as a tensor. It keeps this tensor's boundary legs (``r0``, ``rd``): close
        them in ``to_dense`` as for any T3. The corewise sampling methods agree with it: ``x.apply_corewise_tangent(ww,
        v)`` is ``x.pushforward(v).apply(ww)``. ``v`` must be a
        :py:class:`~t3toolbox.corewise_vectors.T3CorewiseTangent` of this tensor's core shapes, its stack ``K`` in front
        of this tensor's; anything else raises (a covector is a ``TypeError``: it has no tensor).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
        >>> v = t3m.COREWISE.randn(x)
        >>> Jv = x.pushforward(v)
        >>> print(Jv.tucker_ranks, Jv.tt_ranks)
        (4, 6, 4) (1, 4, 6, 1)
        >>> s = 1e-6                                     # the derivative of the tensor of x + s v at s = 0
        >>> fd = (t3m.COREWISE.retract(x, s * v).to_dense() - x.to_dense()) / s
        >>> bool(np.allclose(Jv.to_dense(), fd, atol=1e-4))
        True
        """
        match_types(TuckerTensorTrain.pushforward, locals())
        return TuckerTensorTrain(*ragged_operations.t3_pushforward(self.data, v.coordinates))


    def probe_corewise_tangent(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            core_directions:  'cv.T3CorewiseTangent',  # X, stack K+C
            order:            Tuple[int, ...] = (),    # the jet shape; F=tuple(n+1 for n in order)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        Tuple[NDArray, ...], Spec(name='J v', space='P⊗V_i*', len='d', elm_shape='F+W+K+C+[(r[0],)]+(N[i],)+[(r[d],)]')
    ]:
        """The corewise forward derivative of :py:meth:`probe`: ``J v``, the derivative of ``self.probe(ww)``
        along the core-space vector ``core_directions``, which is ``self.pushforward(v).probe(ww)``.

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``None``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        ``core_directions`` is a :py:class:`~t3toolbox.corewise_vectors.T3CorewiseTangent` of this tensor's core
        shapes, with a stack ``K`` in front of this tensor's (``COREWISE.riesz`` of a transpose's covector is one).
        Anything else raises ``TypeError``: a covector, a raw tuple, or a ``TuckerTensorTrain`` holding a direction
        (its ``+`` is the tensor sum, not the sum of directions). Per sample; no sum. With
        :py:meth:`probe_corewise_transpose` and :py:meth:`probe_corewise_hessian` it is the trio of the corewise
        geometry at ``self``.

        See Also
        --------
        probe_corewise_transpose
        probe_corewise_hessian
        pushforward

        Examples
        --------
        ``probe`` is linear in each core, so the derivative along a direction that changes one core is the probe of
        the tensor with that core replaced by its direction:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.corewise_vectors as cv
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ww = [np.random.randn(3, N) for N in x.shape]                       # W = (3,)
        >>> B_dot = (np.zeros((2, 4)), np.random.randn(3, 5), np.zeros((2, 6)))  # changes the second Tucker core
        >>> G_dot = tuple(np.zeros(G.shape) for G in x.tt_cores)
        >>> Jx = x.probe_corewise_tangent(ww, cv.T3CorewiseTangent((B_dot, G_dot)))
        >>> y = t3.TuckerTensorTrain((x.tucker_cores[0], B_dot[1], x.tucker_cores[2]), x.tt_cores)
        >>> print([a.shape for a in Jx], all(np.allclose(a, b) for a, b in zip(Jx, y.probe(ww))))
        [(3, 4), (3, 5), (3, 6)] True
        """
        s = match_types(TuckerTensorTrain.probe_corewise_tangent, locals(),
                        given={'F': packing._box(order, 'TuckerTensorTrain.probe_corewise_tangent')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.probe_corewise_tangent')
        directions = _core_directions(self, core_directions, 'TuckerTensorTrain.probe_corewise_tangent')
        return probing.t3_probe_corewise_tangent(self.data, ww, directions, order=order,
                                                 left_boundary=left_boundary, right_boundary=right_boundary)

    def apply_corewise_tangent(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            core_directions:  'cv.T3CorewiseTangent',  # X, stack K+C
            order:            Tuple[int, ...] = (),    # the jet shape; F=tuple(n+1 for n in order)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(name='J v', space='P', shape='F+W+K+C+[(r[0],)]+[(r[d],)]')]:
        """The corewise forward derivative of :py:meth:`apply`, as :py:meth:`probe_corewise_tangent`."""
        s = match_types(TuckerTensorTrain.apply_corewise_tangent, locals(),
                        given={'F': packing._box(order, 'TuckerTensorTrain.apply_corewise_tangent')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.apply_corewise_tangent')
        directions = _core_directions(self, core_directions, 'TuckerTensorTrain.apply_corewise_tangent')
        return apply.t3_apply_corewise_tangent(self.data, ww, directions, order=order,
                                               left_boundary=left_boundary, right_boundary=right_boundary)

    def entries_corewise_tangent(
            self,
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],  # one W exactly (not broadcast)

            core_directions: 'cv.T3CorewiseTangent',  # X, stack K+C

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(name='J v', space='Y*', shape='W+K+C+[(r[0],)]+[(r[d],)]')]:
        """The corewise forward derivative of :py:meth:`entries`, as :py:meth:`probe_corewise_tangent`."""
        match_types(TuckerTensorTrain.entries_corewise_tangent, locals(),
                    notes=packing._notes('ragged', None, index=index))
        directions = _core_directions(self, core_directions, 'TuckerTensorTrain.entries_corewise_tangent')
        return entries.t3_entries_corewise_tangent(self.data, index, directions,
                                                   left_boundary=left_boundary, right_boundary=right_boundary)

    def probe_corewise_hessian(
            self,
            ww:  Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
            c:   Annotated[Sequence[NDArray], Spec(space='P*⊗V_i', len='d', elm_shape='F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]')],

            core_directions:   'cv.T3CorewiseTangent',  # X, stack K+C
            order:             Tuple[int, ...] = (),    # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,             # False: W joins the blocks' stack

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'cv.T3CorewiseCotangent',
        Spec(name='coordinates.dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])'),
        Spec(name='coordinates.dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ]:
        """The corewise Hessian of probing: the second derivative of ``phi(x) = <c, x.probe(ww)>`` in the cores at
        ``self``, applied to ``core_directions`` (the derivative of :py:meth:`probe_corewise_transpose` along it), a
        covector of the core space.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        It is the Hessian of ``phi_c``, not of a fit; at ``c = M r`` it is the term the exact Hessian adds to
        Gauss-Newton. ``c`` is an element of ``Y`` (``P*⊗V_i`` per mode), paired with ``probe``'s output slot by slot,
        with no metric (for the curvature term of a weighted fit, ``Kp`` at ``c = M r``, pass ``batch.data_metric(r)``
        or ``probe_data_metric``). ``core_directions`` as in :py:meth:`probe_corewise_tangent`. Summed over the
        samples unless ``sum_over_samples=False``.

        See Also
        --------
        probe_corewise_transpose
        probe_corewise_tangent

        Examples
        --------
        The Hessian is the derivative of the gradient along the direction; ``phi`` is a polynomial in the cores,
        so a central difference is exact up to its third derivative's term, here checked loosely:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> v = t3m.COREWISE.randn(x)
        >>> ww, c = ([np.random.randn(3, N) for N in x.shape] for _ in range(2))
        >>> K = x.probe_corewise_hessian(ww, c=c, core_directions=v)
        >>> h = 1e-5
        >>> gp, gm = (t3m.COREWISE.retract(x, s * v).probe_corewise_transpose(ww, c=c) for s in (h, -h))
        >>> print(type(K).__name__, bool(np.all(K.allclose((gp - gm) / (2 * h), rtol=1e-6))))
        T3CorewiseCotangent True
        """
        s = match_types(TuckerTensorTrain.probe_corewise_hessian, locals(),
                        given={'F': packing._box(order, 'TuckerTensorTrain.probe_corewise_hessian')},
                        notes=packing._notes('ragged', None, ww=ww, c=c))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.probe_corewise_hessian')
        directions = _core_directions(self, core_directions, 'TuckerTensorTrain.probe_corewise_hessian')
        return cv.T3CorewiseCotangent(probing.t3_probe_corewise_hessian(
            self.data, ww, c, directions, order=order, sum_over_samples=sum_over_samples,
                                                                        left_boundary=left_boundary,
                                                                        right_boundary=right_boundary))

    def apply_corewise_hessian(
            self,
            ww:  Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
            c:   Annotated[NDArray, Spec(space='P*', shape='F+W+C+[(r[0],)]+[(r[d],)]')],

            core_directions:   'cv.T3CorewiseTangent',  # X, stack K+C
            order:             Tuple[int, ...] = (),    # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,             # False: W joins the blocks' stack

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'cv.T3CorewiseCotangent',
        Spec(name='coordinates.dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])'),
        Spec(name='coordinates.dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ]:
        """The corewise Hessian of :py:meth:`apply`, as :py:meth:`probe_corewise_hessian`. It is the Hessian of
        ``phi_c(x) = <c, z(x)>``, not of a fit; at ``c = M r`` it is the term the exact Hessian adds to Gauss-Newton."""
        s = match_types(TuckerTensorTrain.apply_corewise_hessian, locals(),
                        given={'F': packing._box(order, 'TuckerTensorTrain.apply_corewise_hessian')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'TuckerTensorTrain.apply_corewise_hessian')
        directions = _core_directions(self, core_directions, 'TuckerTensorTrain.apply_corewise_hessian')
        return cv.T3CorewiseCotangent(apply.t3_apply_corewise_hessian(
            self.data, ww, c, directions, order=order, sum_over_samples=sum_over_samples,
                                                                      left_boundary=left_boundary,
                                                                      right_boundary=right_boundary))

    def entries_corewise_hessian(
            self,
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],  # one W exactly (not broadcast)
            c: Annotated[NDArray, Spec(space='Y', shape='W+C+[(r[0],)]+[(r[d],)]')],

            core_directions:   'cv.T3CorewiseTangent',  # X, stack K+C
            sum_over_samples:  bool = True,             # False: W joins the blocks' stack

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'cv.T3CorewiseCotangent',
        Spec(name='coordinates.dB', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(n[i], N[i])'),
        Spec(name='coordinates.dG', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(r[i], n[i], r[i+1])')
    ]:
        """The corewise Hessian of :py:meth:`entries`, as :py:meth:`probe_corewise_hessian`. It is the Hessian of
        ``phi_c(x) = <c, z(x)>``, not of a fit; at ``c = M r`` it is the term the exact Hessian adds to Gauss-Newton."""
        match_types(TuckerTensorTrain.entries_corewise_hessian, locals(),
                    notes=packing._notes('ragged', None, index=index))
        directions = _core_directions(self, core_directions, 'TuckerTensorTrain.entries_corewise_hessian')
        return cv.T3CorewiseCotangent(entries.t3_entries_corewise_hessian(
            self.data, index, c, directions, sum_over_samples=sum_over_samples,
                                                                          left_boundary=left_boundary,
                                                                          right_boundary=right_boundary))

    ##############################################################
    ########################    T3-SVD    ########################
    ##############################################################

    def t3svd(
            self: Annotated['TuckerTensorTrain', Spec(properties='tied if sharing, orthogonal(tt[0]) if assume_orthogonal')],
            max_tt_ranks:       Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,
            max_tucker_ranks:   Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]] = None,
            rtol:               Optional[float] = None,  # requires C = ()
            atol:               Optional[float] = None,  # requires C = ()
            assume_orthogonal:  bool = False,

            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Tuple[
        Annotated[
            'TuckerTensorTrain',
            Spec(properties='orthogonal(tt[d-1]), tied if sharing, squashed if self'),
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
        ],  # new_x; q[0] = 1 at a closed end, else r[0]; q[d] likewise
        Annotated[Tuple[NDArray, ...], Spec(name='Tucker singular values', len='d',   elm_shape='C+(m[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='TT singular values',     len='d+1', elm_shape='C+(k[i],)')],
    ]:  # k[i] = q[i] for 0 < i < d
        '''Compute (truncated) T3-SVD of Tucker tensor train.
        
        Parameters
        ----------
        self: TuckerTensorTrain
            The Tucker tensor train. ``structure=((N0,...,N(d-1)), (n0,...,n(d-1)), (r0,r1,...,rd))``
        max_tt_ranks: int or Sequence[int], optional
            Maximum TT-ranks ``ri``. A scalar caps every bond; a sequence is per-bond,
            e.g., ``(1,5,5,5,1)`` with ``len(max_tt_ranks)=d+1``.
            Default: no max TT rank truncation (``None``).
        max_tucker_ranks: int or Sequence[int], optional
            Maximum Tucker ranks ``ni``. A scalar caps every mode; a sequence is per-mode,
            e.g., ``(5,5,5)`` with ``len(max_tucker_ranks)=d``.
            Default: no max Tucker rank truncation (``None``).
        rtol: float, optional
            Relative tolerance for truncation (in the Frobenius norm), applied **per truncation step**
            (see Notes -- the overall error can be larger). Default: no ``rtol`` truncation (``None``).
            Requires ``stack_shape=()``.
        atol: float, optional
            Absolute tolerance for truncation (in the Frobenius norm), applied **per truncation step**
            (see Notes). Default: no ``atol`` truncation (``None``).
            Requires ``stack_shape=()``.
        assume_orthogonal: bool, optional
            If ``True``, skip the initial orthogonalization, asserting the input is already
            **right-orthogonal** (every Tucker core down-orthogonal **and** every TT core
            right-orthogonal -- the form the left-to-right sweep needs; see :py:meth:`is_right_orthogonal`).
            Checked in safe mode; unchecked (unsafe mode, ``jit``), a wrong assertion gives a poor truncation
            and wrong singular values. A
            *left*-orthogonal input (e.g. a prior :py:meth:`t3svd` result) is not the right form; reverse
            it yourself (a left-orthogonal T3 reversed is right-orthogonal) if you want to skip. Default:
            ``False`` (always orthogonalize -- safe).
        sharing: Sequence, optional
            Shared-Tucker-factors (SF-T3) grouped truncation: one hashable group label per mode
            (e.g. ``(0, 0, 0)`` ties all three modes into one group). Modes sharing a label must
            have equal sizes and **already-tied factors** (a numerical precondition, checked in
            safe mode). Each group truncates by ONE SVD of its concatenated centers; the shared
            basis is assigned as the same array to every group mode, and the **group spectrum**
            ``s_g`` (the singular values of the concatenated matricizations) is reported as the
            Tucker singular values of every group mode. ``max_tucker_ranks`` must be equal within
            each group. ``None`` (default) and all-singleton labelings run the ordinary unshared
            sweep bit-identically; a real group runs the two-phase grouped algorithm (TT rounding
            first, then all Tucker steps together -- Molozhavenko & Rakhuba 2026, Algorithm 1),
            so under truncation the shared and unshared results differ even on tied input; the
            lossless case agrees exactly.
        left_boundary, right_boundary: NDArray, None or 'ones', optional
            A closed leg (an array or ``'ones'``, the default) is contracted into its end core first, so the
            result has that leg of size 1. An open leg (``None``) is kept as an outer leg and never
            truncated; its entry of the TT singular values is then the spectrum of that leg. See
            :doc:`/boundary_legs`.

        Returns
        -------
        :py:class:`TuckerTensorTrain`
            New Tucker tensor train representing the same tensor (or a truncated version), but with modified cores
        Tuple[:py:class:`NDArray`,...]
            Singular values associated with edges between Tucker cores and TT cores
        Tuple[:py:class:`NDArray`,...]
            Singular values associated with edges between adjacent TT cores

        Notes
        -----
        ``rtol``/``atol`` bound the truncation error at **each step** (each unfolding/matricization SVD
        truncation), **not** the overall error. The per-step errors accumulate in quadrature over the
        ``2d-1`` steps (``d-1`` TT unfoldings + ``d`` Tucker matricizations), so the realized error can
        exceed the requested tolerance by up to a factor ``sqrt(2d-1)`` (the generalized Oseledets bound)::

            ||x - x2||  <=  sqrt( sum of per-step truncation errors^2 )  <=  sqrt(2d-1) * (per-step tol).

        See ``docs/contributor/t3svd_verification.md`` for the bound and its proof.

        This is the basic algorithm: it does **not** guarantee minimal ranks. The result is always
        **left-orthogonal**, but under a hard rank cap it can leave a Tucker rank / bond above its
        structural minimum (``has_minimal_ranks`` may be ``False``), as Oseledets' TT-SVD can.
        To reduce to minimal ranks, follow with
        :py:meth:`rank_adjustment_sweep` (the result is left-orthogonal, so ``'right_to_left'`` minimizes
        it). See ``docs/t3svd_minimal_ranks.md``.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.rank_adjustment_sweep`
        :py:meth:`.TuckerTensorTrain.t3svd_dense`
        :py:meth:`.TuckerTensorTrain.get_minimal_ranks`

        Examples
        --------
        No truncation -- re-represents the same tensor, with ranks reduced to minimal:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 3), (4, 4, 3), (1, 3, 2, 1))
        >>> x2, ss_tucker, ss_tt = x.t3svd()
        >>> print(np.allclose(x.to_dense(), x2.to_dense()))        # same tensor
        True
        >>> print(x2.tucker_ranks, x2.tt_ranks)                    # reduced to minimal ranks
        (3, 4, 2) (1, 3, 2, 1)

        The singular values ARE the singular values of the dense matricizations and unfoldings (the
        ranks are reduced to those the core shapes allow; a numerically zero tail beyond that is kept, and a tolerance
        such as ``rtol=1e-10`` drops it):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 3), (4, 4, 3), (1, 3, 2, 1))
        >>> _, ss_tucker, ss_tt = x.t3svd()
        >>> dense_svals = np.linalg.svd(x.to_dense().reshape(5, 6 * 3), compute_uv=False)
        >>> print(np.allclose(ss_tt[1], dense_svals[:len(ss_tt[1])]))   # leading values match the unfolding's
        True
        >>> print(len(ss_tt[1]), int(np.sum(dense_svals > 1e-9)))       # kept TT rank == numerical rank of the unfolding
        3 3
        >>> # (the Tucker singular values ss_tucker[i] relate to the mode-i matricizations the same way)

        Truncation -- a smooth tensor has gradually decaying matricization and unfolding spectra, so ``rtol``
        truncates meaningfully (a sharp random spectrum would not):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> i, j, k = np.ogrid[1:9, 1:9, 1:9]
        >>> x = t3.TuckerTensorTrain.t3svd_dense(1.0 / (i + j + k))[0]   # exact T3 of a smooth tensor
        >>> _, full_tucker_ss, full_tt_ss = x.t3svd()                    # original (untruncated) spectra
        >>> xt, _, _ = x.t3svd(rtol=1e-3)                                # truncate at rtol
        >>> print(x.tt_ranks, '->', xt.tt_ranks)                         # rtol drops the small singular values
        (1, 8, 8, 1) -> (1, 3, 3, 1)
        >>> # accuracy: ||x - xt|| <= sqrt(dropped singular-value energy at the chosen ranks) [Oseledets]
        >>> dropped_sq = (sum(float(np.sum(s[r:]**2)) for s, r in zip(full_tt_ss, xt.tt_ranks))
        ...             + sum(float(np.sum(s[r:]**2)) for s, r in zip(full_tucker_ss, xt.tucker_ranks)))
        >>> print(bool(np.linalg.norm(x.to_dense() - xt.to_dense()) <= np.sqrt(dropped_sq)))
        True
        >>> # parsimony: each chosen rank <= #{ original singular values >= tau },  tau = rtol * ||xt||
        >>> tau = 1e-3 * np.linalg.norm(xt.to_dense())
        >>> tt_ok = all(r <= max(1, int(np.sum(s >= tau))) for s, r in zip(full_tt_ss, xt.tt_ranks))
        >>> tk_ok = all(n <= max(1, int(np.sum(s >= tau))) for s, n in zip(full_tucker_ss, xt.tucker_ranks))
        >>> print(tt_ok, tk_ok)
        True True

        Stacked T3s truncate vectorized over the stack -- max-rank only (``rtol``/``atol`` need a
        single T3, since different slices could truncate to different ranks):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> xs = t3.TuckerTensorTrain.randn((5, 6, 3), (4, 4, 3), (1, 3, 2, 1), stack_shape=(2,))
        >>> xs2, _, _ = xs.t3svd(max_tucker_ranks=2, max_tt_ranks=2)
        >>> print(xs2.stack_shape, xs2.tucker_ranks, xs2.tt_ranks)
        (2,) (2, 2, 2) (1, 2, 2, 1)
        >>> xs.t3svd(rtol=1e-3)   # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError

        Under truncation, ``t3svd`` does **not** guarantee minimal ranks -- a hard cap can leave a
        Tucker rank above its structural bound (here ``n_0 = 3 > r_0*r_1 = 1*2 = 2``). The result is
        left-orthogonal; reduce it to minimal with :py:meth:`rank_adjustment_sweep`
        (``'right_to_left'``, since a ``t3svd`` result is left-orthogonal):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (4, 5, 6), (1, 3, 2, 1))
        >>> x2, _, _ = x.t3svd(max_tt_ranks=2)               # cap TT bonds, leave Tucker uncapped
        >>> print(x2.is_left_orthogonal(), x2.has_minimal_ranks(), x2.tucker_ranks)
        True False (3, 4, 2)
        >>> x3 = x2.rank_adjustment_sweep('right_to_left')   # reduce to minimal ranks (lossless)
        >>> print(x3.has_minimal_ranks(), x3.tucker_ranks, np.allclose(x3.to_dense(), x2.to_dense()))
        True (2, 4, 2) True

        ``assume_orthogonal=True`` skips the initial orthogonalization, asserting the input is already
        right-orthogonal (safe mode checks it):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 7, 8), (5, 6, 7), (1, 4, 3, 1))
        >>> xr = x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
        >>> print(xr.is_right_orthogonal())
        True
        >>> a, _, _ = xr.t3svd(max_tt_ranks=2, assume_orthogonal=True)   # skip the redundant sweep
        >>> b, _, _ = xr.t3svd(max_tt_ranks=2)
        >>> print(np.allclose(a.to_dense(), b.to_dense()))
        True
        >>> x.t3svd(max_tt_ranks=2, assume_orthogonal=True)   # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: TuckerTensorTrain.t3svd(assume_orthogonal=True) requires the T3 itself in right-orthogonal form ...

        Shared Tucker factors (``sharing``): tie modes into groups; each group truncates by ONE
        SVD of its concatenated centers, coming back with a single shared basis (the same array
        at every group mode) and the group spectrum ``s_g`` at each group mode. ``s_g`` is the
        singular values of the concatenated matricization ``[T_(i1) | ... | T_(ik)]`` -- the
        shared factor's analog of a per-mode Tucker spectrum (its Jacobian spectrum; note
        ``sum(s_g**2) = k * ||T||**2``, so it is ``sqrt(k)``-inflated relative to a single mode --
        see :py:class:`~t3toolbox.backend.algebra.sharing.SharedFrameData`):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> tk, tt = x.data
        >>> x = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)      # a tied point (modes 0, 1)
        >>> y, ss_tucker, ss_tt = x.t3svd(sharing=(0, 0, 1))
        >>> print(np.allclose(y.to_dense(), x.to_dense()))           # lossless case: same tensor
        True
        >>> print(y.data[0][0] is y.data[0][1])                      # ONE shared factor array
        True
        >>> print(np.array_equal(ss_tucker[0], ss_tucker[1]))        # the group spectrum s_g, per mode
        True
        >>> yt, _, _ = x.t3svd(sharing=(0, 0, 1), max_tucker_ranks=2)   # grouped truncation
        >>> print(yt.tucker_ranks, yt.data[0][0] is yt.data[0][1])
        (2, 2, 2) True

        Untied factors with ``sharing`` raise in safe mode (grouped truncation assumes one basis
        per group -- tie first, e.g. ``backend.algebra.sharing.tucker_tie_factors``, or run inside
        ``safety.unsafe()``):

        >>> x_untied = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> x_untied.t3svd(sharing=(0, 0, 1))   # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError

        An open boundary leg is kept, and the result is the same tensor with that leg open:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 3), (4, 4, 3), (2, 3, 2, 3))
        >>> y, _, ss_tt = x.t3svd(left_boundary=None)
        >>> print(x.tt_ranks, '->', y.tt_ranks)          # the left leg is kept, the right one closed
        (2, 3, 2, 3) -> (2, 3, 2, 1)
        >>> print(np.allclose(y.to_dense(left_boundary=None), x.to_dense(left_boundary=None)))
        True
        '''
        match_types(TuckerTensorTrain.t3svd, locals())
        sharing = None if sharing is None else tuple(sharing)
        if len(self.stack_shape) > 0 and ((rtol is not None) or (atol is not None)):
            raise ValueError(
                'Cannot use rtol or atol with t3svd for stacked Tucker tensor train.\n' +
                'Different elements of the stack could end out having different shapes.\n' +
                'First unstack, then call t3svd for each unstacked Tucker tensor train.'
            )
        safety.check_numerical_properties(TuckerTensorTrain.t3svd, locals())

        result = ragged_t3svd.t3svd(
            self.data,
            max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks,
            rtol=rtol, atol=atol, assume_orthogonal=assume_orthogonal, sharing=sharing,
            left_boundary=left_boundary, right_boundary=right_boundary,
        )
        return TuckerTensorTrain(*result[0]), result[1], result[2]

    def share(
            self,
            sharing: Annotated[Sequence, Spec(len='d')],  # one hashable group label per mode

            max_tt_ranks: Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,
            max_tucker_ranks: Union[
                None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]
            ] = None,  # equal within groups
            rtol:  Optional[float] = None,  # requires C = ()
            atol:  Optional[float] = None,  # requires C = ()

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='orthogonal(tt[d-1]), tied, squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # q[0] = 1 at a closed end, else r[0]; q[d] likewise
        '''Project onto the shared-Tucker-factors (SF-T3) format: one Tucker factor per sharing group.

        The quasi-optimal shared initializer: per group, the shared basis is the dominant left
        singular subspace of the concatenated matricizations ``[X_(i1) | ... | X_(ik)]`` (computed
        from small matrices -- the large dimension is touched once per group), each mode is
        projected onto it, and the result is rounded by the grouped :py:meth:`t3svd`. The output's
        group factors are exactly tied (one shared array per group). Unlike
        ``t3svd(sharing=...)``, the input's factors need NOT be tied -- this is how you *enter*
        the shared format. Quasi-optimal w.r.t. the best shared approximation with constant
        ``C(d) = sqrt(d) + sqrt(d)*sqrt(d-1) + sqrt(d-1)``.

        Without any cap or tolerance the result is the lossless common-span rewrite (the group
        rank is the structural span of the stacked factors, ``min(sum_i n_i, N_g)``); pass
        ``rtol`` or caps to select the numerical shared rank, exactly as with :py:meth:`t3svd`.
        For the grouped spectra, call ``t3svd(sharing=...)`` on the (now tied) result. Boundary legs as
        in :py:meth:`t3svd`: a closed leg is contracted in first, an open leg kept (:doc:`/boundary_legs`).

        Examples
        --------
        A shared tensor whose *representation* has been unshared (per-mode rotations of the
        factors; the tensor is unchanged) is recovered exactly, tied, at the true shared ranks:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x0 = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> tk, tt = x0.data
        >>> x_sh = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)      # a tied point
        >>> tk2, tt2 = [list(c) for c in x_sh.data]
        >>> for i in range(3):                                          # untie the representation
        ...     Q = np.linalg.qr(np.random.randn(tk2[i].shape[0], tk2[i].shape[0]))[0]
        ...     tk2[i] = Q @ np.asarray(tk2[i])
        ...     tt2[i] = np.einsum('aub,xu->axb', np.asarray(tt2[i]), Q)
        >>> x_un = t3.TuckerTensorTrain(tuple(tk2), tuple(tt2))
        >>> print(np.allclose(x_un.to_dense(), x_sh.to_dense()))        # same tensor, untied factors
        True
        >>> y = x_un.share((0, 0, 1), rtol=1e-12)
        >>> print(np.allclose(y.to_dense(), x_sh.to_dense()), y.tucker_ranks,
        ...       y.data[0][0] is y.data[0][1])
        True (3, 3, 2) True

        On a generic (not exactly shared) tensor, ``share`` finds the best-shared-format
        projection at the requested ranks -- the error is the price of tying:

        >>> z = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> zs = z.share((0, 0, 1), max_tucker_ranks=(3, 3, 2), max_tt_ranks=(1, 2, 2, 1))
        >>> rel_err = float(np.linalg.norm(zs.to_dense() - z.to_dense()) / np.linalg.norm(z.to_dense()))
        >>> print(zs.data[0][0] is zs.data[0][1], bool(0.0 < rel_err < 1.0))
        True True
        '''
        match_types(TuckerTensorTrain.share, locals())
        sharing = tuple(sharing)
        if (rtol is not None or atol is not None) and len(self.stack_shape) > 0:
            raise ValueError(
                'rtol/atol truncation is not supported for stacked Tucker tensor trains in share() '
                '(stack elements could truncate to different ranks).\n'
                'Use max_tucker_ranks/max_tt_ranks for stacked input, or unstack first.')
        result = ragged_t3svd.t3_share_tucker_factors(
            self.data, sharing,
            max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks, rtol=rtol, atol=atol,
            left_boundary=left_boundary, right_boundary=right_boundary)
        return TuckerTensorTrain(*result[0])

    def continuation_ranks(
            self: Annotated['TuckerTensorTrain', Spec(properties='tied if sharing')],  # no stack: a limitation

            tau:          float = 10.0,          # grow an edge only if kappa_i < kappa_max / tau  (tau > 1)
            n_chunk:      int   = 1,             # rank increment added to each grown edge
            kappa_guard:  float = 1e12,          # absolute safety cap: never grow an edge with kappa_i >= this
            max_grow:     Optional[int] = None,  # cap on #edges grown per call (None = all eligible)
            rtol:         Optional[float] = None,
            atol:         Optional[float] = None,

            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='new Tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='new TT ranks',     value='(q[0],...,q[d])')],
    ]:
        '''Rank-continuation update (Section 5.4.1): the ranks to grow to next, from this iterate's spectra.

        Computes the implicit T3-SVD of ``self`` and feeds the matricization and unfolding singular values to
        :py:func:`t3toolbox.backend.algebra.ranks.compute_continuation_ranks`, which grows the well-conditioned
        edges (each edge's condition number a factor ``tau`` below the worst) so the ranks trend toward
        comparable conditioning across edges. Pair with :py:meth:`resize` for the zero-padded warm start
        of the next fit -- this is the outer loop of Riemannian fitting with rank continuation::

            new_tucker, new_tt = X.continuation_ranks()
            X0 = X.resize(X.shape, new_tucker, new_tt)   # warm start at the grown ranks (same tensor)

        The current ranks are read from the SVD: with the default (no ``rtol``/``atol``) these are the
        structural ranks of ``self`` -- which, for a converged minimal-rank iterate, are its core ranks;
        pass ``rtol``/``atol`` to continue from the numerical rank at that tolerance instead.
        ``kappa_guard`` is an absolute conditioning safety net (see the backend function): when **no**
        edge is below it, the returned ranks **equal** ``self``'s current ranks -- the caller's signal to
        stop continuation. (The current ranks are also returned when the structure is already maximal;
        both mean "stop".) Defined for a single (unstacked) T3 only.

        ``max_grow`` caps how many edges grow per call: ``None`` (default) grows every eligible edge at
        once; ``max_grow=1`` grows **one edge at a time** (the single best-conditioned edge that has
        structural room) -- pair with ``tau=1.0`` for the most conservative, finest-grained continuation.

        With ``sharing`` (Tucker factors tied within groups; the T3 must already be tied -- safe mode
        checks), a group's modes are ONE edge: the grouped :py:meth:`t3svd` reports the group spectrum
        ``s_g`` at every group mode (the singular values of the concatenated matricization
        ``[T_(i1)|...|T_(ik)]`` = the Jacobian spectrum of the shared factor, so its condition number
        is exactly the tied subproblem's conditioning), the group contributes one condition number to
        the pool, one growth decision applies group-wide (a group counts as ONE ``max_grow``
        candidate), and useless-rank removal is the shared one (the group ceiling). Pair with
        ``resize(..., sharing=...)`` so the zero-padded warm start stays exactly tied (one array per
        group).

        The boundary arguments go to :py:meth:`t3svd` and say whether each boundary leg is open: a closed
        leg has size 1 in the result, an open one keeps its size (:doc:`/boundary_legs`).

        See Also
        --------
        :py:func:`t3toolbox.backend.algebra.ranks.compute_continuation_ranks`
        :py:func:`t3toolbox.backend.algebra.ranks.edge_condition_numbers`
        :py:meth:`.TuckerTensorTrain.resize`
        :py:meth:`.TuckerTensorTrain.t3svd`

        Examples
        --------
        Mid-continuation: at a low-rank iterate, ask which ranks to grow to next, then warm-start there
        by zero-padding (``resize``) -- the represented tensor is unchanged, ready for the next fit:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> i, j, k = np.ogrid[1:7, 1:7, 1:7]
        >>> A = 1.0 / (i + 2 * j + 4 * k)                                  # smooth, anisotropic per mode
        >>> X = t3.TuckerTensorTrain.t3svd_dense(A, max_tucker_ranks=2, max_tt_ranks=2)[0]
        >>> print(X.tucker_ranks, X.tt_ranks)                              # a rank-2 iterate
        (2, 2, 2) (1, 2, 2, 1)
        >>> new_tucker, new_tt = X.continuation_ranks()
        >>> print(new_tucker, new_tt)                                      # the grown ranks for the next fit
        (3, 3, 3) (1, 3, 3, 1)
        >>> X0 = X.resize(X.shape, new_tucker, new_tt)                     # zero-padded warm start
        >>> print(X0.tucker_ranks, bool(np.allclose(X0.to_dense(), X.to_dense())))
        (3, 3, 3) True

        The edge condition numbers that drive the choice (length-1 boundary TT bonds are 1.0). Here all
        edges are comparably conditioned (~15--24), so none is a factor ``tau=10`` below the worst and
        the fallback grows them uniformly:

        >>> import t3toolbox.backend.algebra.ranks as ranks
        >>> _, ss_tucker, ss_tt = X.t3svd()
        >>> kappa_tucker, kappa_tt = ranks.edge_condition_numbers(ss_tucker, ss_tt)
        >>> print([round(k, 2) for k in kappa_tucker])
        [23.94, 15.91, 14.91]

        A stricter ``tau`` grows only edges well below the worst -- here it holds back the stiffest
        Tucker mode and TT bond (condition number ~24) while growing the better-conditioned ones:

        >>> print(X.continuation_ranks(tau=1.5))
        ((2, 3, 3), (1, 2, 3, 1))

        ``max_grow=1`` grows only the single best-conditioned edge that has room (one edge at a time),
        instead of every eligible edge at once:

        >>> print(X.continuation_ranks(tau=1.5, max_grow=1))
        ((2, 3, 2), (1, 2, 2, 1))

        Shared factors: at a tied iterate, the group's modes grow (or hold) TOGETHER, from the one
        group spectrum -- and with ``max_grow=1`` the whole group counts as the single grown edge:

        >>> np.random.seed(0)
        >>> Xs = t3.TuckerTensorTrain.t3svd_dense(A)[0].share((0, 0, 1), max_tucker_ranks=2,
        ...                                                   max_tt_ranks=2)
        >>> print(Xs.tucker_ranks, Xs.tt_ranks)
        (2, 2, 2) (1, 2, 2, 1)
        >>> print(Xs.continuation_ranks(sharing=(0, 0, 1)))
        ((3, 3, 3), (1, 3, 3, 1))
        >>> print(Xs.continuation_ranks(tau=1.0, max_grow=1, sharing=(0, 0, 1)))
        ((3, 3, 2), (1, 2, 2, 1))
        '''
        match_types(TuckerTensorTrain.continuation_ranks, locals())
        sharing = None if sharing is None else tuple(sharing)
        if len(self.stack_shape) > 0:
            raise ValueError(
                'continuation_ranks is defined for a single (unstacked) Tucker tensor train.\n'
                'Different stack elements could continue to different ranks. Unstack first, then call '
                'continuation_ranks for each unstacked Tucker tensor train.'
            )
        safety.check_numerical_properties(TuckerTensorTrain.continuation_ranks, locals())
        _, ss_tucker, ss_tt = self.t3svd(rtol=rtol, atol=atol, sharing=sharing,
                                         left_boundary=left_boundary, right_boundary=right_boundary)
        return ranks.compute_continuation_ranks(
            self.shape, ss_tucker, ss_tt,
            tau=tau, n_chunk=n_chunk, kappa_guard=kappa_guard, max_grow=max_grow, sharing=sharing,
            left_boundary=left_boundary, right_boundary=right_boundary)

    def rank_adjustment_sweep(
            self: Annotated['TuckerTensorTrain', Spec(properties='tied if sharing')],
            direction:  Literal['right_to_left', 'left_to_right'] = 'right_to_left',
            sharing:    Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode

            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Annotated[
        'TuckerTensorTrain',
        Spec(properties='tied if sharing, squashed if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ]:  # q[0] = 1 at a closed end, else r[0]; q[d] likewise
        """A single lossless directional sweep that drops structurally-redundant ranks (the separate
        rank-minimization step; :py:meth:`t3svd` itself does **not** minimize). Returns the adjusted T3.

        ``'right_to_left'`` returns a **right-orthogonal** T3; ``'left_to_right'`` a **left-orthogonal**
        one -- fully (Tucker cores included) when the input's Tucker cores are already orthonormal (any
        :py:meth:`t3svd` result); the sweep preserves Tucker orthonormality but never creates it, so on a
        generic input only the TT cores come out orthogonal. A single sweep reaches **minimal ranks only
        if the input is already orthogonal in the opposite direction** -- e.g. a :py:meth:`t3svd` result is left-orthogonal, so
        ``result.rank_adjustment_sweep('right_to_left')`` minimizes it (check with
        :py:meth:`has_minimal_ranks`). That precondition is **not enforced**: sweeping the wrong
        direction for the input's gauge just under-minimizes (it stays lossless). Verify the gauge with :py:meth:`is_left_orthogonal` /
        :py:meth:`is_right_orthogonal` first, or compose both directions for guaranteed minimal ranks.
        The represented tensor is unchanged (when used correctly). Boundary legs as in :py:meth:`t3svd`: a
        closed leg is contracted in first, an open leg kept (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (4, 5, 6), (1, 3, 2, 1))
        >>> x2, _, _ = x.t3svd(max_tt_ranks=2)        # basic T3-SVD: left-orthogonal, NOT minimal
        >>> print(x2.has_minimal_ranks(), x2.tucker_ranks)
        False (3, 4, 2)
        >>> x3 = x2.rank_adjustment_sweep('right_to_left')    # x2 is left-orthogonal -> R->L minimizes
        >>> print(x3.has_minimal_ranks(), x3.tucker_ranks)
        True (2, 4, 2)
        >>> print(np.allclose(x3.to_dense(), x2.to_dense()))  # same tensor, redundant rank removed
        True

        Wrong direction for the input's gauge -- the left-orthogonal ``x2`` needs ``'right_to_left'``;
        ``'left_to_right'`` here just *under-minimizes* (lossless, but still non-minimal). Use a bond
        orphan to show it clearly:

        >>> np.random.seed(0)
        >>> y = t3.TuckerTensorTrain.randn((10, 10, 10), (9, 9, 9), (1, 9, 9, 1))
        >>> y2, _, _ = y.t3svd(max_tucker_ranks=[9, 1, 9], max_tt_ranks=[1, 9, 2, 1])  # left-orth, non-minimal
        >>> print(y2.has_minimal_ranks())
        False
        >>> wrong = y2.rank_adjustment_sweep('left_to_right')    # WRONG direction for a left-orth input
        >>> print(wrong.has_minimal_ranks(), np.allclose(wrong.to_dense(), y2.to_dense()))  # non-minimal, but lossless
        False True
        >>> print(y2.rank_adjustment_sweep('right_to_left').has_minimal_ranks())   # correct direction
        True

        ``sharing``: a partition with a real group routes through the grouped lossless reduction
        (a per-mode Tucker step would untie the group). The group's ceiling is the SUM of its
        modes' local ceilings, so the shared rank may legitimately exceed an individual mode's
        ``rL_i*rR_i`` -- here bond 1 is capped to 1, so mode 0's local ceiling is
        ``rL_0*rR_0 = 1`` and the unshared reduction would clip it (untying the group), while
        the group ceiling ``1 + 2 = 3`` keeps the shared rank at 3. Tied factors are a
        safe-mode precondition; the directional/compose-both-directions contract is as above:

        >>> np.random.seed(0)
        >>> z = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> tkz, ttz = z.data
        >>> z = t3.TuckerTensorTrain((tkz[0], tkz[0], tkz[2]), ttz)     # a tied point
        >>> z2, _, _ = z.t3svd(sharing=(0, 0, 1), max_tt_ranks=[1, 1, 2, 1])   # left-orth output
        >>> z3 = z2.rank_adjustment_sweep('right_to_left', sharing=(0, 0, 1))
        >>> print(z3.tucker_ranks, z3.data[0][0] is z3.data[0][1])      # group ceiling, ONE group array
        (3, 3, 2) True
        >>> print(z3.rank_adjustment_sweep('right_to_left').tucker_ranks)   # unshared clips mode 0 (unties!)
        (1, 2, 2)
        >>> print(np.allclose(z3.to_dense(), z2.to_dense()))            # lossless
        True
        """
        match_types(TuckerTensorTrain.rank_adjustment_sweep, locals())
        sharing = None if sharing is None else tuple(sharing)
        safety.check_numerical_properties(TuckerTensorTrain.rank_adjustment_sweep, locals())
        return TuckerTensorTrain(*ragged_t3svd.t3_rank_adjustment_sweep(
            self.data, direction, sharing=sharing, left_boundary=left_boundary, right_boundary=right_boundary))

    @staticmethod
    def t3svd_dense(
            T:                 Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')],
            stack_shape:       Annotated[Sequence[int], Spec(value='C')] = (),
            max_tucker_ranks:  Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]] = None,
            max_tt_ranks:      Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,
            rtol:              Optional[float] = None,  # requires C = ()
            atol:              Optional[float] = None,  # requires C = ()
    ) -> Tuple[
        Annotated['TuckerTensorTrain', Spec(properties='orthogonal(tt[d-1]), squashed')],
        Annotated[Tuple[NDArray, ...], Spec(name='Tucker singular values', len='d',   elm_shape='C+(n[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='TT singular values',     len='d+1', elm_shape='C+(r[i],)')],
    ]:
        '''Compute :py:class:`.TuckerTensorTrain` representation or approximation of a dense tensor.

        Parameters
        ----------
        T: NDArray
            The dense tensor. ``shape = stack_shape + (N0, ..., N(d-1))``
        stack_shape: Sequence[int], optional
            The stack shape. Default: no stacking (``stack_shape=()``)
        max_tucker_ranks: int or Sequence[int], optional
            Maximum Tucker ranks ``ni``. A scalar caps every mode; a sequence is per-mode,
            e.g., ``(5,5,5)`` with ``len(max_tucker_ranks)=d``.
            Default: no max Tucker rank truncation (``None``).
        max_tt_ranks: int or Sequence[int], optional
            Maximum TT-ranks ``ri``. A scalar caps every bond; a sequence is per-bond,
            e.g., ``(1,5,5,5,1)`` with ``len(max_tt_ranks)=d+1``.
            Default: no max TT rank truncation (``None``).
        rtol: float, optional
            Relative tolerance for truncation (in the Frobenius norm), applied **per truncation step**
            (see Notes -- the overall error can be larger). Default: no ``rtol`` truncation (``None``).
            Requires ``stack_shape=()``.
        atol: float, optional
            Absolute tolerance for truncation (in the Frobenius norm), applied **per truncation step**
            (see Notes). Default: no ``atol`` truncation (``None``).
            Requires ``stack_shape=()``.

        Returns
        -------
        TuckerTensorTrain
            Tucker tensor train approximation of ``T``
        Tuple[NDArray,...]
            Singular values of matricizations. ``len=d``. ``elm_shape=(ni,)``
        Tuple[NDArray,...]
            Singular values of unfoldings. ``len=d+1``. ``elm_shape=(ri,)``

        Raises
        ------
        ValueError
            If ``stack_shape`` is not empty and ``rtol`` or ``atol`` are supplied.
            (Cannot use tolerances with stacking)

        Notes
        -----
        ``rtol``/``atol`` bound the truncation error at **each step** (each unfolding/matricization SVD
        truncation), **not** the overall error. The per-step errors accumulate in quadrature over the
        ``2d-1`` steps (``d-1`` TT unfoldings + ``d`` Tucker matricizations), so the realized error can
        exceed the requested tolerance by up to a factor ``sqrt(2d-1)`` (the generalized Oseledets bound).
        See ``docs/contributor/t3svd_verification.md`` for the bound and its proof.

        See Also
        --------
        :py:meth:`.TuckerTensorTrain.t3svd`
        :py:meth:`.TuckerTensorTrain.get_minimal_ranks`

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import math
        >>> np.random.seed(0)
        >>> T0 = np.random.randn(40, 50, 60)
        >>> c0 = 1.0 / np.arange(1, 41)**2
        >>> c1 = 1.0 / np.arange(1, 51)**2
        >>> c2 = 1.0 / np.arange(1, 61)**2
        >>> T = np.einsum('ijk,i,j,k->ijk', T0, c0, c1, c2) # graded-spectrum (preconditioned) tensor
        >>> x, ss_tucker, ss_tt = t3.TuckerTensorTrain.t3svd_dense(T, rtol=1e-3) # truncated T3-SVD
        >>> print(x.tucker_ranks, x.tt_ranks)          # rtol reduces the ranks below full (40,50,60)
        (11, 11, 10) (1, 10, 11, 1)
        >>> T2 = x.to_dense()
        >>> rel_err = np.linalg.norm(T - T2) / np.linalg.norm(T)
        >>> # per-step rtol accumulates over 2d-1 steps -> realized error within sqrt(2d-1)*rtol (d=3)
        >>> print(bool(rel_err <= math.sqrt(2 * 3 - 1) * 1e-3))
        True
        '''
        match_types(TuckerTensorTrain.t3svd_dense, locals())
        if stack_shape and ((rtol is not None) or (atol is not None)):
            raise ValueError(
                'Cannot use t3svd_dense with rtol or atol for stacked tensor T.\n' +
                'Different elements of the stack could end out having different shapes.\n' +
                'First unstack, then call t3svd_dense for each unstacked tensor.\n' +
                'stack_shape = ' + str(stack_shape)
            )

        result = ragged_t3svd.dense_t3svd(
            T,
            stack_shape=stack_shape,
            max_tucker_ranks=max_tucker_ranks, max_tt_ranks=max_tt_ranks,
            rtol=rtol, atol=atol,
        )
        return TuckerTensorTrain(*result[0]), result[1], result[2]


###########################################
########         T3Weights          ########
###########################################


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class T3Weights(common.ExplicitEquality):
    """Diagonal weights on the internal edges of a :py:class:`TuckerTensorTrain` -- one vector per edge.

    A weight is a diagonal matrix inserted on a network edge (stored as its diagonal vector). Two edge
    families: **Tucker-rank** edges ``nᵢ`` (between each Tucker factor and its TT core, ``len=d``) and
    **TT-bond** edges ``rᵢ`` (between neighbouring TT cores, ``len=d+1``, the boundary legs ``r₀``, ``r_d`` included). The
    represented tensor is ``absorb_weights(x, W).to_dense()``; the plain (unweighted) network norm squares
    the inserted diagonal, so ``diag(1/σ)`` penalises by ``1/σ²``. Batching mirrors ``TuckerTensorTrain``:
    every vector is ``stack_shape + (rank,)`` (the frame/core stack ``C``); one object holds a stack of
    weights.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1)).t3svd()[0]   # the cores the weights belong to
    >>> W = t3.T3Weights.from_t3svd(x)          # the singular values are the canonical weight object
    >>> print(W.tucker_ranks, W.tt_ranks)
    (2, 2, 2) (1, 2, 2, 1)
    >>> xw = t3.t3_absorb_weights(x, W)            # shape-preserving; ranks unchanged
    >>> print(xw.ranks == x.ranks)
    True
    """
    tucker_weights:  Annotated[Tuple[NDArray, ...], Spec(len='d',   elm_shape='C+(n[i],)')]
    tt_weights:      Annotated[Tuple[NDArray, ...], Spec(len='d+1', elm_shape='C+(r[i],)')]

    @cached_property
    def data(self) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
    ]:
        return self.tucker_weights, self.tt_weights

    @cached_property
    def d(self) -> int:
        return len(self.tucker_weights)

    @cached_property
    def tucker_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(n[0],...,n[d-1])')]:
        return tuple(int(w.shape[-1]) for w in self.tucker_weights)

    @cached_property
    def tt_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(r[0],...,r[d])')]:
        return tuple(int(w.shape[-1]) for w in self.tt_weights)

    @cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        return self.tucker_weights[0].shape[:-1]

    def validate(self) -> None:
        """Check that the vectors fit together: ``d`` Tucker weights and ``d+1`` TT weights, at least one mode, and
        one stack on every vector. A misfit raises ``ValueError`` (``TypeError`` for a wrong container) naming the
        vectors."""
        tucker_pattern, tt_pattern = class_pattern(T3Weights).body.patterns
        s = match_types('T3Weights', tucker_weights=(self.tucker_weights, tucker_pattern),
                        tt_weights=(self.tt_weights, tt_pattern))
        if s['d'] < 1:
            raise ValueError('T3Weights: tucker_weights is empty; weights are for a Tucker tensor train of at least '
                             'one mode.')

    def __post_init__(self) -> None:
        self.validate()

    def has_shared_tucker_weights(
            self,
            sharing:  Annotated[Sequence, Spec(len='d')],  # one hashable group label per mode
            rtol:     Optional[float] = None,                        # relative tolerance on the Tucker-weight deviation
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if the Tucker weights are equal within every sharing group --
        i.e. these weights are COMPATIBLE with the sharing partition: absorbing them into a tied
        T3 keeps it tied (Tucker weights scale the factors; equal group weights scale a shared
        factor identically). TT-bond weights are unconstrained (they never touch the factors).

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Non-enforcing checker (see :py:func:`~t3toolbox.backend.algebra.sharing.t3_tucker_weights_sharing_residual`):
        absorbing group-unequal weights is legitimate -- it just unties the result. Weights built
        from the grouped T3-SVD (``from_t3svd(x, sharing=...)``) are group-equal by construction,
        and ``reciprocal``/``sqrt``/``concatenate``/``kronecker`` preserve group-equality.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 3, 2, 1))
        >>> tk, tt = x.data
        >>> xs = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)         # a tied point
        >>> W = t3.T3Weights.from_t3svd(xs, sharing=(0, 0, 1))           # the grouped spectra
        >>> print(bool(W.has_shared_tucker_weights((0, 0, 1))))
        True
        >>> W2 = t3.T3Weights.from_t3svd(xs)                             # per-mode spectra: unequal
        >>> print(bool(W2.has_shared_tucker_weights((0, 0, 1))))
        False
        >>> xa = t3.t3_absorb_weights(xs, W.reciprocal())                # compatible weights ...
        >>> print(bool(np.all(xa.has_shared_tucker_factors((0, 0, 1))))) # ... keep the T3 tied
        True
        """
        match_types(T3Weights.has_shared_tucker_weights, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data)
        sharing = tuple(sharing)
        return backend_sharing.t3_tucker_weights_shared(self.data, sharing, rtol=rtol)

    def reciprocal(self) -> 'T3Weights':
        """Elementwise ``1/w`` on every edge (e.g. to form inverse-singular-value weights)."""
        return T3Weights(tuple(1.0 / w for w in self.tucker_weights),
                         tuple(1.0 / w for w in self.tt_weights))

    def sqrt(self) -> 'T3Weights':
        """Elementwise ``sqrt`` on every edge."""
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax(self.data))
        return T3Weights(tuple(xnp.sqrt(w) for w in self.tucker_weights),
                         tuple(xnp.sqrt(w) for w in self.tt_weights))

    def reverse(
            self,
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(m[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(q[i],)')
    ]:  # m[i] = n[d-1-i], q[i] = r[d-i]
        """Reverse the mode order (reverses both edge-vector tuples), matching ``TuckerTensorTrain.reverse``."""
        return T3Weights(self.tucker_weights[::-1], self.tt_weights[::-1])

    def allclose(
            self,
            other: 'T3Weights',

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the edge-weight vectors are numerically equal, per stack element:
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over the concatenated edge
        vectors (the weights ARE the mathematical object). Weights of other ranks or another stack raise. Bitwise:
        :py:meth:`corewise_equal`; ``==`` is intentionally not defined -- say which you mean."""
        match_types(T3Weights.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data, other.data)
        atol = 0.0 if atol is None else atol
        n_stack = np.ndim(self.tucker_weights[0]) - 1
        use_jax = common.tree_contains_jax((self.data, other.data))
        xnp, _, _ = common.get_backend(False, use_jax)
        diff = corewise.corewise_sub(self.data, other.data)
        dn = corewise.corewise_stack_dot(diff, diff, n_stack) ** 0.5
        rn = xnp.maximum(corewise.corewise_stack_dot(self.data, self.data, n_stack),
                         corewise.corewise_stack_dot(other.data, other.data, n_stack)) ** 0.5
        return dn <= atol + rtol * rn

    def corewise_equal(
            self,
            other: object,  # anything: False but for a T3Weights with the same arrays
    ) -> bool:
        """Bitwise equality of the stored edge vectors (``False`` on mismatch, never raises)."""
        return type(other) is type(self) and corewise.corewise_equal(self.data, other.data)

    def concatenate(
            self,
            other: Annotated[
                'T3Weights',
                Spec(name='tucker_weights', len='d',   elm_shape='C+(n_other[i],)'),
                Spec(name='tt_weights',     len='d+1', elm_shape='C+(r_other[i],)')
            ],
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i]+n_other[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i]+r_other[i],)')
    ]:
        """Per-edge concatenation with ``other`` -- the ``+`` / direct-sum combine (ranks add)."""
        match_types(T3Weights.concatenate, locals())
        return T3Weights(*ragged_operations.t3_concatenate_weights(self.data, other.data))

    def kronecker(
            self,
            other: Annotated[
                'T3Weights',
                Spec(name='tucker_weights', len='d',   elm_shape='C+(n_other[i],)'),
                Spec(name='tt_weights',     len='d+1', elm_shape='C+(r_other[i],)')
            ],
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i]*n_other[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i]*r_other[i],)')
    ]:
        """Per-edge Kronecker product with ``other`` -- the Hadamard (elementwise-product) combine (ranks
        multiply): the weights of ``A ⊙ B`` are the Kronecker products of the edge weights."""
        match_types(T3Weights.kronecker, locals())
        return T3Weights(*ragged_operations.t3_kronecker_weights(self.data, other.data))

    def unstack(self):  # an array-like tree of T3Weights, one leaf per element of the stack
        """Unstack a stack of weights into an array-like tree (mirrors ``TuckerTensorTrain.unstack``)."""
        result_tuple = stacking.basic_ragged_unstack(self.data, 1)
        return stacking.apply_func_to_leaf_subtrees(result_tuple, lambda x: T3Weights(*x), self.data)

    @staticmethod
    def stack(xx) -> 'T3Weights':  # array-like tree of T3Weights -> one stacked T3Weights
        """Stack an array-like tree of T3Weights into one (mirrors ``TuckerTensorTrain.stack``)."""
        xx_tuples = stacking.apply_func_to_leaf_subtrees(xx, lambda x: x.data, None)
        return T3Weights(*stacking.basic_ragged_stack(xx_tuples))

    @classmethod
    def from_t3svd(
            cls,
            x: 'TuckerTensorTrain',
            **kwargs,  # as x.t3svd takes them
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(m[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(k[i],)')
    ]:  # the singular values of x.t3svd(**kwargs), whose ranks are m and k
        """The singular values of ``x`` as a weight object -- the canonical (unmodified) σ's, so
        ``from_t3svd(x).reciprocal()`` is the inverse-σ (Grasedyck-Kramer) weighting. ``**kwargs`` pass to
        :py:meth:`t3svd`; the weights are shape-consistent with the ``t3svd`` result (with ``x`` itself when
        ``x`` has minimal ranks, the usual case). The exception is a boundary leg left open that is wider than the rank
        of its unfolding: it has fewer singular values than its size, and the weights do not fit there.

        The σ's are per-coordinate **in the T3-SVD gauge**. As a tangent metric
        (``T3FrameWeights.from_t3weights``) they pair with a frame whose Tucker basis is the singular
        basis -- build it with :py:func:`~t3toolbox.tangent_vectors.t3svd_orthogonal_representations`
        (one SVD, gauge-preserving), not with the default ``t3_orthogonal_representations(x)``, whose
        re-orthogonalization rotates the basis arbitrarily."""
        _, tucker_svals, tt_svals = x.t3svd(**kwargs)
        return cls(tuple(tucker_svals), tuple(tt_svals))


def t3_absorb_weights(
        x: 'TuckerTensorTrain',
        weights: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(n[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(r[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack
) -> Annotated['TuckerTensorTrain', Spec(properties='squashed if x, minimal ranks if x')]:
    """Contract diagonal edge weights into ``x``'s cores (shape-preserving): the returned
    ``TuckerTensorTrain`` represents the fully-weighted network. ``weights`` must match ``x``'s ranks;
    each axis of its stack has the size of ``x``'s, or 1: one set of weights for that axis. See
    :py:func:`t3toolbox.backend.algebra.t3_operations.t3_absorb_weights` for the side-conventions."""
    match_types(t3_absorb_weights, locals(), notes={'weights': ragged_operations._ONE_FOR_A_STACK})
    return TuckerTensorTrain(*ragged_operations.t3_absorb_weights(x.data, weights.data))


def t3_weighted_norm(
        x: 'TuckerTensorTrain',
        weights: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(n[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(r[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack

        use_orthogonalization: bool = True,  # for numerical stability (as the backend / uniform twins)
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt norm ``||absorb_weights(x, weights)||`` (returns an array of shape
    ``stack_shape``; a scalar when unstacked). ``use_orthogonalization`` passes through to the backend
    (the kwarg its backend and uniform twins always had). A wide boundary leg is read against ones."""
    match_types(t3_weighted_norm, locals(), notes={'weights': ragged_operations._ONE_FOR_A_STACK})
    return ragged_linalg.t3_weighted_norm(x.data, weights.data,
                                          use_orthogonalization=use_orthogonalization)


def t3_weighted_inner(
        x_A: Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(nA[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(rA[i], nA[i], rA[i+1])')
        ],
        weights_A: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(nA[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(rA[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack
        x_B: Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(nB[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(rB[i], nB[i], rB[i+1])')
        ],
        weights_B: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(nB[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(rB[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack

        use_orthogonalization: bool = True,  # for numerical stability (as the backend / uniform twins)
) -> Annotated[NDArray, Spec(shape='C')]:  # the weighted Hilbert-Schmidt inner product
    """Weighted Hilbert-Schmidt inner product of two weighted Tucker tensor trains
    ``<absorb_weights(x_A, weights_A), absorb_weights(x_B, weights_B)>``. Operands share physical shape;
    ranks/weights may differ."""
    match_types(t3_weighted_inner, locals(), notes={'weights_A': ragged_operations._ONE_FOR_A_STACK, 'weights_B': ragged_operations._ONE_FOR_A_STACK})
    return ragged_linalg.t3_weighted_inner(x_A.data, weights_A.data, x_B.data, weights_B.data,
                                           use_orthogonalization=use_orthogonalization)


if common.jax_available:
    jax.tree_util.register_pytree_node(
        TuckerTensorTrain,
        lambda x: (x.data, None),
        lambda aux_data, children: TuckerTensorTrain(*children),
    )
    jax.tree_util.register_pytree_node(
        T3Weights,
        lambda w: (w.data, None),
        lambda aux_data, children: T3Weights(*children),
    )