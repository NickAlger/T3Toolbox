# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames, points and tangent vectors of the uniform layer: :py:class:`UT3FrameSupercores`, :py:class:`UT3BasePointSupercores`,
:py:class:`UT3TangentSupercores`, and the functions of them and the frame's masks. The public names are in :py:mod:`t3toolbox.ut3`."""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, NoReturn, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.safety as safety
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.uniform_tangent_vectors import UT3FrameMasks
from t3toolbox.ut3.tucker_tensor_train import UT3Masks, UT3Supercores, _given as _given_of_t3

if common.jax_available:
    import jax

__all__ = ['UT3FrameSupercores', 'UT3FrameMasks', 'UT3BasePointSupercores', 'UT3TangentSupercores', 'orthogonal_representations', 'tangent_to_dense',
           'tangent_add', 'gauged']


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3FrameSupercores(common.ExplicitEquality):
    """The arrays of a uniform frame: the four families of :py:class:`~t3toolbox.tangent_vectors.T3Frame`, each padded and stacked into one supercore,
    and the ``shape`` of the tensors. A frame only with a :py:class:`UT3FrameMasks`, which says which slots of its four kinds of edges are in use.

    The mode index ``d`` leads, then the stack ``C``. What is in a slot that is not in use is arbitrary."""
    down_tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')]
    up_tt_supercore:        Annotated[NDArray, Spec(shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')]
    left_tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')]
    right_tt_supercore:     Annotated[NDArray, Spec(shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')]
    shape:                  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    def validate(self) -> None:
        """Check that the parts fit together: one ``d``, one stack, one width for each kind of edge, and ``shape`` within the padded ``N``."""
        match_types(UT3FrameSupercores.validate, locals(), who='UT3FrameSupercores')

    def __post_init__(self):
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))         # Python ints: a static key

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return 'UT3FrameSupercores(shape=%s, N=%d, nD=%d, nU=%d, rL=%d, rR=%d%s)' % (self.shape, self.N, self.nD, self.nU, self.rL, self.rR, ss)

    @property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
    ]:
        """The four arrays, ``(down, up, left, right)``, as the backend's functions take them."""
        return self.down_tucker_supercore, self.up_tt_supercore, self.left_tt_supercore, self.right_tt_supercore

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.down_tucker_supercore.shape[0]

    @property
    def N(self) -> int:
        """The padded mode size."""
        return self.down_tucker_supercore.shape[-1]

    @property
    def nD(self) -> int:
        """The padded down rank."""
        return self.down_tucker_supercore.shape[-2]

    @property
    def nU(self) -> int:
        """The padded up rank."""
        return self.up_tt_supercore.shape[-2]

    @property
    def rL(self) -> int:
        """The padded left rank."""
        return self.left_tt_supercore.shape[-1]

    @property
    def rR(self) -> int:
        """The padded right rank."""
        return self.right_tt_supercore.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.down_tucker_supercore.shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax(self.supercores)


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3BasePointSupercores(common.ExplicitEquality):
    """The arrays of a point ``x`` with a frame at it: the frame's, and the centers ``(Vc, Hc)``, one for each of its ``2d`` slots. Each center, alone in
    its slot of the frame, gives ``x``. The centers stand where the coordinates of a tangent vector do, and are read through the frame's masks as those are.

    :py:func:`orthogonal_representations` makes one from a :py:class:`~t3toolbox.ut3.UT3Supercores`."""
    frame: UT3FrameSupercores
    centers: Tuple[
        Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    def validate(self) -> None:
        """Check that the centers fit the frame's slots, with the frame's stack."""
        match_types(UT3BasePointSupercores.validate, locals(), who='UT3BasePointSupercores')

    def __post_init__(self):
        if isinstance(self.centers, list):
            object.__setattr__(self, 'centers', tuple(self.centers))
        self.validate()

    def __repr__(self) -> str:
        return 'UT3BasePointSupercores(%r)' % (self.frame,)

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.frame.d

    @property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        """The mode sizes of the tensor."""
        return self.frame.shape

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.frame.stack_shape

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax((self.frame.supercores, self.centers))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3TangentSupercores(common.ExplicitEquality):
    """The arrays of a uniform tangent vector: a frame's, and coordinates ``(V, H)`` in its slots. ``V[i]`` stands on the frame's up edge and the mode,
    ``H[i]`` on its left, down and right edges, so the masks of a tangent vector are its frame's, the same for a whole stack ``K`` of vectors at a frame.

    The coordinates alone determine no tensor: at another frame the same numbers are another vector."""
    frame: UT3FrameSupercores
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    def validate(self) -> None:
        """Check that the coordinates fit the frame's slots, with a stack that ends with the frame's."""
        match_types(UT3TangentSupercores.validate, locals(), who='UT3TangentSupercores')

    def __post_init__(self):
        if isinstance(self.coordinates, list):
            object.__setattr__(self, 'coordinates', tuple(self.coordinates))
        self.validate()

    def __repr__(self) -> str:
        return 'UT3TangentSupercores(%r, tangent_stack_shape=%s)' % (self.frame, self.tangent_stack_shape)

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.frame.d

    @property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        """The mode sizes of the tensor."""
        return self.frame.shape

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K+C')]:
        """The whole stack: of the vectors, ``K``, then of the frame, ``C``."""
        return self.coordinates[0].shape[1:-2]

    @property
    def tangent_stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K')]:
        """The stack ``K`` of vectors at one frame."""
        return self.stack_shape[:len(self.stack_shape) - len(self.frame.stack_shape)]

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax((self.frame.supercores, self.coordinates))

    # ---- the frame and the masks stay the same
    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ) -> 'UT3TangentSupercores':
        """The vector times a number, every vector of a stack times the same one."""
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.ndim(s) != 0:
            raise TypeError('UT3TangentSupercores times a number; got %s of shape %s' % (type(s).__name__, getattr(s, 'shape', None)))
        return UT3TangentSupercores(self.frame, corewise.corewise_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ) -> 'UT3TangentSupercores':
        """The vector times ``1/s``."""
        return self * (1.0 / s)

    def __neg__(self) -> 'UT3TangentSupercores':
        return self * (-1.0)

    def _refuse_sum(self, other) -> NoReturn:
        raise TypeError('The sum of two tangent vectors is ut3.tangent_add(u, v, masks), and the difference ut3.tangent_add(u, -v, masks): they must be at one '
                        'frame, and the masks say which slots of the two frames are to be equal.')

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse_sum


def _given(frame: UT3FrameSupercores, masks: Union[UT3FrameMasks, None]) -> UT3FrameMasks:
    """The masks, or for ``None`` those on which every slot is in use."""
    if masks is not None:
        return masks
    d, C = frame.d, frame.stack_shape
    return UT3FrameMasks(*(np.ones((length,) + C + (width,), dtype=bool)
                           for length, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def _masked(v: UT3TangentSupercores, masks: Union[UT3FrameMasks, None]):
    """The frame's four supercores and the coordinates of ``v``, zero at the slots that are not in use."""
    return utv_operations.utv_apply_masks(v.frame.supercores, v.coordinates, v.shape, _given(v.frame, masks).data)


def _require_equal_frames(frame_a, masks_a, frame_b, masks_b, who):
    """Safe mode: the two frames, of one structure (the parse), are equal at the slots in use."""
    if frame_a is frame_b and all(a is b for a, b in zip(masks_a, masks_b)):
        return
    if not safety.frames_equal_or_skip(*(ufv_masking.ufv_apply_frame_masks(f.supercores, f.shape, m) for f, m in ((frame_a, masks_a), (frame_b, masks_b)))):
        raise ValueError('%s: the two are at different frames. Coordinates combine at the same frame; run inside safety.unsafe() to skip this '
                         'numerical check.' % who)


def _require_orthogonal_frame(frame, masks, who):
    """Safe mode: the frame is orthonormal at the slots in use, every element of the stack."""
    if safety.checks_active(frame.supercores):
        residual = ufv_operations.ufv_frame_orthogonality_residual(frame.supercores, frame.shape, masks)
        safety.require((residual <= safety.effective_rtol(frame.supercores)).all(),
                       '%s requires an orthonormal frame, and at the slots that the masks say are in use this one is not (the largest deviation is %.1e). Are '
                       'the masks those of this frame? To skip this check, run in unsafe mode (safety.unsafe()).' % (who, residual.max()))


def orthogonal_representations(
        x:      Annotated[UT3Supercores, Spec(point='X', properties='orthogonal(tt[d-1]) if already_left_orthogonal')],
        masks:  Union[UT3Masks, None],           # x's; required; None: every slot is in use

        already_left_orthogonal:  bool = False,  # x is left-orthogonal already, as t3svd returns it: skip that sweep
) -> Tuple[
    Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
    Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
]:  # at the widths nD = min(n, N), nU = min(nD, r r), rL = rR = r of x
    """The point ``x`` with an orthonormal frame at it, and the masks of the frame. The masks read all that is at the point, its centers and the coordinates of its
    tangent vectors; the masks of ``x`` are for ``x`` only.

    The slots in use come first on every edge, but on the two boundary legs, ``left[0]`` and ``right[d]``, which keep those of ``x``.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.orthogonal_representations(x, x_masks)
    >>> print(p.frame)
    UT3FrameSupercores(shape=(5, 6, 7), N=7, nD=3, nU=3, rL=2, rR=2)
    >>> V, H = (np.zeros_like(A) for A in p.centers)
    >>> H[1] = p.centers[1][1]                                         # one center in its slot: the point itself
    >>> v = ut3.UT3TangentSupercores(p.frame, (V, H))
    >>> print(np.allclose(ut3.tangent_to_dense(v, masks), ut3.to_dense(x, x_masks)))
    True
    """
    match_types(orthogonal_representations, locals())
    safety.check_numerical_properties(orthogonal_representations, locals())
    frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(
        x.supercores, x.shape, _given_of_t3(x, masks).data, already_left_orthogonal=already_left_orthogonal)
    return UT3BasePointSupercores(UT3FrameSupercores(*frame, x.shape), centers), UT3FrameMasks(*frame_masks)


def tangent_to_dense(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='K+C+[(rL,) if left_open]+(N[0],...,N[d-1])+[(rR,) if right_open]')]:
    """The dense tensor of a tangent vector: the sum of the ``2d`` networks in which one core of the frame gives way to a coordinate.

    Its boundary legs are the frame's ``left[0]`` and ``right[d]``. A leg is closed with ones, or with a given vector whose entry ``k`` closes slot ``k``, one
    for all or one per frame; ``'open'`` makes it an axis, zero at the slots that are not in use (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))
    >>> T = ut3.tangent_to_dense(v, masks, left_boundary='open')
    >>> print(T.shape, np.allclose(T.sum(axis=0), ut3.tangent_to_dense(v, masks)))
    (3, 5, 6, 7) True
    """
    match_types(tangent_to_dense, locals())
    frame, coordinates = _masked(v, masks)
    return utv_operations.utv_to_dense(frame, coordinates, v.shape, left_boundary, right_boundary)



def tangent_add(
        u:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
) -> Annotated[UT3TangentSupercores, Spec(frame='F')]:
    """The sum of two tangent vectors at one frame, or of two stacks of them, one by one. Its frame is that of ``u``, and the masks stay the same.

    That the two frames are equal at the slots in use is checked in safe mode; what the other slots hold does not matter. The difference is
    ``tangent_add(u, -v, masks)``.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> u, v = (ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers)) for _ in range(2))
    >>> w = ut3.tangent_add(u, 2.0 * v, masks)
    >>> print(np.allclose(ut3.tangent_to_dense(w, masks), ut3.tangent_to_dense(u, masks) + 2.0 * ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(tangent_add, locals())
    safety.check_numerical_properties(tangent_add, locals())
    return UT3TangentSupercores(u.frame, corewise.corewise_add(u.coordinates, v.coordinates))


def gauged(
        v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
    """The same tangent vector in gauged coordinates: ``V[i]`` is orthogonal to the frame's down core, and ``H[i]``, all but the last, to its left core. The frame and
    the masks stay the same. The projection is along the gauge directions, those in which the coordinates change and the vector does not.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))      # any coordinates, not gauged
    >>> g = ut3.gauged(v, masks)
    >>> print(np.allclose(ut3.tangent_to_dense(g, masks), ut3.tangent_to_dense(v, masks)))
    True
    >>> inner = [np.linalg.norm(w.coordinates[0] @ np.swapaxes(w.frame.down_tucker_supercore, -1, -2)) for w in (v, g)]
    >>> print(inner[0] > 1.0, inner[1] < 1e-12)
    True True
    """
    match_types(gauged, locals())
    safety.check_numerical_properties(gauged, locals())
    return UT3TangentSupercores(v.frame, utv_operations.utv_oblique_gauge_projection(
        v.frame.supercores, v.coordinates, v.shape, _given(v.frame, masks).data, who='gauged'))


if common.jax_available:
    jax.tree_util.register_pytree_node(                # the arrays are traced; the shape is static, a key by value
        UT3FrameSupercores,
        lambda f: (f.supercores, f.shape),
        lambda shape, cores: common._rebuilt(UT3FrameSupercores, cores, dict(
            down_tucker_supercore=cores[0], up_tt_supercore=cores[1], left_tt_supercore=cores[2], right_tt_supercore=cores[3], shape=shape)),
    )
    jax.tree_util.register_pytree_node(
        UT3BasePointSupercores,
        lambda p: ((p.frame, p.centers), None),
        lambda _, parts: common._rebuilt(UT3BasePointSupercores, jax.tree_util.tree_leaves(parts), dict(frame=parts[0], centers=parts[1])),
    )
    jax.tree_util.register_pytree_node(
        UT3TangentSupercores,
        lambda v: ((v.frame, v.coordinates), None),
        lambda _, parts: common._rebuilt(UT3TangentSupercores, jax.tree_util.tree_leaves(parts), dict(frame=parts[0], coordinates=parts[1])),
    )
