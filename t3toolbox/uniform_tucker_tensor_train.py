# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""
Uniform Tucker tensor trains (UT3): a stacked-supercore + boolean-mask representation of (a stack of)
ragged :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain` s, laid out for GPU/jit efficiency.

A UT3 pads the cores of a Tucker tensor train up to common sizes ``n`` (Tucker rank), ``r`` (TT rank),
``N`` (mode dimension), stacks the ``d`` cores onto a leading axis to form *supercores*, and records the
real extent of each padded edge with boolean masks. It is, by design, a *faster representation of the
ragged layer* -- see ``docs/uniform_equivalence_contract.md`` and the other ``docs/uniform_*.md`` notes.

Its per-mode objects (the input jets of ``probe`` and ``apply``, what ``probe`` returns, a fit's probe data) are
:py:class:`~.PackedVectors`: one packed array with the mode sizes it was packed from. The entries index is one integer
array ``(d,) + W``.
"""
import math
import numbers
import os
import numpy as np
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, BinaryIO, Dict, List, Literal, NoReturn, Optional, Sequence, Tuple, Union

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.data_preparation as data_preparation
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.sharing as backend_sharing
import t3toolbox.backend.base.common as common
import t3toolbox.safety as safety
import t3toolbox.backend.base.corewise as cw
import t3toolbox.corewise_vectors as cv
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index

if common.jax_available:
    import jax

__all__ = [
    'PackedVectors',
    'UT3Masks',
    'UniformTuckerTensorTrain',
]

@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class PackedVectors(common.ExplicitEquality):
    """A per-mode object of the uniform layer: one packed array, and the mode sizes it was packed from.

    The uniform layer holds a per-mode object (``d`` vectors, one per mode, of mode ``i``'s size ``N_i``) as one array
    whose first axis is the mode and whose last axis, the edge, is padded to one width ``N``. A zero of the padding
    cannot be told apart from a zero of the data, so the widths are carried beside the array, as a
    :py:class:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain` carries its ``shape`` beside its
    supercores. This is the form every per-mode object takes on the uniform frontend: the input jets ``ww`` of ``probe``
    and ``apply``, what ``probe`` returns, the ``c`` of the probe transposes and Hessians, the probe kind's data and
    full weight in a packed :py:class:`~t3toolbox.fitting.ProbeBatch`, and the scales of
    :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.unscale_modes`. (Apply's and
    entries' data, the entries index and a block weight have no edge, and stay one bare array.)

    - ``array``: ``(d,) + lead + (N,)``, at least two axes, the mode axis and the edge; ``lead`` is whatever the object
      has between them (the jet axes, the sample stack ``W``, ...). A jax pytree leaf.
    - ``mode_sizes``: ``(N_0, ..., N_(d-1))``, each ``0 <= N_i <= N``, Python ints: the real width of each mode.
      Static (jax ``aux_data``): two objects of the same sizes are one compilation key.

    Make one from the ragged form with :py:meth:`pack`, read it back with :py:meth:`unpack`. Every uniform method
    compares ``mode_sizes`` with its tensor's ``shape`` and the width ``N`` with its tensor's ``N``, so data of other
    widths are refused where they enter. There is no arithmetic on the class: compute on ``.array`` and wrap the result
    with ``dataclasses.replace(v, array=new)``, which keeps the mode sizes. The padding is not checked.

    The structure is checked when the object is made, and when jax rebuilds it: ``array`` is read by its ``shape``, so
    jax's abstract values pass (``jax.eval_shape``, lowering with ``jax.ShapeDtypeStruct`` arguments). ``jax.vmap``
    over the mode axis is not supported, and not always refused (its first axis is the modes); stack samples on ``W``
    instead. A per-leaf ``in_axes`` (``in_axes=(PackedVectors(1, sizes),)``) is refused by the structure check (an
    integer is not an array); ``in_axes=1`` for the whole object maps the same axis.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox import PackedVectors
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ux = t3t.UniformTuckerTensorTrain.from_t3(x)
    >>> ww = [np.random.randn(7, N) for N in x.shape]                  # the ragged form: W = (7,)
    >>> ww_p = PackedVectors.pack(ww)                                  # once
    >>> print(ww_p.array.shape, ww_p.mode_sizes)
    (3, 7, 6) (4, 5, 6)
    >>> z = ux.probe(ww_p)                                             # a PackedVectors, mode sizes ux.shape
    >>> print(type(z).__name__, z.array.shape, z.mode_sizes)
    PackedVectors (3, 7, 6) (4, 5, 6)
    >>> print(all(bool(np.allclose(a, b)) for a, b in zip(z.unpack(), x.probe(ww))))      # the ragged probe
    True

    Compute on the array and wrap the result, keeping the mode sizes:

    >>> import dataclasses
    >>> doubled = dataclasses.replace(z, array=2.0 * z.array)
    >>> print(doubled.mode_sizes, bool(np.allclose(doubled.unpack()[1], 2.0 * x.probe(ww)[1])))
    (4, 5, 6) True

    Data of other widths are refused where they enter, by their mode sizes:

    >>> ux.probe(PackedVectors.pack([np.random.randn(7, N) for N in (4, 5, 5)]))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: UniformTuckerTensorTrain.probe: ww.mode_sizes and self.shape disagree on N[2]. ...
    """
    array:       Annotated[NDArray, Spec(shape='(d,)+stack+(N,)', real='(N[i],)')]  # the packed object; a jax pytree leaf
    mode_sizes:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]        # the real widths; static (aux)

    def __post_init__(self) -> None:
        self.validate()
        object.__setattr__(self, 'mode_sizes', tuple(int(n) for n in self.mode_sizes))     # Python ints: a static key

    def validate(self) -> None:
        """Check the structure: ``array`` one array with at least the mode axis and the edge and at least one mode,
        ``mode_sizes`` one size per mode, each in ``[0, N]``. A ``TypeError`` for a wrong container, a ``ValueError``
        for a wrong count or size. Run when the object is made, and when jax rebuilds it; ``array`` is read by its
        shape and dtype, so jax's abstract values pass."""
        match_types(PackedVectors.validate, locals(), who='PackedVectors',
                    notes={'self': 'To pack a tuple or a list of d arrays use PackedVectors.pack(vectors).'}
                    if isinstance(self.array, (tuple, list)) else None)
        if int(self.array.shape[0]) == 0:
            raise ValueError('PackedVectors: array has shape %s: no mode (d >= 1)' % (tuple(self.array.shape),))

    @property
    def d(self) -> int:                            # the number of modes
        """The number of modes, the array's first axis."""
        return int(self.array.shape[0])

    @property
    def N(self) -> int:                            # the packed width
        """The packed width, the array's last axis (N >= max(mode_sizes)); a uniform method takes a PackedVectors of its
        own N."""
        return int(self.array.shape[-1])

    def __repr__(self) -> str:
        """The mode sizes, the width, the array's shape and dtype; never the values."""
        return ('PackedVectors(mode_sizes=%s, N=%d, array of shape %s, %s)'
                % (self.mode_sizes, self.N, tuple(int(n) for n in self.array.shape), self.array.dtype))

    @classmethod
    def pack(
            cls,
            vectors:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F_in[i]+stack+(N[i],)')],
            N:        Optional[int] = None,        # the packed width; None = max(N[i]); a uniform tensor's N to match it
            order:    Tuple[int, ...] = (),        # the jet shape of input jets: len(order) leading jet axes F_in[i],
                                                   #   whose sizes may differ by mode; () for anything else
    ) -> Annotated[
        'PackedVectors',
        Spec(name='array',      shape='(d,)+P+stack+(N,)', real='(N[i],)'),
        Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
    ]:  # P[j] = max over i of F_in[i][j]; the edge zero-padded to N
        """Pack a ragged per-mode object: its ``d`` arrays, each mode's edge padded with zeros to ``N``, stacked on a
        new first axis, with the widths ``N_i`` kept as ``mode_sizes``.

        ``N`` is the width to pad to: ``max(N_i)`` by default; pass a uniform tensor's ``N`` to sample it when it is
        padded wider than its largest mode (``UniformTuckerTensorTrain.from_t3(x, N=...)``). ``order`` is the jet shape
        of input jets whose jet sizes differ by mode (a line in one mode, a point in another): their ``len(order)``
        leading axes are brought to the largest size with zero coefficients, the same polynomial. Every other object
        (input jets of one jet size, data, a full weight, a residual, scales) is packed with ``order=()``, whatever its
        jets: its arrays agree in everything but the edge.

        The packing is :py:func:`t3toolbox.backend.sampling.packing.pack_vectors`, whose refusals it shares, in its own words (a
        member that is not an array, members that disagree before the edge, an ``N`` below a width); the widths are
        read after it has checked the members. A new array; numpy, or jax if a member is a jax array.

        Raises a ``TypeError`` for anything but a tuple or a list (an array: wrap a packed array with its mode sizes,
        ``PackedVectors(array, mode_sizes)``) and for an ``order`` that is not a tuple of integers.

        >>> import numpy as np
        >>> from t3toolbox import PackedVectors
        >>> y = [np.ones((3, 4)), np.ones((3, 5))]                       # W = (3,), widths 4 and 5
        >>> print(PackedVectors.pack(y))
        PackedVectors(mode_sizes=(4, 5), N=5, array of shape (2, 3, 5), float64)
        >>> print(PackedVectors.pack(y, N=8).array.shape)                # to a tensor's N
        (2, 3, 8)
        >>> line, still = np.ones((2, 3, 4)), np.ones((1, 3, 5))         # input jets: jet sizes 2 and 1, order (1,)
        >>> print(PackedVectors.pack([line, still], order=(1,)).array.shape)
        (2, 2, 3, 5)
        """
        s = match_types(PackedVectors.pack, locals(), given={'F': packing._box(order, 'PackedVectors.pack')},
                        notes=_packed_already(vectors))
        try:
            array = packing.pack_vectors(vectors, N, len(s['F']))
        except (TypeError, ValueError) as e:                     # the backend's refusal, in this method's words
            words = str(e)
            if not words.startswith('pack_vectors: '):
                raise
            raise type(e)('PackedVectors.pack: ' + words[len('pack_vectors: '):]) from e
        return cls(array, s['N'])

    def unpack(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='stack+(N[i],)')]:   # the padding cut off
        """The ragged form: ``array[i, ..., :N_i]`` for each mode (:py:func:`t3toolbox.backend.sampling.packing.unpack_vectors`
        with ``mode_sizes``), the padding cut off. On numpy, views of ``array`` (copy one before writing
        into it). Input jets packed with jet sizes that differed by mode come back with the largest, the extra
        coefficients zero: the same polynomial.

        >>> import numpy as np
        >>> from t3toolbox import PackedVectors
        >>> y = [np.random.randn(3, N) for N in (4, 5)]
        >>> back = PackedVectors.pack(y, N=8).unpack()
        >>> print([a.shape for a in back], all(bool(np.array_equal(a, b)) for a, b in zip(back, y)))
        [(3, 4), (3, 5)] True
        """
        return packing.unpack_vectors(self.array, self.mode_sizes)

    def allclose(
            self,
            other: Annotated[
                'PackedVectors',
                Spec(name='array',      shape='(d,)+stack+(N_other,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],
            rtol:   Optional[float] = None,        # None: the ambient default (safety.comparison_rtol)
            atol:   Optional[float] = None,        # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='()')]:  # one verdict for the whole object, its stacks included (a
                                                            #   norm-relative test over the real slots); numpy or jax,
                                                            #   traceable; the padding and N not read; other sizes raise
        """Whether what the two objects REPRESENT is numerically equal: their real parts, all modes together,
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over the real slots (the library's other
        ``allclose``), **one verdict for the whole object, its stacks included** (the class cannot tell a stack of base
        points from the sample or jet axes, so it gives no verdict per stack element, as a
        ``UniformTuckerTensorTrain``'s does). The padding and the packed width ``N`` are not read. It returns a boolean
        of shape ``()``, numpy or jax as the arrays are, and runs under ``jax.jit``; reduce it with ``bool(...)``.
        Structural mismatches raise, as for a ``UniformTuckerTensorTrain``: ``other`` not a ``PackedVectors``
        (``TypeError``), other mode sizes, or arrays whose shapes differ but in ``N`` (``ValueError``). ``rtol=None`` is
        the ambient default (:py:func:`t3toolbox.safety.comparison_rtol`), ``atol=None`` zero. The bitwise
        check is :py:meth:`corewise_equal`; ``==`` is not defined.

        >>> import numpy as np
        >>> from t3toolbox import PackedVectors
        >>> y = [np.ones((3, 4)), np.ones((3, 5))]
        >>> a, b = PackedVectors.pack(y), PackedVectors.pack(y, N=8)      # the same vectors, padded to 5 and to 8
        >>> print(bool(a.allclose(b)), a.corewise_equal(b))
        True False
        >>> a.allclose(PackedVectors.pack([np.ones((3, 4)), np.ones((3, 6))]))   # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: PackedVectors.allclose: other has the mode sizes (4, 6), where this has (4, 5)
        """
        if not isinstance(other, PackedVectors):
            raise TypeError('PackedVectors.allclose: other is a PackedVectors; got %s' % _given_where_packed(other))
        if other.mode_sizes != self.mode_sizes:
            raise ValueError('PackedVectors.allclose: other has the mode sizes %s, where this has %s'
                             % (other.mode_sizes, self.mode_sizes))
        mine, theirs = tuple(self.array.shape), tuple(other.array.shape)
        if mine[:-1] != theirs[:-1]:
            raise ValueError("PackedVectors.allclose: other's array has shape %s but its width, where this has %s"
                             % (theirs, mine))
        if rtol is None:
            rtol = safety.comparison_rtol((self.array, other.array))
        atol = 0.0 if atol is None else atol
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax((self.array, other.array)))
        width = min(self.N, other.N)                             # every real slot is below both widths
        real = _real_slots(self.mode_sizes, width, len(mine))    # HOST bool: the real slots
        a = xnp.where(real, self.array[..., :width], xnp.zeros((), dtype=self.array.dtype))
        b = xnp.where(real, other.array[..., :width], xnp.zeros((), dtype=other.array.dtype))
        diff = xnp.sqrt(xnp.sum(xnp.abs(a - b) ** 2))
        ref = xnp.maximum(xnp.sqrt(xnp.sum(xnp.abs(a) ** 2)), xnp.sqrt(xnp.sum(xnp.abs(b) ** 2)))
        return diff <= atol + rtol * ref

    def corewise_equal(
            self,
            other: object,  # a PackedVectors; anything else is not equal
    ) -> bool:  # the same mode sizes and width, equal arrays on the real slots
        """Bitwise equality of the REPRESENTATIONS: the same mode sizes, the same array shape (width ``N`` included),
        and equal stored arrays on the real slots, compared by numpy's rule for ``nan``; the padding is not compared
        (it is don't-care: ``nan`` there leaves an object corewise-equal to itself). A Python ``bool``, ``False`` on
        any mismatch (another type among them), never raises, as ``UniformTuckerTensorTrain.corewise_equal`` (eager:
        it reads the values). For what the objects represent use :py:meth:`allclose`."""
        return (type(other) is type(self) and self.mode_sizes == other.mode_sizes
                and cw.corewise_equal(self.array, other.array,
                                      mask=_real_slots(self.mode_sizes, self.N, np.ndim(self.array))))


def _packed_already(
        vectors: object,                    # what PackedVectors.pack was given
) -> Optional[Dict[str, str]]:              # the note of its refusal where it is packed already; else None
    if isinstance(vectors, PackedVectors):
        return {'vectors': 'A PackedVectors is packed already.'}
    if packing._form(vectors) == 'uniform':
        return {'vectors': 'Wrap a packed array with its mode sizes: PackedVectors(array, mode_sizes).'}
    return None


def _given_where_packed(
        value: object,                  # what was given where a PackedVectors (or one array) is due
) -> str:                                   # how the message ends: 'a list (ragged)', 'one bare array', 'a dict'
    '''The words of a refusal for what it was given, read from the container: a tuple or a list (ragged), one bare
    array (packed, with no mode sizes), anything else by its type.'''
    form = packing._form(value)
    if form == 'ragged':
        return 'a %s (ragged)' % type(value).__name__
    if form == 'uniform':
        return 'one bare array'
    return 'a %s' % type(value).__name__


def _real_slots(
        mode_sizes:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        N:           int,  # the width of the edge
        ndim:        int,  # the array's number of axes, >= 2
) -> Annotated[NDArray, Spec(tags='bool', shape='(d,)+ones+(width,)')]:  # ones: ndim-2 axes of size 1; width = N; static
    '''Where a packed per-mode array of these mode sizes holds data (``j < N_i`` on the edge), broadcast over the axes
    between the mode and the edge: what masks its padding.'''
    real = np.arange(N)[None, :] < np.asarray(mode_sizes, dtype=int)[:, None]
    return real.reshape((len(mode_sizes),) + (1,) * (ndim - 2) + (N,))


_NO_OPEN_RIGHT_LEG = ('A PackedVectors keeps the mode edge last, and an open right leg follows the edge; close the leg with a vector, or call '
                      'the backend (ut3_sampling, utv_sampling) on the masked supercores, which returns (d,)+F+W+[K]+C+[(r0,)]+(N,)+(rd,).')


def _require_right_leg_closed(
        right_boundary:  Union[NDArray, Literal['open', 'ones']],  # the argument as given
        who:             str,                                    # the method, for the message
) -> None:
    """A probe-kind object of the uniform frontend is a :py:class:`PackedVectors`, which keeps the mode edge last, so it
    has no place for an open right leg, which follows the edge. Structural: a ``ValueError`` in every mode."""
    if tt_operations.tt_boundary_is_open(right_boundary):
        raise ValueError('%s: %s' % (who, _NO_OPEN_RIGHT_LEG))


def _packed_fix(
        name:   str,                                                          # the parameter: 'ww', 'c', 'scales', 'r'
        value:  object,                                                       # what was given where a PackedVectors is due, not one
        shape:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],  # the object's mode sizes
        N:      int,                                                          # the object's padded width
        order:  Tuple[int, ...],                                              # input jets: their jet shape, for the packer named; else ()
) -> str:  # how to make the PackedVectors from what was given
    jets = ', order=%r' % (order,) if isinstance(order, tuple) and order else ''   # another order: its reader's
    form = packing._form(value)
    if form == 'ragged':
        return 'pack it once with PackedVectors.pack(%s, N=%d%s)' % (name, N, jets)
    if form == 'uniform':
        return 'wrap a packed array with its mode sizes, PackedVectors(array, %s)' % (tuple(shape),)
    return 'make it with PackedVectors.pack(%s, N=%d%s)' % (name, N, jets)


def _require_packed(
        value: object,  # what was given; only a PackedVectors is not refused

        name:   str,                                                          # its parameter: 'ww', 'c', 'scales', 'r'
        who:    str,                                                          # the method: 'UniformTuckerTensorTrain.probe'
        noun:   str,                                                          # 'this tensor' | 'this tangent' | 'the frame' | 'the batch'
        shape:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],  # the object's mode sizes
        N:      int,                                                          # the object's padded width
        order:  Tuple[int, ...] = (),                                         # input jets: their jet shape, for the fix the message names
) -> Annotated[NDArray, Spec(shape='(d,)+stack+(N,)', real='(N[i],)')]:       # value.array
    '''A per-mode argument of a uniform frontend method: a :py:class:`~.PackedVectors` whose mode sizes are the
    object's ``shape`` and whose width is its ``N`` (two static tuples, so the check runs under ``jax.jit``); its
    array is returned. Anything else is a ``TypeError`` naming the fix, other mode sizes or width a ``ValueError``.'''
    if not isinstance(value, PackedVectors):
        raise TypeError('%s: %s is a PackedVectors, the packed array with the mode sizes it was packed from; got %s; '
                        '%s' % (who, name, _given_where_packed(value), _packed_fix(name, value, shape, N, order)))
    if value.mode_sizes != tuple(shape):
        raise ValueError('%s: %s has the mode sizes %s, where %s has the shape %s; data of other widths are not data '
                         'of %s' % (who, name, value.mode_sizes, noun, tuple(shape), noun))
    if value.N != N:
        raise ValueError('%s: %s' % (who, _repack(value, name, N)))
    return value.array


def _repack(value: PackedVectors, name: str, N: int) -> str:   # the way out, where a PackedVectors has another width
    return '%s is packed to N = %d, and N = %d is needed: repack it with PackedVectors.pack(%s.unpack(), N=%d)' \
        % (name, value.N, N, name, N)


def _sample_notes(
        shape:     Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],  # the object's mode sizes
        N:         int,                                                          # the object's padded width
        order:     object,                                                       # the jet shape as given, for the packer named
        **values:  object,                                                       # argument -> as given: 'ww' and a probe's 'c' (each a
                                                                                 #   PackedVectors), 'index', and 'c_array', an apply's
                                                                                 #   or entries' c (one array)
) -> Dict[str, str]:  # argument -> the way out its refusal ends with
    '''The ways out a uniform frontend sampling method adds to the refusals of its arguments: what is not a
    :py:class:`~.PackedVectors` where one is due is told how to make one (as :py:func:`_require_packed` tells it), a
    ``PackedVectors`` where one array is due its ``.array``, one of another width how to repack it, and an index how to
    pack numpy's multi-index.'''
    notes = {}
    for name, value in values.items():
        if name == 'index':
            notes.update(packing._notes('uniform', None, index=value))
        elif name == 'c_array':
            if isinstance(value, PackedVectors):
                notes['c'] = 'c has no mode axis: it is one array; a PackedVectors holds the packed array as its .array.'
        elif not isinstance(value, PackedVectors):
            fix = _packed_fix(name, value, shape, N, order if name == 'ww' else ())
            notes[name] = 'A PackedVectors is the packed array with the mode sizes it was packed from: %s.' % fix
        elif value.N != N and value.mode_sizes == tuple(shape):
            notes[name] = _repack(value, name, N) + '.'
    return notes


def _all_of(
        cls:     type,    # the class every one must have
        things:  object,  # the pieces of a join, a sequence, or the elements of a stack, nested tuples or lists
        who:     str,     # the caller, for the message
) -> List:                # them, flat and in order
    """The pieces or elements given to ``concatenate`` or ``stack``. Refuses one of another class, a bundled T3 or frame among them, whose masks would be lost."""
    if isinstance(things, (tuple, list)):
        found = [x for thing in things for x in _all_of(cls, thing, who)]
        if not found:
            raise ValueError('%s needs at least one %s; got none' % (who, cls.__name__))
        return found
    if type(things) is not cls:
        raise TypeError('%s takes %s, in a tuple or a list; got a %s' % (who, cls.__name__, type(things).__name__))
    return [things]


@dataclass(frozen=True, eq=False)  # eq=False -> the mixin's VALUE-based __hash__/__eq__ stand (a bare
class UT3Masks(common.ValueHashedMasks):  # eq=True would fail on arrays). See ValueHashedMasks.
    """Which slots of the padded rank edges of a uniform Tucker tensor train are *real*, that is, hold the tensor: two boolean arrays, ``True`` at a real slot. The rest is
    padding, where any number may stand.

    ``tucker_edge_mask[i]`` is about the edge between Tucker core ``i`` and TT core ``i``. ``tt_edge_mask[i]`` is about bond ``i``, to the left of TT core
    ``i``; the first and the last are the boundary legs::

        tt_edge_mask[0]      tt_edge_mask[1]           tt_edge_mask[d-1]          tt_edge_mask[d]
              ---------- G0 ------------------ ... ------------------ G(d-1) ----------
                         |                                            |
                         | tucker_edge_mask[0]                        | tucker_edge_mask[d-1]
                         |                                            |
                         B0                                           B(d-1)
                         |                                            |

    The rank of an edge is the number of its real slots, and may differ over the stack ``C``. The real slots are often the first ones, but need not
    be: after :py:meth:`direct_sum` there can be gaps. The mode sizes are not here: they are the ``shape`` that stands with the arrays.

    The methods from :py:meth:`direct_sum` on are those of the arrays, under the same names: ``masks.reverse()`` are the masks of ``x.reverse()``.

    **Under** ``jax.jit`` masks are data or constants, as you choose:

    - Pass them as an argument, ``jax.jit(f)(x, masks)``, and one program serves all ranks at one set of padded widths. The values are not known inside, so
      masks that do not fit are not noticed there.
    - Use them from the enclosing scope, or as a static argument (``static_argnums``), and they are constants of the program. Masks made anew with the same
      entries are equal, with one hash, and do not compile it again; other ranks do.

    Masks given as numpy arrays are copied, and the copies cannot be written to. Masks on jax, as a compiled function returns them, stay there.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> x, masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> print(masks.tucker_edge_mask.astype(int))
    [[1 1 0]
     [1 1 1]
     [1 1 0]]
    >>> print(masks.tucker_ranks, masks.tt_ranks)
    [2 3 2] [1 2 2 1]

    Made by hand, from the ranks:

    >>> tucker_ranks, tt_ranks = np.array([2, 3, 2]), np.array([1, 2, 2, 1])
    >>> print(ut3.UT3Masks(np.arange(3) < tucker_ranks[:, None], np.arange(2) < tt_ranks[:, None]) == masks)
    True
    """
    tucker_edge_mask:  Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(n,)',   value='mn')]
    tt_edge_mask:      Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)', value='mr')]

    def __post_init__(self):
        # Masks on jax, traced ones among them, stay as they are. Of others READ-ONLY copies: the value key is cached on this frozen
        # holder, so an aliased writeable caller array mutated in place would leave a stale jit cache key.
        for _f in ('tucker_edge_mask', 'tt_edge_mask'):
            _m = getattr(self, _f)
            if not common.is_jax_ndarray(_m):
                _m = np.array(_m, copy=True)
                _m.setflags(write=False)
                object.__setattr__(self, _f, _m)
        self.validate()

    def validate(self) -> None:
        """Check that these can be the masks of one tensor train: boolean, with one ``d``, one stack, and a TT mask for each of ``d + 1`` bonds. Run when the
        object is made.
        """
        match_types(UT3Masks.validate, locals(), who='UT3Masks')

    def __repr__(self) -> str:
        return 'UT3Masks(tucker_ranks=%s, tt_ranks=%s, n=%d, r=%d, stack_shape=%s)' % (
            common.ranks_in_words(self.tucker_ranks), common.ranks_in_words(self.tt_ranks), self.tucker_edge_mask.shape[-1],
            self.tt_edge_mask.shape[-1], self.stack_shape)

    @property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
    ]:
        """The two arrays, ``(tucker_edge_mask, tt_edge_mask)``, as the backend's functions take them."""
        return self.tucker_edge_mask, self.tt_edge_mask

    def to_jax(self) -> 'UT3Masks':
        """The masks on jax. Inside a compiled function called with them they are data either way; outside, what they meet is computed on jax."""
        return UT3Masks(*common.tree_to_jax(self.data))

    def to_numpy(self) -> 'UT3Masks':
        """The masks on the host. Take them back with the arrays: numpy arrays read through masks on jax give results on jax, in its precision."""
        return UT3Masks(*(np.asarray(m) for m in self.data))

    @cached_property
    def tucker_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]:
        """The Tucker ranks: the number of real slots on each Tucker edge, per stack element."""
        return self.tucker_edge_mask.sum(axis=-1)

    @cached_property
    def tt_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:
        """The TT ranks: the number of real slots on each bond, the two boundary legs included, per stack element."""
        return self.tt_edge_mask.sum(axis=-1)

    @property
    def n(self) -> int:
        """The padded Tucker rank, the width of ``tucker_edge_mask``."""
        return self.tucker_edge_mask.shape[-1]

    @property
    def r(self) -> int:
        """The padded TT rank, the width of ``tt_edge_mask``."""
        return self.tt_edge_mask.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.tucker_edge_mask.shape[1:-1]

    # ---- each of these is the masks of the result of the method of its name on the supercores
    def direct_sum(
            self,
            other: Annotated[
                'UT3Masks',
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
    ) -> Annotated[
        'UT3Masks',
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n+ny,)',   value='mn⊕mny'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r+ry,)', value='mr⊕mry')
    ]:
        """The masks of ``x.direct_sum(y)``: on every edge the mask of ``x``, then that of ``y``. If the first is padded, the real slots have a gap.

        >>> import t3toolbox.uniform as ut3
        >>> x, x_masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> y, y_masks = ut3.zeros((4, 5, 6), 2, (1, 2, 2, 1))
        >>> print(x_masks.direct_sum(y_masks).tucker_edge_mask.astype(int))
        [[1 1 0 1 1]
         [1 1 1 1 1]
         [1 1 0 1 1]]
        """
        match_types(UT3Masks.direct_sum, locals())
        return UT3Masks(*ut3_masking.ut3_direct_sum_masks(self.data, other.data))

    def direct_sum_stack(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: the whole stack
    ) -> Annotated[
        'UT3Masks',
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+S+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+S+(q,)', value='mq')
    ]:  # S what is kept of C; m = k n, q = k r, k the elements summed
        """The masks of ``x.direct_sum_stack(axis)``: on every edge, those of the elements summed, end to end."""
        return UT3Masks(*ut3_masking.ut3_direct_sum_stack_masks(self.data, axis))

    def reverse(self) -> Annotated[
        'UT3Masks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ]:  # mm[i] = mn[d-1-i], mq[i] = mr[d-i]
        """The masks of ``x.reverse()``."""
        return UT3Masks(*ut3_masking.ut3_reverse_masks(self.data))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(e,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(e+1,)+C+(r,)', value='mq')
    ]:  # e = stop - start; mm[i] = mn[start+i], mq[i] = mr[start+i]
        """The masks of ``x.segment(start, stop)``: those of the Tucker edges at its sites, and of the bonds ``start, ..., stop``, one more."""
        return UT3Masks(*ut3_masking.ut3_segment_masks(self.data, start, stop))

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3Masks'],  # in order, with one stack
    ) -> 'UT3Masks':
        """The masks of the pieces joined, at the largest widths among them.

        Where two pieces meet, slot ``k`` of one leg is joined with slot ``k`` of the other. So the two legs must have the same real slots, and not only the
        same number of them; ``ValueError`` otherwise.
        """
        pieces = _all_of(UT3Masks, list(pieces), 'UT3Masks.concatenate')
        n, r = (max((getattr(m, width) for m in pieces), default=0) for width in ('n', 'r'))        # no piece: refused below
        return UT3Masks(*ut3_masking.ut3_concatenate_masks([m.widened(n=n, r=r).data for m in pieces]))

    def widened(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at least self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at least self.r (None: self.r)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # m = n, q = r, the widths asked for; the same real slots
        """The masks of ``x.widened(n, r)``: the new slots come last and are not real. ``None`` keeps a width."""
        return UT3Masks(*ut3_masking.ut3_widened_masks(self.data, n=n, r=r))

    def narrowed(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at most self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at most self.r (None: self.r)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # m = n, q = r, the widths asked for; the same real slots
        """The masks of ``x.narrowed(n, r)``: the last slots of every edge dropped. ``None`` keeps a width.

        If one of those slots is real, ``ValueError``: dropping it would change the tensor.
        """
        for name, new, mask in (('n', n, self.tucker_edge_mask), ('r', r, self.tt_edge_mask)):
            if new is not None and not 1 <= new <= mask.shape[-1]:
                raise ValueError('UT3Masks.narrowed: %s=%d must be at least 1 and at most the present width %d' % (name, new, mask.shape[-1]))
            if new is not None and mask[..., new:].any():
                raise ValueError('UT3Masks.narrowed: %s=%d drops real slots; the last one is slot %d'
                                 % (name, new, np.flatnonzero(mask.reshape(-1, mask.shape[-1]).any(axis=0))[-1]))
        return UT3Masks(self.tucker_edge_mask[..., :n], self.tt_edge_mask[..., :r])

    def unstack(self):  # a nested tuple shaped like C of UT3Masks without a stack
        """The masks of the elements of the stack, in a nested tuple of its shape: those of ``x.unstack()``."""
        return _map_leaf_pairs(lambda masks, _: UT3Masks(*masks), *(ut3_masking.ut3_unstack_masks(self.data),) * 2, len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # a nested tuple of UT3Masks, of one n and r
    ) -> 'UT3Masks':
        """The inverse of :py:meth:`unstack`: from a nested tuple of masks, of one ``d``, ``n`` and ``r``, the masks of the stack. The ranks may differ from
        element to element.
        """
        sizes = {(len(m.tucker_edge_mask), m.n, m.r, m.stack_shape) for m in _all_of(UT3Masks, tree, 'UT3Masks.stack')}
        if len(sizes) > 1:
            raise ValueError('UT3Masks.stack: the elements must have one d, n, r and stack; got %s. Widen the narrower ones first: masks.widened(n=, r=)' % sorted(sizes))
        return UT3Masks(*ut3_masking.ut3_stack_masks(stacking.apply_func_to_leaf_subtrees(tree, lambda m: m.data, None)))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UniformTuckerTensorTrain(common.ExplicitEquality):
    """A uniform Tucker tensor train: two supercores (the data) + a :py:class:`UT3Masks` holder (the
    static structure).

    - ``tucker_supercore``: shape ``(d,) + stack_shape + (n, N)``
    - ``tt_supercore``: shape ``(d,) + stack_shape + (r, n, r)``
    - ``masks``: the :py:class:`UT3Masks` (the two rank masks; the shape mask is derived from ``shape``)

    The mode index ``d`` leads (outside the stack) so sweeps compile to ``lax.scan`` over axis 0
    (``docs/uniform_supercore_layout.md``). Ranks may differ across the stack; the physical shape may
    not (``docs/uniform_ranks_and_varieties.md``).
    """
    tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')]
    tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')]
    shape:             Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]  # the real mode sizes, one for the stack
    masks:             UT3Masks                                                     # static rank structure: two edge masks

    # ----------------------------------------------------------------- views
    @cached_property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:
        """``(tucker_supercore, tt_supercore)``."""
        return self.tucker_supercore, self.tt_supercore

    @cached_property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:
        """Raw-array view, mirroring the fields: ``(tucker_supercore, tt_supercore, shape, (2 rank masks))``.

        The first two are the supercores, which the backend's functions of the chain take, with ``shape`` as an argument of its own where they read it;
        other ``ut3_*`` functions take this whole layout. The ``UT3Masks`` holder stays a
        frontend concern.
        """
        return self.tucker_supercore, self.tt_supercore, self.shape, self.masks.data

    # ------------------------------------------------- padded (uniform) structure
    @cached_property
    def d(self) -> int:
        """Number of modes."""
        return self.tucker_supercore.shape[0]

    @cached_property
    def n(self) -> int:
        """Padded Tucker rank (``n >= max`` of the real Tucker ranks)."""
        return self.tucker_supercore.shape[-2]

    @cached_property
    def N(self) -> int:
        """Padded mode dimension (``N >= max`` of the real shapes)."""
        return self.tucker_supercore.shape[-1]

    @cached_property
    def r(self) -> int:
        """Padded TT rank (``r >= max`` of the real TT ranks)."""
        return self.tt_supercore.shape[-1]

    @cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """Stack shape (``()`` if unstacked). Lives at axes ``1 .. len(stack_shape)`` (``d`` is axis 0)."""
        return self.tucker_supercore.shape[1:-2]

    @cached_property
    def uniform_structure(self) -> Tuple[int, int, int, int, Annotated[Tuple[int, ...], Spec(name='stack_shape', value='C')]]:
        """``(d, N, n, r, stack_shape)`` -- the padded structure."""
        return self.d, self.N, self.n, self.r, self.stack_shape

    # ------------------------------------------------- original (real) structure
    # (`shape` is a stored field above -- the real mode dims, shared across the stack.)

    @cached_property
    def tucker_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]:
        """Real Tucker ranks (from ``tucker_edge_mask``; may vary across the stack)."""
        return self.masks.tucker_edge_mask.sum(axis=-1)

    @cached_property
    def tt_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:
        """Real TT ranks (from ``tt_edge_mask``; may vary across the stack)."""
        return self.masks.tt_edge_mask.sum(axis=-1)

    @cached_property
    def structure(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',        value='(N[0],...,N[d-1])')],
        Annotated[NDArray, Spec(name='tucker_ranks', tags='int', shape='(d,)+C')],
        Annotated[NDArray, Spec(name='tt_ranks',     tags='int', shape='(d+1,)+C')],
        Annotated[Tuple[int, ...], Spec(name='stack_shape',  value='C')],
    ]:
        """``(shape, tucker_ranks, tt_ranks, stack_shape)`` -- the real structure."""
        return self.shape, self.tucker_ranks, self.tt_ranks, self.stack_shape

    @cached_property
    def size(self) -> int:
        """Size of the dense tensor one element of the stack represents, ``N0*...*N(d-1)``."""
        return math.prod(self.shape)

    @cached_property
    def data_size(self) -> int:
        """The number of real entries of the cores, over the whole stack: ``to_t3().data_size`` when unstacked. The
        padding is not counted.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox as t3t
        >>> np.random.seed(0)
        >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ux = t3t.UniformTuckerTensorTrain.from_t3(x, n=5, r=4)
        >>> print(ux.data_size, x.data_size, ux.tucker_supercore.size + ux.tt_supercore.size)
        55 55 330
        """
        n, r = self.tucker_ranks, self.tt_ranks
        N = np.reshape(self.shape, (self.d,) + (1,) * len(self.stack_shape))
        return int(np.sum(n * N) + np.sum(r[:-1] * n * r[1:]))

    # ----------------------------------------------------------------- validation
    def validate(self) -> None:
        """Check that the parts fit together: the supercores and the masks have one ``d``, one stack and one padded width
        for each of ``n`` and ``r``, the masks are boolean numpy arrays, and ``shape`` has ``d`` mode sizes within the
        padded ``N``. A misfit raises ``ValueError`` (``TypeError`` for a wrong container) naming the part."""
        match_types(UniformTuckerTensorTrain.validate, locals(), who='UniformTuckerTensorTrain')

    def __post_init__(self):
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(n) for n in self.shape))         # Python ints: a static key

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return ('UniformTuckerTensorTrain(shape=%s, N=%d, n=%d, r=%d%s)'
                % (self.shape, self.N, self.n, self.r, ss))

    # ----------------------------------------------------------------- operations
    def apply_masks(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='orthogonal(tt[0]) if self, orthogonal(tt[d-1]) if self, squashed if self, minimal ranks if self, prefix masks if self')
    ]:
        """Zero the padded ("garbage") regions of the supercores (the masks are unchanged)."""
        return UniformTuckerTensorTrain(*self._masked(self.supercores), self.shape, self.masks)

    def to_dense(
            self,
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='C+[(r,) if left_open]+(N[0],...,N[d-1])+[(r,) if right_open]')]:
        """The dense tensor of this uniform Tucker tensor train (for inspection and tests: it is the full array).

        Each boundary leg is closed with ones (the default), closed with a given vector, or left open (``'open'``),
        as on the ragged :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense`. A leg here is
        ``r`` slots wide, like every bond: entry ``k`` of a closing vector closes slot ``k``, and is ignored where the slot is not
        real; an open leg is an axis of length ``r``, zero at the slots that are not real. See :doc:`/boundary_legs`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1))
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        >>> ux.r, ux.to_dense(left_boundary='open').shape    # the left leg is an axis, as wide as the bonds
        (3, (3, 4, 5, 6))
        >>> a = np.random.randn(3)                           # its slots 0 and 1 are real: x's two components
        >>> print(np.allclose(ux.to_dense(left_boundary=a), x.to_dense(left_boundary=a[:2])))
        True
        """
        match_types(UniformTuckerTensorTrain.to_dense, locals())
        return ut3_conversions.ut3_to_dense(self._masked(self.supercores), self.shape, left_boundary, right_boundary)

    # ----------------------------------------------------------------- ragged <-> uniform conversions
    @staticmethod
    def from_t3(
            x:  't3.TuckerTensorTrain',
            N:  Optional[int] = None,  # padded mode size   (default max(N[i])); pass to force a larger pad
            n:  Optional[int] = None,  # padded Tucker rank (default max(n[i]))
            r:  Optional[int] = None,  # padded TT rank     (default max(r[i]))
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='orthogonal(tt[0]) if x, orthogonal(tt[d-1]) if x, squashed if x, minimal ranks if x, prefix masks')
    ]:
        """Pack a ragged :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain` into a uniform one.

        The cores, the boundary legs included, are padded as they are (:doc:`/boundary_legs`; close the legs
        first with :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails` if wanted). Padding
        never truncates: to reduce ranks, first use
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize` (by slicing) or
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd`.

        Raises
        ------
        ValueError
            If a padded size is too small for ``x``: ``N`` below a mode size, ``n`` below a Tucker
            rank, or ``r`` below a TT rank.
        """
        match_types(UniformTuckerTensorTrain.from_t3, locals())
        return _from_cores_and_masks(*ut3_conversions.t3_to_ut3(x.data, N=N, n=n, r=r))

    def to_t3(self):  # a TuckerTensorTrain if C = (), else a nested tree (shaped like C) of them
        """Convert back to ragged form.

        Unstacked: one :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain`. Stacked: a nested tree
        of them (a varying-rank stack has no single stacked ``TuckerTensorTrain``;
        ``docs/uniform_ranks_and_varieties.md``).
        """
        def _wrap(res):
            if common.is_ndarray(res[0][0]):   # res = (tucker_cores, tt_cores) leaf
                return t3.TuckerTensorTrain(*res)
            return tuple(_wrap(r) for r in res)

        return _wrap(ut3_conversions.ut3_to_t3(self.supercores, self.shape, self.masks.data))

    def reverse(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(m, M)',    real='(mm[i], M[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(M[0],...,M[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # m[i] = n[d-1-i], M[i] = N[d-1-i], q[i] = r[d-i]; left-orthogonal if self is right-orthogonal, and conversely
        """Reverse the mode order."""
        return _from_cores_and_masks(ut3_operations.ut3_reverse(self.supercores), self.shape[::-1], ut3_masking.ut3_reverse_masks(self.masks.data))

    def segment(
            self,
            start:  int,  # the first site; Python slice rules
            stop:   int,  # one past the last site
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='orthogonal(tt[0]) if self, minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(e,)+C+(m, M)',    real='(mm[i], M[i])'),
        Spec(name='tt_supercore',           shape='(e,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  len='e'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(e,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(e+1,)+C+(q,)', value='mq')
    ]:  # the sites start..stop-1 and the bonds start..stop, at the same padded widths: M[i] = N[start+i], and so on; left-orthogonal
        #   if self is
        """The piece of this train at the sites ``start, ..., stop - 1``, as on the ragged
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment`. Its boundary legs are the cut
        bonds, so its natural reading is with both legs open (:doc:`/boundary_legs`). A piece with no site
        raises ``ValueError``. The inverse is :py:meth:`concatenate`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 2, 3), (1, 3, 2, 3, 1))
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        >>> piece = ux.segment(1, 3)
        >>> piece.shape, piece.tt_ranks.tolist()
        ((5, 6), [3, 2, 3])
        >>> print(np.allclose(piece.to_dense('open', 'open'), x.segment(1, 3).to_dense('open', 'open')))
        True
        """
        return _from_cores_and_masks(ut3_operations.ut3_segment(self.supercores, start, stop), self.shape[start:stop],
                                     ut3_masking.ut3_segment_masks(self.data[3], start, stop))

    @staticmethod
    def concatenate(
            xx: Sequence['UniformTuckerTensorTrain'],  # the pieces, in order; equal stacks, and seam masks equal slot by slot
    ) -> 'UniformTuckerTensorTrain':                   # the joined chain, at the largest padded widths
        """Join pieces end to end, as on the ragged
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.concatenate`; the inverse of :py:meth:`segment`.

        The pieces are zero-padded to common widths ``N``, ``n``, ``r``. The join contracts slot with slot, so at each seam the right end
        mask of one piece must equal the left end mask of the next slot by slot, and the stacks must be equal; otherwise ``ValueError``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 3, 2, 1)))
        >>> uy = ut3.UniformTuckerTensorTrain.concatenate([ux.segment(0, 1), ux.segment(1, 3)])
        >>> print(np.allclose(uy.to_dense(), ux.to_dense()))
        True
        """
        xx = list(xx)
        N, n, r = (max((getattr(x, width) for x in xx), default=0) for width in ('N', 'n', 'r'))   # no piece: refused below
        xx = [x.widened(n=n, r=r) for x in xx]                      # both halves ask for one width
        return _from_cores_and_masks(
            ut3_operations.ut3_concatenate([(ut3_operations._widen_modes(x.tucker_supercore, N), x.tt_supercore) for x in xx]),
            sum((x.shape for x in xx), ()),
            ut3_masking.ut3_concatenate_masks([x.masks.data for x in xx]))

    def squash_tails(
            self,
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # q[0] = 1 at a closed end, its one real slot slot 0, else r[0]; q[d] likewise
        """Contract the boundary vectors into the end TT cores, so that each closed end has one real slot: the
        closed tensor is unchanged, ``x.squash_tails(a, b).to_dense() == x.to_dense(a, b)``.

        As on the ragged :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails`, with a closing
        vector as wide as the leg, ``r``; an end given ``'open'`` is left as it
        is. See :doc:`/boundary_legs`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 4, 4, 2))
        >>> s = ut3.UniformTuckerTensorTrain.from_t3(x)
        >>> s.tt_ranks.tolist(), s.squash_tails().tt_ranks.tolist()
        ([2, 4, 4, 2], [1, 4, 4, 1])
        >>> a = np.random.randn(s.r)
        >>> print(np.allclose(s.squash_tails(a, 'open').to_dense(right_boundary='open'), s.to_dense(a, 'open')))
        True
        """
        match_types(UniformTuckerTensorTrain.squash_tails, locals())
        return _from_cores_and_masks(ut3_operations.ut3_squash_tails(self._masked(self.supercores), left_boundary, right_boundary), self.shape,
                                     ut3_masking.ut3_squash_tails_masks(self.data[3], left_boundary, right_boundary))

    def unscale_modes(
            self,
            scales: Annotated[
                'PackedVectors',
                Spec(name='array',      shape='(d,)+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # as given to the rescaling, packed
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self')
    ]:  # the Tucker supercore's last axis scaled
        """This tensor, fitted in rescaled mode coordinates, as a function of the original mode coordinates.

        The uniform twin of :py:meth:`t3toolbox.tucker_tensor_train.TuckerTensorTrain.unscale_modes`: if the
        sample of a fit had coordinate ``j`` of mode ``i`` multiplied by ``scales[i][j]``
        (:py:func:`t3toolbox.fitting.probe_rescale_modes` or
        :py:func:`t3toolbox.fitting.apply_rescale_modes`), this returns the fitted tensor in the original
        coordinates.
        ``scales`` is the ragged sequence that was given there, packed: a :py:class:`~.PackedVectors` of shape
        ``(d, N)`` with this tensor's mode sizes and ``N`` (``PackedVectors.pack(scales, N=x.N)``).
        The ranks and the masks
        stay. It calls
        :py:func:`t3toolbox.backend.sampling.data_preparation.ut3_unscale_modes` on ``scales.array``.

        Raises
        ------
        TypeError
            If ``scales`` is not a :py:class:`~.PackedVectors` (a tuple or a list:
            ``PackedVectors.pack(scales, N=x.N)``).
        ValueError
            If its mode sizes are not this tensor's ``shape`` or its width not this tensor's ``N``; or (from
            :py:func:`~t3toolbox.backend.sampling.data_preparation.ut3_unscale_modes`) its array is not ``(d, N)``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x_fitted = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> scales = [10.0 ** np.random.randn(N) for N in x_fitted.shape]   # one scale per mode coordinate
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x_fitted)
        >>> ux_original = ux.unscale_modes(ut3.PackedVectors.pack(scales, N=ux.N))
        >>> print(ux_original.tucker_supercore.shape, ux_original.shape)
        (3, 3, 6) (4, 5, 6)
        >>> print(np.allclose(ux_original.to_dense(), x_fitted.unscale_modes(scales).to_dense()))   # as on ragged
        True
        """
        who = 'UniformTuckerTensorTrain.unscale_modes'
        scales = _require_packed(scales, 'scales', who, 'this tensor', self.shape, self.N)
        return _from_cores_and_masks(data_preparation.ut3_unscale_modes(self._masked(self.supercores), scales), self.shape, self.masks.data)

    # ----------------------------------------------------------------- linear algebra
    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self, orthogonal(tt[d-1]) if self')
    ]:
        """Scale by a number, or each tensor of a stack by its own number. (Numbers only: the
        elementwise/Hadamard product of two trains is a ragged operation -- convert with ``.to_t3()`` and use
        ragged ``*``.)

        A stack of numbers (shape ``stack_shape``) lines up with the stack axes: tensor ``c`` is scaled by
        ``s[c]``, which is not numpy's alignment of ``x.to_dense() * s``.

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1),
        ...                                                                     stack_shape=(3,)))
        >>> s = np.array([2.0, -1.0, 0.5])
        >>> print(np.allclose((x * s).to_dense(), s[:, None, None, None] * x.to_dense()))
        True
        """
        cv._refuse_tensor_arithmetic(s, 'x * v')
        t3._refuse_other_layer('UniformTuckerTensorTrain.__mul__', self, s)
        if isinstance(s, UniformTuckerTensorTrain) or np.shape(s) not in ((), self.stack_shape):
            raise TypeError(
                'UniformTuckerTensorTrain.__mul__ takes a number, or one per stack element (shape stack_shape = '
                '%s); got %s of shape %s. The elementwise product of two trains or with a dense tensor is not '
                'implemented on the uniform layer: convert with .to_t3() and use the ragged * (its result generally '
                'needs re-padding anyway -- ranks multiply).' % (self.stack_shape, type(s).__name__, np.shape(s)))
        return UniformTuckerTensorTrain(*ut3_linalg.ut3_scale(self.supercores, s), self.shape, self.masks)

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * x, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self, orthogonal(tt[d-1]) if self')
    ]:
        """Scale by ``1/s``: a number, or one per stack element, lined up with the stack axes as in
        :py:meth:`__mul__`."""
        t3._refuse_other_layer('UniformTuckerTensorTrain.__truediv__', self, s)
        if np.shape(s) not in ((), self.stack_shape):
            raise TypeError('UniformTuckerTensorTrain.__truediv__ takes a number, or one per stack element (shape '
                            'stack_shape = %s); got %s of shape %s' % (self.stack_shape, type(s).__name__, np.shape(s)))
        return self * (1.0 / s)

    def allclose(
            self,
            other: Annotated[
                'UniformTuckerTensorTrain',
                Spec(name='tucker_supercore',       shape='(d,)+C+(n_other, N_other)',          real='(mn_other[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+C+(r_other, n_other, r_other)', real='(mr_other[i], mn_other[i], mr_other[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n_other,)',   value='mn_other'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r_other,)', value='mr_other')
            ],

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0

            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the two tensors are numerically equal, per stack element:
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)``. Accurate as
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose` is.

        The boundary arguments are those of :py:meth:`to_dense`, for both operands: closed with ones by default, where the two may
        differ in every padded width and in the slots of their legs. With ``'open'`` the leg is compared slot for slot, so the same slots must be
        real in both (``ValueError`` otherwise); the widths may differ. Structural mismatches (shape, stack) raise. The bitwise representation check is
        :py:meth:`corewise_equal`; ``==`` is intentionally not defined."""
        t3._refuse_other_layer('UniformTuckerTensorTrain.allclose', self, other)
        match_types(UniformTuckerTensorTrain.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.supercores + other.supercores)
        atol = 0.0 if atol is None else atol
        x, y = (z.squash_tails(left_boundary, right_boundary) for z in (self, other))
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax(x.supercores + y.supercores))
        x_cores, y_cores, *_ = ut3_linalg._masked_to_meet(x.data, y.data, 'open', 'open', 'UniformTuckerTensorTrain.allclose')
        diff = ut3_linalg._ut3_difference_norm(x_cores, y_cores, x.shape)
        x_norm, y_norm = (z.norm(left_boundary='open', right_boundary='open') for z in (x, y))
        ref = xnp.maximum(x_norm, y_norm)
        return diff <= atol + rtol * ref

    def corewise_equal(
            self,
            other: object,  # anything: False but for a UniformTuckerTensorTrain with the same representation
    ) -> bool:  # single bool: identical representations (shape, masks, AND supercores on the real slots)
        """Bitwise equality of the REPRESENTATIONS: same ``shape``, bitwise-equal rank masks, and equal stored
        supercores on the real slots, compared by numpy's rule for ``nan``; the padding is not compared (it is
        don't-care: ``nan`` there leaves a tensor corewise-equal to itself). ``False`` on any mismatch, never raises.
        For tensor-level equality (gauge doesn't matter) use :py:meth:`allclose`."""
        return (type(other) is type(self) and self.shape == other.shape
                and cw.corewise_equal(self.masks.data, other.masks.data)
                and cw.corewise_equal(self.supercores, other.supercores, mask=common._supercore_real_slots(
                    self._masked, self.supercores)))

    def __neg__(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self, orthogonal(tt[d-1]) if self')
    ]:
        return self * (-1.0)

    def __add__(
            self,
            other: object,
    ) -> NoReturn:
        """Refused (``TypeError``): a sum keeps the boundary legs and widens the bonds, and the legs of a uniform T3 are as wide
        as its bonds. :py:meth:`direct_sum` adds two uniform T3s, and :py:meth:`squash_tails` then closes the legs (:doc:`/boundary_legs`)."""
        _refuse_sum('UniformTuckerTensorTrain.__add__', self, other, 'x.direct_sum(y)')

    def direct_sum(
            self,
            other: Annotated[
                'UniformTuckerTensorTrain',
                Spec(name='tucker_supercore',       shape='(d,)+C+(n_other, N_other)',          real='(mn_other[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+C+(r_other, n_other, r_other)', real='(mr_other[i], mn_other[i], mr_other[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n_other,)',   value='mn_other'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r_other,)', value='mr_other')
            ],
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(name='tucker_supercore',       shape='(d,)+C+(n+n_other, M)',                    real='(mn[i]⊕mn_other[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(r+r_other, n+n_other, r+r_other)', real='(mr[i]⊕mr_other[i], mn[i]⊕mn_other[i], mr[i+1]⊕mr_other[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n+n_other,)',   value='mn⊕mn_other'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r+r_other,)', value='mr⊕mr_other')
    ]:  # M = max(N, N_other)
        """The direct sum of the two chains, which is how uniform T3s are added: their bonds and boundary legs, and the masks of
        both, joined end to end, ``self``'s slots first. The twin of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.direct_sum`.

        The sum is in how the result is closed. With ones, the default, it is the sum of the two tensors closed with
        ones. Where ``x`` stands in the environment ``a_x``, ``b_x`` and ``y`` in ``a_y``, ``b_y``, join the vectors as the legs are joined: ``(a_x, a_y)`` on the left and
        ``(b_x, b_y)`` on the right. :py:meth:`squash_tails` with these leaves a T3 with one-slot legs. The difference is
        ``x.direct_sum(-y)``. Legs with one real slot become legs with two. See :doc:`/boundary_legs`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox as t3t
        >>> np.random.seed(0)
        >>> x, y = (t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (2, 3, 2, 1)) for _ in range(2))
        >>> ux, uy = t3t.UniformTuckerTensorTrain.from_t3(x), t3t.UniformTuckerTensorTrain.from_t3(y)
        >>> z = ux.direct_sum(uy)
        >>> print(z.tt_ranks, np.allclose(z.to_dense(), x.to_dense() + y.to_dense()))
        [4 6 4 2] True
        >>> a = np.random.randn(ux.r)                          # both in one environment: a on the left, ones on the right
        >>> s = z.squash_tails(np.concatenate([a, a]))
        >>> print(s.tt_ranks, np.allclose(s.to_dense(), ux.to_dense(a) + uy.to_dense(a)))
        [1 6 4 1] True
        """
        t3._refuse_other_layer('UniformTuckerTensorTrain.direct_sum', self, other)
        match_types(UniformTuckerTensorTrain.direct_sum, locals())
        N = max(self.N, other.N)
        x, y = ((ut3_operations._widen_modes(z.tucker_supercore, N), z.tt_supercore) for z in (self, other))
        return _from_cores_and_masks(ut3_linalg.ut3_direct_sum(x, y), self.shape,
                                     ut3_masking.ut3_direct_sum_masks(self.masks.data, other.masks.data))

    def __sub__(
            self,
            other: object,
    ) -> NoReturn:
        """Refused (``TypeError``), as :py:meth:`__add__` is: ``x.direct_sum(-y)`` is the difference."""
        _refuse_sum('UniformTuckerTensorTrain.__sub__', self, other, 'x.direct_sum(-y)')

    def __radd__(
            self,
            other: object,
    ) -> NoReturn:
        """Refused (``TypeError``), as :py:meth:`__add__` is; the builtin ``sum`` comes here, with ``0`` on the left."""
        _refuse_sum('UniformTuckerTensorTrain.__radd__', self, other, 'x.direct_sum(y)')

    def __rsub__(
            self,
            other: object,
    ) -> NoReturn:
        """Refused (``TypeError``), as :py:meth:`__sub__` is."""
        _refuse_sum('UniformTuckerTensorTrain.__rsub__', self, other, 'x.direct_sum(-y)')

    def direct_sum_stack(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: the whole stack
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(name='tucker_supercore',       shape='(d,)+S+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+S+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+S+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+S+(q,)', value='mq')
    ]:  # S what is kept of C; m = k n, q = k r, k the elements summed; mm[i], mq[i]: their masks joined end to end
        """The direct sum of the elements of the stack over one or more stack axes: :py:meth:`direct_sum` of one after the
        other, the last axis summed varying fastest. The rest of the stack is kept.

        Closed with ones, the default, it is the sum of the elements closed with ones. In general the elements' closing vectors
        are joined end to end, as the legs are: ``np.tile(a, k)`` for ``k`` elements in one environment ``a``
        (:doc:`/boundary_legs`). The ranks may differ over the stack.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox as t3t
        >>> np.random.seed(0)
        >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        >>> total = t3t.UniformTuckerTensorTrain.from_t3(x).direct_sum_stack(axis=1)
        >>> print(total.stack_shape, np.allclose(total.to_dense(), x.to_dense().sum(axis=1)))
        (2,) True
        >>> print(total.tt_ranks[:, 0], total.squash_tails().tt_ranks[:, 0])      # the legs too, until they are closed
        [3 6 6 3] [1 6 6 1]
        """
        return _from_cores_and_masks(ut3_linalg.ut3_direct_sum_stack(self.supercores, axis), self.shape,
                                     ut3_masking.ut3_direct_sum_stack_masks(self.data[3], axis))

    def inner(
            self,
            other: Annotated[
                'UniformTuckerTensorTrain',
                Spec(name='tucker_supercore',       shape='(d,)+C+(n_other, N_other)',          real='(mn_other[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+C+(r_other, n_other, r_other)', real='(mr_other[i], mn_other[i], mr_other[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n_other,)',   value='mn_other'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r_other,)', value='mr_other')
            ],
            left_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r, r_other) | C+(r, r_other)')]
            ] = 'ones',  # 'open' needs the same slots real in both
            right_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r, r_other) | C+(r, r_other)')]
            ] = 'ones',  # 'open' needs the same slots real in both

            *,
            use_orthogonalization: bool = True,  # for numerical stability
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """Hilbert-Schmidt inner product with another uniform Tucker tensor train.

        Boundary legs as on the ragged :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner`:
        ``'ones'`` closes each operand's leg with ones, a matrix, ``(r, r_other)``,
        stands between the two, ``'open'`` contracts the leg between the operands, slot ``k`` with slot ``k``, so the same slots
        must be real in both (``ValueError`` otherwise); the widths may differ. See :doc:`/boundary_legs`. ``use_orthogonalization=True`` orthogonalizes both
        operands first, for numerical stability; ``False`` is the plain zipper.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1))
        >>> y = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 2, 2), (2, 2, 2, 2))
        >>> ux, uy = ut3.UniformTuckerTensorTrain.from_t3(x), ut3.UniformTuckerTensorTrain.from_t3(y)
        >>> print(np.allclose(ux.inner(uy), np.sum(x.to_dense() * y.to_dense())))
        True
        >>> print(np.allclose(ux.inner(uy, left_boundary='open'), x.inner(y, left_boundary='open')))
        True
        """
        t3._refuse_other_layer('UniformTuckerTensorTrain.inner', self, other)
        match_types(UniformTuckerTensorTrain.inner, locals())
        x, y, *legs = ut3_linalg._masked_to_meet(self.data, other.data, left_boundary, right_boundary, 'ut3_inner_product')
        return ut3_linalg.ut3_inner(x, y, self.shape, *legs, use_orthogonalization=use_orthogonalization)

    def norm(
            self,
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',

            *,
            use_orthogonalization: bool = True,  # for numerical stability
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """Hilbert-Schmidt (Frobenius) norm of the represented tensor, ``np.linalg.norm(x.to_dense(a, b))`` over
        the non-stack axes: a closed leg is contracted with its vector, an open leg (``'open'``) is an axis
        (:doc:`/boundary_legs`). Orthogonalizes first by default (stable); ``jax.grad`` through it is finite on
        any padded train (the derivative never goes through the SVD --
        :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_norm`). With ``use_orthogonalization=False`` it is the
        root of ``<x, x>``, right only where the square of the norm is representable in the dtype (in float32, a norm
        between about 1e-19 and 1e19).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 2))
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        >>> print(np.allclose(ux.norm(), np.linalg.norm(x.to_dense())))
        True
        >>> print(np.allclose(ux.norm(left_boundary='open'), np.linalg.norm(x.to_dense(left_boundary='open'))))
        True
        """
        match_types(UniformTuckerTensorTrain.norm, locals())
        return ut3_linalg.ut3_norm(self._masked(self.supercores), self.shape, left_boundary, right_boundary,
                                   use_orthogonalization=use_orthogonalization)

    # ----------------------------------------------------------------- sampling / evaluation
    def entries(
            self,
            index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+C+[(r,) if left_open]+[(r,) if right_open]')]:
        """Entry/entries of the represented dense tensor at ``index``, evaluated without forming it: the uniform twin of
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries` (one call of
        :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_entries`).

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``'open'``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        ``index`` is one integer array of shape ``(d,) + W``, row ``m`` the coordinates in mode ``m``: numpy's
        multi-index stacked, ``np.stack(idx)``, or :py:func:`t3toolbox.backend.sampling.packing.pack_index` of it, which checks
        the members first. (A fit names no backend module: its batch packs its own index. A direct call on numpy's
        multi-index is the one place a frontend user names ``packing``.) The result is the ragged method's at
        ``tuple(index)``, of shape ``W + C``. An index has no edge: nothing is padded, and a negative coordinate counts
        from its mode's own size, not from the padded ``N``. Every way of asking for entries, ragged and uniform:
        ``docs/entries_apply_probe.md``, "The ways of asking for entries". Precondition-free (exact for any cores).

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Raises
        ------
        TypeError
            If ``index`` is a tuple or a list (numpy's multi-index is the ragged layer's form: pack it with
            ``packing.pack_index(index)``), a :py:class:`~.PackedVectors`, or anything but one array.
        ValueError
            If ``index`` does not have ``d`` rows, or its dtype is not an integer one (a bool array included).
        IndexError
            If a coordinate of a numpy index is out of range for its mode (a jax index is not checked).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> from t3toolbox.backend.sampling.packing import pack_index
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> print(bool(abs(float(x.entries(np.array([3, 5, 7]))) - float(x.to_dense()[3, 5, 7])) < 1e-9))
        True
        >>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))      # numpy's multi-index, W = (3,)
        >>> print(bool(np.allclose(x.entries(pack_index(idx)), x.to_dense()[idx])))
        True
        >>> x.entries(idx)                                          # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        TypeError: UniformTuckerTensorTrain.entries: index must be one array whose first axis is the modes ...
        """
        match_types(UniformTuckerTensorTrain.entries, locals(),
                    notes=_sample_notes(self.shape, self.N, (), index=index))
        cores = self._masked(self.supercores)
        return ut3_sampling.ut3_entries(cores, uniform_index(index, self.shape),
                                        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)

    def apply(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')]:
        """Contract the represented tensor with vectors in **all** modes, without forming it: the uniform twin of
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply` (one call of
        :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_apply` on ``ww.array``; a scalar per sample and stack element).

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``'open'``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        ``ww`` is a :py:class:`~.PackedVectors` of this tensor's mode sizes and width ``N``: ``PackedVectors.pack(ww,
        N=x.N)`` from the ragged input jets (with ``order=order`` when their jet sizes differ by mode). Precondition-free
        (exact for any cores).

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Raises
        ------
        TypeError
            If ``ww`` is not a :py:class:`~.PackedVectors` (a tuple or a list: pack it once, ``PackedVectors.pack(ww,
            N=x.N)``; one bare array: wrap it with its mode sizes, ``PackedVectors(array, x.shape)``).
        ValueError
            If ``ww``'s mode sizes are not this tensor's ``shape``, or its width is not this tensor's ``N``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> print(bool(np.allclose(x.apply(ut3.PackedVectors.pack(ww)), np.einsum('ijk,i,j,k->', x.to_dense(), *ww))))
        True
        >>> x.apply(ww)                                             # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        TypeError: UniformTuckerTensorTrain.apply: ww must be a PackedVectors; got a tuple of 3 ...
        """
        match_types(UniformTuckerTensorTrain.apply, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.apply')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww))
        cores = self._masked(self.supercores)
        return ut3_sampling.ut3_apply(cores, ww.array, order=order,
                                      incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)

    def probe(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'PackedVectors',
        Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
        Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
    ]:  # z
        """Probe: contract all-but-one mode, for each mode (leaving mode ``i`` free), without forming the dense tensor:
        the uniform twin of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe` (one call of
        :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_probe` on ``ww.array``).

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``'open'``): an open left leg is an axis of the result before the mode edge. The right
        leg cannot be open here (a ``ValueError``): a :py:class:`~.PackedVectors` keeps the edge last, and the leg
        would follow it; the backend's :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_probe` returns it. See
        :doc:`/boundary_legs`.

        ``ww`` is a :py:class:`~.PackedVectors` of this tensor's mode sizes and width ``N`` (``PackedVectors.pack(ww,
        N=x.N)`` from the ragged input jets). The
        result is a ``PackedVectors`` of this tensor's mode sizes, ``(d,) + F + W + C + (N,)``; ``.unpack()`` gives the
        ``d`` arrays of the ragged method, ``F + W + C + (Ni,)``. The probe stack ``W``
        (on ``ww``) is frame-inner with the T3 stack ``C``. Precondition-free.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Raises
        ------
        TypeError
            If ``ww`` is not a :py:class:`~.PackedVectors` (a tuple or a list: pack it once, ``PackedVectors.pack(ww,
            N=x.N)``; one bare array: wrap it with its mode sizes, ``PackedVectors(array, x.shape)``).
        ValueError
            If ``ww``'s mode sizes are not this tensor's ``shape``, or its width is not this tensor's ``N``.

        See Also
        --------
        apply entries probe_corewise_tangent

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> zz = x.probe(ut3.PackedVectors.pack(ww))                # a PackedVectors, the mode sizes x.shape
        >>> print(zz.mode_sizes, [z.shape for z in zz.unpack()])    # one free mode each: (Ni,)
        (10, 11, 12) [(10,), (11,), (12,)]
        >>> print(bool(np.allclose(zz.unpack()[0], np.einsum('ijk,j,k->i', x.to_dense(), ww[1], ww[2]))))
        True
        """
        match_types(UniformTuckerTensorTrain.probe, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.probe')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww))
        _require_right_leg_closed(incoming_right, 'UniformTuckerTensorTrain.probe')
        cores = self._masked(self.supercores)
        return PackedVectors(ut3_sampling.ut3_probe(cores, ww.array, order=order,
                                                    incoming_left=incoming_left,
                                                    incoming_right=incoming_right, compiled=compiled), self.shape)

    # --------------------------------------------------------- corewise (non-manifold) sampling transposes
    def apply_corewise_transpose(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets

            c: Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')],

            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: W joins the stack

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """Corewise (non-manifold) transpose of :py:meth:`apply`: the derivative of ``⟨c, apply(ww)⟩`` in the
        supercores, a covector of the uniform core space -- for a core-wise optimizer (Adam, L-BFGS).

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        The uniform twin of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_transpose`: it
        returns a :py:class:`~t3toolbox.corewise_vectors.UT3CorewiseCotangent` with this tensor's masks, a covector
        and not a tensor. No orthogonality required. ``ww`` is a :py:class:`~.PackedVectors` of this tensor's mode
        sizes and ``N``, as for :py:meth:`apply`; ``c`` is an element of ``Y`` (``P*`` per sample), one array, with no
        metric, as in the ragged method. ``sum_over_samples=True`` (default) sums the apply stack ``W`` (``Jᵀc``; the
        Gauss-Newton gradient when ``c = M r``); ``False`` keeps ``W`` as a leading stack. ``ww`` is refused as in
        :py:meth:`apply`; ``c`` given as a ``PackedVectors`` raises a ``TypeError`` (it has no mode axis: its ``.array``
        is meant).

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        See Also
        --------
        apply probe_corewise_transpose apply_corewise_hessian

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> ww = ut3.PackedVectors.pack([np.random.randn(2, N) for N in (10, 11, 12)])   # apply stack W=(2,)
        >>> c = np.random.randn(2)                                 # c, shape=W
        >>> g = x.apply_corewise_transpose(ww, c=c)
        >>> print(type(g).__name__, g.tucker_coordinates.shape == x.tucker_supercore.shape)   # sum W -> core shapes
        UT3CorewiseCotangent True
        >>> print(x.apply_corewise_transpose(ww, c=c, sum_over_samples=False).stack_shape)   # keep W
        (2,)
        >>> v = t3m.COREWISE.randn(x)
        >>> bool(np.isclose(g.pair(v), c @ x.apply_corewise_tangent(ww, v)))
        True
        """
        match_types(UniformTuckerTensorTrain.apply_corewise_transpose, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.apply_corewise_transpose')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww, c_array=c))
        cores = self._masked(self.supercores)
        return self._cotangent(ut3_sampling.ut3_apply_corewise_transpose(cores, ww.array, c, order=order,
                                                                         sum_over_samples=sum_over_samples,
                                                                         incoming_left=incoming_left,
                                                                         incoming_right=incoming_right, compiled=compiled))

    def entries_corewise_transpose(
            self,
            index:  Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
            c:      Annotated[NDArray, Spec(space='Y',       shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')],

            sum_over_samples: bool = True,  # False: W joins the stack

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """Corewise transpose of :py:meth:`entries`: the derivative of ``⟨c, entries(index)⟩`` in the supercores (the
        one-hot :py:meth:`apply_corewise_transpose`, scattering ``c`` at ``index``). ``index`` is one integer array
        ``(d,) + W``, as for :py:meth:`entries` (a tuple or a list is refused, naming ``packing.pack_index``); ``c`` one
        array. See :py:meth:`apply_corewise_transpose` for what is returned and ``sum_over_samples``.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.entries_corewise_transpose, locals(),
                    notes=_sample_notes(self.shape, self.N, (), index=index, c_array=c))
        cores = self._masked(self.supercores)
        return self._cotangent(ut3_sampling.ut3_entries_corewise_transpose(cores, uniform_index(index, self.shape), c,
                                                                           sum_over_samples=sum_over_samples,
                                                                           incoming_left=incoming_left,
                                                                           incoming_right=incoming_right, compiled=compiled))

    def probe_corewise_transpose(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            c: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],

            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: W joins the stack

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, tilde
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, tilde

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """Corewise transpose of :py:meth:`probe`: the derivative of ``⟨c, probe(ww)⟩`` in the supercores. Like
        :py:meth:`apply_corewise_transpose` but ``c`` carries one free mode per probe: ``ww`` and ``c`` are
        :py:class:`~.PackedVectors` of this tensor's mode sizes and ``N`` (``c`` as :py:meth:`probe` returns it, or
        ``dataclasses.replace(z, array=...)`` of it), each refused as in :py:meth:`probe`.
        See :py:meth:`apply_corewise_transpose` for what is returned and ``sum_over_samples``, and for the boundary
        legs; the right leg cannot be open here, as for :py:meth:`probe`.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.probe_corewise_transpose, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.probe_corewise_transpose')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww, c=c))
        _require_right_leg_closed(incoming_right, 'UniformTuckerTensorTrain.probe_corewise_transpose')
        cores = self._masked(self.supercores)
        return self._cotangent(ut3_sampling.ut3_probe_corewise_transpose(cores, ww.array, c.array, order=order,
                                                                         sum_over_samples=sum_over_samples,
                                                                         incoming_left=incoming_left,
                                                                         incoming_right=incoming_right, compiled=compiled))

    def _masked(
            self,
            arrays: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)')],
            ],  # this tensor's supercores, a direction or a covector
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:
        """``arrays``, zero outside this tensor's real slots."""
        return ut3_masking.ut3_apply_masks(arrays, self.shape, self.masks.data)

    def _cotangent(
            self,
            arrays: Tuple[
                Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+S+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+S+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # S: the stack in front of C, [W]+[K] as the transpose left it
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+S+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+S+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """The covector of the uniform core space at this tensor with the supercores ``arrays``, masked."""
        match_types(UniformTuckerTensorTrain._cotangent, locals())
        return cv.UT3CorewiseCotangent(self._masked(arrays), self.shape, self.masks)

    def pushforward(
            self,
            v: 'cv.UT3CorewiseTangent',  # stack K+C, this tensor's masks
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self'),
        Spec(name='tucker_supercore',       shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+K+C+(q, n+n, q)', real='(mq[i], mn[i]⊕mn[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ]:  # q = r+r; mq[i] = mr[i]⊕mr[i] for 0 < i < d, but mq[0] = mr[0]⊕False and mq[d] = False⊕mr[d]
        """The tensor of the core-space vector ``v`` at this point, a uniform T3 of doubled ranks.

        The uniform twin of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.pushforward`: the sum of the
        ``2d`` trains that each have one core replaced by its direction.

        Every TT core is ``[[G, dG], [0, G]]``, so each interior slot axis has this tensor's masks twice, ``[m, m]``, and where ``x`` is
        padded the masks have gaps. The legs have two blocks like the bonds: this tensor's left leg is in the first, ``[m, False]``, and
        its right leg in the second, ``[False, m]``. :py:meth:`pushforward_boundaries` gives the closing vectors, and
        the matrices that join the chain to an object on this tensor's legs (:doc:`/boundary_legs`). ``v`` must be a
        :py:class:`~t3toolbox.corewise_vectors.UT3CorewiseTangent` with this tensor's padded shapes and masks.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)))
        >>> v = t3m.COREWISE.randn(x, (2,))
        >>> Jv = x.pushforward(v)
        >>> print(Jv.stack_shape, Jv.tt_ranks[:, 0].tolist())
        (2,) [1, 4, 6, 1]
        >>> s = 1e-6
        >>> fd = (t3m.COREWISE.retract(x, s * v).to_dense() - x.to_dense()) / s
        >>> bool(np.allclose(Jv.to_dense(), fd, atol=1e-4))
        True
        """
        directions = t3._core_directions(self, v, 'UniformTuckerTensorTrain.pushforward', 'v')
        K = directions[0].shape[1:directions[0].ndim - 2 - len(self.stack_shape)]
        return _from_cores_and_masks(ut3_operations.ut3_pushforward(self.supercores, directions), self.shape,
                                     ut3_masking.ut3_pushforward_masks(self.masks.data, K))

    def pushforward_boundaries(
            self,
            v: 'cv.UT3CorewiseTangent',  # stack K+C, this tensor's masks

            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
    ) -> Tuple[
        Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(r,) if left_open]+(q,)')],   # (a, 0); open: (I, 0)
        Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(r,) if right_open]+(q,)')],  # (0, b); open: (0, I)
    ]:  # q = r+r
        """The closing vectors of ``pushforward(v)``, ``(a, 0)`` and ``(0, b)``, from closing vectors ``a``, ``b`` of this tensor: closed with
        them, it is the derivative of ``to_dense(a, b)`` along ``v``. ``'open'`` gives ``(I, 0)`` or ``(0, I)``, row ``k`` the closing vector where the
        environment is slot ``k`` of the leg: the matrix that joins the chain to an object on this tensor's legs, in :py:meth:`inner` for one.
        Of ``v`` only the stack is read.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.manifold as t3m
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 2)))
        >>> v, b = t3m.COREWISE.randn(x), np.array([5.0, 6.0, 0.0])
        >>> left, right = x.pushforward_boundaries(v, right_boundary=b)
        >>> print(left.tolist(), right.tolist())
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] [0.0, 0.0, 0.0, 5.0, 6.0, 0.0]
        >>> s = 1e-6
        >>> fd = (t3m.COREWISE.retract(x, s * v).to_dense('ones', b) - x.to_dense('ones', b)) / s
        >>> bool(np.allclose(x.pushforward(v).to_dense(left, right), fd, atol=1e-3))
        True
        """
        match_types(UniformTuckerTensorTrain.pushforward_boundaries, locals())
        directions = t3._core_directions(self, v, 'UniformTuckerTensorTrain.pushforward_boundaries', 'v')
        return ut3_operations.ut3_pushforward_boundaries(self.supercores, directions, left_boundary, right_boundary)


    def probe_corewise_tangent(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets

            core_directions: Annotated[
                'cv.UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # this tensor's masks over the stack, whether its own have the stack M = C or more of K+C
            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'PackedVectors',
        Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
        Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
    ]:  # J v
        """The corewise forward derivative of :py:meth:`probe` on supercores: ``J v`` along the core-space vector
        ``core_directions``.

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``'open'``): an open left leg is an axis of the result before the mode edge. The right
        leg cannot be open here (a ``ValueError``): a :py:class:`~.PackedVectors` keeps the edge last, and the leg
        would follow it; the backend's :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_probe` returns it. See
        :doc:`/boundary_legs`.

        ``core_directions`` is a :py:class:`~t3toolbox.corewise_vectors.UT3CorewiseTangent` with this tensor's padded
        shapes and masks. The uniform mirror of
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe_corewise_tangent`.
        ``ww`` is a :py:class:`~.PackedVectors`, as for :py:meth:`probe`, and the result is one: this
        tensor's mode sizes, ``(d,) + F + W + K + C + (N,)``.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.probe_corewise_tangent, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.probe_corewise_tangent')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww))
        _require_right_leg_closed(incoming_right, 'UniformTuckerTensorTrain.probe_corewise_tangent')
        directions = self._masked(t3._core_directions(self, core_directions, 'UniformTuckerTensorTrain.probe_corewise_tangent'))
        cores = self._masked(self.supercores)
        z = ut3_sampling.ut3_probe_corewise_tangent(cores, ww.array, directions, order=order,
                                                    incoming_left=incoming_left, incoming_right=incoming_right,
                                                    compiled=compiled)
        return PackedVectors(z, self.shape)

    def probe_corewise_hessian(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            c: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],

            core_directions: Annotated[
                'cv.UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # this tensor's masks over the stack, whether its own have the stack M = C or more of K+C
            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: W joins the stack

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """The corewise Hessian of :py:meth:`probe` on supercores: the second derivative of ``<c, z>`` in the
        supercores, applied to ``core_directions`` (as :py:meth:`probe_corewise_tangent` takes it), a covector. The
        uniform mirror of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe_corewise_hessian`. ``ww``
        and ``c`` are :py:class:`~.PackedVectors` of this tensor's mode sizes and ``N``, each refused as in
        :py:meth:`probe`. It is the Hessian of ``phi_c(x) = <c, z(x)>``, not of a fit; at ``c = M r`` it is the term
        the exact Hessian adds to Gauss-Newton.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. The right leg cannot be open here, as for :py:meth:`probe`. See
        :doc:`/boundary_legs`.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.probe_corewise_hessian, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.probe_corewise_hessian')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww, c=c))
        _require_right_leg_closed(incoming_right, 'UniformTuckerTensorTrain.probe_corewise_hessian')
        directions = self._masked(t3._core_directions(self, core_directions, 'UniformTuckerTensorTrain.probe_corewise_hessian'))
        cores = self._masked(self.supercores)
        return self._cotangent(ut3_sampling.ut3_probe_corewise_hessian(cores, ww.array, c.array, directions, order=order,
                                                                       sum_over_samples=sum_over_samples,
                                                                       incoming_left=incoming_left,
                                                                       incoming_right=incoming_right, compiled=compiled))

    def apply_corewise_tangent(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets

            core_directions: Annotated[
                'cv.UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # this tensor's masks over the stack, whether its own have the stack M = C or more of K+C
            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[NDArray, Spec(name='J v', space='P', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
        """The corewise forward derivative of :py:meth:`apply` on supercores, as :py:meth:`probe_corewise_tangent`. The
        uniform mirror of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_tangent`. ``ww``
        is a :py:class:`~.PackedVectors`, as for :py:meth:`apply`.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.apply_corewise_tangent, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.apply_corewise_tangent')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww))
        directions = self._masked(t3._core_directions(self, core_directions, 'UniformTuckerTensorTrain.apply_corewise_tangent'))
        cores = self._masked(self.supercores)
        return ut3_sampling.ut3_apply_corewise_tangent(cores, ww.array, directions, order=order,
                                                       incoming_left=incoming_left, incoming_right=incoming_right,
                                                       compiled=compiled)

    def apply_corewise_hessian(
            self,
            ww: Annotated[
                'PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets

            c: Annotated[NDArray, Spec(space='P*', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')],

            core_directions: Annotated[
                'cv.UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # this tensor's masks over the stack, whether its own have the stack M = C or more of K+C
            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: W joins the stack

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """The corewise Hessian of :py:meth:`apply` on supercores, as :py:meth:`probe_corewise_hessian`. ``ww`` is a
        :py:class:`~.PackedVectors`, as for :py:meth:`apply`; ``c`` one array (a ``PackedVectors`` there raises a
        ``TypeError``: it has no mode axis). It is the Hessian of ``phi_c(x) = <c, z(x)>``, not of a fit; at
        ``c = M r`` it is the term the exact Hessian adds to Gauss-Newton.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.apply_corewise_hessian, locals(),
                    given={'F': packing._box(order, 'UniformTuckerTensorTrain.apply_corewise_hessian')},
                    notes=_sample_notes(self.shape, self.N, order, ww=ww, c_array=c))
        directions = self._masked(t3._core_directions(self, core_directions, 'UniformTuckerTensorTrain.apply_corewise_hessian'))
        cores = self._masked(self.supercores)
        return self._cotangent(ut3_sampling.ut3_apply_corewise_hessian(cores, ww.array, c, directions, order=order,
                                                                       sum_over_samples=sum_over_samples,
                                                                       incoming_left=incoming_left,
                                                                       incoming_right=incoming_right, compiled=compiled))

    def entries_corewise_tangent(
            self,
            index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool

            core_directions: Annotated[
                'cv.UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # this tensor's masks over the stack, whether its own have the stack M = C or more of K+C

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[NDArray, Spec(name='J v', space='Y*', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
        """The corewise forward derivative of :py:meth:`entries` on supercores, as :py:meth:`probe_corewise_tangent`.
        The uniform mirror of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries_corewise_tangent`.
        ``index`` is one integer array ``(d,) + W``, as for :py:meth:`entries`.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.entries_corewise_tangent, locals(),
                    notes=_sample_notes(self.shape, self.N, (), index=index))
        directions = self._masked(t3._core_directions(self, core_directions, 'UniformTuckerTensorTrain.entries_corewise_tangent'))
        cores = self._masked(self.supercores)
        return ut3_sampling.ut3_entries_corewise_tangent(cores, uniform_index(index, self.shape), directions,
                                                         incoming_left=incoming_left, incoming_right=incoming_right,
                                                         compiled=compiled)

    def entries_corewise_hessian(
            self,
            index:  Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
            c:      Annotated[NDArray, Spec(space='Y',       shape='W+C+[(r,) if left_open]+[(r,) if right_open]')],

            core_directions: Annotated[
                'cv.UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # this tensor's masks over the stack, whether its own have the stack M = C or more of K+C
            sum_over_samples: bool = True,  # False: W joins the stack

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'cv.UT3CorewiseCotangent',
        Spec(name='coordinates.dB',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG',         space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # this tensor's masks
        """The corewise Hessian of :py:meth:`entries` on supercores, as :py:meth:`probe_corewise_hessian`. The uniform
        mirror of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries_corewise_hessian`. ``index`` is
        one integer array ``(d,) + W``, as for :py:meth:`entries`; ``c`` one array. It is the Hessian of
        ``phi_c(x) = <c, z(x)>``, not of a fit; at ``c = M r`` it is the term the exact Hessian adds to Gauss-Newton.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`)."""
        match_types(UniformTuckerTensorTrain.entries_corewise_hessian, locals(),
                    notes=_sample_notes(self.shape, self.N, (), index=index, c_array=c))
        directions = self._masked(t3._core_directions(self, core_directions, 'UniformTuckerTensorTrain.entries_corewise_hessian'))
        cores = self._masked(self.supercores)
        return self._cotangent(ut3_sampling.ut3_entries_corewise_hessian(cores, uniform_index(index, self.shape), c, directions,
                                                                         sum_over_samples=sum_over_samples,
                                                                         incoming_left=incoming_left,
                                                                         incoming_right=incoming_right, compiled=compiled))

    def sum(
            self,
            axis: Union[None, int, Sequence[int]] = None,  # only None: a partial sum is not implemented
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """Sum the represented tensor over all physical modes (shape=stack_shape), with ones beyond the boundary legs. A partial sum (``axis``
        given) is not implemented on the uniform layer; use the ragged twin, ``x.to_t3().sum(axis)``."""
        if axis is not None:
            raise NotImplementedError(
                'Partial sum (axis given) is not implemented for UniformTuckerTensorTrain; only the full '
                'sum (axis=None) is. Use the ragged twin: x.to_t3().sum(axis).')
        return ut3_sampling.ut3_full_sum(self._masked(self.supercores))

    # ----------------------------------------------------------------- orthogonalization
    # Thin wrappers over the .data-level backend (ut3_orthogonalization): the Tucker-core ops are
    # batched-SVD rewrites; the TT left/right ops share the polymorphic orthogonalization.py sweep. All
    # re-masking and mask/rank recomputation lives in the backend.

    def down_orthogonalize_tucker_cores(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(r, m, r)', real='(mr[i], mm[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # m[i] = min(N[i], n[i])
        """Orthogonalize the Tucker cores, pushing the remainder up into the TT cores."""
        cores, masks = ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores(self.supercores, self.shape, self.masks.data)
        return _from_cores_and_masks(cores, self.shape, masks)

    def up_orthogonalize_tt_cores(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(r, m, r)', real='(mr[i], mm[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ]:  # m[i] = min(n[i], r[i] r[i+1])
        """Up-orthogonalize the TT cores, pushing the remainder down into the Tucker cores."""
        cores, masks = ut3_orthogonalization.ut3_up_orthogonalize_tt_cores(self.supercores, self.shape, self.masks.data)
        return _from_cores_and_masks(cores, self.shape, masks)

    def left_orthogonalize_tt_cores(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # q[0] = r[0], q[i+1] = min(q[i] n[i], r[i+1]) for i < d-1, q[d] = r[d]
        """Left-orthogonalize the TT cores."""
        cores, masks = ut3_orthogonalization.ut3_left_orthogonalize_tt_cores(self.supercores, self.shape, self.masks.data)
        return _from_cores_and_masks(cores, self.shape, masks)

    def right_orthogonalize_tt_cores(
            self,
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # q[d] = r[d], q[i] = min(n[i] q[i+1], r[i]) for i > 0, q[0] = r[0]
        """Right-orthogonalize the TT cores."""
        cores, masks = ut3_orthogonalization.ut3_right_orthogonalize_tt_cores(self.supercores, self.shape, self.masks.data)
        return _from_cores_and_masks(cores, self.shape, masks)

    def is_left_orthogonal(self, atol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if in left-orthogonal form (Tucker supercores down-orthogonal AND TT
        supercores left-orthogonal). A :py:meth:`t3svd` result is left-orthogonal. Non-enforcing checker;
        per-element bool array (reduce with ``.all()``); see
        :py:func:`~t3toolbox.backend.algebra.ut3_orthogonalization.ut3_orthogonality_residual`.

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        if atol is None:
            atol = safety.comparison_rtol(self.supercores)
        return ut3_orthogonalization.ut3_orthogonality_residual(self.supercores, self.shape, self.masks.data, 'left') <= atol

    def is_right_orthogonal(self, atol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if in right-orthogonal form (Tucker supercores down-orthogonal AND TT
        supercores right-orthogonal). Non-enforcing per-element checker (reduce with ``.all()``); verify
        before ``t3svd(..., assume_orthogonal=True)``.

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        if atol is None:
            atol = safety.comparison_rtol(self.supercores)
        return ut3_orthogonalization.ut3_orthogonality_residual(self.supercores, self.shape, self.masks.data, 'right') <= atol

    def minimal_ranks(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker ranks', tags='int', shape='(d,)+C')],
        Annotated[NDArray, Spec(name='tt ranks',     tags='int', shape='(d+1,)+C')],
    ]:
        """Structural minimal ranks ``(min_tucker_ranks, min_tt_ranks)`` for this UT3's shape/ranks.
        HOST numpy always, like all uniform rank metadata (masks/ranks are static structure; a jax rank
        array would leak tracers into ``aux_data``). The boundary legs keep their sizes
        (:doc:`/boundary_legs`).
        With ``sharing``, for Tucker factors tied within each group (:doc:`/sharing`)."""
        match_types(UniformTuckerTensorTrain.minimal_ranks, locals())
        return ranks.compute_minimal_ranks(self.shape, self.tucker_ranks, self.tt_ranks, sharing=sharing, use_jax=False)

    def oversampled_ranks(
            self,
            p:        int,                                                  # the rank increment, p >= 0
            sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker ranks', tags='int', shape='(d,)+C')],
        Annotated[NDArray, Spec(name='tt ranks',     tags='int', shape='(d+1,)+C')],
    ]:
        """This point's ranks plus ``p`` per stack element: the uniform twin of
        :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks`. The boundary legs
        keep their sizes and bound the bonds next to them (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.zeros((4, 6, 5), (2, 3, 2), (1, 2, 2, 1)))
        >>> [a.tolist() for a in x.oversampled_ranks(2)]
        [[4, 5, 4], [1, 4, 4, 1]]
        """
        match_types(UniformTuckerTensorTrain.oversampled_ranks, locals())
        return ranks.oversampled_ranks(self.shape, np.asarray(self.tucker_ranks), np.asarray(self.tt_ranks), p, sharing)

    def has_minimal_ranks(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if this UT3's ranks are structurally minimal. Per-element (uniform ranks
        vary across the stack), reduced over the mode axes; reduce with ``.all()`` for a single verdict.
        With ``sharing``, for Tucker factors tied within each group (:doc:`/sharing`);
        ``False`` where the Tucker ranks of a group differ."""
        match_types(UniformTuckerTensorTrain.has_minimal_ranks, locals())
        return ranks.has_minimal_ranks(self.shape, self.tucker_ranks, self.tt_ranks, sharing=sharing)

    # ----------------------------------------------------------------- T3-SVD
    def t3svd(
            self: Annotated['UniformTuckerTensorTrain', Spec(properties='tied if sharing, orthogonal(tt[0]) if assume_orthogonal')],

            max_tt_ranks: Union[
                None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d+1')]
            ] = None,  # one cap, one per bond, or one per bond and stack element, (d+1,)+C
            max_tucker_ranks: Union[
                None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d')]
            ] = None,  # one cap, one per mode, or one per mode and stack element, (d,)+C

            assume_orthogonal:  bool = False,
            sharing:            Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Tuple[
        Annotated[
            'UniformTuckerTensorTrain',
            Spec(properties='orthogonal(tt[d-1]), tied if sharing, squashed if self, prefix masks'),
            Spec(name='tucker_supercore',       shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
        ],  # left-orthogonal; mm and mq are prefixes, but at the two boundary legs: mq[0] = mr[0], mq[d] = mr[d]
        Annotated[NDArray, Spec(name='Tucker singular values', shape='(d,)+C+(n,)',   real='(mm[i],)')],
        Annotated[NDArray, Spec(name='TT singular values',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
    ]:
        """Mask-truncated T3-SVD -- the basic algorithm, matching ragged :py:meth:`TuckerTensorTrain.t3svd`
        on real parts. Always **left-orthogonal**; under truncation **not** necessarily minimal (use
        :py:meth:`rank_adjustment_sweep` to minimize). ``assume_orthogonal=True`` skips the
        orthogonalization, asserting the input is already right-orthogonal (:py:meth:`is_right_orthogonal`;
        checked in safe mode). Uniform truncates by **max rank only** -- unlike
        ragged ``t3svd`` there is no ``rtol``/``atol`` (a tolerance would make the output masks
        depend on the numbers, which the uniform layer forbids; see ``docs/uniform_ranks_and_varieties.md``).
        The new ranks are in the masks: the padded widths ``n`` and ``r`` stay, the singular values are read through the
        masks, and :py:meth:`narrowed` gives the smaller arrays. Per-stack-element ``max_*_ranks`` arrays are allowed. Returns ``(new UT3, Tucker svals, TT svals)``.

        ``sharing`` (one hashable group label per mode) is the grouped SF-T3 truncation, matching the
        ragged ``t3svd(sharing=)`` on real parts: one shared basis per group (one rank mask at every
        group mode), the group spectrum ``s_g`` reported at every group mode. The factors must already
        be tied within groups (safe mode checks; see :py:meth:`has_shared_tucker_factors`).

        The boundary legs are kept as outer legs and never truncated, as on the ragged layer. Their masks and slots stay as they
        are, gaps included (:doc:`/boundary_legs`), and the singular values of a leg stand on its real slots, the largest on the first."""
        match_types(UniformTuckerTensorTrain.t3svd, locals())
        safety.check_numerical_properties(UniformTuckerTensorTrain.t3svd, locals())
        cores, masks, ss_tucker, ss_tt = ut3_svd.ut3svd(
            self.supercores, self.shape, self.masks.data, max_tucker_ranks=max_tucker_ranks, max_tt_ranks=max_tt_ranks,
            assume_orthogonal=assume_orthogonal, sharing=sharing)
        return _from_cores_and_masks(cores, self.shape, masks), ss_tucker, ss_tt

    def has_shared_tucker_factors(
            self,
            sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode
            rtol:     Optional[float] = None,                        # relative tolerance on the factor deviation
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if the MASKED Tucker factors are tied within every sharing group --
        the uniform twin of :py:meth:`TuckerTensorTrain.has_shared_tucker_factors` (padding is
        don't-care garbage and is ignored). Non-enforcing checker; structural problems (wrong
        ``sharing`` length, unequal mode sizes or Tucker rank masks within a group) raise
        unconditionally. Reduce with ``.all()`` for a single verdict.

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
        >>> tk, tt = x.data
        >>> tied = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt))
        >>> print(bool(tied.has_shared_tucker_factors((0, 0, 1))))
        True
        >>> print(bool(ut3.UniformTuckerTensorTrain.from_t3(x).has_shared_tucker_factors((0, 0, 1))))
        False
        """
        match_types(UniformTuckerTensorTrain.has_shared_tucker_factors, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.supercores)
        return backend_sharing.ut3_tucker_factors_shared(self.supercores, self.shape, self.masks.data, sharing, rtol=rtol)

    def rank_adjustment_sweep(
            self: Annotated['UniformTuckerTensorTrain', Spec(properties='tied if sharing')],
            direction:  Literal['right_to_left', 'left_to_right'] = 'right_to_left',
            sharing:    Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(properties='tied if sharing, squashed if self, prefix masks'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ]:  # mm and mq are prefixes, but at the two boundary legs: mq[0] = mr[0], mq[d] = mr[d]
        """A single directional sweep that drops structurally-redundant ranks (the separate
        rank-minimization step; :py:meth:`t3svd` does not minimize). ``'right_to_left'`` returns a
        right-orthogonal UT3, ``'left_to_right'`` a left-orthogonal one (fully so when the input's Tucker
        cores are already orthonormal, e.g. a :py:meth:`t3svd` result -- the sweep preserves Tucker
        orthonormality but never creates it); it reaches minimal ranks **only
        if the input is orthogonal in the opposite direction** (a :py:meth:`t3svd` result is
        left-orthogonal, so ``'right_to_left'`` minimizes it).

        In the other direction it is a partial reduction, as on the ragged layer: the tensor is unchanged and
        some redundant rank may stay. The ranks are those of the ragged sweep.
        See :py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 10, 10), (9, 9, 9), (1, 9, 9, 1))
        >>> x2, _, _ = ut3.UniformTuckerTensorTrain.from_t3(x).t3svd(max_tucker_ranks=[9, 1, 9], max_tt_ranks=[1, 9, 2, 1])
        >>> print(x2.is_left_orthogonal(), x2.has_minimal_ranks())   # t3svd output: left-orth, non-minimal
        True False
        >>> good = x2.rank_adjustment_sweep('right_to_left')       # CORRECT (x2 is left-orthogonal)
        >>> print(good.has_minimal_ranks(), np.allclose(good.to_dense(), x2.to_dense()))
        True True
        >>> other = x2.rank_adjustment_sweep('left_to_right')      # the other direction: same tensor, not minimal
        >>> print(other.has_minimal_ranks(), np.allclose(other.to_dense(), x2.to_dense()))
        False True

        The new ranks are in the masks; the padded widths stay (:py:meth:`narrowed` drops trailing padding).

        With ``sharing``, the reduction is the SHARED one (the group ceiling; tied factors stay tied --
        the per-mode reduction would clip a group rank the ceiling admits and untie the group). The
        factors must already be tied within groups (safe mode checks).

        The boundary legs are kept, with their masks and slots, and bound the minimal ranks next to them (:doc:`/boundary_legs`).
        """
        match_types(UniformTuckerTensorTrain.rank_adjustment_sweep, locals())
        safety.check_numerical_properties(UniformTuckerTensorTrain.rank_adjustment_sweep, locals())
        cores, masks = ut3_svd.ut3_rank_adjustment_sweep(self.supercores, self.shape, self.masks.data, direction, sharing=sharing)
        return _from_cores_and_masks(cores, self.shape, masks)

    # ----------------------------------------------------------------- padded widths
    def widened(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at least self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at least self.r (None: self.r)
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(name='tucker_supercore',       shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq'),
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self, orthogonal(tt[0]) if self, orthogonal(tt[d-1]) if self')
    ]:  # m = n, q = r, the widths asked for; the same real slots
        """The same UT3 at larger padded widths: the arrays and masks grow by padding, the tensor and the ranks stay.
        Two UT3s that differ only in their widths can be stacked once both have the larger ones. The boundary legs
        are as wide as the bonds, so they widen with them. :py:meth:`narrowed` is the reverse.

        Examples
        --------
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> x = ut3.UniformTuckerTensorTrain.zeros((4, 6, 5), (2, 3, 2), (1, 2, 2, 1))
        >>> y = x.widened(n=5, r=4)
        >>> print((x.n, x.r), (y.n, y.r))
        (3, 2) (5, 4)
        >>> print(y.tucker_ranks.tolist(), y.tt_ranks.tolist())    # the ranks of x
        [2, 3, 2] [1, 2, 2, 1]
        """
        match_types(UniformTuckerTensorTrain.widened, locals())
        return _from_cores_and_masks(ut3_operations.ut3_widened(self.supercores, n=n, r=r), self.shape,
                                     ut3_masking.ut3_widened_masks(self.data[3], n=n, r=r))

    def narrowed(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at most self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at most self.r (None: self.r)
    ) -> Annotated[
        'UniformTuckerTensorTrain',
        Spec(name='tucker_supercore',       shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq'),
        Spec(properties='squashed if self, minimal ranks if self, prefix masks if self, orthogonal(tt[0]) if self, orthogonal(tt[d-1]) if self')
    ]:  # m = n, q = r, the widths asked for; the same real slots
        """The same UT3 at smaller padded widths: the trailing slots of every edge are dropped from the arrays and masks.
        They must be padding: a real slot past the new width raises ``ValueError``. The uniform operations that lower
        ranks (:py:meth:`t3svd`, :py:meth:`rank_adjustment_sweep`) keep the widths and put the real slots of every edge
        first, except the boundary legs', which stay where they are; so this is how to get smaller arrays afterwards. The reverse of :py:meth:`widened`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((6, 7, 5), (4, 5, 3), (1, 4, 3, 1)))
        >>> y, _, _ = x.t3svd(max_tucker_ranks=2, max_tt_ranks=2)
        >>> print((y.n, y.r), y.tucker_ranks.tolist(), y.tt_ranks.tolist())    # lower ranks, the widths of x
        (5, 4) [2, 2, 2] [1, 2, 2, 1]
        >>> z = y.narrowed(n=int(y.tucker_ranks.max()), r=int(y.tt_ranks.max()))
        >>> print((z.n, z.r), bool(np.allclose(z.to_dense(), y.to_dense())))
        (2, 2) True
        """
        match_types(UniformTuckerTensorTrain.narrowed, locals())
        cores, masks = ut3_operations.ut3_narrowed(self.supercores, self.masks.data, n=n, r=r)
        return _from_cores_and_masks(cores, self.shape, masks)

    # ----------------------------------------------------------------- stacking
    def unstack(self):  # an array-like tree (shaped like C) of unstacked UT3s
        """Unstack into an array-like tree (shaped like ``stack_shape``) of unstacked UT3s."""
        return _map_leaf_pairs(lambda cores, masks: _from_cores_and_masks(cores, self.shape, masks),
                               ut3_operations.ut3_unstack(self.supercores), ut3_masking.ut3_unstack_masks(self.data[3]), len(self.stack_shape))

    @staticmethod
    def stack(
            uxx,  # an array-like tree of UT3s
    ) -> 'UniformTuckerTensorTrain':
        """Stack an array-like tree of UT3s into one stacked UT3.

        Every leaf must share the SAME static layout -- ``shape`` and padded ``(N, n, r)`` (ranks/masks
        may differ; that is the point of a uniform stack). A mismatched pad used to die inside numpy
        with an inhomogeneous-shape error; bring the leaves to one width first
        (:py:meth:`widened`; ``from_t3(x, N=)`` for ``N``)."""
        layouts = set()
        def _collect(u):
            layouts.add((tuple(u.shape), u.d, u.N, u.n, u.r))
            return u.supercores
        cores_tree = stacking.apply_func_to_leaf_subtrees(uxx, _collect, None)
        if len(layouts) > 1:
            raise ValueError(
                'UniformTuckerTensorTrain.stack: every leaf must share the same static layout '
                '(shape, d, N, n, r); got %s. Ranks may vary, padded sizes may not -- widen the '
                'narrower ones first: x.widened(n=, r=), or from_t3(x, N=) for N.'
                % sorted(layouts))
        masks_tree = stacking.apply_func_to_leaf_subtrees(uxx, lambda u: u.masks.data, None)
        (shape, *_), = layouts
        return _from_cores_and_masks(ut3_operations.ut3_stack(cores_tree), shape, ut3_masking.ut3_stack_masks(masks_tree))

    # ----------------------------------------------------------------- dtype / copy
    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax(self.supercores)

    def to_jax(self) -> 'UniformTuckerTensorTrain':
        # Convert the SUPERCORES (data) to jax; the masks stay numpy (host structure -- a jax mask is a
        # tracer under jit and breaks the layer). See docs/contributor/uniform_pytree_composition.md.
        return UniformTuckerTensorTrain(
            common.to_jax(self.tucker_supercore), common.to_jax(self.tt_supercore), self.shape, self.masks)

    def to_numpy(self) -> 'UniformTuckerTensorTrain':
        # Supercores -> numpy; the masks are already numpy (host structure), so reuse the holder.
        return UniformTuckerTensorTrain(
            common.to_numpy(self.tucker_supercore), common.to_numpy(self.tt_supercore), self.shape, self.masks)

    def copy(self) -> 'UniformTuckerTensorTrain':
        # Deep-copy the supercores (the data leaves), like ragged T3*.copy; the static aux (shape + masks)
        # is shared (immutable structure, the same way `shape` is not duplicated).
        return UniformTuckerTensorTrain(
            self.tucker_supercore.copy(), self.tt_supercore.copy(), self.shape, self.masks)

    # ----------------------------------------------------------------- constructors
    # Pure constructors keep a `use_jax` flag for the SUPERCORES (no array input to infer from); the
    # masks are always numpy (host) structure (docs/contributor/uniform_pytree_composition.md). The ranks may vary
    # per stack element (the variety) -- a backend feature a ragged round-trip cannot express.

    @staticmethod
    def zeros(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Union[None, int, Annotated[Union[Sequence[int], NDArray], Spec(len='d')]] = None,    # None: all 1
            tt_ranks:      Union[None, int, Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]] = None,  # None: all 1
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:       bool = False,
    ) -> Annotated['UniformTuckerTensorTrain', Spec(properties='prefix masks')]:
        """Uniform Tucker tensor train of zeros.

        ``tucker_ranks``/``tt_ranks`` accept a scalar, a per-mode sequence, or a full ``(d,)+stack`` /
        ``(d+1,)+stack`` array (the variety: ranks varying per stack element). ``None`` -> all ranks 1.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> z = ut3.UniformTuckerTensorTrain.zeros((5, 6, 7), (3, 4, 2), (1, 3, 2, 1), stack_shape=(2,))
        >>> print(z.shape, z.stack_shape)
        (5, 6, 7) (2,)
        >>> print(float(np.linalg.norm(z.to_dense())))
        0.0
        """
        match_types(UniformTuckerTensorTrain.zeros, locals())
        cores, masks = ut3_constructors.ut3_zeros(shape, tucker_ranks, tt_ranks, tuple(stack_shape), use_jax=use_jax)
        return _from_cores_and_masks(cores, shape, masks)

    @staticmethod
    def ones(
            shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:      bool = False,
    ) -> Annotated['UniformTuckerTensorTrain', Spec(properties='squashed, minimal ranks, prefix masks')]:
        """Rank-1 uniform Tucker tensor train representing a tensor full of ones (every real entry == 1).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> x = ut3.UniformTuckerTensorTrain.ones((5, 6, 7), stack_shape=(2,))
        >>> print(float(np.linalg.norm(x.to_dense() - np.ones((2, 5, 6, 7)))))
        0.0
        >>> print(np.asarray(x.tucker_ranks).max(), np.asarray(x.tt_ranks).max())
        1 1
        """
        match_types(UniformTuckerTensorTrain.ones, locals())
        cores, masks = ut3_constructors.ut3_ones(shape, tuple(stack_shape), use_jax=use_jax)
        return _from_cores_and_masks(cores, shape, masks)

    @staticmethod
    def randn(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Union[int, Annotated[Union[Sequence[int], NDArray], Spec(len='d')]],    # as in zeros
            tt_ranks:      Union[int, Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]],  # as in zeros
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:       bool = False,
    ) -> Annotated['UniformTuckerTensorTrain', Spec(properties='prefix masks')]:
        """Uniform Tucker tensor train with random N(0,1) supercores.

        ``tucker_ranks``/``tt_ranks`` accept a scalar, a per-mode sequence, or a full ``(d,)+stack`` /
        ``(d+1,)+stack`` array -- the latter setting **per-stack-element ranks** (the variety) while
        keeping one padded supercore shape, which a ragged round-trip cannot express.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.randn((5, 6, 7), (3, 4, 2), (1, 3, 2, 1), stack_shape=(2,))
        >>> print(x.shape, x.stack_shape)
        (5, 6, 7) (2,)
        >>> print(np.reshape(x.tucker_ranks, (3, 2))[:, 0].tolist())   # uniform across the stack here
        [3, 4, 2]
        >>> print(bool(np.any(x.tucker_supercore != 0.0)))             # random, not zeros
        True

        Per-stack-element ranks (the variety): a full ``(d,)+stack`` array gives each stack element its
        own ranks under one padded shape.

        >>> tucker_ranks = np.array([[2, 4], [3, 5], [2, 3]])         # (d=3, stack=2)
        >>> tt_ranks = np.array([[1, 1], [2, 4], [2, 3], [1, 1]])     # (d+1=4, stack=2)
        >>> xv = ut3.UniformTuckerTensorTrain.randn((6, 7, 8), tucker_ranks, tt_ranks, stack_shape=(2,))
        >>> print(np.asarray(xv.tucker_ranks).tolist())               # ranks genuinely differ per element
        [[2, 4], [3, 5], [2, 3]]
        >>> print(xv.n, xv.r)                                         # one padded shape: n=max, r=max
        5 4
        """
        match_types(UniformTuckerTensorTrain.randn, locals())
        cores, masks = ut3_constructors.ut3_corewise_randn(shape, tucker_ranks, tt_ranks, tuple(stack_shape), use_jax=use_jax)
        return _from_cores_and_masks(cores, shape, masks)

    # Note: there are deliberately NO ``from_canonical`` / ``from_tensor_train`` / ``to_tensor_train``
    # methods. They would take *ragged* CP/TT data and round-trip through ``TuckerTensorTrain``, which is
    # ambiguous (ragged vs uniform input). Be explicit instead: build a ``TuckerTensorTrain`` (which has
    # those methods) and convert with :py:meth:`from_t3` / :py:meth:`to_t3`.

    # ----------------------------------------------------------------- save / load
    def save(
            self,
            file: Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
    ) -> None:
        """Save to a ``.npz`` file (2 supercores + 2 rank masks + the shape ints). See :py:meth:`load`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.randn((5, 6, 7), (3, 4, 2), (1, 3, 2, 1))
        >>> import os, tempfile
        >>> fname = os.path.join(tempfile.mkdtemp(), 'ut3_file.npz')
        >>> x.save(fname)
        >>> x2 = ut3.UniformTuckerTensorTrain.load(fname)
        >>> print(float(np.linalg.norm(x2.to_dense() - x.to_dense())))
        0.0
        >>> x2.shape                                       # the static shape survives the round-trip
        (5, 6, 7)
        >>> print([str(m.dtype) for m in x2.masks.data])   # rank masks come back numpy (host) bool
        ['bool', 'bool']
        """
        ut3_constructors.ut3_save(file, self.supercores, self.shape, self.masks.data)

    @staticmethod
    def load(
            file:     Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
            use_jax:  bool = False,                       # supercore type; the masks always come back numpy (host) bool
    ) -> 'UniformTuckerTensorTrain':
        """Load from a ``.npz`` file written by :py:meth:`save`.

        The supercores follow ``use_jax``; the masks stay **numpy (host) bool** (a jax mask is a tracer
        under jit and breaks the layer; ``docs/contributor/uniform_pytree_composition.md``). See :py:meth:`save` for
        an example.
        """
        return _from_cores_and_masks(*ut3_constructors.ut3_load(file, use_jax=use_jax))


def _refuse_sum(
        who:    str,                         # the operator's method, for the message
        x:      UniformTuckerTensorTrain,
        other:  object,                      # the other operand
        call:   str,                         # what adds (or subtracts) two uniform T3s
) -> NoReturn:
    """The ``TypeError`` of ``+`` and ``-``: the uniform layer has no sum that keeps the legs."""
    cv._refuse_tensor_arithmetic(other, 'x + v, x - v')
    t3._refuse_other_layer(who, x, other)
    if not isinstance(other, UniformTuckerTensorTrain):
        raise TypeError('%s: a uniform T3 has no + or -, nor sum([x, y]). Write %s, which takes a UniformTuckerTensorTrain; got %s. '
                        'The ragged layer adds a number or a dense tensor to a T3: x.to_t3().' % (who, call, type(other).__name__))
    raise TypeError('%s: a sum keeps the boundary legs and widens the bonds, and the legs of a uniform T3 are as wide as its bonds. '
                    '%s joins the legs, and closed with ones, the default, it is the result you want. Where x and y stand in an environment, close '
                    'it with their closing vectors joined end to end: %s.squash_tails(np.concatenate([a_x, a_y], axis=-1), '
                    'np.concatenate([b_x, b_y], axis=-1))' % (who, call, call))


def _from_cores_and_masks(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> 'UniformTuckerTensorTrain':
    """Wrap the supercores and the masks that the backend returns, with the shape, into one object."""
    return UniformTuckerTensorTrain(*cores, shape, UT3Masks(*masks))


def _map_leaf_pairs(
        func,         # (a leaf of the first tree, the leaf of the second at the same place) -> anything
        cores_tree,   # nested tuples, `levels` deep; the leaves are tuples themselves
        masks_tree,   # of the same nesting
        levels: int,
):  # the nested tuple of the results
    if levels == 0:
        return func(cores_tree, masks_tree)
    return tuple(_map_leaf_pairs(func, cores, masks, levels - 1) for cores, masks in zip(cores_tree, masks_tree))


def _from_data(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> 'UniformTuckerTensorTrain':
    """Wrap a backend ``.data`` tuple ``(tucker_supercore, tt_supercore, shape, (2 rank masks))`` into a
    ``UniformTuckerTensorTrain``. Every frontend operation is a thin wrapper: call the matching
    ``ut3_*`` backend function on ``self.data``, then re-wrap with this. The masks holder is the only
    frontend-side construction (the OO-frame exception to the backend/frontend razor)."""
    tk, tt, shape, masks = data
    return UniformTuckerTensorTrain(tk, tt, shape, UT3Masks(*masks))


# (ragged <-> uniform conversions are methods on UniformTuckerTensorTrain: `.from_t3` / `.to_t3`.)


###########################################


if common.jax_available:
    # UniformTuckerTensorTrain as a jax pytree: the two supercores are the (traced) children; the static
    # aux_data is ``(shape, UT3Masks)``. Both are STRUCTURE (the real mode dims + which rank slots are
    # real), not data, so they belong in aux, not the traced leaves. BOTH are value-keyed: ``shape`` is a
    # value-hashable int tuple, and ``UT3Masks`` hashes/compares by mask CONTENT (the ValueHashedMasks
    # mixin). So the jit cache key reflects the rank STRUCTURE -- a rebuilt-but-identical object is the
    # same key (no per-iteration recompile when frames are re-orthogonalized in an optimization loop); a
    # genuinely different structure recompiles (correct). Because uniform output ranks are STATICALLY
    # determined (no rtol; shrink-to-structural-minimum), a jitted op's output masks stay compile-time
    # constants -- safe as aux. See docs/contributor/uniform_pytree_composition.md.
    jax.tree_util.register_pytree_node(
        UniformTuckerTensorTrain,
        lambda x: ((x.tucker_supercore, x.tt_supercore), (x.shape, x.masks)),
        lambda aux, children: UniformTuckerTensorTrain(children[0], children[1], aux[0], aux[1]),
    )
    # Masks by themselves are data, their arrays leaves: a function of (supercores, masks) is one program for every rank pattern. In
    # the aux of the class above, and as a static argument, they are constants, a key by value.
    jax.tree_util.register_pytree_node(
        UT3Masks,
        lambda m: (m.data, None),
        lambda _, arrays: common._rebuilt(UT3Masks, arrays, dict(tucker_edge_mask=arrays[0], tt_edge_mask=arrays[1])),
    )
    # PackedVectors as a jax pytree: the array is the (traced) child; the mode sizes, a tuple of Python ints, are the
    # static aux_data (value-hashed: two objects of the same sizes are one compilation key, so a fit that draws a new
    # sample of the same sizes each step does not recompile). Rebuilt through common._rebuilt: checked, unless jax's
    # leaves are its placeholders.
    jax.tree_util.register_pytree_node(
        PackedVectors,
        lambda v: ((v.array,), v.mode_sizes),
        lambda aux, children: common._rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux)),
    )
