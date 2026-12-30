# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Vectors to sample with, one for each mode, packed into one array. The public name is in :py:mod:`t3toolbox.uniform`."""
from dataclasses import dataclass
from typing import Annotated, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.safety as safety
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = ['PackedVectors']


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
      has between them (the jet axes, the sample stack ``W``, ...). A jax pytree leaf. Limitation: at least one mode.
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
            raise ValueError('PackedVectors: array has shape %s: no mode. A limitation of the uniform layer: an object has at least one mode'
                             % (tuple(self.array.shape),))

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
        return cw.corewise_norm(a - b) <= atol + rtol * xnp.maximum(cw.corewise_norm(a), cw.corewise_norm(b))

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


if common.jax_available:
    import jax

    # PackedVectors as a jax pytree: the array is the (traced) child; the mode sizes, a tuple of Python ints, are the
    # static aux_data (value-hashed: two objects of the same sizes are one compilation key, so a fit that draws a new
    # sample of the same sizes each step does not recompile). Rebuilt through common._rebuilt: checked, unless jax's
    # leaves are its placeholders.
    jax.tree_util.register_pytree_node(
        PackedVectors,
        lambda v: ((v.array,), v.mode_sizes),
        lambda aux, children: common._rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux)),
    )
