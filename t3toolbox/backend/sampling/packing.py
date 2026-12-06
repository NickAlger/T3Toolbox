# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The two forms of a per-mode object, the conversions between them, and the checkers of the ragged form.

A **per-mode object** has one array per mode of the tensor: the sample of probe and apply (the input jets ``ww``),
the entries index, and the probe kind's objects of the type of ``z`` (``z``, the data ``y``, a full weight, a residual
``r``, ``Jp``, ``c``). It comes in two forms, and **the container is the form** (:py:func:`form_of`; nothing else is
read from it):

- **ragged**, a tuple or a list of ``d`` arrays, mode ``i``'s of its own width ``N_i``: the form of the ragged layer
  (``TuckerTensorTrain``, the ``t3_*`` and ``tv_*`` functions);
- **packed**, one array whose first axis is the mode, every mode padded with zeros to one width ``N >= max(N_i)``:
  the form of the uniform layer (``UniformTuckerTensorTrain``, the ``ut3_*`` and ``utv_*`` functions), where ``N`` is
  the width of the supercores.

The tuple of the mode sizes ``(N_0, ..., N_(d-1))`` has two names here, for the two sides it is seen from: ``shape``
in the checkers (the shape of the tensor the object is for, as ``x.shape``) and ``mode_sizes`` in
:py:func:`unpack_vectors` (the widths a packed object was packed from). They are the same tuple.

The forms, ragged and packed:

- the input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``; packed ``(d,)+F_in+W+(N,)``;
- the entries index: ``len=d``, ``elm_shape=W``, integer; packed ``(d,)+W``;
- a probe object of the type of ``z``: ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``; packed ``(d,)+F+W+[K]+C+(N,)``.

Only the mode edge is padded. Input jets whose jet sizes differ by mode are brought to the largest, ``F_in``, by
writing zero coefficients: the packed jet is the same polynomial. Apply's and entries' objects of the type of ``z``,
and a block weight, have no mode axis: one array, the same on both layers, with no forms.

**What packing does not keep: the widths.** A zero of the padding cannot be told apart from a zero of the data, so
the widths ``N_i`` travel beside a packed array (a uniform tensor carries them as its ``shape``), and
:py:func:`unpack_vectors` is given them. And for input jets whose jet sizes differ by mode, the sizes of each mode:
unpacked, every mode has the largest, the extra coefficients zero, the same polynomial.

**The workflow: check, pack, sample.** The checkers take the ragged form, the only one whose arrays still have their
widths, against plain structural arguments: the mode sizes, the jet shape, the stack of base points ``C`` (no tensor
is needed; data may be checked before a tensor exists). A backend user holding a frame reads the mode sizes with
:py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_shape` and ``C`` with
:py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_stack_shape`. Then pack once (:py:func:`pack_vectors`,
:py:func:`pack_index`), sample on the uniform layer, and unpack a probe output with :py:func:`unpack_vectors` and the
mode sizes. What survives packing (``d``, ``N``, the stacks, the shapes of ``y`` and the weights) the sampling engine
checks on every call; the widths, which do not survive it, are what these checkers are for.

**What the packers guarantee.** A new array, never a view of an input; numpy, or jax if any input is a jax array;
every slot of the padding exactly zero (a canonical object, whatever is done with it later). The unpackers return
one array per mode: on numpy, views of the packed array (copy one before writing into it).

**The rule of the data and the full weight** (:py:func:`check_probe_data`, :py:func:`check_probe_full_weight` and
their apply and entries twins): each array has exactly the shape of ``z`` there, but that an axis of a stack may be 1,
meaning the same for every instance of the stack: for ``y`` an axis of ``C`` (data shared by the models of a stack),
for the full weight an axis of ``W`` or ``C`` (a weight the same for every sample). The mode, the jet axes and the
edge are the parts of one measurement and are exact; the rank is exact, so neither carries the stack of directions
``K``. The ``d`` arrays of a probe object have one pattern of size-1 axes, so that they pack into one array.

**Errors**, the rule of the sampling layer: a wrong container is a ``TypeError`` (a packed array where the ragged
form is due, or the reverse; a tuple or a list, or any other object, where one array is due, a number excepted, which
is a 0-d array; an integer argument that is not an integer); a wrong count, shape, size or dtype is a ``ValueError``.
The checkers are checkers, not guarantees: no backend function calls them but
:py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker. Shapes are static, so they also run
under ``jax.jit``.

Examples
--------
Check, pack, sample. A tensor of mode sizes ``(4, 5, 6)``, its uniform twin padded to ``N = 6``, and probe data:

>>> import numpy as np
>>> import t3toolbox as t3
>>> import t3toolbox.backend.sampling.packing as packing
>>> from t3toolbox.backend.sampling.ut3_sampling import ut3_probe
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> ux = t3.UniformTuckerTensorTrain.from_t3(x)
>>> ww = [np.random.randn(7, N) for N in x.shape]                # W = (7,)
>>> y = [np.random.randn(7, N) for N in x.shape]
>>> packing.check_vectors(ww, (), x.shape)                        # good: returns nothing
>>> packing.check_probe_data(y, ww, ())
>>> ww_packed, y_packed = packing.pack_vectors(ww), packing.pack_vectors(y)
>>> print(packing.form_of(ww), packing.form_of(ww_packed), ww_packed.shape)
ragged packed (3, 7, 6)
>>> z = packing.unpack_vectors(ut3_probe(ux.data, ww_packed), x.shape)    # sample packed, unpack the output
>>> print([zi.shape for zi in z], all(bool(np.allclose(a, b)) for a, b in zip(z, x.probe(ww))))
[(7, 4), (7, 5), (7, 6)] True

The checkers take the ragged form: once packed, mode 0's width of 4 is padding, and nothing can say so.

>>> packing.check_probe_data(y_packed, ww, ())                     # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: the data y of the probe kind is a tuple or a list of d arrays, one per mode ...
"""
import numbers
import typing as typ

import numpy as np

import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.common import *

__all__ = [
    'form_of',
    #
    'pack_vectors',
    'unpack_vectors',
    'pack_index',
    'unpack_index',
    #
    'check_vectors',
    'check_index',
    'check_probe_data',
    'check_apply_data',
    'check_entries_data',
    'check_probe_full_weight',
    'check_apply_full_weight',
    'check_entries_full_weight',
]


###########################################################
########    The form, and the conversions    ##############
###########################################################

def form_of(
        value:  typ.Union[typ.Sequence[NDArray], NDArray],   # a per-mode object
) -> typ.Literal['ragged', 'packed']:                        # anything else raises a TypeError
    """The form of a per-mode object, read from its container alone: ``'ragged'`` for a tuple or a list, ``'packed'``
    for a numpy or jax array (of any rank: a 0-d array is packed, and fails the structural checks that follow);
    anything else (a generator, a Python or numpy scalar, ``None``, any other object) raises a ``TypeError``.
    Nothing but the container is read: not the length of a sequence, not the members, not the shape of an array.
    It runs under ``jax.jit`` (a traced array is an array).

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import form_of
    >>> print(form_of([np.ones(4), np.ones(5)]), form_of((np.ones(4),)), form_of(np.zeros((2, 5))))
    ragged ragged packed
    >>> print(form_of(np.zeros(())))                                  # the container decides, whatever the rank
    packed
    >>> form_of(w for w in [np.ones(4)])                             # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: form_of: a per-mode object is a tuple or a list of d arrays (ragged) or one array ...
    """
    form = _form(value)
    if form is None:
        raise TypeError('form_of: a per-mode object is a tuple or a list of d arrays (ragged) or one array whose first '
                        'axis is the mode (packed); got a %s' % type(value).__name__)
    return form


def _form(
        value:  typ.Any,                    # any object
) -> typ.Optional[str]:                     # 'ragged' | 'packed' | None (neither form)
    '''The one reading of "the container is the form": a tuple or a list is ragged, a numpy or jax array packed,
    anything else neither. The callers raise their own messages.'''
    if isinstance(value, (tuple, list)):
        return 'ragged'
    if is_ndarray(value):
        return 'packed'
    return None


def _given(
        value:  typ.Any,                    # what a caller was given where a form is due
) -> str:                                   # how its message ends: 'one array (packed)', 'a tuple (ragged)', 'a dict'
    form = _form(value)
    if form == 'packed':
        return 'one array (packed)'
    return 'a %s%s' % (type(value).__name__, ' (ragged)' if form == 'ragged' else '')


def _is_member(
        value:  typ.Any,                    # a member of a per-mode object, an apply or entries y or full weight
) -> bool:                                  # an array (numpy or jax, a tracer included) or a number (a 0-d array)
    '''What may stand where one array is due: a numpy or jax array, or a number (a Python number or a numpy numeric or
    boolean scalar, read as a 0-d array, which then passes or fails by its shape like any other). Anything else, a
    numpy string scalar or an object whose ``.shape`` is not its array's among them, is not.'''
    return is_ndarray(value) or isinstance(value, (numbers.Number, np.number, np.bool_))


_UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'      # the fix a packed array is told


def _ragged_refusal_end(
        value:  typ.Any,                    # what a caller was given where the ragged form is due
) -> str:                                   # how the refusal ends: the fix, then what was given
    '''The end of a refusal where a per-mode object is due in the ragged form, a tuple or a list of ``d`` arrays, one
    per mode: one packed array is told :py:func:`unpack_vectors`, and the frontend's ``PackedVectors`` its own
    ``.unpack()``. The class is recognised by its type's name: the backend does not import the frontend.'''
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .unpack() is the ragged form)'
    return '%s; got %s' % (_UNPACK, _given(value))


def _packed_refusal_end(
        value:  typ.Any,                    # what a caller was given where one array, the packed form, is due
        fix:    typ.Optional[str],          # the fix for anything else: the packer, with its arguments; None: none
) -> str:                                   # how the refusal ends: what was given, then the fix
    '''The end of a refusal where the packed form, one array, is due: the frontend's ``PackedVectors`` is told its
    ``.array`` (recognised by its type's name, as in :py:func:`_ragged_refusal_end`: the backend does not import the
    frontend); anything else is named, then the fix.'''
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .array is the packed array)'
    return '; got %s%s' % (_given(value), '' if fix is None else '; ' + fix)


def _read_int(
        n:     typ.Any,                     # an integer as given
        what:  str,                         # for the message
) -> int:                                   # a Python int
    if not isinstance(n, numbers.Integral) or isinstance(n, bool):
        raise TypeError('%s is an integer; got %r' % (what, n))
    return int(n)


def pack_vectors(
        vectors:  typ.Sequence[NDArray],           # len=d, elm_shape=F_in_i+lead+(Ni,); lead agrees across the modes
        N:        typ.Optional[int] = None,        # the packed width, static; None = max(Ni)
        len_P:    int = 0,                         # the number of leading jet axes (their sizes may differ by mode)
) -> NDArray:                                      # (d,)+F_in+lead+(N,): jet axes zero-filled, the edge zero-padded
    """Pack a ragged per-mode object into one array: each mode's edge padded with zeros to ``N``, the modes stacked
    on a new first axis. The one packer of the library: of the input jets (with ``len_P = len(order)``) and of every
    probe object of the type of ``z`` (``y``, a full weight, ``z``, ``r``, ``c``, with ``len_P = 0``).

    The arrays agree across the modes in everything but their first ``len_P`` axes and their last: the jet axes of
    input jets may have sizes of their own (each brought to its largest across the modes, ``F_in``, with zeros, which
    are coefficients: the packed jet is the same polynomial), and the edge is the mode's width ``N_i``. Whatever
    else differs raises (a probe object whose modes differ in a size-1 stack axis: write it out with
    ``np.broadcast_to`` first). ``N`` is the width to pad to, ``max(N_i)`` by default; a uniform tensor may be padded
    wider than its largest mode, and its sample then packs to its ``N``.

    A new array, never a view of an input, in the dtype the inputs promote to; numpy, or jax if any input is a jax
    array; every slot of the padding exactly zero. Nothing else is checked: neither the widths against a tensor's (the
    checkers of this module do that, on the ragged form) nor the values.

    Raises a ``TypeError`` for anything but a tuple or a list (an array is packed already), a member that is neither
    an array nor a number, or an ``N`` or a ``len_P`` that is not an integer; a ``ValueError`` for no mode, a negative
    ``len_P``, a member with too few axes (a number has none: it is a 0-d array, and a vector has its edge), members
    that disagree, or ``N`` below the largest width.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import pack_vectors
    >>> y = [np.ones((3, 4)), np.ones((3, 5))]                       # W = (3,), widths 4 and 5
    >>> packed = pack_vectors(y)
    >>> print(packed.shape, float(packed[0, :, 4:].sum()))           # mode 0's padding is zero
    (2, 3, 5) 0.0
    >>> print(pack_vectors(y, N=8).shape)                            # padded wider, to a tensor's N
    (2, 3, 8)

    Input jets of jet sizes of their own, ``len_P = 1``: a line in mode 0, a mode that does not move:

    >>> line, still = np.ones((2, 3, 4)), np.ones((1, 3, 5))         # F_in_0 = (2,), F_in_1 = (1,)
    >>> packed = pack_vectors([line, still], len_P=1)
    >>> print(packed.shape, float(packed[1, 1].sum()))               # F_in = (2,): mode 1's slot 1 is zero
    (2, 2, 3, 5) 0.0

    Read with no jet axis, the same input jets disagree, and ``N`` may not cut a mode:

    >>> pack_vectors([line, still])                                  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: pack_vectors: every vector must have the stack shape of the first after its 0 jet axes: ...
    >>> pack_vectors(y, N=4)                                         # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: pack_vectors: N = 4 is below the width of vectors[1], 5 ...
    """
    if _form(vectors) != 'ragged':
        raise TypeError('pack_vectors: vectors is the ragged form, a tuple or a list of d arrays; got %s'
                        % _given(vectors))
    if len(vectors) == 0:
        raise ValueError('pack_vectors: vectors has no mode (an empty %s)' % type(vectors).__name__)
    len_P = _read_int(len_P, 'pack_vectors: len_P')
    if len_P < 0:
        raise ValueError('pack_vectors: len_P is the number of leading jet axes, >= 0; got %d' % len_P)
    for i, v in enumerate(vectors):
        if not _is_member(v):
            raise TypeError('pack_vectors: vectors[%d] is one array (numpy or jax); got a %s' % (i, type(v).__name__))
    xnp, _, _ = get_backend(False, tree_contains_jax(vectors))
    arrays = [xnp.asarray(v) for v in vectors]
    for i, v in enumerate(arrays):
        if v.ndim < len_P + 1:
            raise ValueError('pack_vectors: vectors[%d] has shape %s: too few axes for %d jet axes and the edge'
                             % (i, tuple(v.shape), len_P))
    lead = tuple(arrays[0].shape[len_P:-1])
    for i, v in enumerate(arrays):
        if tuple(v.shape[len_P:-1]) != lead:
            raise ValueError('pack_vectors: every vector must have the stack shape of the first after its %d jet '
                             'axes: vector %d has shape %s, where the first gives %s'
                             % (len_P, i, tuple(v.shape), lead))
    widths = [int(v.shape[-1]) for v in arrays]
    if N is None:
        N = max(widths)
    N = _read_int(N, 'pack_vectors: N')
    widest = int(np.argmax(widths))
    if N < widths[widest]:
        raise ValueError('pack_vectors: N = %d is below the width of vectors[%d], %d (N >= max(N_i): padding never '
                         'cuts a mode)' % (N, widest, widths[widest]))
    F_in = tuple(max(int(v.shape[j]) for v in arrays) for j in range(len_P))
    padded = [xnp.pad(v, tuple((0, a - int(b)) for a, b in zip(F_in, v.shape[:len_P]))
                      + ((0, 0),) * len(lead) + ((0, N - int(v.shape[-1])),))
              for v in arrays]
    return xnp.stack(padded)


def _read_sizes(
        sizes:   typ.Sequence[int],
        name:    str,                       # the parameter: 'shape' or 'mode_sizes'
        prefix:  str = '',                  # the packers' and unpackers' own name, 'unpack_vectors: '; checkers ''
) -> typ.Tuple[int, ...]:
    '''The mode sizes: a tuple or a list of integers, read as Python ints. An array is refused: the sizes are static
    structure, and a jax array of them may be traced.'''
    if not isinstance(sizes, (tuple, list)):
        raise TypeError('%s%s is a tuple or a list of integers, the mode sizes (N_0, ..., N_(d-1)); got a %s'
                        % (prefix, name, type(sizes).__name__))
    return tuple(_read_int(n, '%seach entry of %s' % (prefix, name)) for n in sizes)


def _read_shape(
        shape:  typ.Sequence[int],          # a checker's mode sizes
) -> typ.Tuple[int, ...]:
    '''The checkers' ``shape``: the mode sizes of a tensor, which has at least one mode.'''
    sizes = _read_sizes(shape, 'shape')
    if not sizes:
        raise ValueError('shape has no mode (an empty %s): a tensor has d >= 1 modes, (N_0, ..., N_(d-1))'
                         % type(shape).__name__)
    return sizes


def _read_stack(
        stack_shape:  typ.Sequence[int],
) -> typ.Tuple[int, ...]:
    if not isinstance(stack_shape, (tuple, list)):
        raise TypeError('stack_shape is a tuple or a list of integers, the stack of base points C; got a %s'
                        % type(stack_shape).__name__)
    return tuple(_read_int(n, 'each entry of stack_shape') for n in stack_shape)


def unpack_vectors(
        packed:      NDArray,                      # (d,)+lead+(N,)
        mode_sizes:  typ.Sequence[int],            # (N_0, ..., N_(d-1)), each 0 <= N_i <= N
) -> typ.Tuple[NDArray, ...]:                      # len=d, elm_shape=lead+(Ni,); on numpy views of packed
    """The modes of a packed per-mode object: ``packed[i, ..., :N_i]`` for each mode ``i``, the padding cut off. The
    inverse of :py:func:`pack_vectors` up to what packing does not keep: the widths are given (``mode_sizes``, a
    uniform tensor's ``shape``), and input jets whose jet sizes differed by mode come back with the largest, the extra
    coefficients zero.

    The padding is not read. On numpy each array is a view of ``packed`` (copy it before writing into it); on jax a
    new array.

    Raises a ``TypeError`` for anything but one array (a tuple or a list is ragged already) or ``mode_sizes`` that are
    not a tuple or a list of integers, a ``ValueError`` for an array with fewer than two axes (the mode and the edge) or
    no mode, ``mode_sizes`` of another length than ``d``, or a size outside ``[0, N]``.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import pack_vectors, unpack_vectors
    >>> y = [np.random.randn(3, N) for N in (4, 5)]
    >>> back = unpack_vectors(pack_vectors(y, N=8), (4, 5))
    >>> print([a.shape for a in back], all(bool(np.array_equal(a, b)) for a, b in zip(back, y)))
    [(3, 4), (3, 5)] True
    >>> unpack_vectors(pack_vectors(y), (4, 5, 6))                   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: unpack_vectors: mode_sizes has 3 sizes, where the packed array has d = 2 modes ...
    """
    if _form(packed) != 'packed':
        raise TypeError('unpack_vectors: packed is one array whose first axis is the mode; got %s' % _given(packed))
    shape = tuple(int(n) for n in np.shape(packed))
    if len(shape) < 2:
        raise ValueError('unpack_vectors: packed has shape %s; it has at least the mode axis and the edge' % (shape,))
    sizes = _read_sizes(mode_sizes, 'mode_sizes', 'unpack_vectors: ')
    d, N = shape[0], shape[-1]
    if d == 0:
        raise ValueError('unpack_vectors: packed has shape %s: no mode (the packers refuse one with none)' % (shape,))
    if len(sizes) != d:
        raise ValueError('unpack_vectors: mode_sizes has %d sizes, where the packed array has d = %d modes (shape %s)'
                         % (len(sizes), d, shape))
    for i, n in enumerate(sizes):
        if not 0 <= n <= N:
            raise ValueError('unpack_vectors: mode size %d is %d, outside [0, N] with N = %d the packed width'
                             % (i, n, N))
    return tuple(packed[i, ..., :n] for i, n in enumerate(sizes))


def _index_member(
        member:  typ.Union[NDArray, numbers.Integral, typ.Sequence],  # one mode's member of an index: an array, an
                                                                      #   integer or a (nested) list of integers
        where:   str,                                                 # 'pack_index: index[1]', for the message
) -> NDArray:                                                         # the member as one array: itself if an array,
                                                                      #   else read by the array module of its leaves
    '''One member of a ragged index as one array: the member itself if it is an array (numpy or jax, a tracer
    included); otherwise an integer or a (nested) list read by the array module of its leaves (jax when a leaf is a
    jax array, a list of traced scalars under ``jax.jit`` included; numpy otherwise). A ``ValueError`` naming
    ``where`` if it cannot be read as one array.'''
    if is_ndarray(member):
        return member
    xnp, _, _ = get_backend(False, tree_contains_jax(member))        # jax when a leaf is: a list of traced scalars
    try:
        return xnp.asarray(member)
    except (TypeError, ValueError):                         # numpy 2: a nested list of uneven lengths
        raise ValueError('%s is neither an integer array nor an integer or a (nested) list of integers of one shape: '
                         'numpy cannot read it as one array' % where) from None


def _require_index_members(
        index:  typ.Sequence[typ.Union[       # index^d: len=d, the members as given (an array, an integer or a
                    NDArray,                  #   (nested) list of integers)
                    numbers.Integral,
                    typ.Sequence]],
        name:   str,                          # the caller's prefix for the messages, 'sampling_variables: '
) -> typ.Tuple[NDArray, ...]:                 # the members as arrays: len=d, elm_shape=W, an integer dtype (not bool)
    '''The one reader of the members of a ragged index, for every function that takes one: at least one member,
    each of an integer dtype that is not bool (a ``True`` would be read by numpy as a mask), all of one shape ``W``
    exactly (numpy's fancy indexing would broadcast members of two shapes); a ``ValueError`` otherwise. A member's
    dtype is numpy's reading of it: a list mixing bools and integers, ``[True, 0]``, reads as integers, its bools as 1
    and 0, as numpy's own indexing reads it. Returns the members as arrays (:py:func:`_index_member`), so that a caller
    converts nothing before or after it. Reads shapes and dtypes only, so it runs under ``jax.jit``. The caller has
    checked the container and, where it knows ``d``, the count.'''
    if len(index) == 0:
        raise ValueError('%sthe index has no member: one integer array per mode, d >= 1' % name)
    members = tuple(_index_member(member, '%sindex[%d]' % (name, i)) for i, member in enumerate(index))
    for i, member in enumerate(members):
        dtype = np.dtype(member.dtype)
        if not np.issubdtype(dtype, np.integer):
            raise ValueError('%sindex[%d] must be an integer array; got dtype %s' % (name, i, dtype))
    shapes = [tuple(int(n) for n in np.shape(member)) for member in members]
    for i, shape in enumerate(shapes):
        if shape != shapes[0]:
            raise ValueError('%sindex[%d] has shape %s, where index[0] has %s: the d arrays of an index have one shape '
                             'W, exactly (they are not broadcast)' % (name, i, shape, shapes[0]))
    return members


def pack_index(
        index:  typ.Sequence[typ.Union[            # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                    NDArray,                       #   exactly (not broadcast); a member is an array, an integer or a
                    numbers.Integral,              #   (nested) list of integers
                    typ.Sequence]],
) -> NDArray:                                      # index^d: shape=(d,)+W, int
    """Pack an entries index: its ``d`` integer arrays stacked on a new first axis, ``(d,) + W``. The ragged index is
    numpy's own multi-index, the form :py:func:`numpy.nonzero` returns and ``dense[tuple(index)]`` reads; a member may
    be an array, a Python integer or a (nested) list of integers. An index has no edge: nothing is padded.

    A new array, numpy, or jax if any member is or holds a jax array (a list of traced scalars under ``jax.jit``
    included). Raises a ``TypeError`` for anything but a tuple or a list (an array is packed already), a ``ValueError``
    for no mode, a member that is not of an integer dtype, or members of different shapes (one ``W``, exactly: they are
    not broadcast). The values are not read (an index out of range is not caught here).

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import pack_index, unpack_index
    >>> print(pack_index([9, 4, 7]).tolist())                        # one grid point, W = ()
    [9, 4, 7]
    >>> grid = np.zeros((4, 5, 6), dtype=bool)
    >>> grid[1, 2, 3] = grid[0, 4, 5] = True
    >>> index = np.nonzero(grid)                                     # a tuple of d = 3 arrays, W = (2,)
    >>> packed = pack_index(index)
    >>> print(packed.shape, all(bool(np.array_equal(a, b)) for a, b in zip(unpack_index(packed), index)))
    (3, 2) True
    """
    name = 'pack_index: '
    if _form(index) != 'ragged':
        raise TypeError('pack_index: index is the ragged form, a tuple or a list of d integer arrays; got %s'
                        % _given(index))
    if len(index) == 0:
        raise ValueError('pack_index: index has no mode (an empty %s)' % type(index).__name__)
    members = _require_index_members(index, name)
    xnp, _, _ = get_backend(False, tree_contains_jax(members))
    return xnp.stack(members)


def unpack_index(
        index:  NDArray,                           # index^d: shape=(d,)+W, int
) -> typ.Tuple[NDArray, ...]:                      # index^d: len=d, elm_shape=W, int; on numpy views of index
    """The ``d`` integer arrays of a packed entries index, ``tuple(index)``: the inverse of :py:func:`pack_index`,
    exactly (an index has no padding). On numpy each array is a view of ``index``.

    Raises a ``TypeError`` for anything but one array (a tuple or a list is ragged already), a ``ValueError`` for a 0-d
    array, one with no mode, or one not of an integer dtype.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import unpack_index
    >>> print([i.tolist() for i in unpack_index(np.array([[0, 3], [1, 1], [2, 0]]))])
    [[0, 3], [1, 1], [2, 0]]
    """
    if _form(index) != 'packed':
        raise TypeError('unpack_index: index is one integer array of shape (d,)+W; got %s' % _given(index))
    if np.ndim(index) < 1 or np.shape(index)[0] == 0:
        raise ValueError('unpack_index: index has shape %s; it has the mode axis first, (d,)+W, with d >= 1'
                         % (tuple(np.shape(index)),))
    if not np.issubdtype(np.dtype(index.dtype), np.integer):
        raise ValueError('unpack_index: index must be an integer array; got dtype %s' % np.dtype(index.dtype))
    return tuple(index[i] for i in range(int(np.shape(index)[0])))


#################################################################
########    The checkers of the ragged form    ##################
#################################################################

def _require_input_jets(
        vectors:  typ.Any,                   # expected: len=d, elm_shape=F_in_i+W+(Ni,)
        shape:    typ.Optional[typ.Tuple[int, ...]],     # the mode sizes N_i, len=d; None: d and N_i not checked
        m:        int,                       # the number of jet variables
        name:     str = 'vectors',           # the argument, for the messages: 'vectors', or a data checker's 'sample'
) -> typ.Tuple[int, ...]:                    # W, read from the first input after its m jet axes
    '''The input jets, as :py:func:`check_vectors` reads them; with ``shape=None`` (a data checker's sample, whose ``d``
    and widths are what the data are checked against) all but the count and the mode sizes.'''
    form = 'F_in_i+W+(Ni,), with %d leading jet axes' % m if m else 'W+(Ni,)'
    if _form(vectors) != 'ragged':
        raise TypeError('%s must be a tuple or a list of %s arrays, one per mode, the i-th of shape %s (the ragged '
                        'form: check before packing, since a packed array has lost the widths N_i)%s'
                        % (name, 'd' if shape is None else len(shape), form, _ragged_refusal_end(vectors)))
    if shape is not None and len(vectors) != len(shape):
        raise ValueError('%s must have one array per mode: expected %d, got %d' % (name, len(shape), len(vectors)))
    for i, v in enumerate(vectors):
        if not _is_member(v):
            raise TypeError('%s[%d] must be one array (numpy or jax) of shape %s; got a %s'
                            % (name, i, form, type(v).__name__))
        if len(np.shape(v)) < m + 1:
            raise ValueError('%s[%d] has shape %s: too few axes for the jet shape, which has %d jet axes, before the '
                             'sample axes W and the mode axis' % (name, i, tuple(np.shape(v)), m))
        if m and min(np.shape(v)[:m]) < 1:
            raise ValueError('%s[%d] has the jet sizes %s: every jet axis has at least one slot'
                             % (name, i, tuple(np.shape(v)[:m])))
    W = tuple(np.shape(vectors[0])[m:-1])
    for i, v in enumerate(vectors):
        if tuple(np.shape(v)[m:-1]) != W:
            raise ValueError('%s[%d] has the sample stack W = %s once its %d jet axes are read; %s[0] has W = %s. All '
                             'modes share one W (is the jet shape right?)'
                             % (name, i, tuple(np.shape(v)[m:-1]), m, name, W))
        if shape is not None and np.shape(v)[-1] != shape[i]:
            raise ValueError('%s[%d] has the mode size %d; expected N_%d = %d'
                             % (name, i, np.shape(v)[-1], i, shape[i]))
    return W


def check_vectors(
        vectors:  typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        order:    typ.Tuple[int, ...],        # the jet shape (n_1, ..., n_m): m = len(order) leading jet axes
        shape:    typ.Sequence[int],          # the mode sizes (N_0, ..., N_(d-1))
) -> None:
    """Check the sample of probe or apply, the input jets, in its ragged form, against the jet shape and the
    mode sizes: a tuple or a list of ``d = len(shape)`` arrays, the ``i``-th of shape ``F_in_i + W + (N_i,)``. Its
    first ``m = len(order)`` axes are the jet axes, of sizes of its own, each at least 1 (an input with fewer slots
    than the box ``F`` is zero beyond them; one with more is not read beyond it); then the sample stack ``W``, the same
    for every mode; then the mode axis, of size ``N_i`` exactly. Raise if wrong; return nothing.

    **What a shape cannot say.** How many leading axes of ``vectors[i]`` are jet axes is not in its shape: ``W`` has any
    number of axes. The first ``len(order)`` are read as jet axes, and the rest but the last as ``W``. Input jets of
    one jet size in every mode, checked with ``order = ()`` (a forgotten jet shape), read their jet axes as more axes
    of ``W``, and pass; so does a jet shape with one variable too many where an axis of ``W`` can be read as a jet
    axis. The jet shape is never inferred: say it.

    Raises a ``TypeError`` for anything but a tuple or a list, read before ``shape`` (a packed array: check before
    packing, its widths are lost; the message names :py:func:`unpack_vectors`, and for the frontend's ``PackedVectors``
    its ``.unpack()``), a member that is neither an array nor a
    number, or a ``shape`` that is not a tuple or a list of integers; a ``ValueError`` for a ``shape`` with no mode, the
    wrong number of arrays, too few axes (a number, a 0-d array, has none), a jet axis of no slot, modes whose ``W``
    disagree, or a mode size that is not ``N_i``; and, for the jet shape, what the library's one reader of it raises
    everywhere (a ``TypeError`` for anything but a tuple of integers, a ``ValueError`` for a negative entry; its message
    names this function). The values are not read. A checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_vectors
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> ww, pp = ([np.random.randn(7, N) for N in shape] for _ in range(2))     # W = (7,)
    >>> check_vectors(ww, (), shape)                                  # good: returns nothing
    >>> check_vectors(affine_jet(ww, pp), (2,), shape)                # the line ww + s pp, at the jet shape (2,)
    >>> check_vectors(ww[:2] + [np.zeros((7, 9))], (), shape)        # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: vectors[2] has the mode size 9; expected N_2 = 6

    The trap: the line, checked with its jet shape forgotten, passes, its jet axis read as a sample axis:

    >>> check_vectors(affine_jet(ww, pp), (), shape)                  # passes: W read as (2, 7)
    """
    order = contractions._read_order(order, 'check_vectors')
    if _form(vectors) != 'ragged':                      # the form before shape: a packed sample is told its fix
        _require_input_jets(vectors, tuple(shape) if isinstance(shape, (tuple, list)) else None, len(order))
    _require_input_jets(vectors, _read_shape(shape), len(order))


def check_index(
        index:  typ.Sequence[typ.Union[       # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly
                    NDArray,                  #   (not broadcast); a member is an array, an integer or a (nested) list
                    numbers.Integral,         #   of integers
                    typ.Sequence]],
        shape:  typ.Sequence[int],            # the mode sizes (N_0, ..., N_(d-1))
) -> None:
    """Check the sample of entries, the index, in its ragged form: a tuple or a list of ``d = len(shape)`` integer
    arrays (numpy's multi-index), all of one shape ``W`` exactly (they are not broadcast). A member may be an array, a
    Python integer or a (nested) list of integers. Raise if wrong; return nothing.

    Raises a ``TypeError`` for anything but a tuple or a list (a single array, ``(d,) + W``: pass ``tuple(index)``) or a
    ``shape`` that is not a tuple or a list of integers; a ``ValueError`` for a ``shape`` with no mode, the wrong number
    of arrays, a member not of an integer dtype, or members of different shapes. The values are not read: an
    index outside its mode's range is not caught (the sampling functions raise on a numpy one). A checker, not a
    guarantee: no backend function calls it but :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a
    checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_index
    >>> check_index([9, 4, 7], (10, 10, 10))                         # one grid point
    >>> check_index(np.nonzero(np.ones((2, 3, 4))), (2, 3, 4))       # every point, W = (24,)
    >>> check_index(np.array([[9], [4], [7]]), (10, 10, 10))         # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: index must be a tuple or a list of 3 integer arrays, one per mode ... pass tuple(index) ...
    """
    d = len(_read_shape(shape))
    if _form(index) != 'ragged':
        raise TypeError('index must be a tuple or a list of %d integer arrays, one per mode, each of shape W (numpy\'s '
                        'multi-index); for one array of shape (d,)+W, pass tuple(index); got %s' % (d, _given(index)))
    if len(index) != d:
        raise ValueError('index must have one integer array per mode: expected %d, got %d' % (d, len(index)))
    _require_index_members(index, '')


def _require_ragged_sample(
        kind:    str,                       # 'probe' | 'apply' | 'entries'
        sample:  typ.Any,                   # as given
) -> None:
    '''The data checkers' check of the sample's container (``_check_data``): the ragged form, a tuple or a list, else a
    ``TypeError`` in the checkers' words. Not to be confused with ``sampling_variables._require_ragged_engine_sample``,
    the engine's check on entry, in its words and with an index's count.'''
    if _form(sample) == 'ragged':
        return
    if kind == 'probe':
        raise TypeError('the sample is the ragged form, a tuple or a list of d arrays, whose widths N_i the data are '
                        'checked against (check before packing); got %s' % _given(sample))
    if kind == 'apply':
        raise TypeError('the sample is the ragged form, a tuple or a list of d arrays (only W is read off it, but the '
                        'checkers take one form); got %s' % _given(sample))
    raise TypeError('the index is the ragged form, a tuple or a list of d integer arrays (numpy\'s multi-index); for '
                    'one array of shape (d,)+W, pass tuple(index); got %s' % _given(sample))


def _check_data(
        kind:         str,                  # 'probe' | 'apply' | 'entries'

        value:        typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight, as given

        sample:       typ.Any,              # the input jets, or the index, as given: read as its own checker reads it
        order:        typ.Tuple[int, ...],  # read
        stack_shape:  typ.Tuple[int, ...],  # C
        what:         str,                  # 'the data y' or 'the full weight'
        size_one:     typ.Tuple[str, ...],  # ('C',) for y, ('W', 'C') for the full weight
) -> None:
    '''The six public data checkers: the containers (``TypeError``), the count, then the rule core.'''
    m = len(order)
    F = tuple(n + 1 for n in order)
    C = _read_stack(stack_shape)
    _require_ragged_sample(kind, sample)
    if len(sample) == 0:
        raise ValueError('%s has no mode (an empty %s)'
                         % ('the index' if kind == 'entries' else 'the sample', type(sample).__name__))
    try:                                                    # read as the sample's own checker reads it
        if kind == 'entries':
            W = tuple(np.shape(_require_index_members(sample, '')[0]))
        else:
            W = _require_input_jets(sample, None, m, 'sample')
    except (TypeError, ValueError) as error:
        what, checker = ('index', 'check_index') if kind == 'entries' else ('sample', 'check_vectors')
        raise type(error)('%s; the data are checked against a good %s: check it first, with %s'
                          % (error, what, checker)) from None
    describe = '(F = %s, W = %s, C = %s)' % (F, W, C)
    if kind == 'probe':
        if _form(value) != 'ragged':
            raise TypeError('%s of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: '
                            'check before packing, since a packed array has lost the widths N_i)%s'
                            % (what, _ragged_refusal_end(value)))
        d = len(sample)
        if len(value) != d:
            raise ValueError('%s of the probe kind has exactly d = %d arrays, one per mode (the sample\'s); got %d'
                             % (what, d, len(value)))
        for i, array in enumerate(value):
            if not _is_member(array):
                raise TypeError('%s of the probe kind (mode %d) is one array (numpy or jax); got a %s'
                                % (what, i, type(array).__name__))
        expected = [F + W + C + (int(np.shape(w)[-1]),) for w in sample]
    else:
        if not _is_member(value):
            raise TypeError('%s of the %s kind is one array (numpy or jax), or a number, of the type of z; got a %s'
                            % (what, kind, type(value).__name__))
        expected = (F + W + C) if kind == 'apply' else (W + C)
    first = m if kind != 'entries' else 0                   # where W starts
    start = first if 'W' in size_one else first + len(W)
    _check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what, describe)


def check_probe_data(
        y:            typ.Sequence[NDArray],      # Y*: len=d, elm_shape=F+W+C+(Ni,); each C axis C's size or 1
        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
    """Check probe data ``y``, in its ragged form, against a sample and the model's stack: ``d`` arrays, the ``i``-th of
    the shape of ``z`` there, ``F + W + C + (N_i,)``, on the full box ``F`` whatever the input jet sizes, with ``W``
    and the widths ``N_i`` read off the sample (check it first, :py:func:`check_vectors`). **Exactly that shape, but
    that each ``C`` axis may be 1** (data shared by every model of a stack), with one pattern of size-1 ``C`` axes in
    all ``d`` arrays. Data the same for every sample are not a dataset: a size-1 ``W``, jet or edge axis is refused,
    as the sampling engine refuses it. The rank is exact: data of a stacked model checked without its
    ``stack_shape`` fail. Raise if wrong; return nothing.

    It is ``y``'s checker. A full weight has its own (:py:func:`check_probe_full_weight`); ``z``, a residual ``r`` and
    a ``c`` have no public checker: they are exact on ``C``, which this one lets be 1, and the sampling engine checks
    them exactly where it takes them (a held ``c`` on every call).

    **What a shape cannot say** (the trap of :py:func:`check_vectors`): ``W`` is read off the sample with the jet
    shape given; with it forgotten, data whose jet axes have the input's jet sizes pass. Say the jet shape.

    Raises a ``TypeError`` for a ``y`` or a sample that is not a tuple or a list (a packed array: check before
    packing; the widths are read off the sample), a mode that is neither an array nor a number, or a ``stack_shape``
    that is not a tuple or a list of integers; a ``ValueError`` for an empty sample, another number of arrays than the
    sample's, or a shape against the rule (a number is a 0-d array, and fails by its shape). The sample is read as
    :py:func:`check_vectors` reads it (its members, their axes, one ``W``): a bad one raises that checker's exception,
    the message ending with the checker to run first. A checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_probe_data
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> ww, pp = ([np.random.randn(7, N) for N in (4, 5, 6)] for _ in range(2))     # W = (7,)
    >>> line = affine_jet(ww, pp)                                     # F_in = (2,)
    >>> check_probe_data([np.zeros((3, 7, N)) for N in (4, 5, 6)], line, (2,))     # F + W + (N_i,), F = (3,)
    >>> check_probe_data([np.zeros((3, 7, 1, N)) for N in (4, 5, 6)], line, (2,), stack_shape=(2,))   # shared by C
    >>> check_probe_data([np.zeros((2, 7, N)) for N in (4, 5, 6)], line, (2,))     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the probe kind (mode 0) has shape (2, 7, 4); it is of the type of z, ...
    """
    order = contractions._read_order(order, 'check_probe_data')
    _check_data('probe', y, sample, order, stack_shape, 'the data y', ('C',))


def check_apply_data(
        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=F+W+C or a number; each C axis C's size or 1

        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
    """Check apply data ``y`` against a sample, in its ragged form, and the model's stack: one array of the shape of
    ``z``, ``F + W + C``, with ``W`` read off the sample (check it first, :py:func:`check_vectors`). Exactly that
    shape, but that each ``C`` axis may be 1, as for :py:func:`check_probe_data` (whose texts hold here). Apply data
    have no mode axis and no forms: the same array on both layers; a number is a 0-d array (the ``z`` of one sample with
    no jets and no stack is one). Raise if wrong; return nothing.

    The sample is taken in its ragged form, as by every checker of this module: only ``W`` is read off it, which would
    survive packing, but the checkers take one form. Raises a ``TypeError`` for a ``y`` that is neither one array nor a
    number, a sample that is not a tuple or a list (a packed one included), or a ``stack_shape`` that is not a tuple or
    a list of integers; a ``ValueError`` for an empty sample or a shape against the rule; a bad sample as
    :py:func:`check_probe_data` says. A checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_apply_data
    >>> ww = [np.ones((7, N)) for N in (4, 5, 6)]                     # W = (7,)
    >>> check_apply_data(np.zeros(7), ww, ())
    >>> check_apply_data(np.zeros((1,)), ww, ())                     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the apply kind has shape (1,); it is of the type of z, ...
    """
    order = contractions._read_order(order, 'check_apply_data')
    _check_data('apply', y, sample, order, stack_shape, 'the data y', ('C',))


def check_entries_data(
        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=W+C or a number; each C axis C's size or 1

        index:        typ.Sequence[typ.Union[     # index^d, good: len=d, elm_shape=W, an integer dtype (not bool), one
                          NDArray,                #   W exactly (not broadcast); a member is an array, an integer or a
                          numbers.Integral,       #   (nested) list of integers
                          typ.Sequence]],
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
    """Check entries data ``y`` against an index, in its ragged form, and the model's stack: one array of the shape of
    ``z``, ``W + C``, with ``W`` read off the index (check it first, :py:func:`check_index`). Exactly that shape, but
    that each ``C`` axis may be 1. The entries kind has no jets; a number is a 0-d array (the ``z`` of one grid point
    of an unstacked model is one). Raise if wrong; return nothing.

    The index is taken in its ragged form, as by every checker of this module (only ``W`` is read off it). Raises a
    ``TypeError`` for a ``y`` that is neither one array nor a number, an index that is not a tuple or a list (one
    array: pass ``tuple(index)``), or a ``stack_shape`` that is not a tuple or a list of integers; a ``ValueError`` for
    an empty index or a shape against the rule. The index is read as :py:func:`check_index` reads it (integer members of
    one ``W``): a bad one raises that checker's ``ValueError``, the message ending with ``check_index``. A checker, not
    a guarantee: no backend function calls it but :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself
    a checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_entries_data
    >>> index = np.nonzero(np.ones((2, 3, 4)))                        # W = (24,)
    >>> check_entries_data(np.zeros(24), index)
    >>> check_entries_data(np.zeros((24, 1)), index, stack_shape=(5,))     # shared by the 5 models of a stack
    >>> check_entries_data(np.float64(0.5), [1, 2, 3])               # one grid point, W = (): z is a number
    """
    _check_data('entries', y, index, (), stack_shape, 'the data y', ('C',))


def check_probe_full_weight(
        full_weight:  typ.Sequence[NDArray],      # len=d, elm_shape=F+W+C+(Ni,); each W and C axis its size or 1
        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
    """Check a probe full weight, in its ragged form, against a sample and the model's stack: ``d`` arrays, the
    ``i``-th of the shape of ``z`` there, ``F + W + C + (N_i,)``, but that **each ``W`` and each ``C`` axis may be 1**
    (a weight the same for every sample, or for every model of a stack), with one pattern of size-1 axes in all ``d``
    arrays (they pack into one array). The mode, the jet axes and the edge are exact, and so is the rank: never the
    stack of directions ``K``. The typical full weight, one number per coordinate of a mode, is
    ``F + (1,)*len(W) + (1,)*len(C) + (N_i,)``. ``W`` and the widths are read off the sample (check it first,
    :py:func:`check_vectors`). Raise if wrong; return nothing.

    Raises as :py:func:`check_probe_data` does. A checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker. (A block weight has no checker of
    its own: it has no forms, and the sampling engine checks its exact shape on every call.)

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_probe_full_weight
    >>> ww = [np.ones((7, N)) for N in (4, 5, 6)]                     # W = (7,)
    >>> check_probe_full_weight([np.ones((1, N)) for N in (4, 5, 6)], ww, ())     # the same for every sample
    >>> check_probe_full_weight([np.ones((7, 1)) for N in (4, 5, 6)], ww, ())     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the full weight of the probe kind (mode 0) has shape (7, 1); it is of the type of z, ...
    """
    order = contractions._read_order(order, 'check_probe_full_weight')
    _check_data('probe', full_weight, sample, order, stack_shape, 'the full weight', ('W', 'C'))


def check_apply_full_weight(
        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=F+W+C or a number; each W and C axis its size or 1

        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
    """Check an apply full weight against a sample, in its ragged form, and the model's stack: one array of the shape
    of ``z``, ``F + W + C``, but that each ``W`` and each ``C`` axis may be 1; the jet axes exact, the rank exact.
    ``W`` is read off the sample. Raise if wrong; return nothing. Raises as :py:func:`check_apply_data` does.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_apply_full_weight
    >>> ww = [np.ones((7, N)) for N in (4, 5, 6)]                     # W = (7,)
    >>> check_apply_full_weight(np.ones((1,)), ww, ())               # the same for every sample
    >>> check_apply_full_weight(np.ones((7, 2)), ww, (), stack_shape=(2,))    # one per sample and model
    """
    order = contractions._read_order(order, 'check_apply_full_weight')
    _check_data('apply', full_weight, sample, order, stack_shape, 'the full weight', ('W', 'C'))


def check_entries_full_weight(
        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=W+C or a number; each W and C axis its size or 1

        index:        typ.Sequence[typ.Union[     # index^d, good: len=d, elm_shape=W, an integer dtype (not bool), one
                          NDArray,                #   W exactly (not broadcast); a member is an array, an integer or a
                          numbers.Integral,       #   (nested) list of integers
                          typ.Sequence]],
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
    """Check an entries full weight against an index, in its ragged form, and the model's stack: one array of the
    shape of ``z``, ``W + C``, but that each ``W`` and each ``C`` axis may be 1; the rank exact. ``W`` is read off the
    index. Raise if wrong; return nothing. Raises as :py:func:`check_entries_data` does.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_entries_full_weight
    >>> index = np.nonzero(np.ones((2, 3, 4)))                        # W = (24,)
    >>> check_entries_full_weight(np.arange(24.0), index)            # one weight per entry
    >>> check_entries_full_weight(np.ones(()), index)                # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the full weight of the entries kind has shape (); it is of the type of z, ...
    """
    _check_data('entries', full_weight, index, (), stack_shape, 'the full weight', ('W', 'C'))


def _check_against_z(
        kind:      str,                     # 'probe' | 'apply' | 'entries', for the messages

        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight: probe len=d
                                                                                #   (read mode by mode) or packed (read
                                                                                #   whole); else one array

        expected:  typ.Union[typ.Tuple[int, ...], typ.Sequence[typ.Tuple[int, ...]]],   # z's shape: one (read whole),
                                                                                         #   or d, one per probe mode

        loose:     typ.Tuple[int, ...],     # the axes of each shape that may be 1: those of the stacks in size_one
        size_one:  typ.Tuple[str, ...],     # those stacks: ('C',) for y, ('W', 'C') for the full weight
        what:      str,                     # 'the data y' or 'the full weight', for the messages
        describe:  str,                     # what z's shape is made of, '(F = ..., W = ..., C = ...)'
) -> None:
    '''The rule of a data-space object, ``y`` or the full weight, against ``z``'s shape: its one statement for the
    checkers of this module (``check_*_data``, ``check_*_full_weight``), for the batch's ``check``, which calls them,
    and for the oracle's own sums of the data, which read ``y`` and the full weight without the engine.

    **Each array has exactly the shape of** ``z`` **there, its rank included, but that an axis of a stack named in**
    ``size_one`` **may be 1.** The stacks, ``W`` (the samples) and ``C`` (the base points), are collections of
    independent instances, and a size of 1 there means the same for every instance; the structural axes (the mode,
    the jet slots, the edge) are the parts of one measurement and are never broadcast. ``y`` names ``C`` only (data
    the same for every sample are not a dataset); the full weight names ``W`` and ``C``. The rank is exact, so neither
    carries the stack of directions ``K``. The ``d`` arrays of a probe object read mode by mode have one pattern of
    size-1 axes, so that they pack into one array (the refusal names ``np.broadcast_to``).

    ``expected`` says how ``value`` is read: one shape, ``value`` one array read whole (apply; entries; a probe object
    packed for a uniform frame, against ``(d,) + F + W + C + (N,)``); ``d`` shapes, a probe object read mode by mode, a
    tuple or a list of exactly ``d`` arrays, each mode against its own edge. The caller reads the shapes: off a ragged
    sample (this module's checkers) or off the frame (the oracle). A wrong container is a ``TypeError`` (one array where
    the ``d`` arrays are read mode by mode, naming :py:func:`unpack_vectors`; a tuple or a list where one array is read
    whole), anything else a ``ValueError`` naming the mode and the shapes. The engine calls it too, on both layouts
    (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`).'''
    per_mode = len(expected) > 0 and isinstance(expected[0], (tuple, list))
    if per_mode:                                            # a probe object read mode by mode
        d = len(expected)
        if not isinstance(value, (tuple, list)):
            raise TypeError('%s of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form)%s'
                            % (what, _ragged_refusal_end(value)))
        if len(value) != d:
            raise ValueError('%s of the probe kind has exactly d = %d arrays, one per mode: a tuple or a list of '
                             'length d; got %d arrays' % (what, d, len(value)))
        pairs = [(' (mode %d)' % i, value[i], tuple(expected[i]), 'F+W+C+(N_%d,)' % i) for i in range(d)]
    else:                                                   # one array read whole
        if isinstance(value, (tuple, list)):
            raise TypeError('%s of the %s kind is one array, of the type of z; got a %s of length %d'
                             % (what, kind, type(value).__name__, len(value)))
        form = {'probe': '(d,)+F+W+C+(N,)', 'apply': 'F+W+C', 'entries': 'W+C'}[kind]
        pairs = [('', value, tuple(expected), form)]
    stacks = ' and each '.join(size_one)
    rule = ('exactly that shape, but that each %s axis may be 1 (%s); never the stack of directions K'
            % (stacks, 'data shared by a stack' if size_one == ('C',)
               else 'the same for every sample, or for every model of a stack'))
    for where, array, shape, form in pairs:
        got = tuple(np.shape(array))
        if len(got) != len(shape) or any(a != b and not (k in loose and a == 1)
                                         for k, (a, b) in enumerate(zip(got, shape))):
            raise ValueError('%s of the %s kind%s has shape %s; it is of the type of z, whose array there has shape %s '
                             '= %s %s: %s' % (what, kind, where, got, form, shape, describe, rule))
    patterns = [tuple(np.shape(array)[k] for k in loose) for _, array, _, _ in pairs]
    for i, pattern in enumerate(patterns):
        if pattern != patterns[0]:
            names = ' and '.join(size_one)
            raise ValueError('%s of the probe kind: the d arrays have one pattern of size-1 %s axes; mode 0 has the %s '
                             'axes %s, mode %d %s; write the shared ones out with np.broadcast_to'
                             % (what, names, names, patterns[0], i, pattern))
