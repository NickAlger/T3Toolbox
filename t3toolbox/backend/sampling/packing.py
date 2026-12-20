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
- **uniform**, one packed array whose first axis is the mode, every mode padded with zeros to one width ``N >= max(N_i)``:
  the form of the uniform layer (``UniformTuckerTensorTrain``, the ``ut3_*`` and ``utv_*`` functions), where ``N`` is
  the width of the supercores.

The tuple of the mode sizes ``(N_0, ..., N_(d-1))`` has two names here, for the two sides it is seen from: ``shape``
in the checkers (the shape of the tensor the object is for, as ``x.shape``) and ``mode_sizes`` in
:py:func:`unpack_vectors` (the widths a packed object was packed from). They are the same tuple.

The forms, ragged and uniform:

- the input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``; uniform ``(d,)+F_in+W+(N,)``;
- the entries index: ``len=d``, ``elm_shape=W``, integer; uniform ``(d,)+W``;
- a probe object of the type of ``z``: ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``; uniform ``(d,)+F+W+[K]+C+(N,)``.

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
every slot of the padding exactly zero. The unpackers return
one array per mode: on numpy, views of the packed array (copy one before writing into it).

**The rule of the data and the full weight** (:py:func:`check_probe_data`, :py:func:`check_probe_full_weight` and
their apply and entries twins): each array has exactly the shape of ``z`` there, but that an axis of a stack may be 1,
meaning the same for every instance of the stack: for ``y`` an axis of ``C`` (data shared by the models of a stack),
for the full weight an axis of ``W`` or ``C`` (a weight the same for every sample). The mode, the jet axes and the
edge are the parts of one measurement and are exact; the rank is exact, so neither carries the stack of directions
``K``. The ``d`` arrays of a probe object have one pattern of size-1 axes, so that they pack into one array: a
limitation of packing, not of the rule.

**Errors**, the rule of the sampling layer: a wrong container is a ``TypeError`` (a packed array where the ragged
form is due, or the reverse; a tuple or a list, or any other object, where one array is due, a number excepted, which
is a 0-d array; integers, such as the mode sizes, that are not a sequence of integers); a wrong count, shape, size or
dtype is a ``ValueError``. The structural arguments are read by
:py:func:`~t3toolbox.backend.base.type_patterns.match_types` from the types the signatures state, and its refusals
name the function and the argument.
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
ragged uniform (3, 7, 6)
>>> z = packing.unpack_vectors(ut3_probe(ux.data, ww_packed), x.shape)    # sample packed, unpack the output
>>> print([zi.shape for zi in z], all(bool(np.allclose(a, b)) for a, b in zip(z, x.probe(ww))))
[(7, 4), (7, 5), (7, 6)] True

The checkers take the ragged form: once packed, mode 0's width of 4 is padding, and nothing can say so.

>>> packing.check_probe_data(y_packed, ww, ())                     # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: check_probe_data: y must be a tuple or a list (one member per mode); got one array of shape (3, 7, 6) ...
"""
import numbers
from typing import Annotated, Any, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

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
        value: Union[Sequence[NDArray], NDArray],  # a per-mode object: only its container is read
) -> Literal['ragged', 'uniform']:  # anything else raises a TypeError
    """The form of a per-mode object, read from its container alone: ``'ragged'`` for a tuple or a list, ``'uniform'``
    for a numpy or jax array (of any rank: a 0-d array is uniform, and fails the structural checks that follow);
    anything else (a generator, a Python or numpy scalar, ``None``, any other object) raises a ``TypeError``.
    Nothing but the container is read: not the length of a sequence, not the members, not the shape of an array.
    It runs under ``jax.jit`` (a traced array is an array).

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import form_of
    >>> print(form_of([np.ones(4), np.ones(5)]), form_of((np.ones(4),)), form_of(np.zeros((2, 5))))
    ragged ragged uniform
    >>> print(form_of(np.zeros(())))                                  # the container decides, whatever the rank
    uniform
    >>> form_of(w for w in [np.ones(4)])                             # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: form_of: a per-mode object is a tuple or a list of d arrays (ragged) or one array ...
    """
    form = _form(value)
    if form is None:
        raise TypeError('form_of: a per-mode object is a tuple or a list of d arrays (ragged) or one array whose first '
                        'axis is the mode (uniform); got a %s' % type(value).__name__)
    return form


def _form(
        value: Any,  # any object
) -> Optional[str]:  # 'ragged' | 'uniform' | None (neither form)
    '''The one reading of "the container is the form": a tuple or a list is ragged, a numpy or jax array uniform,
    anything else neither. The callers raise their own messages.'''
    if isinstance(value, (tuple, list)):
        return 'ragged'
    if is_ndarray(value):
        return 'uniform'
    return None


def _given(
        value: Any,  # what a caller was given where a form is due
) -> str:  # how its message ends: 'one array (uniform)', 'a tuple (ragged)', 'a dict'
    form = _form(value)
    if form == 'uniform':
        return 'one array (uniform)'
    return 'a %s%s' % (type(value).__name__, ' (ragged)' if form == 'ragged' else '')


def _is_member(
        value: Any,  # a member of a per-mode object, an apply or entries y or full weight
) -> bool:  # an array (numpy or jax, a tracer included) or a number (a 0-d array)
    '''What may stand where one array is due: a numpy or jax array, or a number (a Python number or a numpy numeric or
    boolean scalar, read as a 0-d array, which then passes or fails by its shape like any other). Anything else, a
    numpy string scalar or an object whose ``.shape`` is not its array's among them, is not.'''
    return is_ndarray(value) or isinstance(value, (numbers.Number, np.number, np.bool_))


_UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'      # the fix a packed array is told


def _ragged_refusal_end(
        value: Any,  # what a caller was given where the ragged form is due
) -> str:  # how the refusal ends: the fix, then what was given
    '''The end of a refusal where a per-mode object is due in the ragged form, a tuple or a list of ``d`` arrays, one
    per mode: one packed array is told :py:func:`unpack_vectors`, and the frontend's ``PackedVectors`` its own
    ``.unpack()``. The class is recognised by its type's name: the backend does not import the frontend.'''
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .unpack() is the ragged form)'
    return '%s; got %s' % (_UNPACK, _given(value))


def _packed_refusal_end(
        value:  Any,            # what a caller was given where one array, the packed form, is due
        fix:    Optional[str],  # the fix for anything else: the packer, with its arguments; None: none
) -> str:  # how the refusal ends: what was given, then the fix
    '''The end of a refusal where the packed form, one array, is due: the frontend's ``PackedVectors`` is told its
    ``.array`` (recognised by its type's name, as in :py:func:`_ragged_refusal_end`: the backend does not import the
    frontend); anything else is named, then the fix.'''
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .array is the packed array)'
    return '; got %s%s' % (_given(value), '' if fix is None else '; ' + fix)


def _read_int(
        n:     Any,  # an integer as given
        what:  str,  # for the message
) -> int:  # a Python int
    if not isinstance(n, numbers.Integral) or isinstance(n, bool):
        raise TypeError('%s is an integer; got %r' % (what, n))
    return int(n)


def _jet_axes(
        len_P:  Any,  # the number of leading jet axes, as given
        who:    str,  # the function, for the message
) -> Tuple[int, ...]:  # (0,)*len_P: a given F for the parse, which settles the count of F_in[i] only
    '''The ``given`` that tells a parse how many leading axes of each array are jet axes ``F_in[i]``: a jet block of
    ``len_P`` axes (their sizes are not read). A ``TypeError`` for a count that is not an integer, a ``ValueError`` for
    a negative one.'''
    len_P = _read_int(len_P, '%s: len_P' % who)
    if len_P < 0:
        raise ValueError('%s: len_P is the number of leading jet axes, >= 0; got %d' % (who, len_P))
    return (0,) * len_P


def _ragged_note(
        value: Any,  # a per-mode argument as given, where the ragged form is due
) -> Optional[str]:  # the way out for a packed array or a PackedVectors; None for anything else
    '''The sentence a parse adds to the refusal of a per-mode argument given packed: one array is told
    :py:func:`unpack_vectors`, the frontend's ``PackedVectors`` its ``.unpack()``.'''
    if type(value).__name__ == 'PackedVectors':
        return 'A PackedVectors is packed: its .unpack() is the ragged form.'
    if _form(value) == 'uniform':
        return ('One array is the packed form, which has lost the widths N_i: for one packed array use '
                'packing.unpack_vectors(packed, mode_sizes).')
    return None


def _packed_note(
        value: Any,  # an argument as given, where one array, the packed form, is due
) -> Optional[str]:  # the way out for a tuple, a list or a PackedVectors; None for anything else
    if type(value).__name__ == 'PackedVectors':
        return 'A PackedVectors holds the packed array as its .array (and unpacks itself: .unpack()).'
    if _form(value) == 'ragged':
        return 'A tuple or a list is the ragged form already.'
    return None


def _packed_notes(**values: Any) -> dict:   # argument -> its value as given: the notes of those given ragged
    return {name: note for name, note in ((name, _packed_note(v)) for name, v in values.items()) if note}


def pack_vectors(
        vectors:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F_in[i]+stack+(N[i],)')],
        N:        Optional[int] = None,        # the packed width, static; None = max(N[i])
        len_P:    int = 0,                     # the number of leading jet axes F_in[i] (their sizes may differ by mode)
) -> Annotated[NDArray, Spec(len='d', elm_shape='P+stack+(N[i],)')]:  # P[j] = max over i of F_in[i][j], zero-filled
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
    ValueError: pack_vectors: vectors[1] and vectors[0] disagree on stack. ...
    >>> pack_vectors(y, N=4)                                         # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: pack_vectors: N = 4 is below the width of vectors[1], 5 ...
    """
    s = match_types(pack_vectors, locals(), given={'F': _jet_axes(len_P, 'pack_vectors')},
                    notes={'vectors': 'The first len_P axes of each array are jet axes, whose sizes may differ by mode; '
                                      'the other axes but the edge agree across the modes.'})
    if s['d'] == 0:
        raise ValueError('pack_vectors: vectors has no mode (an empty %s)' % type(vectors).__name__)
    widths = s['N']
    if N is None:
        N = max(widths)
    N = _read_int(N, 'pack_vectors: N')
    widest = int(np.argmax(widths))
    if N < widths[widest]:
        raise ValueError('pack_vectors: N = %d is below the width of vectors[%d], %d (N >= max(N_i): padding never '
                         'cuts a mode)' % (N, widest, widths[widest]))
    xnp, _, _ = get_backend(False, tree_contains_jax(vectors))
    F_in = tuple(max(jets) for jets in zip(*s['F_in']))           # each jet axis at its largest across the modes
    lead = len(s['stack'])
    return xnp.stack([xnp.pad(xnp.asarray(v), tuple((0, a - b) for a, b in zip(F_in, F_in_i))
                              + ((0, 0),) * lead + ((0, N - n),))
                      for v, F_in_i, n in zip(vectors, s['F_in'], widths)])


def unpack_vectors(
        packed:      Annotated[NDArray, Spec(len='d', elm_shape='stack+(N[i],)')],
        mode_sizes:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],    # each at most the packed width
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='stack+(N[i],)')]:     # on numpy views of packed
    """The modes of a packed per-mode object: ``packed[i, ..., :N_i]`` for each mode ``i``, the padding cut off. The
    inverse of :py:func:`pack_vectors` up to what packing does not keep: the widths are given (``mode_sizes``, a
    uniform tensor's ``shape``), and input jets whose jet sizes differed by mode come back with the largest, the extra
    coefficients zero.

    The padding is not read. On numpy each array is a view of ``packed`` (copy it before writing into it); on jax a
    new array.

    Raises a ``TypeError`` for anything but one array (a tuple or a list is ragged already) or ``mode_sizes`` that are
    not a sequence of integers, a ``ValueError`` for an array with fewer than two axes (the mode and the edge) or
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
    ValueError: unpack_vectors: mode_sizes and packed disagree on d. ...
    """
    s = match_types(unpack_vectors, locals(), notes=_packed_notes(packed=packed))
    if s['d'] == 0:
        raise ValueError('unpack_vectors: packed has shape %s: no mode (the packers refuse one with none)'
                         % (tuple(packed.shape),))
    return tuple(packed[i, ..., :n] for i, n in enumerate(s['N']))


def _index_member(
        member:  Union[NDArray, numbers.Integral, Sequence],  # one mode's member of an index: an array, an
                                                              #   integer or a (nested) list of integers
        where:   str,                                         # 'pack_index: index[1]', for the message
) -> NDArray:                                                 # the member as one array: itself if an array,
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
        index:  Sequence[Union[NDArray, numbers.Integral, Sequence]],  # index^d: len=d; each member an array, an
                                                                       #   integer or a nested list of integers
        name:   str,                                                   # the caller's prefix, 'sampling_variables: '
) -> Tuple[NDArray, ...]:  # the members as arrays: len=d, elm_shape=W, an integer dtype (not bool)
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
        index: Annotated[
            Sequence[Union[NDArray, int, Sequence]], Spec(space='index^d', tags='int', len='d', elm_shape='W')
        ],  # a member an integer array, an integer or a nested list of integers
) -> Annotated[NDArray, Spec(space='index^d', tags='int', len='d', elm_shape='W')]:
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
    s = match_types(pack_index, locals(), notes=_index_notes(index))
    if s['d'] == 0:
        raise ValueError('pack_index: index has no mode (an empty %s)' % type(index).__name__)
    members = tuple(_index_member(member, 'pack_index: index[%d]' % i) for i, member in enumerate(index))
    xnp, _, _ = get_backend(False, tree_contains_jax(members))
    return xnp.stack(members)


def unpack_index(
        index: Annotated[NDArray, Spec(space='index^d', tags='int', len='d', elm_shape='W')],
) -> Annotated[Tuple[NDArray, ...], Spec(space='index^d', tags='int', len='d', elm_shape='W')]:  # on numpy views of index
    """The ``d`` integer arrays of a packed entries index, ``tuple(index)``: the inverse of :py:func:`pack_index`,
    exactly (an index has no padding). On numpy each array is a view of ``index``.

    Raises a ``TypeError`` for anything but one array (a tuple or a list is ragged already), a ``ValueError`` for a 0-d
    array, one with no mode, or one not of an integer dtype.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import unpack_index
    >>> print([i.tolist() for i in unpack_index(np.array([[0, 3], [1, 1], [2, 0]]))])
    [[0, 3], [1, 1], [2, 0]]
    """
    s = match_types(unpack_index, locals(), notes=_packed_notes(index=index))
    if s['d'] == 0:
        raise ValueError('unpack_index: index has shape %s; it has the mode axis first, (d,)+W, with d >= 1'
                         % (tuple(index.shape),))
    return tuple(index[i] for i in range(s['d']))


#################################################################
########    The checkers of the ragged form    ##################
#################################################################

def _box(
        order:  Tuple[int, ...],  # the jet shape, as given
        who:    str,              # the function, for the message
) -> Tuple[int, ...]:  # F = tuple(n+1 for n in order): the given of a parse
    return tuple(n + 1 for n in contractions._read_order(order, who))


def _require_jet_slots(
        F_in:  Tuple[Tuple[int, ...], ...],  # the jet sizes of each mode, from the parse
        name:  str,                          # the argument, for the message
        who:   str,                          # the function, for the message
) -> None:
    '''Every jet axis of input jets has at least one slot: a ``ValueError`` otherwise.'''
    for i, F_in_i in enumerate(F_in):
        if min(F_in_i, default=1) < 1:
            raise ValueError('%s: %s[%d] has the jet sizes %s: every jet axis has at least one slot'
                             % (who, name, i, F_in_i))


def _one_pattern_of_ones(
        value:  Sequence[NDArray],  # a probe object read mode by mode, parsed
        start:  int,                # the first axis that may be 1
        stop:   int,                # one past the last
        what:   str,                # 'y' or 'full_weight', for the message
        names:  str,                # 'C', or 'W and C', for the message
        who:    str,                # the function, for the message
) -> None:
    '''A limitation of packing: the ``d`` arrays of a probe object have one pattern of size-1 stack axes, so that they
    pack into one array. A ``ValueError`` naming ``np.broadcast_to`` otherwise.'''
    patterns = [tuple(int(n) for n in np.shape(array)[start:stop]) for array in value]
    for i, pattern in enumerate(patterns):
        if pattern != patterns[0]:
            raise ValueError('%s: the d arrays of %s have one pattern of size-1 %s axes, so that they pack into one '
                             'array; mode 0 has the %s axes %s, mode %d %s; write the shared ones out with '
                             'np.broadcast_to' % (who, what, names, names, patterns[0], i, pattern))


_JETS = ('The first len(order) axes of each array are its jet axes, then W, then the mode: all modes share one W (is '
         'the jet shape right?).')
_CHECK_SAMPLE = 'The data are checked against a good sample: check it first, with check_vectors. ' + _JETS
_INDEX_RULE = ("An index is numpy's multi-index: d integer arrays (or nested lists of integers) of one shape W, "
               'exactly (they are not broadcast).')
_CHECK_INDEX = 'The data are checked against a good index: check it first, with check_index. ' + _INDEX_RULE


def _index_notes(
        index:  Any,                 # an index as given
        rule:   str = _INDEX_RULE,   # the note for anything but one array
) -> dict:                           # the note of the index's refusals
    if _form(index) == 'uniform' or type(index).__name__ == 'PackedVectors':
        return {'index': 'For one array of shape (d,)+W, pass tuple(index).'}
    return {'index': rule}


_CONVERTERS = {('point', 'ragged'): 'ut3_conversions.ut3_to_t3', ('point', 'uniform'): 'ut3_conversions.t3_to_ut3',
               ('frame', 'ragged'): 'ufv_conversions.ut3frame_to_t3frame',
               ('frame', 'uniform'): 'ufv_conversions.t3frame_to_ut3frame'}


def _notes(
        layer:       str,              # 'ragged' | 'uniform': the layer of the function
        twin:        Optional[str],    # its twin on the other layer, 'ut3_sampling.ut3_probe'; None: it has none
        jets:        bool = True,      # False: the function takes no jet shape (an ambient transpose)
        order:       Any = (),         # the jet shape as given: the packer of uniform input jets is told its len_P
        c_per_mode:  bool = True,      # False: c has no mode axis (apply, entries)
        **values:    Any,              # argument -> as given: the point or the frame ('x', 'frame', 'data'), then
                                       #   'coordinates', 'core_directions', 'centers' and the per-mode 'ww', 'c',
                                       #   'index'
) -> dict:  # argument -> the sentence its refusal ends with: the way out
    '''The ways out a parse adds to the refusals of a sampling function's arguments, read from what was given: the one
    home of these sentences, for the typed sampling functions and for the engine's own parse
    (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`). A point or a frame of the other
    layer is told the twin and the converter, a store in the other form how to mend it; a per-mode argument, a
    direction or the centers in the other form, or the frontend's ``PackedVectors``, how to convert it, with the
    point's padded widths on the uniform layer; an index numpy's rule; ragged input jets otherwise the rule of their
    axes (as :py:func:`~t3toolbox.backend.sampling.packing.check_vectors` tells it).'''
    notes = {}
    point = next((values[k] for k in ('x', 'frame', 'data') if k in values), None)
    held = lambda value: isinstance(value, (tuple, list)) and len(value) > 0
    for name, value in values.items():
        if name in ('x', 'frame', 'data'):
            kind = 'frame' if name == 'frame' else 'point'
            if not held(value):
                continue
            stores = value[:4 if kind == 'frame' else 2]
            if layer == 'ragged' and any(not isinstance(part, (tuple, list)) for part in stores):
                notes[name] = ("A ragged %s's stores are tuples or lists of d cores: for d cores of one shape pass "
                               "tuple(...) of the store; a uniform %s (supercores) is the uniform layer's: call %s, or "
                               "convert it whole with %s." % (kind, kind, twin, _CONVERTERS[kind, 'ragged']))
            elif layer == 'uniform' and any(not is_ndarray(part) for part in stores):
                notes[name] = ("A uniform %s's stores are supercores, one array each: stack padded slices with "
                               "np.stack(...); a ragged %s (tuples of cores) is the ragged layer's: call %s, or "
                               "convert it whole with %s." % (kind, kind, twin, _CONVERTERS[kind, 'uniform']))
        elif name in ('coordinates', 'core_directions', 'centers'):
            if not held(value):
                continue
            if layer == 'ragged' and any(is_ndarray(part) for part in value):
                notes[name] = ('Each part is a tuple or a list of d arrays, one per mode: for d arrays of one shape '
                               'pass tuple(...) of the part.')
            elif layer == 'uniform' and any(isinstance(part, (tuple, list)) for part in value) and held(point):
                frame = len(point) == 6
                widths = dict(N=np.shape(point[0])[-1], nD=np.shape(point[0])[-2],
                              nU=np.shape(point[1 if frame else 0])[-2], rL=np.shape(point[2 if frame else 1])[-3],
                              rR=np.shape(point[3 if frame else 1])[-3])
                notes[name] = ("A UT3BasePoint's .centers is (Vc, Hc), and ufv_conversions.t3coordinates_to_"
                               "ut3coordinates(centers, N=%(N)d, nD=%(nD)d, nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) "
                               "converts ragged centers at this frame's widths." % widths if name == 'centers' else
                               "A UT3Tangent's .coordinates is (V, H), and ufv_conversions.t3coordinates_to_"
                               "ut3coordinates(coordinates, N=%(N)d, nD=%(nD)d, nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) "
                               "converts ragged coordinates at this frame's widths." % widths
                               if name == 'coordinates' else
                               "A uniform tensor's .data[:2] is (dB, dG), and ut3_conversions.t3_to_ut3(direction, "
                               "N=%(N)d, n=%(nD)d, r=%(rL)d) converts a ragged one at this %(s)s's widths."
                               % dict(widths, s='frame' if frame else 'point'))
        elif name == 'index':
            if layer == 'ragged':
                notes[name] = _index_notes(value)['index']
            elif type(value).__name__ == 'PackedVectors':
                notes[name] = 'An index has no edge: it is one bare integer array, not a PackedVectors.'
            elif isinstance(value, (tuple, list)):
                notes[name] = ("numpy's multi-index, a tuple or a list of d arrays, is the ragged form: pack it with "
                               't3toolbox.backend.sampling.packing.pack_index(index).')
        elif name == 'c' and not c_per_mode:
            if type(value).__name__ == 'PackedVectors':
                notes[name] = 'c has no mode axis: it is one array; a PackedVectors holds a per-mode object.'
        elif layer == 'ragged':
            note = _ragged_note(value) or (_JETS if name == 'ww' and jets else None)
            if note:
                notes[name] = note
        elif type(value).__name__ == 'PackedVectors':
            notes[name] = _packed_note(value)
        elif isinstance(value, (tuple, list)):
            N = '%d' % np.shape(point[0])[-1] if held(point) and is_ndarray(point[0]) else 'N'
            len_P = ', len_P=%d' % len(order) if name == 'ww' and isinstance(order, tuple) and order else ''
            notes[name] = ('A tuple or a list is the ragged form: pack it once with packing.pack_vectors(%s, N=%s%s).'
                           % (name, N, len_P))
    return notes


_STACK = 'stack_shape is C, the stack of base points of the model the data are for: () for an unstacked model.'
_Y_RULE = ('y has the shape of z there, but that each axis of C may be 1 (data shared by the models of a stack); it '
           'never has the stack of directions K.')
_WEIGHT_RULE = ('The full weight has the shape of z there, but that each axis of W and of C may be 1 (the same for '
                'every sample, or for every model of a stack); it never has the stack of directions K.')


def check_vectors(
        vectors: Annotated[
            Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')
        ],
        order:  Tuple[int, ...],                                           # the jet shape (n_1, ..., n_m): m jet axes
        shape:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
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

    Raises a ``TypeError`` for anything but a tuple or a list (a packed array: check before packing, its widths are
    lost; the message names :py:func:`unpack_vectors`, and for the frontend's ``PackedVectors`` its ``.unpack()``), a
    member that is neither an array nor a number, or a ``shape`` that is not a sequence of integers; a ``ValueError``
    for a ``shape`` with no mode, the wrong number of arrays, too few axes (a number, a 0-d array, has none), a jet axis
    of no slot, modes whose ``W`` disagree, or a mode size that is not ``N_i``; and, for the jet shape, what the
    library's one reader of it raises everywhere (a ``TypeError`` for anything but a tuple of integers, a ``ValueError``
    for a negative entry; its message names this function). The values are not read. A checker, not a guarantee: no
    backend function calls it but :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a
    checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_vectors
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> ww, pp = ([np.random.randn(7, N) for N in shape] for _ in range(2))     # W = (7,)
    >>> check_vectors(ww, (), shape)                                  # good: returns nothing
    >>> check_vectors(affine_jet(ww, pp), (2,), shape)                # the line ww + s pp, at the jet shape (2,)
    >>> check_vectors(ww[:2] + [np.zeros((7, 9))], (), shape)
    Traceback (most recent call last):
        ...
    ValueError: check_vectors: shape and vectors[2] disagree on N[2].
        shape       has the value (4, 5, 6)  so N[2] = 6   [value=(N[0],...,N[d-1])]
        vectors[2]  has shape (7, 9)         so N[2] = 9   [len=d, elm_shape=F_in[i]+W+(N[i],)]
        The first len(order) axes of each array are its jet axes, then W, then the mode: all modes share one W (is the jet shape right?).

    The trap: the line, checked with its jet shape forgotten, passes, its jet axis read as a sample axis:

    >>> check_vectors(affine_jet(ww, pp), (), shape)                  # passes: W read as (2, 7)
    """
    s = match_types(check_vectors, locals(), given={'F': _box(order, 'check_vectors')},
                    notes={'vectors': _ragged_note(vectors) or _JETS})
    if s['d'] == 0:
        raise ValueError('check_vectors: shape has no mode (an empty %s): a tensor has d >= 1 modes, '
                         '(N_0, ..., N_(d-1))' % type(shape).__name__)
    _require_jet_slots(s['F_in'], 'vectors', 'check_vectors')


def check_index(
        index: Annotated[
            Sequence[Union[NDArray, int, Sequence]], Spec(space='index^d', tags='int', len='d', elm_shape='W')
        ],  # a member an integer array, an integer or a nested list of integers
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
) -> None:
    """Check the sample of entries, the index, in its ragged form: a tuple or a list of ``d = len(shape)`` integer
    arrays (numpy's multi-index), all of one shape ``W`` exactly (they are not broadcast). A member may be an array, a
    Python integer or a (nested) list of integers. Raise if wrong; return nothing.

    Raises a ``TypeError`` for anything but a tuple or a list (a single array, ``(d,) + W``: pass ``tuple(index)``) or a
    ``shape`` that is not a sequence of integers; a ``ValueError`` for a ``shape`` with no mode, the wrong number of
    arrays, a member not of an integer dtype, or members of different shapes. The values are not read: an index outside
    its mode's range is not caught (the sampling functions raise on a numpy one). A checker, not a guarantee: no backend
    function calls it but :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_index
    >>> check_index([9, 4, 7], (10, 10, 10))                         # one grid point
    >>> check_index(np.nonzero(np.ones((2, 3, 4))), (2, 3, 4))       # every point, W = (24,)
    >>> check_index(np.array([[9], [4], [7]]), (10, 10, 10))         # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: check_index: index must be a tuple or a list (one member per mode); got one array of shape (3, 1) ...
    """
    s = match_types(check_index, locals(), notes=_index_notes(index))
    if s['d'] == 0:
        raise ValueError('check_index: shape has no mode (an empty %s): a tensor has d >= 1 modes'
                         % type(shape).__name__)


def check_probe_data(
        y: Annotated[Sequence[NDArray], Spec(name='y', space='Y*', len='d', elm_shape='F+W+~C+(N[i],)')],
        sample: Annotated[
            Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')
        ],
        order:        Tuple[int, ...],                                 # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),  # the model's stack of base points
) -> None:
    """Check probe data ``y``, in its ragged form, against a sample and the model's stack: ``d`` arrays, the ``i``-th of
    the shape of ``z`` there, ``F + W + C + (N_i,)``, on the full box ``F`` whatever the input jet sizes, with ``W``
    and the widths ``N_i`` read off the sample (check it first, :py:func:`check_vectors`). **Exactly that shape, but
    that each ``C`` axis may be 1** (data shared by every model of a stack), with one pattern of size-1 ``C`` axes in
    all ``d`` arrays (a limitation of packing, which packs them into one array). Data the same for every sample are not
    a dataset: a size-1 ``W``, jet or edge axis is refused, as the sampling engine refuses it. The rank is exact: data
    of a stacked model checked without its ``stack_shape`` fail. Raise if wrong; return nothing.

    It is ``y``'s checker. A full weight has its own (:py:func:`check_probe_full_weight`); ``z``, a residual ``r`` and
    a ``c`` have no public checker: they are exact on ``C``, which this one lets be 1, and the sampling engine checks
    them exactly where it takes them (a held ``c`` on every call).

    **What a shape cannot say** (the trap of :py:func:`check_vectors`): ``W`` is read off the sample with the jet
    shape given; with it forgotten, data whose jet axes have the input's jet sizes pass. Say the jet shape.

    Raises a ``TypeError`` for a ``y`` or a sample that is not a tuple or a list (a packed array: check before
    packing; the widths are read off the sample), a mode that is neither an array nor a number, or a ``stack_shape``
    that is not a sequence of integers; a ``ValueError`` for an empty sample, another number of arrays than the
    sample's, or a shape against the rule (a number is a 0-d array, and fails by its shape). A refusal that names the
    sample ends by saying to check it first, with :py:func:`check_vectors`. A checker, not a guarantee: no backend
    function calls it but :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker.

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
    ValueError: check_probe_data: y[0] and given disagree on F. ...
    """
    s = match_types(check_probe_data, locals(), given={'F': _box(order, 'check_probe_data')},
                    first=('sample', 'stack_shape'),     # the references first: a conflict blames the data
                    notes={'y': _ragged_note(y) or _Y_RULE, 'sample': _ragged_note(sample) or _CHECK_SAMPLE,
                           'stack_shape': _STACK})
    _require_data_sample(s, 'check_probe_data')
    for i, y_i in enumerate(y):
        _require_member(y_i, 'y[%d]' % i, 'check_probe_data')
    m, W, C = len(s['F']), s['W'], s['C']
    _one_pattern_of_ones(y, m + len(W), m + len(W) + len(C), 'y', 'C', 'check_probe_data')


def _require_member(
        value:  Any,  # one array of the data or a full weight, parsed
        name:   str,  # the argument, for the message
        who:    str,  # the function, for the message
) -> None:
    '''What stands where one array of data is due is a numpy or jax array or a number (:py:func:`_is_member`): a
    ``TypeError`` for anything else that a parse reads as an array by its shape, a numpy string scalar among them.'''
    if not _is_member(value):
        raise TypeError('%s: %s is one array (numpy or jax), or a number; got a %s' % (who, name, type(value).__name__))


def _require_data_sample(
        s:    Any,  # the parse of a data checker's call (a TypeMatch)
        who:  str,  # the checker
) -> None:
    '''What the data checkers ask of the sample beyond its type: at least one mode, a slot on every jet axis.'''
    if s['d'] == 0:
        raise ValueError('%s: the sample has no mode; %s' % (who, _CHECK_SAMPLE))
    _require_jet_slots(s['F_in'], 'sample', who)


def check_apply_data(
        y: Annotated[Union[NDArray, float], Spec(name='y', space='Y*', shape='F+W+~C')],  # a number is a 0-d array
        sample: Annotated[
            Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')
        ],
        order:        Tuple[int, ...],                                 # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),  # the model's stack of base points
) -> None:
    """Check apply data ``y`` against a sample, in its ragged form, and the model's stack: one array of the shape of
    ``z``, ``F + W + C``, with ``W`` read off the sample (check it first, :py:func:`check_vectors`). Exactly that
    shape, but that each ``C`` axis may be 1, as for :py:func:`check_probe_data` (whose texts hold here). Apply data
    have no mode axis and no forms: the same array on both layers; a number is a 0-d array (the ``z`` of one sample with
    no jets and no stack is one). Raise if wrong; return nothing.

    The sample is taken in its ragged form, as by every checker of this module: only ``W`` is read off it, which would
    survive packing, but the checkers take one form. Raises a ``TypeError`` for a ``y`` that is neither one array nor a
    number, a sample that is not a tuple or a list (a packed one included), or a ``stack_shape`` that is not a sequence
    of integers; a ``ValueError`` for an empty sample or a shape against the rule; a bad sample as
    :py:func:`check_probe_data` says. A checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`, itself a checker.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.packing import check_apply_data
    >>> ww = [np.ones((7, N)) for N in (4, 5, 6)]                     # W = (7,)
    >>> check_apply_data(np.zeros(7), ww, ())
    >>> check_apply_data(np.zeros((1,)), ww, ())                     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: check_apply_data: y and sample[0] disagree on W. ...
    """
    s = match_types(check_apply_data, locals(), given={'F': _box(order, 'check_apply_data')},
                    first=('sample', 'stack_shape'),     # the references first: a conflict blames the data
                    notes={'y': _Y_RULE, 'sample': _ragged_note(sample) or _CHECK_SAMPLE, 'stack_shape': _STACK})
    _require_data_sample(s, 'check_apply_data')
    _require_member(y, 'y', 'check_apply_data')


def check_entries_data(
        y: Annotated[Union[NDArray, float], Spec(name='y', space='Y*', shape='W+~C')],  # a number is a 0-d array

        index: Annotated[
            Sequence[Union[NDArray, int, Sequence]], Spec(space='index^d', tags='int', len='d', elm_shape='W')
        ],  # a member an integer array, an integer or a nested list of integers
        stack_shape: Annotated[Sequence[int], Spec(value='C')] = (),  # the model's stack of base points
) -> None:
    """Check entries data ``y`` against an index, in its ragged form, and the model's stack: one array of the shape of
    ``z``, ``W + C``, with ``W`` read off the index (check it first, :py:func:`check_index`). Exactly that shape, but
    that each ``C`` axis may be 1. The entries kind has no jets; a number is a 0-d array (the ``z`` of one grid point
    of an unstacked model is one). Raise if wrong; return nothing.

    The index is taken in its ragged form, as by every checker of this module (only ``W`` is read off it). Raises a
    ``TypeError`` for a ``y`` that is neither one array nor a number, an index that is not a tuple or a list (one
    array: pass ``tuple(index)``), or a ``stack_shape`` that is not a sequence of integers; a ``ValueError`` for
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
    s = match_types(check_entries_data, locals(), first=('index', 'stack_shape'),
                    notes={'y': _Y_RULE, 'stack_shape': _STACK, **_index_notes(index, _CHECK_INDEX)})
    if s['d'] == 0:
        raise ValueError('check_entries_data: the index has no mode; ' + _CHECK_INDEX)
    _require_member(y, 'y', 'check_entries_data')


def check_probe_full_weight(
        full_weight: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
        sample: Annotated[
            Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')
        ],
        order:        Tuple[int, ...],                                 # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),  # the model's stack of base points
) -> None:
    """Check a probe full weight, in its ragged form, against a sample and the model's stack: ``d`` arrays, the
    ``i``-th of the shape of ``z`` there, ``F + W + C + (N_i,)``, but that **each ``W`` and each ``C`` axis may be 1**
    (a weight the same for every sample, or for every model of a stack), with one pattern of size-1 axes in all ``d``
    arrays (a limitation of packing, which packs them into one array). The mode, the jet axes and the edge are exact,
    and so is the rank: never the stack of directions ``K``. The typical full weight, one number per coordinate of a
    mode, is ``F + (1,)*len(W) + (1,)*len(C) + (N_i,)``. ``W`` and the widths are read off the sample (check it first,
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
    ValueError: check_probe_full_weight: full_weight[0] and sample[0] disagree on N[0]. ...
    """
    s = match_types(check_probe_full_weight, locals(), given={'F': _box(order, 'check_probe_full_weight')},
                    first=('sample', 'stack_shape'),     # the references first: a conflict blames the data
                    notes={'full_weight': _ragged_note(full_weight) or _WEIGHT_RULE,
                           'sample': _ragged_note(sample) or _CHECK_SAMPLE, 'stack_shape': _STACK})
    _require_data_sample(s, 'check_probe_full_weight')
    for i, weight_i in enumerate(full_weight):
        _require_member(weight_i, 'full_weight[%d]' % i, 'check_probe_full_weight')
    m, W, C = len(s['F']), s['W'], s['C']
    _one_pattern_of_ones(full_weight, m, m + len(W) + len(C), 'full_weight', 'W and C', 'check_probe_full_weight')


def check_apply_full_weight(
        full_weight: Annotated[Union[NDArray, float], Spec(shape='F+~W+~C')],  # a number is a 0-d array
        sample: Annotated[
            Sequence[NDArray], Spec(name='input jets', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')
        ],
        order:        Tuple[int, ...],                                 # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),  # the model's stack of base points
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
    s = match_types(check_apply_full_weight, locals(), given={'F': _box(order, 'check_apply_full_weight')},
                    first=('sample', 'stack_shape'),     # the references first: a conflict blames the data
                    notes={'full_weight': _WEIGHT_RULE, 'sample': _ragged_note(sample) or _CHECK_SAMPLE,
                           'stack_shape': _STACK})
    _require_data_sample(s, 'check_apply_full_weight')
    _require_member(full_weight, 'full_weight', 'check_apply_full_weight')


def check_entries_full_weight(
        full_weight: Annotated[Union[NDArray, float], Spec(shape='~W+~C')],  # a number is a 0-d array
        index: Annotated[
            Sequence[Union[NDArray, int, Sequence]], Spec(space='index^d', tags='int', len='d', elm_shape='W')
        ],  # a member an integer array, an integer or a nested list of integers
        stack_shape: Annotated[Sequence[int], Spec(value='C')] = (),  # the model's stack of base points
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
    ValueError: check_entries_full_weight: full_weight has shape (): 0 axes, where its pattern needs 1 ...
    """
    s = match_types(check_entries_full_weight, locals(), first=('index', 'stack_shape'),
                    notes={'full_weight': _WEIGHT_RULE, 'stack_shape': _STACK, **_index_notes(index, _CHECK_INDEX)})
    if s['d'] == 0:
        raise ValueError('check_entries_full_weight: the index has no mode; ' + _CHECK_INDEX)
    _require_member(full_weight, 'full_weight', 'check_entries_full_weight')


def _check_against_z(
        kind:      str,                                                 # 'probe' | 'apply' | 'entries', for messages
        value:     Union[Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight: probe len=d (read mode
                                                                        #   by mode) or packed (read whole); else one
                                                                        #   array
        expected:  Union[Tuple[int, ...], Sequence[Tuple[int, ...]]],   # z's shape: one (read whole), or d, one per
                                                                        #   probe mode
        loose:     Tuple[int, ...],                                     # the axes of each shape that may be 1: those
                                                                        #   of the stacks in size_one
        size_one:  Tuple[str, ...],                                     # those stacks: ('C',) for y, ('W', 'C') for
                                                                        #   the full weight
        what:      str,                                                 # 'the data y' or 'the full weight'
        describe:  str,                                                 # what z's shape is made of, '(F = ..., ...)'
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
