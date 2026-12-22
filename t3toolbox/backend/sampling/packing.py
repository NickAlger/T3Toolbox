# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The two forms of a per-mode object, and the conversions between them.

A **per-mode object** has one array per mode of the tensor: the sample of probe and apply (the input jets ``ww``),
the entries index, and the probe kind's objects of the type of ``z`` (``z``, the data ``y``, a full weight, a residual
``r``, ``Jp``, ``c``). It comes in two forms, and **the container is the form** (:py:func:`form_of`; nothing else is
read from it):

- **ragged**, a tuple or a list of ``d`` arrays, mode ``i``'s of its own width ``N_i``: the form of the ragged layer
  (``TuckerTensorTrain``, the ``t3_*`` and ``tv_*`` functions);
- **uniform**, one packed array whose first axis is the mode, every mode padded with zeros to one width ``N >= max(N_i)``:
  the form of the uniform layer (``UniformTuckerTensorTrain``, the ``ut3_*`` and ``utv_*`` functions), where ``N`` is
  the width of the supercores.

The tuple of the mode sizes ``(N_0, ..., N_(d-1))`` is ``mode_sizes`` in :py:func:`unpack_vectors`; it is the ``shape`` of
the tensor the object is for, ``x.shape``.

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

**The workflow: pack, sample, unpack.** Pack once (:py:func:`pack_vectors`, :py:func:`pack_index`), sample on the
uniform layer, and unpack a probe output with :py:func:`unpack_vectors` and the mode sizes. What survives packing
(``d``, ``N``, the stacks, the shapes of ``y`` and the weights) the sampling engine checks on every call; the widths do
not survive it, so check them on the ragged form: the ragged sampling functions do, and so does a least-squares batch
(:py:class:`~t3toolbox.backend.optimization.fitting.ProbeBatch` and its siblings) when it is made. To check a sample or
data on their own, state their types to :py:func:`~t3toolbox.backend.base.type_patterns.match_types`; the patterns have
names in :py:mod:`~t3toolbox.backend.sampling.sampling_types`:

>>> import numpy as np
>>> from t3toolbox.backend.base.type_patterns import match_types
>>> from t3toolbox.backend.sampling.sampling_types import INPUT_JETS, PROBE_DATA
>>> ww, y = ([np.ones((7, N)) for N in (4, 5, 6)] for _ in range(2))
>>> s = match_types('my data', ww=(ww, INPUT_JETS), y=(y, PROBE_DATA), given={'F': ()})
>>> print(s['W'], s['N'])
(7,) (4, 5, 6)

**What the packers guarantee.** A new array, never a view of an input; numpy, or jax if any input is a jax array;
every slot of the padding exactly zero. The unpackers return
one array per mode: on numpy, views of the packed array (copy one before writing into it).

**The rule of the data and the full weight**: each array has exactly the shape of ``z`` there, but that an axis of a
stack may be 1, meaning the same for every instance of the stack: for ``y`` an axis of ``C`` (data shared by the models
of a stack), for the full weight an axis of ``W`` or ``C`` (a weight the same for every sample). The mode, the jet axes
and the edge are the parts of one measurement and are exact; the rank is exact, so neither carries the stack of
directions ``K``. The ``d`` arrays of a probe object have one pattern of size-1 axes, so that they pack into one array:
a limitation of packing, not of the rule.

**Errors**, the rule of the sampling layer: a wrong container is a ``TypeError`` (a packed array where the ragged
form is due, or the reverse; a tuple or a list, or any other object, where one array is due, a number excepted, which
is a 0-d array; integers, such as the mode sizes, that are not a sequence of integers); a wrong count, shape, size or
dtype is a ``ValueError``. The structural arguments are read by
:py:func:`~t3toolbox.backend.base.type_patterns.match_types` from the types the signatures state, and its refusals
name the function and the argument.

Examples
--------
Pack, sample, unpack. A tensor of mode sizes ``(4, 5, 6)``, its uniform twin padded to ``N = 6``:

>>> import numpy as np
>>> import t3toolbox as t3
>>> import t3toolbox.backend.sampling.packing as packing
>>> from t3toolbox.backend.sampling.ut3_sampling import ut3_probe
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> ux = t3.UniformTuckerTensorTrain.from_t3(x)
>>> ww = [np.random.randn(7, N) for N in x.shape]                # W = (7,)
>>> ww_packed = packing.pack_vectors(ww)
>>> print(packing.form_of(ww), packing.form_of(ww_packed), ww_packed.shape)
ragged uniform (3, 7, 6)
>>> z = packing.unpack_vectors(ut3_probe(ux.data, ww_packed), x.shape)    # sample packed, unpack the output
>>> print([zi.shape for zi in z], all(bool(np.allclose(a, b)) for a, b in zip(z, x.probe(ww))))
[(7, 4), (7, 5), (7, 6)] True
"""
import numbers
from typing import Annotated, Any, Dict, Literal, Optional, Sequence, Tuple, Union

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
) -> Optional[Literal['ragged', 'uniform']]:  # None: neither form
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


def _packed_notes(**values: Any) -> Dict[str, str]:  # argument -> its value as given: the notes of those given ragged
    return {name: note for name, note in ((name, _packed_note(v)) for name, v in values.items()) if note}


def pack_vectors(
        vectors:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F_in[i]+stack+(N[i],)')],
        N:        Optional[int] = None,        # the packed width, static; None = max(N[i])
        len_P:    int = 0,                     # the number of leading jet axes F_in[i] (their sizes may differ by mode)
) -> Annotated[NDArray, Spec(shape='(d,)+P+stack+(N,)', real='(N[i],)')]:  # P[j] = max over i of F_in[i][j], zero-filled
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
        packed:      Annotated[NDArray, Spec(shape='(d,)+stack+(N,)', real='(N[i],)')],
        mode_sizes:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],  # each at most the packed width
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


def pack_index(
        index: Annotated[
            Sequence[Union[NDArray, int]], Spec(space='index^d', tags='int', len='d', elm_shape='W')
        ],
) -> Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')]:
    """Pack an entries index: its ``d`` integer arrays stacked on a new first axis, ``(d,) + W``. The ragged index is
    numpy's own multi-index, the form :py:func:`numpy.nonzero` returns and ``dense[tuple(index)]`` reads; a member may
    be a Python integer for one entry. An index has no edge: nothing is padded.

    A new array, numpy, or jax if any member is a jax array. Raises a ``TypeError`` for anything but a tuple or a list (an array is packed already), a ``ValueError``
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
    xnp, _, _ = get_backend(False, tree_contains_jax(index))
    return xnp.stack(index)


def unpack_index(
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],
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
        F_in:  Annotated[Tuple[Tuple[int, ...], ...], Spec(len='d', elm_value='F_in[i]')],  # from the parse
        name:  str,                                                                         # the argument, for the message
        who:   str,                                                                         # the function, for the message
) -> None:
    '''Every jet axis of input jets has at least one slot: a ``ValueError`` otherwise.'''
    for i, F_in_i in enumerate(F_in):
        if min(F_in_i, default=1) < 1:
            raise ValueError('%s: %s[%d] has the jet sizes %s: every jet axis has at least one slot'
                             % (who, name, i, F_in_i))


_JETS = ('The first len(order) axes of each array are its jet axes, then W, then the mode: all modes share one W (is '
         'the jet shape right?).')
_INDEX_RULE = "An index is numpy's multi-index: d integer arrays of one shape W, exactly (they are not broadcast)."


def _index_notes(
        index: Any,  # an index as given
) -> Dict[str, str]:  # the note of the index's refusals
    if _form(index) == 'uniform' or type(index).__name__ == 'PackedVectors':
        return {'index': 'For one array of shape (d,)+W, pass tuple(index).'}
    return {'index': _INDEX_RULE}


_CONVERTERS = {('point', 'ragged'): 'ut3_conversions.ut3_to_t3', ('point', 'uniform'): 'ut3_conversions.t3_to_ut3',
               ('frame', 'ragged'): 'ufv_conversions.ut3frame_to_t3frame',
               ('frame', 'uniform'): 'ufv_conversions.t3frame_to_ut3frame'}


def _notes(
        layer:       Literal['ragged', 'uniform'],  # the layer of the function
        twin:        Optional[str],                 # its twin on the other layer, 'ut3_sampling.ut3_probe'; None: it has none
        jets:        bool = True,                   # False: the function takes no jet shape (an ambient transpose)
        order:       Any = (),                      # the jet shape as given: the packer of uniform input jets is told its len_P
        c_per_mode:  bool = True,                   # False: c has no mode axis (apply, entries)
        **values:    Any,                           # argument -> as given: the point or the frame ('x', 'frame', 'data'), then
                                                    #   'coordinates', 'core_directions', 'centers' and the per-mode 'ww', 'c',
                                                    #   'index'
) -> Dict[str, str]:  # argument -> the sentence its refusal ends with: the way out
    '''The ways out a parse adds to the refusals of a sampling function's arguments, read from what was given: the one
    home of these sentences, for the typed sampling functions and for the engine's own parse
    (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`). A point or a frame of the other
    layer is told the twin and the converter, a store in the other form how to mend it; a per-mode argument, a
    direction or the centers in the other form, or the frontend's ``PackedVectors``, how to convert it, with the
    point's padded widths on the uniform layer; an index numpy's rule; ragged input jets otherwise the rule of their
    axes.'''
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


def _check_against_z(
        kind:      Literal['probe', 'apply', 'entries'],                # for messages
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
    '''The rule of a data-space object, ``y`` or the full weight, against ``z``'s shape: its statement for the engine.

    **Each array has exactly the shape of** ``z`` **there, its rank included, but that an axis of a stack named in**
    ``size_one`` **may be 1.** The stacks, ``W`` (the samples) and ``C`` (the base points), are collections of
    independent instances, and a size of 1 there means the same for every instance; the structural axes (the mode,
    the jet slots, the edge) are the parts of one measurement and are never broadcast. ``y`` names ``C`` only (data
    the same for every sample are not a dataset); the full weight names ``W`` and ``C``. The rank is exact, so neither
    carries the stack of directions ``K``. The ``d`` arrays of a probe object read mode by mode have one pattern of
    size-1 axes, so that they pack into one array (the refusal names ``np.broadcast_to``).

    ``expected`` says how ``value`` is read: one shape, ``value`` one array read whole (apply; entries; a probe object
    packed for a uniform frame, against ``(d,) + F + W + C + (N,)``); ``d`` shapes, a probe object read mode by mode, a
    tuple or a list of exactly ``d`` arrays, each mode against its own edge. The engine reads the shapes off the frame. A wrong container is a ``TypeError`` (one array where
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
