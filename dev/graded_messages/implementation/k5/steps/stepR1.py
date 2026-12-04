"""K5 part R, step 1: the engine takes the packed form only on a uniform frame (K5_DESIGN_NOTE.md §3.2, §3.5, D5;
k5/prose_edits.md §0 rows E1 to E14, F1; §1 the engine's signatures; §3 the engine's texts).

- ``backend/packing.py``: ``_packed_refusal_end`` (prose §0, in full); ``_check_against_z``'s last sentence (the
  engine calls it now).
- ``backend/sampling_variables.py``: ``frame_padded_width`` (new, public, after ``frame_stack_shape``);
  ``_require_uniform_engine_arguments`` (E1 to E5, E8 to E10, E14), called before any shape is read; the two
  ``pack_if_ragged`` lines gone; ``_uniform_index`` reads an array only; ``_check_form`` E6, E7; ``_read_K`` and
  ``_check_stacks`` E11 to E13 on whole supercores; D5: ``_data_space_arrays``, ``_check_y``,
  ``_check_full_weight``, ``_check_block_weight`` replaced by ``_check_data_space`` (``packing._check_against_z``) and
  ``jets._read_block_weight``; ``ut3_operations`` not imported; the signatures of prose §1; the texts of prose §3.

    python3 -B stepR1.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ------------------------------------------------------------------------------------------------------------ packing
PK = 't3toolbox/backend/packing.py'
t = F[PK]
t = sub(t, '''    return '%s; got %s' % (_UNPACK, _given(value))


''', '''    return '%s; got %s' % (_UNPACK, _given(value))


def _packed_refusal_end(
        value:  typ.Any,                    # what a caller was given where one array, the packed form, is due
        fix:    typ.Optional[str],          # the fix for anything else: the packer, with its arguments; None: none
) -> str:                                   # how the refusal ends: what was given, then the fix
    \'\'\'The end of a refusal where the packed form, one array, is due: the frontend's ``PackedVectors`` is told its
    ``.array`` (recognised by its type's name, as in :py:func:`_ragged_refusal_end`: the backend does not import the
    frontend); anything else is named, then the fix.\'\'\'
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .array is the packed array)'
    return '; got %s%s' % (_given(value), '' if fix is None else '; ' + fix)


''', 'packing: _packed_refusal_end')
t = sub(t, '''    whole), anything else a ``ValueError`` naming the mode and the shapes. The engine states the same rule for itself,
    in its own words, in ``sampling_variables._check_y`` and ``_check_full_weight``.\'\'\'
''', '''    whole), anything else a ``ValueError`` naming the mode and the shapes. The engine calls it too, on both layouts
    (:py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`).\'\'\'
''', 'packing: _check_against_z, the engine calls it')
F[PK] = t

# ------------------------------------------------------------------------------------------------- sampling_variables
SV = 't3toolbox/backend/sampling_variables.py'
t = F[SV]

# --- the module docstring (prose §3)
t = sub(t, '''may be a Python integer or a list, read once, on entry), on the uniform layout one array ``(d,) + W`` (a sequence given
there is read as one array). It
is neither counted for the dtype nor cast.''', '''may be a Python integer or a list, read once, on entry), on the uniform layout one integer array ``(d,) + W``, packed
(:py:func:`~t3toolbox.backend.packing.pack_index`). It
is neither counted for the dtype nor cast.''',
        'module: the entries paragraph')
t = sub(t, '''site rows read ``index[i]``, and nothing stacks them. On the uniform layout the index is read as one array (a
sequence first by ``np.asarray``), its dtype (an integer, not bool) and its values against the real mode sizes.
''', '''site rows read ``index[i]``, and nothing stacks them.
''', 'module: the ragged layout, its last sentence')
start = t.index('**The uniform layout.** A uniform frame is')
end = t.index("ragged sample's form is the business of the functions built on the engine.\n") + len(
    "ragged sample's form is the business of the functions built on the engine.\n")
t = t[:start] + '''**The uniform layout takes the packed form only.** A uniform frame is ``(D, U, L, R, shape, masks)``, today's
uniform frame ``.data``, and a uniform point ``(B, G, shape, masks)``, ``UniformTuckerTensorTrain.data`` (the layout
first, by ``is_ndarray``, then the count). The supercores have the site index ``d`` leading; the masks and ``shape``
are host values, static: a traced mask raises (under ``jit``, pass the frame inside its object, where the masks and
``shape`` are ``aux_data``, or close over them). Every per-mode argument is one array, its mode axis first: the input
jets ``(d,)+F_in+W+(N,)``, the entries index ``(d,)+W`` (an integer dtype, not bool), a probe ``y`` and full weight
``(d,)+F+W+C+(N,)``, a held variable of the type of ``z`` likewise; every direction and ``Vc`` is one supercore.
Anything else is refused on entry with a ``TypeError`` naming the packer and the frame's padded width
(:py:func:`~t3toolbox.backend.packing.pack_vectors` ``(ww, N=...)``,
:py:func:`~t3toolbox.backend.packing.pack_index`): the engine never converts a form. The packer brings the modes' jet
axes to their largest size by zero coefficients, which are data; only the mode edge is padding. The sizes are read
off the supercores' own shapes and the packed sample's, not slice by slice. **A packed array carries no mode sizes,
and the engine holds none for it:** the frame's ``shape`` says where each mode's real slots end, and a per-mode
argument packed for other mode sizes at the same ``N`` is accepted with no error and read against them (slots beyond
``N_i`` dropped, missing ones read as zero). Keeping the widths right is the caller's precondition: check the ragged
form with the checkers of :py:mod:`~t3toolbox.backend.packing` before packing, or use the frontend's
``PackedVectors``, which carries its mode sizes and is checked against the tensor's.

**Junk in the padding is never read.** The engine selects every input's padding away on entry, ``where(mask, x,
0)`` with the zero of ``x``'s own dtype and on ``x``'s own array module, before the dtype is chosen and anything is
cast or computed: the stores with their own masks; ``V``, ``H`` and ``Vc`` with the frame's variation masks;
``D_dot`` and ``L_dot`` with the frame's ``D`` and ``L`` masks, never the point's (a superset at TT slack); every
Tucker-shaped input, the sample and probe's ``y`` and full weight with the shape mask on the mode axis ``N`` (the
sample's jet axes untouched: their slots are coefficients); a held variable with its table's masks. The block weight
and apply's and entries' data have no edge and nothing to select. So the padding of every input may hold anything,
``inf`` and ``nan`` included, and every output is what it is with zero padding: a selection does no arithmetic on
what it discards, where a product by the mask would make ``0 * inf`` a ``nan``. (The rest of the uniform library
masks by a product: the padding of the cores of a uniform tensor must be finite there.) The start values carry
ones on the real slots of their end bond only. The entries kind's numpy index outside ``[-N_i, N_i)`` raises an
``IndexError`` as on ragged, and a negative one counts from ``N_i``; a jax index is not checked (out of range it
reads a zero column). The steps see no mask: the site rows go through ``xmap`` and the sweeps through ``xscan``
over the leading ``d``, the terms with ``over_orders='scan'``; a whole step acts on one packed array at once (a map
over the modes is one array operation, the mode axis leading). On exit every output is selected by its table
(``_mask_variable``), **the** ``'w'`` **of probe and apply included** (the sample as read, its padding zero): every
output's padding is exactly ``0``. The masks are layered (each family alone keeps the real parts right when every
other operand is masked). A uniform call returns the uniform layout: a variable is one array, its index leading
(``(d,)`` or ``(d + 1,)``).
''' + t[end:]

# --- imports, __all__
t = sub(t, '''import t3toolbox.backend.sampling_steps as sampling_steps
import t3toolbox.backend.ut3_operations as ut3_operations
from t3toolbox.backend.common import *
from t3toolbox.backend.jets import _lowest_precision_dtype
''', '''import t3toolbox.backend.sampling_steps as sampling_steps
from t3toolbox.backend.common import *
from t3toolbox.backend.jets import _lowest_precision_dtype, _read_block_weight
''', 'imports')
t = sub(t, '''    'frame_stack_shape',
    'computed_names',
''', '''    'frame_stack_shape',
    'frame_padded_width',
    'computed_names',
''', '__all__')

# --- _read_K: the uniform layout's supercores whole (E13)
t = sub(t, '''    name0, cores0, core_ndim0 = operands[0]
    shape0 = _core_shapes(cores0, uniform)[0][1]
''', '''    name0, cores0, core_ndim0 = operands[0]
    if uniform:                                         # each supercore whole: (d,) + K + C + the core's axes
        shape0 = tuple(np.shape(cores0))
        K = tuple(shape0[1:max(len(shape0) - core_ndim0 - len(C), 1)])
        for name, cores, core_ndim in operands:
            shape = tuple(np.shape(cores))
            if len(shape) != 1 + len(K) + len(C) + core_ndim or shape[1:1 + len(K) + len(C)] != K + C:
                raise ValueError('sampling_variables: the directions must share one stack of directions K and the '
                                 "frame's stack C: %s has shape %s, where %s gives K = %s and the frame C = %s, so "
                                 '(d,) + K + C + (the %d axes of the core) is expected'
                                 % (name, shape, name0, K, C, core_ndim))
        return K
    shape0 = _core_shapes(cores0, uniform)[0][1]
''', '_read_K: uniform, E13')

# --- _check_stacks: E11, E12 on whole supercores; the docstring's checkers of the data
t = sub(t, '''    operand. ``y`` and the two weights are checked by ``_check_y``, ``_check_full_weight`` and ``_check_block_weight``
    (where they allow a size of 1, it is meant), the members of a ragged index on entry
''', '''    operand. ``y`` and the two weights are checked by ``_check_data_space`` (``packing``'s rule core) and
    ``jets._read_block_weight`` (where they allow a size of 1, it is meant), the members of a ragged index on entry
''', '_check_stacks: docstring')
t = sub(t, '''    for name, cores, ndim in operands:
        for i, shape in _core_shapes(cores, uniform):
            if len(shape) != len(C) + ndim or shape[:len(C)] != C:
''', '''    for name, cores, ndim in operands:
        if uniform:                                     # each supercore whole: (d,) + C + the core's axes
            shape = tuple(np.shape(cores))
            if len(shape) != 1 + len(C) + ndim or shape[0] != setting.d or shape[1:1 + len(C)] != C:
                raise ValueError("sampling_variables: every supercore must have the frame's d and its stack C, read "
                                 'off D: %s has shape %s, where d = %d and C = %s, so (d,) + C + (the %d axes of the '
                                 'core) is expected' % (name, shape, setting.d, C, ndim))
            continue
        for i, shape in _core_shapes(cores, uniform):
            if len(shape) != len(C) + ndim or shape[:len(C)] != C:
''', '_check_stacks: E11')
t = sub(t, '''    for name, cores in directions:
        if len(cores) != setting.d:
''', '''    for name, cores in directions:
        if uniform:                                     # each supercore whole, its core axes the padded sizes
            shape, expected = tuple(np.shape(cores)), trailing[name](0)
            if not shape or shape[0] != setting.d or shape[len(shape) - len(expected):] != expected:
                raise ValueError("sampling_variables: every direction must have the frame's d and its core sizes: %s "
                                 'has shape %s, where d = %d and the stores give the core axes %s'
                                 % (name, shape, setting.d, expected))
            continue
        if len(cores) != setting.d:
''', '_check_stacks: E12')

# --- D5: the data's rule stated once
start = t.index('def _data_space_arrays(')
end = t.index('def _entry(name: str, kind: str)')
t = t[:start] + '''def _check_data_space(
        setting:   _Setting,
        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight, as given
        size_one:  typ.Tuple[str, ...],     # ('C',) for y, ('W', 'C') for the full weight
        what:      str,                     # 'the data y' or 'the full weight', for the messages
) -> None:
    \'\'\'``y`` or the full weight against ``z``'s shape by the rule core of :py:mod:`~t3toolbox.backend.packing`
    (``packing._check_against_z``, the one statement of the rule, the checkers' and the oracle's too), the shapes read
    off the setting: a probe object mode by mode against ``N_i`` on a ragged frame and whole against
    ``(d,) + F + W + C + (N,)`` on a uniform one; an apply or entries object whole. Structural, static.\'\'\'
    kind, F, W, C = setting.kind, setting.box, setting.W, setting.C
    if kind == 'probe' and setting.masks is None:
        expected, first = tuple(F + W + C + (n,) for n in setting.sizes['N']), len(F)
    elif kind == 'probe':
        expected, first = (setting.d,) + F + W + C + (setting.sizes['N'][0],), 1 + len(F)
    else:
        expected, first = F + W + C, len(F)
    start = first if 'W' in size_one else first + len(W)
    packing._check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what,
                             '(F = %s, W = %s, C = %s)' % (F, W, C))


''' + t[end:]

# --- _check_form: E6, E7; _check_held's docstring
t = sub(t, '''    \'\'\'``value`` has the form of ``expected``: one array of the shape ``expected`` (a tuple of ints), or a
    sequence of the length of ``expected`` (a tuple of such), entry by entry. A held indexed variable on a ragged
    frame (``expected`` a tuple) given as one array is a ``TypeError`` stating its count and what its tuple runs over
    (``per``: ``'site'``, ``'bond'``, or ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``); a per-mode variable,
    of the type of ``z``, is refused on entry in any form but a tuple or a list (:py:func:`sampling_variables`, beside
    ``y``), and never reaches here as one array. A wrong length or shape is a ``ValueError``.\'\'\'
    if all(isinstance(n, int) for n in expected):
        if isinstance(value, (tuple, list)) or tuple(np.shape(value)) != expected:
            raise ValueError('sampling_variables: the held %s has shape %s; expected %s'
                             % (where, type(value).__name__ if isinstance(value, (tuple, list)) else
                                tuple(np.shape(value)), expected))
        return
''', '''    \'\'\'``value`` has the form of ``expected``: one array of the shape ``expected`` (a tuple of ints), or a
    sequence of the length of ``expected`` (a tuple of such), entry by entry. Where one array is due, a tuple or a
    list is a ``TypeError``, and so is the frontend's ``PackedVectors`` (told its ``.array``, recognised by its type's
    name). A held indexed variable on a ragged frame (``expected`` a tuple) given as one array is a ``TypeError``
    stating its count and what its tuple runs over (``per``: ``'site'``, ``'bond'``, or ``'blocks'`` for the pair of
    ``g``, ``JtJp`` and ``Kp``); a per-mode variable, of the type of ``z``, is refused on entry in the other layout's
    form (:py:func:`sampling_variables`, beside ``y``). A wrong length or shape is a ``ValueError``.\'\'\'
    if all(isinstance(n, int) for n in expected):
        if isinstance(value, (tuple, list)):            # a container where one array is due
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a %s of length %d'
                            % (where, expected, type(value).__name__, len(value)))
        if type(value).__name__ == 'PackedVectors':     # the frontend's class, by its type's name
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a PackedVectors (%s)'
                            % (where, expected, 'its .array is the packed array' if per is not None else
                               'an apply or entries c has no mode axis: its .array is not one either'))
        if tuple(np.shape(value)) != expected:
            raise ValueError('sampling_variables: the held %s has shape %s; expected %s'
                             % (where, tuple(np.shape(value)), expected))
        return
''', '_check_form: E6, E7')
t = sub(t, '''    \'\'\'Every filled slot has the form and the shapes of the table. Structural: raises a ``ValueError`` (a ``TypeError``
    for an indexed variable given as one array on a ragged frame).\'\'\'
''', '''    \'\'\'Every filled slot has the form and the shapes of the table. Structural: raises a ``ValueError`` (a ``TypeError``
    for a wrong container).\'\'\'
''', '_check_held: docstring')

# --- _uniform_index: an array only
t = sub(t, '''    ``ValueError`` (a bool array would be read as 0 and 1; only the dtype is read, so this holds under ``jax.jit``).
    A sequence is read as one array first, so a sequence mixing bools with integers reads as integers and its bools
    as 0 and 1. As on the ragged layout,''', '''    ``ValueError`` (a bool array would be read as 0 and 1; only the dtype is read, so this holds under ``jax.jit``).
    A tuple or a list is refused before this (:py:func:`_require_uniform_engine_arguments`): one array has one
    dtype. As on the ragged layout,''', '_uniform_index: docstring')
t = sub(t, '''    dtype = np.dtype(index.dtype) if is_ndarray(index) else np.asarray(index).dtype     # the dtype only: under jit too
''', '''    dtype = np.dtype(index.dtype)                                                       # the dtype only: under jit too
''', '_uniform_index: an array')

# --- computed_names' types (prose §1)
t = sub(t, '''        order:             typ.Tuple[int, ...] = (),
        y:                 typ.Optional[typ.Any] = None,     # presence only
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # not read
        full_weight:       typ.Optional[typ.Any] = None,     # not read
        variations:        typ.Optional[typ.Tuple] = None,   # presence only
        core_directions:   typ.Optional[typ.Tuple] = None,   # presence only
        Vc:                typ.Optional[typ.Sequence[NDArray]] = None,   # presence only
''', '''        order:             typ.Tuple[int, ...] = (),
        y:                 typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # presence only
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # not read
        full_weight:       typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # not read
        variations:        typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # presence only
        core_directions:   typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # presence only
        Vc:                typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # presence only
''', 'computed_names: types')

# --- frame_padded_width (prose §3, in full) and frame_stack_shape's sentence
t = sub(t, '''    With :py:func:`frame_shape` it is what the data checkers of :py:mod:`~t3toolbox.backend.packing` need from a
    frame. The data and the full weight cannot give ``C``: shared by the stack, their ``C`` axes may be 1.
''', '''    With :py:func:`frame_shape` it is what the data checkers of :py:mod:`~t3toolbox.backend.packing` need from a
    frame, and with :py:func:`frame_padded_width` what the packers need of a uniform one. The data and the full weight
    cannot give ``C``: shared by the stack, their ``C`` axes may be 1.
''', 'frame_stack_shape: docstring')
t = sub(t, '''    layout, _ = frame_form(frame)
    if layout == 'uniform':
        return tuple(int(n) for n in np.shape(frame[0])[1:-2])
    return tuple(int(n) for n in np.shape(frame[0][0])[:-2])


''', '''    layout, _ = frame_form(frame)
    if layout == 'uniform':
        return tuple(int(n) for n in np.shape(frame[0])[1:-2])
    return tuple(int(n) for n in np.shape(frame[0][0])[:-2])


def frame_padded_width(
        frame:  typ.Tuple,                  # a uniform frame (D, U, L, R, shape, masks) or point (B, G, shape, masks)
) -> int:                                   # N, the padded width of the supercores' mode axis, >= max(shape)
    \'\'\'The padded width ``N`` of a uniform frame or point: the last axis of its Tucker supercore, to which every
    per-mode object of the uniform layout is packed (``N >= max(shape)``; a uniform tensor may be padded wider than its
    largest mode). With :py:func:`frame_shape` and :py:func:`frame_stack_shape` it is what a backend user needs to
    check and pack data for a frame: :py:func:`~t3toolbox.backend.packing.pack_vectors` ``(ww,
    N=frame_padded_width(frame))``. A ragged frame or point has no padded width (its per-mode objects are never
    packed): a ``TypeError``. Anything else raises as :py:func:`frame_form` does. A Python int, read from a static
    shape, so it runs under ``jax.jit``.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling_variables import frame_padded_width
    >>> Bsc, Gsc = np.ones((2, 2, 6)), np.ones((2, 2, 2, 2))        # supercores padded to N = 6
    >>> frame_padded_width((Bsc, Gsc, (4, 5), None)), frame_padded_width((Bsc, Gsc, Gsc, Gsc, (4, 5), None))
    (6, 6)
    >>> B, G = (np.ones((2, 4)), np.ones((2, 5))), (np.ones((1, 2, 2)), np.ones((2, 2, 1)))
    >>> frame_padded_width((B, G))                                  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: frame_padded_width: a ragged frame or point has no padded width ...
    \'\'\'
    layout, _ = frame_form(frame)
    if layout != 'uniform':
        raise TypeError('frame_padded_width: a ragged frame or point has no padded width (its per-mode objects are '
                        'tuples or lists of d arrays, never packed); got a ragged one (tuples of cores)')
    return int(np.shape(frame[0])[-1])


''', 'frame_padded_width')

# --- the uniform reader (E1 to E5, E8 to E10, E14), after the ragged one
t = sub(t, '''    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))


''', '''    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))


# The core axes of a direction, in the words of the refusal of a ragged one on a uniform frame.
_DIRECTION_CORES = {'V': '(nU,N)', 'H': '(rL,nD,rR)', 'D_dot': '(nD,N)', 'L_dot': '(rL,nD,rL)'}


def _require_uniform_engine_arguments(
        kind:             str,                  # 'probe' | 'apply' | 'entries'
        frame:            typ.Tuple,            # a uniform frame or point: its padded width N, for the fixes
        sample:           typ.Any,              # as given, to be refused if it is not one array
        order:            typ.Tuple[int, ...],  # read: the jet shape, m = len(order)
        y:                typ.Any = None,       # as given, or None
        full_weight:      typ.Any = None,       # as given, or None
        Vc:               typ.Any = None,       # as given, or None
        variations:       typ.Any = None,       # (V, H) as given, or None
        core_directions:  typ.Any = None,       # (D_dot, L_dot) as given, or None
        held:             typ.Optional[HeldVariables] = None,
) -> None:
    \'\'\'The arguments on a uniform frame, as the engine reads them on entry, before any shape is read: every per-mode
    argument one array (the sample; a probe ``y`` and full weight; a held variable of the type of ``z``) and every
    direction and ``Vc`` one supercore, else a ``TypeError`` naming the packer with the frame's padded width, or the
    converters for a direction (``packing._packed_refusal_end``: the frontend's ``PackedVectors`` is told its
    ``.array``); then the packed sample's rank, the mode axis, the jet axes and the edge at least (a ``ValueError``).
    Also called by :py:meth:`~t3toolbox.backend.fitting.LeastSquaresOracle.query` for the sums of the data it computes
    without the engine, with the sample alone, as :py:func:`_require_ragged_engine_sample` is on a ragged frame.\'\'\'
    N, m, end = frame_padded_width(frame), len(order), packing._packed_refusal_end
    if packing._form(sample) != 'packed':
        if kind == 'entries':
            raise TypeError('sampling_variables: on a uniform frame the entries index is one integer array, (d,)+W'
                            + end(sample, "pack numpy's multi-index with packing.pack_index(index)"))
        raise TypeError('sampling_variables: on a uniform frame the input jets are one packed array, (d,)+F_in+W+(N,)'
                        + end(sample, 'pack them once with packing.pack_vectors(ww, N=%d%s)'
                              % (N, ', len_P=%d' % m if order else '')))
    if kind == 'probe':
        for what, name, given in (('y', 'y', y), ('the full weight', 'full_weight', full_weight)):
            if given is not None and packing._form(given) != 'packed':
                raise TypeError('sampling_variables: on a uniform frame %s of the probe kind is one packed array, '
                                '(d,)+F+W+C+(N,)%s' % (what, end(given, 'pack it with packing.pack_vectors(%s, N=%d)'
                                                                   % (name, N))))
    for name in (() if held is None else held.keys()):     # a held variable of the type of z, likewise
        if _per(name, kind) == 'mode' and packing._form(held[name]) != 'packed':
            word = 'c' if name in ('Jp', 'r') else name     # what a transpose or a Hessian holds of its caller's c
            raise TypeError('sampling_variables: on a uniform frame the held %s is one packed array, '
                            '(d,)+F+W+[K]+C+(N,)%s'
                            % (name, end(held[name], 'pack it with packing.pack_vectors(%s, N=%d)' % (word, N))))
    for names, given, fix in ((('V', 'H'), variations, "a UT3Variations' .data[:2] is (V, H), and "
                               'ufv_conversions.t3variations_to_ut3variations converts ragged variations'),
                              (('D_dot', 'L_dot'), core_directions, "a uniform tensor's .data[:2] is (D_dot, L_dot), "
                               'and ut3_conversions.t3_to_ut3 converts a ragged one')):
        for name, supercore in zip(names, () if given is None else given):
            if packing._form(supercore) != 'packed':
                raise TypeError('sampling_variables: on a uniform frame the direction %s is one supercore, '
                                '(d,)+K+C+%s%s' % (name, _DIRECTION_CORES[name], end(supercore, fix)))
    if Vc is not None and packing._form(Vc) != 'packed':
        raise TypeError('sampling_variables: on a uniform frame Vc is one supercore, (d,)+C+(nU,N)' + end(Vc, None))
    if kind != 'entries' and np.ndim(sample) < 2 + m:
        raise ValueError('sampling_variables: the packed sample must have the mode axis, the %d jet axes of the jet '
                         'shape and the edge: it has shape %s, so (d,) + F_in + W + (N,) with at least %d axes is '
                         'expected' % (m, np.shape(sample), 2 + m))


''', 'the uniform reader')

# --- the engine's signature (prose §1)
t = sub(t, '''                                   typ.Sequence]],           #   (nested) list; on the uniform layout packed,
                               NDArray,                      #   (d,)+F_in+W+(N,) or (d,)+W
                           ],
        want:              typ.Sequence[str],                # variable names; the return is aligned with them

        order:             typ.Tuple[int, ...] = (),         # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:                 typ.Optional[typ.Any] = None,     # the data: Y*, z's shape, only its C axes may be 1:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # one per block, exact: probe (d,)+F;
                                                                             #   apply F; entries (); None = ones
        full_weight:       typ.Optional[typ.Any] = None,     # one per measured number: z's shape, its W and C axes 1 or
                                                             #   full, never K; None = ones
        variations:        typ.Optional[typ.Tuple] = None,   # X, (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))
        core_directions:   typ.Optional[typ.Tuple] = None,   # X, (D_dot, L_dot), the shapes of D, L with K+C
        Vc:                typ.Optional[typ.Sequence[NDArray]] = None,   # the frame's Tucker centers: len=d,
                                                                         #   elm_shape=C+(nUi,Ni)
        sum_over_samples:  bool = True,''', '''                                   typ.Sequence]],           #   (nested) list; on the uniform layout one array,
                               NDArray,                      #   (d,)+F_in+W+(N,) or (d,)+W
                           ],
        want:              typ.Sequence[str],                # variable names; the return is aligned with them

        order:             typ.Tuple[int, ...] = (),         # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:                 typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # the data: Y*, z's shape, only its C axes may be 1:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,), or uniform
                                                             #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # one per block, exact: probe (d,)+F;
                                                                             #   apply F; entries (); None = ones
        full_weight:       typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # one per measured number: y's form, z's shape, its W
                                                             #   and C axes 1 or full, never K; None = ones
        variations:        typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (V, H): len=d each, elm_shapes K+C+(nUi,Ni),
                                                             #   K+C+(rLi,nDi,rR(i+1)); uniform two supercores
        core_directions:   typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (D_dot, L_dot): the shapes of D, L with K+C
        Vc:                typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # the frame's Tucker centers: len=d, elm_shape=C+(nUi,Ni);
                                                             #   uniform one supercore
        sum_over_samples:  bool = True,''', 'the engine: signature')

# --- the engine's docstring (prose §3, four places)
t = sub(t, '''    members of an integer dtype (not bool) and one shape ``W`` (a ``ValueError``). The stacks are checked: every
''', '''    members of an integer dtype (not bool) and one shape ``W`` (a ``ValueError``). On a uniform frame every per-mode
    argument is one array and every direction and ``Vc`` one supercore (anything else: a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.pack_vectors` or :py:func:`~t3toolbox.backend.packing.pack_index` with the
    frame's padded width). The stacks are checked: every
''', 'the engine: docstring, the uniform form')
t = sub(t, '''    sample (the checkers of :py:mod:`~t3toolbox.backend.packing` do, on the ragged form), nor anything numerical:
''', '''    sample (the checkers of :py:mod:`~t3toolbox.backend.packing` do, on the ragged form; the rule of ``y`` and the
    full weight is theirs (``packing``'s rule core), stated once), nor anything numerical:
''', 'the engine: docstring, the rule stated once')
t = sub(t, '''        tuple or a list, never one array. On the uniform layout the input jets may come packed,
        ``(d,)+F_in+W+(N,)``, or ragged (the engine packs them), and the index packed, ``(d,)+W``, or ragged (read
        as one array here).
''', '''        tuple or a list, never one array. On the uniform layout one array, never a tuple or a list: the input jets
        packed, ``(d,)+F_in+W+(N,)`` (:py:func:`~t3toolbox.backend.packing.pack_vectors` with ``len_P=len(order)``),
        the index ``(d,)+W`` (:py:func:`~t3toolbox.backend.packing.pack_index`); its padding may hold anything.
''', 'the engine: docstring, sample')
t = sub(t, '''        Needed for ``r`` and what reads it. On the uniform layout probe data may come ragged (packed here) or packed,
        ``(d,)+F+W+C+(N,)``.
''', '''        Needed for ``r`` and what reads it. On the uniform layout probe data are one packed array,
        ``(d,)+F+W+C+(N,)``, its padding anything.
''', 'the engine: docstring, y')
t = sub(t, '''        engine places it against ``Jp``). For probe the forms of ``y`` (on the uniform layout ragged, packed here, or
        packed ``(d,)+F+W+C+(N,)``), the ``d`` arrays with one pattern of size-1 ``W`` and ``C`` axes. ``None`` is
''', '''        engine places it against ``Jp``). For probe the form of ``y`` (on the uniform layout one packed array
        ``(d,)+F+W+C+(N,)``, its padding anything), the ``d`` arrays with one pattern of size-1 ``W`` and ``C`` axes.
        ``None`` is
''', 'the engine: docstring, full_weight')
t = sub(t, '''        If ``order`` is not a tuple of integers, ``held`` is not a ``HeldVariables``, a block weight is a tuple or a
        list, an apply or entries ``y`` or full weight is a tuple or a list, or, on a ragged frame, a per-mode
        argument is one array.
''', '''        If ``order`` is not a tuple of integers, ``held`` is not a ``HeldVariables``, a block weight is a tuple or a
        list, an apply or entries ``y`` or full weight is a tuple or a list, a held variable whose form is one array is
        a sequence, or a per-mode argument (or, on a uniform frame, a direction or ``Vc``) is not in the form of the
        frame's layout: one array on a ragged frame, a tuple or a list on a uniform one.
''', 'the engine: docstring, Raises')

# --- the engine's body: the reader first; nothing packed; the rules stated once
t = sub(t, '''    elif kind == 'entries':                             # the index's length d: what the engine reads the sample by
        if np.ndim(sample) < 1 or np.shape(sample)[0] != d:
            raise ValueError('sampling_variables: the entries kind\\'s index has one row per mode, shape (d,) + W with '
                             'd = %d; got shape %s' % (d, np.shape(sample)))
    masks = None
    if uniform:                                         # the families; the sample packed (zero jet coefficients and
        masks = _families(frame)                        # zero mode padding), its index checked as on ragged
        shape = frame[-2]
        N = np.shape(frame[0])[-1]
        if kind == 'entries':
            sample = _uniform_index(sample, shape)
        else:
            sample = ut3_operations.pack_if_ragged(sample, N, len_P=len(order))
''', '''    else:                                               # the packed form only, refused before any shape is read
        _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, Vc, variations, core_directions,
                                          held)
        if kind == 'entries':                           # the index's length d: what the engine reads the sample by
            if np.ndim(sample) < 1 or np.shape(sample)[0] != d:
                raise ValueError('sampling_variables: the entries kind\\'s index has one row per mode, shape (d,) + W '
                                 'with d = %d; got shape %s' % (d, np.shape(sample)))
    masks = None
    if uniform:                                         # the families; the index checked as on ragged
        masks = _families(frame)
        if kind == 'entries':
            sample = _uniform_index(sample, frame[-2])
''', 'the engine: the uniform entry')
t = sub(t, '''    for checker, given in ((_check_y, y), (_check_full_weight, full_weight)):
        if given is not None:                           # as given: ragged against N_i, packed against N
            if not uniform:
                edges = setting.sizes['N']
            elif isinstance(given, (tuple, list)):
                edges = tuple(frame[-2])                # the real mode sizes
            else:
                edges = (np.shape(frame[0])[-1],) * setting.d
            checker(setting, given, edges)
    if block_weight is not None:
        _check_block_weight(setting, block_weight)
    if uniform and kind == 'probe':                     # y and the full weight packed, once checked (their modes agree)
        y = None if y is None else ut3_operations.pack_if_ragged(y, N)
        full_weight = None if full_weight is None else ut3_operations.pack_if_ragged(full_weight, N)
''', '''    for given, size_one, what in ((y, ('C',), 'the data y'), (full_weight, ('W', 'C'), 'the full weight')):
        if given is not None:                           # packing's rule core, its words, on both layouts
            _check_data_space(setting, given, size_one, what)
    _read_block_weight(block_weight, ((setting.d,) if kind == 'probe' else ()) + setting.box, kind, order,
                       'sampling_variables')
''', 'the engine: the rules stated once')
F[SV] = t
F.write()
