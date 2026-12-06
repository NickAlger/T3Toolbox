"""K6's measuring prototype: part R (the end state) on a scratch copy that has part A.

Usage: python -B proto_edit_R.py ROOT     (ROOT: a copy with part A applied, by proto_edit.py ROOT A)

Part R: the five kind-switched functions and the frontend's rescale_coordinates deleted with their private helpers;
the ragged-only refusals of K1's functions in the words of packing._ragged_refusal_end; a PackedVectors refused by
every public function of jets and data_preparation; check_coordinate_scales' TypeError for a wrong container;
t3_unscale_coordinates' container check of the scales; the geometry member aligned_padded_frame returning four
elements always and the optimizers calling it with timing, the signature inspection gone; the dead nested copies in
sampling_steps.py; the texts (module docstrings, the docstrings that name a deleted function, two page lines). The
tests, the examples and the pages' doctests are NOT converted here (part T's: partT_shim.py approximates them).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proto_edit import edit                                             # noqa: E402


def cut_def(root, path, start, end):
    """Delete from the line `start` (exactly once) up to, not including, the next occurrence of `end` after it."""
    full = os.path.join(root, path)
    text = open(full).read()
    assert text.count(start) == 1, (path, start)
    i = text.index(start)
    j = text.index(end, i + len(start))
    open(full, 'w').write(text[:i] + text[j:])


def jets(root):
    p = 't3toolbox/backend/jets.py'
    cut_def(root, p, 'def derivatives_to_taylor(\n', 'def taylor_to_derivatives(\n')
    cut_def(root, p, 'def taylor_to_derivatives(\n', 'def probe_derivatives_to_taylor(\n')
    cut_def(root, p, 'def _require_kind(kind: str) -> None:\n', 'def _lowest_precision_dtype(\n')
    cut_def(root, p, 'def _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:\n', 'def _factorials(\n')
    cut_def(root, p, 'def _scale_slots(\n', 'def _taylor_block_weight(\n')
    edit(root, p, [
        ("_KINDS = ('probe', 'apply', 'entries')\n\n\n", ''),
        ("    'derivatives_to_taylor',\n    'taylor_to_derivatives',\n", ''),
        # the module docstring: the kind is in the name of every function that depends on it
        ("""**The kind is in the name** of each function of the two weights whose computation, or the check of its arguments,
depends on it: the data metrics, the dual-jet converters and the preparation of derivative data are ``probe_*`` and
``apply_*`` functions (and :py:func:`entries_data_metric`); the other functions that depend on it take ``kind``
(below). A ``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe
values packed for the uniform layout) raises a ``TypeError`` naming
:py:func:`~t3toolbox.backend.packing.unpack_vectors`, except in :py:func:`probe_data_metric`, which also takes
one packed array, ``(d,) + F + ... + (N,)``, and returns that form. An ``apply_*`` function takes one array whose
leading axes are the jet axes. The entries kind has data and no jets: it has a metric and no converter.

**``kind`` says which type an object is of**, in every function that takes it; the object itself is never
looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`derivatives_to_taylor`,
:py:func:`taylor_to_derivatives`) go over the modes along the first axis of the object and return a tuple, one
array per mode. So a tuple, a list, and an array packed for the uniform layout, ``(d,) + F + W + ... + (N,)``,
are all taken mode by mode, and the packed array gives what ``tuple(packed)`` gives (``xnp.stack`` packs the
result again). For ``'apply'`` and ``'entries'`` the object is one array whose leading axes are the jet axes. An
object of the other type than ``kind`` says is not guarded against: a tuple given with ``kind='apply'`` is made
into one array, which fails where the modes differ in size and otherwise reads the mode axis as a jet axis. The
entries kind takes ``order = ()`` only (its sample, an integer index, cannot carry jets): any other jet shape
raises, and with ``()`` these functions return its data as they are.
""", """**The kind is in the name** of every function whose computation, or the check of its arguments, depends on it: the
data metrics, the dual-jet converters, the derivative converters and the preparation of derivative data are
``probe_*`` and ``apply_*`` functions (and :py:func:`entries_data_metric`); no function takes a ``kind``. A
``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe values
packed for the uniform layout) raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`,
and the frontend's ``PackedVectors`` is told its ``.unpack()``, except in :py:func:`probe_data_metric`, which also
takes one packed array, ``(d,) + F + ... + (N,)``, and returns that form. An ``apply_*`` function takes one array
whose leading axes are the jet axes; a tuple, a list or a ``PackedVectors`` (one array per mode: probe data) raises a
``TypeError`` naming its ``probe_*`` twin. The entries kind has data and no jets: it has a metric and no converter,
and its data are given to a fit as they are.
"""),
        ("""  converts them before fitting: :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
  :py:func:`derivative_block_weight_to_taylor`, and""",
         """  converts them before fitting: :py:func:`probe_derivatives_to_taylor`, :py:func:`apply_derivatives_to_taylor`,
  their reverses :py:func:`probe_taylor_to_derivatives`, :py:func:`apply_taylor_to_derivatives`,
  :py:func:`derivative_block_weight_to_taylor`, and"""),
        (""">>> print(jets.derivatives_to_taylor('apply', order, y_derivatives)[:, 0].tolist())""",
         """>>> print(jets.apply_derivatives_to_taylor(order, y_derivatives)[:, 0].tolist())"""),
        (""">>> y_back = jets.taylor_to_derivatives('apply', order, jets.derivatives_to_taylor('apply', order, y_derivatives))""",
         """>>> y_back = jets.apply_taylor_to_derivatives(order, jets.apply_derivatives_to_taylor(order, y_derivatives))"""),
        (""">>> in_derivatives = objective(block_derivatives, jets.taylor_to_derivatives('apply', order, z), y_derivatives)""",
         """>>> in_derivatives = objective(block_derivatives, jets.apply_taylor_to_derivatives(order, z), y_derivatives)"""),
        # _read_block_weight: a PackedVectors is a container of the wrong kind too
        ("""    if isinstance(block_weight, (tuple, list)):
        raise TypeError('%s: the block weight is one array of the block shape %s (a number for entries), the same on '""",
         """    if isinstance(block_weight, (tuple, list)) or _is_packed_vectors(block_weight):
        raise TypeError('%s: the block weight is one array of the block shape %s (a number for entries), the same on '"""),
        # _probe_pairs: the words of packing._ragged_refusal_end; a PackedVectors named in the metric's two forms
        ("""    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    unpack = ('a single array (packed for the uniform layout) is refused: unpack it with '
              'packing.unpack_vectors(packed, mode_sizes)')
    if isinstance(r, (tuple, list)):
        d = len(r)
        if d == 0:
            raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(r).__name__))
        for i, r_X in enumerate(r):
            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        _read_block_weight(block_weight, (d,) + F, 'probe', order, name)
        if full_weight is not None:
            if not isinstance(full_weight, (tuple, list)):
                raise TypeError('%s: the full weight is in the form of %s, a tuple or a list of d = %d arrays; %s'
                                % (name, what, d, unpack if ragged_only else 'pack both, or neither'))""",
         """    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    if ragged_only:                                         # the converters: the ragged form only
        _require_ragged(r, name, what)
    elif _is_packed_vectors(r):                             # the metric takes both forms: either way out
        raise TypeError('%s: %s is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
                        '(its .unpack() is the ragged form, its .array the packed one)' % (name, what))
    if isinstance(r, (tuple, list)):
        d = len(r)
        if d == 0:
            raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(r).__name__))
        for i, r_X in enumerate(r):
            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        _read_block_weight(block_weight, (d,) + F, 'probe', order, name)
        if full_weight is not None:
            if not isinstance(full_weight, (tuple, list)):
                raise TypeError('%s: the full weight is in the form of %s, a tuple or a list of d = %d arrays%s'
                                % (name, what, d, packing._ragged_refusal_end(full_weight)
                                   if ragged_only or _is_packed_vectors(full_weight) else '; pack both, or neither'))"""),
        ("""    if ragged_only:
        raise TypeError('%s: %s is one array per mode, a tuple or a list of d; %s' % (name, what, unpack))
    _read_jet_axes(r, F, 1, 1, name, what)
    _read_block_weight(block_weight, (int(np.shape(r)[0]),) + F, 'probe', order, name)
    if full_weight is not None:
        if isinstance(full_weight, (tuple, list)):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a %s (pack both, or '
                            'neither)' % (name, what, type(full_weight).__name__))""",
         """    _read_jet_axes(r, F, 1, 1, name, what)
    _read_block_weight(block_weight, (int(np.shape(r)[0]),) + F, 'probe', order, name)
    if full_weight is not None:
        if isinstance(full_weight, (tuple, list)):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a %s (pack both, or '
                            'neither)' % (name, what, type(full_weight).__name__))
        if _is_packed_vectors(full_weight):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '
                            '.array is the packed array)' % (name, what))"""),
        # _apply_pair: the one reader of an object with no mode axis
        ("""    for role, value in ((what, r), ('the full weight', full_weight)):
        if isinstance(value, (tuple, list)):
            raise TypeError('%s: %s of the %s kind is one array, never a tuple or a list; got a %s'
                            % (name, role, kind, type(value).__name__))
""", """    for role, value in ((what, r), ('the full weight', full_weight)):
        _require_one_array(value, kind, name, role)
"""),
        # _prepare_derivative_data: the readers and the array-level core
        ("""        if kind == 'probe':
            if not isinstance(value, (tuple, list)):
                raise TypeError('%s: %s is one array per mode, a tuple or a list of d; a single array (packed for the '
                                'uniform layout) is refused: unpack it with packing.unpack_vectors(packed, '
                                'mode_sizes)' % (name, what))
            if len(value) == 0:
                raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(value).__name__))
            for i, value_X in enumerate(value):
                _read_jet_axes(value_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        else:
            if isinstance(value, (tuple, list)):
                raise TypeError('%s: %s of the apply kind is one array, never a tuple or a list; got a %s'
                                % (name, what, type(value).__name__))
            _read_jet_axes(value, F, 0, 0, name, what)""",
         """        if kind == 'probe':
            _require_probe_data(value, F, name, what)
        else:
            _require_one_array(value, 'apply', name, what)
            _read_jet_axes(value, F, 0, 0, name, what)"""),
        ("""    y_taylor = _scale_slots(kind, y, order, True, xnp)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *_arrays(kind, y_taylor))""",
         """    taylor = lambda value: (tuple(_factorial_scaled(value_X, order, True, xnp) for value_X in value)
                            if kind == 'probe' else _factorial_scaled(value, order, True, xnp))
    y_taylor = taylor(y)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *(y_taylor if kind == 'probe' else [y_taylor]))"""),
        ("""    validation_taylor = None if validation is None else _scale_slots(kind, validation, order, True, xnp)""",
         """    validation_taylor = None if validation is None else taylor(validation)"""),
        # the docstrings that name a deleted function, or K1's old refusal words
        ("""    tensor are Taylor coefficients too; :py:func:`taylor_to_derivatives` converts them back.""",
         """    tensor are Taylor coefficients too; :py:func:`probe_taylor_to_derivatives` converts them back."""),
        ("""        block_weight = equalizing_weight(data_block_norms('probe', order, y_taylor))""",
         """        block_weight = equalizing_weight(probe_data_block_norms(order, y_taylor))"""),
        ("""    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`: prepare the data ragged, then
    pack. Each array leads with ``F`` exactly; nothing else of its shape is read. The block weight returned is a new
""", """    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors``
    is told its ``.unpack()``: prepare the data ragged, then pack. Each array leads with ``F`` exactly; nothing else
    of its shape is read. The block weight returned is a new
"""),
        ("""    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    derivatives_to_taylor
""", """    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    probe_derivatives_to_taylor
"""),
        ("""    conversion, on the Taylor data, for instance ``equalizing_weight(data_block_norms('probe', order, y))``, a block""",
         """    conversion, on the Taylor data, for instance ``equalizing_weight(probe_data_block_norms(order, y))``, a block"""),
        ("""    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`: the converters work on the ragged form, and packing
    comes last. **The weights** are :py:func:`probe_data_metric`'s and are checked as it checks them: the block
""", """    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: the converters work on the ragged form, and packing comes last. **The weights** are
    :py:func:`probe_data_metric`'s and are checked as it checks them: the block
"""),
        # affine_jet: a PackedVectors, in either place, named
        ("""    m = len(directions)
    if m == 0:
        return ww if is_ndarray(ww) else tuple(ww)""",
         """    for j, value in enumerate((ww,) + directions):
        if _is_packed_vectors(value):
            raise TypeError('affine_jet: %s is a tuple or a list of d arrays (ragged) or one packed array; got a '
                            'PackedVectors (its .unpack() is the ragged form, its .array the packed one)'
                            % ('ww' if j == 0 else 'direction %d' % (j - 1)))
    m = len(directions)
    if m == 0:
        return ww if is_ndarray(ww) else tuple(ww)"""),
    ])
    # The dual-jet docstrings of K1 that name only unpack_vectors (probe_dual_jet_to_jet's) gain the frontend's fix;
    # derivative_block_weight_to_taylor's own reader refuses a PackedVectors as it refuses a tuple:
    edit(root, p, [
        ("""    if block_weight is None or isinstance(block_weight, (tuple, list)):
        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative '""",
         """    if block_weight is None or isinstance(block_weight, (tuple, list)) or _is_packed_vectors(block_weight):
        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative '"""),
        ("""    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`
    (on a packed array the padding of a full weight would divide by zero).""",
         """    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`
    (the frontend's ``PackedVectors`` its ``.unpack()``; on a packed array the padding of a full weight would divide
    by zero)."""),
    ])


PREP_MODULE_OLD = None   # read from the tree


def preparation(root):
    p = 't3toolbox/backend/data_preparation.py'
    cut_def(root, p, 'def data_block_norms(\n', 'def probe_data_block_norms(\n')
    cut_def(root, p, 'def rescale_direction(\n', 'def _read_lengths(\n')
    cut_def(root, p, 'def rescale_coordinates(\n', 'def probe_rescale_coordinates(\n')
    edit(root, p, [
        ('from t3toolbox.backend.jets import _kind_and_order, _lowest_precision_dtype, _require_kind\n'
         'from t3toolbox.backend.jets import _read_jet_axes, _require_one_array, _require_probe_data, _require_ragged\n'
         'from t3toolbox.backend.jets import _require_same_count\n',
         'from t3toolbox.backend.jets import _lowest_precision_dtype, _read_jet_axes, _require_one_array\n'
         'from t3toolbox.backend.jets import _require_probe_data, _require_ragged, _require_same_count\n'),
        ("    'data_block_norms',\n", ''),
        ("    'rescale_direction',\n", ''),
        ("    'rescale_coordinates',\n", ''),
        # the module docstring
        ("""A fit takes the data as they are given and, with no weight, weighs every Taylor coefficient residual by one.
Badly scaled data make a badly conditioned fit. The functions here are what a user calls **before** fitting, when
the batch is made; no fitting function has a keyword for any of them. They are pure, and work on the ragged form
of a sample and its data (for the probe kind a tuple or a list, one array per mode; not arrays packed for the
uniform layout). Each chooses numpy or jax once, over all the arrays it is given: if any is a jax array, every
array it computes is. The jet shape ``order = (n_1, ..., n_m)`` is a tuple (an integer raises), the samples are
""", """A fit takes the data as they are given and, with no weight, weighs every Taylor coefficient residual by one.
Badly scaled data make a badly conditioned fit. The functions here are what a user calls **before** fitting, when
the batch is made; no fitting function has a keyword for any of them. The kind is in the name of each that depends
on it (``probe_*``, ``apply_*``, ``entries_*``). They are pure, and work on the ragged form of a sample and its data:
a sample, the probe kind's data and the coordinate scales are tuples or lists, one array per mode, and a single
array (packed for the uniform layout) raises a ``TypeError`` naming
:py:func:`~t3toolbox.backend.packing.unpack_vectors` (the frontend's ``PackedVectors`` its ``.unpack()``): prepare
the data ragged, then pack them once. The apply and entries kinds' data are one array. Each function chooses numpy
or jax once, over all the arrays it is given: if any is a jax array, every array it computes is. The jet shape
``order = (n_1, ..., n_m)`` is a tuple (an integer raises), the samples are
"""),
        ("""- **Rescale the coordinates** (:py:func:`rescale_coordinates`). Coordinate ``j`` of mode ``i`` of every input""",
         """- **Rescale the coordinates** (:py:func:`probe_rescale_coordinates`, :py:func:`apply_rescale_coordinates`).
  Coordinate ``j`` of mode ``i`` of every input"""),
        ("""- **Rescale the direction** (:py:func:`rescale_direction`). A new jet variable ``s_j = length_j s'_j``: slot ``k`` of""",
         """- **Rescale the direction** (:py:func:`probe_rescale_direction`, :py:func:`apply_rescale_direction`). A new jet
  variable ``s_j = length_j s'_j``: slot ``k`` of"""),
        ("""- **Equalize** (:py:func:`data_block_norms`, then :py:func:`equalizing_weight`). The norm of each block of the""",
         """- **Equalize** (:py:func:`probe_data_block_norms`, :py:func:`apply_data_block_norms` or
  :py:func:`entries_data_block_norms`, then :py:func:`equalizing_weight`). The norm of each block of the"""),
        (""">>> norms = prep.data_block_norms('probe', order, y)""", """>>> norms = prep.probe_data_block_norms(order, y)"""),
        (""">>> line2, y2 = prep.rescale_direction('probe', order, line, y, 100.0)""",
         """>>> line2, y2 = prep.probe_rescale_direction(order, line, y, 100.0)"""),
        (""">>> weight = prep.equalizing_weight(prep.data_block_norms('probe', order, y2))""",
         """>>> weight = prep.equalizing_weight(prep.probe_data_block_norms(order, y2))"""),
        (""">>> print(bool(np.allclose(weight * prep.data_block_norms('probe', order, y2), 1.0)))""",
         """>>> print(bool(np.allclose(weight * prep.probe_data_block_norms(order, y2), 1.0)))"""),
        (""">>> line3, y3 = prep.rescale_coordinates('probe', order, line2, y2, scales)""",
         """>>> line3, y3 = prep.probe_rescale_coordinates(order, line2, y2, scales)"""),
        # equalizing_weight's references
        ("""        block_norms:  NDArray,             # ℝ per block, from data_block_norms: probe (d,)+F; apply F; entries ()""",
         """        block_norms:  NDArray,             # ℝ per block, from a <kind>_data_block_norms: probe (d,)+F; apply F;
                                           #   entries ()"""),
        ("""        The block norms, from :py:func:`data_block_norms`.""",
         """        The block norms, from :py:func:`probe_data_block_norms`, :py:func:`apply_data_block_norms` or
        :py:func:`entries_data_block_norms`."""),
        ("""    See Also
    --------
    data_block_norms

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> norms = np.array([5.0, 0.5, 0.0])""", """    See Also
    --------
    probe_data_block_norms
    apply_data_block_norms
    entries_data_block_norms

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> norms = np.array([5.0, 0.5, 0.0])"""),
        # t3_unscale_coordinates: the name, and the scales' container
        ("""        scales:  typ.Sequence[NDArray],         # len=d, elm_shape=(Ni,): as given to rescale_coordinates""",
         """        scales:  typ.Sequence[NDArray],         # len=d, elm_shape=(Ni,): as given to <kind>_rescale_coordinates"""),
        ("""    The inverse of :py:func:`rescale_coordinates` on the fitted tensor. If ``x'`` was fitted to a sample whose""",
         """    The inverse of :py:func:`probe_rescale_coordinates` (or :py:func:`apply_rescale_coordinates`) on the fitted
    tensor. If ``x'`` was fitted to a sample whose"""),
        ("""    **``scales`` is not checked here.** A list that is too short silently drops the Tucker cores it does not
    cover, and a scale of length 1 is broadcast over its mode. :py:func:`check_coordinate_scales` checks the
    form (the ``unscale_coordinates`` method of the tensor calls it).""",
         """    **``scales`` is checked here for its container and its count only**: a tuple or a list, one array per mode (a
    single array, scales packed for the uniform layout, raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, the frontend's ``PackedVectors`` its ``.unpack()``; another
    count than the Tucker cores', a ``ValueError``). Its widths are not: a scale of length 1 is broadcast over its mode.
    :py:func:`check_coordinate_scales` checks them (the ``unscale_coordinates`` method of the tensor calls it). ``x``
    is the ragged layer's: a uniform tensor's ``.data`` raises a ``TypeError`` naming
    :py:func:`ut3_unscale_coordinates`."""),
        ("""        The scales that were given to :py:func:`rescale_coordinates`: ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    tuple
        ``(tucker_cores, tt_cores)``: the same tensor as a function of the original coordinates.

    See Also
    --------
    check_coordinate_scales
    rescale_coordinates
    ut3_unscale_coordinates""", """        The scales that were given to :py:func:`probe_rescale_coordinates` or :py:func:`apply_rescale_coordinates`:
        ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    tuple
        ``(tucker_cores, tt_cores)``: the same tensor as a function of the original coordinates.

    Raises
    ------
    TypeError
        If ``x`` is a uniform tensor's ``.data``, or ``scales`` is not a tuple or a list.
    ValueError
        If ``scales`` has no mode, or another count than the Tucker cores.

    See Also
    --------
    check_coordinate_scales
    probe_rescale_coordinates
    apply_rescale_coordinates
    ut3_unscale_coordinates"""),
        ("""    tucker_cores, tt_cores = x
    xnp, _, _ = get_backend(False, tree_contains_jax((tucker_cores, scales)))   # once, over the arrays that meet""",
         """    if packing._form(x[0]) != 'ragged':                 # the layer, in the words of ut3_unscale_coordinates' mirror
        raise TypeError("t3_unscale_coordinates is the ragged layer's function: x is a TuckerTensorTrain's .data "
                        '(tuples of cores); got a uniform one (supercores); for a uniform tensor call '
                        'ut3_unscale_coordinates')
    _require_ragged(scales, 't3_unscale_coordinates', 'scales')
    tucker_cores, tt_cores = x
    _require_same_count('t3_unscale_coordinates', (('x[0] (the Tucker cores)', tucker_cores), ('scales', scales)))
    xnp, _, _ = get_backend(False, tree_contains_jax((tucker_cores, scales)))   # once, over the arrays that meet"""),
        # ut3_unscale_coordinates' references
        ("""    the scales of its mode, at all modes at once. ``scales`` is the ragged sequence that was given to
    :py:func:`rescale_coordinates`, packed: one array ``(d, N)`` (:py:func:`~t3toolbox.backend.packing.pack_vectors`
    ``(scales, N)``, ``N`` the supercore's width).""",
         """    the scales of its mode, at all modes at once. ``scales`` is the ragged sequence that was given to
    :py:func:`probe_rescale_coordinates` or :py:func:`apply_rescale_coordinates`, packed: one array ``(d, N)``
    (:py:func:`~t3toolbox.backend.packing.pack_vectors` ``(scales, N)``, ``N`` the supercore's width)."""),
        ("""    check_coordinate_scales
    t3_unscale_coordinates
    rescale_coordinates

    Examples""", """    check_coordinate_scales
    t3_unscale_coordinates
    probe_rescale_coordinates

    Examples"""),
        # check_coordinate_scales: the rule of exception types
        ("""    \"\"\"Check the form of coordinate scales against the mode sizes; raise a ``ValueError`` if wrong.

    Good ``scales`` are a tuple or a list with one array per mode, the ``i``-th of shape ``(N_i,)``: one scale
    per coordinate. This is the ragged form :py:func:`rescale_coordinates` and :py:func:`t3_unscale_coordinates`
    take (and, packed, :py:func:`ut3_unscale_coordinates`).
    Refused: a wrong count of arrays, an array of the wrong length for
    its mode, an array that is not a vector (a number per mode, or a 2-dimensional array), and anything that is
    not a tuple or a list (scales packed to one array ``(d, N)`` included: check before packing).

    This is a checker, not a guarantee: those three functions do not call it. What they do with wrong
    ``scales``, silently: a list that is too short drops the modes it does not cover (the result has fewer
    modes); a scale of length 1, or a number, is broadcast over all the coordinates of its mode. The
    ``unscale_coordinates`` methods of the two tensor classes call this checker.""",
         """    \"\"\"Check the form of coordinate scales against the mode sizes; raise if wrong.

    Good ``scales`` are a tuple or a list with one array per mode, the ``i``-th of shape ``(N_i,)``: one scale
    per coordinate. This is the ragged form :py:func:`probe_rescale_coordinates`,
    :py:func:`apply_rescale_coordinates` and :py:func:`t3_unscale_coordinates` take (and, packed,
    :py:func:`ut3_unscale_coordinates`). Refused with a ``TypeError``: anything that is not a tuple or a list (scales
    packed to one array ``(d, N)`` included: check before packing, and the message names
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, or the frontend's ``PackedVectors``' ``.unpack()``), and a
    member that is a tuple or a list. Refused with a ``ValueError``: a wrong count of arrays, an array of the wrong
    length for its mode, an array that is not a vector (a number per mode, or a 2-dimensional array).

    This is a checker, not a guarantee: those functions read the container and the count only. What they do with
    wrong widths, silently: a scale of length 1, or a number, is broadcast over all the coordinates of its mode. The
    ``unscale_coordinates`` methods of the two tensor classes and the frontend's two ``rescale_coordinates``
    functions call this checker."""),
        ("""    Only the form is checked, never a value (shapes are static, so the check also runs under ``jax.jit``).
    A scale should be positive. A zero scale is not refused: :py:func:`rescale_coordinates` then zeroes that""",
         """    Only the form is checked, never a value (shapes are static, so the check also runs under ``jax.jit``).
    A scale should be positive. A zero scale is not refused: the rescaling then zeroes that"""),
        ("""    Raises
    ------
    ValueError
        Naming what is wrong.

    See Also
    --------
    rescale_coordinates
    t3_unscale_coordinates
    ut3_unscale_coordinates""", """    Raises
    ------
    TypeError
        If ``scales``, or a member of it, is not of its container: naming what is wrong.
    ValueError
        If the count, a length or a rank is wrong: naming what is wrong.

    See Also
    --------
    probe_rescale_coordinates
    apply_rescale_coordinates
    t3_unscale_coordinates
    ut3_unscale_coordinates"""),
        ("""    ValueError: scales must be a tuple or a list with one array per mode (len=d=3, elm_shape=(Ni,)); got length 2
    \"\"\"
    d = len(shape)
    if not isinstance(scales, (tuple, list)):
        raise ValueError('scales must be a tuple or a list with one array per mode (len=d=%d, elm_shape=(Ni,)); '
                         'got a %s' % (d, type(scales).__name__))""",
         """    ValueError: scales must be a tuple or a list with one array per mode (len=d=3, elm_shape=(Ni,)); got length 2

    Scales packed for the uniform layout are checked ragged, before packing:

    >>> import t3toolbox.backend.packing as packing
    >>> prep.check_coordinate_scales(packing.pack_vectors(scales), shape)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: scales must be a tuple or a list with one array per mode (len=d=3, elm_shape=(Ni,)); for one packed ...
    \"\"\"
    d = len(shape)
    if not isinstance(scales, (tuple, list)):
        raise TypeError('scales must be a tuple or a list with one array per mode (len=d=%d, elm_shape=(Ni,))%s'
                        % (d, packing._ragged_refusal_end(scales)))"""),
        ("""    for i, (scale, N) in enumerate(zip(scales, shape)):
        if isinstance(scale, (tuple, list)) or tuple(np.shape(scale)) != (N,):
            got = 'a %s' % type(scale).__name__ if isinstance(scale, (tuple, list)) else 'shape %s' % (tuple(np.shape(scale)),)
            raise ValueError('scales[%d] has %s; expected (N_%d,) = (%d,): one scale per coordinate of mode %d'
                             % (i, got, i, N, i))""",
         """    for i, (scale, N) in enumerate(zip(scales, shape)):
        if isinstance(scale, (tuple, list)) or _is_packed_vectors(scale):
            raise TypeError('scales[%d] is one array of shape (N_%d,) = (%d,); got a %s'
                            % (i, i, N, type(scale).__name__))
        if tuple(np.shape(scale)) != (N,):
            raise ValueError('scales[%d] has shape %s; expected (N_%d,) = (%d,): one scale per coordinate of mode %d'
                             % (i, tuple(np.shape(scale)), i, N, i))"""),
        ('from t3toolbox.backend.jets import _require_probe_data, _require_ragged, _require_same_count\n',
         'from t3toolbox.backend.jets import _is_packed_vectors, _require_probe_data, _require_ragged\n'
         'from t3toolbox.backend.jets import _require_same_count\n'),
    ])
    # the module docstring's example lines are 'prep.rescale_*' and 'prep.data_block_norms' as edited above


def fitting(root):
    p = 't3toolbox/fitting.py'
    cut_def(root, p, 'def rescale_coordinates(\n', 'def probe_rescale_coordinates(\n')
    edit(root, p, [
        ('    derivatives_to_taylor,\n    taylor_to_derivatives,\n    probe_derivatives_to_taylor,\n',
         '    probe_derivatives_to_taylor,\n'),
        ('    data_block_norms,\n    probe_data_block_norms,\n', '    probe_data_block_norms,\n'),
        ('    equalizing_weight,\n    rescale_direction,\n    probe_rescale_direction,\n',
         '    equalizing_weight,\n    probe_rescale_direction,\n'),
        ("           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',\n"
         "           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',\n"
         "           'apply_taylor_to_derivatives',\n",
         "           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',\n"
         "           'apply_taylor_to_derivatives', 'derivative_block_weight_to_taylor',\n"),
        ("           # preparing the data of a fit (the backend functions, and this module's own rescale_coordinates)\n"
         "           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',\n"
         "           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',\n"
         "           'probe_rescale_direction', 'apply_rescale_direction',\n"
         "           'probe_rescale_coordinates', 'apply_rescale_coordinates',\n",
         "           # preparing the data of a fit (the backend functions, and this module's own two rescale_coordinates)\n"
         "           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms', 'equalizing_weight',\n"
         "           'probe_rescale_direction', 'apply_rescale_direction',\n"
         "           'probe_rescale_coordinates', 'apply_rescale_coordinates',\n"),
        ("""  * derivative data to the library's Taylor coefficients: :py:func:`derivatives_to_taylor`,
    :py:func:`taylor_to_derivatives`, :py:func:`derivative_block_weight_to_taylor`, and
    :py:func:`prepare_probe_derivative_data` / :py:func:`prepare_apply_derivative_data`, which do the data, the
    validation data and the block weight in one call (:py:mod:`t3toolbox.backend.jets`);
  * badly scaled data: :py:func:`data_block_norms`, :py:func:`equalizing_weight`, :py:func:`rescale_direction`
    and :py:func:`t3_unscale_coordinates` (:py:mod:`t3toolbox.backend.data_preparation`), and this module's own
    :py:func:`rescale_coordinates`, which checks the form of the scales (one per coordinate) and then calls the
    backend function of the same name, which does not; a tensor fitted in rescaled coordinates also has the
    method ``x.unscale_coordinates(scales)``, which makes the same check;""",
         """  * derivative data to the library's Taylor coefficients: :py:func:`probe_derivatives_to_taylor`,
    :py:func:`apply_derivatives_to_taylor`, their reverses :py:func:`probe_taylor_to_derivatives` and
    :py:func:`apply_taylor_to_derivatives`, :py:func:`derivative_block_weight_to_taylor`, and
    :py:func:`prepare_probe_derivative_data` / :py:func:`prepare_apply_derivative_data`, which do the data, the
    validation data and the block weight in one call (:py:mod:`t3toolbox.backend.jets`);
  * badly scaled data: :py:func:`probe_data_block_norms`, :py:func:`apply_data_block_norms`,
    :py:func:`entries_data_block_norms`, :py:func:`equalizing_weight`, :py:func:`probe_rescale_direction`,
    :py:func:`apply_rescale_direction` and :py:func:`t3_unscale_coordinates`
    (:py:mod:`t3toolbox.backend.data_preparation`), and this module's own :py:func:`probe_rescale_coordinates` and
    :py:func:`apply_rescale_coordinates`, which check the form of the scales (one per coordinate) and then call the
    backend function of the same name, which does not; a tensor fitted in rescaled coordinates also has the
    method ``x.unscale_coordinates(scales)``, which makes the same check;
  * the kind is in each name; the functions take the ragged form, and refuse a ``PackedVectors``, naming its
    ``.unpack()``: prepare the data ragged, then pack the batch once;"""),
    ])


def tensors(root):
    edit(root, 't3toolbox/tucker_tensor_train.py', [
        ("""            scales:  Sequence[NDArray],     # len=d, elm_shape=(Ni,): as given to rescale_coordinates""",
         """            scales:  Sequence[NDArray],     # len=d, elm_shape=(Ni,): as given to <kind>_rescale_coordinates"""),
        ("""        The inverse of :py:func:`t3toolbox.fitting.rescale_coordinates` on the fitted tensor. If the sample""",
         """        The inverse of :py:func:`t3toolbox.fitting.probe_rescale_coordinates` (or
        :py:func:`t3toolbox.fitting.apply_rescale_coordinates`) on the fitted tensor. If the sample"""),
        ("""            The scales that were given to ``rescale_coordinates``: one per coordinate, ``len=d``,""",
         """            The scales that were given to ``<kind>_rescale_coordinates``: one per coordinate, ``len=d``,"""),
        ("""        Raises
        ------
        ValueError
            If ``scales`` is not one vector of length ``Ni`` per mode (checked, always, by
            :py:func:`t3toolbox.backend.data_preparation.check_coordinate_scales`).""",
         """        Raises
        ------
        TypeError
            If ``scales`` is not a tuple or a list (a ``PackedVectors``: its ``.unpack()``; checked, always, by
            :py:func:`t3toolbox.backend.data_preparation.check_coordinate_scales`).
        ValueError
            If ``scales`` is not one vector of length ``Ni`` per mode (the same checker)."""),
        (""">>> ww_rescaled, y_rescaled = fitting.rescale_coordinates('apply', (), ww, y, scales)""",
         """>>> ww_rescaled, y_rescaled = fitting.apply_rescale_coordinates((), ww, y, scales)"""),
    ])
    edit(root, 't3toolbox/uniform_tucker_tensor_train.py', [
        ("""            scales:  'PackedVectors',       # (d, N), mode_sizes = self.shape: as given to rescale_coordinates, packed""",
         """            scales:  'PackedVectors',       # (d, N), mode_sizes = self.shape: as given to the rescaling, packed"""),
        ("""        sample of a fit had coordinate ``j`` of mode ``i`` multiplied by ``scales[i][j]``
        (:py:func:`t3toolbox.fitting.rescale_coordinates`), this returns the fitted tensor in the original coordinates.""",
         """        sample of a fit had coordinate ``j`` of mode ``i`` multiplied by ``scales[i][j]``
        (:py:func:`t3toolbox.fitting.probe_rescale_coordinates` or
        :py:func:`t3toolbox.fitting.apply_rescale_coordinates`), this returns the fitted tensor in the original
        coordinates."""),
    ])


def geometry(root):
    p = 't3toolbox/backend/geometry.py'
    edit(root, p, [
        ("""            use_jit:             bool  = False,             # passed to the loop
            timing:              bool  = False,             # True: a third element, the seconds per pass
    ) -> typ.Union[
        typ.Tuple[
            typ.Tuple,                 # the aligned frame of x0
            typ.Tuple,                 # its centers (Vc, Hc): the old point's, zero-padded (zeros from the zero tensor)
            typ.Tuple[NDArray, ...],   # movements, one per pass, each shape=C
        ],
        typ.Tuple[typ.Tuple, typ.Tuple, typ.Tuple[NDArray, ...], typ.Tuple[float, ...]],   # timing=True: the three, then the seconds per pass
    ]:""", """            use_jit:             bool  = False,             # passed to the loop
            timing:              bool  = False,             # True: the fourth element is the seconds per pass
    ) -> typ.Tuple[
        typ.Tuple,                              # the aligned frame of x0
        typ.Tuple,                              # its centers (Vc, Hc): the old point's, zero-padded (zeros from the
                                                #   zero tensor)
        typ.Tuple[NDArray, ...],                # movements, one per pass, each shape=C
        typ.Optional[typ.Tuple[float, ...]],    # the seconds per pass (() when no pass runs); None unless timing
    ]:"""),
        ("""        ``timing=True`` adds the seconds per pass (``()`` when no pass runs), each from a synchronized start to a
        synchronized end; the frame, centers and movements are those of ``timing=False``, bitwise.\"\"\"
        tucker = tuple(int(B.shape[-2]) for B in x0[0])""",
         """        Four elements always: the fourth is ``None`` unless ``timing=True``, which gives the seconds per pass (``()``
        when no pass runs), each from a synchronized start to a synchronized end; the frame, centers and movements are
        those of ``timing=False``, bitwise.\"\"\"
        tucker = tuple(int(B.shape[-2]) for B in x0[0])"""),
        ("""        centers = padded_frames._fv_padded_centers(old_centers, frame)
        return (frame, centers, movements, seconds) if timing else (frame, centers, movements)""",
         """        centers = padded_frames._fv_padded_centers(old_centers, frame)
        return frame, centers, movements, seconds"""),
        ("""            use_jit:             bool  = False,             # passed to the loop (the whole-loop jit)
            timing:              bool  = False,             # True: a third element, the seconds per pass (None under use_jit)
    ) -> typ.Union[
        typ.Tuple[
            typ.Tuple,   # the aligned frame of x0 at the widths of self.var_masks, prefix masks
            typ.Tuple,   # its centers (Vc_sc, Hc_sc): the old point's, zero-padded (zeros from the zero tensor)
            NDArray,     # movements, (max_passes,)+C, NaN after the last pass
        ],
        typ.Tuple[typ.Tuple, typ.Tuple, NDArray, typ.Optional[typ.Tuple[float, ...]]],   # timing=True: the three, then the seconds per pass
    ]:""", """            use_jit:             bool  = False,             # passed to the loop (the whole-loop jit)
            timing:              bool  = False,             # True: the fourth element is the seconds per pass
    ) -> typ.Tuple[
        typ.Tuple,                              # the aligned frame of x0 at the widths of self.var_masks, prefix masks
        typ.Tuple,                              # its centers (Vc_sc, Hc_sc): the old point's, zero-padded (zeros from
                                                #   the zero tensor)
        NDArray,                                # movements, (max_passes,)+C, NaN after the last pass
        typ.Optional[typ.Tuple[float, ...]],    # the seconds per pass (() when no pass runs); None unless timing, and
                                                #   under use_jit
    ]:"""),
        ("""        ``timing=True`` adds the seconds per pass (``()`` when no pass runs), each from a synchronized start to a
        synchronized end; under ``use_jit`` the whole loop is one program and the fourth element is ``None``. The
        frame, centers and movements are those of ``timing=False``, bitwise.\"\"\"""",
         """        Four elements always: the fourth is ``None`` unless ``timing=True``, which gives the seconds per pass (``()``
        when no pass runs), each from a synchronized start to a synchronized end; under ``use_jit`` the whole loop is
        one program and the fourth element is ``None`` then too. The frame, centers and movements are those of
        ``timing=False``, bitwise.\"\"\""""),
        ("""        centers = _ufv_padded_centers(old_centers, frame)
        return (frame, centers, movements, seconds) if timing else (frame, centers, movements)""",
         """        centers = _ufv_padded_centers(old_centers, frame)
        return frame, centers, movements, seconds"""),
    ])
    p = 't3toolbox/backend/optimizers.py'
    edit(root, p, [
        ('import functools as ft\nimport inspect\nimport math\n', 'import functools as ft\nimport math\n'),
        ("""    * ``aligned_padded_frame(x0, x_old, project, hint, oversampling, oversampled_passes, max_passes, tol,
      alternate, seed, use_jit)`` -- ``(frame, centers, movements)``: the padded frame of ``x0`` from ``x_old``
      (``None``: the zero tensor) aligned with ``hint`` through ``project(frame, hint)``, its centers as ``frame(x)``
      returns them (the old point's zero-padded; zeros from the zero tensor; ``None`` if the geometry has none), and
      the movements; needed by ``padded_start``, ``newton_cg(padded_from=)`` and ``g0_reference='cone'``. One more
      keyword is optional, ``timing=False``: with ``timing=True`` the member returns a fourth element, the seconds
      per pass (``None`` when it cannot read them,
      as under the uniform whole-loop jit). The optimizers pass ``timing`` only to a member whose signature names it
      (a ``**kwargs`` catch-all does not count), so a member without it keeps working: ``newton_cg(timing=True)``,
      the only caller that asks, then reports ``alignment_passes`` and ``reference_passes`` as ``None``.""",
         """    * ``aligned_padded_frame(x0, x_old, project, hint, oversampling, oversampled_passes, max_passes, tol,
      alternate, seed, use_jit, timing)`` -- ``(frame, centers, movements, seconds)``, four elements always: the
      padded frame of ``x0`` from ``x_old`` (``None``: the zero tensor) aligned with ``hint`` through
      ``project(frame, hint)``, its centers as ``frame(x)`` returns them (the old point's zero-padded; zeros from the
      zero tensor; ``None`` if the geometry has none), the movements, and the seconds per pass: ``None`` unless
      ``timing=True`` (and ``None`` then too when the member cannot read them, as under the uniform whole-loop jit);
      needed by ``padded_start``, ``newton_cg(padded_from=)`` and ``g0_reference='cone'``. The optimizers always pass
      the keyword ``timing``, ``True`` only from ``newton_cg(timing=True)``, which reports a member's ``None`` as
      ``alignment_passes`` and ``reference_passes`` of ``None``. A member that does not take ``timing`` meets
      Python's ``TypeError``; one that returns anything but a tuple of four, the optimizers' ``ValueError`` (a
      ``TypeError`` if it is not a tuple), naming this protocol."""),
        ("""    return _aligned_padded_frame(_alignment_member(geom), x0, x_old, _alignment_projector(geom, oracle), batch,
                                 options, use_jit, timing)""",
         """    return _aligned_padded_frame(geom, _alignment_member(geom), x0, x_old, _alignment_projector(geom, oracle),
                                 batch, options, use_jit, timing)"""),
        ("""def _aligned_padded_frame(
        member:   typ.Callable,              # a geometry's aligned_padded_frame
        x0:       Cores,
        x_old:    typ.Optional[typ.Any],
        project:  typ.Callable,              # _alignment_projector(geom, oracle)
        hint:     typ.Any,                   # the batch: the projector's second argument
        options:  typ.Dict[str, typ.Any],    # the set alignment options (unprefixed)
        use_jit:  bool,
        timing:   bool,
) -> typ.Tuple[
    typ.Any,                                 # the aligned frame of x0
    typ.Any,                                 # its centers (None if the member returns none)
    typ.Any,                                 # movements, as the member returns them
    typ.Optional[typ.Tuple[float, ...]],     # the member's seconds per pass, or None
]:
    \"\"\"The optimizers' call of the member. With ``timing``, ``timing=True`` is passed only when the member's
    signature names it: a ``**kwargs`` catch-all is no evidence (it may forward to a loop without the keyword), and a
    diagnostic must not break a working run. Otherwise the call is the untimed one and the seconds are ``None``.\"\"\"
    if timing:
        try:
            parameter = inspect.signature(member).parameters.get('timing')
        except (TypeError, ValueError):      # no signature to read
            parameter = None
        if parameter is not None and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            return member(x0, x_old, project, hint, use_jit=use_jit, timing=True, **options)
    frame, centers, movements = member(x0, x_old, project, hint, use_jit=use_jit, **options)
    return frame, centers, movements, None""",
         """def _aligned_padded_frame(
        geom:     typ.Any,                   # the fit's geometry: its class names the member in the message
        member:   typ.Callable,              # its aligned_padded_frame
        x0:       Cores,
        x_old:    typ.Optional[typ.Any],
        project:  typ.Callable,              # _alignment_projector(geom, oracle)
        hint:     typ.Any,                   # the batch: the projector's second argument
        options:  typ.Dict[str, typ.Any],    # the set alignment options (unprefixed)
        use_jit:  bool,
        timing:   bool,
) -> typ.Tuple[
    typ.Any,                                 # the aligned frame of x0
    typ.Any,                                 # its centers (None if the geometry has none)
    typ.Any,                                 # movements, as the member returns them
    typ.Optional[typ.Tuple[float, ...]],     # the member's seconds per pass, or None
]:
    \"\"\"The optimizers' one call of the member (``padded_start``, ``newton_cg(padded_from=)``, the ``'cone'``
    reference), with ``timing`` always, and the one check of what it returns: the protocol's four elements
    (:py:class:`Geometry`), a ``ValueError`` for a tuple of another length and a ``TypeError`` for anything else, so
    that a member written to an older protocol is told so where it first answers, and ``padded_start`` passes no other
    shape on. A member that does not take ``timing`` meets Python's own ``TypeError``.\"\"\"
    out = member(x0, x_old, project, hint, use_jit=use_jit, timing=timing, **options)
    if not isinstance(out, tuple) or len(out) != 4:
        given = 'a tuple of %d elements' % len(out) if isinstance(out, tuple) else 'a %s' % type(out).__name__
        raise (ValueError if isinstance(out, tuple) else TypeError)(
            "%s.aligned_padded_frame returned %s; the Geometry protocol's member returns four elements, (frame, "
            "centers, movements, seconds), seconds None unless timing=True (see t3toolbox.backend.optimizers.Geometry)"
            % (type(geom).__name__, given))
    return out"""),
        ("""    frame, _centers, movements, pass_seconds = _aligned_padded_frame(member, x0, None, project, batch, options,
                                                                     use_jit, timing)""",
         """    frame, _centers, movements, pass_seconds = _aligned_padded_frame(geom, member, x0, None, project, batch,
                                                                     options, use_jit, timing)"""),
        ("""    run nested inside a callback, are counted too. The geometry member ``aligned_padded_frame`` is
    asked for its seconds per pass only when its signature names ``timing`` (see :py:class:`Geometry`). With""",
         """    run nested inside a callback, are counted too. The geometry member ``aligned_padded_frame`` is
    asked for its seconds per pass with ``timing=True`` (see :py:class:`Geometry`). With"""),
    ])


def steps(root):
    """The three dead nested copies in sampling_steps.py (unread: each executed with keep_W=False, never loaded)."""
    p = 't3toolbox/backend/sampling_steps.py'
    full = os.path.join(root, p)
    text = open(full).read()
    for start, end in (
            ('\n\n    ###############################################\n    ########    The dot grade (5.2)    ############\n',
             '    return (contractions.jet_contract(\'PWKCa,PWCi,PWCb->KCaib\', mu_tilde_PWCa, xi_PWCi, nu_PWCb,'),
            ('\n\n    #####################################################\n    ########    The adjoint of apply (5.3)    ###########\n',
             '    return (contractions.jet_contract(\'PWKCa,PWCi,PWCb->KCaib\', mu_tilde_dot_PWKCa, xi_PWCi, nu_PWCb,'),
            ('\n\n    #####################################################\n    ########    The entries kind\'s leaf (5.1, 6)    #####\n',
             '    return contractions.jet_contract(\'PWCa,PWCi,PWKCb->KCaib\', mu_PWCa, xi_PWCi, nu_PWKCb,')):
        assert text.count(start) == 1 and text.count(end) == 1, (start, end)
        i, j = text.index(start), text.index(end)
        assert i < j
        text = text[:i] + '\n' + text[j:]
    open(full, 'w').write(text)


def pages(root):
    edit(root, 'docs/fitting_and_optimization.md', [
        ("""- A custom geometry's `aligned_padded_frame` is asked for its seconds per pass only when its signature names `timing`;
  otherwise `alignment_passes` and `reference_passes` are `None` (the alignment is still timed whole). Under the
  uniform whole-loop jit they are `None` too""",
         """- A geometry's `aligned_padded_frame` takes `timing` and returns four elements, the seconds per pass last; a custom
  member that cannot read them returns `None` there, and `alignment_passes` and `reference_passes` are then `None`
  (the alignment is still timed whole). Under the uniform whole-loop jit they are `None` too"""),
    ])
    edit(root, 'docs/aligned_padded_frame.md', [
        ("""**Timing the passes.** Both geometry members take `timing=False`; with `timing=True` they return a third element, the
seconds of each pass, each from a synchronized start to a synchronized end (so on jax it is the pass's work, not its
dispatch).""", """**Timing the passes.** Both geometry members take `timing` and return four elements, `(frame, centers, movements,
seconds)`; the fourth is `None` unless `timing=True`, when it holds the seconds of each pass, each from a synchronized
start to a synchronized end (so on jax it is the pass's work, not its dispatch)."""),
        ("""whole-loop jit the passes are one program, so the third element is `None` (`newton_cg` still times the alignment
whole).""", """whole-loop jit the passes are one program, so the fourth element is `None` then too (`newton_cg` still times the
alignment whole)."""),
    ])
    edit(root, 'docs/glossary.md', [
        ("""(`rescale_direction`'s `length`:""", """(`probe_rescale_direction`'s and `apply_rescale_direction`'s `length`:"""),
    ])


if __name__ == '__main__':
    root = sys.argv[1]
    assert os.path.abspath(root) != os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')), 'never the working tree'
    for step in (jets, preparation, fitting, tensors, geometry, steps, pages):
        step(root)
        print('R:', step.__name__)
