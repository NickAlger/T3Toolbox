"""K6 part R, step 2: t3toolbox/backend/data_preparation.py (K6_DESIGN_NOTE.md §1, §3, §7.1 part R; prose_edits.md §3).

The replacements of the designer's prototype ``k6/proto_edit_R.py``, its function ``preparation``, verbatim (each
old text asserted exactly once, in memory; nothing written if one fails).

    python3 -B stepR2_data_preparation.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])


def edit(root, path, pairs):
    """The prototype's edit, in memory: each old text exactly once."""
    t = F[path]
    for old, new in pairs:
        t = sub(t, old, new, path)
    F[path] = t


def cut_def(root, path, start, end):
    """Delete from the line ``start`` (exactly once) up to, not including, the next occurrence of ``end`` after it."""
    t = F[path]
    assert t.count(start) == 1, (path, start)
    i = t.index(start)
    j = t.index(end, i + len(start))
    F[path] = t[:i] + t[j:]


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


preparation(sys.argv[1])
F.write()
