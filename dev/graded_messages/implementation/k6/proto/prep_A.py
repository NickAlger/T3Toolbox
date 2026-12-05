# BLOCK-NORMS (inserted before def equalizing_weight)

def probe_data_block_norms(
        order:  typ.Tuple[int, ...],       # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:      typ.Sequence[NDArray],     # Y*, the data: len=d, elm_shape=F+X+(Ni,)
) -> NDArray:                              # ℝ per block, shape=(d,)+F: the norm of each mode at each slot
    """The norm of each block of probe data: one block per mode and slot of the box ``F``, so the result has the
    shape ``(d,) + F`` of a probe block weight.

    The norm of a block is the root of the sum of squares over every axis after the jet axes: the samples, any stack,
    and the mode's coordinates. With no jets the result has shape ``(d,)``, one norm per mode. The norms feed
    :py:func:`equalizing_weight`, and they are the diagnostic of the length of the directions (see the module's
    docstring).

    ``y`` is one array per mode, a tuple or a list of ``d`` arrays, each leading with the jet axes ``F`` exactly and
    ending with the mode axis. A single array (data packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: prepare the data ragged, then pack. The result is on jax if any array of ``y`` is.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    y: tuple or list of NDArray
        The data: ``len=d``, ``elm_shape=F+X+(Ni,)``, ``X`` the sample stack ``W`` and any stack after it (``W + C``
        for the data of a fit).

    Returns
    -------
    NDArray
        The block norms, ``shape=(d,)+F``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``y`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``y`` has no mode, or an array of it does not lead with ``F`` exactly and
        then have a mode axis.

    See Also
    --------
    apply_data_block_norms
    entries_data_block_norms
    equalizing_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> np.random.seed(0)
    >>> y = [np.random.randn(3, 7, N) for N in (4, 5)]              # d = 2, F = (3,), W = (7,)
    >>> norms = prep.probe_data_block_norms((2,), y)
    >>> print(norms.shape)
    (2, 3)
    >>> print(bool(np.isclose(norms[1, 2], np.linalg.norm(y[1][2]))))
    True
    >>> print(prep.probe_data_block_norms((), [y_i[0] for y_i in y]).shape)     # no jets: (d,)
    (2,)
    """
    order = contractions._read_order(order, 'probe_data_block_norms')
    _require_probe_data(y, tuple(n + 1 for n in order), 'probe_data_block_norms', 'y')
    xnp, _, _ = get_backend(False, tree_contains_jax(y))                    # once, over all the inputs
    return xnp.stack([_block_norms_F(y_FXo, len(order), xnp) for y_FXo in y])


def apply_data_block_norms(
        order:  typ.Tuple[int, ...],       # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:      NDArray,                   # Y*, the data: shape=F+X
) -> NDArray:                              # ℝ per block, shape=F: the norm of each slot
    """The norm of each block of apply data: one block per slot of the box ``F``, so the result has the shape ``F`` of
    an apply block weight.

    The norm of a block is the root of the sum of squares over every axis after the jet axes (the samples and any
    stack). With no jets the result is a 0-dimensional array, the norm of all the data. ``y`` is one array, leading with
    the jet axes ``F`` exactly; a tuple, a list or the frontend's ``PackedVectors`` (one array per mode: probe data)
    raises a ``TypeError`` naming :py:func:`probe_data_block_norms`. The result is on jax if ``y`` is.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    y: NDArray
        The data: ``shape=F+X``, ``X`` the sample stack ``W`` and any stack after it (``W + C`` for the data of a fit).

    Returns
    -------
    NDArray
        The block norms, ``shape=F``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``y`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, or ``y`` does not lead with ``F`` exactly.

    See Also
    --------
    probe_data_block_norms
    entries_data_block_norms
    equalizing_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> y = np.array([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])          # F + W = (3, 2)
    >>> print(bool(np.allclose(prep.apply_data_block_norms((2,), y), [5.0, 0.5, 0.0])))
    True
    >>> print(prep.apply_data_block_norms((1, 2), np.ones((2, 3, 4))).shape)    # two jet variables: F
    (2, 3)
    """
    order = contractions._read_order(order, 'apply_data_block_norms')
    _require_one_array(y, 'apply', 'apply_data_block_norms', 'y')
    _read_jet_axes(y, tuple(n + 1 for n in order), 0, 0, 'apply_data_block_norms', 'y')
    xnp, _, _ = get_backend(False, tree_contains_jax(y))                    # once, over all the inputs
    return _block_norms_F(y, len(order), xnp)


def entries_data_block_norms(
        y:  NDArray,                       # Y*, the data: shape=W+C
) -> NDArray:                              # ℝ, shape=(): the norm of all the data, the entries kind's one block
    """The norm of the entries kind's one block, all of its data: a 0-dimensional array, the shape ``()`` of an
    entries block weight.

    The entries kind has data and no jets: this is :py:func:`apply_data_block_norms` at ``order = ()``, with its own
    name in its messages. ``y`` is one array, one number per grid point; a tuple, a list or the frontend's
    ``PackedVectors`` raises a ``TypeError`` naming :py:func:`probe_data_block_norms`. The result is on jax if ``y``
    is.

    Parameters
    ----------
    y: NDArray
        The data: ``shape=W+C``.

    Returns
    -------
    NDArray
        The norm, ``shape=()``.

    Raises
    ------
    TypeError
        If ``y`` is a tuple, a list or a ``PackedVectors``.

    See Also
    --------
    apply_data_block_norms
    equalizing_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> norm = prep.entries_data_block_norms(np.array([3.0, 4.0]))
    >>> print(type(norm).__name__, norm.shape, float(norm))
    ndarray () 5.0
    """
    _require_one_array(y, 'entries', 'entries_data_block_norms', 'y')
    xnp, _, _ = get_backend(False, tree_contains_jax(y))                    # once, over all the inputs
    return _block_norms_F(y, 0, xnp)


# RESCALE-DIRECTION (inserted before def rescale_coordinates)

def _read_lengths(
        length:  typ.Union[numbers.Real, NDArray, typ.Sequence[typ.Union[numbers.Real, NDArray]]],   # as given
        m:       int,                      # the number of jet variables, at least 1
        name:    str,                      # the public function, for the message
) -> typ.List[typ.Union[numbers.Real, NDArray]]:     # len=m: one length per jet variable
    '''``length`` read as one length per jet variable: one number (or a 0-d array) for every variable, or ``m`` of
    them. A ``ValueError`` otherwise.'''
    if np.ndim(length) == 0:
        return [length] * m
    if np.ndim(length) == 1 and len(length) == m:
        return [length[j] for j in range(m)]
    raise ValueError('%s: length is one number, or one per jet variable (%d); got shape %s'
                     % (name, m, np.shape(length)))


def _read_direction_order(
        order:  typ.Tuple[int, ...],       # the jet shape, as given
        name:   str,                       # the public function, for the messages
) -> typ.Tuple[int, ...]:                  # the jet shape, read: at least one jet variable
    order = contractions._read_order(order, name)
    if len(order) == 0:
        raise ValueError('%s needs a jet shape with at least one jet variable: with no jets a sample has no '
                         'direction' % name)
    return order


def probe_rescale_direction(
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m), at least one jet variable
        sample:  typ.Sequence[NDArray],    # the input jets ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        y:       typ.Sequence[NDArray],    # Y*, the data: len=d, elm_shape=F+X+(Ni,)
        length:  typ.Union[numbers.Real, NDArray, typ.Sequence[typ.Union[numbers.Real, NDArray]]],
                                           # a number or a 0-d array, or one per jet variable (len=m): slot k of the
                                           #   input jets and of y times length_1**k_1 ... length_m**k_m (loss-only)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],           # the sample: P_in_i⊗V_i, the input jets rescaled, len=d
        typ.Tuple[NDArray, ...],           # y: Y*, len=d, the shapes of y, rescaled the same way
]:
    """Rescale the jet variables of a probe sample by a length, and the data with them. Changes the loss only.

    A jet is the Taylor expansion of the output in the jet variables ``s_1 ... s_m``. A new variable
    ``s_j = length_j s'_j`` multiplies the coefficient of ``s^k`` by ``length_1**k_1 ... length_m**k_m``, in the input
    jets and in the outputs alike. So slot ``k`` of every input jet and of the data is multiplied by that factor, and
    the result is the data of the same tensor at the new sample: the tensor that fits is unchanged, and nothing has
    to be undone afterwards. What changes is the loss, because the slots are weighed differently. For the line
    ``w + s p`` (``affine_jet(ww, pp)``) this is the direction times ``length`` and slot ``t`` of the data times
    ``length**t``.

    ``length`` is one number (or a 0-dimensional array), the same for every jet variable, or one per jet variable:
    a sequence or a 1-dimensional array of ``m`` lengths. A length may be a jax scalar computed from the data, and
    it may be traced under ``jax.jit``. If the inputs, the data or the length are on jax, the inputs and the data
    returned are.

    The sample and the data are one array per mode, tuples or lists of ``d`` arrays: the input jets with their own
    jet sizes, the data leading with the jet axes ``F`` exactly. A single array (packed for the uniform layout) raises
    a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is
    told its ``.unpack()``: prepare the data ragged, then pack. The entries kind has no jets, so no direction.

    Parameters
    ----------
    order: tuple of int
        The jet shape, with at least one jet variable (with none a sample has no direction).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: tuple or list of NDArray
        The data, in Taylor coefficients or in derivatives (slot ``k`` scales the same way in both): ``len=d``,
        ``elm_shape=F+X+(Ni,)``, ``X`` the sample stack ``W`` and any stack after it (``W + C`` for the data of a fit).
    length: float, 0-dimensional NDArray, or ``m`` of them
        The factor on each jet variable.

    Returns
    -------
    sample: tuple of NDArray
        The input jets for the new variables, one array per mode.
    y: tuple of NDArray
        The data for the new sample, one array per mode.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``sample`` or ``y`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, the jet shape has no jet variable, ``sample`` or ``y`` has no mode, an array
        of ``y`` does not lead with ``F`` exactly and then have a mode axis, or ``length`` has neither one value nor
        ``m`` of them.

    See Also
    --------
    apply_rescale_direction
    probe_rescale_coordinates
    probe_data_block_norms

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> import t3toolbox.backend.probing as probing
    >>> from t3toolbox.backend.jets import affine_jet
    >>> np.random.seed(0)
    >>> shape, order = (4, 5, 6), (2,)
    >>> T = np.random.randn(*shape)
    >>> ww = [np.random.randn(7, N) for N in shape]
    >>> pp = [np.random.randn(7, N) for N in shape]
    >>> line = affine_jet(ww, pp)                                   # the input jets of ww + s pp
    >>> y = probing.dense_probe(T, line, order)                     # len=d, elm_shape=F+W+(Ni,)
    >>> line2, y2 = prep.probe_rescale_direction(order, line, y, 10.0)
    >>> print(bool(np.allclose(line2[0][1], 10.0 * pp[0])), bool(np.allclose(y2[1][2], 100.0 * y[1][2])))
    True True
    >>> same = [bool(np.allclose(a, b)) for a, b in zip(y2, probing.dense_probe(T, line2, order))]
    >>> print(all(same))                                            # the data of the same tensor
    True
    """
    name = 'probe_rescale_direction'
    order = _read_direction_order(order, name)
    _require_ragged(sample, name, 'sample')
    _require_probe_data(y, tuple(n + 1 for n in order), name, 'y')
    lengths = _read_lengths(length, len(order), name)
    xnp, _, _ = get_backend(False, tree_contains_jax((sample, y, length)))  # once, over all the inputs
    return (tuple(_scale_jet(w_PWo, lengths, xnp) for w_PWo in sample),
            tuple(_scale_jet(y_FXo, lengths, xnp) for y_FXo in y))


def apply_rescale_direction(
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m), at least one jet variable
        sample:  typ.Sequence[NDArray],    # the input jets ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        y:       NDArray,                  # Y*, the data: shape=F+X
        length:  typ.Union[numbers.Real, NDArray, typ.Sequence[typ.Union[numbers.Real, NDArray]]],
                                           # a number or a 0-d array, or one per jet variable (len=m): slot k of the
                                           #   input jets and of y times length_1**k_1 ... length_m**k_m (loss-only)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],           # the sample: P_in_i⊗V_i, the input jets rescaled, len=d
        NDArray,                           # y: Y*, the shape of y, rescaled the same way
]:
    """Rescale the jet variables of an apply sample by a length, and the data with them. Changes the loss only.

    As :py:func:`probe_rescale_direction`, for the apply kind: the data are one array, one number per sample at each
    slot, leading with the jet axes ``F`` exactly; a tuple, a list or the frontend's ``PackedVectors`` (one array per
    mode: probe data) raises a ``TypeError`` naming :py:func:`probe_rescale_direction`. The sample, the length, jax and
    the rest of what raises are :py:func:`probe_rescale_direction`'s.

    Parameters
    ----------
    order: tuple of int
        The jet shape, with at least one jet variable.
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: NDArray
        The data, in Taylor coefficients or in derivatives: ``shape=F+X``, ``X`` the sample stack ``W`` and any stack
        after it (``W + C`` for the data of a fit).
    length: float, 0-dimensional NDArray, or ``m`` of them
        The factor on each jet variable.

    Returns
    -------
    sample: tuple of NDArray
        The input jets for the new variables, one array per mode.
    y: NDArray
        The data for the new sample.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, ``sample`` is not a tuple or a list, or ``y`` is a tuple, a list or a
        ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, the jet shape has no jet variable, ``sample`` has no mode, ``y`` does not lead
        with ``F`` exactly, or ``length`` has neither one value nor ``m`` of them.

    See Also
    --------
    probe_rescale_direction
    apply_rescale_coordinates
    apply_data_block_norms

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> import t3toolbox.backend.apply as apply
    >>> from t3toolbox.backend.jets import affine_jet
    >>> np.random.seed(0)
    >>> shape, order = (4, 5, 6), (2,)
    >>> T = np.random.randn(*shape)
    >>> ww = [np.random.randn(7, N) for N in shape]
    >>> pp = [np.random.randn(7, N) for N in shape]
    >>> line = affine_jet(ww, pp)                                   # the input jets of ww + s pp
    >>> y = apply.dense_apply(T, line, order)                       # F + W = (3, 7)
    >>> line2, y2 = prep.apply_rescale_direction(order, line, y, 10.0)
    >>> print(bool(np.allclose(line2[0][1], 10.0 * pp[0])), bool(np.allclose(y2[2], 100.0 * y[2])))
    True True
    >>> print(bool(np.allclose(y2, apply.dense_apply(T, line2, order))))    # the data of the same tensor
    True

    Two jet variables, one length each: slot ``(k_1, k_2)`` times ``2**k_1 * 10**k_2``.

    >>> qq = [np.random.randn(7, N) for N in shape]
    >>> plane = affine_jet(ww, pp, qq)
    >>> y = apply.dense_apply(T, plane, (1, 2))                     # F + W = (2, 3, 7)
    >>> plane2, y2 = prep.apply_rescale_direction((1, 2), plane, y, (2.0, 10.0))
    >>> print(bool(np.allclose(y2[1, 2], 2.0 * 100.0 * y[1, 2])))
    True
    >>> print(bool(np.allclose(y2, apply.dense_apply(T, plane2, (1, 2)))))    # the data of the same tensor
    True
    """
    name = 'apply_rescale_direction'
    order = _read_direction_order(order, name)
    _require_ragged(sample, name, 'sample')
    _require_one_array(y, 'apply', name, 'y')
    _read_jet_axes(y, tuple(n + 1 for n in order), 0, 0, name, 'y')
    lengths = _read_lengths(length, len(order), name)
    xnp, _, _ = get_backend(False, tree_contains_jax((sample, y, length)))  # once, over all the inputs
    return tuple(_scale_jet(w_PWo, lengths, xnp) for w_PWo in sample), _scale_jet(y, lengths, xnp)


# RESCALE-COORDINATES (inserted before def t3_unscale_coordinates)

def probe_rescale_coordinates(
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        sample:  typ.Sequence[NDArray],    # the input jets ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        y:       typ.Sequence[NDArray],    # Y*, the data: len=d, elm_shape=F+X+(Ni,)
        scales:  typ.Sequence[NDArray],    # len=d, elm_shape=(Ni,): coordinate j of mode i times scales[i][j]
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],           # the sample: P_in_i⊗V_i, every slot of every input jet times its mode's
                                           #   scales
        typ.Tuple[NDArray, ...],           # y: Y*, mode i's data divided by scales[i]
]:
    """Rescale the coordinates of each mode of a probe sample: the inputs times ``scales``, the data divided by them.

    Coordinate ``j`` of mode ``i`` of every slot of every input jet is multiplied by ``scales[i][j]`` (the map is
    linear in the input, so the input jet of the rescaled inputs is the input jet rescaled, slot by slot). This
    **changes the unknowns**. A tensor ``x'`` fitted to the rescaled sample is the wanted tensor ``x`` seen in the
    new coordinates: ``x'`` applied to ``scales * w`` is ``x`` applied to ``w``. After the fit,
    :py:func:`t3_unscale_coordinates` (or :py:func:`ut3_unscale_coordinates`, or the ``unscale_coordinates`` method
    of the tensor) turns ``x'`` into ``x``, with the same ``scales``.

    The data follow: the data of mode ``i`` are a vector in mode ``i``'s coordinates, and they are divided by
    ``scales[i]``. So the rescaling is not neutral for the loss: the components of each mode's residual are reweighed.
    (The apply kind's data, a number per sample, do not change: :py:func:`apply_rescale_coordinates`.)

    The sample, the data and the scales are one array per mode, tuples or lists of ``d`` arrays, of one count (they
    are paired mode by mode: a ``ValueError`` names the two that disagree); the data lead with the jet axes ``F``
    exactly. ``order`` is read only for that check of ``y``: the change of coordinates acts on the mode axis, whatever
    the jets. A single array (packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: prepare the data ragged, then pack. **The widths of ``scales`` are not checked here:** a scale of
    length 1 is broadcast over its mode, and a zero scale divides the data by zero. :py:func:`check_coordinate_scales`
    checks them; call it first if you want the error (the frontend's
    :py:func:`t3toolbox.fitting.probe_rescale_coordinates` does). Each result is in the lower floating precision of
    the arrays that meet, and on jax if any of them is.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: tuple or list of NDArray
        The data: ``len=d``, ``elm_shape=F+X+(Ni,)``, ``X`` the sample stack ``W`` and any stack after it (``W + C`` for
        the data of a fit).
    scales: tuple or list of NDArray
        One positive scale per coordinate: ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    sample: tuple of NDArray
        The rescaled input jets, one array per mode.
    y: tuple of NDArray
        The data for the rescaled sample, one array per mode.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``sample``, ``y`` or ``scales`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``sample``, ``y`` or ``scales`` has no mode, their counts differ, or an array
        of ``y`` does not lead with ``F`` exactly and then have a mode axis.

    See Also
    --------
    apply_rescale_coordinates
    check_coordinate_scales
    t3_unscale_coordinates
    ut3_unscale_coordinates
    probe_rescale_direction

    Examples
    --------
    The data of a tensor ``x`` in the original coordinates are, after rescaling, the data of the tensor whose
    Tucker cores are those of ``x`` divided by the scales, at the rescaled sample:

    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> import t3toolbox.backend.probing as probing
    >>> import t3toolbox.backend.t3_constructors as t3_constructors
    >>> import t3toolbox.backend.t3_conversions as t3_conversions
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> x = t3_constructors.t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in shape]
    >>> y = probing.dense_probe(t3_conversions.t3_to_dense(x), ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in shape]
    >>> ww2, y2 = prep.probe_rescale_coordinates((), ww, y, scales)
    >>> x2 = (tuple(B / s for B, s in zip(x[0], scales)), x[1])     # x in the new coordinates
    >>> y_of_x2 = probing.dense_probe(t3_conversions.t3_to_dense(x2), ww2)
    >>> print(all(bool(np.allclose(a, b)) for a, b in zip(y2, y_of_x2)))
    True
    >>> x_back = prep.t3_unscale_coordinates(x2, scales)            # and back to the original coordinates
    >>> print(bool(np.allclose(x_back[0][1], x[0][1])))
    True
    """
    name = 'probe_rescale_coordinates'
    order = contractions._read_order(order, name)
    _require_ragged(sample, name, 'sample')
    _require_probe_data(y, tuple(n + 1 for n in order), name, 'y')
    _require_ragged(scales, name, 'scales')
    _require_same_count(name, (('sample', sample), ('y', y), ('scales', scales)))   # paired mode by mode
    xnp, _, _ = get_backend(False, tree_contains_jax((sample, y, scales)))  # once, over all the inputs
    return (tuple(_scaled(w_PWo, s_o, xnp) for w_PWo, s_o in zip(sample, scales)),
            tuple(_scaled(y_FXo, s_o, xnp, divide=True) for y_FXo, s_o in zip(y, scales)))


def apply_rescale_coordinates(
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        sample:  typ.Sequence[NDArray],    # the input jets ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        y:       NDArray,                  # Y*, the data: shape=F+X
        scales:  typ.Sequence[NDArray],    # len=d, elm_shape=(Ni,): coordinate j of mode i times scales[i][j]
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],           # the sample: P_in_i⊗V_i, every slot of every input jet times its mode's
                                           #   scales
        NDArray,                           # y: Y*, as given (the same object): a number per sample does not change
]:
    """Rescale the coordinates of each mode of an apply sample: the inputs times ``scales``; the data do not change.

    As :py:func:`probe_rescale_coordinates`, for the apply kind: the inputs are rescaled in the same way, and the
    unknowns change in the same way (:py:func:`t3_unscale_coordinates` undoes it on the fitted tensor). The output of
    the apply kind is a number per sample, the same at ``scales * w`` for the tensor in the new coordinates as at ``w``
    for the tensor in the old ones, so the data are returned as given, the same object. ``y`` is still read: one
    array leading with the jet axes ``F`` exactly (``order`` is read only for that check); a tuple, a list or the
    frontend's ``PackedVectors`` (one array per mode: probe data) raises a ``TypeError`` naming
    :py:func:`probe_rescale_coordinates`. The sample and the scales (of one count), what of ``scales`` is not checked,
    jax and the precision are :py:func:`probe_rescale_coordinates`'s. The entries kind takes grid points, which have
    no coordinates to rescale.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: NDArray
        The data: ``shape=F+X``, ``X`` the sample stack ``W`` and any stack after it (``W + C`` for the data of a fit).
    scales: tuple or list of NDArray
        One positive scale per coordinate: ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    sample: tuple of NDArray
        The rescaled input jets, one array per mode.
    y: NDArray
        The data, as given.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, ``sample`` or ``scales`` is not a tuple or a list, or ``y`` is a
        tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, ``sample`` or ``scales`` has no mode, their counts differ, or ``y`` does not
        lead with ``F`` exactly.

    See Also
    --------
    probe_rescale_coordinates
    check_coordinate_scales
    t3_unscale_coordinates

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.data_preparation as prep
    >>> import t3toolbox.backend.apply as apply
    >>> import t3toolbox.backend.t3_constructors as t3_constructors
    >>> import t3toolbox.backend.t3_conversions as t3_conversions
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> x = t3_constructors.t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in shape]
    >>> y = apply.dense_apply(t3_conversions.t3_to_dense(x), ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in shape]
    >>> ww2, y2 = prep.apply_rescale_coordinates((), ww, y, scales)
    >>> print(bool(np.allclose(ww2[1], ww[1] * scales[1])), y2 is y)
    True True
    >>> x2 = (tuple(B / s for B, s in zip(x[0], scales)), x[1])     # x in the new coordinates
    >>> print(bool(np.allclose(apply.dense_apply(t3_conversions.t3_to_dense(x2), ww2), y)))
    True
    """
    name = 'apply_rescale_coordinates'
    order = contractions._read_order(order, name)
    _require_ragged(sample, name, 'sample')
    _require_one_array(y, 'apply', name, 'y')
    _read_jet_axes(y, tuple(n + 1 for n in order), 0, 0, name, 'y')
    _require_ragged(scales, name, 'scales')
    _require_same_count(name, (('sample', sample), ('scales', scales)))        # paired mode by mode
    xnp, _, _ = get_backend(False, tree_contains_jax((sample, y, scales)))  # once, over all the inputs
    return tuple(_scaled(w_PWo, s_o, xnp) for w_PWo, s_o in zip(sample, scales)), y
