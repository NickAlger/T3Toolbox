# FRONTEND (inserted before the '# Layer dispatch for the model' banner of t3toolbox/fitting.py)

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

    The frontend's function over :py:func:`t3toolbox.backend.data_preparation.probe_rescale_coordinates`, with the
    same arguments and the same result (its docstring has the mathematics and an example): coordinate ``j`` of mode
    ``i`` of every slot of every input jet is multiplied by ``scales[i][j]``, and the data of mode ``i`` are divided by
    ``scales[i]``. This changes the unknowns: after the fit, ``x.unscale_coordinates(scales)`` gives the fitted tensor
    in the original coordinates.

    **What this function adds is the check of the widths**, which the backend function does not make: one vector of
    ``Ni`` scales per mode, with the mode sizes read off the sample (the last axis of each ``ww[i]``), through
    :py:func:`t3toolbox.backend.data_preparation.check_coordinate_scales`, and the last axis of each ``y[i]`` the
    sample's ``Ni``. Scales that are not a tuple or a list raise a ``TypeError``; scales of a wrong count, of a wrong
    length for a mode (a length of 1 included) or that are not vectors, and data whose mode sizes are not the
    sample's, raise a ``ValueError``, where the backend function would broadcast, or read one mode's data against
    another mode's scales on a coincidence of sizes. The sample is read first, so a single array or a
    ``PackedVectors`` there is refused before any width is read off it (its ``.unpack()`` is the ragged form). The
    checks are structural, so they are made always: in safe and in unsafe mode, and under ``jax.jit`` (shapes are
    static). No value is checked: a zero scale passes.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: tuple or list of NDArray
        The data: ``len=d``, ``elm_shape=F+X+(Ni,)``.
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
        If ``sample``, ``y`` or ``scales`` is not a tuple or a list, or ``order`` is not a tuple of integers.
    ValueError
        If ``scales`` is not one vector of ``Ni`` scales per mode, ``y`` has another count than the sample, or an array
        of ``y`` another mode size; or (from the backend function) a jet shape entry is negative, ``sample`` has no
        mode, or an array of ``y`` does not lead with ``F`` exactly and then have a mode axis.

    See Also
    --------
    apply_rescale_coordinates

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]
    >>> y = x.probe(ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in x.shape]          # one scale per coordinate
    >>> ww_rescaled, y_rescaled = fitting.probe_rescale_coordinates((), ww, y, scales)
    >>> print(bool(np.allclose(ww_rescaled[1], ww[1] * scales[1])), bool(np.allclose(y_rescaled[1], y[1] / scales[1])))
    True True

    One number per mode is not the form, and is refused here (the backend function would broadcast it):

    >>> fitting.probe_rescale_coordinates((), ww, y, [np.ones(1)] * 3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: scales[0] has shape (1,); expected (N_0,) = (4,): one scale per coordinate of mode 0
    """
    name = 'probe_rescale_coordinates'
    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it
    widths = tuple(np.shape(w_PWo)[-1] for w_PWo in sample)
    backend_preparation.check_coordinate_scales(scales, widths)
    backend_jets._require_ragged(y, name, 'y')                          # y's widths against the sample's: a mode of
    backend_jets._require_same_count(name, (('sample', sample), ('y', y)))   #   y that is another mode's is named here
    for i, (y_FXo, N) in enumerate(zip(y, widths)):
        if tuple(np.shape(y_FXo)[-1:]) != (N,):
            raise ValueError('%s: y (mode %d) has shape %s, whose last axis is not the mode size of the sample there, '
                             'N_%d = %d' % (name, i, tuple(np.shape(y_FXo)), i, N))
    return backend_preparation.probe_rescale_coordinates(order, sample, y, scales)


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

    The frontend's function over :py:func:`t3toolbox.backend.data_preparation.apply_rescale_coordinates`, with the
    same arguments and the same result: the inputs as in :py:func:`probe_rescale_coordinates`, the data returned as
    given (an apply output is a number per sample, which the change of coordinates does not change). What it adds is
    :py:func:`probe_rescale_coordinates`' check of ``scales``, made in the same way and order.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: NDArray
        The data: ``shape=F+X``.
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
        If ``sample`` or ``scales`` is not a tuple or a list, ``y`` is a tuple, a list or a ``PackedVectors``, or
        ``order`` is not a tuple of integers.
    ValueError
        If ``scales`` is not one vector of ``Ni`` scales per mode; or (from the backend function) a jet shape entry is
        negative, ``sample`` has no mode, or ``y`` does not lead with ``F`` exactly.

    See Also
    --------
    probe_rescale_coordinates

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]
    >>> y = x.apply(ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in x.shape]          # one scale per coordinate
    >>> ww_rescaled, y_rescaled = fitting.apply_rescale_coordinates((), ww, y, scales)
    >>> print(bool(np.allclose(ww_rescaled[1], ww[1] * scales[1])), y_rescaled is y)
    True True

    One number per mode is not the form, and is refused here (the backend function would broadcast it):

    >>> fitting.apply_rescale_coordinates((), ww, y, [np.ones(1)] * 3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: scales[0] has shape (1,); expected (N_0,) = (4,): one scale per coordinate of mode 0
    """
    name = 'apply_rescale_coordinates'
    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it
    backend_preparation.check_coordinate_scales(scales, tuple(np.shape(w_PWo)[-1] for w_PWo in sample))
    return backend_preparation.apply_rescale_coordinates(order, sample, y, scales)
