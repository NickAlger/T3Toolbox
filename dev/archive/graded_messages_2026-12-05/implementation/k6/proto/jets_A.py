#####################################################
########    K6: the readers of the ragged-only functions (private)    ########
#####################################################
# PRIVATE-HELPERS (inserted after _lowest_precision_dtype)

def _is_packed_vectors(
        value:  typ.Any,                    # anything a caller passed
) -> bool:                                  # True for the frontend's PackedVectors
    '''The frontend's ``PackedVectors``, recognised by its type's name: the backend does not import the frontend (as
    ``packing._ragged_refusal_end`` does).'''
    return type(value).__name__ == 'PackedVectors'


def _require_ragged(
        value:  typ.Any,                    # a per-mode argument, as given
        name:   str,                        # the public function, for the message
        what:   str,                        # the parameter, for the message
) -> None:
    '''A per-mode argument of a function that takes the ragged form only: a tuple or a list of ``d >= 1`` arrays. A
    ``TypeError`` for any other container (one packed array is told ``packing.unpack_vectors``, the frontend's
    ``PackedVectors`` its ``.unpack()``); a ``ValueError`` for no mode.'''
    if packing._form(value) != 'ragged':
        raise TypeError('%s: %s is a tuple or a list of d arrays, one per mode%s'
                        % (name, what, packing._ragged_refusal_end(value)))
    if len(value) == 0:
        raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(value).__name__))


def _require_probe_data(
        value:  typ.Any,                    # a probe object of the type of z, as given
        F:      typ.Tuple[int, ...],        # the box: the jet axes each array leads with
        name:   str,                        # the public function, for the messages
        what:   str,                        # the parameter, for the messages
) -> None:
    '''A probe object of the type of ``z`` on the ragged layer (:py:func:`_require_ragged`), each array leading with
    the jet axes ``F`` exactly and then having a mode axis (a ``ValueError`` otherwise).'''
    _require_ragged(value, name, what)
    for i, value_X in enumerate(value):
        _read_jet_axes(value_X, F, 0, 1, name, '%s (mode %d)' % (what, i))


def _require_one_array(
        value:  typ.Any,                    # an apply or entries object of the type of z, as given
        kind:   str,                        # 'apply' | 'entries': for the message
        name:   str,                        # the public function, for the message; its probe twin is named from it
        what:   str,                        # the parameter, for the message
) -> None:
    '''An apply or entries object of the type of ``z``, which has no mode axis: one array. A ``TypeError`` for a tuple,
    a list or the frontend's ``PackedVectors`` (each holds one array per mode: probe data), naming the probe twin, and
    for a ``PackedVectors`` its ``.unpack()`` too (the twin takes the ragged form), so that one step fixes the call.'''
    if isinstance(value, (tuple, list)) or _is_packed_vectors(value):
        raise TypeError('%s: %s of the %s kind is one array, never a tuple or a list; got a %s (for probe data, one '
                        'array per mode, call %s%s)'
                        % (name, what, kind, type(value).__name__, name.replace(kind, 'probe', 1),
                           ' on its .unpack()' if _is_packed_vectors(value) else ''))


def _require_same_count(
        name:   str,                                        # the public function, for the message
        named:  typ.Sequence[typ.Tuple[str, typ.Sized]],    # (parameter, its per-mode sequence: only its len is
                                                            #   read); the first is the one the others are read against
) -> None:
    '''Per-mode arguments that a function pairs mode by mode have one count: a ``ValueError`` naming the first that
    disagrees with the first argument, and both counts (a short one would otherwise be paired with the wrong modes, or
    drop modes, silently).'''
    first, n = named[0][0], len(named[0][1])
    for what, value in named[1:]:
        if len(value) != n:
            raise ValueError('%s: %s has %d arrays (modes) but %s has %d; they are paired mode by mode'
                             % (name, what, len(value), first, n))


# DERIVATIVE-CORE (inserted before def derivatives_to_taylor)

def _factorial_scaled(
        jet_FX:  NDArray,                   # F+X: the jet axes lead (a number at order (): a 0-d array)
        order:   typ.Tuple[int, ...],       # the jet shape, read
        divide:  bool,                      # True: slot k divided by k_1! ... k_m!; False: multiplied
        xnp,                                # numpy or jax.numpy, chosen once over all the inputs of the call
) -> NDArray:                               # F+X: slot k divided (multiplied) by k_1! ... k_m!; no jets: as given
    '''Slot ``k`` of the jet axes of one array divided or multiplied by ``k_1! ... k_m!``, in the array's floating
    precision (the default float for an integer array): the array-level core of the four converters and of the
    preparation of derivative data. Nothing with no jets.'''
    jet_FX = xnp.asarray(jet_FX)
    if order:
        factors_F = xnp.asarray(_factorials(order), dtype=_lowest_precision_dtype(xnp, jet_FX))
        factors_F = factors_F.reshape(factors_F.shape + (1,) * (jet_FX.ndim - len(order)))
        jet_FX = xnp.asarray(jet_FX / factors_F if divide else jet_FX * factors_F)
    return jet_FX


# DERIVATIVE-PUBLIC (inserted before def derivative_block_weight_to_taylor)

def probe_derivatives_to_taylor(
        order:  typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        jets:   typ.Sequence[NDArray],      # Y* in derivative coordinates (or Y in Taylor ones: the contragredient):
                                            #   len=d, elm_shape=F+X+(Ni,)
) -> typ.Tuple[NDArray, ...]:               # Y* in Taylor coordinates (or Y in derivative ones): len=d, the shapes of
                                            #   jets; slot k divided by k_1! ... k_m!
    """Derivatives to Taylor coefficients, for the probe kind: slot ``k`` of the jet axes of every mode divided by
    ``k_1! ... k_m!``.

    The library holds a jet as Taylor coefficients, the coefficient of ``s_1^k_1 ... s_m^k_m`` in slot ``k``. The
    mixed derivative ``d^k / ds^k`` at ``s = 0`` is ``k_1! ... k_m!`` times it. Probe data measured as derivatives are
    converted with this function before they are given to a fit, or with :py:func:`prepare_probe_derivative_data`,
    which also converts the block weight and the validation data.

    This converts a measurement, an element of ``Y*`` (data, a residual, an output). An element of ``Y`` (what a data
    metric returns, what a transpose takes) converts the contragredient way: its pairing with a measurement must not
    change, so slot ``k`` is multiplied where a measurement's is divided, and the conversion of an element of ``Y``
    from derivative to Taylor coordinates is :py:func:`probe_taylor_to_derivatives`.

    ``jets`` is one array per mode, a tuple or a list of ``d`` arrays, each leading with the jet axes ``F`` exactly and
    ending with the mode axis; the axes between them are carried along. A tuple is returned. A single array (probe
    values packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: convert the data ragged, then pack. Each array keeps its floating precision (an integer array
    becomes one of the default float); the result is on jax if any array is. With no jets nothing changes, and the
    arrays returned may be the inputs themselves: copy before writing into them.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: tuple or list of NDArray
        Derivatives: ``len=d``, ``elm_shape=F+X+(Ni,)``, ``X`` any axes after the jet axes (``W + C`` for the data
        of a fit).

    Returns
    -------
    tuple of NDArray
        Taylor coefficients, one array per mode, with the shapes of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``jets`` has no mode, or an array of it does not lead with ``F`` exactly and
        then have a mode axis.

    See Also
    --------
    probe_taylor_to_derivatives
    apply_derivatives_to_taylor
    prepare_probe_derivative_data

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]    # d = 2, F = (4,), W = (5,)
    >>> taylor = jets.probe_derivatives_to_taylor((3,), derivatives)
    >>> print(type(taylor).__name__, [t_i.shape for t_i in taylor])
    tuple [(4, 5, 6), (4, 5, 7)]
    >>> print(bool(np.allclose(taylor[1][3], derivatives[1][3] / 6.0)))    # mode 1, slot 3: divided by 3!
    True

    Probe values packed for the uniform layout are converted ragged, then packed:

    >>> import t3toolbox.backend.packing as packing
    >>> jets.probe_derivatives_to_taylor((3,), packing.pack_vectors(derivatives))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: probe_derivatives_to_taylor: jets is a tuple or a list of d arrays, one per mode; for one packed ...
    """
    order = contractions._read_order(order, 'probe_derivatives_to_taylor')
    _require_probe_data(jets, tuple(n + 1 for n in order), 'probe_derivatives_to_taylor', 'jets')
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return tuple(_factorial_scaled(jet_FX, order, True, xnp) for jet_FX in jets)


def apply_derivatives_to_taylor(
        order:  typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        jets:   NDArray,                    # Y* in derivative coordinates (or Y in Taylor ones: the contragredient):
                                            #   shape=F+X
) -> NDArray:                               # Y* in Taylor coordinates (or Y in derivative ones): the shape of jets;
                                            #   slot k divided by k_1! ... k_m!
    """Derivatives to Taylor coefficients, for the apply kind: slot ``k`` of the jet axes divided by ``k_1! ... k_m!``.

    As :py:func:`probe_derivatives_to_taylor`, for the apply kind's one array, whose leading axes are the jet axes
    ``F`` exactly; the axes after them are carried along. A tuple, a list or the frontend's ``PackedVectors`` (one
    array per mode: probe data) raises a ``TypeError`` naming :py:func:`probe_derivatives_to_taylor`. The entries kind
    has no jets, so nothing to convert: its data are given to a fit as they are. The precision, jax and what comes
    back with no jets are :py:func:`probe_derivatives_to_taylor`'s, for one array.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: NDArray
        Derivatives: ``shape=F+X``, ``X`` any axes after the jet axes (``W + C`` for the data of a fit).

    Returns
    -------
    NDArray
        Taylor coefficients, with the shape of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, or ``jets`` does not lead with ``F`` exactly.

    See Also
    --------
    apply_taylor_to_derivatives
    probe_derivatives_to_taylor
    prepare_apply_derivative_data

    Examples
    --------
    The derivatives of ``exp(2 s)`` at ``s = 0`` are ``1, 2, 4, 8``; its Taylor coefficients are ``2**t / t!``:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> derivatives = np.array([[1.0], [2.0], [4.0], [8.0]])        # F + W = (4, 1)
    >>> taylor = jets.apply_derivatives_to_taylor((3,), derivatives)
    >>> print(bool(np.allclose(taylor[:, 0], [1.0, 2.0, 2.0, 8.0 / 6.0])))
    True

    In two variables: the mixed derivatives of ``exp(2 s_1 + 3 s_2)`` are ``2**k_1 3**k_2``, its Taylor
    coefficients ``2**k_1 3**k_2 / (k_1! k_2!)``:

    >>> derivatives = np.array([[2.0 ** k1 * 3.0 ** k2 for k2 in range(3)] for k1 in range(2)])  # F = (2, 3)
    >>> taylor = jets.apply_derivatives_to_taylor((1, 2), derivatives)
    >>> print(bool(np.allclose(taylor[1, 2], 2.0 * 9.0 / 2.0)))
    True

    A jet axis of size 1 where the jet shape says 4 is refused (it would broadcast against the factorials):

    >>> jets.apply_derivatives_to_taylor((3,), np.ones((1, 5)))     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: apply_derivatives_to_taylor: jets has shape (1, 5); it leads with the jet axes F = (4,) exactly
    """
    order = contractions._read_order(order, 'apply_derivatives_to_taylor')
    _require_one_array(jets, 'apply', 'apply_derivatives_to_taylor', 'jets')
    _read_jet_axes(jets, tuple(n + 1 for n in order), 0, 0, 'apply_derivatives_to_taylor', 'jets')
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return _factorial_scaled(jets, order, True, xnp)


def probe_taylor_to_derivatives(
        order:  typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        jets:   typ.Sequence[NDArray],      # Y* in Taylor coordinates (or Y in derivative ones: the contragredient):
                                            #   len=d, elm_shape=F+X+(Ni,)
) -> typ.Tuple[NDArray, ...]:               # Y* in derivative coordinates (or Y in Taylor ones): len=d, the shapes of
                                            #   jets; slot k multiplied by k_1! ... k_m!
    """Taylor coefficients to derivatives, for the probe kind: slot ``k`` of the jet axes of every mode multiplied by
    ``k_1! ... k_m!``.

    The reverse of :py:func:`probe_derivatives_to_taylor`, for a user who wants an output of the library (which is
    always in Taylor coefficients) as mixed derivatives. On an element of ``Y`` (the dual side, what a data metric
    returns) it is the conversion the other way, from derivative to Taylor coordinates (see
    :py:func:`probe_derivatives_to_taylor`). ``jets``, what is returned, what raises, the precision and jax are
    :py:func:`probe_derivatives_to_taylor`'s.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: tuple or list of NDArray
        Taylor coefficients: ``len=d``, ``elm_shape=F+X+(Ni,)``, ``X`` any axes after the jet axes (``W + C`` for the
        data of a fit).

    Returns
    -------
    tuple of NDArray
        Derivatives, one array per mode, with the shapes of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``jets`` has no mode, or an array of it does not lead with ``F`` exactly and
        then have a mode axis.

    See Also
    --------
    probe_derivatives_to_taylor
    apply_taylor_to_derivatives

    Examples
    --------
    The probe outputs of a tensor along the line ``ww + s pp``, as derivatives in ``s``:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> import t3toolbox.backend.probing as probing
    >>> np.random.seed(0)
    >>> T = np.random.randn(4, 5, 6)
    >>> ww, pp = ([np.random.randn(7, N) for N in T.shape] for _ in range(2))
    >>> taylor = probing.dense_probe(T, jets.affine_jet(ww, pp), (2,))     # F + W + (Ni,) per mode
    >>> derivatives = jets.probe_taylor_to_derivatives((2,), taylor)
    >>> print(bool(np.allclose(derivatives[0][2], 2.0 * taylor[0][2])))  # slot 2 times 2!
    True
    """
    order = contractions._read_order(order, 'probe_taylor_to_derivatives')
    _require_probe_data(jets, tuple(n + 1 for n in order), 'probe_taylor_to_derivatives', 'jets')
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return tuple(_factorial_scaled(jet_FX, order, False, xnp) for jet_FX in jets)


def apply_taylor_to_derivatives(
        order:  typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        jets:   NDArray,                    # Y* in Taylor coordinates (or Y in derivative ones: the contragredient):
                                            #   shape=F+X
) -> NDArray:                               # Y* in derivative coordinates (or Y in Taylor ones): the shape of jets;
                                            #   slot k multiplied by k_1! ... k_m!
    """Taylor coefficients to derivatives, for the apply kind: slot ``k`` of the jet axes multiplied by
    ``k_1! ... k_m!``.

    The reverse of :py:func:`apply_derivatives_to_taylor`; ``jets``, what is returned, what raises, the precision and
    jax are its.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: NDArray
        Taylor coefficients: ``shape=F+X``, ``X`` any axes after the jet axes (``W + C`` for the data of a fit).

    Returns
    -------
    NDArray
        Derivatives, with the shape of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, or ``jets`` does not lead with ``F`` exactly.

    See Also
    --------
    apply_derivatives_to_taylor
    probe_taylor_to_derivatives

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> taylor = np.ones((4, 1))                                    # 1 / (1 - s): every coefficient is 1
    >>> print(jets.apply_taylor_to_derivatives((3,), taylor)[:, 0].tolist())
    [1.0, 1.0, 2.0, 6.0]
    """
    order = contractions._read_order(order, 'apply_taylor_to_derivatives')
    _require_one_array(jets, 'apply', 'apply_taylor_to_derivatives', 'jets')
    _read_jet_axes(jets, tuple(n + 1 for n in order), 0, 0, 'apply_taylor_to_derivatives', 'jets')
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return _factorial_scaled(jets, order, False, xnp)
