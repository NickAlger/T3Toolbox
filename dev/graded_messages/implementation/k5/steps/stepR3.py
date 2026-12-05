"""K5 part R, step 3: the rest of the library, then the deletions (K5_DESIGN_NOTE.md §3.6 to §3.8, D7, D8, D9;
k5/prose_edits.md §0 rows S1 to S3, B1, B2, O1, O2, W1; §1; §4).

- ``backend/data_preparation.py``: ``ut3_unscale_coordinates`` takes packed scales only (S1 to S3), its texts; imports
  ``packing``, not ``ut3_operations``.
- ``backend/uniform_fitting.py``: ``pack_batch`` packs a ragged batch only (B1, B2; ``N=None`` over its ragged
  members); ``pack_sample`` deleted; the texts.
- ``backend/fitting.py``: the oracle's sums on a uniform frame (O1 in ``_y_metric_y_terms``, O2 in ``query``); ``_W``
  (W1); the texts; ``ut3_operations`` not imported.
- ``t3toolbox/optimizers.py``: the translation's three ``unpack_vectors`` are ``packing``'s.
- the frontend: the six "any finite value" sentences and ``PackedVectors``' (build notes R-2); U6 deleted.
- ``backend/ut3_operations.py``: ``is_packed``, ``pack_if_ragged`` and the re-export of the packers deleted (no
  caller left in the library after this step; the tests' last uses go in step R5).

    python3 -B stepR3.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# -------------------------------------------------------------------------------------------------- data_preparation
DP = 't3toolbox/backend/data_preparation.py'
t = F[DP]
t = sub(t, '''import t3toolbox.backend.ut3_operations as ut3_operations
''', '''import t3toolbox.backend.packing as packing
''', 'dp: import')
t = sub(t, '''        scales:  typ.Union[typ.Sequence[NDArray], NDArray],     # len=d, elm_shape=(Ni,); or packed, shape=(d,N)
''', '''        scales:  NDArray,                               # packed, shape=(d,N): one scale per coordinate
''', 'dp: signature')
t = sub(t, '''    the scales of its mode, at all modes at once. ``scales`` is the ragged sequence that was given to
    :py:func:`rescale_coordinates`, or the same packed to ``(d, N)``.
''', '''    the scales of its mode, at all modes at once. ``scales`` is the ragged sequence that was given to
    :py:func:`rescale_coordinates`, packed: one array ``(d, N)`` (:py:func:`~t3toolbox.backend.packing.pack_vectors`
    ``(scales, N)``, ``N`` the supercore's width).
''', 'dp: the twin paragraph')
t = sub(t, '''    **``scales`` is not checked here.** Ragged scales of a wrong count or length fail when they are packed, or
    are packed wrongly; :py:func:`check_coordinate_scales` checks the ragged form (the ``unscale_coordinates``
    method of the tensor calls it).
''', '''    **What is checked.** ``scales`` is one array of shape ``(d, N)`` (a tuple or a list: a ``TypeError``; another
    shape: a ``ValueError``); its widths cannot be checked once packed: :py:func:`check_coordinate_scales` checks the
    ragged form first.
''', 'dp: what is checked')
t = sub(t, '''    scales: Sequence[NDArray] or NDArray
        ``len=d``, ``elm_shape=(Ni,)``; or one packed array of shape ``(d, N)``.
''', '''    scales: NDArray
        Packed, shape ``(d, N)``: one scale per coordinate.
''', 'dp: parameter scales')
t = sub(t, '''        ``(tucker_supercore, tt_supercore, shape, masks)``: the same tensor as a function of the original
        coordinates.

    See Also
''', '''        ``(tucker_supercore, tt_supercore, shape, masks)``: the same tensor as a function of the original
        coordinates.

    Raises
    ------
    TypeError
        If ``x`` is ragged or ``scales`` is not one array.
    ValueError
        If ``scales`` is not of shape ``(d, N)``.

    See Also
''', 'dp: Raises')
t = sub(t, '''    >>> import t3toolbox.backend.data_preparation as prep
    >>> import t3toolbox.backend.t3_constructors as t3_constructors
    >>> import t3toolbox.backend.t3_conversions as t3_conversions
    >>> import t3toolbox.backend.ut3_conversions as ut3_conversions
''', '''    >>> import t3toolbox.backend.data_preparation as prep
    >>> import t3toolbox.backend.packing as packing
    >>> import t3toolbox.backend.t3_constructors as t3_constructors
    >>> import t3toolbox.backend.t3_conversions as t3_conversions
    >>> import t3toolbox.backend.ut3_conversions as ut3_conversions
''', 'dp: example import')
t = sub(t, '''    >>> ux_original = prep.ut3_unscale_coordinates(ux, scales)
''', '''    >>> ux_original = prep.ut3_unscale_coordinates(ux, packing.pack_vectors(scales, N=6))
''', 'dp: example call')
t = sub(t, '''    tucker_supercore, tt_supercore, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
    d, N = tucker_supercore.shape[0], tucker_supercore.shape[-1]
    scales_dN = ut3_operations.pack_if_ragged(scales, N)
''', '''    if packing._form(x[0]) != 'packed':                 # the layer, in the words of the sampling twins'
        raise TypeError("ut3_unscale_coordinates is the uniform layer's function: x is a UniformTuckerTensorTrain's "
                        '.data (supercores); got a ragged one (tuples of cores); for a ragged tensor call '
                        't3_unscale_coordinates')
    tucker_supercore, tt_supercore, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
    d, N = tucker_supercore.shape[0], tucker_supercore.shape[-1]
    if packing._form(scales) != 'packed':               # one array, (d, N): its widths are not checked once packed
        raise TypeError('ut3_unscale_coordinates: scales is one packed array, (d, N) = %s, one scale per coordinate%s'
                        % ((d, N), packing._packed_refusal_end(scales, 'pack it with packing.pack_vectors(scales, N=%d)'
                                                               % N)))
    if tuple(np.shape(scales)) != (d, N):
        raise ValueError('ut3_unscale_coordinates: scales has shape %s; one scale per coordinate, packed: (d, N) = %s'
                         % (tuple(np.shape(scales)), (d, N)))
''', 'dp: S1 to S3')
t = sub(t, '''    scales_dN = _selected(scales_dN, mode_mask_dN)    ''', '''    scales_dN = _selected(scales, mode_mask_dN)       ''',
        'dp: the scales selected (its comment column kept)')
t = sub(t, '''    per coordinate. This is the form :py:func:`rescale_coordinates`, :py:func:`t3_unscale_coordinates` and
    :py:func:`ut3_unscale_coordinates` take. Refused:''', '''    per coordinate. This is the ragged form :py:func:`rescale_coordinates` and :py:func:`t3_unscale_coordinates`
    take (and, packed, :py:func:`ut3_unscale_coordinates`).
    Refused:''', 'dp: check_coordinate_scales')
F[DP] = t

# ---------------------------------------------------------------------------------------------------- uniform_fitting
UF = 't3toolbox/backend/uniform_fitting.py'
t = F[UF]
t = sub(t, ''':py:func:`pack_batch` (with :py:func:`pack_sample` and :py:func:`~t3toolbox.backend.packing.pack_vectors`) packs
the loop-invariant sample and data
of a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` ONCE, so the optimizers run fully packed -- no
per-matvec pack/unpack:''', ''':py:func:`pack_batch` packs the loop-invariant sample and data of a ragged
:py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` ONCE (with :py:func:`~t3toolbox.backend.packing.pack_vectors`
and :py:func:`~t3toolbox.backend.packing.pack_index`), so the optimizers run fully packed -- no per-matvec
pack/unpack:''', 'uf: module docstring')
t = sub(t, '''from t3toolbox.backend import packing
from t3toolbox.backend import ut3_operations
''', '''from t3toolbox.backend import packing
''', 'uf: imports')
t = sub(t, '''    'uniform_minimal',
    'pack_sample',
    'pack_batch',
''', '''    'uniform_minimal',
    'pack_batch',
''', 'uf: __all__')
t = sub(t, '''# Packing a batch. Packs the LOOP-INVARIANT sample + data ONCE (the input jets to the supercore mode width N; the
# probe y and full weight, d-lists -> packed (d,)+F+W+C+(N,) arrays), so the backend LocalModel/optimizers run FULLY
''', '''# Packing a batch. Packs a ragged batch's LOOP-INVARIANT sample and data ONCE (the input jets to the supercore mode
# width N; the probe y and full weight, d-lists -> packed (d,)+F+W+C+(N,) arrays; the entries index (d,)+W), so the
# backend LocalModel/optimizers run FULLY
''', 'uf: block comment')
start, end = t.index('def pack_sample('), t.index('def pack_batch(')
t = t[:start] + t[end:]
t = sub(t, '''def pack_batch(
        batch:  'bfit.LeastSquaresBatch',           # ragged (or already packed: kept)
        N:      typ.Optional[int] = None,           # the packed mode width; None = the largest mode size of the sample
) -> 'bfit.LeastSquaresBatch':                      # the sample of probe and apply, a probe y and full weight packed
    """Pack a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind and
    jet shape: the input jets with ``pack_if_ragged(sample, N, len_P=len(order))``, which brings each jet axis to its
    largest size across the modes by writing zero coefficients (data, not padding: an input jet is zero beyond its
    slots, O-45), and a probe ``y`` and full weight with :py:func:`~t3toolbox.backend.packing.pack_vectors`,
    the one packer (the ``d`` arrays of a probe object agree in everything but the edge), each to
    ``(d,)+F+W+C+(N,)`` with zero padding. The entries index is packed with
    :py:func:`~t3toolbox.backend.packing.pack_index`, ``(d,) + W`` (it has no edge, so nothing is padded and ``N`` does
    not apply). The data and the full weight of apply and entries (one array, no edge), the block weight (the same array
    on both layouts), the scale and the drawn indices are not packed. A packed sample, ``y`` or full weight is kept as
    it is. ``N=None`` is the largest mode size of a ragged sample (an entries batch is not padded, and a packed sample
    keeps its own width).

    **What raises**, a ``ValueError`` before anything is packed, naming the object and the mode: a probe batch whose
''', '''def pack_batch(
        batch:  'bfit.LeastSquaresBatch',           # ragged: every per-mode member a tuple or a list
        N:      typ.Optional[int] = None,           # the packed mode width; None = the largest mode size of its
                                                    #   ragged members
) -> 'bfit.LeastSquaresBatch':                      # the sample of probe and apply, a probe y and full weight packed;
                                                    #   an entries index packed
    """Pack a ragged :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind
    and jet shape: the input jets with :py:func:`~t3toolbox.backend.packing.pack_vectors` and ``len_P=len(order)``,
    which brings each jet axis to its largest size across the modes by writing zero coefficients (data, not padding:
    an input jet is zero beyond its slots, O-45), and a probe ``y`` and full weight with the same packer, each to
    ``(d,)+F+W+C+(N,)`` with zero padding; the entries index with :py:func:`~t3toolbox.backend.packing.pack_index`,
    ``(d,) + W`` (it has no edge: nothing is padded and ``N`` does not apply). The data and the full weight of apply
    and entries (one array, no edge), the block weight (the same array on both layouts), the scale and the drawn
    indices are not packed. ``N=None`` is the largest mode size of the batch's ragged members (the sample's, or
    ``y``'s, or the full weight's).

    **What raises**, before anything is packed: a ``TypeError`` for a member already packed (one array: the batch is
    packed once; a packed batch is not packed again), a ``ValueError`` for a batch with no per-mode member; and a
    ``ValueError`` naming the object and the mode for: a probe batch whose
''', 'uf: pack_batch, signature and docstring')
t = sub(t, '''    >>> print(pack_batch(LeastSquaresBatch('entries', (), index, np.zeros(2))).sample.tolist())     # packed: (d,) + W
    [[0, 3], [1, 4], [2, 5]]
    """
    kind, order = batch.kind, batch.order
    if kind == 'entries':                                   # nothing to pad: pack_index
        return dc.replace(batch, sample=pack_sample(kind, order, batch.sample, N))
    members = [('the sample', batch.sample)]
    if kind == 'probe':
        members += [('y', batch.y), ('the full weight', batch.full_weight)]
    ragged = [(name, value) for name, value in members if isinstance(value, (tuple, list))]
''', '''    >>> print(pack_batch(LeastSquaresBatch('entries', (), index, np.zeros(2))).sample.tolist())     # packed: (d,) + W
    [[0, 3], [1, 4], [2, 5]]

    A batch is packed once; a packed one is refused:

    >>> import t3toolbox.backend.packing as packing
    >>> pack_batch(LeastSquaresBatch('probe', (), packing.pack_vectors(ww, len_P=1), None))
    ... # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: pack_batch: packs a ragged batch, once: ...
    """
    kind, order = batch.kind, batch.order
    members = [('the sample', batch.sample)]
    if kind == 'probe':
        members += [('y', batch.y), ('the full weight', batch.full_weight)]
    ragged = [(name, value) for name, value in members if value is not None]
    for name, value in ragged:                              # a ragged batch, packed once
        if packing._form(value) != 'ragged':
            raise TypeError('pack_batch: packs a ragged batch, once: each per-mode member a tuple or a list of d '
                            'arrays; %s is %s' % (name, 'one array (packed already)' if is_ndarray(value)
                                                  else packing._given(value)))
    if not ragged:
        raise ValueError('pack_batch: this batch has no per-mode member (%s): there is nothing to pack'
                         % ('no sample, no y and no full weight' if kind == 'probe' else 'no sample'))
    if kind == 'entries':                                   # nothing to pad: pack_index
        return dc.replace(batch, sample=packing.pack_index(batch.sample))
''', 'uf: pack_batch, B1 and B2')
t = sub(t, '''    if N is None:
        N = (max(sizes['the sample']) if 'the sample' in sizes else int(np.shape(batch.sample)[-1]))
''', '''    if N is None:                                           # the largest mode size of the ragged members
        N = max(max(mode_sizes) for mode_sizes in sizes.values())
''', 'uf: pack_batch, N=None')
t = sub(t, '''    sample = pack_sample(kind, order, batch.sample, N)
    if kind != 'probe':
        return dc.replace(batch, sample=sample)
    y = None if batch.y is None else ut3_operations.pack_if_ragged(batch.y, N)
    full = None if batch.full_weight is None else ut3_operations.pack_if_ragged(batch.full_weight, N)
''', '''    sample = None if batch.sample is None else packing.pack_vectors(batch.sample, N, len_P=len(order))
    if kind != 'probe':
        return dc.replace(batch, sample=sample)
    y = None if batch.y is None else packing.pack_vectors(batch.y, N)
    full = None if batch.full_weight is None else packing.pack_vectors(batch.full_weight, N)
''', 'uf: pack_batch, the packers')
F[UF] = t

# ------------------------------------------------------------------------------------------------------------ fitting
FI = 't3toolbox/backend/fitting.py'
t = F[FI]
t = sub(t, '''import t3toolbox.backend.packing as packing
import t3toolbox.backend.ut3_operations as ut3_operations
''', '''import t3toolbox.backend.packing as packing
''', 'fitting: imports')
t = sub(t, '''        if form is None:
            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                            'whose first axis is the mode (packed); got %s' % packing._given(self.sample))
''', '''        if form is None:                                # the frontend's PackedVectors told its two ways back
            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                            'whose first axis is the mode (packed); got %s'
                            % ('a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'
                               if type(self.sample).__name__ == 'PackedVectors' else packing._given(self.sample)))
''', 'fitting: _W, W1')
t = sub(t, '''    array: a ``TypeError``); on a uniform frame a ragged object mode by mode against ``N_i``, a packed one whole against
    ``(d,) + F + W + C + (N,)``); the block weight''', '''    array: a ``TypeError``); on a uniform frame one packed array, whole against ``(d,) + F + W + C + (N,)`` (a tuple
    or a list: a ``TypeError`` naming ``pack_batch``));
    the block weight''', 'fitting: _y_metric_y_terms, docstring 1')
t = sub(t, '''    ragged ``y`` or full weight, once checked, is packed (``pack_if_ragged``, as the engine does), then both are masked
''', '''    ``y`` and the full weight are masked
''', 'fitting: _y_metric_y_terms, docstring 2')
t = sub(t, '''    N = int(np.shape(frame[0])[-1])
    packed = (d,) + F + W + C + (N,)
    for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
        ragged = isinstance(value, (tuple, list))           # check, then pack: a ragged object against its N_i
        _check_data_space(kind, value, per_mode if ragged else packed, m if ragged else 1 + m, size_one, what,
                            len(W), len(C), describe)
    y = _selected(ut3_operations.pack_if_ragged(y, N), mode_sizes, xnp)              # then mask, by selection
    full = None if full is None else _selected(ut3_operations.pack_if_ragged(full, N), mode_sizes, xnp)
''', '''    N = sampling_variables.frame_padded_width(frame)
    packed = (d,) + F + W + C + (N,)
    for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
        if value is not None and packing._form(value) != 'packed':     # the batch is packed once (pack_batch)
            raise TypeError('LeastSquaresOracle.query: on a uniform frame %s of the probe kind is one packed array, '
                            '(d,)+F+W+C+(N,)%s' % (what, packing._packed_refusal_end(
                                value, 'pack the batch once with uniform_fitting.pack_batch(batch, N=%d)' % N)))
        _check_data_space(kind, value, packed, 1 + m, size_one, what, len(W), len(C), describe)
    y = _selected(y, mode_sizes, xnp)                                   # then mask, by selection
    full = None if full is None else _selected(full, mode_sizes, xnp)
''', 'fitting: _y_metric_y_terms, O1')
t = sub(t, '''    either padding, ``inf`` and ``nan`` included, reaches no output. On a ragged
''', '''    either padding, ``inf`` and ``nan`` included, reaches no output. On a uniform frame the batch is packed
    (:py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`): a ragged sample, ``y`` or full weight is refused,
    whatever is asked. On a ragged
''', 'fitting: the oracle docstring')
t = sub(t, '''            if sampling_variables.frame_form(frame)[0] == 'ragged':     # the sample by the engine's rule, as for f
                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]))
''', '''            if sampling_variables.frame_form(frame)[0] == 'ragged':     # the sample by the engine's rule, as for f
                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]))
            else:
                sampling_variables._require_uniform_engine_arguments(batch.kind, frame, batch.sample, batch.order)
''', 'fitting: query, O2')
assert 'ut3_operations' not in t and 'pack_if_ragged' not in t, 'fitting: leftovers'
F[FI] = t

# --------------------------------------------------------------------------------------------------------- optimizers
OP = 't3toolbox/optimizers.py'
t = F[OP]
t = sub(t, '''import t3toolbox.backend.ut3_operations as ut3_operations
''', '''import t3toolbox.backend.packing as packing
''', 'optimizers: import')
t = sub(t, 'ut3_operations.unpack_vectors(', 'packing.unpack_vectors(', 'optimizers: the translation', count=3)
F[OP] = t

# ----------------------------------------------------------------------------------------------------------- frontend
UT = 't3toolbox/uniform_tucker_tensor_train.py'
t = F[UT]
t = sub(t, '''    with ``dataclasses.replace(v, array=new)``, which keeps the mode sizes. The padding is not checked: it may hold
    any finite value, which the uniform functions do not let reach a real entry (a non-finite value there is not
    guarded against); every ``PackedVectors`` the library returns has zeros there.
''', '''    with ``dataclasses.replace(v, array=new)``, which keeps the mode sizes. The padding is not checked: it may hold
    anything, ``inf`` and ``nan`` included, which the uniform functions do not let reach any entry of their result;
    every ``PackedVectors`` the library returns has zeros there.
''', 'uttt: PackedVectors')
t = sub(t, '''        ``(d, N)`` with this tensor's mode sizes and ``N`` (``PackedVectors.pack(scales, N=x.N)``); its padding may hold
        any finite value; it does not reach a real entry. The ranks and the masks stay. It calls
''', '''        ``(d, N)`` with this tensor's mode sizes and ``N`` (``PackedVectors.pack(scales, N=x.N)``); its padding may hold
        anything, ``inf`` and ``nan`` included; it does not reach any entry of the result. The ranks and the masks
        stay. It calls
''', 'uttt: unscale_coordinates, the padding')
t = sub(t, '''            If its mode sizes are not this tensor's ``shape``, its width not this tensor's ``N``, or its array not ``(d,
            N)`` (one scale per coordinate).
''', '''            If its mode sizes are not this tensor's ``shape`` or its width not this tensor's ``N``; or (from
            :py:func:`~t3toolbox.backend.data_preparation.ut3_unscale_coordinates`) its array is not ``(d, N)``.
''', 'uttt: unscale_coordinates, Raises')
t = sub(t, '''        if scales.ndim != 2:                                                                    # U6
            raise ValueError('%s: scales has shape %s; one scale per coordinate, packed (d, N)'
                             % (who, tuple(scales.shape)))
''', '', 'uttt: U6 deleted')
t = sub(t, '''        N=x.N)`` from the ragged input jets (with ``order=order`` when their jet sizes differ by mode). Its padding may
        hold any finite value; it does not reach a real entry. Precondition-free (exact for any cores).
''', '''        N=x.N)`` from the ragged input jets (with ``order=order`` when their jet sizes differ by mode). Its padding may
        hold anything, ``inf`` and ``nan`` included; it does not reach any entry of the result. Precondition-free
        (exact for any cores).
''', 'uttt: apply, the padding')
t = sub(t, '''        N=x.N)`` from the ragged input jets); its padding may hold any finite value; it does not reach a real entry. The
        result is''', '''        N=x.N)`` from the ragged input jets); its padding may hold anything, ``inf`` and ``nan`` included; it does not
        reach any entry of the result. The
        result is''', 'uttt: probe, the padding')
t = sub(t, '''        ``dataclasses.replace(z, array=...)`` of it), each refused as in :py:meth:`probe`; their padding may hold any
        finite value; it does not reach a real entry. See''', '''        ``dataclasses.replace(z, array=...)`` of it), each refused as in :py:meth:`probe`; their padding may hold
        anything, ``inf`` and ``nan`` included; it does not reach any entry of the result.
        See''',
        'uttt: probe_corewise_transpose, the padding')
F[UT] = t
UM = 't3toolbox/uniform_manifold.py'
t = F[UM]
t = sub(t, '''        ``N`` (its padding may hold any finite value; it does not reach a real entry); the result is a ``PackedVectors``
''', '''        ``N`` (its padding may hold anything, ``inf`` and ``nan`` included; it does not reach any entry of the
        result); the result is a ``PackedVectors``
''', 'um: probe, the padding')
t = sub(t, '''        padding may hold any finite value; it does not reach a real entry. ``sum_over_samples=True`` (default) sums the
''', '''        padding may hold anything, ``inf`` and ``nan`` included; it does not reach any entry of the result.
        ``sum_over_samples=True`` (default) sums the
''', 'um: probe_transpose, the padding')
F[UM] = t

# ---------------------------------------------------------------------------------------------------- ut3_operations
UO = 't3toolbox/backend/ut3_operations.py'
t = F[UO]
t = sub(t, '''``ut3_squash_tails``/``ut3_reverse``, stack/unstack + leaf structure, and the packing seam
(``is_packed``/``pack_if_ragged``) behind the
packedness-mirror convention (user-facing ops mirror the input's packedness). ``pack_vectors`` and ``unpack_vectors``
are :py:mod:`~t3toolbox.backend.packing`'s, re-exported here.
''', '''``ut3_squash_tails``/``ut3_reverse``, stack/unstack + leaf structure. The per-mode objects of the uniform layer
(packing, unpacking, the form reader) are :py:mod:`~t3toolbox.backend.packing`'s.
''', 'ut3_operations: module docstring')
t = sub(t, '''from t3toolbox.backend.packing import pack_vectors, unpack_vectors        # re-exported (__all__)
''', '', 'ut3_operations: the re-export')
t = sub(t, '''    'pack_vectors',
    'unpack_vectors',
    'is_packed',
    'pack_if_ragged',
''', '', 'ut3_operations: __all__')
start, end = t.index('def is_packed('), t.index('def ut3_unstack(')
t = t[:start] + t[end:]
for name in ('is_packed', 'pack_if_ragged', 'pack_vectors', 'unpack_vectors'):
    assert name not in t, ('ut3_operations: leftover', name)
F[UO] = t
F.write()
