"""K5 part S, step 1: masking by selection (K5_DESIGN_NOTE.md §3.1, §3.6; build notes S-1, S-4).

- ``sampling_variables._masked``: ``where(mask, x, 0)``, the zero of ``x``'s dtype, on ``x``'s own array module
  (prose §3, its docstring), the masks read as host bool (their AND; a 0/1 float mask ran under the product); the entry selection before the dtype and the cast, the held variables likewise; the exit
  by ``_mask_variable`` for every output, ``'w'`` included (the echo of probe and apply, entries' row).
- ``data_preparation.ut3_unscale_coordinates``: the scales, the Tucker supercore and the TT supercore selected with
  the masks and the shape it holds, before the cast (F3); scales still taken in both forms (R refuses ragged ones).
- Texts: the engine module's masking sentences (prose §3 "Junk in the padding is never read", the sentences about
  the forms left as they are: R's), the engine's ``'w'`` and ``held`` sentences, ``_masked``, ``_mask_variable``,
  ``jets._metric`` (prose §4), ``LeastSquaresOracle``'s sentence on the engine's masking (its first half; the second,
  about refusals, is R's), ``ut3_unscale_coordinates``' padding paragraph and return comments (prose §1, §4).
- ``tests/test_data_preparation.py`` (build notes S-1): ``test_packed_scales_are_the_ragged_ones`` (the rank padding
  is zero now, as note §5.2 words it) and ``test_equal_to_ragged_on_real_parts_with_exact_masks_and_garbage_in_the_
  padding`` (``out[1] is given[1]``: the TT supercore is selected now, F3; its real slots as given, its padding zero).

    python3 -B stepS1.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ------------------------------------------------------------------------------------------------ the engine
SV = 't3toolbox/backend/sampling_variables.py'
t = F[SV]

t = sub(t, '''def _masked(
        x:      NDArray,                    # (lead,) + stacks + core: lead d or d+1, the stacks ending in C
        spec:   typ.Tuple,                  # one (family, part) per trailing core axis
        masks:  typ.Dict[str, NDArray],     # the families
) -> NDArray:                               # x with its padding zero
    """``x`` times its masks, each a host array ``(lead,) + C + (size,)`` (``N``'s with no ``C``) placed on its axis,
    right-aligned against the stacks so that a ``W`` or ``K`` before ``C`` broadcasts."""
''', '''def _masked(
        x:      NDArray,                    # (lead,) + stacks + core: lead d or d+1, the stacks ending in C
        spec:   typ.Tuple,                  # one (family, part) per trailing core axis
        masks:  typ.Dict[str, NDArray],     # the families, host numpy
) -> NDArray:                               # x with its padding zero, by selection: x's dtype and array module
    """``where(mask, x, 0)``: the masks of ``spec``, each a host array ``(lead,) + C + (size,)`` (``N``'s with no
    ``C``) placed on its axis, right-aligned against the stacks so that a ``W`` or ``K`` before ``C`` broadcasts, and
    their AND formed on the host. The zero has ``x``'s dtype and the selection is made by ``x``'s own array module, so
    nothing is promoted or moved; nothing of the padding is read into an arithmetic operation (``inf`` and ``nan``
    there come out ``0``). No mask, no change."""
''', '_masked: signature and docstring')
t = sub(t, '''        mask = masks[family]
''', '''        mask = np.asarray(masks[family], dtype=bool)     # host bool, for the AND (a 0/1 float mask runs, as before)
''', '_masked: the masks read as host bool (the closer: a float mask ran under the product)')
t = sub(t, '''        total = mask if total is None else total * mask
    return x * total
''', '''        total = mask if total is None else total & mask
    xnp, _, _ = get_backend(False, is_jax_ndarray(x))
    x = xnp.asarray(x)
    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))
''', '_masked: the body')

t = sub(t, '''    """A variable, a block or a pair of blocks with its padding zero, by its table entry; a variable of no index or
    with no padded axis (the apply kind's ``z``, ``f``, the sums) as it is."""
    if name in ('g', 'JtJp', 'Kp'):
''', '''    """A variable, a block or a pair of blocks with its padding zero, by its table entry; ``'w'`` (the sample as read,
    or the entries kind's one-hot vectors) on ``N``; a variable of no index or with no padded axis (the apply kind's
    ``z``, ``f``, the sums) as it is."""
    if name == 'w':
        return _masked(value, _UNIFORM_MASKS['w'], setting.masks)
    if name in ('g', 'JtJp', 'Kp'):
''', '_mask_variable: w')
t = sub(t, '''    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq', 'w') or _table_name(name) not in _SHAPES:''',
        '''    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq') or _table_name(name) not in _SHAPES:''')

# the entry: selected before the dtype is chosen and anything is cast
t = sub(t, '''    floating = (read & set(inputs)) - _INTEGER_ARGUMENTS   # the integer index is neither counted nor cast
''', '''    floating = (read & set(inputs)) - _INTEGER_ARGUMENTS   # the integer index is neither counted nor cast
    if uniform:                                         # select once, before the dtype and the cast: every input by
        for name in floating:                           # the object it is defined at, a held variable by its table
            if name in ('y', 'full_weight') and kind != 'probe':     # apply's and entries' have no N edge
                continue
            if name in _UNIFORM_MASKS and inputs[name] is not None:  # None is ones; the block weight has no edge (no
                inputs[name] = _masked(inputs[name], _UNIFORM_MASKS[name], masks)    # entry in _UNIFORM_MASKS)
        for name in held_counted:
            held_values[name] = _mask_variable(name, held_values[name], setting)
''', 'the entry selection')
t = sub(t, '''    values.update({name: _cast(held_values[name], dtype, xnp) for name in held_counted})
    if uniform:                                         # mask once: every input by the object it is defined at,
        for name in floating:                           # a held variable by its table (padding is not a value)
            if name in ('y', 'full_weight') and kind != 'probe':     # apply's and entries' have no N edge
                continue
            if name == 'full_weight' and values[name] is None:
                continue                                # None is ones; the full weight always (its edge is N), the
                                                        # block weight never (no edge: no entry in _UNIFORM_MASKS)
            if name in _UNIFORM_MASKS:
                values[name] = _masked(values[name], _UNIFORM_MASKS[name], masks)
        for name in held_counted:
            values[name] = _mask_variable(name, values[name], setting)
''', '''    values.update({name: _cast(held_values[name], dtype, xnp) for name in held_counted})
''', 'the old masking after the cast')

# the exit: every output, the 'w' echo included
t = sub(t, '''    # 8. the return, aligned with want; on the uniform layout the core-shaped outputs re-masked
    out = tuple(sample if (name == 'w' and w_given) else values[name] for name in want)
    if uniform:
        out = tuple(value if (name == 'w' and w_given) else _mask_variable(name, value, setting)
                    for name, value in zip(want, out))
''', '''    # 8. the return, aligned with want; on the uniform layout every output selected, the 'w' echo included
    out = tuple(sample if (name == 'w' and w_given) else values[name] for name in want)
    if uniform:
        out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))
''', 'the exit')

# texts: the module docstring's masking sentences
t = sub(t, '''over them). The engine
masks once on entry, every input with the masks of the object it is defined at (``_UNIFORM_MASKS``): the stores with
their own; ``V``, ``H`` and ``Vc`` with the frame's variation masks; ``D_dot`` and ``L_dot`` with the frame's ``D`` and
``L`` masks, never the point's (a superset at TT slack); every Tucker-shaped input, the sample and probe's ``y``
with the shape mask on the mode axis ``N`` (the sample's jet axes untouched: their slots are coefficients), and
probe's full weight likewise (its edge is always ``N``; the block weight has no edge and is not masked); a held
variable with its table's masks (padding is not a value). The start values carry ones on the real slots of their end
bond only. The sample is packed''', '''over them).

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
ones on the real slots of their end bond only.
The sample is packed''', 'module docstring: the entry')
t = sub(t, '''leading ``d``, the terms with ``over_orders='scan'``; the whole steps act on the representation they are given. On
exit every output but a ``'w'`` the caller passed (returned as given, its padding included) is masked by its table
(``_mask_variable``): the variables and the blocks have exactly zero padding.
''', '''leading ``d``, the terms with ``over_orders='scan'``; the whole steps act on the representation they are given. On
exit every output is selected by its table (``_mask_variable``), **the** ``'w'`` **of probe and apply included** (the
sample as read, its padding zero): every output's padding is exactly ``0``.
''', 'module docstring: the exit')

# texts: the engine's docstring
t = sub(t, '''    wanted reads does not count either. For probe and apply the sample ``w``, when wanted, is returned as given; for
    entries ``w`` is a row of the graph (the one-hot vectors, reading ``index`` and ``D``), in the result dtype.
''', '''    wanted reads does not count either. For probe and apply the sample ``w``, when wanted, is returned as given, not
    cast (on the uniform layout its padding selected to zero); for entries ``w`` is a row of the graph (the one-hot
    vectors, reading ``index`` and ``D``), in the result dtype.
''', 'engine docstring: w')
t = sub(t, '''        Variables computed earlier at this frame and sample (on the uniform layout one array each, masked on entry).
''', '''        Variables computed earlier at this frame and sample (on the uniform layout one array each, its padding
        selected away on entry).
''', 'engine docstring: held')
F[SV] = t

# ------------------------------------------------------------------------------------------------ jets, fitting
JE = 't3toolbox/backend/jets.py'
F[JE] = sub(F[JE], "masking them is the caller's (the engine's, by a product; the oracle's, by selection).'''",
            "masking them is the caller's (the engine's and the oracle's, by selection).'''", '_metric')
FI = 't3toolbox/backend/fitting.py'
F[FI] = sub(F[FI], '''    selection; what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by a product. On a ragged
''', '''    selection; what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by selection too: junk in
    either padding, ``inf`` and ``nan`` included, reaches no output. On a ragged
''', 'LeastSquaresOracle')

# ------------------------------------------------------------------------------------------------ ut3_unscale_coordinates
DP = 't3toolbox/backend/data_preparation.py'
t = F[DP]
t = sub(t, '''        NDArray,                                        # tucker_supercore, shape=(d,)+C+(n,N): the last axis scaled
        NDArray,                                        # tt_supercore, as given
''', '''        NDArray,                                        # tucker_supercore, shape=(d,)+C+(n,N): the last axis scaled,
                                                        #   its padding zero
        NDArray,                                        # tt_supercore: its real slots as given, its padding zero
''', 'unscale: return comments')
t = sub(t, '''    The ranks do not change, so the masks, the shape and the TT supercore are returned as given.

    What holds in the padding. Beyond each mode's size ``Ni`` the scales are set to zero (from ``shape``,
    whatever a packed ``scales`` holds there), so the padding of the mode axis comes out zero whatever the
    supercore held, for ragged and for packed scales alike. The padding of the rank axis is multiplied like the
    rest: zero stays zero and garbage stays garbage, as the uniform contract allows. The real entries do not
    depend on any padding, of the supercore or of the packed scales.
''', '''    The ranks do not change: the masks and the shape are returned as given.

    **What holds in the padding.** The scales' padding (beyond each mode's size ``Ni``) and the Tucker supercore's
    (beyond its rank and its mode sizes, by the masks and the shape it holds) are selected away before anything is
    computed, so they may hold anything, ``inf`` and ``nan`` included, and the output's padding is exactly zero on
    both axes. The TT supercore is returned with its real slots as given and its padding selected to zero (the left
    bonds and the down mask): every padded slot of the output is zero. The real entries depend on no padding.
''', 'unscale: docstring')
t = sub(t, '''    tucker_supercore, tt_supercore, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
    d, N = tucker_supercore.shape[0], tucker_supercore.shape[-1]
    scales_dN = ut3_operations.pack_if_ragged(scales, N)
    dtype = _lowest_precision_dtype(xnp, tucker_supercore, scales_dN)
    mode_mask_dN = np.arange(N)[None, :] < np.asarray(shape)[:, None]                   # host: the real coordinates
    scales_dN = xnp.asarray(scales_dN, dtype=dtype) * mode_mask_dN                      # zero beyond each Ni
    scales_dCnN = scales_dN.reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    return xnp.asarray(tucker_supercore, dtype=dtype) * scales_dCnN, tt_supercore, shape, masks
''', '''    tucker_supercore, tt_supercore, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
    d, N = tucker_supercore.shape[0], tucker_supercore.shape[-1]
    scales_dN = ut3_operations.pack_if_ragged(scales, N)
    down, left = (np.asarray(mask, dtype=bool) for mask in masks)       # host: (d,)+C+(n,), (d+1,)+C+(r,)
    mode_mask_dN = np.arange(N)[None, :] < np.asarray(shape)[:, None]                   # host: the real coordinates
    mode_mask = mode_mask_dN.reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    scales_dN = _selected(scales_dN, mode_mask_dN)                                      # selected, then cast: junk in
    tucker_supercore = _selected(tucker_supercore, down[..., None] & mode_mask)         #   any padding is never read
    tt_supercore = _selected(tt_supercore, left[:-1, ..., None, None] & down[..., None, :, None]
                             & left[1:, ..., None, None, :])
    dtype = _lowest_precision_dtype(xnp, tucker_supercore, scales_dN)
    scales_dCnN = xnp.asarray(scales_dN, dtype=dtype).reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    return xnp.asarray(tucker_supercore, dtype=dtype) * scales_dCnN, tt_supercore, shape, masks


def _selected(
        x:     NDArray,                     # an array of the uniform layout
        mask:  NDArray,                     # HOST bool, broadcastable to x's shape
) -> NDArray:                               # x with its padding zero, by selection: x's dtype and array module
    \'\'\'``where(mask, x, 0)``, the zero of ``x``'s dtype, on ``x``'s own array module: nothing is promoted or moved,
    and nothing of the padding is read into an arithmetic operation (``inf`` and ``nan`` there come out ``0``).\'\'\'
    xnp, _, _ = get_backend(False, is_jax_ndarray(x))
    x = xnp.asarray(x)
    return xnp.where(mask, x, xnp.zeros((), dtype=x.dtype))
''', 'unscale: the body')
F[DP] = t

# ------------------------------------------------------------------------------------------------ the test S turns red
TD = 'tests/test_data_preparation.py'
F[TD] = sub(F[TD], '''                    # the docstring's statement: the mode padding comes out zero for packed scales too, whatever
                    # the supercore and the packed scales held there; within each Ni every entry, rank padding
                    # included, is the input's times the scale of its coordinate
                    for i, Ni in enumerate(data[2]):
                        self.assertFalse(out[0][i, ..., Ni:].any())
                        self.assertLessEqual(relerr(out[0][i, ..., :Ni], given[0][i, ..., :Ni] * packed[i, :Ni]), TOL)
''', '''                    # the docstring's statement: the mode padding comes out zero for packed scales too, whatever
                    # the supercore and the packed scales held there; within each Ni the real block (by the down
                    # mask) is the input's times the scale of its coordinate, and the rank padding is zero
                    down = np.asarray(data[3][0], dtype=bool)
                    for i, Ni in enumerate(data[2]):
                        self.assertFalse(out[0][i, ..., Ni:].any())
                        real = down[i][..., None]
                        expected = np.where(real, given[0][i, ..., :Ni] * packed[i, :Ni], 0.0)
                        self.assertLessEqual(relerr(out[0][i, ..., :Ni], expected), TOL)
                        self.assertFalse(np.where(real, 0.0, out[0][i, ..., :Ni]).any())
''', 'test_packed_scales_are_the_ragged_ones')

F[TD] = sub(F[TD], '''                    self.assertIs(out[1], given[1])                                     # the TT supercore as given
''', '''                    _, tt_real = _real_indicators(data)                                 # the TT supercore: its
                    real = tt_real == 1.0                                               #   real slots as given,
                    self.assertTrue(np.array_equal(out[1][real], given[1][real]))       #   its padding zero
                    self.assertFalse(out[1][~real].any())
''', 'test_equal_to_ragged_...: the TT supercore (F3)')

F.write()
