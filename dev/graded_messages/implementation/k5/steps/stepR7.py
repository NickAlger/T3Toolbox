"""K5 part R, step 7: what part S handed to part R (K5_partS_HANDOVER.md §5; decisions 149, 151), answered by the
part R closer (2026-12-04). After R6.

- ``data_preparation.ut3_unscale_coordinates``: the parts of ``x`` read against the shapes its Tucker supercore gives,
  before anything is selected (decision 151 (b): masks of the wrong shape, a TT supercore of the wrong rank, or one
  given as a tuple, met numpy's broadcast error from the selection): rows S4 (a ``TypeError``) and S5 (a
  ``ValueError`` naming the part, the shape found and the shape due), added to k5/prose_edits.md §0 as the closer's;
  its docstring's "What is checked" and "Raises".
- ``sampling_variables._core_shapes``: the read of a tuple or a list core by core on the uniform layout (part S's C-3)
  goes. Every uniform path to it is closed by part R: ``_read_K`` and ``_check_stacks`` read each supercore whole
  in a branch of their own before their calls (R1), so their calls run on the ragged layout only; the one uniform
  call left is the sample's in ``_check_stacks`` (probe and apply), and the sample has passed
  ``_require_uniform_engine_arguments`` (one array, else a ``TypeError``) before. No other caller in the library or the
  tests (an ``ast``-free grep of both trees; the closer's reading in the build notes).
- The engine's module docstring: the reason for "select, then cast", corrected (decision 147, F-S1): the numbers
  would be the same cast first; what the order keeps out is a cast of the junk (a float64 ``1e200`` overflows in
  float32, with numpy's warning, which the cast test turns into a failure).
- ``tests/test_ragged_sequences.py::TestTheUniformBackend``: S4 and S5 row by row; a ``PackedVectors`` through the
  twins as the sample and as the ``c`` a transpose holds (rows E1, E5; decision 149); a number as the sample or a
  held ``Jp`` (decision 151 (a)): a 0-d array the engine's ``ValueError``, a Python float the reader's ``TypeError``
  (``new_tests/partR_closer.py.txt``).

    python3 -B stepR7.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_tests'

# ------------------------------------------------------------------------------------------------- data_preparation
DP = 't3toolbox/backend/data_preparation.py'
t = F[DP]
t = sub(t, '''    **What is checked.** ``scales`` is one array of shape ``(d, N)`` (a tuple or a list: a ``TypeError``; another
    shape: a ``ValueError``); its widths cannot be checked once packed: :py:func:`check_coordinate_scales` checks the
    ragged form first.
''', '''    **What is checked.** ``x`` is a uniform tensor's ``.data``: its TT supercore one array (a ``TypeError``), and
    the TT supercore, the mode sizes and the two masks of the shapes its Tucker supercore gives (a ``ValueError``
    naming the part). ``scales`` is one array of shape ``(d, N)`` (a tuple or a list: a ``TypeError``; another shape:
    a ``ValueError``); its widths cannot be checked once packed: :py:func:`check_coordinate_scales` checks the ragged
    form first.
''', 'dp: what is checked')
t = sub(t, '''    TypeError
        If ``x`` is ragged or ``scales`` is not one array.
    ValueError
        If ``scales`` is not of shape ``(d, N)``.
''', '''    TypeError
        If ``x`` is ragged, or its TT supercore or ``scales`` is not one array.
    ValueError
        If a part of ``x`` does not have the shape its Tucker supercore gives, or ``scales`` is not of shape
        ``(d, N)``.
''', 'dp: raises')
t = sub(t, '''    tucker_supercore, tt_supercore, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
''', '''    tucker_supercore, tt_supercore, shape, masks = x
    # The parts of x against the shapes its Tucker supercore gives, before anything is selected.
    B_shape, G_shape = tuple(np.shape(tucker_supercore)), tuple(np.shape(tt_supercore))
    if len(B_shape) < 3:
        raise ValueError('ut3_unscale_coordinates: x[0] (the Tucker supercore) has shape %s; (d,)+C+(n,N), at least '
                         '3 axes, is expected' % (B_shape,))
    if packing._form(tt_supercore) != 'packed':
        raise TypeError('ut3_unscale_coordinates: x[1] (the TT supercore) is one array, (d,)+C+(r,n,r); got %s'
                        % packing._given(tt_supercore))
    d, C, n, r = B_shape[0], B_shape[1:-2], B_shape[-2], (G_shape[-1] if G_shape else 0)
    for part, got, due, expected in (
            ('x[1] (the TT supercore)', G_shape, '(d,)+C+(r,n,r)', (d,) + C + (r, n, r)),
            ('x[2] (the mode sizes)', tuple(np.shape(shape)), '(d,)', (d,)),
            ('x[3][0] (the Tucker edge mask)', tuple(np.shape(masks[0])), '(d,)+C+(n,)', (d,) + C + (n,)),
            ('x[3][1] (the TT edge mask)', tuple(np.shape(masks[1])), '(d+1,)+C+(r,)', (d + 1,) + C + (r,))):
        if got != expected:
            raise ValueError("ut3_unscale_coordinates: %s has shape %s; %s = %s is expected (d, C and n read off the "
                             "Tucker supercore x[0], of shape %s; r off the TT supercore's last axis)"
                             % (part, got, due, expected, B_shape))
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
''', 'dp: the parts of x')
F[DP] = t

# ------------------------------------------------------------------------------------------------- sampling_variables
SV = 't3toolbox/backend/sampling_variables.py'
t = F[SV]
t = sub(t, '''    the ragged layout; on the uniform one the supercore read whole, once (its slices share one shape, named as slice
    0), so that no read is a slice per mode. A tuple or a list of cores is read core by core on either layout (its
    cores may differ in shape: the check then names the first bad one).\'\'\'
    if uniform and not isinstance(cores, (tuple, list)):
        return [(0, tuple(np.shape(cores))[1:])]
''', '''    the ragged layout; on the uniform one the supercore read whole, once (its slices share one shape, named as slice
    0), so that no read is a slice per mode. On the uniform layout only one array reaches here: a tuple or a list
    is refused on entry (:py:func:`_require_uniform_engine_arguments`).\'\'\'
    if uniform:
        return [(0, tuple(np.shape(cores))[1:])]
''', 'sv: _core_shapes')
t = sub(t, '''what it discards, where a product by the mask would make ``0 * inf`` a ``nan``. (The rest of the uniform library
masks by a product: the padding of the cores of a uniform tensor must be finite there.) The start values carry
ones on the real slots of their end bond only. The entries kind's numpy index outside ``[-N_i, N_i)`` raises an
''', '''what it discards, where a product by the mask would make ``0 * inf`` a ``nan``. Selecting before the cast keeps the
junk out of the cast as well: cast first, the numbers would be the same (the selection would discard what the cast
made of the junk), but a float64 ``1e200`` cast to float32 overflows, with numpy's warning. (The rest of the uniform
library masks by a product: the padding of the cores of a uniform tensor must be finite there.) The start values
carry ones on the real slots of their end bond only. The entries kind's numpy index outside ``[-N_i, N_i)`` raises an
''', 'sv: the reason for select, then cast')
F[SV] = t

# ------------------------------------------------------------------------------------------------ test_ragged_sequences
RS = 'tests/test_ragged_sequences.py'
t = F[RS]
t = sub(t, '''    # -------------------------------------------------------------------- pack_batch, the oracle, the batch: B, O, W
''', (NEW / 'partR_closer.py.txt').read_text().rstrip('\n') + '''

    # -------------------------------------------------------------------- pack_batch, the oracle, the batch: B, O, W
''', "rs: the closer's rows")
F[RS] = t

F.write()
