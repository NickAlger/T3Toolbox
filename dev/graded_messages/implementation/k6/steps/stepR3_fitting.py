"""K6 part R, step 3: t3toolbox/fitting.py (K6_DESIGN_NOTE.md §1, §3, §7.1 part R; prose_edits.md §3).

The replacements of the designer's prototype ``k6/proto_edit_R.py``, its function ``fitting``, verbatim (each
old text asserted exactly once, in memory; nothing written if one fails).

    python3 -B stepR3_fitting.py TREE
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


fitting(sys.argv[1])
# Decision 163 (3), after the design's sign-off: both faces read the form of the sample's members before their widths
# (a number in the sample raised a raw IndexError), through one private reader, _sample_widths; a row of the table.
P = 't3toolbox/fitting.py'
t = F[P]
t = sub(t, """    another mode's scales on a coincidence of sizes. The sample is read first, so a single array or a
    ``PackedVectors`` there is refused before any width is read off it (its ``.unpack()`` is the ragged form). The
    checks are structural, so they are made always: in safe and in unsafe mode, and under ``jax.jit`` (shapes are
    static). No value is checked: a zero scale passes.
""", """    another mode's scales on a coincidence of sizes. The sample is read first, so a single array or a
    ``PackedVectors`` there is refused before any width is read off it (its ``.unpack()`` is the ragged form), and so
    is a member with no axis to read a width from (a number: a ``ValueError``). The checks are structural, so they are
    made always: in safe and in unsafe mode, and under ``jax.jit`` (shapes are static). No value is checked: a zero
    scale passes.
""", '163 (3): the probe face, the sentence on what is read first')
t = sub(t, """        If ``scales`` is not one vector of ``Ni`` scales per mode, ``y`` has another count than the sample, or an array
        of ``y`` another mode size; or (from the backend function) a jet shape entry is negative, ``sample`` has no
        mode, or an array of ``y`` does not lead with ``F`` exactly and then have a mode axis.
""", """        If a member of ``sample`` has no axis, ``scales`` is not one vector of ``Ni`` scales per mode, ``y`` has
        another count than the sample, or an array of ``y`` another mode size; or (from the backend function) a jet
        shape entry is negative, ``sample`` has no mode, or an array of ``y`` does not lead with ``F`` exactly and then
        have a mode axis.
""", '163 (3): the probe face, Raises')
t = sub(t, """        If ``scales`` is not one vector of ``Ni`` scales per mode; or (from the backend function) a jet shape entry is
        negative, ``sample`` has no mode, or ``y`` does not lead with ``F`` exactly.
""", """        If a member of ``sample`` has no axis, or ``scales`` is not one vector of ``Ni`` scales per mode; or (from the
        backend function) a jet shape entry is negative, ``sample`` has no mode, or ``y`` does not lead with ``F``
        exactly.
""", '163 (3): the apply face, Raises')
t = sub(t, """    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it
    widths = tuple(np.shape(w_PWo)[-1] for w_PWo in sample)
""", """    widths = _sample_widths(sample, name)                               # the form first: the widths are read off it
""", '163 (3): the probe face reads the members first')
t = sub(t, """    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it
    backend_preparation.check_coordinate_scales(scales, tuple(np.shape(w_PWo)[-1] for w_PWo in sample))
""", """    backend_preparation.check_coordinate_scales(scales, _sample_widths(sample, name))   # the sample's form first
""", '163 (3): the apply face reads the members first')
t = sub(t, """

def probe_rescale_coordinates(
""", """

def _sample_widths(
        sample:  typ.Sequence[NDArray],    # the input jets ww: len=d, elm_shape=F_in_i+W+(Ni,)
        name:    str,                      # the calling function, for the messages
) -> typ.Tuple[int, ...]:                  # (N_0, ..., N_{d-1}): the last axis of each member
    \"\"\"The mode sizes read off a ragged sample, its form first: the container (``jets._require_ragged``: a single
    array names :py:func:`~t3toolbox.backend.packing.unpack_vectors`, a ``PackedVectors`` its ``.unpack()``), then
    each member's axis (a member with none, a number, has no width to read: a ``ValueError``).\"\"\"
    backend_jets._require_ragged(sample, name, 'sample')
    for i, w_PWo in enumerate(sample):
        if np.ndim(w_PWo) == 0:
            raise ValueError('%s: sample (mode %d) has shape (); an input jet has at least one axis, its mode edge last'
                             % (name, i))
    return tuple(np.shape(w_PWo)[-1] for w_PWo in sample)


def probe_rescale_coordinates(
""", '163 (3): the reader')
F[P] = t
F.write()
