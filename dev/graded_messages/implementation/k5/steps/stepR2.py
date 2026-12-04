"""K5 part R, step 2: the twins take packed only and stop mirroring (K5_DESIGN_NOTE.md §3.4, D14; k5/prose_edits.md
§0 row T1, §1 the twins' signatures, §2 their texts).

- ``backend/ut3_sampling.py`` (13 functions) and ``backend/utv_sampling.py`` (6): each checks its layer first
  (``sampling_variables._require_layout(x, 'uniform', ...)``, naming the ragged twin); a probe result is the packed
  array; ``c`` is held as given; the ``Vectors`` alias and the import of ``ut3_operations`` go.

    python3 -B stepR2.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
WW_OLD = '''Vectors,                      # input jets: P_in_i⊗V_i, len=d, F_in_i+W+(Ni,); or packed
                                                         #   (d,)+F_in+W+(N,)
'''
WW_NEW = '''NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
'''
INDEX_OLD = 'NDArray,                      # index^d, shape=(d,)+W, int: the grid points\n'
INDEX_NEW = 'NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)\n'


def layer(obj, name, twin):
    '''The layer check of a twin, first in its body: one line, or two where one passes 120 columns.'''
    line = "    sampling_variables._require_layout(%s, 'uniform', '%s', '%s')\n" % (obj, name, twin)
    if len(line) <= 121:
        return line
    return ("    sampling_variables._require_layout(%s, 'uniform', '%s',\n%s'%s')\n"
            % (obj, name, ' ' * len('    sampling_variables._require_layout('), twin))


# ------------------------------------------------------------------------------------------------------- ut3_sampling
US = 't3toolbox/backend/ut3_sampling.py'
t = F[US]
start, end = t.index('"""Uniform plain-layer sampling'), t.index('import typing as typ\n')
t = t[:start] + '''"""Uniform plain-layer sampling: probe/apply/entries on ut3 data, their corewise derivative, transpose and
Hessian, and the full sum.

Grouped by OBJECT type, deliberately asymmetric with the ragged by-sampling-type modules
(``docs/naming_conventions.md``). The twins of the ragged sampling functions (``ut3_probe``, ``ut3_apply``,
``ut3_entries`` and their ``*_corewise_tangent``, ``*_corewise_transpose``, ``*_corewise_hessian``) take the
ragged functions' signatures, with ``x`` the uniform point's ``.data`` and every per-mode argument packed: the input
jets one array ``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array
``(d,)+F+W+[K]+C+(N,)``, ``N`` the supercores' padded width
(:py:func:`~t3toolbox.backend.sampling_variables.frame_padded_width`). Each is one call of the engine
(:py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`) and returns the packed form: a probe result is
one array, its padding exactly zero. A ragged point is refused, naming the ragged twin; a ragged per-mode argument is
refused by the engine, naming the packer. The workflow of a backend user: check the ragged data
(:py:mod:`~t3toolbox.backend.packing`'s checkers), pack once (:py:func:`~t3toolbox.backend.packing.pack_vectors`,
:py:func:`~t3toolbox.backend.packing.pack_index`), sample here, unpack a probe result with
:py:func:`~t3toolbox.backend.packing.unpack_vectors` and the mode sizes ``x[2]``. The padding of a per-mode argument
may hold anything, ``inf`` and ``nan`` included: the engine selects it away on entry, before any arithmetic. **A
packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no error and
read wrongly (its slots beyond a mode's size are dropped, a missing one is read as zero). Keep that precondition:
check the ragged data first (:py:mod:`~t3toolbox.backend.packing`'s checkers, against
:py:func:`~t3toolbox.backend.sampling_variables.frame_shape`), or use the frontend's ``PackedVectors``, which carries
them and is checked.
"""
''' + t[end:]
t = sub(t, '''import t3toolbox.backend.ut3_operations as ut3_operations
import t3toolbox.backend.sampling_variables as sampling_variables
''', '''import t3toolbox.backend.sampling_variables as sampling_variables
''', 'ut3: imports')
t = sub(t, '''UT3Data = typ.Tuple[NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray]]
Vectors = typ.Union[typ.Sequence[NDArray], NDArray]   # one vector per mode: ragged, len=d; or packed, (d,)+...+(N,)
''', '''UT3Data = typ.Tuple[NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray]]
''', 'ut3: Vectors')
t = sub(t, WW_OLD, WW_NEW, 'ut3: ww', count=8)
t = sub(t, INDEX_OLD, INDEX_NEW, 'ut3: index', count=4)

# ut3_entries
t = sub(t, '''    :py:func:`~t3toolbox.backend.entries.t3_entries`, one call of the engine on ``x`` wanting ``z``."""
    (z,) = sampling_variables.sampling_variables('entries', x, index, ('z',))
''', '''    :py:func:`~t3toolbox.backend.entries.t3_entries`, one call of the engine on ``x`` wanting ``z``. ``index`` is one
    integer array ``(d,) + W`` (numpy's multi-index packed: :py:func:`~t3toolbox.backend.packing.pack_index`)."""
''' + layer('x', 'ut3_entries', 'entries.t3_entries') + '''    (z,) = sampling_variables.sampling_variables('entries', x, index, ('z',))
''', 'ut3_entries')
# ut3_apply
t = sub(t, '''    :py:func:`~t3toolbox.backend.apply.t3_apply`, one call of the engine on ``x`` wanting ``z`` (ragged or packed
    ``ww``; the output is one array per sample either way)."""
''', '''    :py:func:`~t3toolbox.backend.apply.t3_apply`, one call of the engine on ``x`` wanting ``z`` (``ww`` packed; one
    array per sample comes out)."""
''' + layer('x', 'ut3_apply', 'apply.t3_apply'), 'ut3_apply')
# ut3_probe
t = sub(t, ''') -> Vectors:                               # z: P⊗V_i*, MIRRORS ww: len=d, F+W+C+(Ni,); or packed
    """Probe a uniform Tucker tensor train (all modes but one contracted, for each mode in turn): the uniform twin of
    :py:func:`~t3toolbox.backend.probing.t3_probe`, one call of the engine on ``x`` wanting ``z``. **Mirrors** the
    sample's form: a ragged ``ww`` gives a ``len=d`` tuple sliced to the real widths, a packed ``ww`` the packed
    array (zero padding). The engine packs a ragged ``ww`` (``len_P=len(order)``) and masks on entry and exit."""
    ragged_in = not ut3_operations.is_packed(ww)
    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order)
    return ut3_operations.unpack_vectors(z, x[2]) if ragged_in else z
''', ''') -> NDArray:                               # z: P⊗V_i*, packed (d,)+F+W+C+(N,), zero padding
    """Probe a uniform Tucker tensor train (all modes but one contracted, for each mode in turn): the uniform twin of
    :py:func:`~t3toolbox.backend.probing.t3_probe`, one call of the engine on ``x`` wanting ``z``. ``ww`` is packed,
    and so is the result, its padding exactly zero: :py:func:`~t3toolbox.backend.packing.unpack_vectors` with
    ``x[2]`` gives the ragged twin's ``d`` arrays."""
''' + layer('x', 'ut3_probe', 'probing.t3_probe') + '''    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order)
    return z
''', 'ut3_probe')
# ut3_full_sum
t = sub(t, '''def ut3_full_sum(
        data: UT3Data,
) -> NDArray:  # shape=stack_shape (scalar if unstacked) -- sum over ALL physical modes
    """Sum the represented dense tensor over all physical modes: ``apply`` with all-ones vectors (the
    masked supercore's padding is zero, so ones over ``N`` sum only the real ``Ni``)."""
''', '''def ut3_full_sum(
        data:              UT3Data,                      # the point: its .data (B, G, shape, masks), stack C
) -> NDArray:                               # shape=C (a numpy scalar unstacked): the sum over ALL physical modes
    """Sum the represented dense tensor over all physical modes: ``apply`` with all-ones vectors (the engine selects
    the ones' padding away, so ones over ``N`` sum only the real ``Ni``)."""
''' + layer('data', 'ut3_full_sum', 't3_operations.t3_sum'), 'ut3_full_sum')
# the block comment above the transposes
t = sub(t, '''# return -- with their padding exactly zero: the engine masks every input on entry and every output on exit.
''', '''# return -- with their padding exactly zero: the engine selects every input's padding away on entry and every
# output's on exit.
''', 'ut3: the block comment')
# the corewise tangents
t = sub(t, '''    so their padding is never read."""
    (Jp,) = sampling_variables.sampling_variables('apply', x, ww, ('Jp',), order=order,
''', '''    so their padding is never read."""
''' + layer('x', 'ut3_apply_corewise_tangent', 'apply.t3_apply_corewise_tangent')
        + '''    (Jp,) = sampling_variables.sampling_variables('apply', x, ww, ('Jp',), order=order,
''', 'ut3_apply_corewise_tangent')
t = sub(t, '''    masks, so their padding is never read."""
    (Jp,) = sampling_variables.sampling_variables('entries', x, index, ('Jp',),
''', '''    masks, so their padding is never read."""
''' + layer('x', 'ut3_entries_corewise_tangent', 'entries.t3_entries_corewise_tangent')
        + '''    (Jp,) = sampling_variables.sampling_variables('entries', x, index, ('Jp',),
''', 'ut3_entries_corewise_tangent')
t = sub(t, ''') -> Vectors:                               # J x_dot: P⊗V_i*, MIRRORS ww: len=d, F+W+K+C+(Ni,); or packed
''', ''') -> NDArray:                               # J x_dot: P⊗V_i*, packed (d,)+F+W+K+C+(N,), zero padding
''', 'ut3_probe_corewise_tangent: return')
t = sub(t, '''    so their padding is never read. **Mirrors** the sample's form, as :py:func:`ut3_probe`."""
    ragged_in = not ut3_operations.is_packed(ww)
    (Jp,) = sampling_variables.sampling_variables('probe', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions)
    return ut3_operations.unpack_vectors(Jp, x[2]) if ragged_in else Jp
''', '''    so their padding is never read. Packed in, packed out, as :py:func:`ut3_probe`."""
''' + layer('x', 'ut3_probe_corewise_tangent', 'probing.t3_probe_corewise_tangent')
        + '''    (Jp,) = sampling_variables.sampling_variables('probe', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions)
    return Jp
''', 'ut3_probe_corewise_tangent')
# the corewise transposes
t = sub(t, '''    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with ``c`` held as ``Jp``; the output is
    masked by the point's masks."""
    held = sampling_variables.HeldVariables(Jp=c)
    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('JtJp',), order=order, held=held,
''', '''    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with ``c`` held as ``Jp``; the output is
    masked by the point's masks."""
''' + layer('x', 'ut3_apply_corewise_transpose', 'apply.t3_apply_corewise_transpose')
        + '''    held = sampling_variables.HeldVariables(Jp=c)
    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('JtJp',), order=order, held=held,
''', 'ut3_apply_corewise_transpose')
t = sub(t, '''    is masked by the point's masks."""
    held = sampling_variables.HeldVariables(Jp=c)
    (blocks,) = sampling_variables.sampling_variables('entries', x, index, ('JtJp',), held=held,
''', '''    is masked by the point's masks."""
''' + layer('x', 'ut3_entries_corewise_transpose', 'entries.t3_entries_corewise_transpose')
        + '''    held = sampling_variables.HeldVariables(Jp=c)
    (blocks,) = sampling_variables.sampling_variables('entries', x, index, ('JtJp',), held=held,
''', 'ut3_entries_corewise_transpose')
t = sub(t, '''        c:                 Vectors,                      # P*⊗V_i, len=d, F+W+[K]+C+(Ni,); or packed
''', '''        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+[K]+C+(N,)
''', 'ut3_probe_corewise_transpose: c')
t = sub(t, '''    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with ``c`` held as ``Jp`` (a ragged ``c``
    packed here); the output is masked by the point's masks."""
    held = sampling_variables.HeldVariables(Jp=ut3_operations.pack_if_ragged(c, x[0].shape[-1]))
''', '''    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with ``c`` held as ``Jp`` (``ww`` and
    ``c`` packed); the output is masked by the point's masks."""
''' + layer('x', 'ut3_probe_corewise_transpose', 'probing.t3_probe_corewise_transpose')
        + '''    held = sampling_variables.HeldVariables(Jp=c)
''', 'ut3_probe_corewise_transpose')
# the two-holes
t = sub(t, '''        c:                 Vectors,                      # P*⊗V_i, len=d, F+W+C+(Ni,); or packed
''', '''        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+C+(N,)
''', 'ut3_probe_corewise_hessian: c')
t = sub(t, '''    metric, as there). ``theta`` is masked with its masks, ``theta_hat`` with the SAME masks, ``c`` / ``ww`` packed to
    ``N``, and the output re-masked; per stack element the real block is the ragged two-hole of the real blocks,
''', '''    metric, as there). ``theta`` is masked with its masks, ``theta_hat`` with the SAME masks, ``c`` and ``ww``
    packed, and the output re-masked; per stack element the real block is the ragged two-hole of the real blocks,
''', 'ut3_probe_corewise_hessian: docstring')
t = sub(t, '''    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.probing as t3p
''', '''    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.packing as packing
    >>> import t3toolbox.backend.probing as t3p
''', 'ut3_probe_corewise_hessian: example import')
t = sub(t, '''    >>> KB, KG = ut3s.ut3_probe_corewise_hessian(u, ww, zt, dirty)
''', '''    >>> KB, KG = ut3s.ut3_probe_corewise_hessian(u, packing.pack_vectors(ww, N=6), packing.pack_vectors(zt, N=6), dirty)
''', 'ut3_probe_corewise_hessian: example call')
t = sub(t, '''    held = sampling_variables.HeldVariables(r=ut3_operations.pack_if_ragged(c, x[0].shape[-1]))
''', layer('x', 'ut3_probe_corewise_hessian', 'probing.t3_probe_corewise_hessian') + '''    held = sampling_variables.HeldVariables(r=c)
''', 'ut3_probe_corewise_hessian')
t = sub(t, '''    masked with ``theta``'s masks, ``ww`` packed, the output re-masked), as :py:func:`ut3_probe_corewise_hessian`."""
    held = sampling_variables.HeldVariables(r=c)
''', '''    masked with ``theta``'s masks, ``ww`` packed, the output re-masked), as :py:func:`ut3_probe_corewise_hessian`."""
''' + layer('x', 'ut3_apply_corewise_hessian', 'apply.t3_apply_corewise_hessian') + '''    held = sampling_variables.HeldVariables(r=c)
''', 'ut3_apply_corewise_hessian')
t = sub(t, '''    """The uniform twin of :py:func:`~t3toolbox.backend.entries.t3_entries_corewise_hessian` (``index`` unpacked -- the
    one-hot vectors are built packed inside the kernel), as :py:func:`ut3_apply_corewise_hessian`."""
    held = sampling_variables.HeldVariables(r=c)
''', '''    """The uniform twin of :py:func:`~t3toolbox.backend.entries.t3_entries_corewise_hessian` (``index`` one integer
    array ``(d,) + W``; the one-hot vectors are never formed: the kernel gathers and scatters columns), as
    :py:func:`ut3_apply_corewise_hessian`."""
''' + layer('x', 'ut3_entries_corewise_hessian', 'entries.t3_entries_corewise_hessian') + '''    held = sampling_variables.HeldVariables(r=c)
''', 'ut3_entries_corewise_hessian')
assert 'Vectors' not in t.replace('PackedVectors', '') and 'ut3_operations' not in t, 'ut3: leftovers'
assert t.count("_require_layout(") == 13, 'ut3: 13 layer checks'
F[US] = t

# ------------------------------------------------------------------------------------------------------- utv_sampling
VS = 't3toolbox/backend/utv_sampling.py'
t = F[VS]
t = sub(t, '''The uniform mirror of the ragged ``T3Tangent`` sampling frontend. The functions ``utv_{probe,apply,entries}`` and
their transposes take the ragged ``tv_*`` signatures and are one call of the engine
(:py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`) on the frame's six elements: the engine masks
the frame and **the variations with the frame's masks** (the variations' own masks are not read; a uniform
tangent's variation masks are the frame's gauge masks), packs the sample, and masks every output; ``utv_probe``
mirrors the sample's form.
''', '''The uniform mirror of the ragged ``T3Tangent`` sampling frontend. The functions ``utv_{probe,apply,entries}`` and
their transposes take the ragged ``tv_*`` signatures, with every per-mode argument packed (the input jets one array
``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array ``(d,)+F+W+[K]+C+(N,)``),
and are one call of the engine (:py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`) on the frame's
six elements: the engine selects away the padding of the frame, of **the variations, with the frame's masks** (the
variations' own masks are not read; a uniform tangent's variation masks are the frame's gauge masks) and of the
sample, and of every output. A ragged frame is refused, naming the ragged twin; ``utv_probe`` returns the packed
form. **A packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no
error and read wrongly; check the ragged data first (:py:mod:`~t3toolbox.backend.packing`'s checkers), or use the
frontend's ``PackedVectors``, which carries them and is checked.
''', 'utv: module docstring')
t = sub(t, '''import t3toolbox.backend.ut3_operations as ut3_operations
import t3toolbox.backend.sampling_variables as sampling_variables
from t3toolbox.backend.common import *

Vectors = typ.Union[typ.Sequence[NDArray], NDArray]   # one vector per mode: ragged, len=d; or packed, (d,)+...+(N,)

''', '''import t3toolbox.backend.sampling_variables as sampling_variables
from t3toolbox.backend.common import *

''', 'utv: imports, Vectors')
t = sub(t, WW_OLD, WW_NEW, 'utv: ww', count=4)
t = sub(t, INDEX_OLD, INDEX_NEW, 'utv: index', count=2)
t = sub(t, ''') -> Vectors:                               # Jp: P⊗V_i*, MIRRORS ww: len=d, F+W+K+C+(Ni,); or packed
''', ''') -> NDArray:                               # Jp: P⊗V_i*, packed (d,)+F+W+K+C+(N,), zero padding
''', 'utv_probe: return')
t = sub(t, '''    uniform tangent's variation masks are derived from its frame's; their own are not read). **Mirrors** the
    sample's form: ragged ``ww`` in, ``len=d`` tuple out; packed in, packed out."""
    ragged_in = not ut3_operations.is_packed(ww)
    (Jp,) = sampling_variables.sampling_variables('probe', frame, ww, ('Jp',), order=order,
                                                   variations=tuple(variations[:2]))
    return ut3_operations.unpack_vectors(Jp, frame[4]) if ragged_in else Jp
''', '''    uniform tangent's variation masks are derived from its frame's; their own are not read). ``ww`` is packed, and
    so is the result, its padding exactly zero."""
''' + layer('frame', 'utv_probe', 'probing.tv_probe') + '''    (Jp,) = sampling_variables.sampling_variables('probe', frame, ww, ('Jp',), order=order,
                                                   variations=tuple(variations[:2]))
    return Jp
''', 'utv_probe')
t = sub(t, '''    uniform tangent's variation masks are derived from its frame's; their own are not read)."""
    (Jp,) = sampling_variables.sampling_variables('apply', frame, ww, ('Jp',), order=order,
''', '''    uniform tangent's variation masks are derived from its frame's; their own are not read)."""
''' + layer('frame', 'utv_apply', 'apply.tv_apply') + '''    (Jp,) = sampling_variables.sampling_variables('apply', frame, ww, ('Jp',), order=order,
''', 'utv_apply')
t = sub(t, '''    (a uniform tangent's variation masks are derived from its frame's; their own are not read)."""
    (Jp,) = sampling_variables.sampling_variables('entries', frame, index, ('Jp',),
''', '''    (a uniform tangent's variation masks are derived from its frame's; their own are not read)."""
''' + layer('frame', 'utv_entries', 'entries.tv_entries') + '''    (Jp,) = sampling_variables.sampling_variables('entries', frame, index, ('Jp',),
''', 'utv_entries')
t = sub(t, '''        c:                 Vectors,                      # P*⊗V_i, len=d, F+W+[K]+C+(Ni,); or packed
''', '''        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+[K]+C+(N,)
''', 'utv_probe_transpose: c')
t = sub(t, '''    projector; ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with ``c`` held as ``Jp`` (a
    ragged ``c`` packed here), then the result variation masks attached, the frame's gauge masks broadcast over the new
    tangent stack ``K_new`` (``W+K`` if ``sum_over_samples=False``, else ``K``), and the output re-masked with them
    (exact zero padding)."""
    held = sampling_variables.HeldVariables(Jp=ut3_operations.pack_if_ragged(c, frame[0].shape[-1]))
''', '''    projector; ``c`` an element of ``Y``, with no metric, as there): the engine's ``JtJp`` with ``c`` held as ``Jp``
    (``ww`` and ``c`` packed), then the result variation masks attached, the frame's gauge masks broadcast over the new
    tangent stack ``K_new`` (``W+K`` if ``sum_over_samples=False``, else ``K``), and the output re-masked with them
    (exact zero padding)."""
''' + layer('frame', 'utv_probe_transpose', 'probing.tv_probe_transpose') + '''    held = sampling_variables.HeldVariables(Jp=c)
''', 'utv_probe_transpose')
t = sub(t, '''    ``sum_over_samples=False``, else ``K``), and the output re-masked with them (exact zero padding)."""
    held = sampling_variables.HeldVariables(Jp=c)
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('apply', frame, ww, ('JtJp',), order=order, held=held,
''', '''    ``sum_over_samples=False``, else ``K``), and the output re-masked with them (exact zero padding)."""
''' + layer('frame', 'utv_apply_transpose', 'apply.tv_apply_transpose') + '''    held = sampling_variables.HeldVariables(Jp=c)
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('apply', frame, ww, ('JtJp',), order=order, held=held,
''', 'utv_apply_transpose')
t = sub(t, '''    (``W+K`` if ``sum_over_samples=False``, else ``K``), and the output re-masked with them (exact zero padding)."""
    held = sampling_variables.HeldVariables(Jp=c)
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('entries', frame, index, ('JtJp',), held=held,
''', '''    (``W+K`` if ``sum_over_samples=False``, else ``K``), and the output re-masked with them (exact zero padding)."""
''' + layer('frame', 'utv_entries_transpose', 'entries.tv_entries_transpose') + '''    held = sampling_variables.HeldVariables(Jp=c)
    ((V_tilde, H_tilde),) = sampling_variables.sampling_variables('entries', frame, index, ('JtJp',), held=held,
''', 'utv_entries_transpose')
assert 'Vectors' not in t.replace('PackedVectors', '') and 'ut3_operations' not in t, 'utv: leftovers'
assert t.count("_require_layout(") == 6, 'utv: 6 layer checks'
F[VS] = t
F.write()
