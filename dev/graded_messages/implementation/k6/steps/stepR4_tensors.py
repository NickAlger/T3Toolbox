"""K6 part R, step 4: t3toolbox/tucker_tensor_train.py, t3toolbox/uniform_tucker_tensor_train.py (K6_DESIGN_NOTE.md §1, §3, §7.1 part R; prose_edits.md §3).

The replacements of the designer's prototype ``k6/proto_edit_R.py``, its function ``tensors``, verbatim (each
old text asserted exactly once, in memory; nothing written if one fails).

    python3 -B stepR4_tensors.py TREE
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


tensors(sys.argv[1])
F.write()
